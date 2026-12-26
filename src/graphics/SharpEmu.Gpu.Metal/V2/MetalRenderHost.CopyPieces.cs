// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Copies and fills of guest ranges no one window covers.
///
/// A title that maps its memory a page at a time has ranges that are one piece to the guest and many in the backing.
/// A copy between such ranges was made by the CPU as its packet was parsed: it waited for the GPU to write the source
/// (A Game About Digging A Hole reads 256 KiB of a shader's results back that way, 12 ms a time), or, when only the
/// source was scattered, took the bytes from before that write. A fill landed ahead of the work recorded before it.
///
/// Both are recorded where they sit in the stream instead, one command for each run of bytes that lies in one window on
/// either side, all of them in one encoder. To everything that tracks what the GPU writes, a copy or a fill is still one
/// write of the whole range. Only a destination outside the backing, which the GPU cannot write, is written by the CPU.
/// </summary>
internal sealed partial class MetalRenderHost
{
    /// <summary>One run of a guest copy: as many bytes on either side, each in one buffer.</summary>
    internal readonly record struct GuestCopyPiece(MetalGuestRange Target, MetalGuestRange Origin)
    {
        public ulong Size => Target.Size;
    }

    /// <summary>One run of a guest fill: in one buffer, or a size alone where no window holds it and the CPU writes it.</summary>
    internal readonly record struct GuestFillPiece(ulong Address, MetalGuestRange Range);

    // Bytes outside the backing are staged up to the next page that has some.
    private const ulong UnbackedStepBytes = 0x4000;

    // The runs of the copy or the fill being recorded, and the submission they were resolved in. They hold for that one
    // alone: a commit moves windows and hands staged bytes back. Worker only.
    private readonly List<GuestCopyPiece> _copyPieces = new();
    private readonly List<GuestFillPiece> _fillPieces = new();
    private ulong _piecesSerial;
    private long _scatteredCopies;
    private long _scatteredFills;

    /// <summary>Guest copies and fills recorded in more than one piece.</summary>
    internal (long Copies, long Fills) ScatteredTransfers =>
        (Interlocked.Read(ref _scatteredCopies), Interlocked.Read(ref _scatteredFills));

    /// <summary>The submission the last copy or fill resolved its runs in.</summary>
    internal ulong PiecesSerial => _piecesSerial;

    // The runs of a copy are those of the submission being recorded: anything recorded since may have committed the one
    // they were resolved in. False as TryResolveCopyPieces.
    private bool CopyPiecesHold(ulong destination, ulong source, ulong size) =>
        _piecesSerial == SubmissionSerial || TryResolveCopyPieces(destination, source, size);

    private bool FillPiecesHold(ulong address, ulong size) =>
        _piecesSerial == SubmissionSerial || TryResolveFillPieces(address, size);

    // The runs of a copy, in _copyPieces; false when the GPU cannot make it: a byte of the destination is outside the
    // backing, or the copy takes more than one run and its ranges overlap (the runs are not ordered against each other).
    private bool TryResolveCopyPieces(ulong destination, ulong source, ulong size)
    {
        _copyPieces.Clear();
        _piecesSerial = SubmissionSerial;
        for (var offset = 0UL; offset < size;)
        {
            if (offset != 0 && destination < source + size && source < destination + size)
            {
                return false;
            }

            var target = _guestMemory.ResolveWritablePrefix(destination + offset, size - offset);
            if (!target.IsValid)
            {
                return false;
            }

            var origin = _guestMemory.ResolveWritablePrefix(source + offset, target.Size);
            if (!origin.IsValid)
            {
                // No window for it (outside the backing, where the GPU writes nothing): the bytes the CPU sees now.
                origin = _guestMemory.Resolve(source + offset, UnbackedRun(source + offset, target.Size));
                if (!origin.IsValid)
                {
                    return false;
                }
            }

            var length = Math.Min(target.Size, origin.Size);
            _copyPieces.Add(new GuestCopyPiece(target with { Size = length }, origin with { Size = length }));
            offset += length;
        }

        return true;
    }

    // The bytes from an address outside the backing to the next page inside it, at most size.
    private ulong UnbackedRun(ulong address, ulong size)
    {
        var run = UnbackedStepBytes - (address & (UnbackedStepBytes - 1));
        while (run < size && !_guestMemory.IsBacked(address + run, 1))
        {
            run += UnbackedStepBytes;
        }

        return Math.Min(run, size);
    }

    // A copy the GPU cannot make (TryResolveCopyPieces), by the CPU as parsed.
    private void CopyWithoutWindows(ulong destination, ulong source, ulong size, bool allowHost)
    {
        if (!allowHost)
        {
            MetalV2Diagnostics.WarnOnce("cp-copy-without-window",
                $"A command-processor copy has no window and is copied as parsed: destination=0x{destination:X16} " +
                $"source=0x{source:X16} size=0x{size:X}.");
        }

        CopyGuestBytesOnHost(destination, source, size);
        _stagedStorageCopies?.Forget(destination, size);
        _stagedRanges?.OnHostWrite(destination, size);
        _heapRecordWatch?.OnWritten(destination, size);
    }

    // The copy's runs are recorded: it is one write of the whole range. captured: what it writes, where that is known
    // (MetalRenderHost.CopyReads.cs).
    private void NoteCopyRecorded(ulong destination, ulong size, in PendingCopy? captured)
    {
        if (_copyPieces.Count > 1)
        {
            Interlocked.Increment(ref _scatteredCopies);
        }

        _imageCache.InvalidateMemoryFromGpu(destination, size);
        NoteGuestMemoryWrite(destination, size, MetalGpuWriteOrigin.Copy, exact: captured is not null);
        if (captured is { } copy)
        {
            NoteCapturedCopy(copy);
        }
    }

    // Records the copy's runs into the open compute encoder; false leaves them to a blit encoder of their own. Not for
    // bytes that overlap in one buffer (the dispatch does not order its threads), and not when what lands as the encoder
    // ends covers the source (the copy would read the bytes before it) or the destination (it would land over the copy).
    private bool TryCopyInComputeEncoder(ulong destination, ulong source, ulong size)
    {
        if (!CopiesShareCompute || !_renderEncoder.IsNull)
        {
            return false;
        }

        foreach (ref readonly var piece in CollectionsMarshal.AsSpan(_copyPieces))
        {
            if (!WordCopyFits(piece.Target.Buffer, piece.Target.Offset, piece.Origin.Buffer, piece.Origin.Offset, piece.Size))
            {
                return false;
            }
        }

        if (DeferredLabelCopiesTouch(destination, size) || DeferredLabelCopiesTouch(source, size) ||
            (_stagedStorageCopies is { Count: > 0 } staged &&
                (staged.HasRecordedStoresOver(destination, size) || staged.HasRecordedStoresOver(source, size))) ||
            ComputeEncoderForTransfer() is not { IsNull: false } encoder)
        {
            return false;
        }

        _transferCauses[(int)MetalTransferCause.GuestCopy]++;
        BeginWordTransfer(encoder, CopyWordsPipeline());
        foreach (ref readonly var piece in CollectionsMarshal.AsSpan(_copyPieces))
        {
            EncodeCopyRun(encoder, piece.Origin.Buffer, piece.Origin.Offset, piece.Target.Buffer, piece.Target.Offset, piece.Size);
        }

        EndWordTransfer(encoder);
        _copiesInEncoder++;
        return true;
    }

    // The runs of a fill, in _fillPieces; false when it is the CPU's: no window holds any of it, or a run ends inside a
    // dword of the pattern, where the next would start it anew.
    private bool TryResolveFillPieces(ulong address, ulong size)
    {
        _fillPieces.Clear();
        _piecesSerial = SubmissionSerial;
        var windows = false;
        for (var offset = 0UL; offset < size;)
        {
            if ((offset & 3) != 0)
            {
                return false;
            }

            var range = _guestMemory.ResolveWritablePrefix(address + offset, size - offset);
            windows |= range.IsValid;
            if (!range.IsValid)
            {
                range = default(MetalGuestRange) with { Size = UnbackedRun(address + offset, size - offset) };
            }

            _fillPieces.Add(new GuestFillPiece(address + offset, range));
            offset += range.Size;
        }

        return windows;
    }

    // A fill the GPU cannot make (TryResolveFillPieces), by the CPU as parsed.
    private void FillWithoutWindows(ulong address, ulong size, uint value, bool allowHost)
    {
        if (!allowHost)
        {
            MetalV2Diagnostics.WarnOnce("cp-fill-without-window",
                $"A command-processor fill has no window and is written as parsed: address=0x{address:X16} size=0x{size:X}.");
        }

        WriteGuestPattern(address, size, value);
    }

    // The fill's runs are recorded: it is one write of the whole range, and the runs no window holds are written here.
    private void NoteFillRecorded(ulong address, ulong size, uint value, bool allowHost)
    {
        if (_fillPieces.Count > 1)
        {
            Interlocked.Increment(ref _scatteredFills);
            foreach (ref readonly var piece in CollectionsMarshal.AsSpan(_fillPieces))
            {
                if (!piece.Range.IsValid)
                {
                    FillWithoutWindows(piece.Address, piece.Range.Size, value, allowHost);
                }
            }
        }

        _imageCache.InvalidateMemoryFromGpu(address, size);
        _imageCache.NoteFillRecorded(address, size, value);
        NoteGuestMemoryWrite(address, size, MetalGpuWriteOrigin.Fill);
        Interlocked.Increment(ref _gpuFills);
    }
}
