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
/// either side, all of them in one encoder. Only a destination outside the backing, which the GPU cannot write, is
/// still written by the CPU.
/// </summary>
internal sealed partial class MetalRenderHost
{
    /// <summary>One run of a guest copy: as many bytes on either side, each in one buffer.</summary>
    internal readonly record struct GuestCopyPiece(MetalGuestRange Target, MetalGuestRange Origin)
    {
        public ulong Size => Target.Size;
    }

    // Bytes outside the backing are staged up to the next page that has some.
    private const ulong UnbackedStepBytes = 0x4000;

    // The runs of the copy being recorded. Worker only.
    private readonly List<GuestCopyPiece> _copyPieces = new();
    private long _scatteredCopies;
    private long _scatteredFills;

    /// <summary>Guest copies and fills recorded in more than one piece.</summary>
    internal (long Copies, long Fills) ScatteredTransfers =>
        (Interlocked.Read(ref _scatteredCopies), Interlocked.Read(ref _scatteredFills));

    // The runs of a copy, in _copyPieces; false when the GPU cannot make it: a byte of the destination is outside the
    // backing, or the copy takes more than one run and its ranges overlap (the runs are not ordered against each other).
    private bool TryResolveCopyPieces(ulong destination, ulong source, ulong size)
    {
        _copyPieces.Clear();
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
                // Outside the backing, where the GPU writes nothing: the bytes the CPU sees now.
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
    }

    // Records the copy's runs into the open compute encoder; false leaves them to a blit encoder of their own. Not for
    // bytes that overlap in one buffer (the dispatch does not order its threads), and not when what lands as the encoder
    // ends covers the source (the copy would read the bytes before it) or the destination (it would land over the copy).
    private bool TryCopyInComputeEncoder(ulong destination, ulong source, ulong size)
    {
        if (!CopiesShareCompute || _renderEncoder != 0)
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
            ComputeEncoderForTransfer() is not (var encoder and not 0))
        {
            return false;
        }

        _transferCauses[(int)MetalTransferCause.GuestCopy]++;
        BeginWordCopies(encoder);
        foreach (ref readonly var piece in CollectionsMarshal.AsSpan(_copyPieces))
        {
            EncodeWordCopy(encoder, piece.Origin.Buffer, piece.Origin.Offset, piece.Target.Buffer, piece.Target.Offset, piece.Size);
        }

        EndWordCopies(encoder);
        return true;
    }

    // A fill no one window covers, a run at a time, each recorded as a fill of its own. False when its first byte is
    // outside the backing or one window holds it whole after all, which the caller deals with.
    private bool TryFillInPieces(ulong address, ulong size, uint value)
    {
        // A run that is no whole number of the pattern's dwords would start the next one inside a dword.
        var first = _guestMemory.ResolveWritablePrefix(address, size);
        if (!first.IsValid || first.Size >= size || (first.Size & 3) != 0)
        {
            return false;
        }

        Interlocked.Increment(ref _scatteredFills);
        for (var offset = 0UL; offset < size;)
        {
            var run = _guestMemory.ResolveWritablePrefix(address + offset, size - offset);
            var length = run.IsValid ? run.Size : UnbackedRun(address + offset, size - offset);
            FillGuestMemory(address + offset, length, value, allowHost: false);
            offset += length;
        }

        return true;
    }
}
