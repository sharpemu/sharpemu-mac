// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;

namespace SharpEmu.Gpu.Metal.V2;

// The worker's copy line: a word read inside a materialization (BeginGuestWordReads) whose word line was refused because a
// pending compute copy writes it is otherwise read through that copy one word at a time (TryReadGuest -> TryReadGuestCore
// -> TryReadThroughPendingCopy), each word repeating the overlay, image, write-record, pending-copy and source tests
// (Demon's Souls: ~4,300 such words a frame, 97% of the worker's word reads). The resolving thread keeps a copy line for
// this (FillCopyLine); this is the worker's. When a word's line is refused, the line is tested once for the words of it
// that one pending copy writes, and those words are read from the copy's source into the line:
//   - no completion store owed anywhere (TryReadGuest would land one first), no pending label over the line (the label
//     overlay is read before the line, as for the word line), no command-processor bytes owed over the words (the
//     overlay answers those), and no GPU-modified image bytes over the line (TryReadThroughPendingCopy refuses them);
//   - the copy is the newest pending copy over each of the words (no later copy meets the line), its submission has
//     not completed, and its write is the latest recorded write over all of them (LatestSequence over the range: a
//     merged or folded record carries its largest sequence, so this holds for every word only when it holds for the
//     range);
//   - the source words of each run are final (IsCopySourceFinal); a run whose source is not final, which the per-word
//     read resolves through an earlier copy (TryReadChainedSourceWord), is left out of the line's mask.
// So each word kept is what TryReadThroughPendingCopy answers for it at this moment. The line stands while the ownership
// versions (overlay, labels, recorded writes, image set, GPU-modified images) and the scope stand and no completion store
// is owed: a later recorded write, owed store or image change drops it, as for the word line. A copy completing does not
// change the answer: its destination then holds the same source bytes. Like the word line, a line lives only inside one
// scope on the thread that began it, so a guest CPU store into the source during one materialization is read as the word
// line reads memory, once.
// SHARPEMU_METAL_V2_WORKER_COPY_LINES=0 reads every such word through the copy as before; =verify reads each word served
// from the line again through the copy and stops with a fatal error naming the word if the two differ.
internal sealed partial class MetalRenderHost
{
    internal enum WorkerCopyLineMode : byte
    {
        Off,
        On,
        Verify,
    }

    internal static WorkerCopyLineMode WorkerCopyLines { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_WORKER_COPY_LINES") switch
        {
            "0" => WorkerCopyLineMode.Off,
            "verify" => WorkerCopyLineMode.Verify,
            _ => WorkerCopyLineMode.On,
        };

    private const int CopyLineBytes = 256;
    private const int CopyLineSlots = 8;

    // A line per slot, by line address; a line no copy serves keeps an empty mask, so its words do not test it again.
    private readonly byte[] _copyLineBytes = new byte[CopyLineSlots * CopyLineBytes];
    private readonly ulong[] _copyLineAddress = new ulong[CopyLineSlots];
    private readonly ulong[] _copyLineWords = new ulong[CopyLineSlots];
    private readonly ulong[] _copyLineGeneration = new ulong[CopyLineSlots];
    private readonly (long Overlay, long Labels, ulong GpuWrites, long Images, long GpuModified)[] _copyLineVersions =
        new (long, long, ulong, long, long)[CopyLineSlots];

    private long _copyLineHits;
    private long _copyLineFills;
    private long _copyLineEmpty;
    private long _copyLineVerified;

    internal (long Hits, long Fills, long Empty, long Verified) CopyLineCounters =>
        (Interlocked.Read(ref _copyLineHits), Interlocked.Read(ref _copyLineFills), Interlocked.Read(ref _copyLineEmpty),
            Interlocked.Read(ref _copyLineVerified));

    // On the worker, inside a word-read scope, after the label overlay and the word line refused the word.
    private bool TryReadWordFromCopyLine(ulong address, out uint word)
    {
        word = 0;
        if (WorkerCopyLines == WorkerCopyLineMode.Off || (address & 3) != 0 || _pendingCopies.Count == 0 ||
            Volatile.Read(ref _imageCache.PendingCompletionStores) != 0)
        {
            return false;
        }

        var line = address & ~(ulong)(CopyLineBytes - 1);
        var slot = (int)((line / CopyLineBytes) & (CopyLineSlots - 1));
        var versions = OwnershipVersions();
        // The word line's generation: a new scope, or a record or overlay version change seen by the word line.
        if (_copyLineAddress[slot] != line || _copyLineGeneration[slot] != _wordLineGenerationCurrent || _copyLineVersions[slot] != versions)
        {
            _copyLineAddress[slot] = line;
            _copyLineGeneration[slot] = _wordLineGenerationCurrent;
            _copyLineVersions[slot] = versions;
            _copyLineFills++;
            _copyLineWords[slot] = TryFillWorkerCopyLine(line, address, _copyLineBytes.AsSpan(slot * CopyLineBytes, CopyLineBytes));
            if (_copyLineWords[slot] == 0)
            {
                _copyLineEmpty++;
            }
        }

        var bit = (int)((address - line) / sizeof(uint));
        if ((_copyLineWords[slot] & (1UL << bit)) == 0)
        {
            return false;
        }

        word = BinaryPrimitives.ReadUInt32LittleEndian(_copyLineBytes.AsSpan(slot * CopyLineBytes + bit * sizeof(uint)));
        _copyLineHits++;
        NotePendingAnswer(address, sizeof(uint));
        if (WorkerCopyLines == WorkerCopyLineMode.Verify)
        {
            VerifyWorkerCopyLineWord(address, word, line);
        }

        return true;
    }

    // The mask of the line's words read from the copy that writes address, or zero.
    private ulong TryFillWorkerCopyLine(ulong line, ulong address, Span<byte> bytes)
    {
        const ulong lineSize = CopyLineBytes;
        if (!MetalV2Diagnostics.CopyReadThrough || line > ulong.MaxValue - lineSize ||
            (_imageCache.MayOwn(line, lineSize) && _imageCache.HasGpuModifiedImageBytes(line, lineSize)) ||
            (_labelOverlay.Count != 0 && _labelOverlay.Coverage(line, lineSize, _completedSerialReader ??= () => CompletedSerial) != MetalOverlayCoverage.None) ||
            !_gpuWrites.MayCover(address, sizeof(uint)) || PendingSerialHinted(address, sizeof(uint), out var completed) == 0)
        {
            return 0;
        }

        RetirePendingCopies(completed);
        var index = FindPendingCopy(address, sizeof(uint), -1);
        if (index < 0)
        {
            return 0;
        }

        var copy = _pendingCopies[index];
        if (copy.Serial <= completed)
        {
            return 0;
        }

        var start = Math.Max(line, copy.Destination);
        var end = Math.Min(line + lineSize, copy.DestinationEnd);
        // Whole words only, on the copy's word grid (the destination is word aligned).
        if (start >= end || ((start | end) & 3) != 0)
        {
            return 0;
        }

        // The newest pending copy over every word: no later one meets the range.
        for (var later = index + 1; later < _pendingCopies.Count; later++)
        {
            var other = _pendingCopies[later];
            if (other.Destination < end && start < other.DestinationEnd)
            {
                return 0;
            }
        }

        var length = end - start;
        if (_gpuWrites.PendingSerial(start, length, completed) == 0 || copy.Sequence != _gpuWrites.LatestSequence(start, length) ||
            (_cpOverlay.Count != 0 && OverlayCoverage(start, length) != MetalOverlayCoverage.None))
        {
            return 0;
        }

        ulong mask = 0;
        var at = start;
        while (at < end)
        {
            var sourceIndex = (at - copy.Destination) / sizeof(uint) % copy.Period;
            var runWords = Math.Min((end - at) / sizeof(uint), copy.Period - sourceIndex);
            var runBytes = runWords * sizeof(uint);
            var source = copy.Source + sourceIndex * sizeof(uint);
            var run = bytes.Slice((int)(at - line), (int)runBytes);
            if (IsCopySourceFinal(source, runBytes, completed) && _memory.TryRead(source, run))
            {
                AuditCopyRead("worker-line", copy, at, run);
                var first = (int)((at - line) / sizeof(uint));
                mask |= (runWords >= 64 ? ulong.MaxValue : (1UL << (int)runWords) - 1) << first;
            }

            at += runBytes;
        }

        return mask;
    }

    // =verify: the word read again through the copy, the way it is read without the line (TryReadThroughPendingCopy), and
    // nothing else: TryReadGuest would fall back to waiting for the GPU when the copy read refuses, which hides a line
    // that served a word the per-word rules refuse whenever the landed value happens to match, and drains the pending
    // state the next words are tested against. A refusal is a mismatch, except where no recorded write over the word is
    // pending any more (the copy completed since the fill): the per-word path then reads memory, which now holds the
    // copied bytes, and so does this, without waiting.
    private void VerifyWorkerCopyLineWord(ulong address, uint lined, ulong line)
    {
        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        var read = TryReadThroughPendingCopy(address, bytes) ||
            (PendingSerialHinted(address, sizeof(uint), out _) == 0 && _memory.TryRead(address, bytes));
        var word = BinaryPrimitives.ReadUInt32LittleEndian(bytes);
        if (read && word == lined)
        {
            _copyLineVerified++;
            return;
        }

        var message = $"[METAL-V2][COPY_LINE] worker copy line verify mismatch address=0x{address:X16} line=0x{line:X16} " +
            $"lined=0x{lined:X8} read={read} word=0x{word:X8}.";
        Console.Error.WriteLine(message);
        throw Fatal(message);
    }

    /// <summary>The worker copy-line fields of the WAITS line; resets them.</summary>
    private string TakeCopyLineCounters() =>
        $" copy_line_hits={Interlocked.Exchange(ref _copyLineHits, 0)}" +
        $" copy_line_fills={Interlocked.Exchange(ref _copyLineFills, 0)}" +
        $" copy_line_empty={Interlocked.Exchange(ref _copyLineEmpty, 0)}" +
        $" copy_line_verified={Interlocked.Exchange(ref _copyLineVerified, 0)}";
}
