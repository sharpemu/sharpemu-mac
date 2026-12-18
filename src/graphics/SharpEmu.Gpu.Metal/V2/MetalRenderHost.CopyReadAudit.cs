// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_METAL_V2_COPY_READ_AUDIT=1 (diagnostic): every read answered through a pending copy's source
// (MetalRenderHost.CopyReads) is kept with the copy it went through, and once that copy's submission has
// completed the answer is compared with what guest memory then holds at the read address. A difference is
// logged (first 64) with the path that answered, the copy and the source bytes as they are now. Only answers whose copy
// is still the range's latest recorded write are compared; the others are counted as superseded (a later write) or
// unknown (no record left to say).
internal sealed partial class MetalRenderHost
{
    private static readonly bool CopyReadAuditEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_COPY_READ_AUDIT") == "1";

    private const int MaxCopyReadAuditQueued = 16384;
    private const int MaxCopyReadAuditLines = 64;

    private sealed record CopyReadAuditEntry(
        string Path, ulong Address, byte[] Answer, ulong Serial, ulong Sequence, ulong CopyDestination, ulong CopySource, ulong Period,
        ulong Words);

    private readonly ConcurrentQueue<CopyReadAuditEntry> _copyReadAuditQueue = new();
    private readonly List<CopyReadAuditEntry> _copyReadAuditWaiting = [];
    private int _copyReadAuditQueued;
    private long _copyReadAuditChecked;
    private long _copyReadAuditMismatches;
    private long _copyReadAuditDropped;
    private long _copyReadAuditSuperseded;
    private long _copyReadAuditUnknown;
    private int _copyReadAuditLines;

    private void AuditCopyRead(string path, in PendingCopy copy, ulong address, ReadOnlySpan<byte> answer)
    {
        if (!CopyReadAuditEnabled || answer.IsEmpty)
        {
            return;
        }

        if (Interlocked.Increment(ref _copyReadAuditQueued) > MaxCopyReadAuditQueued)
        {
            Interlocked.Decrement(ref _copyReadAuditQueued);
            Interlocked.Increment(ref _copyReadAuditDropped);
            return;
        }

        _copyReadAuditQueue.Enqueue(new CopyReadAuditEntry(
            path, address, answer.ToArray(), copy.Serial, copy.Sequence, copy.Destination, copy.Source, copy.Period, copy.Words));
    }

    // On the worker, where pending copies retire.
    private void CheckCopyReadAudit(ulong completed)
    {
        if (!CopyReadAuditEnabled)
        {
            return;
        }

        while (_copyReadAuditQueue.TryDequeue(out var entry))
        {
            Interlocked.Decrement(ref _copyReadAuditQueued);
            _copyReadAuditWaiting.Add(entry);
        }

        var kept = 0;
        for (var index = 0; index < _copyReadAuditWaiting.Count; index++)
        {
            var entry = _copyReadAuditWaiting[index];
            if (entry.Serial > completed)
            {
                _copyReadAuditWaiting[kept++] = entry;
                continue;
            }

            CheckCopyReadAuditEntry(entry);
        }

        _copyReadAuditWaiting.RemoveRange(kept, _copyReadAuditWaiting.Count - kept);
    }

    private void CheckCopyReadAuditEntry(CopyReadAuditEntry entry)
    {
        // Only while the copy is still the range's latest recorded write: a later write (another copy into the same
        // table, Demon's Souls rewrites its 0x2D0-byte per-draw tables ~186 times a frame) leaves other bytes there.
        var size = (ulong)entry.Answer.Length;
        var latest = _gpuWrites.MayCover(entry.Address, size) ? _gpuWrites.LatestSequence(entry.Address, size) : 0;
        if (latest != entry.Sequence)
        {
            Interlocked.Increment(ref latest == 0 ? ref _copyReadAuditUnknown : ref _copyReadAuditSuperseded);
            return;
        }

        var now = new byte[entry.Answer.Length];
        if (!_memory.TryRead(entry.Address, now))
        {
            return;
        }

        Interlocked.Increment(ref _copyReadAuditChecked);
        if (now.AsSpan().SequenceEqual(entry.Answer))
        {
            return;
        }

        Interlocked.Increment(ref _copyReadAuditMismatches);
        if (_copyReadAuditLines++ >= MaxCopyReadAuditLines)
        {
            return;
        }

        // The source words the answer came from, read again now.
        var sourceNow = new byte[(entry.Answer.Length + 7) & ~3];
        var firstWord = (entry.Address - entry.CopyDestination) / sizeof(uint);
        var sourceText = "unread";
        if (entry.Period != 0)
        {
            var words = sourceNow.Length / sizeof(uint);
            var ok = true;
            for (var word = 0; word < words && ok; word++)
            {
                var sourceAddress = entry.CopySource + (firstWord + (ulong)word) % entry.Period * sizeof(uint);
                ok = _memory.TryRead(sourceAddress, sourceNow.AsSpan(word * sizeof(uint), sizeof(uint)));
            }

            sourceText = ok ? Convert.ToHexString(sourceNow) : "unreadable";
        }

        Console.Error.WriteLine(
            $"[METAL-V2][COPY-READ-AUDIT] mismatch path={entry.Path} address=0x{entry.Address:X16} size={entry.Answer.Length} " +
            $"answer={Convert.ToHexString(entry.Answer)} memory={Convert.ToHexString(now)} source_now(word-aligned)={sourceText} " +
            $"copy_dst=0x{entry.CopyDestination:X16} copy_src=0x{entry.CopySource:X16} period={entry.Period} words={entry.Words} " +
            $"serial={entry.Serial} sequence={entry.Sequence} latest_sequence={latest}");
    }

    private string TakeCopyReadAuditCounters() =>
        !CopyReadAuditEnabled ? string.Empty
            : $" copy_read_audit=[checked={Interlocked.Exchange(ref _copyReadAuditChecked, 0)}," +
              $"mismatch={Interlocked.Exchange(ref _copyReadAuditMismatches, 0)},superseded={Interlocked.Exchange(ref _copyReadAuditSuperseded, 0)}," +
              $"unknown={Interlocked.Exchange(ref _copyReadAuditUnknown, 0)},dropped={Interlocked.Exchange(ref _copyReadAuditDropped, 0)}]";
}
