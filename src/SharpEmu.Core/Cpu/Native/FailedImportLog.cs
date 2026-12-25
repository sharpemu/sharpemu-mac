// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Core.Cpu.Native;

/// <summary>One import call that returned an error to the game, with the call that is newest among equal ones.</summary>
internal readonly record struct FailedImport(
    string Nid,
    int Result,
    ulong ReturnRip,
    int ManagedThreadId,
    long Sequence,
    long Count,
    ulong Rdi,
    ulong Rsi,
    ulong Rdx,
    ulong Rcx,
    ulong R8,
    ulong R9);

/// <summary>
/// The last imports that failed, with their arguments. A game that gives up (assert, abort) does so after a result it
/// did not expect, so a report of the end needs them. The same call failing again only counts up, so a poll that fails
/// every frame does not push the others out.
/// </summary>
internal sealed class FailedImportLog
{
    internal const int Capacity = 32;

    // A report runs in a fault handler: it must come out even if a stopped thread holds the lock.
    private static readonly TimeSpan SnapshotTimeout = TimeSpan.FromMilliseconds(100);

    private readonly FailedImport[] _entries = new FailedImport[Capacity];
    private readonly object _gate = new();
    private int _count;
    private long _sequence;

    internal void Record(string nid, int result, ulong returnRip, ulong rdi, ulong rsi, ulong rdx, ulong rcx, ulong r8, ulong r9)
    {
        var thread = Environment.CurrentManagedThreadId;
        lock (_gate)
        {
            var slot = -1;
            var oldest = 0;
            for (var index = 0; index < _count; index++)
            {
                ref readonly var entry = ref _entries[index];
                if (entry.ReturnRip == returnRip && entry.Result == result && entry.ManagedThreadId == thread &&
                    string.Equals(entry.Nid, nid, StringComparison.Ordinal))
                {
                    slot = index;
                    break;
                }

                if (entry.Sequence < _entries[oldest].Sequence)
                {
                    oldest = index;
                }
            }

            var count = slot >= 0 ? _entries[slot].Count + 1 : 1;
            if (slot < 0)
            {
                slot = _count < Capacity ? _count++ : oldest;
            }

            _entries[slot] = new FailedImport(nid, result, returnRip, thread, ++_sequence, count, rdi, rsi, rdx, rcx, r8, r9);
        }
    }

    /// <summary>The newest <paramref name="limit"/> failures, oldest first; empty if a stopped thread holds the log.</summary>
    internal FailedImport[] Snapshot(int limit = Capacity)
    {
        if (!Monitor.TryEnter(_gate, SnapshotTimeout))
        {
            return [];
        }

        try
        {
            var entries = _entries.AsSpan(0, _count).ToArray();
            Array.Sort(entries, static (left, right) => left.Sequence.CompareTo(right.Sequence));
            return entries.Length <= limit ? entries : entries[^limit..];
        }
        finally
        {
            Monitor.Exit(_gate);
        }
    }

    internal void Clear()
    {
        lock (_gate)
        {
            Array.Clear(_entries);
            _count = 0;
            _sequence = 0;
        }
    }
}
