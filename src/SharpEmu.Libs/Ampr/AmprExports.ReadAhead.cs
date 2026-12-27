// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using SharpEmu.HLE.FileSystem;

namespace SharpEmu.Libs.Ampr;

public static partial class AmprExports
{
    // A worker runs its submissions in order, one read at a time. A game that streams its world queues hundreds of small
    // reads, each somewhere else in a package, and each takes a whole block to decode (256 KiB, 1.7 to 2.7 ms): 370 to 600
    // reads a second however many cores are idle, where the console's drive serves tens of thousands. So the blocks of the
    // queued reads decode ahead on other threads (IApp0Source.Prefetch) and the worker finds them done. Nothing the guest
    // sees changes: only the host's block cache is filled early, and every byte, counter and result is still written by the
    // worker, in submission order. SHARPEMU_APR_READ_AHEAD=0 turns it off.
    internal static bool AprReadsAhead { get; set; } = Environment.GetEnvironmentVariable("SHARPEMU_APR_READ_AHEAD") != "0";

    // The queued reads of one worker that are asked for ahead of their turn: at most WindowBytes of blocks at a time, so
    // four workers together stay well inside the block cache.
    internal sealed class ReadAheadWindow(long windowBytes, Action<uint, ulong, ulong> prefetch)
    {
        // A read costs at least the block it lies in. A long read keeps its own blocks coming once it runs, so only its start
        // is asked for here.
        internal const long BlockBytes = 256 * 1024;
        internal const long LongestStart = 4 * 1024 * 1024;

        private readonly object _gate = new();
        private readonly Queue<(long Number, uint File, ulong Offset, ulong Size)> _queued = new();
        private readonly Queue<(long Number, long Cost)> _asked = new();
        private long _lastQueued;
        private long _executed;
        private long _askedBytes;

        /// <summary>Adds a read at the end of the worker's queue and returns its number.</summary>
        public long Queue(uint file, ulong offset, ulong size)
        {
            lock (_gate)
            {
                _lastQueued++;
                // A read that goes on where the file's last one stopped has no offset yet.
                if (size != 0 && offset <= long.MaxValue)
                {
                    _queued.Enqueue((_lastQueued, file, offset, size));
                }

                return _lastQueued;
            }
        }

        public long LastQueued
        {
            get
            {
                lock (_gate) return _lastQueued;
            }
        }

        /// <summary>The next read in order has run.</summary>
        public void Executed()
        {
            List<(uint File, ulong Offset, ulong Size)>? next;
            lock (_gate)
            {
                _executed = Math.Min(_executed + 1, _lastQueued);
                next = AdvanceLocked();
            }

            Ask(next);
        }

        /// <summary>Every read up to this one has run, or never will: a buffer stops at a command that fails.</summary>
        public void Finished(long number)
        {
            List<(uint File, ulong Offset, ulong Size)>? next;
            lock (_gate)
            {
                if (number <= _executed) return;
                _executed = number;
                next = AdvanceLocked();
            }

            Ask(next);
        }

        public void Advance()
        {
            List<(uint File, ulong Offset, ulong Size)>? next;
            lock (_gate) next = AdvanceLocked();
            Ask(next);
        }

        // Outside the gate: it may open the file, and a submission takes the gate while it holds the one of all priorities.
        private void Ask(List<(uint File, ulong Offset, ulong Size)>? reads)
        {
            foreach (var (file, offset, size) in reads ?? [])
            {
                prefetch(file, offset, size);
            }
        }

        // The reads to ask for now, or null.
        private List<(uint File, ulong Offset, ulong Size)>? AdvanceLocked()
        {
            List<(uint File, ulong Offset, ulong Size)>? next = null;
            while (_asked.TryPeek(out var oldest) && oldest.Number <= _executed)
            {
                _askedBytes -= _asked.Dequeue().Cost;
            }

            while (_queued.TryPeek(out var read))
            {
                // The worker is at the read after the executed ones already.
                if (read.Number <= _executed + 1)
                {
                    _queued.Dequeue();
                    continue;
                }

                var start = Math.Min(read.Size, (ulong)LongestStart);
                var cost = ((long)start + BlockBytes - 1) / BlockBytes * BlockBytes;
                if (_askedBytes != 0 && _askedBytes + cost > windowBytes) break;
                _queued.Dequeue();
                _asked.Enqueue((read.Number, cost));
                _askedBytes += cost;
                (next ??= []).Add((read.File, read.Offset, start));
            }

            return next;
        }
    }

    private sealed class AprReadAhead
    {
        private readonly ReadAheadWindow _window = new(16L << 20, Prefetch);

        // Under _aprGate, with the submission: the reads take the numbers the worker will run them in.
        public long Queue(CapturedCommands commands)
        {
            if (!AprReadsAhead || !App0Archive.IsMounted)
            {
                return 0;
            }

            foreach (var (_, kind, index) in commands.Order)
            {
                if (kind != 0) continue;
                var read = commands.ReadCommands[index];
                _window.Queue(read.FileId, read.FileOffset, read.Size);
            }

            return _window.LastQueued;
        }

        public void Advance()
        {
            if (AprReadsAhead) _window.Advance();
        }

        public void Executed()
        {
            if (AprReadsAhead) _window.Executed();
        }

        public void Finished(long number) => _window.Finished(number);

        // A hint: a read that cannot be started early reports its own failure when it runs.
        private static void Prefetch(uint fileId, ulong offset, ulong size)
        {
            if (!AmprFileRegistry.TryGetHostPath(fileId, out var path) || !TryGetCachedHostFile(path, out var file, out _))
            {
                return;
            }

            try
            {
                using (file) file.Prefetch((long)offset, (long)size);
            }
            catch (Exception exception) when (exception is IOException or InvalidDataException or ObjectDisposedException)
            {
            }
        }
    }

    // SHARPEMU_APR_STATS=1: every five seconds with work, for each priority: the buffers submitted, done and still waiting,
    // how long they waited for their turn, how long the worker ran (5,000 ms of 5,000: the reads are what the game waits
    // for) and how much of that it was parked on a wait, and its reads with their bytes, their time, and the part of it the
    // file took (the rest is the write to guest memory). Then the buffers that ended at a failed command, the reads held for
    // an earlier mapping change of their pages, and the mapping changes held for an earlier read of the pages they take
    // (SubmissionOrder), with the time they were held. The totals at the end count since the start what warnings that stop
    // after a while report: ampr.order_floor, ampr.header_changed and ampr.unknown_records.
    private static class AprStatistics
    {
        public static readonly bool Enabled = Environment.GetEnvironmentVariable("SHARPEMU_APR_STATS") == "1";

        private struct Counters
        {
            public long Submits, Done, Peak, WaitTicks, LongestWait, RunTicks, ParkedTicks, Reads, SmallReads, Bytes, ReadTicks, FileTicks;
        }

        private static readonly object Gate = new();
        private static readonly Counters[] ByPriority = new Counters[AprPriorityCount];
        private static readonly long[] Outstanding = new long[AprPriorityCount];
        private static long _windowStart = Stopwatch.GetTimestamp();
        [ThreadStatic] private static int _priority;
        private static long _failed, _readsHeld, _readHeldTicks, _changesHeld, _changeHeldTicks;

        public static void Submitted(int priority, int pending)
        {
            if (!Enabled) return;
            lock (Gate)
            {
                ByPriority[priority].Submits++;
                ByPriority[priority].Peak = Math.Max(ByPriority[priority].Peak, pending);
                Outstanding[priority]++;
            }
        }

        public static long Begin(int priority, long submitted)
        {
            if (!Enabled) return 0;
            var now = Stopwatch.GetTimestamp();
            _priority = priority;
            lock (Gate)
            {
                ByPriority[priority].WaitTicks += now - submitted;
                ByPriority[priority].LongestWait = Math.Max(ByPriority[priority].LongestWait, now - submitted);
            }

            return now;
        }

        public static void End(long started)
        {
            if (started == 0) return;
            var now = Stopwatch.GetTimestamp();
            string? report = null;
            lock (Gate)
            {
                ByPriority[_priority].Done++;
                ByPriority[_priority].RunTicks += now - started;
                Outstanding[_priority]--;
                if (now - _windowStart >= 5 * Stopwatch.Frequency)
                {
                    report = TakeReport(now);
                }
            }

            if (report is not null) Console.Error.WriteLine(report);
        }

        public static void Failed()
        {
            if (!Enabled) return;
            lock (Gate) _failed++;
        }

        public static void Held(bool change, long ticks)
        {
            if (!Enabled) return;
            lock (Gate)
            {
                (change ? ref _changesHeld : ref _readsHeld)++;
                (change ? ref _changeHeldTicks : ref _readHeldTicks) += ticks;
            }
        }

        public static void Parked(long ticks)
        {
            lock (Gate) ByPriority[_priority].ParkedTicks += ticks;
        }

        public static void FileRead(long ticks)
        {
            lock (Gate) ByPriority[_priority].FileTicks += ticks;
        }

        public static void Read(ulong bytes, long ticks)
        {
            if (!Enabled) return;
            lock (Gate)
            {
                ref var counters = ref ByPriority[_priority];
                counters.Reads++;
                if (bytes <= 256 * 1024) counters.SmallReads++;
                counters.Bytes += (long)bytes;
                counters.ReadTicks += ticks;
            }
        }

        private static string TakeReport(long now)
        {
            static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;
            var text = new System.Text.StringBuilder(string.Create(CultureInfo.InvariantCulture,
                $"[APR][STATS] ms={Ms(now - _windowStart):F0} ahead={(AprReadsAhead ? 1 : 0)}"));
            for (var i = 0; i < AprPriorityCount; i++)
            {
                ref var c = ref ByPriority[i];
                if (c.Submits + c.Done + Outstanding[i] == 0) continue;
                text.Append(CultureInfo.InvariantCulture,
                    $" p{i}=(submits={c.Submits},done={c.Done},waiting={Outstanding[i]},peak={c.Peak}," +
                    $"wait_ms={(c.Done == 0 ? 0 : Ms(c.WaitTicks) / c.Done):F1},wait_max_ms={Ms(c.LongestWait):F0},run_ms={Ms(c.RunTicks):F0}," +
                    $"parked_ms={Ms(c.ParkedTicks):F0},reads={c.Reads},small={c.SmallReads},mb={c.Bytes / 1048576.0:F1}," +
                    $"read_ms={Ms(c.ReadTicks):F0},file_ms={Ms(c.FileTicks):F0})");
                c = default;
            }

            text.Append(CultureInfo.InvariantCulture,
                $" failed={_failed} reads_held={_readsHeld} read_held_ms={Ms(_readHeldTicks):F0}" +
                $" changes_held={_changesHeld} change_held_ms={Ms(_changeHeldTicks):F0}");
            var (floor, changed, unknown) = AmprWarningTotals;
            text.Append(CultureInfo.InvariantCulture,
                $" order_floor_total={floor} header_changed_total={changed} unknown_records_total={unknown}");
            _failed = _readsHeld = _readHeldTicks = _changesHeld = _changeHeldTicks = 0;
            _windowStart = now;
            return text.ToString();
        }
    }
}
