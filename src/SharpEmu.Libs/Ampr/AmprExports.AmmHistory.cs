// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Text;
using SharpEmu.HLE;

namespace SharpEmu.Libs.Ampr;

public static partial class AmprExports
{
    // The mapping commands that ran last. A read into pages that are not there drops the rest of its buffer and with it the
    // write its title waits for, minutes into a run: the line that reports it names the commands that touched the pages.
    private static class AmmHistory
    {
        private const int Length = 1 << 14;
        private const int Shown = 6;
        private static readonly Entry[] _entries = new Entry[Length];
        private static long _count;

        // Ahead: the pages went before the command itself ran (ReleaseTakenPagesFirst).
        private readonly record struct Entry(
            long Ticks, AmmCommandKind Kind, ulong Address, ulong Source, ulong Size, int Result, long Sequence, long Passed, bool Ahead);

        // Under _ammGate, as every change of the mappings.
        public static void NoteLocked(AmmCommand command, OrderedWork? work, int result) =>
            _entries[_count++ & (Length - 1)] = new(Stopwatch.GetTimestamp(), command.Kind, command.Address,
                command.Kind is AmmCommandKind.Remap or AmmCommandKind.MultiMap or AmmCommandKind.RemapIntoPrt ? command.Source : 0,
                command.Size, result, work?.Sequence ?? 0, work?.LetPast ?? 0, false);

        public static void NoteReleasedAheadLocked(ulong address, ulong size, OrderedWork? work) =>
            _entries[_count++ & (Length - 1)] = new(Stopwatch.GetTimestamp(), AmmCommandKind.Unmap, address, 0, size, 0,
                work?.Sequence ?? 0, work?.LetPast ?? 0, true);

        // Under _ammGate.
        public static void ResetLocked()
        {
            Array.Clear(_entries);
            _count = 0;
        }

        /// <summary>The mapped pages of the range now, the last commands that touched it, the newest first, and the submitted
        /// ones that have not run yet. With a time limit it reads the commands without the lock when a stopped thread, or this
        /// one, holds it: unlocked=1, and an entry may then be half written.</summary>
        public static string Describe(ulong address, ulong size, int lockLimitMs = Timeout.Infinite)
        {
            var end = SubmissionOrder.End(address, size);
            var now = Stopwatch.GetTimestamp();
            var text = new StringBuilder();
            var locked = (lockLimitMs == Timeout.Infinite || !Monitor.IsEntered(_ammGate)) && Monitor.TryEnter(_ammGate, lockLimitMs);
            try
            {
                if (locked)
                {
                    var mapped = new List<(ulong Start, ulong End)>();
                    AddMappedPagesLocked(mapped, address, end - address);
                    text.Append(" mapped=[").AppendJoin(' ', mapped.Take(Shown).Select(static run => $"0x{run.Start:X}+0x{run.End - run.Start:X}"));
                    if (mapped.Count > Shown) text.Append(CultureInfo.InvariantCulture, $" +{mapped.Count - Shown}");
                    text.Append(']');
                }
                else
                {
                    text.Append(" mapped=? unlocked=1");
                }

                text.Append(" commands=[");
                var shown = 0;
                for (var i = _count - 1; i >= 0 && i >= _count - Length && shown < Shown; i--)
                {
                    var entry = _entries[i & (Length - 1)];
                    var source = entry.Source != 0 && entry.Source < end && address < entry.Source + entry.Size;
                    if (!source && (entry.Address >= end || address >= entry.Address + entry.Size)) continue;
                    text.Append(CultureInfo.InvariantCulture,
                        $"{(shown++ == 0 ? "" : " ")}{entry.Kind}{(entry.Ahead ? "(ahead)" : "")}:0x{entry.Address:X}+0x{entry.Size:X}");
                    if (entry.Source != 0) text.Append(CultureInfo.InvariantCulture, $"<-0x{entry.Source:X}");
                    if (entry.Result != 0) text.Append(CultureInfo.InvariantCulture, $"!0x{entry.Result:X8}");
                    text.Append(CultureInfo.InvariantCulture, $"@-{(now - entry.Ticks) * 1000.0 / Stopwatch.Frequency:F1}ms#{entry.Sequence}");
                    if (entry.Passed != 0) text.Append(CultureInfo.InvariantCulture, $">{entry.Passed}");
                }

                text.Append(CultureInfo.InvariantCulture, $"] of={_count}");
            }
            finally
            {
                if (locked) Monitor.Exit(_ammGate);
            }

            // After the gate: the submission order reads the mapping ledger under a lock of its own.
            return text.Append(SubmissionOrder.DescribePending(address, end, Shown, lockLimitMs)).ToString();
        }
    }

    private const int FaultLockLimitMs = 200;
    private const ulong FaultBlockSize = 0x20_0000;

    /// <summary>For the crash report: what the memory manager knows of the page a fault hit, and of the block around it.
    /// Nothing for an address outside its area. It never waits long for a lock: the faulting thread or a stopped one may hold it.</summary>
    internal static string[] DescribeAmmFault(ulong address)
    {
        if (address is < AmmAreaStart or >= AmmMultimapAreaEnd) return [];
        var page = address & ~(AmmPageSize - 1);
        var block = address & ~(FaultBlockSize - 1);
        return
        [
            $"AMM page 0x{page:X}+0x{AmmPageSize:X}:{AmmHistory.Describe(page, AmmPageSize, FaultLockLimitMs)}",
            $"AMM block 0x{block:X}+0x{FaultBlockSize:X}:{AmmHistory.Describe(block, FaultBlockSize, FaultLockLimitMs)}",
        ];
    }

    private static int _refusedAmmCommands;

    // A title may ignore the result, and its memory is then missing minutes later with nothing to show why.
    private static int RefuseAmmCommand(CpuContext ctx, AmmCommand command, int result)
    {
        var count = Interlocked.Increment(ref _refusedAmmCommands);
        if (count <= 32 || (count & 0x3FF) == 0)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] ampr.amm command refused: buffer=0x{ctx[CpuRegister.Rdi]:X16} {command.Kind}=0x{command.Address:X}+0x{command.Size:X} " +
                $"result=0x{result:X8} count={count}");
        }

        return SetAmmResult(ctx, result);
    }
}
