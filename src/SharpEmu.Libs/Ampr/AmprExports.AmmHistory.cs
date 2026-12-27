// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Text;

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

        /// <summary>The mapped pages of the range now, and the last commands that touched it, the newest first.</summary>
        public static string Describe(ulong address, ulong size)
        {
            var end = SubmissionOrder.End(address, size);
            var now = Stopwatch.GetTimestamp();
            var text = new StringBuilder();
            lock (_ammGate)
            {
                var mapped = new List<(ulong Start, ulong End)>();
                AddMappedPagesLocked(mapped, address, end - address);
                text.Append(" mapped=[").AppendJoin(' ', mapped.Take(Shown).Select(static run => $"0x{run.Start:X}+0x{run.End - run.Start:X}"))
                    .Append("] commands=[");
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

                return text.Append(CultureInfo.InvariantCulture, $"] of={_count}").ToString();
            }
        }
    }
}
