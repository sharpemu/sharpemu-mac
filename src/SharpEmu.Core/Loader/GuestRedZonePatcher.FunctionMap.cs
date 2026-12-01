// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Memory;

namespace SharpEmu.Core.Loader;

internal static partial class GuestRedZonePatcher
{
    /// <summary>
    /// The function boundaries of an image's executable segments, shared by the red-zone and spin-nap passes: the
    /// <c>.eh_frame_hdr</c> entries plus every direct call target (see <see cref="AddDirectCallTargets"/>). An
    /// unwind table can list a small fraction of the functions (17194 entries over 118 MB of code); a pass that
    /// took <c>[entry, next entry)</c> as one function then analysed spans of megabytes as a unit. Built once, before
    /// any pass rewrites code, so both passes see the boundaries of the original code.
    /// </summary>
    internal sealed class FunctionMap
    {
        internal readonly record struct Segment(ulong Start, ulong End, ulong[] Starts);

        internal FunctionMap(IReadOnlyList<Segment> segments, int unwindStarts, double milliseconds)
        {
            Segments = segments;
            UnwindStarts = unwindStarts;
            Total = segments.Sum(static segment => segment.Starts.Length);
            Milliseconds = milliseconds;
        }

        public IReadOnlyList<Segment> Segments { get; }

        /// <summary>Distinct <c>.eh_frame_hdr</c> entries inside executable segments.</summary>
        public int UnwindStarts { get; }

        /// <summary>Unwind entries plus the direct call targets added to them.</summary>
        public int Total { get; }

        public int CallTargets => Total - UnwindStarts;

        public double Milliseconds { get; }

        public string Describe() =>
            $"unwind_entries={UnwindStarts} call_targets={CallTargets} functions={Total} ms={Milliseconds:F1}";
    }

    /// <summary>
    /// Builds the image's <see cref="FunctionMap"/>: one decode of every executable segment that has unwind entries.
    /// Null when the image has no usable <c>.eh_frame_hdr</c>. <paramref name="adjustUnwindStarts"/> lets a test
    /// thin the unwind table.
    /// </summary>
    internal static FunctionMap? BuildFunctionMap(
        IVirtualMemory memory,
        IReadOnlyList<ProgramHeader> programHeaders,
        ulong imageBase,
        Func<ulong[], ulong[]>? adjustUnwindStarts = null)
    {
        ArgumentNullException.ThrowIfNull(memory);
        ArgumentNullException.ThrowIfNull(programHeaders);
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        if (!TryDecodeFunctionStarts(memory, programHeaders, imageBase, out var functionStarts))
        {
            return null;
        }

        if (adjustUnwindStarts is not null)
        {
            functionStarts = adjustUnwindStarts(functionStarts);
        }

        var sorted = functionStarts.Distinct().Order().ToArray();
        var segments = new List<FunctionMap.Segment>();
        var unwindStarts = 0;
        foreach (var header in programHeaders)
        {
            if (header.HeaderType != ProgramHeaderType.Load ||
                (header.Flags & ProgramHeaderFlags.Execute) == 0 ||
                header.FileSize == 0 ||
                header.FileSize > int.MaxValue)
            {
                continue;
            }

            var segmentStart = imageBase + header.VirtualAddress;
            var segmentEnd = segmentStart + header.FileSize;
            var first = LowerBound(sorted, segmentStart);
            var last = LowerBound(sorted, segmentEnd);
            if (first == last)
            {
                continue;
            }

            var segmentFunctions = sorted[first..last];
            var segmentBytes = GC.AllocateUninitializedArray<byte>((int)header.FileSize);
            if (!memory.TryRead(segmentStart, segmentBytes))
            {
                continue;
            }

            unwindStarts += segmentFunctions.Length;
            segments.Add(new FunctionMap.Segment(
                segmentStart, segmentEnd, AddDirectCallTargets(segmentBytes, segmentStart, segmentEnd, segmentFunctions)));
        }

        return new FunctionMap(segments, unwindStarts, System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds);
    }

    // Offline measurement hook: the red-zone pass's site scan (no patching) with red-zone protection and the vector
    // store split on, the unwind table passed through adjustUnwindStarts. Used by the opt-in loader harness test.
    internal static PatchResult ScanRedZoneSitesForTest(
        IVirtualMemory memory, IReadOnlyList<ProgramHeader> programHeaders, ulong imageBase, Func<ulong[], ulong[]>? adjustUnwindStarts,
        Func<FunctionMap, Progress>? progress = null)
    {
        if (BuildFunctionMap(memory, programHeaders, imageBase, adjustUnwindStarts) is not { } functionMap)
        {
            return default;
        }

        _ = CollectPatchSites(memory, programHeaders, imageBase, functionMap, protectRedZone: true, splitVectorStores: true,
            rewriteInstructions: false, out var result, out _, progress?.Invoke(functionMap));
        return result;
    }

    private static int LowerBound(ulong[] sorted, ulong value)
    {
        var index = Array.BinarySearch(sorted, value);
        return index >= 0 ? index : ~index;
    }
}
