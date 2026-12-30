// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// Diagnostic (SHARPEMU_DISPATCH_CENSUS=1, live, off by default): what each compute dispatch that reaches the recorder is,
/// measured against the dispatch replay. It counts the dispatch's kind, what keeps its program from sealing a replay basis,
/// how it relates to the dispatches before it (the program of the dispatch before it, with or without other items in
/// between; one of the eight programs dispatched last; none of them) and which of its inputs moved against that earlier
/// dispatch. For the dispatches behind one of their program with no item in between it also counts, by kind and program
/// class, those whose inputs all stand or differ in the table alone (`adjacent_stands`: what a replay as it compares today
/// would take, were the kind and the class allowed) and those whose buffers moved besides (`adjacent_rebind`: what a replay
/// that binds the buffers again would add). It sizes a wider replay before one is built and changes nothing that is bound
/// or encoded.
/// The inputs are compared by 32-bit hashes of their snapshot words, so one difference in four billion goes unseen.
/// </summary>
internal sealed partial class RenderRecorder
{
    private const int CensusRecent = 8;
    private const int CensusMasks = 1 << 6;
    private const int MovedBuffers = 4;
    private const int MovedTable = 8;

    private static readonly string[] CensusKindNames = ["direct", "indirect", "gpu_counts", "threads_on_gpu"];

    // What UnreplayableReason names, after the two classes that can seal a basis today.
    private static readonly string[] CensusClassNames =
    [
        "plain", "table", "no_layout", "bindless", "device_addresses", "calls", "tessellation", "object_id", "quad_coverage", "frontend",
        "shader_data", "call_records", "gds", "lds_spill", "device_address_fallback", "other",
    ];

    // adjacent: the dispatch before it had this program and no item ran in between (what TryReplayDispatch starts from).
    // apart: the same, with items in between. recent: one of the other seven programs dispatched last. new: none of them.
    private static readonly string[] CensusBasisNames = ["adjacent", "apart", "recent", "new"];
    private static readonly string[] CensusMovedNames = ["images", "samplers", "buffers", "table", "ranges", "heaps"];
    private static readonly string[] CensusGapNames = ["1", "2-4", "5-16", "17+"];

    // Why a dispatch recorded in full left no replay basis behind, in the order the seal asks.
    private static readonly string[] CensusSealNames =
        ["sealed", "off", "indirect", "gpu_counts", "thread_dispatch", "image_snapshot", "no_sequence", "program"];

    private static long _censusRecorded;
    private static long _censusWrites;
    private static long _censusPrograms;
    private static int _censusWindow;
    private static readonly long[] _censusKinds = new long[CensusKindNames.Length];
    private static readonly long[] _censusClasses = new long[CensusClassNames.Length];
    private static readonly long[] _censusBasis = new long[CensusBasisNames.Length];
    private static readonly long[] _censusMoved = new long[(CensusBasisNames.Length - 1) * CensusMasks];
    private static readonly long[] _censusGaps = new long[CensusGapNames.Length];
    private static readonly long[] _censusSeals = new long[CensusSealNames.Length];
    private static readonly long[] _censusStands = new long[CensusKindNames.Length * CensusClassNames.Length];
    private static readonly long[] _censusRebind = new long[CensusKindNames.Length * CensusClassNames.Length];

    private struct CensusEntry
    {
        public ShaderProgramInfo? Program;
        public ulong ShaderBase;
        public int Images;
        public int Samplers;
        public int Buffers;
        public int Table;
        public int Ranges;
        public int Heaps;
    }

    // The programs dispatched last, the latest first, each with the hashes of its latest dispatch's inputs.
    private readonly CensusEntry[] _censusRing = new CensusEntry[CensusRecent];
    private int _censusRingCount;
    private long _censusLastSequence;
    private Dictionary<ShaderProgramInfo, int>? _censusClassOf;
    private HashSet<ShaderProgramInfo>? _censusSeen;
    private int _censusSeenWindow;

    private static bool DispatchCensusOn => LiveSwitches.DispatchCensus.Value != 0;

    private void NoteDispatchCensus(ResolvedDispatch record, in ShaderStageResources stage)
    {
        var program = stage.Program;
        if (program is null)
        {
            return;
        }

        Interlocked.Increment(ref _censusRecorded);
        if (record.HasStorageWrites)
        {
            Interlocked.Increment(ref _censusWrites);
        }

        var kind = record.GpuThreadCounts ? 2 : record.ThreadsOnGpu ? 3 : record.IndirectArgumentsAddress != 0 ? 1 : 0;
        Interlocked.Increment(ref _censusKinds[kind]);

        var classes = _censusClassOf ??= new Dictionary<ShaderProgramInfo, int>(ReferenceEqualityComparer.Instance);
        if (!classes.TryGetValue(program, out var programClass))
        {
            var name = UnreplayableReason(program, ignoreFlattenedTable: true) ?? (ReadsFlattenedTable(program) ? "table" : "plain");
            programClass = Array.IndexOf(CensusClassNames, name);
            classes[program] = programClass = programClass < 0 ? CensusClassNames.Length - 1 : programClass;
        }

        Interlocked.Increment(ref _censusClasses[programClass]);

        // The programs of one report window: the report opens the next window, and this thread starts its set over.
        var window = Volatile.Read(ref _censusWindow);
        var seen = _censusSeen ??= new HashSet<ShaderProgramInfo>(ReferenceEqualityComparer.Instance);
        if (window != _censusSeenWindow)
        {
            seen.Clear();
            _censusSeenWindow = window;
        }

        if (seen.Add(program))
        {
            Interlocked.Increment(ref _censusPrograms);
        }

        var resources = stage.Resources;
        var entry = new CensusEntry
        {
            Program = program,
            ShaderBase = stage.ShaderBase,
            Images = HashWordSets(resources.Images),
            Samplers = HashWordSets(resources.Samplers),
            Buffers = HashWordSets(resources.Buffers),
            Table = HashWords(resources.FlattenedResourceTable),
            Ranges = HashValues<ShaderCompiler.Resources.DeviceAddressRange>(resources.DeviceAddressRanges),
            Heaps = HashValues<ShaderCompiler.Resources.BindlessHeapDescriptor>(resources.Heaps),
        };

        var found = -1;
        for (var index = 0; index < _censusRingCount; index++)
        {
            if (ReferenceEquals(_censusRing[index].Program, program) && _censusRing[index].ShaderBase == entry.ShaderBase)
            {
                found = index;
                break;
            }
        }

        var sequence = _host.CurrentItemSequence;
        var basis = 3;
        if (found >= 0)
        {
            ref readonly var kept = ref _censusRing[found];
            var moved = (kept.Images != entry.Images ? 1 : 0) | (kept.Samplers != entry.Samplers ? 2 : 0) | (kept.Buffers != entry.Buffers ? 4 : 0) |
                (kept.Table != entry.Table ? 8 : 0) | (kept.Ranges != entry.Ranges ? 16 : 0) | (kept.Heaps != entry.Heaps ? 32 : 0);
            var between = sequence - _censusLastSequence - 1;
            basis = found != 0 ? 2 : sequence != 0 && between == 0 ? 0 : 1;
            Interlocked.Increment(ref _censusMoved[basis * CensusMasks + moved]);
            if (basis == 1)
            {
                Interlocked.Increment(ref _censusGaps[between <= 1 ? 0 : between <= 4 ? 1 : between <= 16 ? 2 : 3]);
            }
            else if (basis == 0 && (moved & ~(MovedBuffers | MovedTable)) == 0)
            {
                Interlocked.Increment(ref ((moved & MovedBuffers) == 0 ? _censusStands : _censusRebind)[kind * CensusClassNames.Length + programClass]);
            }
        }

        Interlocked.Increment(ref _censusBasis[basis]);

        // To the front: the program's place if it was among them, else the last place goes.
        var last = found >= 0 ? found : Math.Min(_censusRingCount, CensusRecent - 1);
        for (var index = last; index > 0; index--)
        {
            _censusRing[index] = _censusRing[index - 1];
        }

        _censusRing[0] = entry;
        if (found < 0 && _censusRingCount < CensusRecent)
        {
            _censusRingCount++;
        }

        _censusLastSequence = sequence;
    }

    private static void NoteDispatchSeal(int reason) => Interlocked.Increment(ref _censusSeals[reason]);

    private static int HashWords(ReadOnlySpan<uint> words)
    {
        var hash = new HashCode();
        hash.Add(words.Length);
        hash.AddBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(words));
        return hash.ToHashCode();
    }

    private static int HashWordSets(uint[][] sets)
    {
        var hash = new HashCode();
        hash.Add(sets.Length);
        foreach (var words in sets)
        {
            hash.Add(words.Length);
            hash.AddBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan()));
        }

        return hash.ToHashCode();
    }

    // By value, not by bytes: the records hold padding.
    private static int HashValues<T>(T[] values)
        where T : struct
    {
        var hash = new HashCode();
        hash.Add(values.Length);
        foreach (var value in values)
        {
            hash.Add(value);
        }

        return hash.ToHashCode();
    }

    /// <summary>The window's counts, or nothing when the census is off and counted nothing. Opens the next window.</summary>
    internal static string TakeDispatchCensusReport()
    {
        var recorded = Interlocked.Exchange(ref _censusRecorded, 0);
        Interlocked.Increment(ref _censusWindow);
        if (recorded == 0 && !DispatchCensusOn)
        {
            return "";
        }

        var text = new StringBuilder(" dispatch_census=(");
        text.Append(CultureInfo.InvariantCulture,
            $"recorded={recorded} writes={Interlocked.Exchange(ref _censusWrites, 0)} programs={Interlocked.Exchange(ref _censusPrograms, 0)}");
        AppendCensus(text, "kind", _censusKinds, 0, CensusKindNames.Length, static index => CensusKindNames[index]);
        AppendCensus(text, "class", _censusClasses, 0, CensusClassNames.Length, static index => CensusClassNames[index]);
        AppendCensus(text, "basis", _censusBasis, 0, CensusBasisNames.Length, static index => CensusBasisNames[index]);
        for (var basis = 0; basis < CensusBasisNames.Length - 1; basis++)
        {
            AppendCensus(text, "moved_" + CensusBasisNames[basis], _censusMoved, basis * CensusMasks, CensusMasks, MovedName);
        }

        AppendCensus(text, "items_between", _censusGaps, 0, CensusGapNames.Length, static index => CensusGapNames[index]);
        AppendCensus(text, "full_path_seal", _censusSeals, 0, CensusSealNames.Length, static index => CensusSealNames[index]);
        AppendCensus(text, "adjacent_stands", _censusStands, 0, _censusStands.Length, KindAndClassName);
        AppendCensus(text, "adjacent_rebind", _censusRebind, 0, _censusRebind.Length, KindAndClassName);
        return text.Append(')').ToString();
    }

    private static string KindAndClassName(int index) =>
        CensusKindNames[index / CensusClassNames.Length] + "/" + CensusClassNames[index % CensusClassNames.Length];

    internal static string MovedName(int mask)
    {
        if (mask == 0)
        {
            return "none";
        }

        var text = new StringBuilder();
        for (var bit = 0; bit < CensusMovedNames.Length; bit++)
        {
            if ((mask & (1 << bit)) != 0)
            {
                text.Append(text.Length == 0 ? "" : "+").Append(CensusMovedNames[bit]);
            }
        }

        return text.ToString();
    }

    // name=[a:1,b:2], the largest first; none when nothing was counted.
    private static void AppendCensus(StringBuilder text, string name, long[] counts, int start, int length, Func<int, string> nameOf)
    {
        var taken = new List<(long Count, int Index)>();
        for (var index = 0; index < length; index++)
        {
            if (Interlocked.Exchange(ref counts[start + index], 0) is var count and not 0)
            {
                taken.Add((count, index));
            }
        }

        taken.Sort(static (left, right) => right.Count != left.Count ? right.Count.CompareTo(left.Count) : left.Index.CompareTo(right.Index));
        text.Append(' ').Append(name).Append("=[");
        for (var index = 0; index < taken.Count; index++)
        {
            text.Append(index == 0 ? "" : ",").Append(nameOf(taken[index].Index)).Append(':').Append(taken[index].Count.ToString(CultureInfo.InvariantCulture));
        }

        text.Append(taken.Count == 0 ? "none]" : "]");
    }
}
