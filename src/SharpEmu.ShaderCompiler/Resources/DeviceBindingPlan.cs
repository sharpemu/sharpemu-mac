// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

// Buffers whose V# words another GPU program has just written.
//
// A program that keeps the address or the record count of a buffer in guest memory (s_load_dword s18, header+0x7C, then
// s18 + 1 as the count of a V#) needs that word before the host can bind the buffer. When the dispatch before it stored the
// word, the host waits for the GPU at every such dispatch: the kernels of one title's acceleration structure builds take
// turns this way some 360 times a frame, and the GPU idles in each of the waits.
//
// The shader has the words in its registers anyway, so it can read the buffer through them and the device page table, as it
// does for a V# it assembles itself (MemoryAccessInfo.DeviceDescriptor). What is lost is the range: the host cannot tell what
// the access reaches. So only the buffers of programs that already store through a V# nobody can evaluate are handled so:
// they are ordered against everything before and after them as it is, and their reach is unknown either way.
//
// It is learned, not assumed. A program is first planned as any other. When the host is about to wait for one of these words,
// every such word of the program is learned (DeviceDataLoads, kept between starts), and the program is planned again with the
// loads and the buffers left to the shader. SHARPEMU_DEVICE_BINDING_WORDS=0 learns none and plans none.
public sealed class DeviceBindingPlan
{
    public static bool Enabled { get; } = Environment.GetEnvironmentVariable("SHARPEMU_DEVICE_BINDING_WORDS") != "0";

    /// <summary>
    /// What is named resident from a base the host can evaluate, whatever the count: the granule the base lies in. Records
    /// behind it are found by the miss feedback like those of any V# the shader assembles.
    /// </summary>
    public const ulong BaseReachBytes = sizeof(uint);

    private const uint SwizzleEnable = 0x8000_0000;
    private const uint AddThreadId = 1u << 23;

    private static long _learned, _refused;
    private readonly Dictionary<int, ScalarValue> _handles;
    private readonly HashSet<int> _loads;

    private DeviceBindingPlan(Dictionary<int, ScalarValue> handles, HashSet<int> loads)
    {
        _handles = handles;
        _loads = loads;
    }

    /// <summary>Programs that learned their buffer words since the last call, and those refused for the kind of their V#s.</summary>
    public static string TakeCounters() =>
        $" binding_words=(learned={Interlocked.Exchange(ref _learned, 0)},refused={Interlocked.Exchange(ref _refused, 0)})";

    public int Count => _handles.Count;

    /// <summary>The access reads its V# from the registers when it runs.</summary>
    public bool Contains(int memoryIndex) => _handles.ContainsKey(memoryIndex);

    /// <summary>The scalar load is one the V#s above are built from: no table read makes it for the shader.</summary>
    public bool Loads(int memoryIndex) => _loads.Contains(memoryIndex);

    /// <summary>The buffers of a program every loaded word of which was learned, or null when it has none.</summary>
    public static DeviceBindingPlan? Create(ScalarValueGraph graph, ShaderStage stage, ulong hash, DeviceRecordCountPlan? recordCounts)
    {
        if (!Enabled || DeviceDataLoads.For(hash) is not { } learned || !Supports(graph, stage)) return null;
        var handles = new Dictionary<int, ScalarValue>();
        var all = new HashSet<int>();
        for (var index = 0; index < graph.Accesses.Length; index++)
        {
            if (recordCounts?.Contains(index) == true || LoadsOf(graph, index) is not { Count: > 0 } loads || !loads.IsSubsetOf(learned)) continue;
            handles.Add(index, graph.Accesses[index]!.Handle!);
            all.UnionWith(loads);
        }

        return handles.Count == 0 ? null : new(handles, all);
    }

    private static bool Supports(ScalarValueGraph graph, ShaderStage stage) =>
        stage == ShaderStage.Compute && graph.CallArgumentRegisters == 0 && !graph.Program.IsFusedProgram &&
        !Gen5ShaderCallLinker.IsLinked(graph.Program) &&
        !graph.Program.Instructions.Any(static instruction => instruction.Opcode is "SSetpcB64" or "SSwappcB64" or "SRfeB64");

    // The memory records of the scalar loads the V# of a raw dword access is built from; null when it takes anything the
    // shader does not hold as the host would evaluate it, or a load from an address that is not a dispatch input itself.
    private static HashSet<int>? LoadsOf(ScalarValueGraph graph, int index)
    {
        var memory = graph.Memory[index];
        var raw = memory.Kind == MemoryResourceKind.ScalarBuffer
            ? memory.Access == MemoryAccess.Read
            : memory.Kind == MemoryResourceKind.Buffer && !memory.Typed && !memory.Formatted &&
              memory.Access is MemoryAccess.Read or MemoryAccess.Write &&
              (memory.Opcode.StartsWith("BufferLoadDword", StringComparison.Ordinal) ||
               memory.Opcode.StartsWith("BufferStoreDword", StringComparison.Ordinal));
        if (!raw || graph.Accesses[index]?.Handle is not { Kind: ScalarValueKind.BufferHandle, Operands.Length: 4 } handle)
        {
            return null;
        }

        var loads = new HashSet<int>();
        var visited = new HashSet<ScalarValue>(ReferenceEqualityComparer.Instance);
        var pending = new Stack<ScalarValue>(handle.Operands);
        while (pending.TryPop(out var value))
        {
            if (value.IsConstant || value.Kind is ScalarValueKind.UserData or ScalarValueKind.ShaderBase || !visited.Add(value)) continue;
            switch (value.Kind)
            {
                case ScalarValueKind.Phi:
                case ScalarValueKind.Operation when RuntimeValueValidator.IsUniformOperation(value.Operation):
                    foreach (var operand in value.Operands) pending.Push(operand);
                    break;
                case ScalarValueKind.ScalarAddressWord when IsPlainLoad(graph, value):
                    loads.Add(value.MemoryIndex);
                    break;
                default:
                    return null;
            }
        }

        return loads;
    }

    // One dword at a constant offset from a pointer the dispatch's inputs give.
    private static bool IsPlainLoad(ScalarValueGraph graph, ScalarValue value) =>
        (uint)value.MemoryIndex < (uint)graph.Memory.Count && value.Operands.Length >= 2 &&
        graph.Memory[value.MemoryIndex] is { Kind: MemoryResourceKind.ScalarAddress, Access: MemoryAccess.Read, DataBits: 32, DataDwords: 1 } memory &&
        memory.Offset <= DeviceAddressRangePlanner.MaxRangeBytes - sizeof(uint) &&
        value.Operands[1] is { IsConstant: true, ConstantU32: 0 } &&
        value.Operands[0] is { Kind: ScalarValueKind.AddressHandle, Operands.Length: 2 } pointer &&
        pointer.Operands.All(static word => IsDispatchInput(word));

    private static bool IsDispatchInput(ScalarValue value) =>
        value.IsConstant || value.Kind is ScalarValueKind.UserData or ScalarValueKind.ShaderBase ||
        (value.Kind == ScalarValueKind.Operation && RuntimeValueValidator.IsUniformOperation(value.Operation) &&
         value.Operands.All(static operand => IsDispatchInput(operand)));

    /// <summary>
    /// Adds what these buffers reach: a range without an end each, which orders the dispatch against everything and, for a
    /// store, makes later reads wait for it.
    /// </summary>
    internal DeviceAddressRange[] Append(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, DeviceAddressRange[] ordinary)
    {
        var result = new List<DeviceAddressRange>(ordinary);
        using var scratch = RuntimeEvaluationScratch.Rent();
        var evaluator = new RuntimeValueEvaluator(scratch, plan, inputs);
        var seen = new HashSet<(ulong Base, bool Written)>();
        foreach (var index in _handles.Keys)
        {
            var words = _handles[index].Operands;
            var address = 0ul;
            if (IsDispatchInput(words[0]) && IsDispatchInput(words[1]))
            {
                if (!evaluator.Evaluate(words[0], out var low) || !evaluator.Evaluate(words[1], out var high))
                    throw new ResourcePlanException("The address of a buffer whose record count the GPU writes cannot be resolved.");
                if ((high & SwizzleEnable) != 0)
                    throw new ResourcePlanException("A buffer whose record count the GPU writes is swizzled.");
                address = low | ((ulong)(high & 0xFFFF) << 32);
            }

            var written = plan.Memory[index].Access == MemoryAccess.Write;
            if (seen.Add((address, written)))
                result.Add(new((uint)result.Count, address, address == 0 ? 0 : BaseReachBytes, Planned: false, written));
        }

        return result.ToArray();
    }

    /// <summary>A word the host reads for a buffer, which the shader could read itself: its address and the memory records it stands for.</summary>
    public sealed record Word(ScalarValue Low, ScalarValue High, uint Offset, int[] MemoryIndices);

    /// <summary>The words of a finished plan that may be learned, and the V#s that would be left to the shader with them.</summary>
    public sealed class Candidates(IReadOnlyList<Word> words, IReadOnlyList<ScalarValue> handles)
    {
        public IReadOnlyList<Word> Words { get; } = words;
        public IReadOnlyList<ScalarValue> Handles { get; } = handles;

        // Learned or refused: nothing more to ask of this plan.
        internal volatile bool Settled;
    }

    /// <summary>
    /// The buffer words of this plan a host may leave to the shader without evaluating less than it must: none unless the
    /// program stores through a V# no range is planned for, and none that something else the host evaluates depends on.
    /// </summary>
    internal static Candidates? FindCandidates(ShaderResourcePlan plan)
    {
        if (!Enabled || !plan.Info.WritesDeviceAddresses || !plan.UnplannedDeviceDescriptorWrites || plan.CallRecordCallees.Count != 0 ||
            !Supports(plan.Graph, plan.Stage)) return null;
        var slotsByAccess = new Dictionary<int, HashSet<int>>();
        for (var index = 0; index < plan.Memory.Count; index++)
        {
            if (plan.Memory[index] is { DeviceDescriptor: true } or { PlanningOnly: true } || plan.DeviceRecordCounts?.Contains(index) == true ||
                LoadsOf(plan.Graph, index) is not { Count: > 0 } loads) continue;
            var slots = new HashSet<int>();
            foreach (var load in loads)
                if (plan.FlattenedSlotByMemoryIndex.TryGetValue(load, out var slot)) slots.Add((int)slot);
            if (slots.Count != 0) slotsByAccess.Add(index, slots);
        }

        if (slotsByAccess.Count == 0) return null;
        var kept = SlotsTheHostNeeds(plan, slotsByAccess.Keys);
        for (var changed = true; changed;)
        {
            changed = false;
            foreach (var (index, slots) in slotsByAccess.Where(entry => entry.Value.Overlaps(kept)).ToArray())
            {
                kept.UnionWith(slots);
                slotsByAccess.Remove(index);
                changed = true;
            }
        }

        var words = new List<Word>();
        foreach (var slot in slotsByAccess.Values.SelectMany(static slots => slots).Distinct().Order())
        {
            var indices = plan.FlattenedSlotByMemoryIndex.Where(entry => entry.Value == (uint)slot).Select(static entry => entry.Key).Order().ToArray();
            var pointer = plan.TableReads[slot].Value.Operands[0];
            words.Add(new(pointer.Operands[0], pointer.Operands[1], plan.Memory[plan.TableReads[slot].Value.MemoryIndex].Offset, indices));
        }

        return words.Count == 0 ? null : new(words, [.. slotsByAccess.Keys.Select(index => plan.Accesses[index]!.Handle!).Distinct()]);
    }

    // The table slots anything but the given accesses' V#s takes a value from.
    private static HashSet<int> SlotsTheHostNeeds(ShaderResourcePlan plan, IReadOnlyCollection<int> except)
    {
        var pending = new Stack<ScalarValue>();
        void Push(ScalarValue? value)
        {
            if (value is not null) pending.Push(value);
        }

        foreach (var read in plan.TableReads)
            foreach (var operand in read.Value.Operands) Push(operand);
        foreach (var range in plan.DeviceAddressRanges)
        {
            Push(range.BaseLow);
            Push(range.BaseHigh);
        }

        foreach (var table in plan.DeviceDescriptorTables)
        {
            Push(table.TableLow);
            Push(table.TableHigh);
            Push(table.Limit);
            foreach (var word in table.Words) Push(word);
        }

        foreach (var branch in plan.ResourceBranches) Push(branch.Condition);
        foreach (var read in plan.DynamicReads) Push(read);
        foreach (var image in plan.IndirectImages) Push(image.Key);
        for (var index = 0; index < plan.Accesses.Length; index++)
        {
            if (plan.Accesses[index] is not { } access) continue;
            // The shader reads a V# it assembled itself; a table of them is above. The value an access loads is needed only
            // where the host evaluates it, and is then an operand there.
            if (!except.Contains(index) && !plan.Memory[index].DeviceDescriptor) Push(access.Handle);
            Push(access.SamplerHandle);
            // What bounds a range or activates an image is evaluated by the host; where in a buffer an access lands is not.
            if (plan.Memory[index].Kind is MemoryResourceKind.Buffer or MemoryResourceKind.ScalarBuffer) continue;
            Push(access.Offset);
            Push(access.Active);
        }

        var slots = new HashSet<int>();
        var visited = new HashSet<ScalarValue>(ReferenceEqualityComparer.Instance);
        while (pending.TryPop(out var value))
        {
            if (value.IsConstant || !visited.Add(value)) continue;
            if (value.Kind == ScalarValueKind.ResourceTableWord)
            {
                slots.Add((int)value.Payload);
                continue;
            }

            foreach (var operand in value.Operands) pending.Push(operand);
        }

        return slots;
    }

    /// <summary>
    /// Before the host evaluates this plan for a dispatch: when it would wait for the GPU to write one of the words
    /// (<paramref name="pending"/>), all of them are learned. This dispatch still waits; the program is planned again for the
    /// next. True when it learned them.
    /// </summary>
    public static bool LearnPending(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, Func<ulong, bool> pending)
    {
        if (plan.DeviceBindingCandidates is not { Settled: false } candidates) return false;
        using var scratch = RuntimeEvaluationScratch.Rent();
        var evaluator = new RuntimeValueEvaluator(scratch, plan, inputs);
        var waits = false;
        foreach (var word in candidates.Words)
        {
            if (!evaluator.Evaluate(word.Low, out var low) || !evaluator.Evaluate(word.High, out var high)) return false;
            if (waits = pending(((low | ((ulong)high << 32)) + word.Offset) & 0x0000_FFFF_FFFF_FFFCul)) break;
        }

        if (!waits) return false;
        // The words as this dispatch finds them say what kind of buffers they describe: one the shader's own lowering reads
        // differently than a binding stays a binding.
        foreach (var handle in candidates.Handles)
        {
            if (!evaluator.Evaluate(handle.Operands[1], out var high) || !evaluator.Evaluate(handle.Operands[3], out var format)) return false;
            if ((high & SwizzleEnable) == 0 && (format & AddThreadId) == 0) continue;
            candidates.Settled = true;
            Interlocked.Increment(ref _refused);
            Console.Error.WriteLine($"[SHADER][INFO] The buffer words of 0x{plan.Hash:X16} stay with the host: word1=0x{high:X8} word3=0x{format:X8}.");
            return false;
        }

        candidates.Settled = true;
        var learned = DeviceDataLoads.Learn(plan.Hash, [.. candidates.Words.SelectMany(static word => word.MemoryIndices)]);
        if (learned) Interlocked.Increment(ref _learned);
        return learned;
    }
}
