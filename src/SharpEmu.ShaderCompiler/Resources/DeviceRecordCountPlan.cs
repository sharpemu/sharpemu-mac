// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

// A raw buffer whose base/format are dispatch inputs and whose count is loaded by the GPU.
// The shader retains the actual count. Only residency can use a count-independent upper bound.
public sealed class DeviceRecordCountPlan
{
    // SHARPEMU_DEVICE_RECORD_COUNTS=0 plans no such buffer.
    public static bool Enabled { get; } = Environment.GetEnvironmentVariable("SHARPEMU_DEVICE_RECORD_COUNTS") != "0";
    public const uint CacheIdentity = 0x44524301;
    private readonly Dictionary<int, ScalarValue> _handles;
    private readonly HashSet<ScalarValue> _skipCounts;
    private readonly HashSet<uint> _pcs;
    private readonly object _gate = new();
    // What was found for one shape: the words of the user data the footprint depends on, and the dispatch.
    private sealed class ProofEntry(long id, uint[] words, DispatchBufferFootprint.Dispatch dispatch)
    {
        // Never given twice: a materialization made with one entry's answer is not taken for another's.
        public long Id { get; } = id;
        public uint[] Words { get; } = words;
        public DispatchBufferFootprint.Dispatch Dispatch { get; } = dispatch;
        public long LastUse { get; set; }
        public Dictionary<uint, DispatchBufferFootprint.Analysis.Bound>? Bounds { get; set; }
        // Proved only with the reciprocal the translators emit (DispatchBufferFootprint.TryEvaluate, refinedReciprocal).
        public bool Refined { get; set; }
        public Dictionary<uint, DispatchBufferFootprint.Analysis.Bound>? Served => Refined && !RefinedReciprocal ? null : Bounds;
    }

    /// <summary>
    /// SHARPEMU_DEVICE_COUNT_REFINED_RECIPROCAL=0 bounds a dispatch only where the proof holds for any reciprocal Vulkan
    /// allows, and reads the record count from memory for the others, as before. A live switch: both proofs are kept apart
    /// and the materialization cache asks again at every use (MaterializationRevision).
    /// </summary>
    internal static bool RefinedReciprocal => t_refinedOverride ?? SharpEmu.HLE.Diagnostics.LiveSwitches.DeviceCountRefinedReciprocal.Value != 0;
    // Tests: the calling thread's answer.
    [ThreadStatic] internal static bool? t_refinedOverride;

    private static long _bounded, _boundedRefined, _countReads, _refusedProofs, _proofsAtOnce, _proofsQueued, _proofTicks;

    /// <summary>Evaluations whose ranges a proof bounded (and of them, with the refined reciprocal only), those that read the
    /// record counts from memory instead, and proofs refused since the last call; the proofs made at once and those queued, with
    /// the time they took.</summary>
    public static string TakeCounters() =>
        $" record_counts=(bounded={Interlocked.Exchange(ref _bounded, 0)},refined={Interlocked.Exchange(ref _boundedRefined, 0)}," +
        $"read={Interlocked.Exchange(ref _countReads, 0)},refused_proofs={Interlocked.Exchange(ref _refusedProofs, 0)}," +
        $"at_once={Interlocked.Exchange(ref _proofsAtOnce, 0)},queued={Interlocked.Exchange(ref _proofsQueued, 0)}," +
        FormattableString.Invariant($"proof_ms={Interlocked.Exchange(ref _proofTicks, 0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F1})");

    /// <summary>The shapes kept. A frame may dispatch one program with far more of them than the 32 kept before.</summary>
    internal const int MaxProofs = 256;
    // A proof this short is made where it is asked for; reading the count instead can wait for the GPU, for milliseconds.
    internal const int StepsAtOnce = 8192;
    private const int MaxTriesAtOnce = 4;

    private readonly Dictionary<ulong, ProofEntry> _proofs = [];
    private readonly Gen5ShaderProgram _program;
    private readonly uint _userDataBase;
    private DispatchBufferFootprint.Analysis? _analysis;
    private int _analyzedWords = -1;
    private int _exhaustedAtOnce;
    private long _uses, _entries, _unadmitted;
    private long _proofRevision;
    /// <summary>The proofs published.</summary>
    internal long ProofRevision => Volatile.Read(ref _proofRevision);
    // Tests can control completion without timing races. Production always uses the bounded worker.
    internal Func<Action, bool> QueueProof { get; set; } = DeviceCountProofWorker.TryQueue;
    // Tests: 0 leaves every proof to QueueProof.
    internal int StepsBeforeQueueing { get; set; } = StepsAtOnce;

    // Says which answer a materialization was made with: a proof's id when its ranges serve, minus the id of the shape while
    // they do not.
    internal long MaterializationRevision(ResourceRuntimeInputs inputs)
    {
        if (inputs.ComputeState is not { HasPartialWorkgroups: false, DeviceCountProof: true, Dispatch: { } dispatch })
        {
            return 0;
        }

        lock (_gate)
        {
            // Not admitted: the cached count must try again, even when its word stays the same.
            if (Find(inputs.UserData, dispatch) is not { } entry) return long.MinValue + ++_unadmitted;
            return entry.Served is { } bounds && Mapped(bounds, inputs) ? entry.Id : -entry.Id;
        }
    }

    // The entry of a shape, proved here if that is short and by the worker otherwise. Null: the worker's queue is full, and a
    // later dispatch asks again. Under _gate.
    private ProofEntry? Find(IReadOnlyList<uint> userData, DispatchBufferFootprint.Dispatch dispatch)
    {
        if (_analyzedWords != userData.Count)
        {
            _analysis = DispatchBufferFootprint.Analysis.TryCreate(_program, _userDataBase, userData.Count, _pcs);
            _analyzedWords = userData.Count;
            _proofs.Clear();
        }

        if (_analysis is { } known && !known.ReadsGroup(dispatch) && dispatch.GroupsX is > 1 and <= 256)
        {
            dispatch = dispatch with { GroupsX = 1 };
        }

        // Indexing marks a word in the materialization cache's dependency recorder, even when the proof is known.
        ReadOnlySpan<int> keyed = _analysis is { } analysis ? analysis.KeyWords : [];
        Span<uint> words = stackalloc uint[keyed.Length];
        var hash = (ulong)(uint)dispatch.GetHashCode();
        for (var index = 0; index < keyed.Length; index++)
        {
            words[index] = userData[keyed[index]];
            hash = (System.Numerics.BitOperations.RotateLeft(hash, 23) ^ words[index]) * 0x9E3779B97F4A7C15ul;
        }

        if (_proofs.TryGetValue(hash, out var entry) && entry.Dispatch == dispatch && words.SequenceEqual(entry.Words))
        {
            entry.LastUse = ++_uses;
            return entry;
        }

        entry = new(++_entries, words.ToArray(), dispatch) { LastUse = ++_uses };
        if (_analysis is not { } current || !DispatchBufferFootprint.Analysis.Supports(dispatch))
        {
            Interlocked.Increment(ref _refusedProofs);
        }
        else
        {
            // It owns only immutable analysis inputs, never readers, mappings or GPU state.
            uint[] values = [.. Enumerable.Repeat(0u, userData.Count)];
            for (var index = 0; index < keyed.Length; index++) values[keyed[index]] = words[index];
            var pending = entry;
            if (_exhaustedAtOnce >= MaxTriesAtOnce || !TryProve(current, values, pending, StepsBeforeQueueing))
            {
                if (!QueueProof(() => TryProve(current, values, pending, DispatchBufferFootprint.Analysis.MaxSteps))) return null;
                Interlocked.Increment(ref _proofsQueued);
            }
            else
            {
                Interlocked.Increment(ref _proofsAtOnce);
            }
        }

        if (_proofs.Count >= MaxProofs && !_proofs.ContainsKey(hash))
        {
            // A bounded set retains alternating dispatch shapes and refusals. It stores only mathematics: current mappings and
            // the actual count fallback are still checked on every evaluation.
            foreach (var old in _proofs.OrderBy(static pair => pair.Value.LastUse).Take(MaxProofs / 4).ToArray()) _proofs.Remove(old.Key);
        }

        _proofs[hash] = entry;
        return entry;
    }

    // False: not finished within the steps, and nothing published.
    private bool TryProve(DispatchBufferFootprint.Analysis analysis, uint[] values, ProofEntry entry, int maxSteps)
    {
        if (maxSteps == 0) return false;
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var bounds = new Dictionary<uint, DispatchBufferFootprint.Analysis.Bound>();
        var proved = analysis.TryEvaluate(values, entry.Dispatch, refinedReciprocal: false, maxSteps, bounds, out var exhausted);
        var refined = false;
        if (!proved && !exhausted)
        {
            refined = analysis.TryEvaluate(values, entry.Dispatch, refinedReciprocal: true, maxSteps, bounds, out exhausted);
        }

        Interlocked.Add(ref _proofTicks, System.Diagnostics.Stopwatch.GetTimestamp() - started);
        lock (_gate)
        {
            if (exhausted)
            {
                _exhaustedAtOnce++;
                return false;
            }

            if (!proved && !refined)
            {
                Interlocked.Increment(ref _refusedProofs);
                return true;
            }

            entry.Refined = refined;
            // Previously cached exact-count snapshots must discover the new proof on their next use (MaterializationRevision).
            entry.Bounds = bounds;
            Interlocked.Increment(ref _proofRevision);
            return true;
        }
    }

    private static bool Mapped(Dictionary<uint, DispatchBufferFootprint.Analysis.Bound> bounds, ResourceRuntimeInputs inputs)
    {
        foreach (var bound in bounds.Values)
            if (!bound.TryResolve(inputs.UserData, out var span) || inputs.IsRangeMapped?.Invoke(span.Base, span.Size) != true) return false;
        return true;
    }

    private DeviceRecordCountPlan(ScalarValueGraph graph, Dictionary<int, ScalarValue> handles)
    {
        _handles = handles;
        _program = graph.Program;
        _userDataBase = graph.UserDataBase;
        _skipCounts = handles.Values.ToHashSet();
        _pcs = handles.Keys.Select(index => graph.Memory[index].Pc).ToHashSet();
    }

    public bool Contains(int memoryIndex) => _handles.ContainsKey(memoryIndex);
    public bool SkipCount(ScalarValue handle) => _skipCounts.Contains(handle);

    // The alternate ordinary plan handles descriptor modes the device raw-buffer lowering does not support.
    // This reads only expressions proven independent of guest memory during Create.
    public bool SupportsDescriptors(ShaderResourcePlan plan, ResourceRuntimeInputs inputs)
    {
        using var scratch = RuntimeEvaluationScratch.Rent();
        var evaluator = new RuntimeValueEvaluator(scratch, plan, inputs);
        foreach (var handle in _handles.Values)
            if (!evaluator.Evaluate(handle.Operands[1], out var high) || !evaluator.Evaluate(handle.Operands[3], out var format) ||
                (high & 0x80000000) != 0 || (format & (1u << 23)) != 0) return false;
        return true;
    }

    public static DeviceRecordCountPlan? Create(ScalarValueGraph graph, ShaderStage stage)
    {
        if (stage != ShaderStage.Compute || graph.CallArgumentRegisters != 0 || graph.Program.IsFusedProgram ||
            Gen5ShaderCallLinker.IsLinked(graph.Program) || graph.Program.Instructions.Count > 2048 ||
            graph.Program.Instructions.Any(instruction => instruction.Opcode is "SSetpcB64" or "SSwappcB64" or "SRfeB64"))
            return null;
        var handles = new Dictionary<int, ScalarValue>();
        for (var index = 0; index < graph.Accesses.Length; index++)
        {
            var memory = graph.Memory[index];
            if (memory.Kind != MemoryResourceKind.Buffer || memory.Typed || memory.Formatted ||
                memory.Access is not (MemoryAccess.Read or MemoryAccess.Write) ||
                !(memory.Opcode.StartsWith("BufferLoadDword", StringComparison.Ordinal) ||
                  memory.Opcode.StartsWith("BufferStoreDword", StringComparison.Ordinal)) ||
                graph.Accesses[index]?.Handle is not { Kind: ScalarValueKind.BufferHandle, Operands.Length: 4 } handle ||
                (graph.ResolveInvariantPhi(handle.Operands[2]) ?? handle.Operands[2]) is not { Kind: ScalarValueKind.ScalarBufferWord } count ||
                !MemoryFree(graph, handle.Operands[0], []) || !MemoryFree(graph, handle.Operands[1], []) || !MemoryFree(graph, handle.Operands[3], []) ||
                count.Operands.Length != 2 || !count.Operands[1].IsConstant ||
                !count.Operands[0].Operands.All(value => MemoryFree(graph, value, []))) continue;
            handles.Add(index, handle);
        }
        return handles.Count == 0 ? null : new(graph, handles);
    }

    private static bool MemoryFree(ScalarValueGraph graph, ScalarValue value, HashSet<ScalarValue> visiting)
    {
        // Unmodified inputs and counts may cross loop headers. Resolve only proven invariant phis;
        // a varying count/base still refuses admission and follows the ordinary plan.
        value = graph.ResolveInvariantPhi(value) ?? value;
        if (value.IsConstant || value.Kind is ScalarValueKind.UserData or ScalarValueKind.ShaderBase) return true;
        if (value.Kind != ScalarValueKind.Operation || !RuntimeValueValidator.IsUniformOperation(value.Operation) ||
            !visiting.Add(value)) return false;
        var result = value.Operands.All(operand => MemoryFree(graph, operand, visiting));
        visiting.Remove(value);
        return result;
    }

    internal DeviceAddressRange[] Append(ShaderResourcePlan plan, ResourceRuntimeInputs inputs, DeviceAddressRange[] ordinary)
    {
        Dictionary<uint, DispatchBufferFootprint.Analysis.Bound>? bounds = null;
        var refined = false;
        if (inputs.ComputeState is { HasPartialWorkgroups: false, DeviceCountProof: true, Dispatch: { } dispatch })
        {
            lock (_gate)
            {
                if (Find(inputs.UserData, dispatch) is { } entry)
                {
                    bounds = entry.Served;
                    refined = entry.Refined;
                }
            }
        }
        // Use one eligibility state for all selected ranges. Materialization-cache hits check it too,
        // including unmap/remap changes after an immutable mathematical proof was published.
        if (bounds is not null && !Mapped(bounds, inputs)) bounds = null;
        Interlocked.Increment(ref bounds is null ? ref _countReads : ref _bounded);
        if (bounds is not null && refined) Interlocked.Increment(ref _boundedRefined);
        var result = new List<DeviceAddressRange>(ordinary);
        using var scratch = RuntimeEvaluationScratch.Rent();
        var evaluator = new RuntimeValueEvaluator(scratch, plan, inputs);
        var seen = new HashSet<(ulong Base, ulong Size, bool Written)>();
        foreach (var (index, handle) in _handles)
        {
            if (!evaluator.Evaluate(handle.Operands[0], out var low) || !evaluator.Evaluate(handle.Operands[1], out var high) ||
                !evaluator.Evaluate(handle.Operands[3], out var format))
                throw new ResourcePlanException("The device-count buffer address cannot be resolved.");
            var address = low | ((ulong)(high & 0xFFFF) << 32);
            if ((high & 0x80000000) != 0 || (format & (1u << 23)) != 0)
                throw new ResourcePlanException("The device-count buffer uses unsupported swizzling or thread indices.");
            ulong size;
            var memory = plan.Memory[index];
            if (bounds is not null && !bounds.ContainsKey(memory.Pc)) // All paths proved inactive.
            {
                continue;
            }
            if (bounds is not null && bounds.TryGetValue(memory.Pc, out var bound) && bound.TryResolve(inputs.UserData, out var span) && span.Base == address &&
                inputs.IsRangeMapped?.Invoke(address, span.Size) == true)
            {
                size = span.Size;
            }
            else
            {
                // Same device-descriptor shader, exact original residency and synchronization when the proof refuses.
                if (!evaluator.Evaluate(handle.Operands[2], out var count))
                    throw new ResourcePlanException("The device-count buffer fallback count cannot be resolved.");
                size = (ulong)count * Math.Max((high >> 16) & 0x3FFF, 1u);
            }
            if (size == 0) continue;
            if (size > 0x1_0000_0000_0000ul - address)
                throw new ResourcePlanException("The device-count buffer wraps the guest address space.");
            var written = memory.Access == MemoryAccess.Write;
            if (seen.Add((address, size, written))) result.Add(new((uint)result.Count, address, size, true, written));
        }
        return result.ToArray();
    }
}
