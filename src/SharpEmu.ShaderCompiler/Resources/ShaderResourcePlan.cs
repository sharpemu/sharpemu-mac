// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Generic;
using System.Linq;

namespace SharpEmu.ShaderCompiler.Resources;

// Converts a frontend's descriptor to the common buffer layout without changing guest memory.
public delegate uint[] BufferDescriptorNormalizer(ReadOnlySpan<uint> words);
public delegate uint[] ImageDescriptorNormalizer(ReadOnlySpan<uint> words, ShaderStage stage, ulong shaderHash, string source);

// An image access whose descriptor comes from a material-table key: the emitter reads
// the key and selects the heap candidate at run time.
public sealed record IndirectImageAccess(int MemoryIndex, ScalarValue Key, uint HeapSource)
{
    public bool KeyIsAddressOffset { get; init; }
    public uint[]? AlternateDescriptorSlots { get; init; }
}

// The immutable resource analysis of one program: graph, descriptor sources, flattened
// reads and dense tables. Built once, materialised per draw, free of any draw's user data.
public sealed partial class ShaderResourcePlan
{
    private ShaderResourcePlan(ScalarValueGraph graph, ShaderStage stage, ulong hash)
    {
        Graph = graph;
        Stage = stage;
        Hash = hash;
    }

    public ScalarValueGraph Graph { get; }
    public BufferDescriptorNormalizer? NormalizeBufferDescriptor { get; private init; }
    public ImageDescriptorNormalizer? NormalizeImageDescriptor { get; private init; }
    public Func<long>? ImageNormalizationVersion { get; private init; }
    public ShaderStage Stage { get; }
    public ulong Hash { get; }

    // The layout of this plan's loop-selected image tables: the most candidates and keys any of
    // them has needed so far (see ResourceMaterializer.FitSharedImageTables).
    internal int SharedImageCandidates;
    internal int SharedImageKeys;
    // The candidates each indirect image table (by its root image) binds, past what any dispatch so far named: grown to
    // powers of two and never shrunk (ResourceMaterializer.PadIndirectTable). Allocated on first use.
    internal int[]? IndirectTableCandidates;

    /// <summary>The slots of the largest indirect image table its materializations have had, empty ones among them.</summary>
    public int LargestIndirectTable
    {
        get
        {
            // The tables a loop selects from share one size.
            var largest = Volatile.Read(ref SharedImageCandidates);
            foreach (var slots in Volatile.Read(ref IndirectTableCandidates) ?? [])
            {
                largest = Math.Max(largest, slots);
            }

            return largest;
        }
    }

    // Whether materializations pad its indirect image tables to a grow-only size (ResourceMaterializer.PadIndirectTable):
    // the host's policy, which the program cache sets on the plans it materializes (ResourceMaterializer.PadIndirectTablesDefault).
    // Off for a plan extracted for anything else, which keeps the tables the candidates named.
    public bool PadsIndirectTables { get; set; }
    public uint UserDataBase => Graph.UserDataBase;
    public uint UserDataCount => Graph.UserDataCount;
    public MemoryAccessTable Memory => Graph.Memory;
    public IReadOnlyList<DescriptorSource> DescriptorSources { get; private set; } = [];
    public IReadOnlyList<uint> MaterializationSources { get; private set; } = [];
    public IReadOnlyList<ResourceBranchBlock> ResourceBranches { get; private set; } = [];
    // Whether a plan with ResourceBranches writes memory, and the static buffers it writes through, which may be none
    // when it writes only LDS or scratch (ResourceBranchWriteGuard).
    public bool ResourceBranchesWithWrites { get; private set; }
    public IReadOnlyList<uint> ResourceBranchWrites { get; private set; } = [];
    public IReadOnlyList<ResourceTableRead> TableReads { get; private set; } = [];
    public IReadOnlyDictionary<int, uint> FlattenedSlotByMemoryIndex { get; private set; } = FlattenedSlotMap.Empty;
    public IReadOnlyList<ScalarValue> DynamicReads { get; private set; } = [];
    public IReadOnlyList<byte> CleanFlatSlots { get; private set; } = [];
    public IReadOnlyList<IndirectImageAccess> IndirectImages { get; private set; } = [];
    public IReadOnlyList<BufferCandidateTablePlan> BufferCandidateTables { get; private set; } = [];
    public bool RequiresSpecializationMemory { get; private set; }
    public ShaderResourceInfo Info { get; private set; } = new();

    public bool StableImageBindings { get; private set; }
    internal StableImageDescriptorLimits ImageLimits { get; private set; }
    internal bool FixedDenseStorageTables { get; private set; }

    internal RawReadPrefetchPlan? RawReadPrefetch { get; set; }
    private readonly object _compileGate = new();
    private CompiledResourceEvaluator? _compiledEvaluator;
    private CompiledResourceTransaction? _compiledTransaction;
    private CompiledResourceTransaction? _compiledTableTransaction;
    private CompiledBranchTransaction? _compiledBranches;
    internal ResourceMaterializer.SpecializationGuard? SpecializationGuard;
    private int _compiledEvaluatorState;

    private sealed record ProgramBox(MaterializationProgram? Program, string Ineligibility);

    private ProgramBox? _materializationProgram;

    internal MaterializationProgram? MaterializationProgram =>
        (Volatile.Read(ref _materializationProgram) ?? InitializeMaterializationProgram()).Program;

    internal string MaterializationProgramIneligibility =>
        (Volatile.Read(ref _materializationProgram) ?? InitializeMaterializationProgram()).Ineligibility;

    private ProgramBox InitializeMaterializationProgram()
    {
        var program = Resources.MaterializationProgram.Build(this, out var reason);
        var built = new ProgramBox(program, reason);
        return Interlocked.CompareExchange(ref _materializationProgram, built, null) ?? built;
    }

    private sealed record BranchSelectionBox(MaterializationProgram.BranchSelection? Selection);

    private BranchSelectionBox? _branchSelection;

    // The materialization program's branch selection, built on first use; null leaves the selection to the evaluator.
    internal MaterializationProgram.BranchSelection? BranchSelection =>
        (Volatile.Read(ref _branchSelection) ?? InitializeBranchSelection()).Selection;

    private BranchSelectionBox InitializeBranchSelection()
    {
        var built = new BranchSelectionBox(Resources.MaterializationProgram.BranchSelection.Build(this));
        return Interlocked.CompareExchange(ref _branchSelection, built, null) ?? built;
    }

    // ResourceMaterializer.SpecializationMemoTable.
    internal object? SpecializationMemos;
    internal int NextSpecializationMemo;

    // The heap views the last fast materialization made, for draws that read the same heaps (ResourceMaterializer.HeapsOf).
    internal BindlessHeapDescriptor[]? LastHeaps;

    // How often the materialization program evaluated this plan (RuntimeValueEvaluator.LearnPendingDataOfProgram); it may wrap.
    internal int ProgramEvaluations;
    // ResourceMaterializer.Unkept.cs: the key hashes seen once, by their low bits; a key is remembered the second time.
    internal ulong[]? SeenSpecializationKeys;
    // How many of the plan's next materializations record a read proof (ResourceMaterializer.WantsReadProof).
    internal int ReadProofDemand;

    internal CompiledResourceEvaluator? CompiledEvaluator
    {
        get
        {
            if (Volatile.Read(ref _compiledEvaluatorState) == 2) return _compiledEvaluator;
            // Counted without a lock: a use lost to another thread's only puts the compile off by one.
            if (Volatile.Read(ref _compiledEvaluatorState) == 0 && ++_evaluatorUses >= CompiledResourceEvaluator.UsesBeforeCompile &&
                Interlocked.CompareExchange(ref _compiledEvaluatorState, 1, 0) == 0)
            {
                CompiledResourceEvaluator.Enqueue(this);
            }

            return null;
        }
    }

    private int _evaluatorUses;

    /// <summary>Whether the compile was asked for, or is done.</summary>
    internal bool EvaluatorCompileStarted => Volatile.Read(ref _compiledEvaluatorState) != 0;

    internal CompiledResourceEvaluator? CompileEvaluatorNow()
    {
        lock (_compileGate)
        {
            if (Volatile.Read(ref _compiledEvaluatorState) == 2) return _compiledEvaluator;
            CompileRangesNow();
            CompiledResourceEvaluator? compiled;
            try
            {
                compiled = CompiledResourceEvaluator.Build(this);
            }
            catch (Exception exception) when (exception is not OutOfMemoryException)
            {
                compiled = null;
            }

            try
            {
                _compiledTransaction = CompiledResourceTransaction.Build(this);
            }
            catch (Exception exception) when (exception is not OutOfMemoryException)
            {
                _compiledTransaction = null;
            }

            try
            {
                _compiledTableTransaction = CompiledResourceTransaction.Build(this, tableOnly: true);
            }
            catch (Exception exception) when (exception is not OutOfMemoryException)
            {
                _compiledTableTransaction = null;
            }

            try
            {
                _compiledBranches = CompiledBranchTransaction.Build(this);
            }
            catch (Exception exception) when (exception is not OutOfMemoryException)
            {
                _compiledBranches = null;
            }

            _compiledEvaluator = compiled;
            Volatile.Write(ref _compiledEvaluatorState, 2);
            return compiled;
        }
    }

    internal CompiledResourceTransaction? CompiledTransaction
    {
        get
        {
            _ = CompiledEvaluator;
            return Volatile.Read(ref _compiledEvaluatorState) == 2 ? _compiledTransaction : null;
        }
    }

    internal CompiledResourceTransaction? CompiledTableTransaction
    {
        get
        {
            _ = CompiledEvaluator;
            return Volatile.Read(ref _compiledEvaluatorState) == 2 ? _compiledTableTransaction : null;
        }
    }

    // The compiled form of a branch plan's selected sources (CompiledBranchTransaction); null for other plans and
    // until the SRT compiler has built it.
    internal CompiledBranchTransaction? CompiledBranches
    {
        get
        {
            _ = CompiledEvaluator;
            return Volatile.Read(ref _compiledEvaluatorState) == 2 ? _compiledBranches : null;
        }
    }

    /// <summary>
    /// The handles each memory access reads, after flattened reads were replaced. Held until <see cref="ReleasePlanningTables"/>;
    /// what a draw or dispatch asks for afterwards is <see cref="RuntimeAccess"/>.
    /// </summary>
    public MemoryAccessBinding?[] Accesses
    {
        get => _accesses ?? throw new InvalidOperationException("The access bindings of this plan were released when it was finished.");
        private set => _accesses = value;
    }

    private volatile MemoryAccessBinding?[]? _accesses = [];
    private Dictionary<int, MemoryAccessBinding> _runtimeAccesses = [];

    /// <summary>
    /// The values of an access that are read after planning: the V# of a shader function's buffer (<see cref="IsFunctionBuffer"/>)
    /// and the offset of an access in a range only the draw can bound (<see cref="IsBoundedByTheDraw"/>). Any other access
    /// throws once the bindings are released.
    /// </summary>
    public MemoryAccessBinding? RuntimeAccess(int memoryIndex)
    {
        if (_accesses is { } accesses)
        {
            return accesses[memoryIndex];
        }

        return _runtimeAccesses.TryGetValue(memoryIndex, out var kept)
            ? kept
            : throw new InvalidOperationException($"The binding of memory access {memoryIndex} of program 0x{Hash:X16} was released with its finished plan.");
    }

    /// <summary>Whether the host evaluates the V# of this access for a shader function's buffer.</summary>
    internal bool IsFunctionBuffer(MemoryAccessInfo memory) => memory.DeviceDescriptor && Graph.Program.FunctionBufferAccesses.Contains(memory.Pc);

    /// <summary>Whether a host may narrow the range to what the offsets of its accesses reach in one draw.</summary>
    public static bool IsBoundedByTheDraw(DeviceAddressRangePlan range) => !range.Bounded && !range.Written && range.Plannable;

    /// <summary>
    /// Frees what only planning reads (<see cref="ScalarValueGraph.ReleasePlanningTables"/>) and the bindings of the accesses,
    /// but for those of <see cref="RuntimeAccess"/>. A title keeps the plan of every program it has used, and most values of a
    /// graph are reachable from these bindings alone.
    /// </summary>
    public void ReleasePlanningTables()
    {
        if (_accesses is { } accesses)
        {
            var kept = new Dictionary<int, MemoryAccessBinding>();
            if (Graph.Program.FunctionBufferAccesses.Count != 0)
            {
                foreach (var memory in Memory.Entries)
                {
                    if (IsFunctionBuffer(memory) && Memory.TryGetIndex(memory.Pc, memory.ComponentIndex, out var index))
                    {
                        kept[index] = new(accesses[index]?.Handle, null, null);
                    }
                }
            }

            foreach (var range in DeviceAddressRanges)
            {
                if (!IsBoundedByTheDraw(range))
                {
                    continue;
                }

                foreach (var index in range.MemoryIndices)
                {
                    var scalar = Memory[index].Kind == MemoryResourceKind.ScalarAddress;
                    kept[index] = new(kept.GetValueOrDefault(index)?.Handle, null, scalar ? accesses[index]?.Read : null,
                        scalar ? null : accesses[index]?.Offset);
                }
            }

            _runtimeAccesses = kept;
            _accesses = null;
        }

        Graph.ReleasePlanningTables();
    }

    // The image accesses whose image or sampler is a bindless heap record, and the heap V#s they read.
    public IReadOnlyList<HeapRecordAccess> HeapRecords { get; private set; } = [];
    public IReadOnlyList<HeapRecordSource> HeapRecordSources { get; private set; } = [];

    // The heap view a heap record access reads: its heap V#, descriptor kind and the descriptor's offset in a record.
    public HeapRecordSource HeapRecordSourceOf(HeapRecordAccess record)
    {
        var heap = DescriptorSources[(int)record.Source].Heap!;
        return new HeapRecordSource(heap.HeapSource, record.Sampler, heap.FieldImmediate, heap.R128, heap.PointeeOffset);
    }

    // That view's number among HeapRecordSources.
    public int HeapViewOf(HeapRecordAccess record)
    {
        var source = HeapRecordSourceOf(record);
        for (var view = 0; view < HeapRecordSources.Count; view++)
        {
            if (HeapRecordSources[view] == source)
            {
                return view;
            }
        }

        throw new InvalidOperationException("A heap record access has no heap view.");
    }

    // The image accesses whose image or sampler a linked callee's call record holds, and what each callee reads through its
    // records' arguments besides them (by its slot among the program's call targets; empty unless linked with run-time
    // arguments).
    public IReadOnlyList<CallRecordAccess> CallRecords { get; private set; } = [];
    public IReadOnlyList<CallRecordCalleePlan> CallRecordCallees { get; private set; } = [];

    // The argument pair each run-time call entry keeps (ScalarValueGraph.CallRecordArguments), after flattened reads were
    // replaced as in the accesses.
    public IReadOnlyDictionary<uint, (ScalarValue Low, ScalarValue High)> CallRecordArguments { get; private set; } =
        new Dictionary<uint, (ScalarValue Low, ScalarValue High)>();

    // The accesses whose bindless image or sampler descriptor reads as null.
    public IReadOnlyList<uint> NullBindlessDescriptorPcs { get; private set; } = [];

    // Planned with preferHeapRecords (see ResourceTracker.Track).
    public bool PreferredHeapRecords { get; private set; }

    // Planned for a host that binds the bindless heap (Extract's bindlessHeap). With it, an indirect image table that
    // cannot be bound whole (past ShaderResourceInfo.HeapHostIndirectImageCandidates, or holding a candidate of another
    // kind) fails its materialization so the program cache replans it with heap records. Without it there is no heap to
    // replan to: the table keeps up to MaxIndirectImageCandidates candidates and an unanalysed selector's off-kind
    // candidate reads as null.
    public bool BindlessHeap { get; private set; }

    // An indirect image table candidate of another kind than the table's first image reads as null, as a shared
    // selector's always does, instead of failing the materialization. Set once by the program cache when such a table
    // cannot be read from the bindless heap; tables of one kind materialize the same either way.
    public bool NullIncompatibleImageCandidates { get; set; }

    // A lane-chosen indirect image table too large to enumerate fails the materialization (OversizedImageTable) instead of
    // reading as null, so the program cache can plan it again with heap records, which read the descriptor at run time.
    // Set by the cache for a host with a bindless heap; NullIncompatibleImageCandidates then restores the null read.
    public bool ReplanOversizedImageTables { get; set; }

    // With portable buffers, the program also reads what else places a buffer's records (SWIZZLE_ENABLE, INDEX_STRIDE,
    // ADD_TID_ENABLE) from its shader data, so its specialization no longer names them (PortableBufferWord.RuntimeFlags).
    // Set by the program cache on the plan of a compute program it saw with several patterns of them.
    public bool RuntimeBufferFlags { get; set; }

    public static ShaderResourcePlan Extract(Gen5ShaderProgram program, ShaderStage stage, ulong hash, uint userDataBase, uint userDataCount,
        IReadOnlySet<uint>? fixedFunctionVertexLoads = null, Action<ShaderResourcePlan>? beforeResourceTracking = null, uint waveSize = 64,
        ulong excludedUserDataRegisters = 0, bool bindlessNullDescriptors = false, bool bindlessHeap = false,
        bool callRecords = false, bool callMarks = false, int dynamicUserData = -1,
        BufferDescriptorNormalizer? normalizeBufferDescriptor = null,
        ImageDescriptorNormalizer? normalizeImageDescriptor = null, Func<long>? imageNormalizationVersion = null,
        StableImageDescriptorLimits stableImageLimits = default, bool? scalarDataOnDevice = null,
        bool? deviceRecordCounts = null, bool? runtimeImageSwizzles = null, bool preferHeapRecords = false)
    {
        // Mesh system inputs are not uniform user data, even when a GS pointer occupies s0:s1.
        // A caller whose user data starts below its system scalars names them itself.
        var graph = ScalarGraphDiskCache.Build(program, userDataBase, userDataCount, fixedFunctionVertexLoads, waveSize,
            excludedUserDataRegisters: excludedUserDataRegisters | (stage == ShaderStage.Mesh ? 0xFCUL : 0), dynamicUserData: dynamicUserData);
        var plan = new ShaderResourcePlan(graph, stage, hash)
        {
            NormalizeBufferDescriptor = normalizeBufferDescriptor,
            NormalizeImageDescriptor = normalizeImageDescriptor,
            ImageNormalizationVersion = imageNormalizationVersion,
        };
        plan.DeviceRecordCounts = (deviceRecordCounts ?? DeviceRecordCountPlan.Enabled) ? DeviceRecordCountPlan.Create(graph, stage) : null;
        plan.DeviceBindings = DeviceBindingPlan.Create(graph, stage, hash, plan.DeviceRecordCounts);
        var reads = ResourceTableReadPlanner.Plan(graph, stage, hash, scalarDataOnDevice ?? ScalarDataReadPolicy.Enabled, plan.DeviceRecordCounts,
            plan.DeviceBindings);
        var memo = new Dictionary<ScalarValue, ScalarValue>();
        ScalarValue Rewrite(ScalarValue value) => graph.Substitute(value, reads.Replacements, memo);
        ScalarValue RewriteRead(ScalarValue read)
        {
            // A flattened read keeps its own root; only its handle and offset are rewritten.
            var handle = Rewrite(read.Operands[0]);
            var offset = Rewrite(read.Operands[1]);
            return ReferenceEquals(handle, read.Operands[0]) && ReferenceEquals(offset, read.Operands[1])
                ? read
                : graph.MemoryRead(read.Kind, handle, offset, read.MemoryIndex);
        }

        plan.TableReads = reads.Reads.Select(read => new ResourceTableRead(RewriteRead(read.Value), read.FlatOffset)).ToList();
        plan.DataSlotStart = reads.DataSlotStart;
        plan.FlattenedSlotByMemoryIndex = reads.FlattenedSlotByMemoryIndex;
        plan.DynamicReads = reads.DynamicReads.Select(RewriteRead).ToList();
        plan.Accesses = new MemoryAccessBinding?[graph.Accesses.Length];
        for (var index = 0; index < graph.Accesses.Length; index++)
        {
            if (graph.Accesses[index] is not { } access)
            {
                continue;
            }

            plan.Accesses[index] = new MemoryAccessBinding(
                access.Handle is null ? null : Rewrite(access.Handle),
                access.SamplerHandle is null ? null : Rewrite(access.SamplerHandle),
                access.Read is null ? null : (reads.Replacements.ContainsKey(access.Read) ? RewriteRead(access.Read) : Rewrite(access.Read)),
                access.Offset is null ? null : Rewrite(access.Offset),
                access.Active is null ? null : Rewrite(access.Active));
        }

        plan.CallRecordArguments = graph.CallRecordArguments.ToDictionary(
            static entry => entry.Key, entry => (Rewrite(entry.Value.Low), Rewrite(entry.Value.High)));

        // Diagnostics observe rewritten values before descriptor validation.
        beforeResourceTracking?.Invoke(plan);
        var tracked = ResourceTracker.Track(plan, bindlessNullDescriptors, bindlessHeap, callRecords, preferHeapRecords);
        plan.DescriptorSources = tracked.Sources;
        plan.Info = tracked.Info;
        plan.Info.NonUniformImageIndexing = bindlessHeap;
        plan.NullBindlessDescriptorPcs = tracked.NullBindlessDescriptorPcs;
        plan.PreferredHeapRecords = preferHeapRecords && bindlessHeap;
        plan.BindlessHeap = bindlessHeap;
        plan.HeapRecords = tracked.HeapRecords;
        plan.CallRecords = tracked.CallRecords;
        plan.HeapRecordSources = tracked.HeapRecords
            .Select(record => plan.HeapRecordSourceOf(record))
            .Distinct()
            .ToList();
        plan.Info.HeapViewCount = (uint)plan.HeapRecordSources.Count;
        if (program.Instructions.Any(instruction => instruction.Control is ShaderCallFaultControl))
        {
            // A shader call reaches code the program does not show, so it may store anywhere.
            plan.Info.UsesDeviceAddresses = true;
            plan.Info.WritesDeviceAddresses = true;
        }
        // A program with shader calls, or a program with many device-address dwords (CompactMemoryAccessPolicy),
        // reads device addresses without branches; an access it does not make reads the host's fallback address.
        if (plan.Info.UsesDeviceAddresses &&
            (Gen5ShaderCallLinker.IsLinked(program) || CompactMemoryAccessPolicy.Prefers(plan)))
            plan.Info.UsesDeviceAddressFallback = true;
        if (callMarks && program.Instructions.Any(static instruction => instruction.Control is ShaderCallFaultControl { ReturnPc: not null }))
            plan.Info.UsesCallMarks = true;
        // Storage image selects as shader data (RuntimeImageSwizzle, SHARPEMU_RUNTIME_IMAGE_SWIZZLE unless the caller says).
        plan.Info.UsesRuntimeImageSwizzles = runtimeImageSwizzles ?? RuntimeImageSwizzle.Enabled;
        // A compute program's formatted loads read their V#'s word 3 from shader data (BindingLayout.BufferFormatsDword), so
        // one module serves every format a dispatch binds; the specialization keeps the invalid format for these buffers.
        // The graphics stages, whose vertex and mesh loads take specialized paths, keep it baked, and so do the formatted
        // stores of all but the largest programs (RuntimeStoreFormatInstructions).
        if (stage == ShaderStage.Compute)
        {
            var formatSlot = 0;
            var storesAtRuntime = program.Instructions.Count >= RuntimeStoreFormatInstructions;
            foreach (var buffer in plan.Info.Buffers)
                if (buffer.Formatted && (!buffer.Written || storesAtRuntime)) buffer.FormatSlot = formatSlot++;
        }
        plan.IndirectImages = tracked.IndirectImages;
        plan.BufferCandidateTables = tracked.BufferCandidateTables;
        plan.DynamicReads = plan.DynamicReads.Where(read => !tracked.IndirectReads.Contains(read)).ToList();

        if (plan.Info.Images.Any(RuntimeDepthCompare.CanPair) && stableImageLimits.Fits(plan, pairedCompare: true))
            RuntimeDepthCompare.AddViews(plan.Info);
        var materialization = new List<uint>();
        foreach (var buffer in plan.Info.Buffers)
        {
            materialization.Add(buffer.Source);
        }

        foreach (var image in plan.Info.Images)
        {
            if (plan.DescriptorSources[(int)image.Source].IndirectImage is not null)
            {
                plan.RequiresSpecializationMemory = true;
            }
            else
            {
                materialization.Add(image.Source);
            }
        }

        foreach (var sampler in plan.Info.Samplers)
        {
            materialization.Add(sampler.Source);
        }

        plan.MaterializationSources = materialization;

        var cleanSlots = new byte[plan.TableReads.Count];
        foreach (var image in plan.Info.Images)
        {
            if (plan.DescriptorSources[(int)image.Source].IndirectImage is not { } indirect)
            {
                continue;
            }

            if (indirect.DirectCandidates is { } directCandidates)
            {
                foreach (var candidate in directCandidates)
                    plan.MarkCleanFlatSlots(plan.DescriptorSources[(int)candidate.Source], cleanSlots);
                if (indirect.DirectLimitSource is { } limitSource)
                    plan.MarkCleanFlatSlots(plan.DescriptorSources[(int)limitSource], cleanSlots);
                if (indirect.DirectTableSource is { } tableSource)
                    plan.MarkCleanFlatSlots(plan.DescriptorSources[(int)tableSource], cleanSlots);
            }
            else if (indirect.Dense)
            {
                plan.MarkCleanFlatSlots(plan.DescriptorSources[(int)indirect.HeapSource], cleanSlots);
                if (indirect.WaveIndexed is not null)
                    plan.MarkHeapReadSlots(plan.DescriptorSources[(int)indirect.HeapSource], cleanSlots);
            }
            else
            {
                plan.MarkCleanFlatSlots(plan.DescriptorSources[(int)indirect.MaterialSource], cleanSlots);
                plan.MarkCleanFlatSlots(plan.DescriptorSources[(int)indirect.HeapSource], cleanSlots);
            }
        }

        plan.CleanFlatSlots = cleanSlots;
        plan.ResourceBranches = ResourceBranchBlock.Build(plan, Rewrite);
        plan.ResourceBranchesWithWrites = plan.ResourceBranches.Count != 0 && ResourceBranchBlock.Writes(plan);
        plan.ResourceBranchWrites = plan.ResourceBranchesWithWrites ? ResourceBranchBlock.WrittenBuffers(plan) ?? [] : [];
        plan.DeviceAddressRanges = DeviceAddressRangePlanner.Plan(plan, out var readsBounded, out var readsWindowed, out var windowBytes);
        (plan.DeviceDescriptorTables, plan.UnplannedDeviceDescriptorWrites) = DeviceAddressRangePlanner.PlanDescriptorTables(plan);
        // The tracker counts every FLAT store as a guest-memory store; one the planner found
        // outside guest memory (an LDS stack a ray traversal keeps through an aperture address)
        // writes none, and alone it must not make the host treat the program as writing anywhere.
        if (plan.Info.WritesDeviceAddresses &&
            plan.Memory.Entries.All(static memory => !memory.DeviceWrite || memory.OutsideGuestMemory))
        {
            plan.Info.WritesDeviceAddresses = false;
        }

        plan.CallRecordCallees = CallRecordPlanner.Plan(plan);
        plan.FollowedReads = FollowedReads.Plan(plan);
        plan.DeviceAddressReadsBounded = readsBounded && plan.CallRecordCallees.Count == 0;
        plan.DeviceAddressReadsWindowed = !plan.DeviceAddressReadsBounded && readsWindowed && plan.CallRecordCallees.Count == 0;
        plan.DeviceAddressWindowBytes = plan.DeviceAddressReadsWindowed ? windowBytes : 0;

        // Each written handle owns three flattened slots after the table reads: base
        // low, base high and size, which the shader checks every store against.
        var writtenSlots = new Dictionary<uint, uint>();
        foreach (var range in plan.DeviceAddressRanges)
        {
            if (range.Written)
            {
                writtenSlots[range.Handle] = (uint)(plan.TableReads.Count + writtenSlots.Count * WrittenRangeDwordCount);
            }
        }

        plan.WrittenRangeSlotByHandle = writtenSlots;
        plan.DeviceDataSlots = plan.FindDeviceDataSlots();
        plan.DeviceBindingCandidates = DeviceBindingPlan.FindCandidates(plan);
        plan.StableImageBindings = stableImageLimits.Fits(plan);
        plan.ImageLimits = stableImageLimits;
        plan.FixedDenseStorageTables = stableImageLimits.FitsDenseStorageTables(plan);
        return plan;
    }

    // The first flattened slot no descriptor depends on (ResourceTableReadPlanner's data reads).
    public int DataSlotStart { get; private set; }

    // Data slots whose value only the shader consumes, each with the memory records that
    // read it: a host may leave them to the device (DeviceDataLoads) without changing
    // anything it evaluates itself.
    public IReadOnlyDictionary<int, int[]> DeviceDataSlots { get; private set; } = new Dictionary<int, int[]>();

    private Dictionary<int, int[]> FindDeviceDataSlots()
    {
        var result = new Dictionary<int, int[]>();
        if (DataSlotStart >= TableReads.Count)
        {
            return result;
        }

        // Everything the host evaluates, apart from each data read itself.
        var pending = new Stack<ScalarValue>();
        void Push(ScalarValue? value)
        {
            if (value is not null) pending.Push(value);
        }

        foreach (var source in DescriptorSources)
            foreach (var dword in source.Dwords) Push(dword);
        foreach (var read in TableReads)
            foreach (var operand in read.Value.Operands) Push(operand);
        foreach (var range in DeviceAddressRanges)
        {
            Push(range.BaseLow);
            Push(range.BaseHigh);
        }

        foreach (var table in DeviceDescriptorTables)
        {
            Push(table.TableLow);
            Push(table.TableHigh);
            Push(table.Limit);
        }

        foreach (var branch in ResourceBranches) Push(branch.Condition);
        foreach (var read in DynamicReads) Push(read);
        foreach (var image in IndirectImages) Push(image.Key);
        foreach (var access in Accesses)
        {
            if (access is null) continue;
            Push(access.Handle);
            Push(access.SamplerHandle);
            Push(access.Offset);
            Push(access.Active);
            if (access.Read is { } read)
                foreach (var operand in read.Operands) Push(operand);
        }

        var referenced = new HashSet<long>();
        var visited = new HashSet<ScalarValue>(ReferenceEqualityComparer.Instance);
        while (pending.TryPop(out var value))
        {
            if (value.IsConstant || !visited.Add(value)) continue;
            if (value.Kind == ScalarValueKind.ResourceTableWord)
            {
                referenced.Add((long)value.Payload);
                continue;
            }

            foreach (var operand in value.Operands) Push(operand);
        }

        var memoryBySlot = new Dictionary<int, List<int>>();
        foreach (var (memoryIndex, slot) in FlattenedSlotByMemoryIndex)
        {
            if (!memoryBySlot.TryGetValue((int)slot, out var indices)) memoryBySlot[(int)slot] = indices = [];
            indices.Add(memoryIndex);
        }

        for (var slot = DataSlotStart; slot < TableReads.Count; slot++)
        {
            if (referenced.Contains(slot) || TableReads[slot].Value.Kind != ScalarValueKind.ScalarAddressWord ||
                (slot < CleanFlatSlots.Count && CleanFlatSlots[slot] != 0) || !memoryBySlot.TryGetValue(slot, out var indices))
            {
                continue;
            }

            indices.Sort();
            result[slot] = [.. indices];
        }

        return result;
    }

    public const int WrittenRangeDwordCount = 3;

    /// <summary>
    /// The instructions of a compute program from which its formatted stores read their buffer's format at run time too, as
    /// the loads of every compute program do. Baked in, a store is cheaper, but each format, and each pass that leaves the
    /// buffer unbound, is a program of its own, and one of this size keeps the driver busy for half a minute or more.
    /// </summary>
    public const int RuntimeStoreFormatInstructions = 4096;
    public DeviceRecordCountPlan? DeviceRecordCounts { get; private set; }

    // The buffers the shader reads through V#s whose words another GPU program writes, and those it could.
    public DeviceBindingPlan? DeviceBindings { get; private set; }
    public DeviceBindingPlan.Candidates? DeviceBindingCandidates { get; private set; }

    // Planned after tracking; optional, and never a reason for the plan to fail.
    public IReadOnlyList<DeviceAddressRangePlan> DeviceAddressRanges { get; private set; } = [];

    // Stores through V#s a counted loop selects from a table (DeviceAddressRangePlanner.PlanDescriptorTables),
    // bounded for each draw; and whether some other device-loaded-descriptor store was left unplanned.
    public IReadOnlyList<DeviceDescriptorTablePlan> DeviceDescriptorTables { get; private set; } = [];

    /// <summary>The way to every read no range or bound buffer names; null when there is none or one cannot be followed.</summary>
    public FollowedReads? FollowedReads { get; private set; }

    public bool UnplannedDeviceDescriptorWrites { get; private set; }

    public bool DeviceAddressReadsBounded { get; private set; }

    // Every device-address read the plan does not bound exactly is a handle base plus a 32-bit offset, and
    // DeviceAddressWindowBytes from each evaluated range base covers what it reaches.
    public bool DeviceAddressReadsWindowed { get; private set; }

    public ulong DeviceAddressWindowBytes { get; private set; }

    public IReadOnlyDictionary<uint, uint> WrittenRangeSlotByHandle { get; private set; } = new Dictionary<uint, uint>();

    public int WrittenRangeCount => WrittenRangeSlotByHandle.Count;

    // The flattened table the host fills per draw: table reads, then the written ranges.
    public int FlattenedTableReservedCount => TableReads.Count + WrittenRangeCount * WrittenRangeDwordCount;

    // A wave-indexed table picks its keys from a mask word read off the same heap.
    private void MarkHeapReadSlots(DescriptorSource heap, byte[] slots)
    {
        for (var slot = 0; slot < TableReads.Count && slot < slots.Length; slot++)
        {
            var value = TableReads[slot].Value;
            if (value.Kind == ScalarValueKind.ScalarAddressWord && value.Operands.Length != 0 &&
                value.Operands[0].Kind == ScalarValueKind.AddressHandle &&
                value.Operands[0].Operands.Length == heap.Dwords.Length &&
                value.Operands[0].Operands.Zip(heap.Dwords).All(pair => ReferenceEquals(pair.First, pair.Second) || Graph.Equivalent(pair.First, pair.Second)))
            {
                slots[slot] = 1;
            }
        }
    }

    // Every flattened slot an indirect table's descriptor depends on must be read
    // through the clean reader, including the slots those reads depend on.
    private void MarkCleanFlatSlots(DescriptorSource source, byte[] slots)
    {
        var pending = new Stack<ScalarValue>(source.Dwords);
        var visited = new HashSet<ScalarValue>();
        while (pending.Count != 0)
        {
            var value = pending.Pop();
            if (!visited.Add(value))
            {
                continue;
            }

            if (value.Kind == ScalarValueKind.ResourceTableWord)
            {
                var slot = (int)value.Payload;
                if (slot < slots.Length)
                {
                    slots[slot] = 1;
                    pending.Push(TableReads[slot].Value);
                }

                continue;
            }

            foreach (var operand in value.Operands)
            {
                pending.Push(operand);
            }
        }
    }

    public bool ValidateRuntimeValue(ScalarValue value) => ValidateRuntimeValue(value, out _);

    public bool ValidateRuntimeValue(ScalarValue value, out bool controlDependent)
    {
        var validator = new RuntimeValueValidator(Graph, UserDataBase, UserDataCount, TableReads.Count);
        var ok = validator.Validate(value);
        controlDependent = validator.ControlDependent;
        return ok;
    }
}
