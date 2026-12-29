// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Generic;
using SharpEmu.ShaderCompiler.Ir;

namespace SharpEmu.ShaderCompiler.Resources;

// The graph values one memory access reads its descriptor from: the handles, the read
// node of a scalar load, and the uniform vector offset of a global access.
// Active is the EXEC mask the access runs under: a lane outside it performs no access,
// so a lane-masked register write under the same mask contributes only its new value.
public sealed record MemoryAccessBinding(ScalarValue? Handle, ScalarValue? SamplerHandle, ScalarValue? Read, ScalarValue? Offset = null,
    ScalarValue? Active = null)
{
    // The scalar offset of a buffer access. Only the planning of the resource table reads uses it (which stores a scalar load
    // comes after), so it is no Offset: the host would evaluate that one.
    internal ScalarValue? BufferOffset { get; init; }
}

// The uniform value graph of one program: every value a descriptor can be assembled
// from, symbolic in user data and in the shader base.
public sealed partial class ScalarValueGraph
{
    private readonly record struct InternedValue(ScalarValue Value, ulong Payload, ulong Identity, int Next);

    // What building the graph and planning from it use; ReleasePlanningTables frees them.
    private sealed class PlanningTables(IrControlFlowGraph controlFlow)
    {
        public readonly IrControlFlowGraph ControlFlow = controlFlow;
        public readonly Dictionary<int, int> Interned = [];
        public readonly List<InternedValue> InternedValues = [];
        public readonly List<ScalarValue> Values = [];
        public readonly Dictionary<ScalarValue, (uint Pc, string Opcode)> UndefinedOrigins = [];
        public readonly Dictionary<ScalarValue, uint> BitScanInstructions = [];
        // As the program computes them; the plan keeps bindings of its own, rewritten to the flattened reads.
        public MemoryAccessBinding?[] Accesses = [];
        public readonly Dictionary<uint, ScalarValue> BranchConditions = [];
        public readonly Dictionary<uint, (ScalarValue Low, ScalarValue High)> CallRecordArguments = [];
        public readonly Dictionary<uint, ScalarValue> ConditionalMaskResults = [];
        public readonly Dictionary<uint, ScalarValue[]> UnsignedMedianSources = [];
    }

    private PlanningTables? _planning;
    private ScalarValue[] _userDataLoads = [];
    private int _releasedValueCount;

    private PlanningTables Planning => _planning ??
        throw new InvalidOperationException("The planning tables of this value graph were released with its finished plan.");

    private ScalarValueGraph(Gen5ShaderProgram program, IrControlFlowGraph controlFlow, MemoryAccessTable memory, uint userDataBase, uint userDataCount,
        uint waveSize, ulong excludedUserDataRegisters, int dynamicUserData)
    {
        Program = program;
        WaveSize = waveSize;
        _planning = new PlanningTables(controlFlow);
        Memory = memory;
        UserDataBase = userDataBase;
        UserDataCount = userDataCount;
        ExcludedUserDataRegisters = excludedUserDataRegisters;
        CallArgumentRegisters = CountCallArgumentRegisters(program);
        DynamicUserData = dynamicUserData;
    }

    // The call entries of a linked program (Gen5ShaderCallLinker.Link) write their record's argument as a pair of
    // user-data registers from CallArgumentRegisterBase, one pair per distinct nonzero argument in the order the entries
    // first name them (Gen5ShaderCallLinker.CallEntryArguments), instead of constants. A game rebuilds its hit-group
    // tables at new addresses as often as every frame; the plan then stays valid for a table whose argument blocks
    // moved, and each dispatch supplies the arguments (ResourceRuntimeInputs.WithCallArguments). A null argument stays
    // the constant, so the callee's null checks still fold.
    public const uint CallArgumentRegisterBase = 256;

    public uint CallArgumentRegisters { get; }

    // A program linked with run-time record arguments has one pair, which holds the record the host evaluates a callee's
    // values for (CallRecordPlanner.AddRecordRanges).
    public static uint CountCallArgumentRegisters(Gen5ShaderProgram program) =>
        CallRecordPlanner.HasRuntimeEntries(program) ? 2 : 2 * (uint)Gen5ShaderCallLinker.CallEntryArguments(program).Length;

    public bool IsCallArgumentRegister(uint register) =>
        register >= CallArgumentRegisterBase && register - CallArgumentRegisterBase < CallArgumentRegisters;

    public Gen5ShaderProgram Program { get; }
    /// <summary>The program's blocks, while the planning tables are held.</summary>
    public IrControlFlowGraph ControlFlow => Planning.ControlFlow;
    public MemoryAccessTable Memory { get; }
    public uint UserDataBase { get; }
    public uint UserDataCount { get; }
    public ulong ExcludedUserDataRegisters { get; }
    public int DynamicUserData { get; }
    // A wave32 lane mask fills one SGPR; wave64 fills an aligned pair.
    public uint WaveSize { get; }

    /// <summary>
    /// Index-aligned with Memory.Entries; null when the access has no descriptor value. Held while the planning tables are:
    /// afterwards <see cref="ShaderResourcePlan.RuntimeAccess"/> has what is still read of the plan's own bindings.
    /// </summary>
    public MemoryAccessBinding?[] Accesses { get => Planning.Accesses; private set => Planning.Accesses = value; }

    /// <summary>Every value of the graph, while its planning tables are held.</summary>
    public IReadOnlyList<ScalarValue> Values => Planning.Values;

    public int ValueCount => _planning is { } planning ? planning.Values.Count : _releasedValueCount;

    /// <summary>
    /// The scalar loads whose handle takes its low dword from user data, among all values of the graph: what the
    /// materialization cache needs of <see cref="Values"/>, and all that is left of it after <see cref="ReleasePlanningTables"/>.
    /// </summary>
    internal IReadOnlyList<ScalarValue> UserDataLoads => _planning is { } planning ? CollectUserDataLoads(planning) : _userDataLoads;

    private static ScalarValue[] CollectUserDataLoads(PlanningTables planning) => [.. planning.Values.Where(IsUserDataLoad)];

    internal static bool IsUserDataLoad(ScalarValue value) =>
        value.Kind is ScalarValueKind.ScalarAddressWord or ScalarValueKind.ScalarBufferWord &&
        value.Operands.Length >= 2 && value.Operands[0].Operands.Length >= 2 && value.Operands[0].Operands[0].Kind == ScalarValueKind.UserData;

    /// <summary>
    /// Frees the intern table, the list of all values, the origins of undefined values and bit scans, the bindings the
    /// graph found, the values kept by instruction (branch conditions, masks, medians, call arguments), the control flow and
    /// the phis resolved so far, once the plan made from the graph is finished. A title keeps the plan of every program it
    /// has used, and the values a plan goes on with are reachable from the plan itself: 25 minutes into a large game the rest
    /// held 508 of the heap's 3,464 MB and 11 of its 47 million objects. No value can be added to the graph afterwards, and none of these read: that throws.
    /// </summary>
    public void ReleasePlanningTables()
    {
        if (_planning is not { } planning) return;
        _userDataLoads = CollectUserDataLoads(planning);
        _releasedValueCount = planning.Values.Count;
        _planning = null;
        // Its keys hold every phi planning met, with all they are made of; the few an evaluation asks for come back.
        _invariantPhis = new();
    }

    internal Dictionary<uint, ScalarValue> BranchConditions => Planning.BranchConditions;

    // The argument pair each call entry with a run-time argument keeps (ShaderCallEntryControl.RuntimeArgument), by the
    // entry's pc.
    internal Dictionary<uint, (ScalarValue Low, ScalarValue High)> CallRecordArguments => Planning.CallRecordArguments;
    internal Dictionary<uint, ScalarValue> ConditionalMaskResults => Planning.ConditionalMaskResults;
    internal Dictionary<uint, ScalarValue[]> UnsignedMedianSources => Planning.UnsignedMedianSources;

    public bool Equivalent(ScalarValue left, ScalarValue right) => ScalarValueEquivalence.Equivalent(Memory, left, right);

    // Equivalent values hash equally (see ScalarValueEquivalence.StructuralHash).
    public int StructuralHash(ScalarValue value) => ScalarValueEquivalence.StructuralHash(Memory, value, 4);

    // The graph is complete once built, so a phi's invariant value never changes; the
    // resource evaluator asks for it on every draw.
    private volatile System.Collections.Concurrent.ConcurrentDictionary<ScalarValue, ScalarValue?> _invariantPhis = new();

    public ScalarValue? ResolveInvariantPhi(ScalarValue value) =>
        value.Kind != ScalarValueKind.Phi
            ? value
            : _invariantPhis.GetOrAdd(value, static (phi, memory) => ScalarValueEquivalence.ResolveInvariantPhi(memory, phi), Memory);

    public static ScalarValueGraph Build(Gen5ShaderProgram program, uint userDataBase, uint userDataCount,
        IReadOnlySet<uint>? fixedFunctionVertexLoads = null, uint waveSize = 64, ulong excludedUserDataRegisters = 0, int dynamicUserData = -1)
    {
        var controlFlow = IrControlFlowGraph.Build(program.Instructions, Gen5IrBranchResolver.Instance);
        var graph = new ScalarValueGraph(program, controlFlow, MemoryAccessTable.Build(program, fixedFunctionVertexLoads), userDataBase, userDataCount,
            waveSize, excludedUserDataRegisters, dynamicUserData);
        new Builder(graph).Run();
        return graph;
    }

    // Node creation. Equal structure yields the same node, and operations over
    // constants fold, so revisiting a block reproduces its values exactly.
    internal ScalarValue Constant(uint value) => Intern(ScalarValueKind.Constant, ScalarValueType.U32, value);

    internal ScalarValue MemoryAperture(uint operand) => Intern(ScalarValueKind.MemoryAperture, ScalarValueType.U32, operand);

    internal ScalarValue Constant(ulong value) => Intern(ScalarValueKind.Constant, ScalarValueType.U64, value);

    internal ScalarValue Constant(bool value) => Intern(ScalarValueKind.Constant, ScalarValueType.Bool, value ? 1ul : 0ul);

    /// <summary>
    /// The instruction the builder is translating, for diagnostics only.
    /// </summary>
    /// <remarks>
    /// Undefined nodes are interned per type, so a single node stands for every
    /// instruction the builder could not model and carries no origin of its own.
    /// A resource plan that fails on an undefined dword therefore names no
    /// culprit, and the builder has about twenty places that produce one. This
    /// records which instructions actually gave up, so the failure points at an
    /// opcode instead of a list of candidates.
    /// </remarks>
    internal (uint Pc, string Opcode) BuilderInstruction { get; set; }

    /// <summary>
    /// The instruction an undefined value came from, when origins are tracked.
    /// </summary>
    internal bool TryGetUndefinedOrigin(ScalarValue value, out (uint Pc, string Opcode) origin) =>
        Planning.UndefinedOrigins.TryGetValue(value, out origin);

    // Undefined nodes are interned per instruction. Revisiting a block reaches
    // the same instruction, so graph values stay stable while resource planning
    // can distinguish a known safe fallback from an unrelated malformed input.
    internal ScalarValue Undefined(ScalarValueType type)
    {
        if (BuilderInstruction.Opcode is null)
        {
            return Intern(ScalarValueKind.Undefined, type);
        }

        var instruction = BuilderInstruction;
        var value = Intern(ScalarValueKind.Undefined, type, identity: (1ul << 32) | instruction.Pc);
        Planning.UndefinedOrigins.TryAdd(value, instruction);
        return value;
    }

    internal ScalarValue UserData(uint register) => Intern(ScalarValueKind.UserData, ScalarValueType.U32, register);

    /// <summary>Opcode recorded as the origin of a system SGPR's value (see <see cref="SystemRegister"/>).</summary>
    internal const string SystemRegisterOrigin = "SystemRegister";

    // An SGPR the hardware fills after the user data at wave launch (a compute shader's workgroup id,
    // say). It differs between the waves of one dispatch, so the host cannot name it; it is undefined,
    // but with an origin of its own, so a descriptor built from it is known to vary per workgroup.
    internal ScalarValue SystemRegister(uint register)
    {
        var value = Intern(ScalarValueKind.Undefined, ScalarValueType.U32, identity: (2ul << 32) | register);
        Planning.UndefinedOrigins.TryAdd(value, (register, SystemRegisterOrigin));
        return value;
    }

    internal ScalarValue ShaderBase() => Intern(ScalarValueKind.ShaderBase, ScalarValueType.U64);

    // Keep the finite result range even when the input cannot be resolved on the host.
    internal ScalarValue FindLowestSetBit(ScalarValue value, uint instructionAddress)
    {
        if (value.IsConstant)
            return Operation(ScalarOperation.FindLowestBit32, ScalarValueType.U32, value);

        // Keep each instruction separate because its input guard can differ from another scan's guard.
        var result = Intern(ScalarValueKind.Operation, ScalarValueType.U32, operation: ScalarOperation.FindLowestBit32,
            operands: [value], identity: (1ul << 32) | instructionAddress);
        Planning.BitScanInstructions[result] = instructionAddress;
        return result;
    }

    internal ScalarValue ResourceTableWord(uint slot) => Intern(ScalarValueKind.ResourceTableWord, ScalarValueType.U32, slot);

    internal ScalarValue Handle(ScalarValueKind kind, params ReadOnlySpan<ScalarValue> dwords) =>
        Intern(kind, ScalarValueType.U32, operands: dwords);

    internal ScalarValue MemoryRead(ScalarValueKind kind, ScalarValue handle, ScalarValue offset, int memoryIndex) =>
        Intern(kind, ScalarValueType.U32, unchecked((ulong)memoryIndex), operands: [handle, offset]);

    internal ScalarValue FirstLane(ScalarValue value, ScalarValue activeMask, uint instructionAddress) =>
        Intern(ScalarValueKind.FirstLane, ScalarValueType.U32, instructionAddress, operands: [value, activeMask]);

    internal ScalarValue Phi(int block, ScalarValueType type) => Track(ScalarValue.Phi(block, type));

    internal ScalarValue Select(ScalarValue condition, ScalarValue whenTrue, ScalarValue whenFalse)
    {
        if (condition.IsConstant)
        {
            return condition.ConstantBool ? whenTrue : whenFalse;
        }

        if (ReferenceEquals(whenTrue, whenFalse))
        {
            return whenTrue;
        }

        return Intern(ScalarValueKind.Select, whenTrue.Type, operands: [condition, whenTrue, whenFalse]);
    }

    internal ScalarValue Operation(ScalarOperation operation, ScalarValueType type, params ReadOnlySpan<ScalarValue> operands)
    {
        // Some ALU identities produce a deterministic value even when the other
        // operand has no tracked provenance. This matters for descriptor setup code
        // that masks an unused or hardware-defined register before using it. Keep
        // these identities ahead of the general undefined propagation below.
        if (TryFoldWithUndefined(operation, type, operands, out var undefinedFolded))
        {
            return undefinedFolded;
        }

        foreach (var operand in operands)
        {
            if (operand.IsUndefined)
            {
                // Keep the operation shape when one input lacks provenance. The
                // runtime validator will still reject the undefined leaf, but
                // preserving the node lets later symbolic identities eliminate
                // only the bits that are provably independent of that input and
                // keeps diagnostics attached to the real instruction graph.
                return Intern(ScalarValueKind.Operation, type, operation: operation, operands: operands);
            }
        }

        // An extracted half of a constructed pair is that half; the low half of a
        // carrying add is the plain add.
        if (operation == ScalarOperation.Extract64 && operands[1].IsConstant && operands[0].Kind == ScalarValueKind.Operation)
        {
            if (operands[0].Operation == ScalarOperation.Construct64)
            {
                return operands[0].Operands[Math.Min(operands[1].ConstantU32, 1)];
            }

            if (operands[0].Operation == ScalarOperation.AddCarry32 && operands[1].ConstantU32 == 0)
            {
                return Operation(ScalarOperation.IAdd32, ScalarValueType.U32, operands[0].Operands[0], operands[0].Operands[1]);
            }

            if (operands[1].ConstantU32 == 0 && operands[0].Operation == ScalarOperation.ShiftLeft64 &&
                operands[0].Operands[1] is { IsConstant: true } count)
            {
                var shift = count.ConstantU32 & 63u;
                if (shift >= 32)
                {
                    return Constant(0u);
                }

                var low = Operation(ScalarOperation.Extract64, ScalarValueType.U32, operands[0].Operands[0], operands[1]);
                return Operation(ScalarOperation.ShiftLeft32, ScalarValueType.U32, low, Constant(shift));
            }
        }

        if (TryFold(operation, type, operands, out var folded))
        {
            return folded;
        }

        return Intern(ScalarValueKind.Operation, type, operation: operation, operands: operands);
    }

    private bool TryFoldWithUndefined(ScalarOperation operation, ScalarValueType type, ReadOnlySpan<ScalarValue> operands, out ScalarValue folded)
    {
        folded = null!;

        if (operands.Length != 2)
        {
            return false;
        }

        if (operation == ScalarOperation.And32 &&
            ((operands[0].IsConstant && operands[0].Type == ScalarValueType.U32 && operands[0].ConstantU32 == 0) ||
             (operands[1].IsConstant && operands[1].Type == ScalarValueType.U32 && operands[1].ConstantU32 == 0)))
        {
            folded = Constant(0u);
            return true;
        }

        if (operation == ScalarOperation.And64 &&
            ((operands[0].IsConstant && operands[0].Type == ScalarValueType.U64 && operands[0].ConstantU64 == 0) ||
             (operands[1].IsConstant && operands[1].Type == ScalarValueType.U64 && operands[1].ConstantU64 == 0)))
        {
            folded = Constant(0ul);
            return true;
        }

        if (operation == ScalarOperation.Or32 &&
            ((operands[0].IsConstant && operands[0].Type == ScalarValueType.U32 && operands[0].ConstantU32 == uint.MaxValue) ||
             (operands[1].IsConstant && operands[1].Type == ScalarValueType.U32 && operands[1].ConstantU32 == uint.MaxValue)))
        {
            folded = Constant(uint.MaxValue);
            return true;
        }

        if (operation == ScalarOperation.LogicalAnd &&
            ((operands[0].IsConstant && operands[0].Type == ScalarValueType.Bool && !operands[0].ConstantBool) ||
             (operands[1].IsConstant && operands[1].Type == ScalarValueType.Bool && !operands[1].ConstantBool)))
        {
            folded = Constant(false);
            return true;
        }

        if (operation == ScalarOperation.LogicalOr &&
            ((operands[0].IsConstant && operands[0].Type == ScalarValueType.Bool && operands[0].ConstantBool) ||
             (operands[1].IsConstant && operands[1].Type == ScalarValueType.Bool && operands[1].ConstantBool)))
        {
            folded = Constant(true);
            return true;
        }

        return false;
    }

    private bool TryFold(ScalarOperation operation, ScalarValueType type, ReadOnlySpan<ScalarValue> operands, out ScalarValue folded)
    {
        folded = null!;
        Span<ulong> values = stackalloc ulong[operands.Length];
        for (var index = 0; index < operands.Length; index++)
        {
            if (!operands[index].IsConstant)
            {
                return false;
            }

            values[index] = operands[index].Payload;
        }

        if (!ScalarOperationSemantics.TryEvaluate(operation, values, out var result))
        {
            return false;
        }

        folded = type switch
        {
            ScalarValueType.Bool => Constant(result != 0),
            ScalarValueType.U64 => Constant(result),
            _ => Constant((uint)result),
        };
        return true;
    }

    // Rebuilds a value with every replaced node swapped for its replacement. Phis are
    // recreated first so a cycle through them terminates.
    internal ScalarValue Substitute(ScalarValue value, IReadOnlyDictionary<ScalarValue, ScalarValue> replacements, Dictionary<ScalarValue, ScalarValue> memo)
    {
        if (replacements.TryGetValue(value, out var replacement))
        {
            return replacement;
        }

        if (memo.TryGetValue(value, out var rebuilt))
        {
            return rebuilt;
        }

        if (value.Operands.Length == 0)
        {
            memo[value] = value;
            return value;
        }

        if (value.Kind == ScalarValueKind.Phi)
        {
            var phi = Phi(value.PhiBlock, value.Type);
            memo[value] = phi;
            var phiOperands = new ScalarValue[value.Operands.Length];
            for (var index = 0; index < phiOperands.Length; index++)
            {
                phiOperands[index] = ReferenceEquals(value.Operands[index], value) ? phi : Substitute(value.Operands[index], replacements, memo);
            }

            phi.SetPhiOperands(value.PhiPredecessors, phiOperands);
            return phi;
        }

        var operands = new ScalarValue[value.Operands.Length];
        var changed = false;
        for (var index = 0; index < operands.Length; index++)
        {
            operands[index] = Substitute(value.Operands[index], replacements, memo);
            changed |= !ReferenceEquals(operands[index], value.Operands[index]);
        }

        if (!changed)
        {
            memo[value] = value;
            return value;
        }

        rebuilt = value.Kind switch
        {
            ScalarValueKind.Operation when Planning.BitScanInstructions.TryGetValue(value, out var instructionAddress) =>
                FindLowestSetBit(operands[0], instructionAddress),
            ScalarValueKind.Operation => Operation(value.Operation, value.Type, operands),
            ScalarValueKind.Select => Select(operands[0], operands[1], operands[2]),
            ScalarValueKind.FirstLane => FirstLane(operands[0], operands[1], (uint)value.Payload),
            ScalarValueKind.ScalarAddressWord or ScalarValueKind.ScalarBufferWord => MemoryRead(value.Kind, operands[0], operands[1], value.MemoryIndex),
            _ => Handle(value.Kind, operands),
        };
        memo[value] = rebuilt;
        return rebuilt;
    }

    // Every value reachable from the recorded accesses, each with the values that use it.
    internal Dictionary<ScalarValue, List<ScalarValue>> CollectUses(IEnumerable<ScalarValue> roots)
    {
        var uses = new Dictionary<ScalarValue, List<ScalarValue>>();
        var pending = new Stack<ScalarValue>(roots);
        var visited = new HashSet<ScalarValue>();
        while (pending.Count != 0)
        {
            var value = pending.Pop();
            if (!visited.Add(value))
            {
                continue;
            }

            foreach (var operand in value.Operands)
            {
                if (!uses.TryGetValue(operand, out var list))
                {
                    list = [];
                    uses[operand] = list;
                }

                list.Add(value);
                pending.Push(operand);
            }
        }

        return uses;
    }

    // Hashes select a chain only. Full metadata and operand identity comparisons
    // preserve correctness on collisions and avoid allocating anything on a hit.
    // Keep the original payload in the entry: planning can retarget a memory node.
    private ScalarValue Intern(ScalarValueKind kind, ScalarValueType type, ulong payload = 0,
        ScalarOperation operation = ScalarOperation.None, ReadOnlySpan<ScalarValue> operands = default, ulong identity = 0)
    {
        var key = InternHash(kind, type, payload, operation, operands, identity);
        var planning = Planning;
        var head = planning.Interned.TryGetValue(key, out var first) ? first : -1;
        for (var index = head; index >= 0; index = planning.InternedValues[index].Next)
        {
            var entry = planning.InternedValues[index];
            var value = entry.Value;
            if (value.Kind == kind && value.Type == type && value.Operation == operation &&
                entry.Payload == payload && entry.Identity == identity &&
                operands.SequenceEqual(value.Operands))
                return value;
        }

        var created = ScalarValue.CreateInterned(kind, type, operation, payload, operands.ToArray());
        planning.Interned[key] = planning.InternedValues.Count;
        planning.InternedValues.Add(new(created, payload, identity, head));
        planning.Values.Add(created);
        return created;
    }

    private static int InternHash(ScalarValueKind kind, ScalarValueType type, ulong payload,
        ScalarOperation operation, ReadOnlySpan<ScalarValue> operands, ulong identity)
    {
        var hash = new HashCode();
        hash.Add(kind);
        hash.Add(type);
        hash.Add(payload);
        hash.Add(operation);
        hash.Add(identity);
        foreach (var operand in operands) hash.Add(operand.Id);
        return hash.ToHashCode();
    }

    private ScalarValue Track(ScalarValue value)
    {
        Planning.Values.Add(value);
        return value;
    }
}
