// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;

namespace SharpEmu.ShaderCompiler;

/// <summary>What a host interpolant carries of one 32-bit param channel's bits.</summary>
public enum Gen5InterpolantKind : byte
{
    Float,
    HalfLow,
    HalfHigh,
    Byte0,
    Byte1,
    Byte2,
    Byte3,
    UInt,
    Int,
}

/// <summary>A host-interpolated input: param <paramref name="Location"/>'s four channels as
/// <paramref name="Kind"/> values, interpolated like the SPI_PS_INPUT_ENA barycentric
/// <paramref name="Barycentric"/> (PERSP_SAMPLE 0 ... LINEAR_CENTROID 6).</summary>
public readonly record struct Gen5Interpolant(uint Location, Gen5InterpolantKind Kind, uint Barycentric)
{
    // Set in the vertex side's encoding when the interpolant travels as four halves.
    private const uint HalvesFlag = 1u << 9;

    /// <summary>The vertex side's encoding of the param and kind (the barycentric is the pixel side's).</summary>
    public uint Encoded => (Location << 4) | (uint)Kind;

    /// <summary><see cref="Encoded"/>, and whether the interpolant travels as halves (<see cref="TravelsAsHalves"/>).</summary>
    public uint EncodedFor(ulong sampleZeroState) => Encoded | (TravelsAsHalves(sampleZeroState) ? HalvesFlag : 0);

    public static (uint Location, Gen5InterpolantKind Kind) Decode(uint encoded) =>
        ((encoded >> 4) & 0x1Fu, (Gen5InterpolantKind)(encoded & 0xFu));

    public static bool IsEncodedAsHalves(uint encoded) => (encoded & HalvesFlag) != 0;

    /// <summary>
    /// Whether the stages pass the interpolant as four f16: a half's or a byte's value is exact in one, and the hardware
    /// still interpolates it in f32. Only interpolate_at_offset rounds its result to f16, so an input read at sample 0
    /// (<paramref name="sampleZeroState"/>, PixelSampleZero) stays f32. Both stages have to decide alike: a mesh pipeline
    /// links differing types without an error and the pixel program reads garbage.
    /// </summary>
    public bool TravelsAsHalves(ulong sampleZeroState) =>
        Kind is >= Gen5InterpolantKind.HalfLow and <= Gen5InterpolantKind.Byte3 &&
        !(PixelSampleZero.InterpolatesBarycentrics(sampleZeroState) && Barycentric is 0 or 4);
}

/// <summary>After the instruction at <paramref name="Pc"/> writes VGPR <paramref name="Register"/>,
/// it holds Scale * interpolant + Offset (clamped to [0, 1] with <paramref name="Clamp"/>),
/// the interpolant being channel <paramref name="Channel"/> of param <paramref name="Location"/>'s
/// <paramref name="Kind"/> input. As an f32, or, where <paramref name="Bytes"/> names one half of the
/// register (0x3 or 0xC), as an f16 in that half beside the other one.</summary>
public readonly record struct Gen5InterpolationRewrite(
    uint Pc,
    uint Register,
    uint Location,
    uint Channel,
    Gen5InterpolantKind Kind,
    float Scale,
    float Offset,
    bool Clamp,
    uint Bytes = 0xF);

public sealed class Gen5ManualInterpolationPlan
{
    /// <summary>The input slots whose vertex values the program no longer reads: a flat input
    /// (P0, the provoking vertex) feeds whatever else they reach.</summary>
    public required uint Attributes { get; init; }

    /// <summary>Those of <see cref="Attributes"/> whose flat input the program does not read either: every value it fetches
    /// from them only feeds an interpolation the host does. The stages need not pass the param.</summary>
    public uint UnreadAttributes { get; init; }

    public required IReadOnlyList<Gen5Interpolant> Interpolants { get; init; }

    public required IReadOnlyList<Gen5InterpolationRewrite> Rewrites { get; init; }

    /// <summary>What the paired vertex stage writes (ShaderCompileRequest.VertexInterpolants).</summary>
    public uint[] EncodedInterpolants(ulong sampleZeroState)
    {
        var packed = Gen5InterpolantPacking.Pack(this, sampleZeroState);
        return Interpolants
            .Where(interpolant => !packed.Any(channel => channel.Location == interpolant.Location && channel.Kind == interpolant.Kind))
            .Select(interpolant => interpolant.EncodedFor(sampleZeroState))
            .Concat(packed.Select(static channel => channel.Encoded)).ToArray();
    }

    /// <summary>The params the program only interpolates, which can share vectors with <see cref="Interpolants"/>
    /// (Gen5InterpolantPacking).</summary>
    public IReadOnlyList<Gen5SmoothInput> SmoothInputs { get; init; } = [];

    /// <summary>The SPI_PS_INPUT_ADDR bits of the barycentrics whose I or J the program reads for something other than an
    /// interpolation: their input VGPRs have to hold them.</summary>
    public uint Barycentrics { get; init; }

    /// <summary>Some instruction reads a register that a first phase (V_INTERP_P1) was left in, on a way or in lanes the
    /// analysis finds no other value for. There it finds what the host's input leaves in the register, not the first phase:
    /// the provoking vertex's value, or nothing the program wrote where the param is not read at all. A read that can find
    /// nothing but first phases has no plan where that is known: not of an else that reads what its if replaced.</summary>
    public bool LeavesFirstPhases { get; init; }
}

/// <summary>
/// A pixel program that interpolates an input by hand reads its three vertex values
/// (V_INTERP_MOV P0/P10/P20 of a custom-interpolated slot, or P1/P2 deltas) and combines them
/// with the I/J barycentrics: P0 + I (P1 - P0) + J (P2 - P0), per f16 half, byte or f32,
/// usually through V_FMA_MIX_F32 and V_MAC_F32. Such a program needs no per-vertex values when
/// every one it reads ends up, symbolically, in that one combination of a single channel
/// (scaled and offset by constants): the host interpolates the unpacked channel itself, which
/// rounds like the guest's f32 arithmetic up to barycentric ULPs, and the result replaces the
/// guest's where the combination completes. The f16 instructions (V_INTERP_P1LL/P1LV/P2_F16) are
/// that combination of one f16 half, completed into one half of a register.
///
/// A forward dataflow over the program's control flow tracks each VGPR as a linear form over
/// the vertex values with coefficients in 1, I and J. A value written under a narrowed EXEC
/// only stands for the lanes of that EXEC (its epoch); read elsewhere it is a lane mixture.
/// Anything else a vertex value reaches (a branch, a texture address, a product of two of them,
/// a mixture) fails the plan, and the program keeps reading per-vertex values.
/// </summary>
public static class Gen5ManualInterpolation
{
    /// <summary>
    /// SHARPEMU_MANUAL_INTERP_PRECISE (on unless "0"): a partial write (an SDWA byte or word, a
    /// 16-bit result) leaves the other bytes of a vertex value, and a read of only bytes it
    /// overwrote (an SDWA source select) reads no vertex value; an image instruction reads only
    /// the address registers it uses. Off: per 16-bit half, every listed source read, as before.
    /// Process-wide; a translation records it in its cache key (<see cref="CacheIdentity"/>).
    /// </summary>
    public static bool Precise { get; set; } = PerfSwitches.Enabled("SHARPEMU_MANUAL_INTERP_PRECISE");

    /// <summary>Added to the static key of a pixel translation with host interpolants when
    /// <see cref="Precise"/> is off.</summary>
    public const uint CacheIdentity = 0x4D495031u;

    private const int VectorCount = 256;
    private const int ScalarCount = 128;
    private const uint ProvokingVertexParameter = 2;

    /// <summary>The perspective (SAMPLE, CENTER, CENTROID and the pull model) and the linear bits of SPI_PS_INPUT_ADDR.</summary>
    public const uint PerspectiveInputs = 0x0F, LinearInputs = 0x70;

    private sealed class PlanFailure(string reason, uint? pc = null) : Exception(reason)
    {
        // The program reads a first phase that nothing else can be in the register's place of (Analysis.ReadFirstPhase).
        public bool FirstPhaseAlone { get; init; }

        // The instruction that has no plan, where it is one.
        public uint? Pc => pc;
    }

    /// <summary>The plan for a pixel program, or null with the reason it reads per-vertex values.</summary>
    /// <param name="controls">SPI_PS_INPUT_CNTL per input slot (OFFSET is the param).</param>
    /// <param name="customInterpolationMask">Slots whose P10/P20 are raw vertex values.</param>
    /// <param name="inputAddress">SPI_PS_INPUT_ADDR: the layout of the input VGPRs.</param>
    /// <param name="wave32">SPI_PS_IN_CONTROL.PS_W32_EN: EXEC and the masks saved from it are single registers.</param>
    public static Gen5ManualInterpolationPlan? Analyze(
        Gen5ShaderProgram program,
        ReadOnlySpan<uint> controls,
        uint customInterpolationMask,
        uint inputAddress,
        bool wave32,
        out string reason)
    {
        // A flat slot of f16 halves has no vertex differences: its flat input gives every form's value.
        var attributes = PerVertexAttributes(program) &
            ~Gen5PixelInputMapping.FlatHalfSlots(program, controls, customInterpolationMask);
        for (var attribute = 0; attribute < Math.Min(controls.Length, 32); attribute++)
        {
            var defaults = Gen5PixelInputMapping.DefaultChannel(controls[attribute], 0).Mask;
            if (defaults == uint.MaxValue)
            {
                attributes &= ~(1u << attribute);
            }
            else if (defaults != 0 && (attributes & (1u << attribute)) != 0)
            {
                reason = $"input {attribute} reads a default value in one half";
                return null;
            }
        }

        // A smooth slot of a param a flat slot reads as well (the slots of this plan become flat): the host interpolates a
        // copy of the param for it, which replaces what its V_INTERP_P2 gives, and the slot itself shares the flat input.
        var shared = Gen5PixelInputMapping.ReadSlots(program) is var (read, provokingOnly)
            ? Gen5PixelInputMapping.SmoothSlotsSharingFlatParameter(read, provokingOnly | attributes, controls) & ~attributes
            : 0;
        if (attributes == 0 && shared == 0)
        {
            reason = "no per-vertex input";
            return null;
        }

        var locations = new uint[32];
        for (var attribute = 0; attribute < 32; attribute++)
        {
            locations[attribute] = attribute < controls.Length ? controls[attribute] & 0x1Fu : (uint)attribute;
        }

        try
        {
            var sharedRewrites = SharedSmoothRewrites(program, locations, shared, inputAddress);
            List<Gen5InterpolationRewrite> rewrites = [];
            Analysis? analysis = null;
            string? besideFirstPhases = null;
            var unread = 0u;
            if (attributes != 0)
            {
                var facts = new ProgramFacts(program, wave32);
                Analysis Create(uint[] locations, ScalarCondition[] conditions, bool firstPhases) =>
                    new(facts, locations, attributes, customInterpolationMask, inputAddress, conditions, firstPhases);
                ScalarCondition[] followed;
                try
                {
                    (analysis, followed) = AnalyzeByConditions(facts, conditions => Create(locations, conditions, firstPhases: false));
                }
                catch (PlanFailure failure) when (Precise)
                {
                    (analysis, followed) = AnalyzeBesideFirstPhases(facts, conditions => Create(locations, conditions, firstPhases: true), failure);
                    besideFirstPhases = failure.Message;
                }

                rewrites = [.. analysis.Rewrites];
                unread = UnreadAttributes(program, locations, attributes, unfed => Create(unfed, followed, besideFirstPhases is not null).Run());
            }

            var barycentrics = rewrites.Select(rewrite => (Rewrite: rewrite, Barycentric: analysis!.BarycentricOf(rewrite)))
                .Concat(sharedRewrites).ToArray();
            rewrites.AddRange(sharedRewrites.Select(static shared => shared.Rewrite));
            var interpolants = new SortedDictionary<uint, Gen5Interpolant>();
            foreach (var (rewrite, barycentric) in barycentrics)
            {
                var interpolant = new Gen5Interpolant(rewrite.Location, rewrite.Kind, barycentric);
                if (interpolants.TryGetValue(interpolant.Encoded, out var existing) && existing != interpolant)
                {
                    throw new PlanFailure($"param {rewrite.Location} {rewrite.Kind} interpolated two ways");
                }

                interpolants[interpolant.Encoded] = interpolant;
            }

            var barycentricsRead = analysis?.ReadBarycentrics ?? 0;
            if ((barycentricsRead & PerspectiveInputs) != 0 && (barycentricsRead & LinearInputs) != 0)
            {
                // MSL 3.2 has one [[barycentric_coord]] input.
                throw new PlanFailure("reads the perspective and the linear barycentrics");
            }

            reason = $"{rewrites.Count} interpolations" + (besideFirstPhases is null ? string.Empty
                : $", first phases left in registers ({besideFirstPhases})");
            return new Gen5ManualInterpolationPlan
            {
                Attributes = attributes | shared,
                UnreadAttributes = unread,
                Interpolants = [.. interpolants.Values],
                Rewrites = rewrites,
                SmoothInputs = Gen5InterpolantPacking.SmoothInputs(program, controls, customInterpolationMask, inputAddress,
                    attributes | shared),
                Barycentrics = barycentricsRead,
                LeavesFirstPhases = besideFirstPhases is not null,
            };
        }
        catch (PlanFailure failure)
        {
            reason = failure.Message;
            return null;
        }
    }

    // The values M0 can hold at each V_MOVREL*, for those it can be said of (Gen5MoveRelativeOffsets), with compares also from
    // a test of the index.
    private static IReadOnlyDictionary<uint, uint[]> RelativeOffsets(Gen5ShaderProgram program, bool wave32, bool compares)
    {
        var full = Gen5ExecFullAnalysis.Analyze(program, wave32, trackLaneSpills: true, trackWholeWave: true, singleMasks: wave32);
        var subsets = new Gen5ExecSubsetAnalysis(program, wave32, singleMasks: wave32);
        return Gen5MoveRelativeOffsets.Analyze(program, (write, read) => full.Contains(write) || subsets.Covers(write, read), selects: true, compares);
    }

    // The runs of the analysis one program may take (each a few tens of ms on the largest), where one that follows a
    // condition's outcomes apart counts for two, with two conditions for four, and so on.
    private const int MaxConditionRuns = 64;
    private const int MaxConditions = 4;

    // The analysis of the program, or where that has no plan, one that follows the two outcomes of some of its conditions
    // apart: code that writes a register where the condition holds, and reads it later where it holds, looks to the joins
    // between like a mixture of the register's values. The conditions around the read without a plan come first.
    private static (Analysis Analysis, ScalarCondition[] Conditions) AnalyzeByConditions(
        ProgramFacts facts, Func<ScalarCondition[], Analysis> create)
    {
        var runs = 0;

        (Analysis, ScalarCondition[]) Resolve(ScalarCondition[] conditions)
        {
            PlanFailure failure;
            try
            {
                runs += 1 << conditions.Length;
                return (create(conditions).Run(), conditions);
            }
            catch (PlanFailure exception)
            {
                failure = exception;
            }

            foreach (var condition in ConditionsToFollow(facts.RepeatedConditions, conditions, failure.Pc))
            {
                if (conditions.Length == MaxConditions || runs + (2 << conditions.Length) > MaxConditionRuns)
                {
                    break;
                }

                try
                {
                    return Resolve([.. conditions, condition]);
                }
                catch (PlanFailure)
                {
                    // The next one; the first failure names the program's own.
                }
            }

            throw failure;
        }

        return Resolve([]);
    }

    // The tightest region around the read first. Without one around it, whatever the program tests most.
    private static IEnumerable<ScalarCondition> ConditionsToFollow(
        List<(ScalarCondition Condition, List<(uint First, uint End)> Guarded)> repeated, ScalarCondition[] followed, uint? pc)
    {
        var others = repeated.Where(entry => !followed.Contains(entry.Condition)).Select(entry => (entry.Condition, Size: entry.Guarded
            .Where(region => pc > region.First && pc < region.End)
            .Select(static region => region.End - region.First).DefaultIfEmpty(uint.MaxValue).Min())).ToArray();
        return others.Where(static entry => entry.Size != uint.MaxValue).OrderBy(static entry => entry.Size)
            .Concat(followed.Length == 0 ? others.Where(static entry => entry.Size == uint.MaxValue).Take(8) : [])
            .Select(static entry => entry.Condition);
    }

    // The analysis of a program that reads a register a first phase was left in. The hardware interpolates in two phases, and
    // what the first gives, P0 + I (P1 - P0), has no use but the second, which takes it from the register it was put in. The
    // register is then free for another value, and where a branch or some lanes go without that one, the first phase stays: a
    // read after the join finds it only where the program has no value of its own, and uses nothing of it. (The analysis knows
    // no better where the lanes of nested ifs, or the ways of two conditions, do cover each other.) What is left there is as
    // good as the hardware's: the provoking vertex's value, which is what a first phase of a flat input gives.
    //
    // A read that finds nothing but first phases is one of the program's own, and has no plan. One that finds another value
    // only on ways that never reach it is told by following the conditions around it.
    private static (Analysis Analysis, ScalarCondition[] Conditions) AnalyzeBesideFirstPhases(
        ProgramFacts facts, Func<ScalarCondition[], Analysis> create, PlanFailure withoutThem)
    {
        var (analysis, followed) = AnalyzeByConditions(facts, create);
        foreach (var condition in followed.Length == MaxConditions ? []
            : ConditionsToFollow(facts.RepeatedConditions, followed, withoutThem.Pc).Take(8))
        {
            try
            {
                create([.. followed, condition]).Run();
            }
            catch (PlanFailure failure) when (!failure.FirstPhaseAlone)
            {
                // Following one condition more only told less of something else.
            }
        }

        return (analysis, followed);
    }

    // The slots of the plan whose param nothing reads but the interpolations it replaces: the same analysis still has a plan
    // when vertex 0's value counts as a vertex value too (Unfed), so none of it reaches anything else. All of them together
    // first, then param by param.
    private static uint UnreadAttributes(Gen5ShaderProgram program, uint[] locations, uint attributes, Action<uint[]> analyze)
    {
        uint read = 0, others = 0;
        foreach (var instruction in program.Instructions)
        {
            if (instruction.Control is not Gen5InterpolationControl { Attribute: < 32u and var attribute })
            {
                continue;
            }

            if ((attributes & (1u << (int)attribute)) != 0)
            {
                read |= 1u << (int)locations[attribute];
            }
            else
            {
                others |= 1u << (int)locations[attribute];
            }
        }

        var candidates = read & ~others;
        if (candidates == 0)
        {
            return 0;
        }

        bool Holds(uint unfed)
        {
            try
            {
                analyze([.. locations.Select(location => (unfed & (1u << (int)location)) != 0 ? location | Unfed : location)]);
                return true;
            }
            catch (PlanFailure)
            {
                return false;
            }
        }

        var unread = Holds(candidates) ? candidates : 0;
        if (unread == 0 && System.Numerics.BitOperations.PopCount(candidates) > 1)
        {
            for (var location = 0; location < 32; location++)
            {
                if ((candidates & (1u << location)) != 0 && Holds(1u << location))
                {
                    unread |= 1u << location;
                }
            }
        }

        return attributes & Enumerable.Range(0, 32).Where(attribute => (unread & (1u << (int)locations[attribute])) != 0)
            .Aggregate(0u, static (mask, attribute) => mask | (1u << attribute));
    }

    // What a scalar compare tests: the same of the same registers, until one of them is written.
    private readonly record struct ScalarCondition(string Opcode, Gen5Operand Left, Gen5Operand Right)
    {
        public static ScalarCondition? Of(Gen5ShaderInstruction instruction) =>
            instruction.Encoding == Gen5ShaderEncoding.Sopc && instruction.Opcode.StartsWith("SCmp", StringComparison.Ordinal) &&
            instruction.Opcode.EndsWith("32", StringComparison.Ordinal) && instruction.Sources is [var left, var right] &&
            IsKept(left) && IsKept(right)
                ? new ScalarCondition(instruction.Opcode, left, right)
                : null;

        // The SGPRs and VCC, which a program out of masks to keep there uses like two more of them.
        private static bool IsKept(Gen5Operand operand) =>
            operand.Kind is Gen5OperandKind.EncodedConstant or Gen5OperandKind.LiteralConstant or Gen5OperandKind.ScalarRegister &&
            (operand.Kind != Gen5OperandKind.ScalarRegister || operand.Value <= 107);

        public bool Reads(uint register) =>
            Left.Kind == Gen5OperandKind.ScalarRegister && Left.Value == register ||
            Right.Kind == Gen5OperandKind.ScalarRegister && Right.Value == register;

        // Of an instruction, the SGPRs it may write (InstructionFacts.ScalarWritesOfPairs).
        public bool EndsAt((uint Register, uint Count)[] writes)
        {
            foreach (var (register, count) in writes)
            {
                for (var offset = 0u; offset < count; offset++)
                {
                    if (Reads(register + offset))
                    {
                        return true;
                    }
                }
            }

            return false;
        }
    }

    // The conditions the program computes again without a write of their registers between, most often tested first, with the
    // code that only runs when the condition holds, or only when it does not. In the order of the instructions, which is no
    // more than a guess at which ones are worth following.
    private static List<(ScalarCondition Condition, List<(uint First, uint End)> Guarded)> RepeatedConditions(ProgramFacts facts)
    {
        var instructions = facts.Instructions;
        var found = new List<(ScalarCondition Condition, int Count, List<(uint, uint)> Guarded)>();
        foreach (var group in instructions.Select(static (instruction, index) => (Condition: ScalarCondition.Of(instruction), Index: index))
            .Where(static compare => compare.Condition is not null)
            .GroupBy(static compare => compare.Condition!.Value, static compare => compare.Index))
        {
            var compares = group.ToArray();
            var again = new SortedSet<int>();
            for (var next = 1; next < compares.Length; next++)
            {
                var written = false;
                for (var between = compares[next - 1]; between < compares[next] && !written; between++)
                {
                    written = group.Key.EndsAt(facts[between].ScalarWritesOfPairs);
                }

                if (!written)
                {
                    again.Add(compares[next - 1]);
                    again.Add(compares[next]);
                }
            }

            if (again.Count != 0)
            {
                found.Add((group.Key, again.Count, [.. again.SelectMany(index => GuardedBy(instructions, index))]));
            }
        }

        return [.. found.OrderByDescending(static entry => entry.Count).Select(static entry => (entry.Condition, entry.Guarded))];
    }

    // The code a branch on the compare's SCC jumps over, and that of its else: from the instruction before it to its end.
    private static IEnumerable<(uint First, uint End)> GuardedBy(IReadOnlyList<Gen5ShaderInstruction> instructions, int compare)
    {
        for (var index = compare + 1; index < instructions.Count; index++)
        {
            var instruction = instructions[index];
            if (Gen5IrBranchResolver.Instance.TryGetBranchTarget(instruction, out var target))
            {
                if (instruction.Opcode is not ("SCbranchScc0" or "SCbranchScc1") || target <= instruction.Pc)
                {
                    yield break;
                }

                yield return (instruction.Pc, target);
                var last = instructions.LastOrDefault(before => before.Pc < target);
                if (last is not null && last.Pc > instruction.Pc && Gen5IrBranchResolver.IsUnconditionalBranch(last) &&
                    Gen5IrBranchResolver.Instance.TryGetBranchTarget(last, out var end) && end > target)
                {
                    yield return (last.Pc, end);
                }

                yield break;
            }

            if (Gen5ReadOrderAnalysis.WritesScc(instruction) || Gen5IrBranchResolver.IsTerminator(instruction))
            {
                yield break;
            }
        }
    }

    // What the runs of the analysis ask of one program again and again (up to MaxConditionRuns of them, and a loop's
    // instructions many times in each), worked out once. For one thread.
    private sealed class ProgramFacts
    {
        private readonly InstructionFacts?[] _facts;
        private readonly Lazy<IReadOnlyDictionary<uint, uint[]>> _relativeOffsets, _testedOffsets;
        private List<(ScalarCondition Condition, List<(uint First, uint End)> Guarded)>? _repeatedConditions;

        public ProgramFacts(Gen5ShaderProgram program, bool wave32)
        {
            Instructions = program.Instructions;
            Wave32 = wave32;
            _facts = new InstructionFacts?[Instructions.Count];
            _relativeOffsets = new(() => Gen5ManualInterpolation.RelativeOffsets(program, wave32, compares: false));
            _testedOffsets = new(() => Gen5ManualInterpolation.RelativeOffsets(program, wave32, compares: true));
            IndexByPc = new Dictionary<uint, int>(Instructions.Count);
            for (var index = 0; index < Instructions.Count; index++)
            {
                IndexByPc[Instructions[index].Pc] = index;
            }

            // With the sections that turn every lane on for a reduction over the wave, whatever EXEC was.
            ExecFullPcs = Gen5ExecFullAnalysis.Analyze(program, wave32, trackLaneSpills: false, trackWholeWave: true);
        }

        public IReadOnlyList<Gen5ShaderInstruction> Instructions { get; }

        public bool Wave32 { get; }

        public Dictionary<uint, int> IndexByPc { get; }

        public IReadOnlySet<uint> ExecFullPcs { get; }

        public IReadOnlyDictionary<uint, uint[]> RelativeOffsets => _relativeOffsets.Value;

        // Also those a test of the index bounds.
        public IReadOnlyDictionary<uint, uint[]> TestedOffsets => _testedOffsets.Value;

        public List<(ScalarCondition Condition, List<(uint First, uint End)> Guarded)> RepeatedConditions =>
            _repeatedConditions ??= Gen5ManualInterpolation.RepeatedConditions(this);

        // States no run needs any more, for the next ones: a state is some 9 KB, and a run makes one per block it passes.
        public Stack<State> SpareStates { get; } = new();

        public InstructionFacts this[int index] => _facts[index] ??= new InstructionFacts(Instructions[index], this);
    }

    // The SGPR ranges an instruction may write, but for EXEC. Every listed register is written; a 64-bit scalar result also
    // the next one. A scalar load lists each register it loads.
    private static IEnumerable<(uint Register, uint Count)> ScalarWrites(Gen5ShaderInstruction instruction, uint maskRegisters)
    {
        var opcode = instruction.Opcode;
        // A V_CMPX writes EXEC only, whatever SGPR its encoding names.
        var exchanges = opcode.StartsWith("VCmpx", StringComparison.Ordinal);
        var scalarDestination = exchanges ? null : instruction.Control switch
        {
            Gen5Vop3Control control => control.ScalarDestination,
            Gen5SdwaControl control => control.ScalarDestination,
            _ => null,
        };
        if (scalarDestination is { } mask)
        {
            yield return (mask, maskRegisters);
        }
        else if (!exchanges && Gen5SourceOperands.WritesVccUnnamed(instruction))
        {
            yield return (106, maskRegisters);
        }

        if (instruction.Control is Gen5ScalarMemoryControl load &&
            instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister } first, ..])
        {
            yield return (first.Value, load.DestinationCount);
        }

        // S_BITREPLICATE_B64_B32 names its result first.
        var wide = opcode.StartsWith('S') && instruction.Control is not Gen5ScalarMemoryControl &&
            System.Text.RegularExpressions.Regex.IsMatch(opcode, "[BIU]64(B32)?$");
        foreach (var destination in instruction.Destinations)
        {
            if (destination.Kind == Gen5OperandKind.ScalarRegister)
            {
                yield return (destination.Value, wide ? 2u : 1u);
            }
        }
    }

    // What replaces the smooth slots' interpolations (Gen5PixelInputMapping.SmoothSlotsSharingFlatParameter): after each
    // V_INTERP_P2_F32, the same channel of the host's interpolation of the param. A P1 result no P2 completes, or modified
    // I/J, has no such value.
    private static List<(Gen5InterpolationRewrite Rewrite, uint Barycentric)> SharedSmoothRewrites(
        Gen5ShaderProgram program, uint[] locations, uint slots, uint inputAddress)
    {
        var rewrites = new List<(Gen5InterpolationRewrite, uint)>();
        if (slots == 0)
        {
            return rewrites;
        }

        var open = new HashSet<(uint Slot, uint Channel, uint Register)>();
        var completed = new HashSet<(uint Slot, uint Channel, uint Register)>();
        foreach (var instruction in program.Instructions)
        {
            if (instruction.Control is not Gen5InterpolationControl control || control.Attribute >= 32u ||
                (slots & (1u << (int)control.Attribute)) == 0)
            {
                continue;
            }

            if (control.Modifiers is not null || instruction.Opcode is not ("VInterpP1F32" or "VInterpP2F32") ||
                instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } destination, ..] ||
                instruction.Sources is not [{ Kind: Gen5OperandKind.VectorRegister } weight, ..])
            {
                throw new PlanFailure($"{instruction.Opcode} at 0x{instruction.Pc:X} of a param a flat slot shares");
            }

            var pair = (control.Attribute, control.Channel, destination.Value);
            if (instruction.Opcode == "VInterpP1F32")
            {
                open.Add(pair);
                continue;
            }

            completed.Add(pair);
            var barycentric = Gen5PixelInputMapping.BarycentricOfRegister(inputAddress, weight.Value) ??
                throw new PlanFailure($"computed barycentric at 0x{instruction.Pc:X} of a param a flat slot shares");
            rewrites.Add((new Gen5InterpolationRewrite(instruction.Pc, destination.Value, locations[control.Attribute],
                control.Channel, Gen5InterpolantKind.Float, 1f, 0f, false), (uint)barycentric));
        }

        return open.IsSubsetOf(completed)
            ? rewrites
            : throw new PlanFailure("a V_INTERP_P1 result read alone, of a param a flat slot shares");
    }

    // The slots read per vertex: as Gen5PixelInputMapping.PerVertexParameterMask decides,
    // per slot rather than per param.
    private static uint PerVertexAttributes(Gen5ShaderProgram program)
    {
        uint needsVertices = 0;
        uint otherThanP0 = 0;
        foreach (var instruction in program.Instructions)
        {
            if (instruction.Control is not Gen5InterpolationControl control || control.Attribute >= 32u)
            {
                continue;
            }

            var bit = 1u << (int)control.Attribute;
            if (instruction.Opcode is "VInterpMovF32" or "VInterpP1llF16" or "VInterpP1lvF16" or "VInterpP2F16" ||
                control.Modifiers is { } modifiers && ((modifiers.AbsoluteMask | modifiers.NegateMask) & 0x6u) != 0)
            {
                needsVertices |= bit;
            }

            if (instruction.Opcode != "VInterpMovF32" || control.Parameter != ProvokingVertexParameter)
            {
                otherThanP0 |= bit;
            }
        }

        return needsVertices & otherThanP0;
    }

    // ---- symbolic values ----

    private enum Tag : byte
    {
        // Anything that is the same whether or not the program reads per-vertex values.
        Opaque,
        // A lane mixture that involves a vertex value.
        Poison,
        // Known 32-bit contents (a literal or SGPR constant moved in).
        Bits,
        // An inline constant operand, whose value is the same in f32 and f16 contexts.
        Inline,
        // One vertex's raw 32-bit param channel (V_INTERP_MOV of a custom slot, or P0).
        Raw,
        // A sum of coefficient * term.
        Linear,
    }

    // What the lanes of a register hold, together.
    [Flags]
    private enum Content : ushort
    {
        Nothing = 0,
        // Anything but the two below.
        Other = 1,
        // What a first phase of an interpolation gave (Value.FirstPhase).
        FirstPhase = 2,
        // Any other value of the vertices.
        VertexValue = 4,
        // From here up a bit for each slot of barycentrics, for a value of those alone: with the slot's input VGPRs holding
        // them (Gen5ManualInterpolationPlan.Barycentrics), every register has what the program put there.
        FirstBarycentrics = 8,
    }

    private const int BarycentricsShift = 3;

    // Marks the param of a location no flat input feeds: vertex 0's value counts as one the program must not read.
    private const uint Unfed = 1u << 5;

    // Vertex -1 is the constant term.
    private readonly record struct Basis(int Vertex, uint Location, uint Channel, Gen5InterpolantKind Kind) : IComparable<Basis>
    {
        public static readonly Basis One = new(-1, 0, 0, Gen5InterpolantKind.Float);

        public bool SameValue(Basis other) =>
            Location == other.Location && Channel == other.Channel && Kind == other.Kind;

        public int CompareTo(Basis other)
        {
            var order = Vertex.CompareTo(other.Vertex);
            if (order == 0)
            {
                order = Location.CompareTo(other.Location);
            }

            if (order == 0)
            {
                order = Channel.CompareTo(other.Channel);
            }

            return order != 0 ? order : Kind.CompareTo(other.Kind);
        }
    }

    // A coefficient: C + I * barycentric I + J * barycentric J.
    private readonly record struct Poly(double C, double I, double J)
    {
        public bool IsZero => C == 0 && I == 0 && J == 0;

        public bool HasBarycentric => I != 0 || J != 0;

        public static Poly operator +(Poly left, Poly right) => new(left.C + right.C, left.I + right.I, left.J + right.J);

        public Poly Scale(double factor) => new(C * factor, I * factor, J * factor);

        public static Poly Multiply(Poly left, Poly right)
        {
            if (left.HasBarycentric && right.HasBarycentric)
            {
                throw new PlanFailure("barycentric product");
            }

            return left.HasBarycentric ? left.Scale(right.C) : right.Scale(left.C);
        }
    }

    private sealed class Value : IEquatable<Value>
    {
        public static readonly Value Opaque = new(Tag.Opaque);
        public static readonly Value Poison = new(Tag.Poison) { Parts = Content.VertexValue };

        private Value(Tag tag) => Tag = tag;

        public Tag Tag { get; private init; }
        public uint Bits { get; private init; }
        public double Number { get; private init; }
        public int Vertex { get; private init; }
        // The bytes of a raw value, or of a lane mixture, still in the register (bit n: byte n):
        // a partial write (an SDWA byte or word, a 16-bit result) replaces the others with a
        // value that is the same whether or not the program reads per-vertex values.
        public uint Bytes { get; private init; } = 0xF;
        public uint Location { get; private init; }
        public uint Channel { get; private init; }
        public (Basis Basis, Poly Coefficient)[] Terms { get; private init; } = [];
        public int Barycentric { get; private init; } = -1;

        // The result of a first phase as its instruction gave it. Only where the analysis goes on beside them
        // (AnalyzeBesideFirstPhases).
        private bool FirstPhase { get; init; }

        // What a lane mixture is of.
        private Content Parts { get; init; }

        // P0 + I P10 of one channel and nothing else. Any other sum the first phase's instruction can make (with J, with a weight
        // the program worked out, without P0) is a value of the program's own, which it may well read.
        public bool IsFirstPhase => Tag == Tag.Linear && Barycentric >= 0 &&
            Terms is [{ Basis: { Vertex: 0 } first } start, { Basis: { Vertex: 1 } second } step] && first.SameValue(second) &&
            start.Coefficient == new Poly(1, -1, 0) && step.Coefficient == new Poly(0, 1, 0);

        public Value AsFirstPhase() => new(Tag.Linear) { Terms = Terms, Barycentric = Barycentric, FirstPhase = true };

        // What a register holds that has these in some lanes each, or on some ways.
        public static Value MixtureOf(Content content) =>
            (content & Content.VertexValue) != 0 ? Poison
            : BarycentricsOf(content) is not 0 and var slots ? new(Tag.Poison) { Parts = (Content)(slots << BarycentricsShift) }
            : content == Content.FirstPhase ? new(Tag.Poison) { Parts = Content.FirstPhase }
            : Opaque;

        public Content Holds => !Dependent ? Content.Other
            : Tag == Tag.Poison ? Parts
            : FirstPhase ? Content.FirstPhase
            : IsOfBarycentricsOnly ? (Content)((uint)Content.FirstBarycentrics << Barycentric)
            : Content.VertexValue;

        // The slots of the barycentrics among it, as Gen5ManualInterpolationPlan.Barycentrics has them.
        public static uint BarycentricsOf(Content content) => (uint)content >> BarycentricsShift;

        // A mixture for every lane, whatever EXEC wrote it.
        public bool IsWholePoison => Tag == Tag.Poison && Bytes == 0xF && Parts == Content.VertexValue;

        public static Value OfBits(uint bits) => new(Tag.Bits) { Bits = bits };

        public static Value OfInline(double number) => new(Tag.Inline) { Number = number };

        public static Value OfRaw(int vertex, uint location, uint channel) =>
            new(Tag.Raw) { Vertex = vertex, Location = location, Channel = channel };

        // What is left after a write of the bytes in the mask: the raw value's other bytes, or
        // any other vertex value's other bytes as a lane mixture (no arithmetic reads part of one).
        public Value WithoutBytes(uint written)
        {
            if (!Dependent && Tag != Tag.Raw)
            {
                return Opaque;
            }

            if (!Precise && Tag != Tag.Raw)
            {
                return Poison;
            }

            var bytes = (Tag is Tag.Raw or Tag.Poison ? Bytes : 0xFu) & ~written;
            if (bytes == 0)
            {
                return Precise || !Dependent ? Opaque : Poison;
            }

            return Tag == Tag.Raw
                ? new Value(Tag.Raw) { Vertex = Vertex, Location = Location, Channel = Channel, Bytes = bytes }
                : new Value(Tag.Poison) { Bytes = bytes, Parts = Holds };
        }

        // Whether reading the bytes in the mask reads a vertex value: of a raw value or a lane
        // mixture, only its bytes still in the register do.
        public bool DependentIn(uint read) =>
            Dependent && (!Precise || Tag is not (Tag.Raw or Tag.Poison) || (Bytes & read) != 0);

        public static Value Constant(double number) => OfTerms([(Basis.One, new Poly(number, 0, 0))], -1);

        public static Value OfTerms(IEnumerable<(Basis Basis, Poly Coefficient)> terms, int barycentric)
        {
            var merged = new SortedDictionary<Basis, Poly>();
            foreach (var (basis, coefficient) in terms)
            {
                merged[basis] = merged.TryGetValue(basis, out var existing) ? existing + coefficient : coefficient;
            }

            var kept = merged.Where(term => !term.Value.IsZero).Select(term => (term.Key, term.Value)).ToArray();
            return new Value(Tag.Linear)
            {
                Terms = kept,
                Barycentric = kept.Any(term => term.Value.HasBarycentric) ? barycentric : -1,
            };
        }

        // Differs when the program reads its pixel inputs per vertex or not: it reads a
        // vertex other than the provoking one (or that one, of a param no input feeds) or the I/J barycentrics.
        public bool Dependent => Tag switch
        {
            Tag.Poison => true,
            Tag.Raw => IsVertexValue(Vertex, Location),
            Tag.Linear => HasVertexTerm(),
            _ => false,
        };

        private bool HasVertexTerm()
        {
            foreach (var (basis, coefficient) in Terms)
            {
                if (IsVertexValue(basis.Vertex, basis.Location) || coefficient.HasBarycentric)
                {
                    return true;
                }
            }

            return false;
        }

        private static bool IsVertexValue(int vertex, uint location) => vertex > 0 || vertex == 0 && (location & Unfed) != 0;

        // Made of nothing but the I/J barycentrics and constants: the registers hold it when the input VGPRs hold I and J.
        public bool IsOfBarycentricsOnly => Tag == Tag.Linear && Barycentric >= 0 && IsScalar;

        public bool IsScalar => Tag == Tag.Linear && Terms.All(term => term.Basis.Vertex < 0);

        // True for a known number without barycentrics.
        public bool TryGetConstant(out double number)
        {
            number = 0;
            if (Tag != Tag.Linear || Terms.Length > 1 ||
                Terms.Length == 1 && (Terms[0].Basis.Vertex >= 0 || Terms[0].Coefficient.HasBarycentric))
            {
                return false;
            }

            number = Terms.Length == 0 ? 0 : Terms[0].Coefficient.C;
            return true;
        }

        public bool Equals(Value? other) => ReferenceEquals(this, other) ||
            other is not null && Tag == other.Tag && Bits == other.Bits && Number.Equals(other.Number) &&
            Vertex == other.Vertex && Location == other.Location && Channel == other.Channel && Bytes == other.Bytes &&
            Barycentric == other.Barycentric && FirstPhase == other.FirstPhase && Parts == other.Parts &&
            Terms.AsSpan().SequenceEqual(other.Terms);

        public override bool Equals(object? obj) => Equals(obj as Value);

        public override int GetHashCode() => HashCode.Combine(Tag, Bits, Vertex, Location, Channel, Terms.Length);
    }

    private sealed class State
    {
        public const int NoEpoch = -1;

        public readonly Value[] Vectors = new Value[VectorCount];
        // The EXEC epoch each VGPR was written in (0: a full EXEC).
        public readonly int[] Epochs = new int[VectorCount];
        // What the lanes outside a VGPR's epoch may still hold of a vertex value (Nothing: none do).
        public readonly Content[] Shadows = new Content[VectorCount];
        // The widest EXEC epoch known in whose lanes each VGPR holds no vertex value (NoEpoch: none). A default written
        // before a narrower EXEC refines it leaves the whole of its own epoch free of one.
        public readonly int[] Plain = new int[VectorCount];
        // An epoch whose lanes outside the current EXEC hold no vertex value in each VGPR (NoEpoch: none known). A loop that
        // drops lanes has it at its head: all the lanes come there at first, and one that left was given another value in
        // the turns it ran. Known from a join to the next write of EXEC.
        public readonly int[] PlainOutside = new int[VectorCount];
        public readonly uint?[] Scalars = new uint?[ScalarCount];
        // What each SGPR pair (by its low register) is known to hold of EXEC.
        public readonly ExecFact?[] Facts = new ExecFact?[ScalarCount];
        // The same for the masks a wave32 keeps in lanes of a VGPR (V_WRITELANE_B32), in the order of register and lane.
        // Never changed in place.
        public LaneMask[] LaneMasks = [];
        public int Epoch;
        // Epochs whose lanes include all of the current EXEC.
        public int[] Within = [];
        public ExecRest? Rest;
        // SCC, where it is a condition whose outcomes are followed apart.
        public bool? Condition;
        // Of those conditions (a bit each), the ones tested since their registers were last written, and which of them held.
        public int Tested, Held;
        // Epochs without a lane on this path, which a branch on EXECZ showed.
        public int[] Void = [];

        // No lane runs what follows.
        public bool Empty => Void.Length != 0 && (Void.AsSpan().Contains(Epoch) || Within.AsSpan().ContainsAny(Void));

        // Nothing comes here: the program starts with a lane.
        public bool Unreachable => Void.Length != 0 && Void.AsSpan().Contains(0);

        public void CopyTo(State copy)
        {
            Vectors.AsSpan().CopyTo(copy.Vectors);
            Epochs.AsSpan().CopyTo(copy.Epochs);
            Shadows.AsSpan().CopyTo(copy.Shadows);
            Plain.AsSpan().CopyTo(copy.Plain);
            PlainOutside.AsSpan().CopyTo(copy.PlainOutside);
            Scalars.AsSpan().CopyTo(copy.Scalars);
            Facts.AsSpan().CopyTo(copy.Facts);
            copy.LaneMasks = LaneMasks;
            copy.Epoch = Epoch;
            copy.Within = Within;
            copy.Rest = Rest;
            copy.Void = Void;
            copy.Condition = Condition;
            copy.Tested = Tested;
            copy.Held = Held;
        }

        // All a VGPR may hold in any lane, the current EXEC's or not.
        public Content InAnyLane(int register) => Vectors[register].Holds | Shadows[register] |
            (Epochs[register] != 0 && Shadows[register] == Content.Nothing ? Content.Other : Content.Nothing);

        public bool Covers(int epoch) => epoch == 0 || epoch == Epoch || Within.Contains(epoch);

        // The epochs without a lane when the current EXEC has none. If an else has none and its if had none, neither has the
        // EXEC around them.
        public int[] VoidWithoutLanes()
        {
            var epochs = Union(Void, [Epoch]);
            return Rest is { } rest && rest.Taken.Any(epochs.Contains) ? Union(epochs, [rest.Whole]) : epochs;
        }

        // The register's Plain once no lane of the current EXEC holds a vertex value in it: they were just given another
        // value, or there are none. With the lanes an if took free of one as well, so are all lanes of the EXEC around the
        // if and its else.
        public int PlainHere(int register) =>
            Covers(Plain[register]) ? Plain[register]
            : Covers(PlainOutside[register]) ? PlainOutside[register]
            : Rest is { } rest && rest.Taken.Contains(Plain[register]) ? rest.Whole
            : Epoch;
    }

    // What the mask in one lane of a VGPR is known to hold of EXEC, and the SGPR that holds the same mask (-1: none known).
    private sealed record LaneMask(int Register, uint Lane, ExecFact Fact, int Copy)
    {
        public static LaneMask[] Common(LaneMask[] left, LaneMask[] right) => ReferenceEquals(left, right) ? left :
        [
            .. from one in left
               join other in right on (one.Register, one.Lane) equals (other.Register, other.Lane)
               let both = ExecFact.Common(one.Fact, other.Fact)
               where both is not null
               select one with { Fact = both, Copy = one.Copy == other.Copy ? one.Copy : -1 },
        ];

        public static LaneMask[] Without(LaneMask[] masks, uint register) =>
            Array.Exists(masks, mask => mask.Register == register) ? Array.FindAll(masks, mask => mask.Register != register) : masks;

        // The SGPR was written.
        public static LaneMask[] WithoutCopy(LaneMask[] masks, int copy) => Array.Exists(masks, mask => mask.Copy == copy)
            ? Array.ConvertAll(masks, mask => mask.Copy == copy ? mask with { Copy = -1 } : mask) : masks;

        // The lane was just written from the SGPR, or read into it.
        public static LaneMask[] With(LaneMask[] masks, uint register, uint lane, ExecFact? fact, uint copy) =>
        [
            .. masks.Where(mask => mask.Register != register || mask.Lane != lane)
                .Append(new LaneMask((int)register, lane, fact ?? new ExecFact(-1, []), copy < ScalarCount && copy != 126 ? (int)copy : -1))
                .OrderBy(static mask => (mask.Register, mask.Lane)),
        ];
    }

    // An EXEC that has the lanes of epoch Whole except those of a mask inside each epoch of Taken: the EXEC of an else.
    private sealed record ExecRest(int[] Taken, int Whole)
    {
        public bool Equals(ExecRest? other) =>
            other is not null && Whole == other.Whole && Taken.AsSpan().SequenceEqual(other.Taken);

        public override int GetHashCode() => HashCode.Combine(Whole, Taken.Length);
    }

    // A mask equal to the EXEC of epoch Exact (or -1), inside the EXEC of every epoch in Within.
    private sealed record ExecFact(int Exact, int[] Within, ExecRest? Rest = null)
    {
        public int[] Containing => Exact < 0 ? Within : Union(Within, [Exact]);

        // What holds of a mask that is one or the other, by the path taken: a mask of live lanes a discard on one of them
        // narrowed is still inside the EXECs both were inside. An epoch of a loop's body names other lanes in every turn,
        // but the way into the loop has none of them, so the join at its head leaves it out.
        public static ExecFact? Common(ExecFact? left, ExecFact? right)
        {
            if (left is null || right is null)
            {
                return null;
            }

            if (left.Equals(right))
            {
                return left;
            }

            if (left.Exact >= 0 && left.Exact == right.Exact)
            {
                return new ExecFact(left.Exact, Intersect(left.Within, right.Within), Equals(left.Rest, right.Rest) ? left.Rest : null);
            }

            return Intersect(left.Containing, right.Containing) is { Length: > 0 } both ? new ExecFact(-1, both) : null;
        }

        public bool Equals(ExecFact? other) =>
            other is not null && Exact == other.Exact && Within.AsSpan().SequenceEqual(other.Within) && Equals(Rest, other.Rest);

        public override int GetHashCode() => HashCode.Combine(Exact, Within.Length);
    }

    // Sets of epochs, in ascending order and never changed in place.
    private static int[] Union(int[] left, int[] right) =>
        right.Length == 0 || ReferenceEquals(left, right) ? left
        : left.Length == 0 ? right
        : left.Union(right).Order().ToArray();

    private static int[] Intersect(int[] left, int[] right) =>
        left.Length == 0 || ReferenceEquals(left, right) ? left
        : right.Length == 0 ? right
        : left.Intersect(right).Order().ToArray();

    private static int[] Without(int[] epochs, int epoch) =>
        epochs.AsSpan().Contains(epoch) ? Array.FindAll(epochs, value => value != epoch) : epochs;

    // What the instruction does by its encoding alone. Several of these answers take a search through the opcode's name.
    private sealed class InstructionFacts
    {
        private readonly uint[] _readBytes;

        public InstructionFacts(Gen5ShaderInstruction instruction, ProgramFacts program)
        {
            var opcode = instruction.Opcode;
            ExecFull = program.ExecFullPcs.Contains(instruction.Pc);
            MovesUnfollowed = opcode.StartsWith("SMovrel", StringComparison.Ordinal) || opcode.StartsWith("VSwaprel", StringComparison.Ordinal);
            MovesRelative = opcode.StartsWith("VMovrel", StringComparison.Ordinal);
            WritesScc = Gen5ReadOrderAnalysis.WritesScc(instruction);
            WritesExec = Analysis.WritesExec(instruction);
            ReadsDestination = Analysis.ReadsDestination(instruction);
            Accumulates = Analysis.AccumulatesIntoDestination(instruction);
            WrittenBytes = Analysis.WrittenBytes(instruction);
            ScalarDestination = instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ScalarCount } scalar] ? scalar.Value : null;
            ScalarWritesOfPairs = [.. Gen5ManualInterpolation.ScalarWrites(instruction, maskRegisters: 2)];
            ScalarWrites = program.Wave32 ? [.. Gen5ManualInterpolation.ScalarWrites(instruction, maskRegisters: 1)] : ScalarWritesOfPairs;
            ControlSources = [.. Analysis.ControlSourceRegisters(instruction)];
            var (start, count, maybe) = Gen5WaveLaneLocalAnalysis.WrittenVectorRange(instruction);
            VectorsWritten = Analysis.MayLeaveLanes(instruction) ? (start, 0, count + maybe) : (start, count, maybe);
            _readBytes = new uint[instruction.Sources.Count];
            for (var index = 0; index < _readBytes.Length; index++)
            {
                _readBytes[index] = Analysis.ReadBytes(instruction, index);
            }
        }

        public bool ExecFull { get; }

        // S_MOVREL* and V_SWAPREL*, which have no plan, and V_MOVREL*.
        public bool MovesUnfollowed { get; }

        public bool MovesRelative { get; }

        public bool WritesScc { get; }

        public bool WritesExec { get; }

        public bool ReadsDestination { get; }

        public bool Accumulates { get; }

        public uint WrittenBytes { get; }

        // Its only destination, where that is an SGPR.
        public uint? ScalarDestination { get; }

        // The SGPRs it may write, with one for a mask in a wave32, or two.
        public (uint Register, uint Count)[] ScalarWrites { get; }

        public (uint Register, uint Count)[] ScalarWritesOfPairs { get; }

        public uint[] ControlSources { get; }

        // The VGPRs it writes, and those after them it may.
        public (int Start, int Count, int Maybe) VectorsWritten { get; }

        public uint ReadBytes(int source) => _readBytes[source];
    }

    private sealed class Analysis
    {
        private readonly ProgramFacts _facts;
        private readonly IReadOnlyList<Gen5ShaderInstruction> _instructions;
        private readonly uint[] _locations;
        private readonly uint _attributes;
        private readonly uint _custom;
        private readonly uint _inputAddress;
        private readonly bool _wave32;
        // The results of first phases are told from the other vertex values (AnalyzeBesideFirstPhases).
        private readonly bool _firstPhases;
        // The register reads that find nothing but such results in one of the states, and those that find another value.
        private readonly HashSet<(uint Pc, int Register)> _firstPhaseReads = [], _otherReads = [];
        // The conditions whose outcomes are followed apart: which one (its bit) each compare tests, and which ones each write
        // of an SGPR ends.
        private readonly Dictionary<uint, int> _tests = [], _ends = [];
        // Of the instruction being transferred.
        private InstructionFacts _now = null!;
        private readonly Dictionary<(uint Pc, uint Register), int> _barycentrics = [];
        private List<(Gen5InterpolationRewrite Rewrite, int Barycentric)>? _found;

        public Analysis(ProgramFacts facts, uint[] locations, uint attributes, uint custom, uint inputAddress,
            ScalarCondition[] conditions, bool firstPhases)
        {
            _facts = facts;
            _instructions = facts.Instructions;
            for (var at = 0; conditions.Length != 0 && at < _instructions.Count; at++)
            {
                var instruction = _instructions[at];
                if (ScalarCondition.Of(instruction) is { } tested && Array.IndexOf(conditions, tested) is >= 0 and var index)
                {
                    _tests.Add(instruction.Pc, 1 << index);
                }

                var writes = facts[at].ScalarWritesOfPairs;
                var ends = 0;
                for (var bit = 0; bit < conditions.Length && writes.Length != 0; bit++)
                {
                    ends |= conditions[bit].EndsAt(writes) ? 1 << bit : 0;
                }

                if (ends != 0)
                {
                    _ends.Add(instruction.Pc, ends);
                }
            }

            _firstPhases = firstPhases;
            _locations = locations;
            _attributes = attributes;
            _custom = custom;
            _inputAddress = inputAddress;
            _wave32 = facts.Wave32;
        }

        public IReadOnlyList<Gen5InterpolationRewrite> Rewrites { get; private set; } = [];

        public uint ReadBarycentrics { get; private set; }

        public uint BarycentricOf(Gen5InterpolationRewrite rewrite) =>
            (uint)_barycentrics[(rewrite.Pc, rewrite.Register)];

        public Analysis Run()
        {
            if (_instructions.Count == 0)
            {
                throw new PlanFailure("empty program");
            }

            var states = new SortedDictionary<(int Tested, int Held), State>?[_instructions.Count];
            try
            {
                return Run(states);
            }
            finally
            {
                foreach (var known in states)
                {
                    foreach (var state in known?.Values ?? Enumerable.Empty<State>())
                    {
                        Discard(state);
                    }
                }
            }
        }

        // A state to be filled whole (CopyTo, Merge).
        private State NewState() => _facts.SpareStates.TryPop(out var spare) ? spare : new State();

        // Nothing refers to the state any more.
        private void Discard(State state) => _facts.SpareStates.Push(state);

        private State Copy(State state)
        {
            var copy = NewState();
            state.CopyTo(copy);
            return copy;
        }

        private Analysis Run(SortedDictionary<(int Tested, int Held), State>?[] states)
        {
            var instructions = _instructions;
            var indexByPc = _facts.IndexByPc;
            // Only the state at the start of each basic block is kept: the ones inside follow from it, and a state is 256
            // registers wide. Paths with other outcomes of a condition have one each.
            var starts = BlockStarts(indexByPc);
            states[0] = new() { [(0, 0)] = EntryState() };
            // In program order: a block after a join waits for the ways into it, which come before it but for a loop's.
            var pending = new SortedSet<(int Start, (int, int) Outcomes)> { (0, (0, 0)) };
            var budget = instructions.Count * 64;
            while (pending.Count != 0)
            {
                var block = pending.Min;
                pending.Remove(block);
                var end = Copy(states[block.Start]![block.Outcomes]);
                var last = TransferBlock(block.Start, starts, end);
                budget -= last - block.Start + 1;
                if (budget < 0)
                {
                    throw new PlanFailure("no fixed point");
                }

                if (end.Unreachable)
                {
                    Discard(end);
                    continue;
                }

                foreach (var output in Outcomes(instructions[last], end))
                {
                    // No stored state is written in place (a block works on a clone, a join builds a new one), so the first
                    // successor without a state takes the output itself rather than a second copy.
                    var outcomes = (output.Tested, output.Held);
                    var outputStored = false;
                    foreach (var (successor, withoutLanes) in Successors(instructions[last], last, indexByPc, output.Condition))
                    {
                        var known = states[successor] ??= [];
                        var existing = known.GetValueOrDefault(outcomes);
                        State merged;
                        if (withoutLanes)
                        {
                            merged = Copy(output);
                            merged.Void = output.VoidWithoutLanes();
                            if (merged.Unreachable)
                            {
                                Discard(merged);
                                continue;
                            }

                            if (existing is not null)
                            {
                                var incoming = merged;
                                merged = Merge(existing, incoming, instructions[successor].Pc);
                                Discard(incoming);
                            }
                        }
                        else if (existing is not null)
                        {
                            merged = Merge(existing, output, instructions[successor].Pc);
                        }
                        else if (!outputStored)
                        {
                            merged = output;
                            outputStored = true;
                        }
                        else
                        {
                            merged = Copy(output);
                        }

                        if (existing is not null && SameState(existing, merged))
                        {
                            Discard(merged);
                        }
                        else
                        {
                            known[outcomes] = merged;
                            if (existing is not null)
                            {
                                Discard(existing);
                            }

                            pending.Add((successor, outcomes));
                        }
                    }

                    if (!outputStored)
                    {
                        Discard(output);
                    }
                }
            }

            // The rewrites, from each block's fixed-point input.
            ReadBarycentrics = 0;
            List<Gen5InterpolationRewrite> rewrites = [];
            for (var index = 0; index < instructions.Count; index++)
            {
                if (states[index] is { Count: > 0 } known)
                {
                    foreach (var (rewrite, barycentric) in BlockRewrites(index, starts, known.Values))
                    {
                        rewrites.Add(rewrite);
                        _barycentrics[(rewrite.Pc, rewrite.Register)] = barycentric;
                    }
                }
            }

            foreach (var (pc, register) in _firstPhaseReads.Except(_otherReads).Order())
            {
                throw new PlanFailure($"{instructions[indexByPc[pc]].Opcode} at 0x{pc:X} reads the first phase in v{register}", pc)
                {
                    FirstPhaseAlone = true,
                };
            }

            Rewrites = rewrites;
            return this;
        }

        // What lanes run after either outcome of a condition is the same code, so it has to be rewritten alike; what they run
        // after one of them is rewritten for that one.
        private List<(Gen5InterpolationRewrite Rewrite, int Barycentric)> BlockRewrites(
            int start, bool[] starts, IReadOnlyCollection<State> states)
        {
            List<(Gen5InterpolationRewrite Rewrite, int Barycentric)> rewrites = [];
            var reached = new HashSet<uint>();
            foreach (var state in states)
            {
                _found = [];
                var here = new HashSet<uint>();
                TransferBlock(start, starts, state, here);
                foreach (var pc in here.Where(reached.Contains))
                {
                    if (!rewrites.Where(entry => entry.Rewrite.Pc == pc).SequenceEqual(_found.Where(entry => entry.Rewrite.Pc == pc)))
                    {
                        throw new PlanFailure($"a value at 0x{pc:X} depends on a condition");
                    }
                }

                rewrites.RemoveAll(entry => here.Contains(entry.Rewrite.Pc) && !reached.Contains(entry.Rewrite.Pc));
                rewrites.AddRange(_found.Where(entry => !reached.Contains(entry.Rewrite.Pc) &&
                    (here.Contains(entry.Rewrite.Pc) || rewrites.All(other => other.Rewrite.Pc != entry.Rewrite.Pc))).ToArray());
                reached.UnionWith(here);
            }

            return [.. rewrites.OrderBy(static entry => entry.Rewrite.Pc)];
        }

        // The states after the block's last instruction: two of them after a compare whose outcomes are followed apart, but
        // when its registers still hold what it was tested for before.
        private IEnumerable<State> Outcomes(Gen5ShaderInstruction instruction, State state)
        {
            if (!_tests.TryGetValue(instruction.Pc, out var condition))
            {
                yield return state;
                yield break;
            }

            if ((state.Tested & condition) == 0)
            {
                var holds = Copy(state);
                holds.Tested |= condition;
                holds.Held |= condition;
                holds.Condition = true;
                yield return holds;
                state.Tested |= condition;
            }

            state.Condition = (state.Held & condition) != 0;
            yield return state;
        }

        // Runs the block from an index in place, up to its last instruction (returned) or one no lane passes.
        private int TransferBlock(int index, bool[] starts, State state, HashSet<uint>? reached = null)
        {
            var instructions = _instructions;
            for (; ; index++)
            {
                if (!state.Empty)
                {
                    reached?.Add(instructions[index].Pc);
                }

                _now = _facts[index];
                Transfer(instructions[index], state);
                if (state.Unreachable || index + 1 == instructions.Count || starts[index + 1])
                {
                    return index;
                }
            }
        }

        private bool[] BlockStarts(Dictionary<uint, int> indexByPc)
        {
            var instructions = _instructions;
            var starts = new bool[instructions.Count];
            starts[0] = true;
            for (var index = 0; index < instructions.Count; index++)
            {
                var branches = Gen5IrBranchResolver.Instance.TryGetBranchTarget(instructions[index], out var target);
                if (branches && indexByPc.TryGetValue(target, out var taken))
                {
                    starts[taken] = true;
                }

                if (index + 1 < instructions.Count &&
                    (branches || _tests.ContainsKey(instructions[index].Pc) || Gen5IrBranchResolver.IsTerminator(instructions[index]) || JumpsUnknown(instructions[index])))
                {
                    starts[index + 1] = true;
                }
            }

            return starts;
        }

        private static bool JumpsUnknown(Gen5ShaderInstruction instruction) =>
            instruction.Opcode is "SSetpcB64" or "SSwappcB64" or "SRfeB64" or "SCbranchJoin" or "SSetvskip";

        // Where the program goes on, and whether it does so because no lane is left.
        private IEnumerable<(int Index, bool WithoutLanes)> Successors(
            Gen5ShaderInstruction instruction, int index, Dictionary<uint, int> indexByPc, bool? condition)
        {
            if (JumpsUnknown(instruction))
            {
                throw new PlanFailure($"{instruction.Opcode} at 0x{instruction.Pc:X}");
            }

            if (Gen5IrBranchResolver.IsTerminator(instruction))
            {
                yield break;
            }

            if (Gen5IrBranchResolver.Instance.TryGetBranchTarget(instruction, out var targetPc))
            {
                if (!indexByPc.TryGetValue(targetPc, out var target))
                {
                    throw new PlanFailure($"branch out of the program at 0x{instruction.Pc:X}");
                }

                bool? branches = instruction.Opcode switch
                {
                    "SCbranchScc0" => !condition,
                    "SCbranchScc1" => condition,
                    _ => null,
                };
                if (branches != false)
                {
                    yield return (target, instruction.Opcode == "SCbranchExecz" && target != index + 1);
                }

                if (branches == true || Gen5IrBranchResolver.IsUnconditionalBranch(instruction))
                {
                    yield break;
                }
            }

            if (index + 1 < _instructions.Count)
            {
                yield return (index + 1, instruction.Opcode == "SCbranchExecnz" &&
                    Gen5IrBranchResolver.Instance.TryGetBranchTarget(instruction, out var taken) &&
                    taken != _instructions[index + 1].Pc);
            }
        }

        // The input VGPRs in SPI_PS_INPUT_ADDR order: each enabled barycentric pair holds its I
        // and J; the pull model's I/W, J/W, 1/W are not interpolated by the host.
        private State EntryState()
        {
            // Not a spare one, which would have to be cleared.
            var state = new State();
            Array.Fill(state.Vectors, Value.Opaque);
            Array.Fill(state.PlainOutside, State.NoEpoch);
            var vgpr = 0;
            for (var bit = 0; bit < 7; bit++)
            {
                if ((_inputAddress & (1u << bit)) == 0)
                {
                    continue;
                }

                if (bit == 3)
                {
                    state.Vectors[vgpr] = state.Vectors[vgpr + 1] = state.Vectors[vgpr + 2] = Value.Poison;
                    vgpr += 3;
                    continue;
                }

                state.Vectors[vgpr] = Value.OfTerms([(Basis.One, new Poly(0, 1, 0))], bit);
                state.Vectors[vgpr + 1] = Value.OfTerms([(Basis.One, new Poly(0, 0, 1))], bit);
                vgpr += 2;
            }

            for (var register = 0; register < vgpr; register++)
            {
                state.Plain[register] = State.NoEpoch;
            }

            return state;
        }

        private static bool SameState(State left, State right)
        {
            if (left.Epoch != right.Epoch || left.Condition != right.Condition || !left.Void.AsSpan().SequenceEqual(right.Void) || !Equals(left.Rest, right.Rest) ||
                !left.Within.AsSpan().SequenceEqual(right.Within) ||
                !left.Facts.AsSpan().SequenceEqual(right.Facts) || !left.LaneMasks.AsSpan().SequenceEqual(right.LaneMasks))
            {
                return false;
            }

            for (var register = 0; register < VectorCount; register++)
            {
                if (left.Epochs[register] != right.Epochs[register] || left.Shadows[register] != right.Shadows[register] ||
                    left.Plain[register] != right.Plain[register] || left.PlainOutside[register] != right.PlainOutside[register] ||
                    !left.Vectors[register].Equals(right.Vectors[register]))
                {
                    return false;
                }
            }

            return left.Scalars.AsSpan().SequenceEqual(right.Scalars);
        }

        // A join: a VGPR keeps its value when every path holds it for the lanes the path
        // arrives with; otherwise it is a lane mixture. A path without lanes holds anything.
        private State Merge(State existing, State incoming, uint pc)
        {
            var epoch = existing.Epoch == incoming.Epoch ? existing.Epoch : unchecked((int)(0x4000_0000u | pc));
            var (existingEmpty, incomingEmpty) = (existing.Empty, incoming.Empty);
            var live = existingEmpty ? incoming : existing;
            var merged = NewState();
            merged.LaneMasks = LaneMask.Common(existing.LaneMasks, incoming.LaneMasks);
            merged.Epoch = epoch;
            merged.Within = Without(Intersect(Union(existing.Within, [existing.Epoch]), Union(incoming.Within, [incoming.Epoch])), epoch);
            merged.Rest = existing.Epoch == incoming.Epoch && Equals(existing.Rest, incoming.Rest) ? existing.Rest : null;
            merged.Condition = existing.Condition == incoming.Condition ? existing.Condition : null;
            merged.Tested = existing.Tested;
            merged.Held = existing.Held;
            merged.Void = Without(Intersect(existing.Void, incoming.Void), epoch);
            if (existingEmpty && incomingEmpty)
            {
                merged.Void = Union(merged.Void, [epoch]);
            }

            bool Cover(int left, int right) =>
                (existingEmpty || existing.Covers(left)) && (incomingEmpty || incoming.Covers(right));
            for (var register = 0; register < VectorCount; register++)
            {
                var left = existing.Vectors[register];
                var right = incoming.Vectors[register];
                var leftEpoch = existing.Epochs[register];
                var rightEpoch = incoming.Epochs[register];
                var shadow = existing.Shadows[register] | incoming.Shadows[register];
                var vertexValues = shadow | (left.Dependent ? left.Holds : Content.Nothing) | (right.Dependent ? right.Holds : Content.Nothing);
                merged.Plain[register] = MergePlain(existing, incoming, existingEmpty, incomingEmpty, register, epoch);
                merged.PlainOutside[register] = MergePlainOutside(existing, incoming, register, epoch);
                // An epoch this join made before (a loop's) names the lanes that arrived then.
                if (left.Equals(right) && leftEpoch == rightEpoch && (leftEpoch != epoch || Cover(leftEpoch, rightEpoch)))
                {
                    merged.Vectors[register] = left;
                    merged.Epochs[register] = leftEpoch;
                    merged.Shadows[register] = shadow;
                }
                else if (left.Equals(right) && Cover(leftEpoch, rightEpoch))
                {
                    merged.Vectors[register] = left;
                    merged.Epochs[register] = leftEpoch == 0 && rightEpoch == 0 ? 0 : epoch;
                    merged.Shadows[register] = shadow;
                }
                else if (existingEmpty != incomingEmpty && ReadVector(live, register) is var held &&
                    !held.IsWholePoison)
                {
                    merged.Vectors[register] = held;
                    merged.Epochs[register] = epoch;
                    merged.Shadows[register] = epoch != 0 ? vertexValues : Content.Nothing;
                }
                else if (epoch != 0 && vertexValues != Content.Nothing &&
                    (ReadVector(existing, register).Holds | ReadVector(incoming, register).Holds) is var arriving &&
                    (arriving & Content.VertexValue) == 0)
                {
                    // Different values, none of them a vertex value in the lanes that arrive.
                    merged.Vectors[register] = Value.MixtureOf(arriving);
                    merged.Epochs[register] = epoch;
                    merged.Shadows[register] = vertexValues;
                }
                else
                {
                    merged.Vectors[register] = Value.MixtureOf(existing.InAnyLane(register) | incoming.InAnyLane(register));
                    merged.Epochs[register] = 0;
                    merged.Shadows[register] = Content.Nothing;
                }
            }

            for (var register = 0; register < ScalarCount; register++)
            {
                merged.Scalars[register] = existing.Scalars[register] == incoming.Scalars[register]
                    ? existing.Scalars[register]
                    : null;
                merged.Facts[register] = ExecFact.Common(existing.Facts[register], incoming.Facts[register]);
            }

            return merged;
        }

        private static int MergePlain(
            State existing, State incoming, bool existingEmpty, bool incomingEmpty, int register, int epoch)
        {
            var (left, right) = (existing.Plain[register], incoming.Plain[register]);
            if (left != right && existingEmpty != incomingEmpty)
            {
                (left, right) = existingEmpty ? (existing.PlainHere(register), right) : (left, incoming.PlainHere(register));
            }

            if (left == State.NoEpoch || right == State.NoEpoch)
            {
                return State.NoEpoch;
            }

            if (left == right && left != epoch)
            {
                return left;
            }

            // Every lane of one path, and on the other those of an epoch around the lanes of both.
            var wider = left == 0 ? right : left;
            if ((left == 0 || right == 0) && wider != epoch && existing.Covers(wider) && incoming.Covers(wider))
            {
                return wider;
            }

            return existing.Covers(left) && incoming.Covers(right) ? epoch : State.NoEpoch;
        }

        private static int MergePlainOutside(State existing, State incoming, int register, int epoch)
        {
            // Of an epoch's lanes, a path either brings all, or knows those it does not bring (or every one) without a vertex value.
            bool Holds(State state, int outer) =>
                state.Epoch == outer || state.PlainOutside[register] == outer || state.Plain[register] == outer || state.Plain[register] == 0;
            foreach (var outer in (ReadOnlySpan<int>)
                [existing.PlainOutside[register], incoming.PlainOutside[register], existing.Epoch, incoming.Epoch])
            {
                if (outer != State.NoEpoch && outer != epoch && Holds(existing, outer) && Holds(incoming, outer))
                {
                    return outer;
                }
            }

            return State.NoEpoch;
        }

        // ---- transfer ----

        // Takes the state over the instruction, in place.
        private void Transfer(Gen5ShaderInstruction instruction, State state)
        {
            try
            {
                TransferCore(instruction, state);
            }
            catch (PlanFailure failure)
            {
                throw new PlanFailure(failure.Message.Contains(" at 0x", StringComparison.Ordinal)
                    ? failure.Message
                    : $"{failure.Message} at 0x{instruction.Pc:X} {instruction.Opcode}", instruction.Pc);
            }
        }

        private void TransferCore(Gen5ShaderInstruction instruction, State state)
        {
            var before = ExecBefore.Of(instruction, state);
            var laneMasks = state.LaneMasks;
            if (_now.ExecFull)
            {
                state.Epoch = 0;
                state.Within = [];
                state.Rest = null;
                Array.Fill(state.PlainOutside, State.NoEpoch);
            }

            var opcode = instruction.Opcode;
            if (_now.MovesUnfollowed)
            {
                throw new PlanFailure($"{opcode} at 0x{instruction.Pc:X}");
            }

            if (state.Empty && opcode != "VWritelaneB32")
            {
                // No lane runs it, but V_WRITELANE_B32 writes and V_READFIRSTLANE_B32 reads a lane all the same.
                RequireNoVertexValueInAnyLane(instruction, state);
            }
            else if (instruction.Control is Gen5InterpolationControl interpolation)
            {
                TransferInterpolation(instruction, interpolation, state);
            }
            else if (_now.MovesRelative)
            {
                TransferRelativeMove(instruction, state);
            }
            else if (!TryTransferArithmetic(instruction, state))
            {
                TransferOther(instruction, state);
            }

            if (_now.WritesScc)
            {
                state.Condition = null;
            }

            if (_ends.Count != 0 && _ends.TryGetValue(instruction.Pc, out var ends))
            {
                state.Tested &= ~ends;
                state.Held &= ~ends;
            }

            TransferScalars(instruction, state);
            TransferExec(instruction, before, state);
            if (opcode == "VWritelaneB32" && instruction.Destinations is [{ Kind: Gen5OperandKind.VectorRegister } spill])
            {
                // The other lanes keep their masks, which the write of the register above dropped.
                state.LaneMasks = SpilledLane(instruction) is not { } lane ? LaneMask.Without(laneMasks, spill.Value)
                    : instruction.Sources[0] is { Kind: Gen5OperandKind.ScalarRegister, Value: var mask }
                        ? LaneMask.With(laneMasks, spill.Value, lane, before.First, mask)
                        : [.. laneMasks.Where(held => held.Register != spill.Value || held.Lane != lane)];
            }
        }

        // What the lane V_READLANE_B32 reads into an SGPR holds of EXEC. The SGPR has the same mask from here on.
        private ExecFact? ReadLaneMask(Gen5ShaderInstruction instruction, uint destination, State state)
        {
            if (SpilledLane(instruction) is not { } lane || instruction.Sources[0] is not { Kind: Gen5OperandKind.VectorRegister } spill ||
                Array.Find(state.LaneMasks, held => held.Register == spill.Value && held.Lane == lane) is not { } held)
            {
                return null;
            }

            state.LaneMasks = LaneMask.With(state.LaneMasks, spill.Value, lane, held.Fact, destination);
            return held.Fact;
        }

        // The lane V_WRITELANE_B32 or V_READLANE_B32 names, where that is a constant. A mask of a wave64 is in two of them,
        // which are not followed.
        private uint? SpilledLane(Gen5ShaderInstruction instruction) =>
            _wave32 && instruction.Sources is [_, { Kind: Gen5OperandKind.EncodedConstant, Value: >= 128 and <= 192 } lane, ..]
                ? (lane.Value - 128) & 31
                : null;

        // What an instruction finds of EXEC and in the masks it reads: its own writes come before its effect on EXEC.
        private readonly record struct ExecBefore(int Epoch, int[] Within, ExecRest? Rest, int[] Void, bool Empty,
            ExecFact? First, ExecFact? Second)
        {
            public static ExecBefore Of(Gen5ShaderInstruction instruction, State state)
            {
                ExecFact? Fact(int index) =>
                    index < instruction.Sources.Count && instruction.Sources[index] is { Kind: Gen5OperandKind.ScalarRegister } source
                        ? source.Value == 126 ? new ExecFact(state.Epoch, state.Within, state.Rest)
                        : source.Value < ScalarCount ? state.Facts[source.Value] : null
                        : null;
                return new ExecBefore(state.Epoch, state.Within, state.Rest, state.Void, state.Empty, Fact(0), Fact(1));
            }
        }

        private static Value ReadVector(State state, uint register) => ReadVector(state, (int)register);

        // among: epochs that have all the lanes the read is by, besides those of the current EXEC.
        private static Value ReadVector(State state, int register, int[]? among = null)
        {
            bool Covers(int epoch) => state.Covers(epoch) || among is not null && among.Contains(epoch);
            var value = state.Vectors[register];
            if (Covers(state.Epochs[register]))
            {
                return value;
            }

            if (Covers(state.Plain[register]))
            {
                return Value.Opaque;
            }

            // Written for other lanes than the ones reading it.
            return Value.MixtureOf(state.InAnyLane(register));
        }

        private static void WriteVector(State state, uint register, Value value, bool maybe = false)
        {
            if (register >= VectorCount)
            {
                return;
            }

            state.LaneMasks = LaneMask.Without(state.LaneMasks, register);
            var old = state.Vectors[register];
            var oldEpoch = state.Epochs[register];
            var oldShadow = state.Shadows[register];
            if (maybe)
            {
                value = Value.MixtureOf(state.InAnyLane((int)register) | Content.Other);
            }

            if (value.Dependent)
            {
                state.Plain[register] = State.NoEpoch;
            }
            else
            {
                state.Plain[register] = state.PlainHere((int)register);
            }

            // A lane mixture is one for every lane. One with some bytes replaced is that for the lanes of this EXEC
            // only: the others, whose bytes are as they were, read it as a whole mixture (ReadVector).
            if (state.Epoch == 0 || value.IsWholePoison)
            {
                state.Vectors[register] = value;
                state.Epochs[register] = 0;
                state.Shadows[register] = Content.Nothing;
                return;
            }

            // Under a narrowed EXEC the other lanes keep what they held: a vertex value there
            // shadows the register for any read by other lanes. A value written for the same
            // lanes leaves the others as they were.
            state.Vectors[register] = value;
            state.Shadows[register] = oldEpoch == state.Epoch ? oldShadow
                : oldShadow | (old.Dependent && (old.Holds == Content.FirstPhase || !old.Equals(value)) ? old.Holds : Content.Nothing);
            state.Epochs[register] = state.Epoch;
        }

        private Value ReadOperand(State state, Gen5Operand operand) => operand.Kind switch
        {
            Gen5OperandKind.VectorRegister => ReadVector(state, operand.Value),
            Gen5OperandKind.ScalarRegister => operand.Value < ScalarCount && state.Scalars[operand.Value] is { } bits
                ? Value.OfBits(bits)
                : Value.Opaque,
            Gen5OperandKind.LiteralConstant => Value.OfBits(operand.Value),
            Gen5OperandKind.EncodedConstant => operand.Value switch
            {
                128 => Value.OfInline(0.0),
                240 => Value.OfInline(0.5),
                241 => Value.OfInline(-0.5),
                242 => Value.OfInline(1.0),
                243 => Value.OfInline(-1.0),
                244 => Value.OfInline(2.0),
                245 => Value.OfInline(-2.0),
                246 => Value.OfInline(4.0),
                247 => Value.OfInline(-4.0),
                _ => Value.Opaque,
            },
            _ => Value.Opaque,
        };

        // The value as an f32 operand.
        private static Value AsFloat(Value value) => value.Tag switch
        {
            Tag.Bits => Value.Constant(BitConverter.UInt32BitsToSingle(value.Bits)),
            Tag.Inline => Value.Constant(value.Number),
            Tag.Raw => RawTerm(value, Gen5InterpolantKind.Float),
            _ => value,
        };

        // The bytes of a register a kind reads.
        private static uint BytesOf(Gen5InterpolantKind kind) => kind switch
        {
            Gen5InterpolantKind.HalfLow => 0x3u,
            Gen5InterpolantKind.HalfHigh => 0xCu,
            Gen5InterpolantKind.Byte0 => 0x1u,
            Gen5InterpolantKind.Byte1 => 0x2u,
            Gen5InterpolantKind.Byte2 => 0x4u,
            Gen5InterpolantKind.Byte3 => 0x8u,
            _ => 0xFu,
        };

        // A raw value read as one kind, which needs the bytes the kind reads.
        private static Value RawTerm(Value value, Gen5InterpolantKind kind)
        {
            var needed = BytesOf(kind);
            if ((value.Bytes & needed) != needed)
            {
                if (value.DependentIn(needed))
                {
                    throw new PlanFailure("partly overwritten vertex value");
                }

                return Value.Opaque;
            }

            return Value.OfTerms([(new Basis(value.Vertex, value.Location, value.Channel, kind), new Poly(1, 0, 0))], -1);
        }

        // One 16-bit half of the value as an f16 operand, widened.
        private static Value AsHalf(Value value, bool high) => value.Tag switch
        {
            Tag.Poison when !value.DependentIn(high ? 0xCu : 0x3u) => Value.Opaque,
            Tag.Poison => throw new PlanFailure("lane mixture of a vertex value"),
            Tag.Bits => Value.Constant((double)BitConverter.UInt16BitsToHalf((ushort)(high ? value.Bits >> 16 : value.Bits))),
            Tag.Inline => Value.Constant(value.Number),
            Tag.Raw => RawTerm(value, high ? Gen5InterpolantKind.HalfHigh : Gen5InterpolantKind.HalfLow),
            _ when value.Dependent => throw new PlanFailure("half of a computed vertex value"),
            _ => Value.Opaque,
        };

        // A conversion of the raw bits (V_CVT_F32_UBYTEn, _U32, _I32, _F16).
        private static Value Convert(Value value, Gen5InterpolantKind kind)
        {
            switch (value.Tag)
            {
                case Tag.Poison when !value.DependentIn(BytesOf(kind)):
                    return Value.Opaque;
                case Tag.Poison:
                    throw new PlanFailure("lane mixture of a vertex value");
                case Tag.Raw:
                    return RawTerm(value, kind);
                case Tag.Bits:
                case Tag.Inline:
                    var bits = value.Tag == Tag.Bits ? value.Bits : BitConverter.SingleToUInt32Bits((float)value.Number);
                    return Value.Constant(kind switch
                    {
                        Gen5InterpolantKind.HalfLow => (double)BitConverter.UInt16BitsToHalf((ushort)bits),
                        Gen5InterpolantKind.HalfHigh => (double)BitConverter.UInt16BitsToHalf((ushort)(bits >> 16)),
                        Gen5InterpolantKind.Byte0 => bits & 0xFFu,
                        Gen5InterpolantKind.Byte1 => (bits >> 8) & 0xFFu,
                        Gen5InterpolantKind.Byte2 => (bits >> 16) & 0xFFu,
                        Gen5InterpolantKind.Byte3 => bits >> 24,
                        Gen5InterpolantKind.UInt => (float)bits,
                        Gen5InterpolantKind.Int => (float)(int)bits,
                        _ => BitConverter.UInt32BitsToSingle(bits),
                    });
                default:
                    if (value.Dependent)
                    {
                        throw new PlanFailure($"{kind} conversion of a computed vertex value");
                    }

                    return Value.Opaque;
            }
        }

        private static Value Absolute(Value value)
        {
            if (value.Dependent)
            {
                throw new PlanFailure("absolute value of a vertex value");
            }

            return value.TryGetConstant(out var number) ? Value.Constant(Math.Abs(number)) : Value.Opaque;
        }

        private static Value Negate(Value value) => value.Tag == Tag.Linear
            ? Value.OfTerms(value.Terms.Select(term => (term.Basis, term.Coefficient.Scale(-1))), value.Barycentric)
            : value;

        private static int CombineBarycentric(Value left, Value right)
        {
            if (left.Barycentric >= 0 && right.Barycentric >= 0 && left.Barycentric != right.Barycentric)
            {
                throw new PlanFailure("two barycentric modes in one value");
            }

            return Math.Max(left.Barycentric, right.Barycentric);
        }

        private static void RequireLinear(params Value[] values)
        {
            if (values.Any(value => value.Tag == Tag.Poison))
            {
                throw new PlanFailure("lane mixture of a vertex value");
            }
        }

        // Opaque when any operand is, which is fine only when no vertex value is involved.
        private static bool AnyOpaque(params Value[] values)
        {
            RequireLinear(values);
            if (values.All(value => value.Tag == Tag.Linear))
            {
                return false;
            }

            if (values.Any(value => value.Dependent))
            {
                throw new PlanFailure("vertex value combined with an unknown");
            }

            return true;
        }

        private static Value Add(Value left, Value right)
        {
            if (AnyOpaque(left, right))
            {
                return Value.Opaque;
            }

            return Value.OfTerms(left.Terms.Concat(right.Terms), CombineBarycentric(left, right));
        }

        private static Value Multiply(Value left, Value right)
        {
            if (AnyOpaque(left, right))
            {
                return Value.Opaque;
            }

            if (!left.IsScalar && !right.IsScalar)
            {
                if (left.Dependent || right.Dependent)
                {
                    throw new PlanFailure("product of vertex values");
                }

                return Value.Opaque;
            }

            var (scalar, other) = left.IsScalar ? (left, right) : (right, left);
            var factor = scalar.Terms.Length == 0 ? new Poly(0, 0, 0) : scalar.Terms[0].Coefficient;
            return Value.OfTerms(
                other.Terms.Select(term => (term.Basis, Poly.Multiply(term.Coefficient, factor))),
                CombineBarycentric(left, right));
        }

        // ---- interpolation ----

        private void TransferInterpolation(Gen5ShaderInstruction instruction, Gen5InterpolationControl control, State state)
        {
            if (instruction.Destinations.Count == 0 || instruction.Destinations[0].Kind != Gen5OperandKind.VectorRegister)
            {
                throw new PlanFailure($"{instruction.Opcode} without a VGPR destination");
            }

            var destination = instruction.Destinations[0].Value;
            if (control.Attribute >= 32 || (_attributes & (1u << (int)control.Attribute)) == 0)
            {
                // The host interpolates the slot as before, or gives its flat value. The f16 forms take S2 from the
                // register, and V_INTERP_P2_F16 keeps the other half of its own.
                if (Gen5PixelInputMapping.IsHalfInterpolation(instruction.Opcode))
                {
                    for (var index = 1; index < instruction.Sources.Count; index++)
                    {
                        if (ReadOperand(state, instruction.Sources[index]).Dependent)
                        {
                            throw new PlanFailure($"{instruction.Opcode} of a flat input adds a vertex value");
                        }
                    }
                }

                WriteVector(state, destination, instruction.Opcode == "VInterpP2F16"
                    ? ReadVector(state, destination).WithoutBytes(HalfDestinationBytes(control))
                    : Value.Opaque);
                return;
            }

            var location = _locations[control.Attribute];
            var channel = control.Channel;
            var custom = (_custom & (1u << (int)control.Attribute)) != 0;

            // P10, P20 (raw vertex values of a custom slot, deltas otherwise) and P0.
            Value Parameter(uint parameter)
            {
                var vertex = (int)((parameter + 1) % 3);
                var raw = Value.OfRaw(vertex, location, channel);
                return custom || vertex == 0 ? raw : Add(AsFloat(raw), Negate(AsFloat(Value.OfRaw(0, location, channel))));
            }

            // The f16 forms' parameters: the same of one half of each vertex's param. The hardware rounds P10 and P20
            // to f16, which the host's own interpolation does not need to.
            Value HalfParameter(uint parameter)
            {
                var vertex = (int)((parameter + 1) % 3);
                var half = AsHalf(Value.OfRaw(vertex, location, channel), control.High);
                return custom || vertex == 0
                    ? half
                    : Add(half, Negate(AsHalf(Value.OfRaw(0, location, channel), control.High)));
            }

            // Source operand index (0: I/J, 1: S2), whose abs/neg count from src1 because src0 holds the attribute.
            Value Source(int index, bool half = false)
            {
                var operand = ReadOperand(state, instruction.Sources[index]);
                var value = half ? AsHalf(operand, control.High) : AsFloat(operand);
                var bit = 1u << (index + 1);
                if (control.Modifiers is { } modifiers)
                {
                    if ((modifiers.AbsoluteMask & bit) != 0)
                    {
                        value = Absolute(value);
                    }

                    if ((modifiers.NegateMask & bit) != 0)
                    {
                        value = Negate(value);
                    }
                }

                return value;
            }

            Value result;
            switch (instruction.Opcode)
            {
                case "VInterpMovF32" when control.Parameter < 3:
                    result = Parameter(control.Parameter);
                    break;
                case "VInterpP1F32":
                    result = Add(Multiply(AsFloat(Parameter(0)), Source(0)), AsFloat(Parameter(2)));
                    break;
                case "VInterpP2F32":
                    result = Add(Multiply(AsFloat(Parameter(1)), Source(0)), AsFloat(ReadVector(state, destination)));
                    break;
                case "VInterpP1llF16":
                    result = Add(Multiply(HalfParameter(0), Source(0)), HalfParameter(2));
                    break;
                case "VInterpP1lvF16":
                    result = Add(Multiply(HalfParameter(0), Source(0)), Source(1, half: true));
                    break;
                case "VInterpP2F16":
                    result = Add(Multiply(HalfParameter(1), Source(0)), Source(1));
                    break;
                default:
                    throw new PlanFailure($"{instruction.Opcode} of a per-vertex input");
            }

            var modifiers2 = control.Modifiers;
            var bytes = instruction.Opcode == "VInterpP2F16" ? HalfDestinationBytes(control) : 0xFu;
            if (bytes == 0xF && !result.Dependent && Gen5PixelInputMapping.IsHalfInterpolation(instruction.Opcode))
            {
                // The slot's flat input holds the param's bits, not the half as an f32.
                throw new PlanFailure($"{instruction.Opcode} without a barycentric");
            }

            // A custom slot's is no part of the hardware's own interpolation: its I and P10 are the program's to combine.
            if (_firstPhases && !custom && instruction.Opcode is "VInterpP1F32" or "VInterpP1llF16" or "VInterpP1lvF16" &&
                control.Modifiers is not { Clamp: true } and not { OutputModifier: not 0 } && result.IsFirstPhase)
            {
                result = result.AsFirstPhase();
            }

            Finish(instruction, state, destination, result, modifiers2?.Clamp ?? false, modifiers2?.OutputModifier ?? 0, bytes);
        }

        private static uint HalfDestinationBytes(Gen5InterpolationControl control) => control.HighDestination ? 0xCu : 0x3u;

        // Stores an arithmetic result: a completed interpolation becomes a rewrite. One narrowed to the f16 half that
        // bytes names keeps the register's other half; it is nothing else, as no later step can complete it.
        private void Finish(Gen5ShaderInstruction instruction, State state, uint destination, Value result, bool clamp, uint outputModifier,
            uint bytes = 0xF)
        {
            if (outputModifier != 0)
            {
                if (result.Dependent || bytes != 0xF)
                {
                    throw new PlanFailure("output modifier on a vertex value");
                }

                result = Value.Opaque;
            }

            if (Canonical(result) is { } canonical)
            {
                _found?.Add((new Gen5InterpolationRewrite(
                    instruction.Pc, destination, canonical.Basis.Location, canonical.Basis.Channel, canonical.Basis.Kind,
                    (float)canonical.Scale, (float)canonical.Offset, clamp, bytes), result.Barycentric));
                WriteVector(state, destination, bytes == 0xF ? Value.Opaque : ReadVector(state, destination).WithoutBytes(bytes));
                return;
            }

            if (bytes != 0xF)
            {
                throw new PlanFailure("half of a partial interpolation");
            }

            if (clamp)
            {
                if (result.Dependent)
                {
                    throw new PlanFailure("clamp of a partial interpolation");
                }

                result = Value.Opaque;
            }

            WriteVector(state, destination, result);
        }

        // Scale * (P0 (1 - I - J) + P1 I + P2 J) + Offset of one channel's value.
        private static (Basis Basis, double Scale, double Offset)? Canonical(Value value)
        {
            if (value.Tag != Tag.Linear || value.Barycentric < 0)
            {
                return null;
            }

            var offset = 0.0;
            Basis? basis = null;
            var coefficients = new Poly?[3];
            foreach (var (term, coefficient) in value.Terms)
            {
                if (term.Vertex < 0)
                {
                    if (coefficient.HasBarycentric)
                    {
                        return null;
                    }

                    offset = coefficient.C;
                    continue;
                }

                if (basis is { } first && !first.SameValue(term))
                {
                    return null;
                }

                basis = term;
                coefficients[term.Vertex] = coefficient;
            }

            if (basis is null || coefficients[2] is not { } p2 || coefficients[1] is not { } p1 || coefficients[0] is not { } p0)
            {
                return null;
            }

            var scale = p2.J;
            var tolerance = Math.Abs(scale) * 1e-6;
            bool Near(double actual, double expected) => Math.Abs(actual - expected) <= tolerance;
            if (scale == 0 ||
                !Near(p2.C, 0) || !Near(p2.I, 0) ||
                !Near(p1.C, 0) || !Near(p1.I, scale) || !Near(p1.J, 0) ||
                !Near(p0.C, scale) || !Near(p0.I, -scale) || !Near(p0.J, -scale))
            {
                return null;
            }

            return (basis.Value with { Vertex = 0 }, scale, offset);
        }

        // ---- arithmetic ----

        private bool TryTransferArithmetic(Gen5ShaderInstruction instruction, State state)
        {
            var opcode = instruction.Opcode;
            var count = opcode switch
            {
                "VMovB32" or "VCvtF32Ubyte0" or "VCvtF32Ubyte1" or "VCvtF32Ubyte2" or "VCvtF32Ubyte3" or
                    "VCvtF32U32" or "VCvtF32I32" or "VCvtF32F16" => 1,
                "VMulF32" or "VAddF32" or "VSubF32" or "VSubrevF32" or "VMacF32" or "VFmacF32" => 2,
                "VMadF32" or "VMadAkF32" or "VMadMkF32" or "VFmaF32" or "VFmaAkF32" or "VFmaMkF32" or "VFmaMixF32" => 3,
                _ => 0,
            };
            if (count == 0 || instruction.Sources.Count < count || instruction.Destinations.Count != 1 ||
                instruction.Destinations[0].Kind != Gen5OperandKind.VectorRegister)
            {
                return false;
            }

            uint absolute = 0, negate = 0, outputModifier = 0;
            var clamp = false;
            var highHalf = false;
            switch (instruction.Control)
            {
                case null:
                    break;
                case Gen5Vop3Control vop3 when vop3.ScalarDestination is null:
                    absolute = vop3.AbsoluteMask;
                    negate = vop3.NegateMask;
                    outputModifier = vop3.OutputModifier;
                    clamp = vop3.Clamp;
                    if (vop3.OperandSelect != 0)
                    {
                        if (opcode != "VCvtF32F16" || (vop3.OperandSelect & ~1u) != 0)
                        {
                            return false;
                        }

                        highHalf = true;
                    }

                    break;
                case Gen5SdwaControl sdwa when sdwa.DestinationSelect == 6 && sdwa.ScalarDestination is null &&
                    !sdwa.Source0SignExtend && !sdwa.Source1SignExtend && sdwa.Source1Select == 6 &&
                    (sdwa.Source0Select == 6 || opcode == "VCvtF32F16" && sdwa.Source0Select is 4 or 5):
                    absolute = sdwa.AbsoluteMask;
                    negate = sdwa.NegateMask;
                    outputModifier = sdwa.OutputModifier;
                    clamp = sdwa.Clamp;
                    highHalf = sdwa.Source0Select == 5;
                    break;
                case Gen5Vop3pControl when opcode == "VFmaMixF32":
                    break;
                default:
                    return false;
            }

            var destination = instruction.Destinations[0].Value;
            var sources = new Value[count];
            for (var index = 0; index < count; index++)
            {
                sources[index] = ReadOperand(state, instruction.Sources[index]);
                if (opcode != "VMovB32" && instruction.Sources[index] is { Kind: Gen5OperandKind.VectorRegister } source)
                {
                    sources[index] = FoundBy(instruction, sources[index], source.Value, _now.ReadBytes(index));
                }
            }

            if (opcode == "VMovB32")
            {
                if (absolute != 0 || negate != 0 || clamp || outputModifier != 0)
                {
                    return false;
                }

                var moved = sources[0].Tag == Tag.Inline
                    ? Value.OfBits(BitConverter.SingleToUInt32Bits((float)sources[0].Number))
                    : sources[0];
                WriteVector(state, destination, moved);
                return true;
            }

            Value Modified(Value value, int index)
            {
                if ((absolute & (1u << index)) != 0)
                {
                    value = Absolute(value);
                }

                return (negate & (1u << index)) != 0 ? Negate(value) : value;
            }

            Value result;
            if (opcode.StartsWith("VCvtF32", StringComparison.Ordinal))
            {
                var kind = opcode switch
                {
                    "VCvtF32Ubyte0" => Gen5InterpolantKind.Byte0,
                    "VCvtF32Ubyte1" => Gen5InterpolantKind.Byte1,
                    "VCvtF32Ubyte2" => Gen5InterpolantKind.Byte2,
                    "VCvtF32Ubyte3" => Gen5InterpolantKind.Byte3,
                    "VCvtF32U32" => Gen5InterpolantKind.UInt,
                    "VCvtF32I32" => Gen5InterpolantKind.Int,
                    _ => highHalf ? Gen5InterpolantKind.HalfHigh : Gen5InterpolantKind.HalfLow,
                };

                // Source modifiers apply to the f16 source of V_CVT_F32_F16 only.
                if (opcode != "VCvtF32F16" && (absolute | negate) != 0)
                {
                    return false;
                }

                result = Modified(Convert(sources[0], kind), 0);
            }
            else if (opcode == "VFmaMixF32")
            {
                var mix = (Gen5Vop3pControl)instruction.Control!;
                var operands = new Value[3];
                for (var index = 0; index < 3; index++)
                {
                    var bit = 1u << index;
                    var value = (mix.OpSelHiMask & bit) != 0
                        ? AsHalf(sources[index], (mix.OpSelMask & bit) != 0)
                        : AsFloat(sources[index]);
                    if ((mix.NegHiMask & bit) != 0)
                    {
                        value = Absolute(value);
                    }

                    operands[index] = (mix.NegLoMask & bit) != 0 ? Negate(value) : value;
                }

                result = Add(Multiply(operands[0], operands[1]), operands[2]);
                clamp = mix.Clamp;
            }
            else
            {
                var operands = sources.Select((value, index) => Modified(AsFloat(value), index)).ToArray();
                result = opcode switch
                {
                    "VMulF32" => Multiply(operands[0], operands[1]),
                    "VAddF32" => Add(operands[0], operands[1]),
                    "VSubF32" => Add(operands[0], Negate(operands[1])),
                    "VSubrevF32" => Add(operands[1], Negate(operands[0])),
                    "VMacF32" or "VFmacF32" => Add(Multiply(operands[0], operands[1]),
                        AsFloat(FoundBy(instruction, ReadVector(state, destination), destination, 0xF))),
                    _ => Add(Multiply(operands[0], operands[1]), operands[2]),
                };
            }

            Finish(instruction, state, destination, result, clamp, outputModifier);
            return true;
        }

        // ---- everything else ----

        // An instruction no rule follows takes what its registers hold, which for a vertex value is the provoking vertex's.
        // The barycentrics themselves can be there (Gen5ManualInterpolationPlan.Barycentrics).
        private void RequireNoVertexValue(Gen5ShaderInstruction instruction, Value value, uint register, uint bytes)
        {
            value = FoundBy(instruction, value, register, bytes);
            if (value.DependentIn(bytes) && !TakesBarycentrics(value.Holds))
            {
                throw new PlanFailure($"{instruction.Opcode} at 0x{instruction.Pc:X} reads a vertex value");
            }
        }

        // Has the input VGPRs hold the barycentrics among what a register holds, or false where it can be a vertex value.
        private bool TakesBarycentrics(Content content)
        {
            if ((content & Content.VertexValue) != 0)
            {
                return false;
            }

            ReadBarycentrics |= Value.BarycentricsOf(content);
            return true;
        }

        // The value of a register as an instruction other than the second phase finds it. That has no use for a first phase:
        // one that is there is what the program left where it has no value of its own. Run says of the reads that find
        // nothing else, once the states are final. Barycentrics in some of the lanes are the program's own.
        private Value FoundBy(Gen5ShaderInstruction instruction, Value value, uint register, uint bytes)
        {
            var holds = value.DependentIn(bytes) ? value.Holds : Content.Other;
            if (_found is not null)
            {
                // The rest of a first phase next to a half the program wrote is no more than the other half of that.
                var alone = holds == Content.FirstPhase && (value.Tag != Tag.Poison || (bytes & ~value.Bytes) == 0);
                (alone ? _firstPhaseReads : _otherReads).Add((instruction.Pc, (int)register));
            }

            return holds == Content.FirstPhase || value.Tag == Tag.Poison && TakesBarycentrics(holds) ? Value.Opaque : value;
        }

        // For the instructions that read a lane when EXEC has none.
        private void RequireNoVertexValueInAnyLane(Gen5ShaderInstruction instruction, State state)
        {
            if (instruction.Opcode is "VReadlaneB32" or "VReadfirstlaneB32" &&
                instruction.Sources is [{ Kind: Gen5OperandKind.VectorRegister, Value: < VectorCount } source, ..] &&
                state.Plain[source.Value] != 0 && !TakesBarycentrics(state.InAnyLane((int)source.Value)))
            {
                throw new PlanFailure($"{instruction.Opcode} at 0x{instruction.Pc:X} reads a vertex value");
            }
        }

        // The epochs known to have the lanes that read a source, where those are not all of the EXEC: V_CNDMASK_B32 takes its
        // second one in the lanes of its mask. A reduction over the wave turns every lane on and selects its neutral value for
        // the lanes that were off, whose register may hold anything.
        private static int[]? LanesReading(Gen5ShaderInstruction instruction, int index, State state)
        {
            const uint vcc = 106;
            if (instruction.Opcode != "VCndmaskB32" || index != 1)
            {
                return null;
            }

            var mask = instruction.Sources is [_, _, var explicitMask, ..] ? explicitMask : Gen5Operand.Scalar(vcc);
            return mask is { Kind: Gen5OperandKind.ScalarRegister, Value: < ScalarCount } ? state.Facts[mask.Value]?.Containing : null;
        }

        private void TransferOther(Gen5ShaderInstruction instruction, State state)
        {
            var opcode = instruction.Opcode;
            for (var index = 0; index < instruction.Sources.Count; index++)
            {
                // An export reads only its enabled channels (a compressed one two per source).
                var source = instruction.Sources[index];
                if (instruction.Control is Gen5ExportControl export &&
                    (export.EnableMask & (export.Compressed ? 3u << (2 * index) : 1u << index)) == 0)
                {
                    continue;
                }

                // An image instruction's VGPR operands are its address registers, which
                // ControlSourceRegisters counts by what the instruction reads: an NSA encoding
                // lists every address byte of its dwords, the unused ones as v0.
                if (Precise && instruction.Control is Gen5ImageControl && source.Kind == Gen5OperandKind.VectorRegister)
                {
                    continue;
                }

                if (source.Kind == Gen5OperandKind.VectorRegister)
                {
                    RequireNoVertexValue(instruction, ReadVector(state, (int)source.Value, LanesReading(instruction, index, state)),
                        source.Value, _now.ReadBytes(index));
                }
            }

            foreach (var register in _now.ControlSources)
            {
                if (register < VectorCount)
                {
                    RequireNoVertexValue(instruction, ReadVector(state, register), register, 0xF);
                }
            }

            var (start, count, maybe) = _now.VectorsWritten;
            if (start < 0)
            {
                return;
            }

            // A byte or 16-bit write keeps the rest of its register.
            var written = _now.WrittenBytes;
            if (written != 0xFu && count == 1 && maybe == 0)
            {
                // An accumulating op (V_FMAC_F16, V_MAC_F16) also reads the bytes it writes: a vertex value there
                // reaches the result, which the byte bookkeeping below would treat as a fresh value. Under SDWA the
                // written bytes are the destination select's, not the operation's width: V_MAC_F32 into WORD_1 still
                // reads all 32 bits.
                var accumulated = instruction.Control is Gen5SdwaControl ? 0xFu : written;
                if (Precise && _now.Accumulates &&
                    FoundBy(instruction, ReadVector(state, (uint)start), (uint)start, accumulated) is var added &&
                    added.DependentIn(accumulated) && !TakesBarycentrics(added.Holds))
                {
                    throw new PlanFailure($"{opcode} at 0x{instruction.Pc:X} accumulates into a vertex value");
                }

                WriteVector(state, (uint)start, ReadVector(state, (uint)start).WithoutBytes(written));
                return;
            }

            // A partial write keeps the rest of the register, which it therefore reads.
            if (_now.ReadsDestination)
            {
                for (var offset = 0; offset < count + maybe; offset++)
                {
                    var register = (uint)(start + offset);
                    if (register >= VectorCount)
                    {
                        continue;
                    }

                    // Only an accumulator uses what it finds there: the others leave it next to what they write.
                    var kept = ReadVector(state, register);
                    if (_now.Accumulates)
                    {
                        kept = FoundBy(instruction, kept, register, 0xF);
                    }

                    if (!TakesBarycentrics(kept.Holds))
                    {
                        throw new PlanFailure($"{opcode} at 0x{instruction.Pc:X} keeps part of a vertex value");
                    }
                }
            }

            for (var offset = 0; offset < count; offset++)
            {
                WriteVector(state, (uint)(start + offset), Value.Opaque);
            }

            for (var offset = count; offset < count + maybe; offset++)
            {
                WriteVector(state, (uint)(start + offset), Value.Opaque, maybe: true);
            }

            if (opcode.StartsWith("VSwap", StringComparison.Ordinal))
            {
                foreach (var source in instruction.Sources.Where(source => source.Kind == Gen5OperandKind.VectorRegister))
                {
                    WriteVector(state, source.Value, Value.Opaque);
                }
            }
        }

        // V_MOVREL*: the register it reads or writes is any of those the values of M0 reach, or any at all where nothing
        // bounds M0. None of the ones it may read can hold a vertex value, for no rule follows a choice among registers.
        private void TransferRelativeMove(Gen5ShaderInstruction instruction, State state)
        {
            var opcode = instruction.Opcode;
            if (instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } destination] || instruction.Sources.Count == 0 ||
                _now.WrittenBytes != 0xFu || _now.ReadsDestination)
            {
                throw new PlanFailure($"{opcode} at 0x{instruction.Pc:X}");
            }

            // V_MOVRELSD_2_B32 takes the offsets of the source and the destination from M0's low and high halves.
            var halves = opcode == "VMovrelsd2B32";
            var bounded = _facts.RelativeOffsets.TryGetValue(instruction.Pc, out var values);
            // A test of the index is looked for only where a read of any register finds a vertex value.
            bool HoldsVertexValue(uint register) => ReadVector(state, register) is { Dependent: true, IsOfBarycentricsOnly: false };
            if (!bounded && Enumerable.Range(0, VectorCount).Any(register => HoldsVertexValue((uint)register)))
            {
                bounded = _facts.TestedOffsets.TryGetValue(instruction.Pc, out values);
            }

            uint[] Reached(uint first, int shift) => !bounded
                ? [.. Enumerable.Range(0, VectorCount).Select(static register => (uint)register)]
                : [.. values!.Select(value => (first + (halves ? (value >> shift) & 0x3FFu : value)) & (Gen5MoveRelativeOffsets.VectorRegisterCount - 1))
                    .Where(static register => register < VectorCount).Distinct()];

            var source = instruction.Sources[0];
            if (opcode == "VMovreldB32")
            {
                if (source.Kind == Gen5OperandKind.VectorRegister)
                {
                    RequireNoVertexValue(instruction, ReadVector(state, source.Value), source.Value, _now.ReadBytes(0));
                }
            }
            else
            {
                if (source.Kind != Gen5OperandKind.VectorRegister)
                {
                    throw new PlanFailure($"{opcode} at 0x{instruction.Pc:X}");
                }

                foreach (var register in Reached(source.Value, 0))
                {
                    var value = ReadVector(state, register);
                    if (!bounded && value.Dependent && !value.IsOfBarycentricsOnly)
                    {
                        throw new PlanFailure($"{opcode} at 0x{instruction.Pc:X} can read the vertex value in v{register}: nothing bounds M0");
                    }

                    RequireNoVertexValue(instruction, value, register, _now.ReadBytes(0));
                }
            }

            if (opcode == "VMovrelsB32")
            {
                WriteVector(state, destination.Value, Value.Opaque);
                return;
            }

            foreach (var register in Reached(destination.Value, 16))
            {
                WriteVector(state, register, Value.Opaque, maybe: values is not { Length: 1 });
            }
        }

        // The address and data VGPRs memory and image instructions read beyond their first
        // source (a few more than they use where the layout is not worth decoding exactly).
        internal static IEnumerable<uint> ControlSourceRegisters(Gen5ShaderInstruction instruction)
        {
            IEnumerable<uint> Range(uint start, uint count) =>
                Enumerable.Range(0, (int)count).Select(offset => start + (uint)offset);

            var writes = instruction.Opcode.Contains("Store", StringComparison.Ordinal) ||
                instruction.Opcode.Contains("Atomic", StringComparison.Ordinal);
            switch (instruction.Control)
            {
                case Gen5ImageControl image:
                {
                    var registers = Enumerable.Range(0, Gen5ImageOpcodes.AddressDwords(instruction.Opcode, image)).Select(image.GetAddressRegister);
                    return writes ? registers.Concat(Range(image.VectorData, 4)) : registers;
                }

                case Gen5BufferMemoryControl buffer:
                {
                    var registers = Range(buffer.VectorAddress, (buffer.IndexEnabled ? 1u : 0u) + (buffer.OffsetEnabled ? 1u : 0u));
                    return writes ? registers.Concat(Range(buffer.VectorData, Math.Max(buffer.DwordCount, 1))) : registers;
                }

                case Gen5GlobalMemoryControl global:
                {
                    var registers = Range(global.VectorAddress, 2);
                    return writes ? registers.Concat(Range(global.SourceVectorRegister, Math.Max(global.DwordCount, 1))) : registers;
                }

                case Gen5RayIntersectControl ray:
                    return Enumerable.Range(0, 12).Select(ray.GetAddressRegister);
                default:
                    return [];
            }
        }

        private static readonly string[] DestinationReadingParts =
            ["Mac", "Fmac", "Dot", "Writelane", "Permlane", "Swap", "Qsad", "Interp", "Mix"];

        // The ops that read their destination as an operand (an accumulator), not only to keep its other bytes
        // (a Mix form writes one half and keeps the other, a lane write or exchange the lanes it has nothing for).
        internal static bool AccumulatesIntoDestination(Gen5ShaderInstruction instruction) =>
            DestinationReadingParts.Any(part => part is not ("Mix" or "Writelane" or "Permlane") &&
                instruction.Opcode.Contains(part, StringComparison.Ordinal));

        // The bytes of an SDWA operand select (BYTE_0..3, WORD_0, WORD_1, DWORD).
        private static uint SelectBytes(uint select) => select switch
        {
            <= 3 => 1u << (int)select,
            4 => 0x3u,
            5 => 0xCu,
            _ => 0xFu,
        };

        // The bytes of source operand index a VGPR read takes: an SDWA source select reads only
        // its byte or word, a 16-bit operand one half (the packed forms' two operations one each).
        internal static uint ReadBytes(Gen5ShaderInstruction instruction, int index)
        {
            if (!Precise)
            {
                return 0xFu;
            }

            switch (instruction.Control)
            {
                case Gen5SdwaControl sdwa:
                {
                    var selected = index switch
                    {
                        0 => SelectBytes(sdwa.Source0Select),
                        1 => SelectBytes(sdwa.Source1Select),
                        _ => 0xFu,
                    };
                    // A 16-bit operand takes the low half of the DWORD select.
                    return selected == 0xFu && index < 2 && SourceIs16Bit(instruction, index) ? 0x3u : selected;
                }
                case Gen5Vop3pControl packed when index < 3:
                {
                    var low = (packed.OpSelMask & (1u << index)) != 0;
                    var high = (packed.OpSelHiMask & (1u << index)) != 0;
                    if (instruction.Opcode.StartsWith("VFmaMix", StringComparison.Ordinal))
                    {
                        // op_sel_hi makes the operand an f16, op_sel says of which half.
                        return !high ? 0xFu : low ? 0xCu : 0x3u;
                    }

                    return instruction.Opcode.StartsWith("VPk", StringComparison.Ordinal) && SourceIs16Bit(instruction, index)
                        ? (low ? 0xCu : 0x3u) | (high ? 0xCu : 0x3u)
                        : 0xFu;
                }

                // V_PK_FMAC_F16, the one packed form outside VOP3P, reads both halves.
                case null or Gen5Vop3Control when
                    SourceIs16Bit(instruction, index) && !instruction.Opcode.StartsWith("VPk", StringComparison.Ordinal):
                    return instruction.Control is Gen5Vop3Control { OperandSelect: var select } && (select & (1u << index)) != 0 ? 0xCu : 0x3u;
                default:
                    return 0xFu;
            }
        }

        // Whether a vector ALU instruction reads source operand index as 16 bits: the last type its name gives is the
        // sources' (V_ADD_F16, V_CVT_F32_F16, V_PACK_B32_F16).
        private static bool SourceIs16Bit(Gen5ShaderInstruction instruction, int index)
        {
            var opcode = instruction.Opcode;
            if (instruction.Encoding is not (Gen5ShaderEncoding.Vop1 or Gen5ShaderEncoding.Vop2 or Gen5ShaderEncoding.Vopc or
                    Gen5ShaderEncoding.Vop3 or Gen5ShaderEncoding.Vop3p) ||
                // Both halves of one operand, the class mask, and the 32-bit addend of V_MAD_I32_I16 and V_MAD_U32_U16.
                opcode.Contains("Dot", StringComparison.Ordinal) || opcode.Contains("sad", StringComparison.OrdinalIgnoreCase) ||
                opcode.StartsWith("VSatPk", StringComparison.Ordinal) ||
                opcode.Contains("Class", StringComparison.Ordinal) && index != 0 ||
                opcode is "VMadI32I16" or "VMadU32U16" && index == 2)
            {
                return false;
            }

            var types = System.Text.RegularExpressions.Regex.Matches(opcode, "[FIUB](8|16|24|32|64)");
            return types.Count != 0 && types[^1].Groups[1].Value == "16";
        }

        // The bytes of its VGPR a partial result goes to (the others are kept), or 0xF for a
        // 32-bit write: SDWA byte/word destinations that preserve the rest, the f16 mix forms,
        // and 16-bit results (op_sel[3] picks the high half).
        internal static uint WrittenBytes(Gen5ShaderInstruction instruction)
        {
            var opcode = instruction.Opcode;
            if (instruction.Control is Gen5SdwaControl { DestinationSelect: not 6 } sdwa)
            {
                if (sdwa.DestinationUnused != 2)
                {
                    return 0xFu;
                }

                // Off: the whole half of the selected byte or word.
                return Precise ? SelectBytes(sdwa.DestinationSelect) : sdwa.DestinationSelect is 2 or 3 or 5 ? 0xCu : 0x3u;
            }

            if (opcode.Contains("Mixlo", StringComparison.Ordinal))
            {
                return 0x3u;
            }

            if (opcode.Contains("Mixhi", StringComparison.Ordinal))
            {
                return 0xCu;
            }

            if (!opcode.StartsWith('V') || opcode.Contains("Pk", StringComparison.Ordinal) ||
                instruction.Encoding == Gen5ShaderEncoding.Vop3p || opcode.StartsWith("VCmp", StringComparison.Ordinal) ||
                opcode.StartsWith("VInterp", StringComparison.Ordinal))
            {
                return 0xFu;
            }

            var type = System.Text.RegularExpressions.Regex.Match(opcode, "[FIUB](16|32|64)");
            if (!type.Success || type.Groups[1].Value != "16")
            {
                return 0xFu;
            }

            return instruction.Control is Gen5Vop3Control { OperandSelect: var select } && (select & 8u) != 0 ? 0xCu : 0x3u;
        }

        internal static bool ReadsDestination(Gen5ShaderInstruction instruction) =>
            // V_PERMLANE16_B32 and V_PERMLANEX16_B32 keep a lane whose source lane is off, unless OP_SEL reads that lane all the
            // same (FI, bit 0) or gives zero for it (BOUND_CTRL, bit 1).
            instruction.Opcode is "VPermlane16B32" or "VPermlanex16B32"
                ? instruction.Control is not Gen5Vop3Control { OperandSelect: var select } || (select & 3u) == 0
                : ReadsDestinationByForm(instruction);

        // Whether a lane of EXEC may keep what its destination held: DPP writes no lane its masks leave out, and with neither
        // BOUND_CTRL nor, in a quad, FI none whose source lane is off or out of the row. DPP8 writes them all.
        internal static bool MayLeaveLanes(Gen5ShaderInstruction instruction) =>
            instruction.Control is Gen5DppControl dpp &&
            (dpp.RowMask != 0xF || dpp.BankMask != 0xF || !dpp.BoundControl && !(dpp.FetchInactive && dpp.Control <= 0xFF));

        private static bool ReadsDestinationByForm(Gen5ShaderInstruction instruction) =>
            DestinationReadingParts.Any(part => instruction.Opcode.Contains(part, StringComparison.Ordinal)) ||
            instruction.Control is Gen5SdwaControl { DestinationSelect: not 6 } ||
            instruction.Control is Gen5Vop3Control { OperandSelect: not 0 } ||
            instruction.Control is Gen5ImageControl { D16: true } or Gen5ImageControl { Tfe: true } or Gen5ImageControl { Lwe: true } ||
            KeepsHalfOfALoadedRegister(instruction.Opcode);

        // A buffer D16 load that fills only half of a register keeps the other half (BUFFER_LOAD_SHORT_D16[_HI], the
        // byte forms, FORMAT_D16_X/HI_X, and FORMAT_D16_XYZ's last register). The MUBUF/MTBUF decoders do not list
        // the destination as a source, as the DS and FLAT D16 loads do, so it is read here.
        private static bool KeepsHalfOfALoadedRegister(string opcode) =>
            opcode.StartsWith("BufferLoad", StringComparison.Ordinal) || opcode.StartsWith("TBufferLoad", StringComparison.Ordinal)
                ? opcode.Contains("D16", StringComparison.Ordinal) &&
                  !opcode.EndsWith("D16Xy", StringComparison.Ordinal) && !opcode.EndsWith("D16Xyzw", StringComparison.Ordinal)
                : false;

        // ---- SGPRs (constants only) and EXEC ----

        private void TransferScalars(Gen5ShaderInstruction instruction, State state)
        {
            var opcode = instruction.Opcode;
            void Clear(uint register, uint count)
            {
                for (var offset = 0u; offset < count; offset++)
                {
                    if (register + offset < ScalarCount)
                    {
                        state.Scalars[register + offset] = null;
                        state.Facts[register + offset] = null;
                        if (state.LaneMasks.Length != 0)
                        {
                            state.LaneMasks = LaneMask.WithoutCopy(state.LaneMasks, (int)(register + offset));
                        }

                        if (!_wave32 && register + offset > 0)
                        {
                            state.Facts[register + offset - 1] = null;
                        }
                    }
                }
            }

            uint? constant = null;
            if (opcode == "SMovB32" && instruction.Sources.Count == 1)
            {
                var source = instruction.Sources[0];
                constant = source.Kind switch
                {
                    Gen5OperandKind.LiteralConstant => source.Value,
                    Gen5OperandKind.EncodedConstant => source.Value switch
                    {
                        128 => 0u,
                        240 => 0x3F000000u,
                        241 => 0xBF000000u,
                        242 => 0x3F800000u,
                        243 => 0xBF800000u,
                        244 => 0x40000000u,
                        245 => 0xC0000000u,
                        246 => 0x40800000u,
                        247 => 0xC0800000u,
                        _ => null,
                    },
                    Gen5OperandKind.ScalarRegister when source.Value < ScalarCount => state.Scalars[source.Value],
                    _ => null,
                };
            }

            foreach (var (register, count) in _now.ScalarWrites)
            {
                Clear(register, count);
            }

            if (constant is { } bits && instruction.Destinations.Count == 1 &&
                instruction.Destinations[0] is { Kind: Gen5OperandKind.ScalarRegister, Value: < ScalarCount } scalar)
            {
                state.Scalars[scalar.Value] = bits;
            }
        }

        // Tracks which epochs' lanes contain the EXEC: a mask saved from EXEC restores its epoch,
        // a mask ANDed into EXEC stays inside the epochs containing the operand, a V_CMPX inside
        // those of the EXEC it compares under, and the source of a whole-quad EXEC is inside it.
        private void TransferExec(Gen5ShaderInstruction instruction, ExecBefore input, State state)
        {
            if (_now.WritesExec || _now.ScalarDestination is not null)
            {
                TransferMasks(instruction, input, state);
            }
        }

        private void TransferMasks(Gen5ShaderInstruction instruction, ExecBefore input, State state)
        {
            var opcode = instruction.Opcode;
            // The operation on whole masks. In a wave32 the low half of a 64-bit one is that too.
            var operation = opcode.EndsWith("B64", StringComparison.Ordinal) || _wave32 && opcode.EndsWith("B32", StringComparison.Ordinal)
                ? opcode[..^3]
                : string.Empty;
            var current = new ExecFact(input.Epoch, input.Within, input.Rest);
            ExecFact? Fact(int index) => index == 0 ? input.First : input.Second;
            int[] Containing(int index) => Fact(index)?.Containing ?? [];
            // Epoch whole without the lanes of the mask taken.
            static ExecRest? Without(ExecFact? whole, ExecFact? taken) =>
                whole is { Exact: >= 0 } && taken is not null ? new ExecRest(taken.Containing, whole.Exact) : null;
            var destination = _now.ScalarDestination;
            if (!_now.WritesExec)
            {
                if (destination is { } mask)
                {
                    state.Facts[mask] = operation switch
                    {
                        "SMov" => Fact(0),
                        "VReadlane" => ReadLaneMask(instruction, mask, state),
                        "SAnd" when Union(Containing(0), Containing(1)) is { Length: > 0 } both => new ExecFact(-1, both),
                        "SAndn2" when Containing(0) is { Length: > 0 } first => new ExecFact(-1, first, Without(Fact(0), Fact(1))),
                        _ => state.Facts[mask],
                    };
                }

                return;
            }

            var laneless = input.Void;
            if (input.Empty)
            {
                // Said of the EXEC without lanes, before there may be some again. (No instruction that writes EXEC writes
                // a VGPR too, so the registers are still as it found them.)
                (state.Epoch, state.Within, state.Rest) = (input.Epoch, input.Within, input.Rest);
                laneless = state.VoidWithoutLanes();
                for (var register = 0; register < VectorCount; register++)
                {
                    state.Plain[register] = state.PlainHere(register);
                }
            }

            var epoch = (int)instruction.Pc + 1;
            var within = Array.Empty<int>();
            ExecRest? rest = null;
            if (opcode.Contains("Saveexec", StringComparison.Ordinal))
            {
                switch (operation)
                {
                    case "SAndSaveexec":
                        within = Union(Containing(0), current.Containing);
                        break;
                    case "SAndn1Saveexec":
                        within = current.Containing;
                        rest = Without(current, Fact(0));
                        break;
                    case "SAndn2Saveexec":
                        within = Containing(0);
                        rest = Without(Fact(0), current);
                        break;
                }

                if (destination is { } saved and not 126 && operation.Length != 0)
                {
                    state.Facts[saved] = current;
                }
            }
            else if (opcode.StartsWith("VCmpx", StringComparison.Ordinal))
            {
                // A lane outside EXEC compares to 0: V_CMPX only takes lanes away.
                within = current.Containing;
            }
            else if (destination == 126)
            {
                switch (operation)
                {
                    case "SMov" when Fact(0) is { Exact: >= 0 } restored:
                        epoch = restored.Exact;
                        within = restored.Within;
                        rest = restored.Rest;
                        break;
                    case "SMov":
                        within = Containing(0);
                        rest = Fact(0)?.Rest;
                        break;
                    case "SAndn2":
                        within = Containing(0);
                        rest = Without(Fact(0), Fact(1));
                        break;
                    case "SAnd":
                        within = Union(Containing(0), Containing(1));
                        break;
                    case "SWqm" when instruction.Sources[0] is { Kind: Gen5OperandKind.ScalarRegister, Value: <= 126 } quad:
                        // Whole quads hold the source and every mask inside it, such as the copy of EXEC taken just before.
                        if (quad.Value != 126)
                        {
                            state.Facts[quad.Value] ??= new ExecFact(-1, []);
                        }

                        for (var register = 0; register < ScalarCount; register++)
                        {
                            if (state.Facts[register] is { } known &&
                                (register == quad.Value || Fact(0) is { Exact: >= 0 } source && known.Containing.Contains(source.Exact)))
                            {
                                state.Facts[register] = known with { Within = Union(known.Within, [epoch]) };
                            }
                        }

                        state.LaneMasks = Array.ConvertAll(state.LaneMasks, held =>
                            quad.Value != 126 && held.Copy == quad.Value ||
                            Fact(0) is { Exact: >= 0 } source && held.Fact.Containing.Contains(source.Exact)
                                ? held with { Fact = held.Fact with { Within = Union(held.Fact.Within, [epoch]) } }
                                : held);
                        break;
                }
            }

            state.Epoch = epoch;
            state.Within = within.Where(value => value != epoch).ToArray();
            state.Rest = rest;
            Array.Fill(state.PlainOutside, State.NoEpoch);
            // An EXEC restored from a saved mask is the one its epoch names; any other write makes the epoch anew.
            state.Void = epoch == (int)instruction.Pc + 1 ? laneless.Where(value => value != epoch).ToArray() : laneless;
        }

        internal static bool WritesExec(Gen5ShaderInstruction instruction)
        {
            var opcode = instruction.Opcode;
            if (opcode.StartsWith("VCmpx", StringComparison.Ordinal) || opcode.Contains("Saveexec", StringComparison.Ordinal) ||
                opcode.Contains("Wrexec", StringComparison.Ordinal))
            {
                return true;
            }

            if (instruction.Control is Gen5Vop3Control { ScalarDestination: >= 125 and <= 127 } or
                Gen5SdwaControl { ScalarDestination: >= 125 and <= 127 })
            {
                return true;
            }

            return instruction.Destinations.Any(destination =>
                destination.Kind == Gen5OperandKind.ScalarRegister && destination.Value is >= 125 and <= 127);
        }
    }
}
