// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>What the body of a waterfall loop does with the value it goes round for.</summary>
[Flags]
public enum Gen5WaterfallKinds : byte
{
    None = 0,

    /// <summary>A relative move: the value picks a register.</summary>
    Register = 1,

    /// <summary>A buffer access through a descriptor picked by the value.</summary>
    Buffer = 2,

    /// <summary>An image instruction through a descriptor picked by the value.</summary>
    Image = 4,
}

/// <summary>A loop that one pass can stand for.</summary>
/// <param name="HeadPc">The first instruction of the loop.</param>
/// <param name="BranchPc">The branch back to it. One pass never takes it.</param>
/// <param name="FirstLanes">The V_READFIRSTLANE_B32s: each lane takes its own value instead.</param>
/// <param name="RemovedPcs">What only keeps account of the lanes left: the compares, the saved masks and their narrowing.</param>
/// <param name="ClearPc">The write that leaves EXEC without a lane after the last pass, and SCC 0.</param>
public sealed record Gen5OnePassWaterfall(uint HeadPc, uint BranchPc, Gen5WaterfallKinds Kinds, IReadOnlyList<uint> FirstLanes,
    IReadOnlyList<uint> RemovedPcs, uint ClearPc);

/// <summary>
/// Waterfall loops. A guest instruction takes its descriptor, or the index of a relative move, from a scalar register. Where lanes may
/// need different ones, the compiler goes round once for each value:
///     loop: V_READFIRSTLANE_B32 s106, v5          or   S_MOV_B32 s13, exec
///           V_CMP_EQ_U32 s58, s106, v5             loop: V_READFIRSTLANE_B32 s8, v19
///           S_AND_SAVEEXEC_B32 s107, s58                V_CMPX_EQ_U32 s8, v19
///           S_LSHL_B32 s106, s106, 5                    S_MOV_B32 m0, s8
///           S_BUFFER_LOAD_DWORDX8 s[8:15], ...          V_MOVRELS_B32 v9, v0
///           IMAGE_SAMPLE ...                            S_ANDN2_B32 s13, s13, exec
///           S_ANDN2_B32 exec, s107, s58                 S_MOV_B32 exec, s13
///           S_CBRANCH_EXECNZ loop                       S_CBRANCH_SCC1 loop
/// A backend whose lanes may each hold their own scalars runs the body once, with every lane's own value.
///
/// Why that is the same. Let E be EXEC where the loop is entered. A pass runs its body with the lanes of E whose keys (the registers read
/// with V_READFIRSTLANE) equal the first lane's, and takes them out of E; the first lane is always among them, so the loop ends with E
/// empty, and each lane of E has run the body in exactly one pass, in which every key's scalar was equal to its own register. So a lane
/// computes in the one pass what it computed in its own, if
///   - the body gets nothing from another lane or another pass: only instructions known to work lane by lane are taken, no key is
///     written before it is compared, and no scalar is read in the loop before the loop writes it;
///   - nothing after the loop reads a scalar the body left, which was the last pass's. EXEC and SCC are 0 in both forms;
///   - the order in which lanes touch memory is free. Loads only: nothing in the loop changes what they read. One store: lanes with equal
///     keys already ran it together in no order, and which lanes have equal keys is up to the data. A second store, or a load beside a
///     store, would be ordered against the first within a pass, so those loops stay, and so do atomics.
/// A lane that is not in E holds scalars of its own, made from whatever its registers hold. It writes nothing, but a backend that reads
/// memory for it has to keep such an address from doing harm.
/// An image instruction with implicit derivatives reads its address in the four lanes of the quad, in EXEC or not, in every pass. One
/// pass gives it the same four addresses, if the loop does not write them. A backend has to take the derivative before anything makes
/// the lanes part: a sample can be given one, a gather or a level query cannot, so loops with those stay.
/// </summary>
public static class Gen5OnePassWaterfallAnalysis
{
    private const uint Vcc = 106;
    private const uint ExecLow = 126;
    private const uint ExecHigh = 127;
    private const int MaxInstructions = 128;

    // The SDWA selection of all 32 bits.
    private const uint WholeDword = 6;

    private sealed class RefusedException(string reason) : Exception(reason);

    /// <summary>The loops of a program that one pass can stand for, in program order.</summary>
    /// <param name="wave32">Whether the guest's EXEC is one register; null where that is not known, and each loop's own instructions
    /// tell.</param>
    /// <param name="singleMasks">Whether a compare writes one register of a mask in a wave32, and leaves the next one alone.</param>
    /// <param name="scalarReads">Every SGPR an instruction may read, VCC and M0 included where it does not name them.</param>
    /// <param name="refused">Told the head and the reason of each loop with a V_READFIRSTLANE that has to stay.</param>
    public static IReadOnlyList<Gen5OnePassWaterfall> Analyze(
        Gen5ShaderProgram program, bool? wave32, bool singleMasks, Func<Gen5ShaderInstruction, UInt128> scalarReads, Action<uint, string>? refused = null)
    {
        var instructions = program.Instructions;
        if (!instructions.Any(static instruction => instruction.Opcode == "VReadfirstlaneB32"))
        {
            return [];
        }

        var result = new List<Gen5OnePassWaterfall>();
        var indexByPc = new Dictionary<uint, int>(instructions.Count);
        for (var index = 0; index < instructions.Count; index++)
        {
            indexByPc[instructions[index].Pc] = index;
        }

        var targets = new Dictionary<uint, int>();
        foreach (var instruction in instructions)
        {
            if (Gen5IrBranchResolver.Instance.TryGetBranchTarget(instruction, out var target))
            {
                targets[target] = targets.GetValueOrDefault(target) + 1;
            }
        }

        UInt128[]? liveAfter = null;
        var equalToExec = new UInt128[]?[2];
        for (var last = 0; last < instructions.Count; last++)
        {
            if (!instructions[last].Opcode.StartsWith("SCbranch", StringComparison.Ordinal) && instructions[last].Opcode != "SBranch" ||
                !Gen5IrBranchResolver.Instance.TryGetBranchTarget(instructions[last], out var headPc) ||
                !indexByPc.TryGetValue(headPc, out var head) || head > last ||
                !ReadsFirstLane(head, last))
            {
                continue;
            }

            try
            {
                if (last - head > MaxInstructions)
                {
                    throw new RefusedException("a long loop");
                }

                liveAfter ??= Gen5ScalarUseAnalysis.LiveAfter(instructions, scalarReads, out _, Gen5ScalarUseAnalysis.CertainWrites, throughCopies: true)
                    ?? throw new RefusedException("control flow that cannot be followed");
                var narrow = wave32 ?? !HasWideMask(head, last);
                var single = narrow && singleMasks;
                var equal = equalToExec[narrow ? 1 : 0] ??= EqualToExec(instructions, narrow, single)
                    ?? throw new RefusedException("control flow that cannot be followed");
                result.Add(new Loop(instructions, head, last, targets, liveAfter, equal[head], narrow, single, scalarReads).Plan());
            }
            catch (RefusedException reason)
            {
                refused?.Invoke(headPc, reason.Message);
            }
        }

        return result;

        // S_ANDN2_B64 takes the lanes out of a 64-lane mask.
        bool HasWideMask(int first, int end)
        {
            for (var index = first; index < end; index++)
            {
                if (instructions[index].Opcode == "SAndn2B64")
                {
                    return true;
                }
            }

            return false;
        }

        bool ReadsFirstLane(int first, int end)
        {
            for (var index = first; index < end; index++)
            {
                if (instructions[index].Opcode == "VReadfirstlaneB32")
                {
                    return true;
                }
            }

            return false;
        }
    }

    private static UInt128 Bit(uint register) => UInt128.One << (int)register;

    private static UInt128 Bits(uint register, uint count)
    {
        UInt128 bits = 0;
        for (var offset = 0u; offset < count && register + offset < 128; offset++)
        {
            bits |= Bit(register + offset);
        }

        return bits;
    }

    private static bool IsScalar(Gen5Operand operand, out uint register)
    {
        register = operand.Value;
        return operand.Kind == Gen5OperandKind.ScalarRegister;
    }

    private static bool IsExec(Gen5Operand operand) => operand is { Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow };

    private sealed class Loop(
        IReadOnlyList<Gen5ShaderInstruction> instructions, int head, int last, Dictionary<uint, int> targets, UInt128[] liveAfter,
        UInt128 equalToExec, bool wave32, bool singleMasks, Func<Gen5ShaderInstruction, UInt128> scalarReads)
    {
        // The vector register each key was read from, by the number of the key.
        private readonly List<uint> _keys = [];

        // The key a scalar register holds.
        private readonly Dictionary<uint, int> _keyByScalar = [];

        // The masks saved in the loop. A mask is the lanes of E that match the keys whose bits are set, so 0 is E itself.
        private readonly Dictionary<uint, ulong> _masks = [];

        // EXEC as such a mask.
        private ulong _exec;

        private readonly List<uint> _firstLanes = [];
        private readonly List<uint> _removed = [];
        private UInt128 _written;
        private UInt128 _readFirst;
        private VectorRegisterSet _vectorsWritten;
        private Gen5WaterfallKinds _kinds;
        private int _loads;
        private int _stores;

        // The register of the lanes left, where the loop counts them down itself (the form on the right), and whether they are taken out.
        private uint? _left;
        private bool _leftTaken;
        private uint? _clearPc;

        private string MaskSuffix => wave32 ? "B32" : "B64";

        private ulong AllKeys => (1ul << _keys.Count) - 1;

        public Gen5OnePassWaterfall Plan()
        {
            for (var index = head; index < last; index++)
            {
                var instruction = instructions[index];
                if (index != head && targets.ContainsKey(instruction.Pc))
                {
                    throw new RefusedException("a branch into the loop");
                }

                Step(instruction);
            }

            if (targets.ContainsKey(instructions[last].Pc) && last != head)
            {
                throw new RefusedException("a branch into the loop");
            }

            // SCC is whether the lanes left are any since they were taken out: nothing a loop may hold after that writes it.
            if (_clearPc is not { } clearPc || instructions[last].Opcode is not ("SCbranchExecnz" or "SCbranchScc1"))
            {
                throw new RefusedException("a loop that does not go on while lanes are left");
            }

            if (_kinds == Gen5WaterfallKinds.None)
            {
                throw new RefusedException("a body that uses no descriptor or register index");
            }

            if (_left is { } left)
            {
                // It is EXEC again after each pass, so what holds on every way to the head holds where the loop is entered.
                if ((equalToExec & Bit(left)) == 0)
                {
                    throw new RefusedException("a count of lanes that may not be EXEC at entry");
                }

                _readFirst &= ~Mask(left);
            }

            if ((_readFirst & _written) != 0)
            {
                throw new RefusedException("a scalar carried from one pass to the next");
            }

            // The branch's own live registers hold those the head reads, which are the lanes left and what the loop leaves alone.
            if (last + 1 < instructions.Count &&
                (Gen5ScalarUseAnalysis.LiveBefore(instructions[last + 1], liveAfter[last + 1], scalarReads) & _written) != 0)
            {
                throw new RefusedException("a scalar of the last pass that is read after the loop");
            }

            return new Gen5OnePassWaterfall(instructions[head].Pc, instructions[last].Pc, _kinds, _firstLanes, _removed, clearPc);
        }

        private UInt128 Mask(uint register) => Bits(register, wave32 ? 1u : 2u);

        private void Step(Gen5ShaderInstruction instruction)
        {
            var opcode = instruction.Opcode;
            if (_clearPc is not null && opcode is not ("SWaitcnt" or "SNop"))
            {
                throw new RefusedException($"{opcode} after EXEC took the lanes left");
            }

            foreach (var source in instruction.Sources)
            {
                // VCCZ, EXECZ and SCC: a value of the wave.
                if (source is { Kind: Gen5OperandKind.EncodedConstant, Value: 251 or 252 or 253 })
                {
                    throw new RefusedException("a condition of the wave used as a value");
                }
            }

            if (opcode is "SWaitcnt" or "SNop" or "SClause")
            {
                return;
            }

            if (opcode == "VReadfirstlaneB32")
            {
                ReadFirstLane(instruction);
            }
            else if (opcode is "VCmpEqU32" or "VCmpEqI32" or "VCmpxEqU32" or "VCmpxEqI32")
            {
                Compare(instruction);
            }
            else if (!TryStepMask(instruction))
            {
                Body(instruction);
            }
        }

        private void ReadFirstLane(Gen5ShaderInstruction instruction)
        {
            if (instruction.Control is not (null or Gen5Vop3Control { AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false, OperandSelect: 0 }) ||
                instruction.Sources is not [{ Kind: Gen5OperandKind.VectorRegister, Value: var vector }, ..] ||
                instruction.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister, Value: < ExecLow and var scalar }])
            {
                throw new RefusedException("a lane read in another form");
            }

            if (_exec != 0)
            {
                throw new RefusedException("a lane read among some of the lanes");
            }

            if (_vectorsWritten.Contains(vector) || _keys.Count == 63)
            {
                throw new RefusedException("a key written in the loop");
            }

            WriteScalars(Bit(scalar));
            _keyByScalar[scalar] = _keys.Count;
            _keys.Add(vector);
            _firstLanes.Add(instruction.Pc);
        }

        private void Compare(Gen5ShaderInstruction instruction)
        {
            var sources = instruction.Sources;
            var whole = instruction.Control switch
            {
                null => true,
                Gen5Vop3Control control => control is { AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false, OperandSelect: 0 },
                Gen5SdwaControl control => control is { Source0Select: WholeDword, Source1Select: WholeDword, AbsoluteMask: 0, NegateMask: 0 },
                _ => false,
            };
            if (!whole || sources.Count < 2 || !(IsKey(sources[0], sources[1], out var key) || IsKey(sources[1], sources[0], out key)))
            {
                throw new RefusedException("a compare that is not of a key with its lane");
            }

            var match = _exec | (1ul << key);
            _removed.Add(instruction.Pc);
            if (instruction.Opcode.StartsWith("VCmpx", StringComparison.Ordinal))
            {
                _exec = match;
                return;
            }

            var destination = instruction.Control switch
            {
                Gen5Vop3Control { ScalarDestination: { } named } => named,
                Gen5SdwaControl { ScalarDestination: { } named } => named,
                _ => Vcc,
            };
            if (destination >= ExecLow)
            {
                throw new RefusedException("a compare in another form");
            }

            WriteScalars(Bits(destination, wave32 && singleMasks ? 1u : 2u));
            _masks[destination] = match;
        }

        private bool IsKey(Gen5Operand scalar, Gen5Operand vector, out int key)
        {
            key = 0;
            return IsScalar(scalar, out var register) && _keyByScalar.TryGetValue(register, out key) &&
                vector.Kind == Gen5OperandKind.VectorRegister && vector.Value == _keys[key] && !_vectorsWritten.Contains(vector.Value);
        }

        // The instructions that move the masks of lanes about. False for one that touches none.
        private bool TryStepMask(Gen5ShaderInstruction instruction)
        {
            var opcode = instruction.Opcode;
            var sources = instruction.Sources;
            var destination = instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: var named }, ..] ? named : (uint?)null;
            var operation = opcode.EndsWith(MaskSuffix, StringComparison.Ordinal) ? opcode[..^3] : string.Empty;
            switch (operation)
            {
                case "SAndSaveexec" when destination is < ExecLow and { } saved && sources is [var narrowed] && TryMask(narrowed, out var mask):
                {
                    var before = _exec;
                    _exec |= mask;
                    WriteScalars(Mask(saved));
                    _masks[saved] = before;
                    _removed.Add(instruction.Pc);
                    return true;
                }
                case "SMov" when destination is < ExecLow and { } saved && sources is [var moved] && IsExec(moved):
                    WriteScalars(Mask(saved));
                    _masks[saved] = _exec;
                    _removed.Add(instruction.Pc);
                    return true;
                case "SAnd" when destination == ExecLow && sources is [var first, var second] && TryMask(first, out var left) && TryMask(second, out var right):
                    _exec = left | right;
                    _removed.Add(instruction.Pc);
                    return true;
                case "SAndn2" when destination == ExecLow && sources is [var lanes, var done] && TryMask(lanes, out var all) && all == 0 &&
                    TryMask(done, out var ran):
                    RequireWholeBody(ran);
                    _clearPc = instruction.Pc;
                    return true;
                // S_ANDN2 s, s, exec with s from before the loop: the lanes left, if s was EXEC there.
                case "SAndn2" when destination is < ExecLow and { } count && sources is [var lanes, var done] &&
                    IsScalar(lanes, out var from) && from == count && !_masks.ContainsKey(count) && (_written & Mask(count)) == 0 && !_leftTaken &&
                    TryMask(done, out var ran):
                    RequireWholeBody(ran);
                    _left = count;
                    _leftTaken = true;
                    _readFirst |= Mask(count);
                    _written |= Mask(count);
                    _removed.Add(instruction.Pc);
                    return true;
                case "SMov" when destination == ExecLow && _leftTaken && sources is [var rest] && IsScalar(rest, out var restRegister) && restRegister == _left:
                    _clearPc = instruction.Pc;
                    return true;
                default:
                    return false;
            }
        }

        private bool TryMask(Gen5Operand operand, out ulong mask)
        {
            mask = _exec;
            return IsExec(operand) || (IsScalar(operand, out var register) && _masks.TryGetValue(register, out mask));
        }

        // The lanes a pass takes out are those that ran its body: the lanes that match every key.
        private void RequireWholeBody(ulong taken)
        {
            if (_keys.Count == 0 || taken != AllKeys || _exec != AllKeys)
            {
                throw new RefusedException("a pass that takes out other lanes than it ran");
            }
        }

        private void WriteScalars(UInt128 registers)
        {
            _written |= registers;
            for (var register = 0u; register < 128; register++)
            {
                if ((registers & Bit(register)) != 0)
                {
                    _keyByScalar.Remove(register);
                    _masks.Remove(register);
                    if (register != 0 && !wave32)
                    {
                        _masks.Remove(register - 1);
                    }
                }
            }

            if (_leftTaken && _left is { } left && (registers & Mask(left)) != 0)
            {
                throw new RefusedException("the lanes left are written again");
            }
        }

        private void Body(Gen5ShaderInstruction instruction)
        {
            if (_leftTaken)
            {
                throw new RefusedException($"{instruction.Opcode} after the lanes were taken out");
            }

            var reads = scalarReads(instruction);
            if ((reads & (Bit(ExecLow) | Bit(ExecHigh))) != 0 || _masks.Keys.Any(mask => (reads & Mask(mask)) != 0))
            {
                throw new RefusedException("a mask of lanes used in the body");
            }

            _readFirst |= reads & ~_written;
            var opcode = instruction.Opcode;
            if (instruction.Encoding is Gen5ShaderEncoding.Sop1 or Gen5ShaderEncoding.Sop2 or Gen5ShaderEncoding.Sopk or
                Gen5ShaderEncoding.Smem or Gen5ShaderEncoding.Smrd)
            {
                if (!IsScalarOfItsOperands(instruction))
                {
                    throw new RefusedException($"{opcode} in the body");
                }

                var written = Gen5LaneObservationAnalysis.ScalarWrites(instruction);
                if (instruction.Destinations.Any(static destination => destination is { Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow or ExecHigh }))
                {
                    throw new RefusedException("EXEC written in another form");
                }

                WriteScalars(written);
                return;
            }

            if (_keys.Count == 0 || _exec != AllKeys)
            {
                throw new RefusedException($"{opcode} outside the lanes that match");
            }

            switch (instruction)
            {
                case { Opcode: "VMovB32", Control: null }:
                    break;
                case { Opcode: "VMovrelsB32" or "VMovreldB32" or "VMovrelsdB32" or "VMovrelsd2B32", Control: null or Gen5Vop3Control }:
                    _kinds |= Gen5WaterfallKinds.Register;
                    break;
                case { Encoding: Gen5ShaderEncoding.Mubuf or Gen5ShaderEncoding.Mtbuf, Control: Gen5BufferMemoryControl { Lds: false } }
                    when opcode.TrimStart('T').StartsWith("BufferLoad", StringComparison.Ordinal):
                    _kinds |= Gen5WaterfallKinds.Buffer;
                    _loads++;
                    break;
                case { Encoding: Gen5ShaderEncoding.Mubuf or Gen5ShaderEncoding.Mtbuf, Control: Gen5BufferMemoryControl { Lds: false } }
                    when opcode.TrimStart('T').StartsWith("BufferStore", StringComparison.Ordinal):
                    _kinds |= Gen5WaterfallKinds.Buffer;
                    _stores++;
                    break;
                case { Encoding: Gen5ShaderEncoding.Mimg, Control: Gen5ImageControl image } when IsImageRead(opcode):
                    if (Gen5SingleLaneAnalysis.UsesImplicitDerivatives(opcode) && !opcode.StartsWith("ImageSample", StringComparison.Ordinal))
                    {
                        throw new RefusedException("a level of the quad that is not a sample's");
                    }

                    if (Gen5SingleLaneAnalysis.UsesImplicitDerivatives(opcode) && image.AddressRegisters.Any(address => _vectorsWritten.Contains(address)))
                    {
                        throw new RefusedException("an implicit derivative of an address the loop writes");
                    }

                    _kinds |= Gen5WaterfallKinds.Image;
                    _loads++;
                    break;
                default:
                    throw new RefusedException($"{opcode} in the body");
            }

            if (_stores > 1 || (_stores != 0 && _loads != 0))
            {
                throw new RefusedException("memory accesses with an order between them");
            }

            if (opcode == "VMovrelsB32" && instruction.Destinations is [{ Kind: Gen5OperandKind.VectorRegister, Value: var moved }, ..])
            {
                _vectorsWritten = _vectorsWritten.With(moved);
            }
            else if (_kinds.HasFlag(Gen5WaterfallKinds.Register) && opcode.StartsWith("VMovrel", StringComparison.Ordinal))
            {
                // A register that depends on the lane: any of them.
                _vectorsWritten = new VectorRegisterSet(UInt128.MaxValue, UInt128.MaxValue);
            }
            else if (Gen5VectorObservationAnalysis.TryDescribe(instruction, out var effect))
            {
                _vectorsWritten = _vectorsWritten.Union(effect.Writes);
            }
            else
            {
                throw new RefusedException($"{opcode} writes registers that are not known");
            }
        }

        // An instruction that gives each lane, from that lane's operands, what it gave the wave. Reads of memory count: the loop
        // stores through vector instructions only, and never beside a load.
        private static bool IsScalarOfItsOperands(Gen5ShaderInstruction instruction) =>
            instruction.Opcode is "SMovB32" or "SMovB64" or "SMovkI32" or "SLshlB32" or "SLshrB32" or "SAddU32" or "SAddI32" or "SAddkI32" or
                "SMulI32" or "SMulkI32" or "SAndB32" or "SOrB32" or "SLshl1AddU32" or "SLshl2AddU32" or "SLshl3AddU32" or "SLshl4AddU32" ||
            instruction.Opcode.StartsWith("SBufferLoadDword", StringComparison.Ordinal);

        private static bool IsImageRead(string opcode) =>
            opcode.StartsWith("ImageSample", StringComparison.Ordinal) || opcode.StartsWith("ImageGather", StringComparison.Ordinal) ||
            opcode is "ImageLoad" or "ImageLoadMip" or "ImageGetResinfo" or "ImageGetLod";
    }

    // The masks that are EXEC itself where an instruction starts, by their first register, on every way there. A compiler saves EXEC
    // once and copies it for each loop, so the count of a loop often comes from a save above it, past other branches.
    private static UInt128[]? EqualToExec(IReadOnlyList<Gen5ShaderInstruction> instructions, bool wave32, bool singleMasks)
    {
        if (Gen5VectorObservationAnalysis.BuildSuccessors(instructions) is not { } successors)
        {
            return null;
        }

        var equal = new UInt128[instructions.Count];
        Array.Fill(equal, UInt128.MaxValue);
        equal[0] = 0;
        for (var changed = true; changed;)
        {
            changed = false;
            for (var index = 0; index < instructions.Count; index++)
            {
                var after = After(instructions[index], equal[index]);
                foreach (var successor in successors[index])
                {
                    var met = equal[successor] & after;
                    changed |= met != equal[successor];
                    equal[successor] = met;
                }
            }
        }

        return equal;

        UInt128 After(Gen5ShaderInstruction instruction, UInt128 before)
        {
            // Only the move of a whole mask: EXEC is one register in a wave32, where nothing else shares the width.
            var move = instruction.Opcode == (wave32 ? "SMovB32" : "SMovB64");
            if (move && instruction.Destinations is [{ Kind: Gen5OperandKind.ScalarRegister, Value: var destination }, ..] &&
                instruction.Sources is [{ Kind: Gen5OperandKind.ScalarRegister, Value: var source }, ..])
            {
                if (destination == ExecLow)
                {
                    return (before & Bit(source)) != 0 ? before : source < ExecLow ? Bit(source) : 0;
                }

                var kept = Without(before, Bits(destination, wave32 ? 1u : 2u));
                return source == ExecLow || (before & Bit(source)) != 0 ? kept | Bit(destination) : kept;
            }

            return WritesExec(instruction) ? 0 : Without(before, Gen5LaneObservationAnalysis.ScalarWrites(instruction, singleMasks) |
                (instruction.Control is ShaderCallEntryControl call ? Gen5ScalarUseAnalysis.Pair(call.ReturnRegister) : 0));
        }

        UInt128 Without(UInt128 masks, UInt128 written) => masks & ~(wave32 ? written : written | (written >> 1));
    }

    private static bool WritesExec(Gen5ShaderInstruction instruction) =>
        instruction.Opcode.StartsWith("VCmpx", StringComparison.Ordinal) || instruction.Opcode.Contains("Saveexec", StringComparison.Ordinal) ||
        instruction.Opcode.Contains("Wrexec", StringComparison.Ordinal) || instruction.Opcode.StartsWith("SMovrel", StringComparison.Ordinal) ||
        instruction.Destinations.Any(static destination => destination is { Kind: Gen5OperandKind.ScalarRegister, Value: ExecLow or ExecHigh });
}
