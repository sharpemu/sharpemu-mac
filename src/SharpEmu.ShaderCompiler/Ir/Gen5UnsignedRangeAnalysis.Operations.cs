// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

public static partial class Gen5UnsignedRangeAnalysis
{
    // The SDWA selection of all 32 bits.
    private const uint WholeDword = 6;

    /// <summary>
    /// The comparison of two 32-bit integers an instruction makes: S_CMP and S_CMPK into SCC, V_CMP into a lane mask,
    /// V_CMPX into EXEC. Not one under DPP, which reads another lane's register, nor one of parts of a register.
    /// </summary>
    private static bool TryDecodeCompare(
        Gen5ShaderInstruction instruction, out Gen5Relation relation, out bool signed, out Gen5Operand left, out Gen5Operand right)
    {
        relation = default;
        signed = false;
        left = right = default;
        var opcode = instruction.Opcode;
        var start = opcode.StartsWith("VCmpx", StringComparison.Ordinal) || opcode.StartsWith("SCmpk", StringComparison.Ordinal) ? 5
            : opcode.StartsWith("VCmp", StringComparison.Ordinal) || opcode.StartsWith("SCmp", StringComparison.Ordinal) ? 4 : 0;
        if (start == 0 || opcode.Length != start + 5)
        {
            return false;
        }

        signed = opcode.EndsWith("I32", StringComparison.Ordinal);
        if (!signed && !opcode.EndsWith("U32", StringComparison.Ordinal) || !IsPlain(instruction, compare: true))
        {
            return false;
        }

        switch (opcode.AsSpan(start, 2))
        {
            case "Lt": relation = Gen5Relation.Less; break;
            case "Le": relation = Gen5Relation.LessOrEqual; break;
            case "Eq": relation = Gen5Relation.Equal; break;
            case "Ne" or "Lg": relation = Gen5Relation.NotEqual; break;
            case "Ge": relation = Gen5Relation.GreaterOrEqual; break;
            case "Gt": relation = Gen5Relation.Greater; break;
            default: return false;
        }

        if (instruction.Encoding == Gen5ShaderEncoding.Sopk)
        {
            if (instruction.Destinations is not [var tested])
            {
                return false;
            }

            left = tested;
            // The unsigned forms extend the immediate with zeros.
            right = new Gen5Operand(Gen5OperandKind.LiteralConstant, signed ? Immediate(instruction) : instruction.Words[0] & 0xFFFF);
            return true;
        }

        if (instruction.Sources.Count < 2)
        {
            return false;
        }

        left = instruction.Sources[0];
        right = instruction.Sources[1];
        return true;
    }

    // The mask a vector comparison writes.
    private static uint CompareMask(Gen5ShaderInstruction instruction) =>
        instruction.Opcode.StartsWith("VCmpx", StringComparison.Ordinal) ? ExecLow : instruction.Control switch
        {
            Gen5Vop3Control { ScalarDestination: { } destination } => destination,
            Gen5SdwaControl { ScalarDestination: { } destination } => destination,
            _ => Vcc,
        };

    private static uint Immediate(Gen5ShaderInstruction instruction) => unchecked((uint)(short)(instruction.Words[0] & 0xFFFF));

    // Whole registers in and out, in the instruction's own lane: no modifier, clamp or selection.
    private static bool IsPlain(Gen5ShaderInstruction instruction, bool compare = false) => instruction.Control switch
    {
        null => true,
        Gen5Vop3Control vop3 => (compare || vop3.ScalarDestination is null) && vop3 is
        {
            AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false, OperandSelect: 0,
        },
        Gen5SdwaControl sdwa => (compare || (sdwa.ScalarDestination is null && sdwa.DestinationSelect == WholeDword)) && sdwa is
        {
            Source0Select: WholeDword, Source1Select: WholeDword, AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false,
        },
        _ => false,
    };

    // Whether Compute may know the result, so that its operands are worth following.
    private static bool IsComputed(Gen5ShaderInstruction instruction) =>
        instruction.Encoding is Gen5ShaderEncoding.Sop1 or Gen5ShaderEncoding.Sop2 or Gen5ShaderEncoding.Sopk or
            Gen5ShaderEncoding.Vop1 or Gen5ShaderEncoding.Vop2 or Gen5ShaderEncoding.Vop3 &&
        ComputedOpcodes.Contains(instruction.Opcode) && IsPlain(instruction);

    private static readonly HashSet<string> ComputedOpcodes = new(StringComparer.Ordinal)
    {
        "SMovB32", "SMovkI32", "SAddkI32", "SMulkI32", "SCmovkI32", "SNotB32", "SFF1I32B32",
        "SAddU32", "SAddI32", "SSubU32", "SSubI32", "SMulI32", "SMulHiU32", "SAndB32", "SAndn2B32", "SOrB32", "SXorB32",
        "SLshlB32", "SLshrB32", "SAshrI32", "SBfmB32", "SBfeU32", "SCselectB32", "SMinU32", "SMaxU32", "SMinI32", "SMaxI32",
        "SLshl1AddU32", "SLshl2AddU32", "SLshl3AddU32", "SLshl4AddU32", "SPackLlB32B16",
        "VMovB32", "VReadfirstlaneB32", "VNotB32", "VFfblB32",
        "VAddU32", "VAddI32", "VAddNcI32", "VSubU32", "VSubI32", "VSubNcI32", "VSubrevU32", "VSubrevI32", "VAdd3U32",
        "VMulLoU32", "VMulLoI32", "VMulU32U24", "VMulHiU32", "VMadU32U24", "VMulI32I24", "VMadI32I24",
        "VLshlAddU32", "VAddLshlU32", "VLshlOrU32", "VAndOrB32", "VOr3U32", "VXadU32",
        "VAndB32", "VOrB32", "VXorB32", "VXor3B32", "VBfiB32", "VBfeU32", "VBfmB32", "VBcntU32B32",
        "VLshlB32", "VLshlrevB32", "VLshrB32", "VLshrrevB32", "VAshrI32", "VAshrrevI32",
        "VMinU32", "VMaxU32", "VMinI32", "VMaxI32", "VMin3U32", "VMax3U32", "VMin3I32", "VMax3I32", "VMed3U32", "VMed3I32",
        "VCndmaskB32", "VMbcntLoU32B32", "VMbcntHiU32B32",
    };

    private sealed partial class Flow
    {
        // The range of the one register the instruction writes; null when nothing is known of it.
        private Gen5UnsignedRange? Compute(State state, Gen5ShaderInstruction instruction)
        {
            if (!IsComputed(instruction))
            {
                return null;
            }

            var sources = instruction.Sources;
            Gen5UnsignedRange S(int index) => Read(state, sources[index]);
            Gen5UnsignedRange Low24(int index) => S(index) & Gen5UnsignedRange.Constant(0xFFFFFF);
            var count = sources.Count;
            if (instruction.Encoding == Gen5ShaderEncoding.Sopk)
            {
                var immediate = Gen5UnsignedRange.Constant(Immediate(instruction));
                var current = Read(state, instruction.Destinations[0]);
                return instruction.Opcode switch
                {
                    "SMovkI32" => immediate,
                    "SAddkI32" => current + immediate,
                    "SMulkI32" => current * immediate,
                    "SCmovkI32" => Gen5UnsignedRange.Union(immediate, current),
                    _ => null,
                };
            }

            switch (instruction.Opcode)
            {
                case "SMovB32" or "VMovB32" when count >= 1:
                    return S(0);
                case "SNotB32" or "VNotB32" when count >= 1:
                    return ~S(0);
                case "SFF1I32B32" or "VFfblB32" when count >= 1:
                    // All ones for a source of 0.
                    return S(0).Low > 0 ? Gen5UnsignedRange.Between(0, 31) : null;
                case "VReadfirstlaneB32" when count >= 1:
                    // The first running lane, or lane 0 when none runs.
                    return SlotOf(sources[0]) is >= 0 and var slot && state.HasIdle && KeyOf(sources[0]) >= ScalarCount
                        ? Gen5UnsignedRange.Union(state.Active[slot], state.Idle[slot]) : S(0);
            }

            if (count < 2)
            {
                return null;
            }

            switch (instruction.Opcode)
            {
                case "SAddU32" or "SAddI32" or "VAddU32" or "VAddI32" or "VAddNcI32":
                    return S(0) + S(1);
                case "SSubU32" or "SSubI32" or "VSubU32" or "VSubI32" or "VSubNcI32":
                    return S(0) - S(1);
                case "VSubrevU32" or "VSubrevI32":
                    return S(1) - S(0);
                case "SMulI32" or "VMulLoU32" or "VMulLoI32":
                    return S(0) * S(1);
                case "VMulU32U24":
                    return Low24(0) * Low24(1);
                case "VMulI32I24":
                    return SignedProduct24(S(0), S(1));
                case "SMulHiU32" or "VMulHiU32":
                    return Gen5UnsignedRange.MultiplyHigh(S(0), S(1));
                case "SAndB32" or "VAndB32":
                    return S(0) & S(1);
                case "SAndn2B32":
                    // Bits of any other mask only take away.
                    return S(1).IsConstant ? S(0) & ~S(1) : S(0) & Gen5UnsignedRange.Any;
                case "SOrB32" or "VOrB32":
                    return S(0) | S(1);
                case "SXorB32" or "VXorB32":
                    // A register with itself is the way to write 0.
                    return sources[0] == sources[1] ? Gen5UnsignedRange.Constant(0) : S(0) ^ S(1);
                case "SLshlB32" or "VLshlB32":
                    return Gen5UnsignedRange.ShiftLeft(S(0), S(1));
                case "VLshlrevB32":
                    return Gen5UnsignedRange.ShiftLeft(S(1), S(0));
                case "SLshrB32" or "VLshrB32":
                    return Gen5UnsignedRange.ShiftRight(S(0), S(1));
                case "VLshrrevB32":
                    return Gen5UnsignedRange.ShiftRight(S(1), S(0));
                case "SAshrI32" or "VAshrI32":
                    return Gen5UnsignedRange.ShiftRightSigned(S(0), S(1));
                case "VAshrrevI32":
                    return Gen5UnsignedRange.ShiftRightSigned(S(1), S(0));
                case "SBfmB32" or "VBfmB32":
                    return S(0).IsConstant && S(1).IsConstant
                        ? Gen5UnsignedRange.Constant(((1u << (int)(S(0).Low & 31)) - 1) << (int)(S(1).Low & 31))
                        : null;
                case "SBfeU32":
                {
                    if (!S(1).IsConstant)
                    {
                        return null;
                    }

                    // The width clamps to the bits above the offset.
                    var offset = S(1).Low & 31;
                    return Gen5UnsignedRange.Field(S(0), Gen5UnsignedRange.Constant(offset), Math.Min((S(1).Low >> 16) & 0x7F, 32 - offset));
                }
                case "SCselectB32":
                    return Gen5UnsignedRange.Union(
                        Assuming(S(0), sources[0], state.Scc, holds: true), Assuming(S(1), sources[1], state.Scc, holds: false));
                case "SMinU32" or "VMinU32":
                    return Gen5UnsignedRange.Min(S(0), S(1));
                case "SMaxU32" or "VMaxU32":
                    return Gen5UnsignedRange.Max(S(0), S(1));
                case "SMinI32" or "VMinI32":
                    return Unsigned(SignedMin(S(0).Signed, S(1).Signed));
                case "SMaxI32" or "VMaxI32":
                    return Unsigned(SignedMax(S(0).Signed, S(1).Signed));
                case "SLshl1AddU32" or "SLshl2AddU32" or "SLshl3AddU32" or "SLshl4AddU32":
                    return Gen5UnsignedRange.ShiftLeft(S(0), Gen5UnsignedRange.Constant((uint)(instruction.Opcode[5] - '0'))) + S(1);
                case "SPackLlB32B16":
                    return (S(0) & Gen5UnsignedRange.Constant(0xFFFF)) | Gen5UnsignedRange.ShiftLeft(S(1), Gen5UnsignedRange.Constant(16));
                case "VBcntU32B32":
                    return Gen5UnsignedRange.PopCount(S(0)) + S(1);
                // The bits of the mask below the lane: at most its number of them, and 32 of the low half.
                case "VMbcntLoU32B32":
                    return Gen5UnsignedRange.Between(0, _entry.Wave32 ? 31u : 32u) + S(1);
                case "VMbcntHiU32B32":
                    return _entry.Wave32 ? S(1) : Gen5UnsignedRange.Between(0, 31) + S(1);
                case "VCndmaskB32":
                {
                    // The mask is VCC, or the third source.
                    var mask = count > 2 ? sources[2] is { Kind: Gen5OperandKind.ScalarRegister } named ? named.Value : ExecHigh : Vcc;
                    var fact = SingleFact(state, mask);
                    return Gen5UnsignedRange.Union(
                        Assuming(S(1), sources[1], fact, holds: true),
                        fact is { Exact: true } ? Assuming(S(0), sources[0], fact, holds: false) : S(0));
                }
            }

            if (count < 3)
            {
                return null;
            }

            switch (instruction.Opcode)
            {
                case "VAdd3U32":
                    return Gen5UnsignedRange.Sum((S(0), false), (S(1), false), (S(2), false));
                case "VMadU32U24":
                    return (Low24(0) * Low24(1)) + S(2);
                case "VMadI32I24":
                    return SignedProduct24(S(0), S(1)) + S(2);
                case "VLshlAddU32":
                    return Gen5UnsignedRange.ShiftLeft(S(0), S(1)) + S(2);
                case "VAddLshlU32":
                    return Gen5UnsignedRange.ShiftLeft(S(0) + S(1), S(2));
                case "VLshlOrU32":
                    return Gen5UnsignedRange.ShiftLeft(S(0), S(1)) | S(2);
                case "VAndOrB32":
                    return (S(0) & S(1)) | S(2);
                case "VOr3U32":
                    return S(0) | S(1) | S(2);
                case "VXor3B32":
                    return S(0) ^ S(1) ^ S(2);
                case "VXadU32":
                    return (S(0) ^ S(1)) + S(2);
                case "VBfiB32":
                    // Each result bit comes from one of the two, so the result has no bit that both lack, and may have none.
                    return S(0).IsConstant ? (S(0) & S(1)) | (~S(0) & S(2)) : (S(1) | S(2)) & Gen5UnsignedRange.Any;
                case "VBfeU32":
                {
                    var width = S(2) & Gen5UnsignedRange.Constant(31);
                    var field = Gen5UnsignedRange.Field(S(0), S(1), width.High);
                    // A narrower field may be anything below, down to 0.
                    return width.IsConstant ? field : field & Gen5UnsignedRange.Any;
                }
                case "VMin3U32":
                    return Gen5UnsignedRange.Min(Gen5UnsignedRange.Min(S(0), S(1)), S(2));
                case "VMax3U32":
                    return Gen5UnsignedRange.Max(Gen5UnsignedRange.Max(S(0), S(1)), S(2));
                case "VMed3U32":
                    return Gen5UnsignedRange.Max(
                        Gen5UnsignedRange.Min(S(0), S(1)), Gen5UnsignedRange.Min(Gen5UnsignedRange.Max(S(0), S(1)), S(2)));
                case "VMin3I32":
                    return Unsigned(SignedMin(SignedMin(S(0).Signed, S(1).Signed), S(2).Signed));
                case "VMax3I32":
                    return Unsigned(SignedMax(SignedMax(S(0).Signed, S(1).Signed), S(2).Signed));
                case "VMed3I32":
                    return Unsigned(SignedMax(
                        SignedMin(S(0).Signed, S(1).Signed), SignedMin(SignedMax(S(0).Signed, S(1).Signed), S(2).Signed)));
                default:
                    return null;
            }
        }

        // The operand's range where the comparison came out as holds says, when it was the operand that was compared.
        private static Gen5UnsignedRange Assuming(Gen5UnsignedRange range, Gen5Operand operand, Fact? compared, bool holds)
        {
            if (compared is not { } fact || KeyOf(operand) is not (>= 0 and var key))
            {
                return range;
            }

            var relation = holds ? fact.Relation : Opposite(fact.Relation);
            return fact.Left.Register == key ? range.Where(relation, fact.Right.Value, fact.Signed)
                : fact.Right.Register == key ? range.Where(Mirrored(relation), fact.Left.Value, fact.Signed)
                : range;
        }

        // Bits 23..0 of each factor are a signed number: the product is the unsigned one while neither sign bit can be set.
        private static Gen5UnsignedRange SignedProduct24(Gen5UnsignedRange a, Gen5UnsignedRange b) =>
            a.High < 1u << 23 && b.High < 1u << 23 ? a * b : Gen5UnsignedRange.Any;

        private static Gen5UnsignedRange Unsigned((int Low, int High) range) => Gen5UnsignedRange.FromSigned(range.Low, range.High);

        private static (int Low, int High) SignedMin((int Low, int High) a, (int Low, int High) b) =>
            (Math.Min(a.Low, b.Low), Math.Min(a.High, b.High));

        private static (int Low, int High) SignedMax((int Low, int High) a, (int Low, int High) b) =>
            (Math.Max(a.Low, b.Low), Math.Max(a.High, b.High));
    }
}
