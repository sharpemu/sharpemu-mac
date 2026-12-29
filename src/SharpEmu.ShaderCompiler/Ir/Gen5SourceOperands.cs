// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>
/// How many registers an instruction reads from each of its source operands, and whether it writes VCC without naming it.
/// The widths of the ALU encodings are exact (a test compares every opcode with LLVM's), so an analysis may take a register
/// no operand covers as not read.
/// </summary>
public static class Gen5SourceOperands
{
    /// <summary>The registers read from source <paramref name="index"/>, counted from the one it names; 0 for an operand
    /// field the opcode does not have. Exact for ALU instructions, never too few for any other.</summary>
    public static uint Width(Gen5ShaderInstruction instruction, int index)
    {
        var opcode = instruction.Opcode;
        switch (instruction.Encoding)
        {
            case Gen5ShaderEncoding.Sop1 or Gen5ShaderEncoding.Sop2 or Gen5ShaderEncoding.Sopc or Gen5ShaderEncoding.Sopk:
                return ScalarAluWidth(opcode, index);
            case Gen5ShaderEncoding.Vop1 or Gen5ShaderEncoding.Vop2 or Gen5ShaderEncoding.Vopc:
                return VectorAluWidth(opcode, index);
            case Gen5ShaderEncoding.Vop3 or Gen5ShaderEncoding.Vop3p:
                return IsUnusedField(instruction, index) ? 0u : VectorAluWidth(opcode, index);
            case Gen5ShaderEncoding.Smrd or Gen5ShaderEncoding.Smem when opcode.StartsWith("SLoad", StringComparison.Ordinal):
                return index == 0 ? 2u : 1u;
            case Gen5ShaderEncoding.Smrd or Gen5ShaderEncoding.Smem when opcode.StartsWith("SBufferLoad", StringComparison.Ordinal):
                return index == 0 ? 4u : 1u;
            case Gen5ShaderEncoding.Mubuf or Gen5ShaderEncoding.Mtbuf when index >= 1:
                // The vector address, the buffer resource, the scalar offset, then M0 for an LDS load.
                return index == 1 ? 4u : 1u;
            case Gen5ShaderEncoding.Mimg when instruction.Control is Gen5ImageControl && index >= instruction.Sources.Count - 2 &&
                instruction.Sources[^2].Kind == Gen5OperandKind.ScalarRegister &&
                instruction.Sources[^1].Kind == Gen5OperandKind.ScalarRegister:
                // The vector addresses, the image resource, then the sampler field, which only sampling opcodes have.
                return index == instruction.Sources.Count - 2 ? 8u : Gen5ImageOpcodes.UsesSampler(opcode) ? 4u : 0u;
            case Gen5ShaderEncoding.Flat:
                return 2u;
            case Gen5ShaderEncoding.Smrd or Gen5ShaderEncoding.Smem or Gen5ShaderEncoding.Mubuf or Gen5ShaderEncoding.Mtbuf or
                Gen5ShaderEncoding.Mimg or Gen5ShaderEncoding.Ds:
                return 8u;
            default:
                return 2u;
        }
    }

    /// <summary>Whether a VOP3 or VOP3P source is a field the opcode does not have. The decoder lists three sources for each
    /// of them, and an assembler leaves the spare ones 0, which reads as s0; any other value is taken as a read.</summary>
    public static bool IsUnusedField(Gen5ShaderInstruction instruction, int index) =>
        instruction.Sources[index] is { Kind: Gen5OperandKind.ScalarRegister, Value: 0 } && instruction.Encoding switch
        {
            Gen5ShaderEncoding.Vop3 => index >= Vop3SourceCount((instruction.Words[0] >> 16) & 0x3FF),
            Gen5ShaderEncoding.Vop3p => index >= Vop3pSourceCount((instruction.Words[0] >> 16) & 0x7F),
            _ => false,
        };

    /// <summary>Whether a vector instruction writes VCC without naming a scalar destination: a VOPC compare, a VOP2 carry,
    /// a V_DIV_SCALE. V_CMPX writes EXEC only.</summary>
    public static bool WritesVccUnnamed(Gen5ShaderInstruction instruction)
    {
        var opcode = instruction.Opcode;
        if (!opcode.StartsWith('V') || opcode.StartsWith("VCmpx", StringComparison.Ordinal) ||
            instruction.Control is Gen5Vop3Control { ScalarDestination: not null } or Gen5SdwaControl { ScalarDestination: not null })
        {
            return false;
        }

        return opcode.StartsWith("VCmp", StringComparison.Ordinal) || IsCarryOut(opcode) ||
            opcode.StartsWith("VDivScale", StringComparison.Ordinal);
    }

    /// <summary>V_MAC, V_FMAC and their kin: the destination is also the third operand, which the instruction does not list.</summary>
    public static bool IsMultiplyAccumulate(string opcode) => opcode.Contains("mac", StringComparison.OrdinalIgnoreCase);

    private static bool IsCarryOut(string opcode) => IsCarryIn(opcode) || opcode is "VAddCoU32" or "VSubCoU32" or "VSubrevCoU32";

    private static bool IsCarryIn(string opcode) => opcode is "VAddCoCiU32" or "VSubCoCiU32" or "VSubrevCoCiU32" or
        "VAddcU32" or "VSubbU32" or "VSubbrevU32";

    private static uint ScalarAluWidth(string opcode, int index)
    {
        switch (opcode)
        {
            // The decoder lists the source field, which the opcode does not have.
            case "SGetpcB64":
                return 0u;
            // A bit number, or a bit count and an offset.
            case "SBitset0B64" or "SBitset1B64" or "SBfmB64":
                return 1u;
            // The value, then a shift amount, a field or a bit number.
            case "SLshlB64" or "SLshrB64" or "SAshrI64" or "SBfeU64" or "SBfeI64" or "SBitcmp0B64" or "SBitcmp1B64":
                return index == 0 ? 2u : 1u;
            default:
                return opcode.EndsWith("64", StringComparison.Ordinal) ? 2u : 1u;
        }
    }

    /// <summary>The registers a VOP1, VOP2, VOPC or VOP3 opcode reads from source <paramref name="index"/>, which it has.</summary>
    internal static uint VectorAluWidth(string opcode, int index)
    {
        switch (opcode)
        {
            case "VCndmaskB32" or "VMadU64U32" or "VMadI64I32":
                return index == 2 ? 2u : 1u;
            case "VLshlrevB64" or "VLshrrevB64" or "VAshrrevI64":
                return index == 1 ? 2u : 1u;
            case "VLdexpF64" or "VTrigPreopF64" or "VCmpClassF64" or "VCmpxClassF64":
                return index == 0 ? 2u : 1u;
            case "VQsadPkU16U8" or "VMqsadPkU16U8":
                return index == 1 ? 1u : 2u;
            case "VMqsadU32U8":
                return index switch { 0 => 2u, 1 => 1u, _ => 4u };
        }

        if (IsCarryIn(opcode))
        {
            return index == 2 ? 2u : 1u;
        }

        return opcode.Contains("64", StringComparison.Ordinal) && !opcode.StartsWith("VCvtF64", StringComparison.Ordinal) ? 2u : 1u;
    }

    private static int Vop3SourceCount(uint opcode) => opcode switch
    {
        < 0x100 => 2,
        0x101 or 0x128 or 0x129 or 0x12A => 3,
        < 0x140 => 2,
        >= 0x164 and <= 0x16C => 2,
        0x174 => 2,
        < 0x180 => 3,
        < 0x200 => 1,
        >= 0x2FF and <= 0x31F => 2,
        >= 0x360 and <= 0x36C => 2,
        0x376 or 0x37F => 2,
        _ => 3,
    };

    private static int Vop3pSourceCount(uint opcode) =>
        opcode is 0x00 or 0x09 or 0x0E or (>= 0x13 and <= 0x19) or (>= 0x20 and <= 0x22) ? 3 : 2;
}
