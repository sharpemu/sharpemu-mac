// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

internal enum Gen5MaskOpKind : byte
{
    /// <summary>The destination is a copy of A.</summary>
    Copy,
    /// <summary>The destination is some subset of A.</summary>
    Subset,
    And,
    Or,
    /// <summary>Some subset of A | B.</summary>
    WithinEither,
    /// <summary>A or B, whole.</summary>
    Select,
}

/// <summary>An operand of a lane mask operation: an SGPR pair (a single SGPR in wave32), EXEC, the
/// constant 0, or anything else.</summary>
internal readonly record struct Gen5MaskOperand(Gen5MaskOperandKind Kind, uint Sgpr = 0);

internal enum Gen5MaskOperandKind : byte
{
    Unknown,
    Exec,
    Zero,
    Sgpr,
}

/// <summary>A write of a whole lane mask, by what is known of the result as a set of lanes.</summary>
internal readonly record struct Gen5MaskOp(Gen5MaskOperand Destination, Gen5MaskOpKind Kind, Gen5MaskOperand A, Gen5MaskOperand B)
{
    private const uint ExecLow = 126;
    private const uint Vcc = 106;

    /// <summary>
    /// The mask a scalar operation or a vector compare writes. Only the full wave's width counts: a 32-bit
    /// write in a wave64 keeps the other half. A compare writes 0 for the lanes EXEC has off; one under DPP may
    /// keep a lane's old bit and is not described. SAVEEXEC forms write two masks and are not described either.
    /// With singleMasks (a 32-lane wave) VCC_HI holds a mask like any SGPR; a pair cannot start there.
    /// </summary>
    public static bool TryDecode(Gen5ShaderInstruction instruction, bool wave32, out Gen5MaskOp operation, bool singleMasks = false)
    {
        operation = default;
        var opcode = instruction.Opcode;
        if (opcode.StartsWith("VCmp", StringComparison.Ordinal))
        {
            if (instruction.Control is Gen5DppControl or Gen5Dpp8Control)
            {
                return false;
            }

            var exec = new Gen5MaskOperand(Gen5MaskOperandKind.Exec);
            var target = opcode.StartsWith("VCmpx", StringComparison.Ordinal) ? ExecLow : instruction.Control switch
            {
                Gen5Vop3Control { ScalarDestination: { } sdst } => sdst,
                Gen5SdwaControl { ScalarDestination: { } sdst } => sdst,
                _ => Vcc,
            };
            operation = new Gen5MaskOp(Register(target, singleMasks), Gen5MaskOpKind.Subset, exec, default);
            return true;
        }

        if (!opcode.StartsWith('S') || !opcode.EndsWith(wave32 ? "B32" : "B64", StringComparison.Ordinal) ||
            instruction.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } destination])
        {
            return false;
        }

        var sources = instruction.Sources;
        Gen5MaskOpKind kind;
        switch (opcode[1..^3])
        {
            case "Mov" when sources.Count == 1:
                kind = Gen5MaskOpKind.Copy;
                break;
            case "Andn2" when sources.Count == 2:
                kind = Gen5MaskOpKind.Subset;
                break;
            case "And" when sources.Count == 2:
                kind = Gen5MaskOpKind.And;
                break;
            case "Or" when sources.Count == 2:
                kind = Gen5MaskOpKind.Or;
                break;
            case "Xor" when sources.Count == 2:
                kind = Gen5MaskOpKind.WithinEither;
                break;
            case "Cselect" when sources.Count == 2:
                kind = Gen5MaskOpKind.Select;
                break;
            default:
                return false;
        }

        operation = new Gen5MaskOp(Register(destination.Value, singleMasks), kind, Operand(sources[0], singleMasks),
            sources.Count > 1 ? Operand(sources[1], singleMasks) : default);
        return true;
    }

    // Inline constant 128 is 0.
    internal static Gen5MaskOperand Operand(Gen5Operand operand, bool singleMasks = false) => operand switch
    {
        { Kind: Gen5OperandKind.ScalarRegister } => Register(operand.Value, singleMasks),
        { Kind: Gen5OperandKind.EncodedConstant, Value: 128 } => new Gen5MaskOperand(Gen5MaskOperandKind.Zero),
        _ => default,
    };

    private static Gen5MaskOperand Register(uint register, bool singleMasks) =>
        register == ExecLow ? new Gen5MaskOperand(Gen5MaskOperandKind.Exec)
        : register <= (singleMasks ? Vcc + 1 : Vcc) ? new Gen5MaskOperand(Gen5MaskOperandKind.Sgpr, register)
        : default;
}
