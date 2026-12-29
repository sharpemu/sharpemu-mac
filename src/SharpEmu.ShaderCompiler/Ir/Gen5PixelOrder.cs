// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>
/// The primitive-ordered section of a pixel program (POPS). The program names its packer (S_SETREG of POPS_PACKER), waits in
/// a loop until POPS_EXITING_WAVE_ID passes the newest older wave that covers its pixels, reads, changes and writes memory,
/// and says that it is done (S_SENDMSG ORDERED_PS_DONE or S_ENDPGM_ORDERED_PS_DONE). A host that orders overlapping
/// fragments itself has no exiting wave to report, so it leaves the wait at once: ExitTests names the compares that keep a
/// wave in the loop, with the SCC that leaves it. Unresolved is the first read of POPS_EXITING_WAVE_ID that belongs to no
/// such loop: what it would do with the value is unknown, and a wait on it could last forever.
/// </summary>
public sealed record Gen5PixelOrder(IReadOnlyDictionary<uint, bool> ExitTests, uint? Unresolved)
{
    /// <summary>The source operand POPS_EXITING_WAVE_ID.</summary>
    internal const uint ExitingWaveId = 239;
    private const uint PopsPacker = 25;
    private const uint OrderedDoneMessage = 7;
    private const uint OrderedDoneEndOpcode = 0x1E;

    /// <summary>The ordered section of a pixel program, or null when it has none.</summary>
    public static Gen5PixelOrder? Find(IReadOnlyList<Gen5ShaderInstruction> code)
    {
        if (!code.Any(static instruction => IsPartOfOrder(instruction)))
        {
            return null;
        }

        var exits = new Dictionary<uint, bool>();
        uint? unresolved = null;
        for (var index = 0; index < code.Count; index++)
        {
            if (!ReadsExitingWave(code[index]))
            {
                continue;
            }

            // Either the compare reads the ID itself, or the instruction before it adds the wave's bias to the ID.
            var compare = IsScalarCompare(code[index]) ? index
                : index + 1 < code.Count && IsScalarCompare(code[index + 1]) && code[index].Destinations is [{ } sum, ..] &&
                  code[index + 1].Sources.Contains(sum) ? index + 1
                : -1;
            if (compare < 0 || compare + 1 >= code.Count ||
                code[compare + 1].Opcode is not ("SCbranchScc0" or "SCbranchScc1") ||
                !Gen5IrBranchResolver.Instance.TryGetBranchTarget(code[compare + 1], out var target))
            {
                unresolved ??= code[index].Pc;
                continue;
            }

            if (LoopEnd(code, compare + 1) is not { } loopEnd)
            {
                // The test before the loop, whose own tests leave it at once.
                continue;
            }

            var taken = code[compare + 1].Opcode == "SCbranchScc1";
            if (target <= code[compare].Pc)
            {
                exits[code[compare].Pc] = !taken;
            }
            else if (target > loopEnd)
            {
                exits[code[compare].Pc] = taken;
            }
            else
            {
                unresolved ??= code[index].Pc;
            }
        }

        return new Gen5PixelOrder(exits, unresolved);
    }

    // The program counter of the last branch that goes back to or before the instruction at index, or null outside a loop.
    private static uint? LoopEnd(IReadOnlyList<Gen5ShaderInstruction> code, int index)
    {
        for (var branch = code.Count - 1; branch >= index; branch--)
        {
            if (Gen5IrBranchResolver.Instance.TryGetBranchTarget(code[branch], out var target) && target <= code[index].Pc)
            {
                return code[branch].Pc;
            }
        }

        return null;
    }

    private static bool IsPartOfOrder(Gen5ShaderInstruction instruction) =>
        ReadsExitingWave(instruction) ||
        (instruction.Opcode is "SSetregB32" or "SSetregImm32B32" && instruction.Sources is [_, var register, ..] &&
            (register.Value & 63) == PopsPacker) ||
        (instruction.Opcode == "SSendmsg" && instruction.Words is [var message, ..] && (message & 15) == OrderedDoneMessage) ||
        (instruction.Opcode == "SEndpgm" && instruction.Words is [var end, ..] && ((end >> 16) & 0x7F) == OrderedDoneEndOpcode);

    private static bool ReadsExitingWave(Gen5ShaderInstruction instruction) =>
        instruction.Opcode is not ("SSetregB32" or "SSetregImm32B32") &&
        instruction.Sources.Any(static source => source is { Kind: Gen5OperandKind.EncodedConstant, Value: ExitingWaveId });

    private static bool IsScalarCompare(Gen5ShaderInstruction instruction) =>
        instruction.Opcode.StartsWith("SCmp", StringComparison.Ordinal);
}
