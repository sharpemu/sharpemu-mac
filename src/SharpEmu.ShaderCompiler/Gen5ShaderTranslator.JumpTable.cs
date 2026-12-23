// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.ShaderCompiler;

public static partial class Gen5ShaderTranslator
{
    private const int MaxJumpTableEntries = 256;

    private sealed record JumpTable(
        uint JumpPc,
        uint TablePc,
        uint LimitPc,
        uint SelectorRegister,
        uint[] Entries,
        uint[] Targets);

    // A compiler-generated switch is lowered to s_getpc / s_load_dword of a table placed after the code / s_sub / s_setpc.
    // Decoding stops at that jump, so the case blocks are never seen. Resolve the table, decode the program again through
    // the cases and replace the jump with an explicit compare chain the IR can follow. Anything unexpected keeps the
    // program as the first decode left it.
    private const int MaxJumpTablesPerProgram = 16;

    private static bool TryResolveJumpTableProgram(
        CpuContext ctx,
        ulong address,
        Gen5ShaderProgram firstProgram,
        out Gen5ShaderProgram program)
    {
        program = firstProgram;
        // A case block can hold another switch (UFC 6): each pass decodes through the tables found so far and stops at
        // the next unresolved jump, if any.
        var tables = new List<JumpTable>();
        var targets = new Dictionary<uint, uint>();
        var current = firstProgram;
        while (current.Instructions.Count != 0 &&
               current.Instructions[^1] is { } jump &&
               (jump.Opcode == "SSetpcB64" || IsSwapProgramCounterWithoutReturnAddress(jump)) &&
               !targets.ContainsKey(jump.Pc) &&
               tables.Count < MaxJumpTablesPerProgram &&
               TryMatchJumpTable(ctx, address, current.Instructions, out var table))
        {
            tables.Add(table);
            targets[table.JumpPc] = table.Targets.Max();
            if (!TryDecodeProgramSegment(
                    ctx,
                    address,
                    tables.Min(static found => found.LimitPc),
                    stopAtSetProgramCounter: true,
                    out var decoded,
                    out _,
                    out _,
                    jumpTableTargets: targets) ||
                decoded.Instructions.Count == 0)
            {
                return false;
            }

            current = decoded;
        }

        if (tables.Count == 0)
        {
            return false;
        }

        var rewritten = new List<Gen5ShaderInstruction>(current.Instructions);
        var last = rewritten[^1];
        var chainPc = (last.Pc + (uint)last.Words.Count * sizeof(uint) + 3u) & ~3u;
        foreach (var table in tables)
        {
            var jumpIndex = rewritten.FindIndex(instruction => instruction.Pc == table.JumpPc);
            if (jumpIndex < 0 || rewritten[jumpIndex].Words.Count != 1)
            {
                return false;
            }

            rewritten[jumpIndex] = rewritten[jumpIndex] with
            {
                Encoding = Gen5ShaderEncoding.Sopp,
                Opcode = "SBranch",
                Words = [0xBF820000u],
                Sources = [],
                Destinations = [],
                Control = new ShaderLinkedBranchControl(chainPc),
            };

            var seen = new HashSet<uint>();
            for (var index = 0; index < table.Entries.Length; index++)
            {
                if (!seen.Add(table.Entries[index]))
                {
                    continue;
                }

                rewritten.Add(new Gen5ShaderInstruction(
                    chainPc,
                    Gen5ShaderEncoding.Sopc,
                    "SCmpEqU32",
                    [0xBF06FF00u | table.SelectorRegister, table.Entries[index]],
                    [Gen5Operand.Scalar(table.SelectorRegister),
                        new Gen5Operand(Gen5OperandKind.LiteralConstant, table.Entries[index])],
                    [],
                    null));
                chainPc += 2 * sizeof(uint);
                rewritten.Add(new Gen5ShaderInstruction(
                    chainPc,
                    Gen5ShaderEncoding.Sopp,
                    "SCbranchScc1",
                    [0xBF850000u],
                    [],
                    [],
                    new ShaderLinkedBranchControl(table.Targets[index])));
                chainPc += sizeof(uint);
            }

            // The selector is clamped to the table, so the default is not reached in practice.
            rewritten.Add(new Gen5ShaderInstruction(
                chainPc,
                Gen5ShaderEncoding.Sopp,
                "SBranch",
                [0xBF820000u],
                [],
                [],
                new ShaderLinkedBranchControl(table.Targets[^1])));
            chainPc += sizeof(uint);
        }

        // A new program, not `with`: its export masks are computed from the instructions when it is built.
        program = new Gen5ShaderProgram(firstProgram.Address, rewritten);
        return true;
    }

    private static bool TryGetJumpRegister(Gen5ShaderInstruction instruction, out uint register)
    {
        register = 0;
        if (instruction.Opcode != "SSetpcB64" && !IsSwapProgramCounterWithoutReturnAddress(instruction) ||
            instruction.Sources is not [{ Kind: Gen5OperandKind.ScalarRegister } source] ||
            source.Value + 1 >= NullScalarRegister)
        {
            return false;
        }

        register = source.Value;
        return true;
    }

    // S_BRANCH reaches 128 KB either way, so a compiler writes a longer branch as s_getpc_b64, a 64-bit add or subtract of
    // the constant distance, and s_setpc_b64. The last instruction, when it is such a jump: the offset of its target.
    private static bool TryResolveConstantJump(List<Gen5ShaderInstruction> instructions, uint? maximumBytes, out uint target)
    {
        target = 0;
        var jumpIndex = instructions.Count - 1;
        if (!TryGetJumpRegister(instructions[jumpIndex], out var register))
        {
            return false;
        }

        var highIndex = LastWriter(instructions, jumpIndex, register + 1);
        var lowIndex = LastWriter(instructions, jumpIndex, register);
        if (lowIndex < 0 || lowIndex >= highIndex)
        {
            return false;
        }

        var getpcIndex = LastWriter(instructions, lowIndex, register);
        if (getpcIndex < 0 || getpcIndex != LastWriter(instructions, highIndex, register + 1) ||
            instructions[getpcIndex] is not { Opcode: "SGetpcB64", Destinations: [{ Kind: Gen5OperandKind.ScalarRegister } pair] } getpc ||
            pair.Value != register ||
            instructions[lowIndex] is not { Destinations: [{ } low] } || low != Gen5Operand.Scalar(register) ||
            instructions[highIndex] is not { Destinations: [{ } high] } || high != Gen5Operand.Scalar(register + 1) ||
            // The carry must be the low half's own.
            instructions.Skip(lowIndex + 1).Take(highIndex - lowIndex - 1).Any(static between => !IsInertScalar(between)))
        {
            return false;
        }

        ulong distance;
        if (instructions[lowIndex].Opcode == "SAddU32" && instructions[highIndex].Opcode == "SAddcU32" &&
            TryOtherSource(instructions[lowIndex], register, out var addLow) && TryGetScalarConstant(addLow, out var lowBits) &&
            TryOtherSource(instructions[highIndex], register + 1, out var addHigh) && TryGetScalarConstant(addHigh, out var highBits))
        {
            distance = (ulong)highBits << 32 | lowBits;
        }
        else if (instructions[lowIndex] is { Opcode: "SSubU32", Sources: [var minuendLow, var subtrahendLow] } &&
            instructions[highIndex] is { Opcode: "SSubbU32", Sources: [var minuendHigh, var subtrahendHigh] } &&
            IsScalarRegister(minuendLow, register) && TryGetScalarConstant(subtrahendLow, out lowBits) &&
            IsScalarRegister(minuendHigh, register + 1) && TryGetScalarConstant(subtrahendHigh, out highBits))
        {
            distance = unchecked(0ul - ((ulong)highBits << 32 | lowBits));
        }
        else
        {
            return false;
        }

        var address = unchecked(getpc.Pc + (ulong)getpc.Words.Count * sizeof(uint) + distance);
        var jumpPc = instructions[jumpIndex].Pc;
        if (address >= Math.Min(maximumBytes ?? MaximumDeclaredShaderSizeBytes, MaximumDeclaredShaderSizeBytes) || (address & 3) != 0 ||
            address <= jumpPc && !instructions.Exists(instruction => instruction.Pc == address))
        {
            return false;
        }

        target = (uint)address;
        return true;
    }

    private static bool TryGetScalarConstant(Gen5Operand operand, out uint value)
    {
        value = operand switch
        {
            { Kind: Gen5OperandKind.LiteralConstant } => operand.Value,
            { Kind: Gen5OperandKind.EncodedConstant, Value: >= 128 and <= 192 } => operand.Value - 128,
            { Kind: Gen5OperandKind.EncodedConstant, Value: >= 193 and <= 208 } => unchecked(192u - operand.Value),
            _ => 0,
        };
        return operand is { Kind: Gen5OperandKind.LiteralConstant } or { Kind: Gen5OperandKind.EncodedConstant, Value: >= 128 and <= 208 };
    }

    // Whether the decode stopped at a jump whose target the program computes from its own address: code of this program
    // is missing then. A jump through an argument leads to another program, a function's return say.
    private static bool EndsAtUnresolvedInternalJump(Gen5ShaderProgram program, out uint jumpPc)
    {
        jumpPc = 0;
        if (program.Instructions is not [.., { } jump] || !TryGetJumpRegister(jump, out var register))
        {
            return false;
        }

        jumpPc = jump.Pc;
        return program.Instructions.Any(instruction => instruction.Opcode == "SGetpcB64" && WritesScalar(instruction, register));
    }

    private static bool WritesScalar(Gen5ShaderInstruction instruction, uint register)
    {
        var width = instruction.DestinationWidth;
        foreach (var destination in instruction.Destinations)
        {
            if (destination.Kind == Gen5OperandKind.ScalarRegister &&
                register >= destination.Value && register < destination.Value + width)
            {
                return true;
            }
        }

        return false;
    }

    // Index of the last instruction before beforeIndex that writes the register, or -1.
    private static int LastWriter(IReadOnlyList<Gen5ShaderInstruction> instructions, int beforeIndex, uint register)
    {
        for (var index = beforeIndex - 1; index >= 0; index--)
        {
            if (WritesScalar(instructions[index], register))
            {
                return index;
            }
        }

        return -1;
    }

    private static bool IsInertScalar(Gen5ShaderInstruction instruction) =>
        instruction.Opcode is "SWaitcnt" or "SNop";

    private static bool IsScalarRegister(Gen5Operand operand, uint register) =>
        operand.Kind == Gen5OperandKind.ScalarRegister && operand.Value == register;

    private static bool IsZeroOperand(Gen5Operand operand) =>
        operand is { Kind: Gen5OperandKind.EncodedConstant, Value: 128 } or
        { Kind: Gen5OperandKind.LiteralConstant, Value: 0 };

    // The operand pair of a commutative scalar add with one register source: the other source.
    private static bool TryOtherSource(Gen5ShaderInstruction instruction, uint register, out Gen5Operand other)
    {
        other = default;
        if (instruction.Sources.Count != 2)
        {
            return false;
        }

        if (IsScalarRegister(instruction.Sources[0], register))
        {
            other = instruction.Sources[1];
            return true;
        }

        if (IsScalarRegister(instruction.Sources[1], register))
        {
            other = instruction.Sources[0];
            return true;
        }

        return false;
    }

    private static bool TryGetClampLimit(Gen5ShaderInstruction instruction, uint register, out uint limit)
    {
        limit = 0;
        // The clamp may read another register (UFC 6: s_min_u32 s106, s24, 32 in a loop over s24): what counts is
        // a constant bound next to a scalar register.
        if (instruction.Sources is not [var first, var second])
        {
            return false;
        }

        var other = first.Kind == Gen5OperandKind.ScalarRegister ? second
            : second.Kind == Gen5OperandKind.ScalarRegister ? first
            : default;

        switch (other)
        {
            case { Kind: Gen5OperandKind.EncodedConstant, Value: >= 129 and <= 192 }:
                limit = other.Value - 128;
                return true;
            case { Kind: Gen5OperandKind.LiteralConstant }:
                limit = other.Value;
                return true;
            default:
                return false;
        }
    }

    private static bool TryMatchJumpTable(
        CpuContext ctx,
        ulong address,
        IReadOnlyList<Gen5ShaderInstruction> instructions,
        out JumpTable table)
    {
        table = null!;
        var jumpIndex = instructions.Count - 1;
        var jump = instructions[jumpIndex];
        if (jump.Sources.Count != 1 || jump.Sources[0].Kind != Gen5OperandKind.ScalarRegister)
        {
            return false;
        }

        var a = jump.Sources[0].Value;
        if (a + 1 >= NullScalarRegister)
        {
            return false;
        }

        // Walk back over the final subtract/add of the offset: low half, then the carry half.
        var cursor = jumpIndex - 1;
        while (cursor >= 0 && IsInertScalar(instructions[cursor]))
        {
            cursor--;
        }

        if (cursor < 0)
        {
            return false;
        }

        var highIndex = cursor;
        var high = instructions[highIndex];
        bool subtract;
        if (high.Opcode == "SSubbU32" &&
            high.Sources.Count == 2 && IsScalarRegister(high.Sources[0], a + 1) && IsZeroOperand(high.Sources[1]))
        {
            subtract = true;
        }
        else if (high.Opcode == "SAddcU32" && TryOtherSource(high, a + 1, out var highOther) && IsZeroOperand(highOther))
        {
            subtract = false;
        }
        else
        {
            return false;
        }

        if (high.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } highDestination] ||
            highDestination.Value != a + 1)
        {
            return false;
        }

        cursor--;
        while (cursor >= 0 && IsInertScalar(instructions[cursor]))
        {
            cursor--;
        }

        if (cursor < 0)
        {
            return false;
        }

        var lowIndex = cursor;
        var low = instructions[lowIndex];
        uint offsetRegister;
        if (subtract)
        {
            if (low.Opcode != "SSubU32" || low.Sources.Count != 2 ||
                !IsScalarRegister(low.Sources[0], a) || low.Sources[1].Kind != Gen5OperandKind.ScalarRegister)
            {
                return false;
            }

            offsetRegister = low.Sources[1].Value;
        }
        else
        {
            if (low.Opcode != "SAddU32" || !TryOtherSource(low, a, out var lowOther) ||
                lowOther.Kind != Gen5OperandKind.ScalarRegister)
            {
                return false;
            }

            offsetRegister = lowOther.Value;
        }

        if (low.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } lowDestination] ||
            lowDestination.Value != a || offsetRegister == a || offsetRegister == a + 1)
        {
            return false;
        }

        // The offset register comes from a table load based on s[a:a+1].
        var loadIndex = LastWriter(instructions, lowIndex, offsetRegister);
        if (loadIndex < 0 ||
            instructions[loadIndex] is not
            {
                Opcode: "SLoadDword",
                Control: Gen5ScalarMemoryControl { DestinationCount: 1, DynamicOffsetRegister: { } indexRegister } load,
            } loadInstruction ||
            loadInstruction.Sources.Count != 2 ||
            !IsScalarRegister(loadInstruction.Sources[0], a) ||
            loadInstruction.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } loadDestination] ||
            loadDestination.Value != offsetRegister ||
            indexRegister == a || indexRegister == a + 1 || indexRegister == offsetRegister)
        {
            return false;
        }

        // The base pair: s_getpc, then the literal add and the zero carry add, all before the load.
        var carryIndex = LastWriter(instructions, loadIndex, a + 1);
        var addIndex = LastWriter(instructions, loadIndex, a);
        if (carryIndex < 0 || addIndex < 0 || addIndex >= carryIndex)
        {
            return false;
        }

        var carry = instructions[carryIndex];
        var add = instructions[addIndex];
        if (carry.Opcode != "SAddcU32" || !TryOtherSource(carry, a + 1, out var carryOther) || !IsZeroOperand(carryOther) ||
            add.Opcode != "SAddU32" || !TryOtherSource(add, a, out var literal) ||
            literal.Kind != Gen5OperandKind.LiteralConstant)
        {
            return false;
        }

        var getpcIndex = LastWriter(instructions, addIndex, a);
        if (getpcIndex < 0 || instructions[getpcIndex].Opcode != "SGetpcB64" ||
            instructions[getpcIndex].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } getpcDestination] ||
            getpcDestination.Value != a || LastWriter(instructions, carryIndex, a + 1) != getpcIndex)
        {
            return false;
        }

        // Nothing but the add pair and the final offset step may write the base between s_getpc and the jump.
        for (var index = getpcIndex + 1; index < jumpIndex; index++)
        {
            var writesLow = WritesScalar(instructions[index], a);
            var writesHigh = WritesScalar(instructions[index], a + 1);
            if (writesLow && index != addIndex && index != lowIndex ||
                writesHigh && index != carryIndex && index != highIndex)
            {
                return false;
            }
        }

        for (var index = loadIndex + 1; index < jumpIndex; index++)
        {
            if (WritesScalar(instructions[index], offsetRegister) && index != lowIndex)
            {
                return false;
            }
        }

        if (loadIndex < carryIndex || loadIndex < addIndex)
        {
            return false;
        }

        // The index register: clamped with s_min, then scaled by four.
        var shiftIndex = LastWriter(instructions, loadIndex, indexRegister);
        if (shiftIndex < 0 || instructions[shiftIndex].Opcode != "SLshlB32" ||
            instructions[shiftIndex].Sources.Count != 2 ||
            !IsScalarRegister(instructions[shiftIndex].Sources[0], indexRegister) ||
            instructions[shiftIndex].Sources[1] is not { Kind: Gen5OperandKind.EncodedConstant, Value: 130 } and not
                { Kind: Gen5OperandKind.LiteralConstant, Value: 2 } ||
            instructions[shiftIndex].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } shiftDestination] ||
            shiftDestination.Value != indexRegister)
        {
            return false;
        }

        var minIndex = LastWriter(instructions, shiftIndex, indexRegister);
        if (minIndex < 0 || instructions[minIndex].Opcode != "SMinU32" ||
            !TryGetClampLimit(instructions[minIndex], indexRegister, out var limit) ||
            instructions[minIndex].Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } minDestination] ||
            minDestination.Value != indexRegister ||
            limit >= MaxJumpTableEntries)
        {
            return false;
        }

        var getpc = instructions[getpcIndex];
        var tablePc = unchecked(getpc.Pc + (uint)getpc.Words.Count * sizeof(uint) + literal.Value);
        var tableStart = (long)tablePc + load.ImmediateOffsetBytes;
        if (tablePc <= jump.Pc || tableStart < 0 || tableStart > uint.MaxValue || (tableStart & 3) != 0)
        {
            return false;
        }

        var limitPc = (uint)Math.Min(tablePc, tableStart);
        var count = (int)limit + 1;
        var entries = new uint[count];
        var targets = new uint[count];
        for (var index = 0; index < count; index++)
        {
            if (!TryReadUInt32(ctx, address + (ulong)tableStart + (ulong)index * sizeof(uint), out entries[index]))
            {
                return false;
            }

            targets[index] = subtract ? unchecked(tablePc - entries[index]) : unchecked(tablePc + entries[index]);
            if ((targets[index] & 3) != 0 || targets[index] <= jump.Pc || targets[index] >= limitPc)
            {
                return false;
            }
        }

        table = new JumpTable(jump.Pc, tablePc, limitPc, offsetRegister, entries, targets);
        return true;
    }
}
