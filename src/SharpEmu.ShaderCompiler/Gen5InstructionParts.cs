// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler;

/// <summary>
/// One object for equal immutable parts of decoded instructions: the code words, the operand lists and the control
/// record. A title keeps its decoded programs for its whole run, millions of instructions in a large one, and most
/// parts repeat ("v3" as the only source, a plain VOP3 control), so a list of its own for each costs more memory than
/// the instructions, and more objects for every garbage collection to visit.
/// </summary>
/// <remarks>
/// Each table has a fixed number of slots, chosen by the content's hash, and a slot keeps the last content that fell
/// into it. A replaced one lives on in the instructions that hold it, so the tables are bounded and a miss only costs
/// the sharing. Any thread may decode: a slot is one reference to an object that is never written again.
/// </remarks>
internal static class Gen5InstructionParts
{
    internal const int Slots = 1 << 15;

    private static readonly uint[]?[] WordLists = new uint[Slots][];
    private static readonly IReadOnlyList<Gen5Operand>?[] OperandLists = new IReadOnlyList<Gen5Operand>[Slots];
    private static readonly Gen5InstructionControl?[] Controls = new Gen5InstructionControl[Slots];

    /// <summary>A list with the content of <paramref name="words"/>, which must not be written afterwards.</summary>
    internal static uint[] Share(uint[] words)
    {
        var hash = new HashCode();
        foreach (var word in words) hash.Add(word);
        ref var slot = ref WordLists[hash.ToHashCode() & (Slots - 1)];
        if (Volatile.Read(ref slot) is { } kept && kept.AsSpan().SequenceEqual(words)) return kept;
        Volatile.Write(ref slot, words);
        return words;
    }

    /// <summary>A list with the content of <paramref name="operands"/>, which must not be written afterwards.</summary>
    internal static IReadOnlyList<Gen5Operand> Share(IReadOnlyList<Gen5Operand> operands)
    {
        // An empty collection expression is one object already.
        if (operands.Count == 0) return operands;

        var hash = new HashCode();
        for (var index = 0; index < operands.Count; index++)
        {
            hash.Add((uint)operands[index].Kind);
            hash.Add(operands[index].Value);
        }

        ref var slot = ref OperandLists[hash.ToHashCode() & (Slots - 1)];
        if (Volatile.Read(ref slot) is { } kept && SameOperands(kept, operands)) return kept;
        Volatile.Write(ref slot, operands);
        return operands;
    }

    /// <summary>
    /// A control record equal to <paramref name="control"/>. One that holds a list compares that list by identity, so
    /// it is only ever shared with itself.
    /// </summary>
    internal static Gen5InstructionControl? Share(Gen5InstructionControl? control)
    {
        if (control is null) return null;

        ref var slot = ref Controls[control.GetHashCode() & (Slots - 1)];
        if (Volatile.Read(ref slot) is { } kept && kept.Equals(control)) return kept;
        Volatile.Write(ref slot, control);
        return control;
    }

    private static bool SameOperands(IReadOnlyList<Gen5Operand> left, IReadOnlyList<Gen5Operand> right)
    {
        if (left.Count != right.Count) return false;
        for (var index = 0; index < left.Count; index++)
        {
            if (left[index] != right[index]) return false;
        }

        return true;
    }
}
