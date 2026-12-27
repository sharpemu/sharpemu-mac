// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

/// <summary>
/// The bytes a program can store through each of its buffers, where its code says so: every store and atomic through the
/// buffer has a constant offset and takes neither an index nor an offset from a register. Those bytes, and no others of the
/// buffer, are what a dispatch writes, whatever the V# says its size is (a V# that swizzles or adds the thread's index is for
/// the host to refuse). A title keeps the header of a structure its programs build in one 256-byte record: each of them binds
/// all of it and stores two or three words, and the next one's resources are resolved from the others.
/// </summary>
public static class FixedBufferStores
{
    /// <summary>More runs than this are one write of the whole buffer.</summary>
    public const int MaxRuns = 8;

    /// <summary>A run of whole dwords, from the buffer's base.</summary>
    public readonly record struct Run(uint Offset, uint Size)
    {
        public uint End => Offset + Size;
    }

    private const uint InlineZero = 128;
    private const uint NullRegister = 125;

    /// <summary>
    /// By the index of the buffer in the plan: its runs, sorted and apart from each other, or null where a store may land
    /// elsewhere in it. Null when no buffer has any.
    /// </summary>
    public static Run[]?[]? Find(ShaderResourcePlan plan)
    {
        var program = plan.Graph.Program;
        if (plan.CallRecordCallees.Count != 0 || plan.CallRecords.Count != 0 || program.FunctionBufferAccesses.Count != 0 ||
            program.Instructions.Any(static instruction => instruction.Control is ShaderCallFaultControl))
        {
            // Code the plan does not have may store through the buffers as well.
            return null;
        }

        var runs = new List<Run>?[plan.Info.Buffers.Count];
        var elsewhere = new bool[runs.Length];
        Dictionary<uint, Gen5ShaderInstruction>? byPc = null;
        foreach (var memory in plan.Memory.Entries)
        {
            if (memory.Access is not (MemoryAccess.Write or MemoryAccess.Atomic) || memory.Resource >= (uint)runs.Length ||
                memory.Kind is not (MemoryResourceKind.Buffer or MemoryResourceKind.ScalarBuffer))
            {
                continue;
            }

            byPc ??= ByPc(program);
            if (byPc.TryGetValue(memory.Pc, out var instruction) && RunOf(memory, instruction) is { } run)
            {
                (runs[memory.Resource] ??= []).Add(run);
            }
            else
            {
                elsewhere[memory.Resource] = true;
            }
        }

        Run[]?[]? found = null;
        for (var index = 0; index < runs.Length; index++)
        {
            if (!elsewhere[index] && runs[index] is { } stored && Join(stored) is { Length: <= MaxRuns } joined)
            {
                (found ??= new Run[]?[runs.Length])[index] = joined;
            }
        }

        return found;
    }

    private static Dictionary<uint, Gen5ShaderInstruction> ByPc(Gen5ShaderProgram program)
    {
        var byPc = new Dictionary<uint, Gen5ShaderInstruction>(program.Instructions.Count);
        foreach (var instruction in program.Instructions)
        {
            byPc[instruction.Pc] = instruction;
        }

        return byPc;
    }

    // Null where the store is not raw dwords (or less) at a constant offset. A formatted one's size is the V#'s to say.
    private static Run? RunOf(MemoryAccessInfo memory, Gen5ShaderInstruction instruction)
    {
        if (instruction.Control is not Gen5BufferMemoryControl { IndexEnabled: false, OffsetEnabled: false, Typed: false, OffsetBytes: >= 0 } control ||
            memory.Formatted || memory.Typed || memory.DeviceDescriptor || memory.DeviceWrite ||
            instruction.Sources.Count < 3 || !IsZero(instruction.Sources[2]))
        {
            return null;
        }

        var start = (uint)control.OffsetBytes;
        var end = start + (memory.DataDwords * Math.Max(memory.DataBits, 8u) / 8);
        return new Run(start & ~3u, ((end + 3) & ~3u) - (start & ~3u));
    }

    private static bool IsZero(Gen5Operand operand) => operand.Kind switch
    {
        Gen5OperandKind.EncodedConstant => operand.Value is InlineZero or NullRegister,
        Gen5OperandKind.ScalarRegister => operand.Value == NullRegister,
        Gen5OperandKind.LiteralConstant => operand.Value == 0,
        _ => false,
    };

    private static Run[] Join(List<Run> runs)
    {
        runs.Sort(static (left, right) => left.Offset.CompareTo(right.Offset));
        var joined = new List<Run>();
        foreach (var run in runs)
        {
            if (joined.Count != 0 && run.Offset <= joined[^1].End)
            {
                joined[^1] = joined[^1] with { Size = Math.Max(joined[^1].End, run.End) - joined[^1].Offset };
            }
            else
            {
                joined.Add(run);
            }
        }

        return [.. joined];
    }
}
