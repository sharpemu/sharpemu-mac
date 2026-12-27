// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>
/// Which numeric class the images a program reads most likely have, told from what the program does with the texels: an
/// image load returns raw register bits, so a texel that goes into shifts, masks, integer compares or an integer to float
/// conversion came from an integer format, and one that goes into float arithmetic from a float one. The descriptor, which
/// says it for certain, only exists at a dispatch. This is an estimate for work done before one (a precompile) and must not
/// decide what a dispatch is translated with.
/// </summary>
public static class Gen5ImageLoadClassAnalysis
{
    private const int ScalarCount = 128;
    private const int RegisterCount = ScalarCount + 256;
    private const ushort NoImage = ushort.MaxValue;

    private enum Use : byte
    {
        // Says nothing: an address, a store, an export.
        None,
        // The value moves on unchanged.
        Copy,
        Float,
        Unsigned,
        Signed,
    }

    /// <summary>Per image of <paramref name="imageCount"/> its class, or Unsupported where the program does not say.</summary>
    /// <param name="accesses">The program's memory accesses with the images they were resolved to.</param>
    /// <param name="voted">Diagnostics: told each image and the opcode that read one of its texels.</param>
    public static ImageNumericClass[] Analyze(Gen5ShaderProgram program, IReadOnlyList<MemoryAccessInfo> accesses, int imageCount,
        Action<int, string>? voted = null)
    {
        var classes = new ImageNumericClass[imageCount];
        var instructions = program.Instructions;
        var loads = new Dictionary<uint, ushort>();
        foreach (var access in accesses)
        {
            // A compare returns how much of the reference passed and a packed load the raw bits, whatever the format is.
            if (access.Kind == MemoryResourceKind.Image && access.Access == MemoryAccess.Read && access.Resource < (uint)imageCount &&
                access.Resource < NoImage && !access.ImagePacked && (access.ImageSampleFlags & ImageSampleFlags.Compare) == 0)
            {
                loads[access.Pc] = (ushort)access.Resource;
            }
        }

        if (loads.Count == 0 || instructions.Count == 0 || Gen5VectorObservationAnalysis.BuildSuccessors(instructions) is not { } successors)
        {
            return classes;
        }

        var uses = new Use[instructions.Count];
        for (var index = 0; index < instructions.Count; index++)
        {
            uses[index] = UseOf(instructions[index]);
        }

        // The state at the start of each block: the image whose texel a register holds on every path to it. A register that
        // holds a texel on one path only has been reused on the other, and what reads it says nothing about the image.
        var starts = BlockStarts(successors);
        var states = new ushort[]?[instructions.Count];
        states[0] = NewState();
        var work = new Queue<int>();
        work.Enqueue(0);
        var queued = new bool[instructions.Count];
        queued[0] = true;
        var state = NewState();
        while (work.TryDequeue(out var start))
        {
            queued[start] = false;
            states[start]!.CopyTo(state, 0);
            var index = start;
            while (true)
            {
                Transfer(instructions[index], uses[index], loads, state);
                var next = successors[index];
                if (next.Length == 1 && !starts[next[0]])
                {
                    index = next[0];
                    continue;
                }

                foreach (var successor in next)
                {
                    if (Merge(ref states[successor], state) && !queued[successor])
                    {
                        queued[successor] = true;
                        work.Enqueue(successor);
                    }
                }

                break;
            }
        }

        var votes = new int[imageCount * 3];
        for (var start = 0; start < instructions.Count; start++)
        {
            if (states[start] is not { } entry)
            {
                continue;
            }

            entry.CopyTo(state, 0);
            var index = start;
            while (true)
            {
                Count(instructions[index], uses[index], state, votes, voted);
                Transfer(instructions[index], uses[index], loads, state);
                if (successors[index] is not [var next] || starts[next])
                {
                    break;
                }

                index = next;
            }
        }

        for (var image = 0; image < imageCount; image++)
        {
            var (floats, unsigned, signed) = (votes[image * 3], votes[image * 3 + 1], votes[image * 3 + 2]);
            // A float is masked, too (its sign, its halves), an integer is hardly ever added as a float: a draw is a float.
            classes[image] = unsigned + signed > floats
                ? signed > unsigned ? ImageNumericClass.Sint : ImageNumericClass.Uint
                : floats != 0 ? ImageNumericClass.Float : ImageNumericClass.Unsupported;
        }

        return classes;
    }

    private static ushort[] NewState()
    {
        var state = new ushort[RegisterCount];
        Array.Fill(state, NoImage);
        return state;
    }

    // Every instruction a branch leads to or that follows one, the first included.
    private static bool[] BlockStarts(int[][] successors)
    {
        var starts = new bool[successors.Length];
        var predecessors = new int[successors.Length];
        starts[0] = true;
        foreach (var next in successors)
        {
            foreach (var successor in next)
            {
                starts[successor] |= next.Length > 1 || ++predecessors[successor] > 1;
            }
        }

        return starts;
    }

    private static bool Merge(ref ushort[]? target, ushort[] state)
    {
        if (target is null)
        {
            target = (ushort[])state.Clone();
            return true;
        }

        var changed = false;
        for (var register = 0; register < RegisterCount; register++)
        {
            if (target[register] != NoImage && state[register] != target[register])
            {
                target[register] = NoImage;
                changed = true;
            }
        }

        return changed;
    }

    private static void Transfer(Gen5ShaderInstruction instruction, Use use, Dictionary<uint, ushort> loads, ushort[] state)
    {
        if (instruction.Control is Gen5ImageControl image)
        {
            // Five registers at most: four components and the TFE status.
            if (!instruction.Opcode.StartsWith("ImageStore", StringComparison.Ordinal))
            {
                var loaded = loads.TryGetValue(instruction.Pc, out var resource) ? resource : NoImage;
                var count = System.Numerics.BitOperations.PopCount(image.Dmask & 15);
                // A gather returns four texels of the one component its mask names, D16 two values a register.
                count = instruction.Opcode.StartsWith("ImageGather", StringComparison.Ordinal) ? 4 : count;
                count = image.D16 ? (count + 1) / 2 : count;
                for (var component = 0; component < count; component++)
                {
                    Set(state, ScalarCount + (int)image.VectorData + component, loaded);
                }
            }

            return;
        }

        var copied = NoImage;
        if (use == Use.Copy)
        {
            // A conditional move has two values and a mask. A constant stands in for a texel, another register's value does not.
            var first = true;
            for (var source = 0; source < Math.Min(instruction.Sources.Count, 2); source++)
            {
                if (Slot(instruction.Sources[source], 0) < 0)
                {
                    continue;
                }

                var value = Get(state, instruction.Sources[source], 0);
                copied = first || value == copied ? value : NoImage;
                first = false;
            }
        }

        foreach (var destination in instruction.Destinations)
        {
            for (var word = 0; word < instruction.DestinationWidth; word++)
            {
                var register = Slot(destination, word);
                if (register >= 0)
                {
                    Set(state, register, copied);
                }
            }
        }
    }

    private static void Count(Gen5ShaderInstruction instruction, Use use, ushort[] state, int[] votes, Action<int, string>? voted)
    {
        if (use is Use.None or Use.Copy)
        {
            return;
        }

        for (var source = 0; source < instruction.Sources.Count; source++)
        {
            var width = Gen5SourceOperands.Width(instruction, source);
            for (var word = 0; word < width; word++)
            {
                var image = Get(state, instruction.Sources[source], word);
                if (image != NoImage)
                {
                    votes[image * 3 + (use - Use.Float)]++;
                    voted?.Invoke(image, instruction.Opcode);
                }
            }
        }
    }

    private static int Slot(Gen5Operand operand, int word)
    {
        var register = (int)operand.Value + word;
        return operand.Kind switch
        {
            Gen5OperandKind.ScalarRegister when register < ScalarCount => register,
            Gen5OperandKind.VectorRegister when register < 256 => ScalarCount + register,
            _ => -1,
        };
    }

    private static ushort Get(ushort[] state, Gen5Operand operand, int word) =>
        Slot(operand, word) is >= 0 and var register ? state[register] : NoImage;

    private static void Set(ushort[] state, int register, ushort image)
    {
        if (register < RegisterCount)
        {
            state[register] = image;
        }
    }

    // The type an ALU instruction reads its sources as is the last one in its name: V_CVT_F32_U32 reads an integer.
    private static Use UseOf(Gen5ShaderInstruction instruction)
    {
        if (instruction.Encoding is not (Gen5ShaderEncoding.Vop1 or Gen5ShaderEncoding.Vop2 or Gen5ShaderEncoding.Vop3 or
            Gen5ShaderEncoding.Vop3p or Gen5ShaderEncoding.Vopc or Gen5ShaderEncoding.Sop1 or Gen5ShaderEncoding.Sop2 or
            Gen5ShaderEncoding.Sopc or Gen5ShaderEncoding.Sopk))
        {
            return Use.None;
        }

        var opcode = instruction.Opcode;
        if (opcode is "VMovB32" or "VCndmaskB32" or "VReadfirstlaneB32" or "VReadlaneB32" or "SMovB32" or "SMovB64" or
            "SCselectB32" or "SCselectB64")
        {
            return Use.Copy;
        }

        if (opcode.EndsWith("F32", StringComparison.Ordinal) || opcode.EndsWith("F16", StringComparison.Ordinal) ||
            opcode.EndsWith("F64", StringComparison.Ordinal))
        {
            return Use.Float;
        }

        if (opcode.Contains("Ubyte", StringComparison.Ordinal))
        {
            return Use.Unsigned;
        }

        var type = opcode.AsSpan().TrimEnd("0123456789");
        return type switch
        {
            [.., 'U'] or [.., 'B'] => Use.Unsigned,
            // Sums, products and equality are the same for both, and compilers write them signed.
            [.., 'I'] => opcode.Contains("Lt", StringComparison.Ordinal) || opcode.Contains("Gt", StringComparison.Ordinal) ||
                opcode.Contains("Le", StringComparison.Ordinal) || opcode.Contains("Ge", StringComparison.Ordinal) ||
                opcode.Contains("Max", StringComparison.Ordinal) || opcode.Contains("Min", StringComparison.Ordinal) ||
                opcode.Contains("Med", StringComparison.Ordinal) || opcode.Contains("Ash", StringComparison.Ordinal) ||
                opcode.Contains("Bfe", StringComparison.Ordinal) || opcode.Contains("Cvt", StringComparison.Ordinal)
                    ? Use.Signed : Use.Unsigned,
            _ => Use.None,
        };
    }
}
