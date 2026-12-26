// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

public static partial class Gen5ReadOrderAnalysis
{
    /// <summary>
    /// Whether a compute program waits for another group: some loop reads one place in coherent memory (a GLC load whose
    /// address no trip changes) and is left by a branch that read decides, and does nothing to memory itself. Only somebody
    /// else's store ends such a loop. A decoupled look-back scan, the scatter of a onesweep radix sort for one, polls the
    /// flag of the partition before its own that way.
    /// <para>
    /// The console starts the groups of a dispatch in order and keeps every one it has started running, so the partition
    /// waited for always gets there. A host GPU that may set a started group aside for a new one gives no such promise.
    /// </para>
    /// Without the control flow, any polled load may be such a wait.
    /// </summary>
    public static bool WaitsForAnotherGroup(IReadOnlyList<Gen5ShaderInstruction> instructions)
    {
        if (!instructions.Any(IsCoherentLoad))
        {
            return false;
        }

        if (Gen5VectorObservationAnalysis.BuildSuccessors(instructions) is not { } successors)
        {
            return true;
        }

        var predecessors = new List<int>[successors.Length];
        for (var index = 0; index < successors.Length; index++) predecessors[index] = [];
        for (var index = 0; index < successors.Length; index++)
        {
            foreach (var next in successors[index]) predecessors[next].Add(index);
        }

        for (var latch = 0; latch < successors.Length; latch++)
        {
            foreach (var header in successors[latch])
            {
                if (header <= latch && IsWaitLoop(instructions, successors, LoopBody(predecessors, header, latch), header))
                {
                    return true;
                }
            }
        }

        return false;
    }

    // The instructions that can reach the back edge without passing the loop's header, in program order.
    private static int[] LoopBody(List<int>[] predecessors, int header, int latch)
    {
        var body = new HashSet<int> { header };
        var work = new Stack<int>();
        if (body.Add(latch)) work.Push(latch);
        while (work.Count != 0)
        {
            foreach (var previous in predecessors[work.Pop()])
            {
                if (body.Add(previous)) work.Push(previous);
            }
        }

        return [.. body.Order()];
    }

    private static bool IsWaitLoop(IReadOnlyList<Gen5ShaderInstruction> instructions, int[][] successors, int[] body, int header)
    {
        if (!body.Any(index => IsCoherentLoad(instructions[index])) || body.Any(index => ChangesMemory(instructions[index])))
        {
            return false;
        }

        var inside = body.ToHashSet();
        var effects = body.ToDictionary(static index => index, index => Effects(instructions[index]));

        // The registers that may hold something else on the next trip. On entry to the header that is whatever the loop
        // writes; a register computed again from what the loop never writes holds the same value every time.
        var varying = Flow(header, effects.Values.SelectMany(static effect => effect.Generated), index =>
            ReadsMemory(instructions[index]));
        foreach (var load in body)
        {
            if (!IsCoherentLoad(instructions[load]) || LoadAddress(instructions[load]).Any(varying[load].Contains))
            {
                continue;
            }

            // What this read's value reaches, once around the loop and further.
            var polled = Flow(load, [], index => index == load);
            if (body.Any(index => successors[index].Length > 1 && successors[index].Any(next => !inside.Contains(next)) &&
                Read(instructions[index]).Any(polled[index].Contains)))
            {
                return true;
            }
        }

        return false;

        // Forward over the loop: the marked registers on entry to each of its instructions, from `entry`'s at `start`.
        // `seed` instructions mark what they write whatever they read; another read of memory ends a mark.
        Dictionary<int, HashSet<int>> Flow(int start, IEnumerable<int> entry, Func<int, bool> seed)
        {
            var marked = body.ToDictionary(static index => index, static _ => new HashSet<int>());
            marked[start].UnionWith(entry);
            var work = new Queue<int>(body);
            while (work.Count != 0)
            {
                var index = work.Dequeue();
                var (generated, killed) = effects[index];
                var state = new HashSet<int>(marked[index]);
                if (seed(index) || (!ReadsMemory(instructions[index]) && Read(instructions[index]).Any(state.Contains)))
                {
                    state.UnionWith(generated);
                }
                else
                {
                    state.ExceptWith(killed);
                }

                foreach (var next in successors[index])
                {
                    if (inside.Contains(next) && !state.IsSubsetOf(marked[next]))
                    {
                        marked[next].UnionWith(state);
                        work.Enqueue(next);
                    }
                }
            }

            return marked;
        }
    }

    // A GLC load of a buffer or a global address: an ordered read that is no atomic. A compare-and-swap loop retries its
    // own update and waits for nobody.
    private static bool IsCoherentLoad(Gen5ShaderInstruction instruction) =>
        IsOrderedRead(instruction) && instruction.Opcode.Contains("Load", StringComparison.Ordinal);

    private static bool ReadsMemory(Gen5ShaderInstruction instruction) =>
        instruction.Encoding is Gen5ShaderEncoding.Mubuf or Gen5ShaderEncoding.Mtbuf or Gen5ShaderEncoding.Flat or
            Gen5ShaderEncoding.Mimg or Gen5ShaderEncoding.Ds or Gen5ShaderEncoding.Smem or Gen5ShaderEncoding.Smrd &&
        !IsLanePermute(instruction);

    private static bool ChangesMemory(Gen5ShaderInstruction instruction)
    {
        var opcode = instruction.Opcode;
        return instruction.Encoding switch
        {
            Gen5ShaderEncoding.Mubuf or Gen5ShaderEncoding.Mtbuf or Gen5ShaderEncoding.Flat or Gen5ShaderEncoding.Mimg or
                Gen5ShaderEncoding.Smem or Gen5ShaderEncoding.Smrd =>
                opcode.Contains("Store", StringComparison.Ordinal) || opcode.Contains("Atomic", StringComparison.Ordinal),
            Gen5ShaderEncoding.Ds => !opcode.StartsWith("DsRead", StringComparison.Ordinal) && !IsLanePermute(instruction),
            _ => false,
        };
    }

    // The registers that say where a buffer or global load reads.
    private static List<int> LoadAddress(Gen5ShaderInstruction instruction)
    {
        var keys = new List<int>();
        switch (instruction.Control)
        {
            case Gen5BufferMemoryControl buffer:
                AddVector(keys, buffer.VectorAddress, (buffer.IndexEnabled ? 1u : 0u) + (buffer.OffsetEnabled ? 1u : 0u));
                AddScalar(keys, buffer.ScalarResource, 4);
                if (instruction.Sources is { Count: > 2 } sources && sources[2].Kind == Gen5OperandKind.ScalarRegister)
                {
                    AddScalar(keys, sources[2].Value, 1);
                }

                break;
            case Gen5GlobalMemoryControl global:
                AddVector(keys, global.VectorAddress, 2);
                // 125 and up: no scalar base.
                if (global.ScalarAddress < 124) AddScalar(keys, global.ScalarAddress, 2);
                if (global.DynamicOffsetRegister is { } offset) AddScalar(keys, offset, 1);
                break;
        }

        return keys;
    }
}
