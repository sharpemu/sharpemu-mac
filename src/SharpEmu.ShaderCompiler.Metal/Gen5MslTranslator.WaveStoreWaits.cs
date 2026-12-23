// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal;

// S_WAITCNT_VSCNT null, n (upstream Gen5WaveLaneLocalAnalysis.WaitsForTheWavesStores): the vector stores of every lane of
// the wave have completed, so what follows may read what any lane stored, or tell another group that the wave's data is
// there. A one-wave group needs no S_BARRIER for that, and the compiler emits none. A wave64 that runs as two simdgroups
// has to have them meet at such a wait: a half that goes on alone is ahead of the other half's stores.
// The wait matters where a store of the wave may still be outstanding and, with no S_BARRIER between, an access follows
// that can see it: a load of the same kind of memory, or a store or atomic, which another group may take as the news. A
// wait with nothing outstanding, or one an S_BARRIER follows (every half of the group meets there), stays a fence.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        [Flags]
        private enum StoredMemory : byte
        {
            None = 0,
            Buffer = 1,
            Image = 2,
            All = Buffer | Image,
        }

        private HashSet<uint>? _waveStoreWaits;

        /// <summary>The waits at which the lanes of a wave have to meet.</summary>
        private HashSet<uint> WaveStoreWaits => _waveStoreWaits ??= FindWaveStoreWaits();

        private HashSet<uint> FindWaveStoreWaits()
        {
            var instructions = _request.Program.Instructions;
            var waits = new HashSet<uint>();
            foreach (var instruction in instructions)
            {
                if (Gen5WaveLaneLocalAnalysis.WaitsForTheWavesStores(instruction))
                {
                    waits.Add(instruction.Pc);
                }
            }

            if (waits.Count == 0)
            {
                return waits;
            }

            var count = instructions.Count;
            var byPc = new Dictionary<uint, int>(count);
            for (var index = 0; index < count; index++)
            {
                byPc[instructions[index].Pc] = index;
            }

            var predecessors = new List<int>[count];
            for (var index = 0; index < count; index++)
            {
                predecessors[index] = [];
            }

            Span<int> next = stackalloc int[2];
            for (var index = 0; index < count; index++)
            {
                var nextCount = Successors(instructions, byPc, index, next);
                if (nextCount < 0)
                {
                    // Without the control flow, every wait may matter.
                    return waits;
                }

                foreach (var successor in next[..nextCount])
                {
                    predecessors[successor].Add(index);
                }
            }

            // Forward: the stores that may be outstanding after an instruction. A wait for all of them, or S_BARRIER's
            // meeting, leaves none. Backward: the stores an access after the instruction could see, up to an S_BARRIER.
            var outstanding = new StoredMemory[count];
            var seen = new StoredMemory[count];
            for (var changed = true; changed;)
            {
                changed = false;
                for (var index = 0; index < count; index++)
                {
                    var instruction = instructions[index];
                    if (instruction.Opcode == "SBarrier" ||
                        (waits.Contains(instruction.Pc) && (instruction.Words[0] & 0x3F) == 0))
                    {
                        continue;
                    }

                    var state = AccessOf(instruction).Stores | Before(outstanding, index);
                    changed |= state != outstanding[index];
                    outstanding[index] = state;
                }

                for (var index = count - 1; index >= 0; index--)
                {
                    // What `index` itself and the code after it can see, handed to its predecessors.
                    var visible = instructions[index].Opcode == "SBarrier"
                        ? StoredMemory.None
                        : AccessOf(instructions[index]).Sees | seen[index];
                    foreach (var predecessor in predecessors[index])
                    {
                        changed |= (visible & ~seen[predecessor]) != 0;
                        seen[predecessor] |= visible;
                    }
                }
            }

            waits.RemoveWhere(pc => (Before(outstanding, byPc[pc]) & seen[byPc[pc]]) == 0);
            return waits;

            StoredMemory Before(StoredMemory[] after, int index)
            {
                var state = StoredMemory.None;
                foreach (var predecessor in predecessors[index])
                {
                    state |= after[predecessor];
                }

                return state;
            }
        }

        /// <summary>The device memory an instruction stores to, and the outstanding stores of its wave it could see or
        /// give away.</summary>
        private (StoredMemory Stores, StoredMemory Sees) AccessOf(Gen5ShaderInstruction instruction)
        {
            var opcode = instruction.Opcode;
            var writes = opcode.Contains("Store", StringComparison.Ordinal) || opcode.Contains("Atomic", StringComparison.Ordinal);
            switch (instruction.Encoding)
            {
                case Gen5ShaderEncoding.Mubuf:
                case Gen5ShaderEncoding.Mtbuf:
                    return writes ? (StoredMemory.Buffer, StoredMemory.All)
                        : opcode.Contains("Load", StringComparison.Ordinal) ? (StoredMemory.None, StoredMemory.Buffer)
                        : default;
                case Gen5ShaderEncoding.Flat:
                    if (opcode.StartsWith("Scratch", StringComparison.Ordinal) ||
                        _request.Memory.Find(instruction.Pc)?.AddressSpace is FlatAddressSpace.Shared or FlatAddressSpace.Private)
                    {
                        return default;
                    }

                    return writes ? (StoredMemory.Buffer, StoredMemory.All) : (StoredMemory.None, StoredMemory.Buffer);
                case Gen5ShaderEncoding.Mimg:
                    // A ray query reads its tree from a buffer.
                    return writes ? (StoredMemory.Image, StoredMemory.All)
                        : opcode.StartsWith("ImageBvh", StringComparison.Ordinal) ? (StoredMemory.None, StoredMemory.Buffer)
                        : opcode.StartsWith("ImageGetResinfo", StringComparison.Ordinal) ||
                            opcode.StartsWith("ImageGetLod", StringComparison.Ordinal) ? default
                        : (StoredMemory.None, StoredMemory.Image);
                case Gen5ShaderEncoding.Ds:
                    // Global data share is what groups order each other by.
                    return instruction.Control is Gen5DataShareControl { Gds: true } ? (StoredMemory.None, StoredMemory.All) : default;
                case Gen5ShaderEncoding.Smem:
                case Gen5ShaderEncoding.Smrd:
                    // Scalar loads see a vector store only after the scalar cache is dropped.
                    return writes || opcode.StartsWith("SDcacheInv", StringComparison.Ordinal)
                        ? (StoredMemory.None, StoredMemory.All)
                        : default;
                default:
                    return default;
            }
        }

        /// <summary>The halves of an emulated wave64 at a wait for the wave's stores: both have finished theirs, and each
        /// sees the other's.</summary>
        private void EmitWaveStoreMeeting()
        {
            const string Fence =
                "atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_texture, memory_order_seq_cst, thread_scope_device);";
            Line(Fence);
            Line(Wave64Barrier);
            Line(Fence);
        }
    }
}
