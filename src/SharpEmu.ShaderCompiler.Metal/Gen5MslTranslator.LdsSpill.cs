// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;

namespace SharpEmu.ShaderCompiler.Metal;

// The LDS of a compute program that declares more than threadgroup memory holds (LocalDataShareSpill): a 64 KB slot of a
// device buffer. The host dispatches at most as many groups at once as there are slots, one chunk after the other, so a group
// takes the slot of its linear position in its chunk; the group ID the program reads adds the chunk's base. A slot is not
// cleared: guest LDS, and threadgroup memory, hold whatever was there.
//
// Threadgroup memory needs no fence between the accesses of one simdgroup; device memory does. So every barrier of such a
// program covers device memory too, and the wave's own LDS order (LdsBarriersBefore) is kept with a simdgroup fence even
// where the wave is one simdgroup.
public static partial class Gen5MslTranslator
{
    private const string GroupAndDeviceMemory = "mem_flags::mem_threadgroup | mem_flags::mem_device";

    // The dwords of a slot the program may address: a power of two, as LDS addresses are masked into it.
    private static uint SpilledLdsDwordCount(ShaderCompileRequest request) =>
        Math.Min(System.Numerics.BitOperations.RoundUpToPowerOf2(request.LocalDataShareDwords), LocalDataShareSpill.SlotDwords);

    private sealed partial class CompilationContext
    {
        /// <summary>The compute program's LDS is a slot of the host's device buffer.</summary>
        private bool SpillsLds { get; }

        private bool LdsInDeviceMemory => SpillsLds || UsesDeviceLds;

        /// <summary>The memory a barrier between a group's lanes orders: where the group keeps what it shares.</summary>
        private string GroupMemoryFlags => LdsInDeviceMemory ? GroupAndDeviceMemory : "mem_flags::mem_threadgroup";

        // The wave's halves are two simdgroups: what one stored in device memory is ordered for the other by a fence of the
        // threadgroup's scope around the count they meet at.
        private string PairFence => LdsInDeviceMemory
            ? $"atomic_thread_fence({GroupAndDeviceMemory}, memory_order_seq_cst, thread_scope_threadgroup); "
            : string.Empty;

        /// <summary>The wave's LDS accesses need ordering: its halves are two simdgroups, or its LDS is device memory.</summary>
        private bool OrdersLdsAccesses => _usesLds && (IsWave64 || SpillsLds);

        private string LdsOrderBarrier => IsWave64 ? Wave64Barrier : "simdgroup_barrier(mem_flags::mem_device);";

        private void EmitGroupBaseParameters(StringBuilder source)
        {
            source.AppendLine("    uint3 sharpemu_chunk_group [[threadgroup_position_in_grid]],");
            if (SpillsLds)
            {
                source.AppendLine("    uint3 sharpemu_chunk_size [[threadgroups_per_grid]],");
            }

            source.AppendLine($"    constant packed_uint3& sharpemu_group_base [[buffer({Gen5MslArgumentLayout.GroupBaseBufferIndex})]],");
        }

        private static void EmitSpilledLdsPointer(StringBuilder source) =>
            source.AppendLine(
                $"    device uint* sharpemu_lds = {ResourcesName}.{Gen5MslArgumentLayout.LdsSpillName} + {LocalDataShareSpill.SlotDwords}u * " +
                "(sharpemu_chunk_group.x + sharpemu_chunk_size.x * (sharpemu_chunk_group.y + sharpemu_chunk_size.y * sharpemu_chunk_group.z));");
    }
}
