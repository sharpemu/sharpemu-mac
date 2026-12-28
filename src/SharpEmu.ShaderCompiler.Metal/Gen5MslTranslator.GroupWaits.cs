// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;

namespace SharpEmu.ShaderCompiler.Metal;

// Compute programs whose groups wait for each other (Gen5ReadOrderAnalysis.WaitsForAnotherGroup): each group of a onesweep
// radix scatter takes the next partition and then polls the flag of the one before it.
//
// The console keeps every group it has started running, so that flag always comes. Metal makes no such promise. With four or
// more groups a core, a group of one title's scatter that had taken its partition did not get to publish the flag while the
// others spun on it, however long they were let spin: they ran to the step cap and left, and what is built on the sort (a
// ray tracing acceleration structure) was garbage. In a test of that scatter alone (45 partitions of 256 threads, 8 passes,
// base M4) one sort in five went wrong, at 57 ms on average; up to 28 partitions at a time none did.
//
// With one group a core nothing that spins stands in the way of a group that is waited for. Two things see to that. The program
// takes nearly all the threadgroup memory a group may have, and does not use it: a core hands out no more than it has, and a
// group keeps its share until it ends. That alone leaves two groups on a core (an M4 of 10 cores ran 20 of these at once in
// each of 2,056 sorts), and one sort in some hundreds to thousands still went wrong, always in the poll. So the host also
// starts no more groups at a time than the GPU has cores (Gen5MslShader.GroupsWaitForEachOther,
// MetalRenderHost.WaitingGroups.cs), and the program adds the base of its batch to the group ID. That sorted right 14,498
// times out of 14,498, three sorts side by side among them, and 987 out of 987 beside other work on the GPU.
//
// A batch ends before the next one starts, so a group must not wait for one after it. The console starts groups in order and
// a dispatch can have more than it keeps running, so a program that did would hang there too, unless it counted on its
// dispatches being small.
//
// A pair lock (Templates/pair_atomic_prelude.msl) is a wait too, if only for the two stores its holder makes. In a test of 1,024
// groups of 32 lanes that store 16 scattered pairs each, holders stood still until the lanes that wanted their locks gave up:
// 700 ms and thousands of lanes out of tries. Neither more slots, nor another memory order, nor pauses between the tries cured
// that; fewer groups on a core did. With 32 a core it still happened, with 16 or fewer it did not, and four a core were the
// fastest, at 0.3 ms. One is too few: a pass that stores the boxes of a tree took up to twice as long.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        // Metal's limit for a threadgroup on every Apple GPU, less room for the alignment of the arrays declared beside it.
        private const uint ThreadgroupMemoryDwords = (32768 - 256) / sizeof(uint);

        private const uint PairLockGroupsPerCore = 4;

        /// <summary>How many groups of this program may share a core, or 0 for as many as the GPU likes. A persistent-threads
        /// kernel waits too, but for work any of its groups can do; the host launches fewer of those instead. Groups that meet
        /// at a global wave sync resource need each other running, so nothing holds any of them back.</summary>
        private uint GroupsPerCoreLimit => _groupsPerCoreLimit ??=
            !_options.LimitWaitingGroups || _stage != Gen5MslStage.Compute || IsPersistentThreadsKernel() ? 0
            : Ir.Gen5ReadOrderAnalysis.WaitsForAnotherGroup(_request.Program.Instructions) ? 1
            : _takesPairLocks && !_usesGlobalWaveSync ? PairLockGroupsPerCore
            : 0;

        private uint? _groupsPerCoreLimit;

        /// <summary>See <see cref="Gen5MslShader.GroupsWaitForEachOther"/>. Groups that also meet at a global wave sync resource
        /// all have to be running.</summary>
        private bool GroupsWaitForEachOther => GroupsPerCoreLimit == 1 && !_usesGlobalWaveSync;

        /// <summary>The host runs the dispatch in parts, and binds the ID of each part's first group.</summary>
        private bool TakesGroupBase => SpillsLds || GroupsWaitForEachOther;

        /// <summary>Takes the threadgroup memory the program's own arrays leave of a group's share. One write and one read back of it, which the
        /// compiler may not drop, keep the array in the pipeline.</summary>
        private void DeclareCoreReservation(StringBuilder source)
        {
            var groups = GroupsPerCoreLimit;
            if (groups == 0)
            {
                return;
            }

            var used = _usesLds && !SpillsLds ? _computeLdsDwords : 0u;
            if (IsWave64 && !AliasesWaveScratchIntoLds)
            {
                used += (DeclaresWaveScratch ? ComputeWaveScratchDwords : 0u) + (IsBridgedComputeWaves ? BridgedWavesPerThreadgroup : 0u);
            }

            var share = ThreadgroupMemoryDwords / groups;
            if (used >= share)
            {
                return;
            }

            var free = share - used;
            source.AppendLine($"    threadgroup uint sharpemu_core_reservation[{free}];");
            source.AppendLine($"    ((volatile threadgroup uint*)sharpemu_core_reservation)[sharpemu_local_id.x % {free}u] = 0u;");
            source.AppendLine($"    (void)((volatile threadgroup uint*)sharpemu_core_reservation)[sharpemu_local_id.x % {free}u];");
        }
    }
}
