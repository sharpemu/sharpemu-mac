// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

// Dispatches of a program whose groups poll what an earlier group stores (Gen5MslShader.GroupsWaitForEachOther): no more
// groups at a time than the GPU has cores, in batches with a barrier between them. A group that shares its core with one
// that polls can stand still until the poll gives up (Gen5MslTranslator.GroupWaits.cs has the measurements).
//
// The CPU knows the counts of most dispatches and records just the batches they need. Counts the GPU reads are split by a
// kernel into a fixed number of slots; those past the last batch hold zero groups. A dispatch that needs more batches than
// there are gets larger ones, and says so.
internal sealed partial class MetalRenderHost
{
    // The most batches of a dispatch whose counts the CPU knows, and the slots of one whose counts only the GPU does.
    internal const uint MaxWaitingBatches = 1024;
    internal const uint CountedWaitingBatches = 64;

    // The ID of a batch's first group, then its counts, each a uint3 and a word of padding. The first is bound as a
    // constant buffer, whose offset has to be a multiple of 32 on some of the feature sets a Mac has.
    private const uint BatchBytes = 32;
    private const uint BatchCounts = 16;

    // Fewer cores than this no Apple silicon Mac has: safe for one that does not say.
    private const uint FewestGpuCores = 5;

    /// <summary>The groups of such a program that run at a time; 0 for all of them.</summary>
    internal uint WaitingGroupsAtOnce { get; set; } = DefaultWaitingGroupsAtOnce();

    private static uint DefaultWaitingGroupsAtOnce()
    {
        if (uint.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_WAITING_GROUPS"), out var groups))
        {
            return groups;
        }

        var cores = SharpEmu.Logging.HostSystemInfo.MacGpuCoreCount;
        if (cores > 0)
        {
            return (uint)cores;
        }

        MetalV2Diagnostics.WarnOnce("gpu-core-count",
            $"The system does not say how many cores the GPU has: groups that wait for each other run {FewestGpuCores} at a time.");
        return FewestGpuCores;
    }

    /// <summary>How a dispatch is cut: along its longest axis into runs of <see cref="Size"/> groups, a line of
    /// <see cref="PerLine"/> of them for each place on the other two.</summary>
    internal readonly record struct WaitingBatchPlan(int Axis, uint Size, uint PerLine, uint Count)
    {
        public (uint X, uint Y, uint Z) Base(uint index, uint x, uint y, uint z)
        {
            if (Count == 1)
            {
                return default;
            }

            var (run, line) = (index % PerLine * Size, index / PerLine);
            return Axis switch
            {
                0 => (run, line % y, line / y),
                1 => (line % x, run, line / x),
                _ => (line % x, line / x, run),
            };
        }

        public (uint X, uint Y, uint Z) Groups(uint index, uint x, uint y, uint z)
        {
            if (Count == 1)
            {
                return (x, y, z);
            }

            var run = index % PerLine * Size;
            return Axis switch
            {
                0 => (Math.Min(Size, x - run), 1, 1),
                1 => (1, Math.Min(Size, y - run), 1),
                _ => (1, 1, Math.Min(Size, z - run)),
            };
        }
    }

    // The kernel below computes the same.
    internal static WaitingBatchPlan PlanWaitingBatches(uint x, uint y, uint z, uint atOnce, uint most)
    {
        var axis = x >= y && x >= z ? 0 : y >= z ? 1 : 2;
        var length = axis == 0 ? x : axis == 1 ? y : z;
        var lines = axis == 0 ? (ulong)y * z : axis == 1 ? (ulong)x * z : (ulong)x * y;
        if (atOnce == 0 || lines > most || (ulong)length * lines <= atOnce)
        {
            return new WaitingBatchPlan(axis, length, 1, 1);
        }

        var perLine = Math.Min(((length - 1) / atOnce) + 1, most / (uint)lines);
        var size = Math.Max(((length - 1) / perLine) + 1, Math.Min(atOnce, length));
        perLine = ((length - 1) / size) + 1;
        return new WaitingBatchPlan(axis, size, perLine, perLine * (uint)lines);
    }

    private const string WaitingGroupsFunction = "sharpemu_split_waiting_groups";
    private const string WaitingGroupsSource = GroupCapSource + """


        struct sharpemu_waiting_batch
        {
            packed_uint3 first;
            uint pad0;
            packed_uint3 groups;
            uint pad1;
        };

        struct sharpemu_waiting_split
        {
            uint at_once;
            uint most;
            uint records;
            uint program;
            packed_uint3 base;
        };

        kernel void sharpemu_split_waiting_groups(device const packed_uint3& counted [[buffer(0)]],
                                                  device sharpemu_waiting_batch* batches [[buffer(1)]],
                                                  constant sharpemu_waiting_split& split [[buffer(2)]],
                                                  device sharpemu_refused_groups& crowded [[buffer(3)]])
        {
            const uint3 groups = uint3(counted);
            const bool none = any(groups == 0u);
            const uint axis = groups.x >= groups.y && groups.x >= groups.z ? 0u : groups.y >= groups.z ? 1u : 2u;
            const uint second = axis == 0u ? 1u : 0u;
            const uint third = axis == 2u ? 1u : 2u;
            const uint length = groups[axis];
            const ulong lines = ulong(groups[second]) * groups[third];
            const bool whole = none || split.at_once == 0u || lines > split.most || ulong(length) * lines <= split.at_once;
            uint size = length;
            uint per_line = 1u;
            uint count = none ? 0u : 1u;
            if (!whole)
            {
                per_line = min((length - 1u) / split.at_once + 1u, split.most / uint(lines));
                size = max((length - 1u) / per_line + 1u, min(split.at_once, length));
                per_line = (length - 1u) / size + 1u;
                count = per_line * uint(lines);
            }

            for (uint index = 0u; index < split.records; index++)
            {
                uint3 first = uint3(0u);
                uint3 part = uint3(0u);
                if (index < count)
                {
                    part = groups;
                    if (count != 1u)
                    {
                        const uint line = index / per_line;
                        first[axis] = index % per_line * size;
                        first[second] = line % groups[second];
                        first[third] = line / groups[second];
                        part = uint3(1u);
                        part[axis] = min(size, length - first[axis]);
                    }
                }

                batches[index].first = packed_uint3(first + uint3(split.base));
                batches[index].groups = packed_uint3(part);
            }

            if (!none && split.at_once != 0u && (count == 1u ? ulong(length) * lines : ulong(size)) > split.at_once)
            {
                atomic_store_explicit(&crowded.program, split.program, memory_order_relaxed);
                for (uint word = 0u; word < 3u; word++)
                {
                    atomic_store_explicit(&crowded.groups[word], groups[word], memory_order_relaxed);
                }

                atomic_fetch_add_explicit(&crowded.count, 1u, memory_order_relaxed);
            }
        }
        """;

    // The slots the kernel splits a dispatch into; none for a program whose groups wait for nobody.
    private readonly record struct WaitingBatches(MetalGuestRange Slots, uint Count);

    private nint _waitingGroupsPipeline;
    private nint _crowdedGroupsBuffer;
    private nint _crowdedGroupsContents;
    private uint _crowdedGroupsSeen;
    private long _crowdedDispatches;
    private long _crowdedDispatchesReported;

    /// <summary>Dispatches of such a program that ran in batches of more groups than <see cref="WaitingGroupsAtOnce"/>, for tests.</summary>
    internal long CrowdedDispatches
    {
        get
        {
            ReportCrowdedGroups();
            return _crowdedDispatches;
        }
    }

    // Called before anything of the dispatch is ordered: its groups do not run beside those of the dispatches before it,
    // which may be of the same program.
    private void KeepWaitingGroupsApart(MetalPipelineEntry entry)
    {
        if (entry.GroupsWaitForEachOther)
        {
            _nextDispatchMayOverlap = false;
        }
    }

    // A dispatch whose counts the CPU knows. The pipeline and its bindings are set.
    private unsafe void SendWaitingGroups(nint encoder, MetalPipelineEntry entry, uint groupsX, uint groupsY, uint groupsZ,
        (uint X, uint Y, uint Z) groupBase)
    {
        var (x, y, z) = (Math.Max(groupsX, 1), Math.Max(groupsY, 1), Math.Max(groupsZ, 1));
        var plan = PlanWaitingBatches(x, y, z, WaitingGroupsAtOnce, MaxWaitingBatches);
        NoteCrowded(entry, plan, x, y, z);
        var first = stackalloc uint[3];
        for (var index = 0u; index < plan.Count; index++)
        {
            if (index != 0)
            {
                SendWaitingBarrier(encoder);
            }

            var start = plan.Base(index, x, y, z);
            var groups = plan.Groups(index, x, y, z);
            (first[0], first[1], first[2]) = (groupBase.X + start.X, groupBase.Y + start.Y, groupBase.Z + start.Z);
            MetalNative.SendSetBytes(encoder, SelHullSetBytes, (nint)first, 3 * sizeof(uint), Gen5MslArgumentLayout.GroupBaseBufferIndex);
            MetalNative.SendDispatch(encoder, SelDispatchThreadgroups,
                new MtlSize { Width = groups.X, Height = groups.Y, Depth = groups.Z }, entry.ThreadsPerThreadgroup);
        }
    }

    // The same where a check may still zero the counts on the GPU (CheckDispatch): as many slots as they need if it does not.
    private WaitingBatches SplitCheckedGroups(nint encoder, MetalPipelineEntry entry, in MetalGuestRange checkedGroups,
        uint groupsX, uint groupsY, uint groupsZ, (uint X, uint Y, uint Z) groupBase)
    {
        if (!entry.GroupsWaitForEachOther || !checkedGroups.IsValid)
        {
            return default;
        }

        var plan = PlanWaitingBatches(Math.Max(groupsX, 1), Math.Max(groupsY, 1), Math.Max(groupsZ, 1), WaitingGroupsAtOnce, MaxWaitingBatches);
        return EncodeWaitingSplit(encoder, entry, in checkedGroups, plan.Count, MaxWaitingBatches, groupBase);
    }

    // The slots of a dispatch only the GPU knows the counts of, for SendCountedDispatch. Called before the pipeline and its
    // bindings are set.
    private WaitingBatches SplitCountedGroups(nint encoder, MetalPipelineEntry entry, in MetalGuestRange groups) =>
        entry.GroupsWaitForEachOther
            ? EncodeWaitingSplit(encoder, entry, in groups, WaitingGroupsAtOnce == 0 ? 1 : CountedWaitingBatches, CountedWaitingBatches, default)
            : default;

    private unsafe WaitingBatches EncodeWaitingSplit(nint encoder, MetalPipelineEntry entry, in MetalGuestRange groups, uint slots, uint most,
        (uint X, uint Y, uint Z) groupBase)
    {
        ReportCrowdedGroups();
        if (_waitingGroupsPipeline == 0)
        {
            _waitingGroupsPipeline = BuildGuardPipeline(WaitingGroupsSource, WaitingGroupsFunction, render: false);
            _crowdedGroupsBuffer = _guestMemory.CreateResidentSharedBuffer(
                RefusedGroupsWords * sizeof(uint), "compute.crowded-groups", out _crowdedGroupsContents, out _);
            new Span<uint>((void*)_crowdedGroupsContents, RefusedGroupsWords).Clear();
        }

        var list = _guestMemory.Allocate(slots * BatchBytes, BatchBytes, out _);
        var split = stackalloc uint[7] { WaitingGroupsAtOnce, most, slots, (uint)entry.VertexHash, groupBase.X, groupBase.Y, groupBase.Z };
        NameSubmissionResidents(encoder, stages: 0, ResidentMarkCompute);
        BeginWordTransfer(encoder, _waitingGroupsPipeline);
        MetalNative.SendSetBuffer(encoder, SelSetComputeBuffer, groups.Buffer, (nuint)groups.Offset, 0);
        MetalNative.SendSetBuffer(encoder, SelSetComputeBuffer, list.Buffer, (nuint)list.Offset, 1);
        MetalNative.SendSetBytes(encoder, SelHullSetBytes, (nint)split, 7 * sizeof(uint), 2);
        MetalNative.SendSetBuffer(encoder, SelSetComputeBuffer, _crowdedGroupsBuffer, 0, 3);
        MetalNative.SendDispatch(encoder, SelDispatchThreadgroups,
            new MtlSize { Width = 1, Height = 1, Depth = 1 }, new MtlSize { Width = 1, Height = 1, Depth = 1 });
        EndWordTransfer(encoder);
        return new WaitingBatches(list, slots);
    }

    // An indirect dispatch, whole or in the batches it was split into.
    private void SendCountedDispatch(nint encoder, MetalPipelineEntry entry, in MetalGuestRange groups, in WaitingBatches batches)
    {
        if (batches.Count != 0)
        {
            SendWaitingBatches(encoder, entry, in batches);
            return;
        }

        MetalV2Native.SendDispatchIndirect(encoder, SelDispatchIndirect, groups.Buffer, (nuint)groups.Offset, entry.ThreadsPerThreadgroup);
    }

    private void SendWaitingBatches(nint encoder, MetalPipelineEntry entry, in WaitingBatches batches)
    {
        var slot = batches.Slots.Offset;
        for (var index = 0u; index < batches.Count; index++, slot += BatchBytes)
        {
            if (index != 0)
            {
                SendWaitingBarrier(encoder);
            }

            MetalNative.SendSetBuffer(encoder, SelSetComputeBuffer, batches.Slots.Buffer, (nuint)slot, Gen5MslArgumentLayout.GroupBaseBufferIndex);
            MetalV2Native.SendDispatchIndirect(
                encoder, SelDispatchIndirect, batches.Slots.Buffer, (nuint)(slot + BatchCounts), entry.ThreadsPerThreadgroup);
        }
    }

    private void SendWaitingBarrier(nint encoder) =>
        MetalV2Native.SendMemoryBarrierScope(encoder, SelComputeMemoryBarrier, Mtl.BarrierScopeBuffers | Mtl.BarrierScopeTextures);

    private void NoteCrowded(MetalPipelineEntry entry, in WaitingBatchPlan plan, uint x, uint y, uint z)
    {
        var largest = plan.Count == 1 ? (UInt128)x * y * z : plan.Size;
        if (WaitingGroupsAtOnce != 0 && largest > WaitingGroupsAtOnce)
        {
            NoteCrowded(1, (uint)entry.VertexHash, x, y, z);
        }
    }

    // What the GPU split since the last call.
    private unsafe void ReportCrowdedGroups()
    {
        if (_crowdedGroupsContents == 0)
        {
            return;
        }

        var words = (uint*)_crowdedGroupsContents;
        var count = Volatile.Read(ref words[0]);
        if (count != _crowdedGroupsSeen)
        {
            var crowded = count - _crowdedGroupsSeen;
            _crowdedGroupsSeen = count;
            NoteCrowded(crowded, words[1], words[2], words[3], words[4]);
        }
    }

    // The first is said, and each one that doubles their count.
    private void NoteCrowded(uint dispatches, uint program, uint x, uint y, uint z)
    {
        _crowdedDispatches += dispatches;
        if (_crowdedDispatches < 2 * _crowdedDispatchesReported)
        {
            return;
        }

        _crowdedDispatchesReported = _crowdedDispatches;
        Console.Error.WriteLine(
            $"[METAL-V2][WARN][WAITING_GROUPS] A dispatch of groups that wait for each other is too large to run {WaitingGroupsAtOnce} at a time, " +
            $"so more of them share a core and a wait may give up: groups={x}x{y}x{z} program=0x...{program:X8} dispatches={_crowdedDispatches}.");
    }

    private void DisposeWaitingGroups()
    {
        if (_waitingGroupsPipeline != 0)
        {
            ReportCrowdedGroups();
            MetalNative.SendVoid(_waitingGroupsPipeline, SelRelease);
            _guestMemory.ReleaseMeshletBuffer(_crowdedGroupsBuffer);
            _waitingGroupsPipeline = 0;
            _crowdedGroupsBuffer = 0;
            _crowdedGroupsContents = 0;
        }
    }
}
