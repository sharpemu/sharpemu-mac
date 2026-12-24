// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

// The cap on the groups an indirect dispatch takes from a record the GPU wrote, and the count of the records past it.
internal sealed partial class MetalRenderHost
{
    // A garbage record hangs the GPU: 2^32 empty groups take seconds to launch alone (an M4 launches 0.6 to 1.5 billion a
    // second), so 2^24 cost 11 to 26 ms. That is twice a group for each pixel of a 4K frame, more than a real record asks for.
    internal const uint IndirectGroupCap = 1u << 24;

    // The refused records: how many, the last one's program (low half of its hash) and its counts.
    private const int RefusedGroupsWords = 5;

    private const string GroupCapSource = """
        #include <metal_stdlib>
        using namespace metal;

        struct sharpemu_refused_groups
        {
            atomic_uint count;
            atomic_uint program;
            atomic_uint groups[3];
        };

        // The groups a record asks for, or none when they are more than cap over all three axes.
        static uint3 sharpemu_capped_groups(uint3 groups, uint cap, uint program, device sharpemu_refused_groups& refused)
        {
            if (any(groups == 0u))
            {
                return uint3(0u);
            }

            // Each axis is at most cap (2^24) past the first test, and a plane past the second: no product wraps.
            if (any(groups > cap) || ulong(groups.x) * groups.y > cap || ulong(groups.x) * groups.y * groups.z > cap)
            {
                atomic_store_explicit(&refused.program, program, memory_order_relaxed);
                for (uint axis = 0u; axis < 3u; axis++)
                {
                    atomic_store_explicit(&refused.groups[axis], groups[axis], memory_order_relaxed);
                }

                atomic_fetch_add_explicit(&refused.count, 1u, memory_order_relaxed);
                return uint3(0u);
            }

            return groups;
        }
        """;

    // The encoding thread and the thread that writes the counter line both report.
    private readonly Lock _refusedGroupsLock = new();
    private nint _refusedGroupsBuffer;
    private nint _refusedGroupsContents;
    private uint _refusedGroupsSeen;
    private long _refusedGroups;
    private long _refusedGroupsReported;

    public ulong MaxIndirectWorkGroups => IndirectGroupCap;

    /// <summary>Indirect dispatches that ran nothing because their record asked for more groups than the cap, for tests.</summary>
    internal long RefusedGroupCounts
    {
        get
        {
            ReportRefusedGroups();
            return Interlocked.Read(ref _refusedGroups);
        }
    }

    private void BindRefusedGroups(nint encoder, nuint slot) =>
        MetalNative.SendSetBuffer(encoder, SelSetComputeBuffer, RefusedGroupsBuffer(), 0, slot);

    private unsafe nint RefusedGroupsBuffer()
    {
        if (_refusedGroupsBuffer == 0)
        {
            _refusedGroupsBuffer = _guestMemory.CreateResidentSharedBuffer(
                RefusedGroupsWords * sizeof(uint), "compute.refused-groups", out _refusedGroupsContents, out _);
            new Span<uint>((void*)_refusedGroupsContents, RefusedGroupsWords).Clear();
        }

        return _refusedGroupsBuffer;
    }

    // What the GPU refused since the last call: seen at the next indirect dispatch or counter report, a submission later.
    private unsafe void ReportRefusedGroups()
    {
        if (_refusedGroupsContents == 0)
        {
            return;
        }

        var words = (uint*)_refusedGroupsContents;
        if (Volatile.Read(ref words[0]) == Volatile.Read(ref _refusedGroupsSeen))
        {
            return;
        }

        using var held = _refusedGroupsLock.EnterScope();
        var count = Volatile.Read(ref words[0]);
        var refused = count - _refusedGroupsSeen;
        if (refused == 0)
        {
            return;
        }

        _refusedGroupsSeen = count;
        NoteRefusedGroups(refused, words[1], words[2], words[3], words[4]);
    }

    // A record the CPU read, on its way to a dispatch of the bound program.
    private void NoteRefusedGroups(uint x, uint y, uint z) =>
        NoteRefusedGroups(1, (uint)(_pendingComputePipeline?.VertexHash ?? 0), x, y, z);

    // The first is said, and each one that doubles their count.
    private void NoteRefusedGroups(uint refused, uint program, uint x, uint y, uint z)
    {
        using var held = _refusedGroupsLock.EnterScope();
        var total = Interlocked.Add(ref _refusedGroups, refused);
        if (total < 2 * _refusedGroupsReported)
        {
            return;
        }

        _refusedGroupsReported = total;
        Console.Error.WriteLine(
            $"[METAL-V2][WARN][DISPATCH_LIMIT] An indirect dispatch's record asks for more groups than {IndirectGroupCap}, so it runs nothing: " +
            $"groups={x}x{y}x{z} program=0x...{program:X8} dispatches={total}.");
    }

    private long _refusedGroupsTaken;

    // Refused since the last counter report.
    private long TakeRefusedGroups()
    {
        ReportRefusedGroups();
        var total = Interlocked.Read(ref _refusedGroups);
        return total - Interlocked.Exchange(ref _refusedGroupsTaken, total);
    }

    private void DisposeRefusedGroups()
    {
        if (_refusedGroupsBuffer != 0)
        {
            _guestMemory.ReleaseMeshletBuffer(_refusedGroupsBuffer);
            _refusedGroupsBuffer = 0;
            _refusedGroupsContents = 0;
        }
    }
}
