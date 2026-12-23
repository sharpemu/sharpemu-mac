// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

public sealed partial class ComputeSceneTests
{
    private const uint ThreadDimensions = 0x21;

    // Metal states no limit on the groups of a dispatch, and the guest's counts have 32 bits: 65,535, the limit of the Vulkan
    // devices, is none here. With spilled LDS the groups run in chunks.
    [Theory]
    [InlineData(65535u, false, false)]
    [InlineData(65536u, false, false)]
    [InlineData(70000u, false, false)]
    [InlineData(70000u, true, false)]
    [InlineData(70000u, false, true)]
    [InlineData(70000u, true, true)]
    public void ADispatchOfMoreThan65535GroupsRunsThemAll(uint groups, bool threadUnits, bool spilledLds)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var output = Fill(rig, groups * 2, 0xFFFFFFFF);
        var pm4 = Setup(rig, new ScenePm4(), ComputeScenePrograms.MultiDimX,
                [.. Vsharp(output, 8, groups), groups, 1, 1, 1, 1], 1, ldsBytes: spilledLds ? SpilledLdsBytes : 0)
            .DispatchDirect(groups, 1, 1, threadUnits ? ThreadDimensions : 1u);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal((int)groups, GroupsThatStored(rig, output, groups));
        Assert.Equal(0, rig.Host.RefusedGroupCounts);
    }

    // The same counts from a record the GPU wrote, in groups and in threads: only a nonsense count is refused.
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void AnIndirectDispatchOfMoreThan65535GroupsRunsThemAll(bool threadUnits, bool spilledLds)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint groups = 70000;
        var output = Fill(rig, groups * 2, 0xFFFFFFFF);
        var arguments = rig.Memory.Upload<uint>([1u, 1u, 1u, 0u], 256);
        var pm4 = new ScenePm4();
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, arguments, groups, 1, 1);
        Setup(rig, CsFlush(pm4), ComputeScenePrograms.MultiDimX,
                [.. Vsharp(output, 8, groups), groups, 1, 1, 1, 1], 1, ldsBytes: spilledLds ? SpilledLdsBytes : 0)
            .DispatchIndirect(arguments, threadUnits ? ThreadDimensions : 1u);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal((int)groups, GroupsThatStored(rig, output, groups));
        Assert.Equal(0, rig.Host.RefusedGroupCounts);
    }

    // Group g of a program of one thread writes record g.
    private static int GroupsThatStored(SceneRig rig, ulong output, uint groups)
    {
        var records = rig.Read<uint>(output, (int)(groups * 2));
        return Enumerable.Range(0, (int)groups).Count(group => records[group * 2] != 0xFFFFFFFF);
    }

    // Every group takes items off a shared queue until it is empty, and carries each through LDS past the 32 KB Metal has.
    // It reads no group ID, which makes it a persistent-threads kernel (Gen5PersistentThreadsAnalysis).
    // s[0:3]: next item, groups that ran; s[4:7]: one dword for each item; s8: the items.
    private static readonly uint[] QueueThroughHighLds =
    [
        0x7E020281,                // v_mov_b32_e32 v1, 1
        0x7D840080,                // v_cmp_eq_u32_e32 vcc, 0, v0
        0xBE8E246A,                // s_and_saveexec_b64 s[14:15], vcc
        0xE0C80004, 0x80000100,    // buffer_atomic_add v1, off, s[0:3], 0 offset:4
        0xBEFE040E,                // s_mov_b64 exec, s[14:15]
        0x34080082,                // v_lshlrev_b32_e32 v4, 2, v0
        0x7E040281,                // loop: v_mov_b32_e32 v2, 1
        0xE0C84000, 0x80000200,    // buffer_atomic_add v2, off, s[0:3], 0 glc
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0x7D880408,                // v_cmp_gt_u32_e32 vcc, s8, v2
        0x87FE6A7E,                // s_and_b64 exec, exec, vcc
        0xBF88000A,                // s_cbranch_execz done
        0x4A060487,                // v_add_nc_u32_e32 v3, 7, v2
        0xD834EA60, 0x00000304,    // ds_write_b32 v4, v3 offset:60000
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0xD8D8EA60, 0x05000004,    // ds_read_b32 v5, v4 offset:60000
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0xE0702000, 0x80010502,    // buffer_store_dword v5, v2, s[4:7], 0 idxen
        0xBF82FFEF,                // s_branch loop
        0xBF810000,                // done: s_endpgm
    ];

    // The host launches 64 groups of such a program at a time, whatever the guest asks for, and so 64 of each chunk of a
    // spilled dispatch. Its groups are interchangeable, so those drain the whole queue.
    [Fact]
    public void APersistentProgramWithSpilledLdsDrainsItsQueue()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint items = 50000, groups = 1440;
        var queue = rig.Memory.Upload<uint>([0u, 0u, 0u, 0u], 256);
        var output = Fill(rig, items, 0xFFFFFFFF);
        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(QueueThroughHighLds), 64, 1, 1, [.. Vsharp(queue, 4, 4), .. Vsharp(output, 4, items), items],
            groupIdX: false, ldsBytes: SpilledLdsBytes);
        rig.Submit(state.Emit(new ScenePm4()).DispatchDirect(groups, 1, 1));
        Assert.Empty(rig.Fatals);
        var chunks = (uint)LocalDataShareSpill.ChunkCount(groups, 1, 1, LocalDataShareSpill.MaxSlots);
        Assert.Equal(chunks * 64, rig.Read<uint>(queue, 2)[1]);
        Assert.Equal(Enumerable.Range(0, (int)items).Select(item => (uint)item + 7), rig.Read<uint>(output, (int)items));
    }
}
