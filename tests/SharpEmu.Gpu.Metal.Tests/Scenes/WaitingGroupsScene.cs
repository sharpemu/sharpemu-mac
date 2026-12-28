// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A dispatch whose groups wait for each other, as a radix sort's scatter does: each takes a ticket, works a little, polls the
/// flag of the ticket before its own and raises its own. It counts how many of them are running, and each group's ID.
/// </summary>
internal sealed class WaitingGroupsScene(SceneRig rig, uint x, uint y, uint z)
{
    // Where the counts of the group IDs start, behind the tickets' flags.
    private const uint Ran = 1024;

    // s[0:3]: next ticket, groups running, the most of them, zero. s[4:7]: one dword for each ticket, and from 1024 on one for
    // each group. s8, s9: the groups on the first two axes. s[10:12]: the group's ID. Assembled with llvm-mc for gfx1030, wave64.
    private static readonly uint[] Program =
    [
        0x7E020281,                // v_mov_b32 v1, 1
        0x7D840080,                // v_cmp_eq_u32 vcc, 0, v0
        0xBE8E246A,                // s_and_saveexec_b64 s[14:15], vcc
        0xBF88002B,                // s_cbranch_execz end
        0xE0C84004, 0x80000100,    // buffer_atomic_add v1, off, s[0:3], 0 offset:4 glc
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0x4A020281,                // v_add_nc_u32 v1, 1, v1
        0xE0E00008, 0x80000100,    // buffer_atomic_umax v1, off, s[0:3], 0 offset:8
        0x7E040281,                // v_mov_b32 v2, 1
        0xE0C84000, 0x80000200,    // buffer_atomic_add v2, off, s[0:3], 0 glc
        0x930D090C,                // s_mul_i32 s13, s12, s9
        0x810D0B0D,                // s_add_i32 s13, s13, s11
        0x930D080D,                // s_mul_i32 s13, s13, s8
        0x810D0A0D,                // s_add_i32 s13, s13, s10
        0xBE9003FF, 0x000000C8,    // s_mov_b32 s16, 200
        0x7E0C0280,                // v_mov_b32 v6, 0
        0xE030400C, 0x80000500,    // work: buffer_load_dword v5, off, s[0:3], 0 offset:12 glc
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0x4A0C0B06,                // v_add_nc_u32 v6, v6, v5
        0x81908110,                // s_sub_i32 s16, s16, 1
        0xBF078010,                // s_cmp_lg_u32 s16, 0
        0xBF85FFF9,                // s_cbranch_scc1 work
        0x7D840480,                // v_cmp_eq_u32 vcc, 0, v2
        0xBF870006,                // s_cbranch_vccnz publish
        0x4A0604C1,                // v_add_nc_u32 v3, -1, v2
        0xE0306000, 0x80010403,    // poll: buffer_load_dword v4, v3, s[4:7], 0 idxen glc
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0x7D840880,                // v_cmp_eq_u32 vcc, 0, v4
        0xBF87FFFB,                // s_cbranch_vccnz poll
        0x4A080C81,                // publish: v_add_nc_u32 v4, 1, v6
        0xE0706000, 0x80010402,    // buffer_store_dword v4, v2, s[4:7], 0 idxen glc
        0x7E0E020D,                // v_mov_b32 v7, s13
        0x4A0E0EFF, 0x00000400,    // v_add_nc_u32 v7, 0x400, v7
        0x7E100281,                // v_mov_b32 v8, 1
        0xE0C82000, 0x80010807,    // buffer_atomic_add v8, v7, s[4:7], 0 idxen
        0x7E1202C1,                // v_mov_b32 v9, -1
        0xE0C80004, 0x80000900,    // buffer_atomic_add v9, off, s[0:3], 0 offset:4
        0xBF810000,                // end: s_endpgm
    ];

    private readonly ulong _state = Zeros(rig, 4);
    private readonly ulong _groups = Zeros(rig, 2 * Ran);

    public uint Groups => x * y * z;

    private static ulong Zeros(SceneRig rig, uint dwords)
    {
        var address = rig.Memory.Allocate(dwords * sizeof(uint), 256);
        rig.Memory.Write<uint>(address, new uint[dwords]);
        return address;
    }

    /// <summary>The program and its registers; the dispatch goes behind them.</summary>
    public ScenePm4 Setup(ScenePm4 pm4)
    {
        Assert.InRange(Groups, 1u, Ran);
        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(Program), 64, 1, 1,
            [.. Descriptors.Buffer(_state, 4, 4), .. Descriptors.Buffer(_groups, 4, 2 * Ran), x, y], groupIdY: true, groupIdZ: true);
        return state.Emit(pm4);
    }

    /// <summary>Each group ran `times` times under an ID of its own.</summary>
    public void AssertEachGroupRan(uint times)
    {
        Assert.Empty(rig.Fatals);
        Assert.Equal((Groups * times, 0u), (rig.Read<uint>(_state, 4)[0], rig.Read<uint>(_state, 4)[1]));
        Assert.All(rig.Read<uint>(_groups, (int)(2 * Ran)).Skip((int)Ran).Select(static (count, group) => (count, group)),
            ran => Assert.Equal((ran.group < Groups ? times : 0u, ran.group), ran));
    }

    /// <summary>The most groups that ran at a time.</summary>
    public uint MostAtOnce => rig.Read<uint>(_state, 4)[2];
}
