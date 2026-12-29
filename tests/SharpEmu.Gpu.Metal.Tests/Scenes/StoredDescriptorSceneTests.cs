// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A dispatch that stores a descriptor's address word and then loads it back goes through the address it stored, not through
/// the one the word held when the dispatch was recorded (upstream d768c333e).
/// </summary>
public sealed class StoredDescriptorSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Untouched = 0xCCCC_CCCC;

    // s[0:1] the record, s[2:3] the new target. The dword at record + 16 becomes s2; it is loaded back and, with s3, makes the
    // V# that 123 is stored through.
    private static uint[] Program(bool throughBuffer) =>
    [
        0xBE840300,                // s_mov_b32 s4, s0
        0x8805FF01, 0x00040000,    // s_or_b32 s5, s1, 0x40000
        0xBE8603C0,                // s_mov_b32 s6, 64
        0xBE8703FF, 0x00016204,    // s_mov_b32 s7, 0x16204
        0x7E040202,                // v_mov_b32_e32 v2, s2
        0xE0700010, 0x80010200,    // buffer_store_dword v2, off, s[4:7], 0 offset:16
        0xBBFD0000,                // s_waitcnt_vscnt null, 0x0
        0xF4800000, 0x00000000,    // s_dcache_inv
        // s_buffer_load_dword s8, s[4:7], 0x10 or s_load_dword s8, s[0:1], 0x10
        throughBuffer ? 0xF4200202u : 0xF4000200u, 0xFA000010,
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x8809FF03, 0x00040000,    // s_or_b32 s9, s3, 0x40000
        0xBE8A0381,                // s_mov_b32 s10, 1
        0xBE8B03FF, 0x00016204,    // s_mov_b32 s11, 0x16204
        0x7E0602FF, 0x0000007B,    // v_mov_b32_e32 v3, 123
        0xE0700000, 0x80020300,    // buffer_store_dword v3, off, s[8:11], 0
        0xBF810000,                // s_endpgm
    ];

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStoreGoesThroughTheAddressTheDispatchStored(bool throughBuffer)
    {
        using var rig = CreateRig();
        if (rig is null) return;

        var record = rig.Memory.Allocate(256, 256);
        var before = rig.Memory.Allocate(256, 256);
        var after = rig.Memory.Allocate(256, 256);
        rig.Memory.Write<uint>(before, [Untouched]);
        rig.Memory.Write<uint>(after, [Untouched]);
        rig.Memory.Write<uint>(record + 16, [Descriptors.Lo(before)]);
        Assert.Equal(Descriptors.Hi(before), Descriptors.Hi(after));

        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(Program(throughBuffer)), 1, 1, 1,
            [Descriptors.Lo(record), Descriptors.Hi(record), Descriptors.Lo(after), Descriptors.Hi(after)]);
        var pm4 = new ScenePm4();
        state.Emit(pm4).DispatchDirect(1, 1, 1, 0x8001u);
        pm4.Event(ScenePm4.EventCsPartialFlush);
        rig.Submit(pm4);

        Assert.Equal((Untouched, 123u, Descriptors.Lo(after)),
            (rig.Read<uint>(before, 1)[0], rig.Read<uint>(after, 1)[0], rig.Read<uint>(record + 16, 1)[0]));
    }
}
