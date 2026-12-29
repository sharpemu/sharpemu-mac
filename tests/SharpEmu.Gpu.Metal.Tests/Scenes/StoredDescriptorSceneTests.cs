// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.ShaderCompiler.Resources;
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

    // A record that holds an offset into itself. s[0:1] the record; the dword at record + 16 becomes 128 and is loaded back, and the
    // V# 123 is stored through is the record's address plus that offset.
    private static readonly uint[] StoreThroughStoredOffset =
    [
        0xBE840300,                // s_mov_b32 s4, s0
        0x8805FF01, 0x00040000,    // s_or_b32 s5, s1, 0x40000
        0xBE8603C0,                // s_mov_b32 s6, 64
        0xBE8703FF, 0x00016204,    // s_mov_b32 s7, 0x16204
        0x7E0402FF, 0x00000080,    // v_mov_b32_e32 v2, 128
        0xE0700010, 0x80010200,    // buffer_store_dword v2, off, s[4:7], 0 offset:16
        0xBBFD0000,                // s_waitcnt_vscnt null, 0x0
        0xF4800000, 0x00000000,    // s_dcache_inv
        0xF4000200, 0xFA000010,    // s_load_dword s8, s[0:1], 0x10
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x80080008,                // s_add_u32 s8, s8, s0
        0x82090180,                // s_addc_u32 s9, 0, s1
        0x8809FF09, 0x00040000,    // s_or_b32 s9, s9, 0x40000
        0xBE8A0381,                // s_mov_b32 s10, 1
        0xBE8B03FF, 0x00016204,    // s_mov_b32 s11, 0x16204
        0x7E0602FF, 0x0000007B,    // v_mov_b32_e32 v3, 123
        0xE0700000, 0x80020300,    // buffer_store_dword v3, off, s[8:11], 0
        0xBF810000,                // s_endpgm
    ];

    // With the planner as the Metal backend sets it up (MetalGpuBackend.ConfigureSharedGpuCode), which the scene rig does not do,
    // and as it is by default.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStoreGoesThroughAnAddressMadeOfAStoredOffset(bool addressWordsAreMemory)
    {
        var configured = ResourceTracker.UnvalidatedAddressWordsAreMemory;
        ResourceTracker.UnvalidatedAddressWordsAreMemory = addressWordsAreMemory;
        try
        {
            StoreThroughAStoredOffset();
        }
        finally
        {
            ResourceTracker.UnvalidatedAddressWordsAreMemory = configured;
        }
    }

    private void StoreThroughAStoredOffset()
    {
        using var rig = CreateRig();
        if (rig is null) return;

        var record = rig.Memory.Allocate(256, 256);
        rig.Memory.Write<uint>(record, Enumerable.Repeat(Untouched, 64).ToArray());
        rig.Memory.Write<uint>(record + 16, [64u]);

        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(StoreThroughStoredOffset), 1, 1, 1, [Descriptors.Lo(record), Descriptors.Hi(record)]);
        var pm4 = new ScenePm4();
        state.Emit(pm4).DispatchDirect(1, 1, 1, 0x8001u);
        pm4.Event(ScenePm4.EventCsPartialFlush);
        rig.Submit(pm4);

        Assert.Empty(rig.Fatals);
        Assert.Equal((Untouched, 123u, 128u),
            (rig.Read<uint>(record + 64, 1)[0], rig.Read<uint>(record + 128, 1)[0], rig.Read<uint>(record + 16, 1)[0]));
    }

    // s[0:3] the record's V#, s[4:7] the result's, s8 a store offset, s9 the value stored. The record starts with a T#, which is
    // loaded behind the store; image_load reads texel (0, 0) through it.
    private static uint[] LoadImageDescriptorAfterStore(bool constantOffset) =>
    [
        0x7E040209,                // v_mov_b32_e32 v2, s9
        0xE0700000, constantOffset ? 0x80000200u : 0x08000200u, // buffer_store_dword v2, off, s[0:3], 0 or s8
        0xBBFD0000,                // s_waitcnt_vscnt null, 0x0
        0xF4800000, 0x00000000,    // s_dcache_inv
        0xF42C0300, 0xFA000000,    // s_buffer_load_dwordx8 s[12:19], s[0:3], 0x0
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x7E000280, 0x7E020280,    // v_mov_b32_e32 v0, 0; v_mov_b32_e32 v1, 0
        0xF0001108, 0x00030400,    // image_load v4, v[0:1], s[12:19] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xE0700000, 0x80010400,    // buffer_store_dword v4, off, s[4:7], 0
        0xBF810000,                // s_endpgm
    ];

    // The host binds images, so an image descriptor stays the host's behind a store: one that goes elsewhere through an offset
    // from user data, and one that writes the word the descriptor already had.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnImageDescriptorBehindAStoreIsStillBound(bool constantOffset)
    {
        using var rig = CreateRig();
        if (rig is null) return;

        const uint size = 64;
        var image = rig.LinearImage(size, size, 4, MemoryMarshal.AsBytes<uint>(Enumerable.Repeat(0x1234u, (int)(size * size)).ToArray()));
        var record = rig.Memory.Allocate(1024, 256);
        var result = rig.Memory.Allocate(256, 256);
        var texture = Descriptors.Texture(image, 20, size, size);
        rig.Memory.Write<uint>(record, texture);
        rig.Memory.Write<uint>(result, [Untouched]);

        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(LoadImageDescriptorAfterStore(constantOffset)), 1, 1, 1,
            [.. Descriptors.Buffer(record, 4, 256, 20), .. Descriptors.Buffer(result, 4, 16, 20), 0x100, constantOffset ? texture[0] : 7u]);
        var pm4 = new ScenePm4();
        state.Emit(pm4).DispatchDirect(1, 1, 1, 0x8001u);
        pm4.Event(ScenePm4.EventCsPartialFlush);
        rig.Submit(pm4);

        Assert.Equal(0x1234u, rig.Read<uint>(result, 1)[0]);
        Assert.Empty(rig.Fatals);
    }
}
