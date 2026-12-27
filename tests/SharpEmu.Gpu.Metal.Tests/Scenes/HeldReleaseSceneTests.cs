// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A guest cache flush after every draw of a deferred decal chain (RenderRecorder.HeldReleases): each draw loads and stores one
/// image at its own pixel, so raster order groups order the chain and the render pass stays open. What meets the stored
/// bytes any other way still sees every store before it.
/// </summary>
public sealed class HeldReleaseSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const uint Format32UInt = 20;
    private const uint EndOfProgram = 0xBF810000;

    // v2, v3 = the fragment's pixel, then forty compares that narrow EXEC: more than the per-lane analysis follows, as
    // in the long material programs, so the fixed-register rule has to prove the address.
    private static uint[] PixelAddress() =>
    [
        0x7E040F00,                                         // v_cvt_u32_f32 v2, v0
        0x7E060F01,                                         // v_cvt_u32_f32 v3, v1
        .. Enumerable.Repeat<uint[]>(
        [
            0x7C080080,                                     // v_cmp_gt_f32 vcc, 0, v0
            0xBE94246A,                                     // s_and_saveexec_b64 s[20:21], vcc
            0xBEFE0414,                                     // s_mov_b64 exec, s[20:21]
        ], 40).SelectMany(static words => words),
    ];

    // image[pixel] = image[pixel] * 3 + s8: the result depends on the order of the draws.
    private static uint[] Decal() =>
    [
        .. PixelAddress(),
        0xF0001108, 0x00000402,                             // image_load v4, v[2:3], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0x340A0881,                                         // v_lshlrev_b32 v5, 1, v4
        0x4A080905,                                         // v_add_nc_u32 v4, v5, v4
        0x4A080808,                                         // v_add_nc_u32 v4, s8, v4
        0xF0201108, 0x00000402,                             // image_store v4, v[2:3], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0xF8001890, 0x00000000,                             // exp null off, off, off, off done vm
        EndOfProgram,
    ];

    // other[pixel] = image[63 - x, y]: another fragment's store.
    private static uint[] MirroredCopy() =>
    [
        .. PixelAddress(),
        0x4C0804BF,                                         // v_sub_nc_u32 v4, 63, v2
        0x7E0A0303,                                         // v_mov_b32 v5, v3
        0xF0001108, 0x00000604,                             // image_load v6, v[4:5], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0xF0201108, 0x00020602,                             // image_store v6, v[2:3], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0xF8001890, 0x00000000,                             // exp null off, off, off, off done vm
        EndOfProgram,
    ];

    private static readonly SceneVertex[] FullTarget =
    [
        SceneVertex.At(-1, -1, 0.5f, 0, 0, 0),
        SceneVertex.At(3, -1, 0.5f, 0, 0, 0),
        SceneVertex.At(-1, 3, 0.5f, 0, 0, 0),
    ];

    // No colour target; a depth target that is only tested, as the chain has it.
    private static SceneState TestOnlyState(ulong depth)
    {
        var state = new SceneState(Size, Size).DepthTarget(depth, Size, Size, zFormat: 3)
            .DepthControl(test: true, write: false, CompareFunc.GreaterEqual);
        state.Context[Cx.CbTargetMask] = 0;
        state.Context[Cx.CbShaderMask] = 0;
        state.Context[Cx.SpiShaderColFormat] = 0;
        // EXEC_ON_NOOP: the pixel program runs for its stores, though the draw writes no target.
        state.Context[Cx.DbShaderControl] = 0x10 | (1u << 10);
        // POS_X_FLOAT and POS_Y_FLOAT: v0 and v1.
        state.Context[Cx.SpiPsInputEna] = 0x300;
        state.Context[Cx.SpiPsInputAddr] = 0x300;
        return state;
    }

    // ACQUIRE_MEM over all memory, invalidating the vector and scalar caches and writing GL2 back.
    private static void Flush(ScenePm4 pm4) =>
        pm4.Packet(ScenePm4.OpAcquireMemory, 0, 0xFFFFFFFF, 0xFF, 0, 0, 10, (1u << 15) | (1u << 14) | (1u << 9) | (1u << 8) | (1u << 7));

    private static uint Expected(uint start, int draws)
    {
        for (var draw = 1u; draw <= draws; draw++)
        {
            start = unchecked((start * 3) + draw);
        }

        return start;
    }

    private static uint[] Start() => Enumerable.Range(0, (int)(Size * Size)).Select(static pixel => (uint)pixel).ToArray();

    private static void WithHeldReleases(bool held, Action run)
    {
        var initial = LiveSwitches.HoldOwnPixelReleases.Value;
        try
        {
            LiveSwitches.HoldOwnPixelReleases.SetNow(held ? 1 : 0);
            run();
        }
        finally
        {
            LiveSwitches.HoldOwnPixelReleases.SetNow(initial);
        }
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void AFlushedDecalChainAppliesEveryDrawInOrder(bool held, bool indirect) => WithHeldReleases(held, () =>
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const int draws = 48;
        var image = rig.LinearImage(Size, Size, 4, System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(Start()));
        var depth = rig.Memory.Allocate(0x20000, 0x10000);
        // An indirect draw also ends a pass whose stores might have written its arguments.
        var arguments = rig.Memory.Upload<uint>([(uint)FullTarget.Length, 1, 0, 0]);
        var pm4 = new ScenePm4();
        for (var draw = 1u; draw <= draws; draw++)
        {
            uint[] userData = [.. Descriptors.Texture(image, Format32UInt, Size, Size), draw];
            if (indirect)
            {
                rig.DrawMeshIndirect(pm4, TestOnlyState(depth), FullTarget, arguments, Decal(), userData);
            }
            else
            {
                rig.DrawMesh(pm4, TestOnlyState(depth), FullTarget, Decal(), userData);
            }

            Flush(pm4);
        }

        _ = RenderRecorderStatistics.TakeInPlaceReport();
        var before = ((IRenderHost)rig.Host).RenderPassSerial;
        var barriers = rig.Host.GlobalBarrierCounts.Recorded;
        rig.Submit(pm4);
        barriers = rig.Host.GlobalBarrierCounts.Recorded - barriers;
        var passes = ((IRenderHost)rig.Host).RenderPassSerial - before;
        Output.WriteLine($"passes={passes} barriers={barriers} {RenderRecorderStatistics.TakeInPlaceReport()}");
        var pixels = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(rig.ReadImage(image, Size, Size)).ToArray();

        for (var pixel = 0; pixel < pixels.Length; pixel++)
        {
            Assert.Equal(Expected((uint)pixel, draws), pixels[pixel]);
        }

        // Off, every flush ends the pass; held, the chain shares one (the serial moves at a pass's begin and may at its end).
        Assert.True(held ? passes <= 4 : passes >= draws, $"passes={passes} held={held}");
        if (held && MetalV2Diagnostics.ElideGlobalBarriers)
        {
            // A held release records no barrier in the pass either.
            Assert.Equal(0, barriers);
        }
    });

    // No flush between the draws: only the rule for indirect records (SHARPEMU_ARGUMENTS_BESIDE_IMAGE_STORES) ends a pass.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void IndirectDrawsWhoseRecordsLieBesideTheStoredImageShareAPass(bool compared) => WithHeldReleases(false, () =>
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const int draws = 24;
        var image = rig.LinearImage(Size, Size, 4, System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(Start()));
        var depth = rig.Memory.Allocate(0x20000, 0x10000);
        var arguments = rig.Memory.Upload<uint>([(uint)FullTarget.Length, 1, 0, 0]);
        var pm4 = new ScenePm4();
        for (var draw = 1u; draw <= draws; draw++)
        {
            rig.DrawMeshIndirect(pm4, TestOnlyState(depth), FullTarget, arguments, Decal(), [.. Descriptors.Texture(image, Format32UInt, Size, Size), draw]);
        }

        var initial = LiveSwitches.ArgumentsBesideImageStores.Value;
        long passes;
        try
        {
            LiveSwitches.ArgumentsBesideImageStores.SetNow(compared ? 1 : 0);
            var before = ((IRenderHost)rig.Host).RenderPassSerial;
            rig.Submit(pm4);
            passes = ((IRenderHost)rig.Host).RenderPassSerial - before;
        }
        finally
        {
            LiveSwitches.ArgumentsBesideImageStores.SetNow(initial);
        }

        Output.WriteLine($"passes={passes}");
        var pixels = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(rig.ReadImage(image, Size, Size)).ToArray();
        for (var pixel = 0; pixel < pixels.Length; pixel++)
        {
            Assert.Equal(Expected((uint)pixel, draws), pixels[pixel]);
        }

        Assert.True(compared ? passes <= 4 : passes >= draws, $"passes={passes} compared={compared}");
    });

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADrawThatReadsOtherPixelsOfAHeldChainSeesItsStores(bool held) => WithHeldReleases(held, () =>
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const int draws = 24;
        var image = rig.LinearImage(Size, Size, 4, System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(Start()));
        var other = rig.LinearImage(Size, Size, 4, new byte[Size * Size * 4]);
        var depth = rig.Memory.Allocate(0x20000, 0x10000);
        var pm4 = new ScenePm4();
        var source = Descriptors.Texture(image, Format32UInt, Size, Size);
        for (var draw = 1u; draw <= draws; draw++)
        {
            rig.DrawMesh(pm4, TestOnlyState(depth), FullTarget, Decal(), [.. source, draw]);
            Flush(pm4);
        }

        rig.DrawMesh(pm4, TestOnlyState(depth), FullTarget, MirroredCopy(),
            [.. source, .. Descriptors.Texture(other, Format32UInt, Size, Size)]);
        Flush(pm4);
        // A store behind the copy must not reach the copy's loads.
        rig.DrawMesh(pm4, TestOnlyState(depth), FullTarget, Decal(), [.. source, draws + 1]);
        Flush(pm4);
        rig.Submit(pm4);

        var pixels = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(rig.ReadImage(image, Size, Size)).ToArray();
        var copied = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(rig.ReadImage(other, Size, Size)).ToArray();
        for (var y = 0u; y < Size; y++)
        {
            for (var x = 0u; x < Size; x++)
            {
                Assert.Equal(Expected((y * Size) + x, draws + 1), pixels[(y * Size) + x]);
                Assert.Equal(Expected((y * Size) + (Size - 1 - x), draws), copied[(y * Size) + x]);
            }
        }
    });
}
