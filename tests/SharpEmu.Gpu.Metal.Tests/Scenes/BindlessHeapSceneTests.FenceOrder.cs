// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The order of the encoders around a heap texture that some of them write (MetalRenderHost.HeapOrderedByFence): what a
/// dispatch stored is what a pass and a dispatch behind it read through the heap, and a store behind them is not, whether
/// each encoder is named the heap's textures or the encoder fence alone orders them.
/// <para>It checks the pictures, not that the fence is what orders them: with the fence taken away it passed as well (Apple
/// silicon, stores of some milliseconds), so a missing fence need not show here. MetalEncoderFenceTests fails without it.</para>
/// </summary>
public sealed partial class BindlessHeapSceneTests
{
    // image[x, y, layer] = the low byte left by s9 * s10 steps of v = v * 0x19660D + s8, in every channel. s[0:7]: the T#.
    // Two loops, because the translator ends a program whose loop takes too many steps at one entry (StepCap).
    private static readonly uint[] StoreTexelAfterALoop =
    [
        0x7E100208,                // v_mov_b32_e32 v8, s8
        0x7E1202FF, 0x0019660D,    // v_mov_b32_e32 v9, 0x19660D
        0xBE940309,                // s_mov_b32 s20, s9
        0xD5690008, 0x00021308,    // v_mul_lo_u32 v8, v8, v9
        0x4A101008,                // v_add_nc_u32_e32 v8, s8, v8
        0x80948114,                // s_sub_u32 s20, s20, 1
        0xBF078014,                // s_cmp_lg_u32 s20, 0
        0xBF85FFFA,                // s_cbranch_scc1 -6
        0x808A810A,                // s_sub_u32 s10, s10, 1
        0xBF07800A,                // s_cmp_lg_u32 s10, 0
        0xBF85FFF6,                // s_cbranch_scc1 -10
        0x7E082308,                // v_cvt_f32_ubyte0_e32 v4, v8
        0x100808FF, 0x3B808081,    // v_mul_f32_e32 v4, 1/255, v4
        0x7E0A0304,                // v_mov_b32_e32 v5, v4
        0x7E0C0304,                // v_mov_b32_e32 v6, v4
        0x7E0E0304,                // v_mov_b32_e32 v7, v4
        0xF0201F28, 0x00000400,    // image_store v[4:7], v[0:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY unorm
        0xBF810000,                // s_endpgm
    ];

    // Some milliseconds: long enough that an encoder which does not wait for the store is done before it.
    private const uint StepsPerLoop = 20_000;
    private const uint LongLoop = 50 * StepsPerLoop;

    private static float[] Stored(uint seed, uint steps)
    {
        var value = seed;
        for (var step = 0u; step < steps; step++)
        {
            value = unchecked(value * 0x19660D + seed);
        }

        return Enumerable.Repeat((value & 0xFF) / 255f, 4).ToArray();
    }

    // inMemory: the textures lie in guest memory (MetalLinearWindowView), which Metal does not track; private ones otherwise.
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void AHeapTextureIsReadAsTheEncodersBeforeLeftItNamedOrNot(bool fenced, bool inMemory)
    {
        var linearViews = MetalLinearWindowView.Enabled;
        MetalLinearWindowView.Enabled = inMemory;
        try
        {
            ReadAsTheEncodersBeforeLeftIt(fenced);
        }
        finally
        {
            MetalLinearWindowView.Enabled = linearViews;
        }
    }

    private void ReadAsTheEncodersBeforeLeftIt(bool fenced)
    {
        const uint size = 8;
        const int rounds = 8;
        const int stored = 1;
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.HeapFenceOrderedForTest = fenced;
        var heap = Build(rig, textures: 4, records: 4, tableRecords: 4);
        var keys = Enumerable.Range(0, Lanes).Select(lane => (stored + lane) % 4).ToArray();
        uint[] userData = [Descriptors.Lo(heap.Block), Descriptors.Hi(heap.Block)];
        ulong[] targets = [rig.ColorTarget(size, size, 16), rig.ColorTarget(size, size, 16)];
        ScenePm4 Store(ScenePm4 pm4, int texture, uint seed, uint steps) =>
            rig.Dispatch(pm4, StoreTexelAfterALoop, [.. Record(heap, texture), seed, Math.Min(steps, StepsPerLoop), Math.Max(steps / StepsPerLoop, 1)], 1, threadsX: 1, threadsZ: 2, threadIdComponents: 2);
        ScenePm4 Draw(ScenePm4 pm4, ulong target) => rig.DrawMesh(pm4,
            new SceneState(size, size).ColorTarget(0, target, size, size, format: 14, numberType: 7), SceneDraws.Quad(0.5f, 0, 0, 0), PixelProgram, userData);
        float[] Pixel(ulong target) => MemoryMarshal.Cast<byte, float>(rig.ReadImage(target, size, size, 16))[..4].ToArray();

        // Two dispatches that share nothing make the compute encoders concurrent, which is when the fence may stand alone.
        rig.Submit(Store(Store(new ScenePm4(), 2, 5, 1), 3, 6, 1));
        _ = Pass(rig, heap, keys);
        _ = Pass(rig, heap, keys);
        var (named, encoders) = (rig.Host.HeapTexturesNamed, rig.Host.HeapEncodersFenced);
        for (var round = 0u; round < rounds; round++)
        {
            var (seed, later) = (2 * round + 11, 2 * round + 12);
            // A slow store, a pass and a dispatch that read it; then another slow store, a pass behind it that still has to read
            // the first one's texel, and a quick store to that texel.
            var stream = Store(new ScenePm4(), stored, seed, LongLoop);
            Draw(stream, targets[0]);
            rig.Dispatch(stream, Program, userData, 1, threadsX: Lanes);
            Store(stream, 2, seed, LongLoop);
            Draw(stream, targets[1]);
            rig.Submit(Store(stream, stored, later, 1));
            var expected = Stored(seed, LongLoop);
            Assert.NotEqual(expected, Stored(later, 1));
            AssertTexel(Pixel(targets[0]), expected, $"round {round}: the pass behind the store");
            AssertTexel(rig.Read<float>(heap.Output, 4), expected, $"round {round}: the dispatch behind the pass");
            AssertTexel(Pixel(targets[1]), expected, $"round {round}: the pass ahead of the next store");
        }

        AssertPass(rig, heap, keys, key => key switch
        {
            stored => Stored(2 * (rounds - 1) + 12, 1),
            2 => Stored(2 * (rounds - 1) + 11, LongLoop),
            3 => Stored(6, 1),
            _ => Expected(key),
        }, "at the end");
        named = rig.Host.HeapTexturesNamed - named;
        encoders = rig.Host.HeapEncodersFenced - encoders;
        Output.WriteLine($"fenced={fenced}: textures named={named}, encoders without={encoders}");
        Assert.Equal(fenced, named == 0);
        Assert.Equal(fenced, encoders >= 3 * rounds);
        Assert.Empty(rig.Fatals);
    }

    // Nothing but the fence orders the encoders then: without it the heap's textures are named to each of them.
    [Fact]
    public void AHeapTextureIsNamedToTheEncodersWithoutTheirFence()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.HeapFenceOrderedForTest = true;
        var heap = HeldLowRecords(rig, oneCompare: true);
        var ordering = rig.Host.EncoderOrdering;
        rig.Host.EncoderOrdering = MetalRenderHost.EncoderOrderingMode.None;
        try
        {
            var (named, encoders) = (rig.Host.HeapTexturesNamed, rig.Host.HeapEncodersFenced);
            AssertPass(rig, heap, LowKeys, key => Expected(key), "without the fence");
            Assert.True(rig.Host.HeapTexturesNamed > named);
            Assert.Equal(encoders, rig.Host.HeapEncodersFenced);
        }
        finally
        {
            rig.Host.EncoderOrdering = ordering;
        }
    }
}
