// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The copies around a mixed-sample pass made in tile memory (MetalRenderHost.MixedSampleTiles) leave the picture the copies in
/// passes of their own leave: over random texels, triangles whose edges cover one sample of a pixel, blending,
/// clears, several passes over the same targets, and beside a two-sample object id target.
/// </summary>
public sealed class MixedSampleTilesSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 128;
    private const uint Unorm = 0, Snorm = 1, Uint = 4, Srgb = 6, Float = 7;
    private const uint RenderTargetTile = 27;

    private readonly record struct Target(uint Format, uint NumberType, uint Bytes);

    // Red, green, blue and alpha of PARAM0 to MRT0 up to MRT(targets - 1).
    private static uint[] Colours(int targets)
    {
        List<uint> code =
        [
            0xBEFC0300,                // s_mov_b32 m0, s0
            0xC8080000, 0xC8090001,    // v_interp v2, attr0.x
            0xC80C0100, 0xC80D0101,    // v_interp v3, attr0.y
            0xC8100200, 0xC8110201,    // v_interp v4, attr0.z
            0xC8140300, 0xC8150301,    // v_interp v5, attr0.w
        ];
        for (var target = 0; target < targets; target++)
        {
            code.Add(0xF800000F | ((uint)target << 4) | (target == targets - 1 ? 0x1800u : 0u));
            code.Add(0x05040302);
        }

        code.Add(0xBF810000);
        return [.. code];
    }

    private static List<SceneVertex> Triangles(Random random, int count, float size)
    {
        var vertices = new List<SceneVertex>(count * 3);
        float Next(float scale) => ((float)random.NextDouble() - 0.5f) * scale;
        for (var triangle = 0; triangle < count; triangle++)
        {
            float x = Next(2f), y = Next(2f), z = (float)random.NextDouble();
            for (var corner = 0; corner < 3; corner++)
            {
                vertices.Add(SceneVertex.At(x + Next(size), y + Next(size), z, (float)random.NextDouble(), (float)random.NextDouble(),
                    (float)random.NextDouble(), (float)random.NextDouble()));
            }
        }

        return vertices;
    }

    private (byte[][] Images, long Tiled, byte[][] Before) Draw(
        bool tiles, Target[] targets, uint samplesLog2, bool ids, bool blend, bool depth, int count, bool cut = false, uint overRasterize = 0)
    {
        using var rig = CreateRig()!;
        rig.Host.MixedColorTemporaries = true;
        rig.Host.MixedColorInTiles = tiles;
        var random = new Random(11);
        var before = targets.Select(target =>
        {
            var texels = new byte[Size * Size * target.Bytes];
            random.NextBytes(texels);
            return texels;
        }).ToArray();
        var colors = targets.Select((target, slot) => rig.LinearImage(Size, Size, target.Bytes, before[slot])).ToArray();
        var elsewhere = rig.ColorTarget(Size, Size);
        var idTarget = rig.Memory.Allocate(0x100000, 0x10000);
        var depthTarget = rig.Memory.Allocate(0x200000, 0x10000);
        var program = Colours(targets.Length);
        SceneState Pass(CompareFunc compare, uint id)
        {
            var state = new SceneState(Size, Size);
            var formats = 0u;
            var mask = 0u;
            for (var slot = 0u; slot < targets.Length; slot++)
            {
                state.ColorTarget(slot, colors[slot], Size, Size, targets[slot].Format, targets[slot].NumberType);
                mask |= 0xFu << (int)(4 * slot);
                formats |= (targets[slot].NumberType == Uint ? 7u : 9u) << (int)(4 * slot);
                // Source alpha over the target, colour and alpha.
                state.Context[Cx.CbBlend0Control + slot] = blend ? 0x4000_0504u | (4u << 16) | (5u << 24) : 0u;
            }

            state.Context[Cx.CbShaderMask] = mask;
            state.Context[Cx.SpiShaderColFormat] = formats;
            if (ids)
            {
                state.ColorTarget(7, idTarget, Size, Size, 4, Uint, RenderTargetTile, samplesLog2: samplesLog2);
                mask |= 0xF000_0000;
                state.Context[Cx.VgtDrawPayloadCntl] = 1;
                state.Context[Cx.PaClObjPrimIdCntl] = 0;
                state.Uconfig[Uc.VgtObjectId] = id;
            }

            state.Context[Cx.CbTargetMask] = mask;
            if (depth)
            {
                state.DepthTarget(depthTarget, Size, Size, zFormat: 3).DepthControl(true, true, compare);
                state.Context[Cx.DbZInfo] |= samplesLog2 << 2;
            }

            state.Context[Cx.PaScAaConfig] = samplesLog2 | (samplesLog2 << 4);
            state.Context[Cx.DbEqaa] = overRasterize << 24;
            return state;
        }

        for (var pass = 0; pass < 3; pass++)
        {
            var pm4 = new ScenePm4();
            // The first pass leaves most of the target alone.
            rig.DrawMesh(pm4, Pass(CompareFunc.Always, 0x100), Triangles(random, pass == 0 ? 6 : 40, 0.7f), program);
            if (cut)
            {
                rig.DrawMesh(pm4, new SceneState(Size, Size).ColorTarget(0, elsewhere, Size, Size), Triangles(new Random(1), 1, 0.1f));
            }

            rig.DrawMesh(pm4, Pass(CompareFunc.LessEqual, 0x200), Triangles(random, count, 0.05f), program);
            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
        }

        var tiled = rig.Host.TakeMixedTiledAttachments();
        var images = colors.Select((address, slot) => rig.ReadImage(address, Size, Size, targets[slot].Bytes)).ToList();
        if (ids)
        {
            images.Add(MemoryMarshal.AsBytes(MixedSampleSceneTests.ReadSamplePairs(rig, idTarget, Size).AsSpan()).ToArray());
        }

        return ([.. images], tiled, before);
    }

    // Bit for bit, but a NaN may be another NaN: a texel that goes through a shader comes back as a quiet one.
    private static bool Same(ReadOnlySpan<byte> copy, ReadOnlySpan<byte> tile, Target target)
    {
        if (copy.SequenceEqual(tile)) return true;
        if (target.NumberType != Float) return false;
        for (var at = 0; at < copy.Length; at += target.Format == 4 ? 4 : 2)
        {
            if (target.Format == 6)
            {
                var (a, b) = (BitConverter.ToUInt32(copy), BitConverter.ToUInt32(tile));
                return Packed(a, b, 0, 6) && Packed(a, b, 11, 6) && Packed(a, b, 22, 5);
            }

            var same = target.Format == 4
                ? BitConverter.ToUInt32(copy[at..]) == BitConverter.ToUInt32(tile[at..]) ||
                    (float.IsNaN(BitConverter.ToSingle(copy[at..])) && float.IsNaN(BitConverter.ToSingle(tile[at..])))
                : BitConverter.ToUInt16(copy[at..]) == BitConverter.ToUInt16(tile[at..]) ||
                    (Half.IsNaN(BitConverter.ToHalf(copy[at..])) && Half.IsNaN(BitConverter.ToHalf(tile[at..])));
            if (!same) return false;
        }

        return true;

        // An unsigned small float: five bits of exponent over the mantissa's.
        static bool Packed(uint a, uint b, int at, int mantissa)
        {
            var (x, y) = ((a >> at) & ((32u << mantissa) - 1), (b >> at) & ((32u << mantissa) - 1));
            return x == y || (x >> mantissa == 31 && y >> mantissa == 31 && (x & ((1u << mantissa) - 1)) != 0 && (y & ((1u << mantissa) - 1)) != 0);
        }
    }

    private void Compare(Target[] targets, int tiled, uint samplesLog2, bool ids, bool blend, bool depth = true, int count = 400, bool cut = false)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        // Colour takes the coverage of sample 0, of the first two samples, of all.
        for (var overRasterize = 0u; overRasterize <= samplesLog2; overRasterize++)
        {
            Compare(targets, tiled, samplesLog2, ids, blend, depth, count, cut, overRasterize);
        }
    }

    private void Compare(Target[] targets, int tiled, uint samplesLog2, bool ids, bool blend, bool depth, int count, bool cut, uint overRasterize)
    {
        var (copies, none, before) = Draw(tiles: false, targets, samplesLog2, ids, blend, depth, count, cut, overRasterize);
        var (tiles, attachments, _) = Draw(tiles: true, targets, samplesLog2, ids, blend, depth, count, cut, overRasterize);
        Assert.Equal(0, none);
        Assert.Equal(tiled == 0, attachments == 0);
        Assert.Equal(0, tiled == 0 ? 0 : attachments % tiled);
        for (var image = 0; image < copies.Length; image++)
        {
            var bytes = image < targets.Length ? (int)targets[image].Bytes : 4;
            var differ = Enumerable.Range(0, copies[image].Length / bytes)
                .Where(texel => !Same(copies[image].AsSpan(texel * bytes, bytes), tiles[image].AsSpan(texel * bytes, bytes),
                    image < targets.Length ? targets[image] : default)).ToArray();
            Assert.True(differ.Length == 0, $"target {image}, samples {1u << (int)samplesLog2}, of which {1u << (int)overRasterize} count, blend {blend}: " +
                $"{differ.Length} of {copies[image].Length / bytes} texels differ, first " +
                string.Join(", ", differ.Take(6).Select(texel => $"({texel % Size},{texel / Size}) " +
                    (image < targets.Length ? $"held {Convert.ToHexString(before[image].AsSpan(texel * bytes, bytes))}, " : "") +
                    $"{Convert.ToHexString(copies[image].AsSpan(texel * bytes, bytes))} -> {Convert.ToHexString(tiles[image].AsSpan(texel * bytes, bytes))}")));
        }
    }

    [Theory]
    [InlineData(1u, Unorm, 1u, 1)]       // R8
    [InlineData(3u, Unorm, 2u, 1)]       // RG8
    [InlineData(10u, Unorm, 4u, 1)]      // RGBA8
    [InlineData(10u, Srgb, 4u, 1)]
    [InlineData(9u, Unorm, 4u, 1)]       // RGB10A2
    [InlineData(2u, Float, 2u, 1)]       // R16F
    [InlineData(5u, Float, 4u, 1)]       // RG16F
    [InlineData(12u, Float, 8u, 1)]      // RGBA16F
    [InlineData(6u, Float, 4u, 1)]       // R11G11B10F
    [InlineData(12u, Unorm, 8u, 1)]      // RGBA16, R32F and R32UI have no resolve
    [InlineData(4u, Float, 4u, 1)]
    [InlineData(4u, Uint, 4u, 1)]
    [InlineData(10u, Snorm, 4u, 0)]      // two encodings of -1
    public void EveryFormatKeepsItsPicture(uint format, uint numberType, uint bytes, int tiled)
    {
        foreach (var samplesLog2 in (uint[])[1, 2])
        {
            Compare([new Target(format, numberType, bytes)], tiled, samplesLog2, ids: false, blend: false);
            if (numberType != Uint)
            {
                Compare([new Target(format, numberType, bytes)], tiled, samplesLog2, ids: false, blend: true);
            }
        }
    }

    // Ghost of Tsushima's checkerboard G-buffer: four colour targets of one sample, depth and the object id at two.
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    public void AGBufferBesideATwoSampleIdTargetKeepsItsPicture(bool blend, bool depth) =>
        Compare([new Target(10, Unorm, 4), new Target(12, Unorm, 8), new Target(10, Unorm, 4), new Target(3, Unorm, 2)], 4,
            samplesLog2: 1, ids: true, blend, depth, count: 3000);

    // Another target between two draws ends the pass; the draws after it start from what the first part left. The one-sample
    // colour carries one value a texel over, so where the parts cover different samples of an edge the picture is not that
    // of one pass, with the copies as with the tiles. The ids keep both samples and do not notice the cut.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void APassCutInTheMiddleGoesOnFromWhatItLeft(bool blend)
    {
        Target[] targets = [new Target(10, Unorm, 4), new Target(12, Unorm, 8), new Target(12, Float, 8), new Target(3, Unorm, 2)];
        Compare(targets, 4, samplesLog2: 1, ids: true, blend, count: 3000, cut: true);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return;
        var (whole, wholePasses, _) = Draw(tiles: true, targets, 1, ids: true, blend, depth: true, count: 3000);
        var (parts, partPasses, _) = Draw(tiles: true, targets, 1, ids: true, blend, depth: true, count: 3000, cut: true);
        Assert.Equal(whole[^1], parts[^1]);
        Assert.Equal(2 * wholePasses, partPasses);
    }

    // A pass the executor opens and closes without a draw: no texel goes through tile memory, and the targets keep what they
    // held, or take their clear.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void APassWithoutADrawCopiesNothing(bool clears)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Device test: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
            return;
        }

        const uint Width = 64;
        const byte Ones = 0xFF;
        using var rig = new MetalPassRig(MetalNative.MTLCreateSystemDefaultDevice(), 0x40000);
        var host = rig.Host;
        host.MixedColorTemporaries = true;
        host.MixedColorInTiles = true;
        MetalPassRig.Target[] targets =
        [
            rig.MakeTarget(MetalPassRig.GuestBase, GpuFormat.R8G8B8A8Unorm, Width, Width),
            rig.MakeTarget(MetalPassRig.GuestBase + 0x10000, GpuFormat.R16G16B16A16Sfloat, Width, Width),
        ];
        var one = BitConverter.SingleToUInt32Bits(1f);
        var state = new RenderingState
        {
            Width = Width, Height = Width, Layers = 1, Samples = 2, ColorAttachmentCount = 2, SubstitutedColorSamples = 1,
        };
        for (var index = 0; index < targets.Length; index++)
        {
            var target = targets[index].State;
            state.ColorAttachments[index] = new RenderingAttachment(((IRenderHost)host).AcquireColorAttachment(in target).View,
                targets[index].Format, one, one, one, one, clears, false, false, false, false);
        }

        host.BeginRendering(in state);
        host.EndRendering();
        Assert.Equal(0, host.TakeMixedTiledAttachments());
        Assert.Equal(1, host.TakeMixedColorPasses());
        var normalized = rig.Read(targets[0].Address, targets[0].Bytes);
        var floats = MemoryMarshal.Cast<byte, Half>(rig.Read(targets[1].Address, targets[1].Bytes)).ToArray();
        Assert.All(normalized, value => Assert.Equal(clears ? Ones : MetalPassRig.GuestPattern, value));
        Assert.All(floats, value => Assert.Equal(clears ? Half.One : BitConverter.UInt16BitsToHalf(0x1111), value));
    }

    // As many targets as a pass takes, of the widest format, at the most samples an M4 has: 56 bytes a sample of the 128 that
    // Apple's feature set tables allow an implicit imageblock on every Mac, 224 a pixel.
    [Theory]
    [InlineData(1u)]
    [InlineData(2u)]
    public void SevenWideTargetsAndTheIdFitTileMemory(uint samplesLog2) =>
        Compare([.. Enumerable.Repeat(new Target(12, Float, 8), 7)], 7, samplesLog2, ids: samplesLog2 == 1, blend: false);
}
