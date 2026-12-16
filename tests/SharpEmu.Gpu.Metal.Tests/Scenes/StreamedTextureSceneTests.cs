// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A streamed texture whose finest level is not mapped (upstream's resident-levels textures: ImageRequestBuilders.Texture
/// FirstLevel, GuestImageTexels.HoldsMappedTexels, MetalImageCache.ResidentLevels.cs ResidentFloor). The guest streams a
/// texture's pages in one by one and keeps its T# pointing at the whole chain, so while level 0 is not mapped the texture
/// samples the levels that are, reads nothing of the unmapped pages, and picks level 0 up once they are mapped.
/// The chain is a linear RGBA8 surface as addrlib lays it out: the smallest level first, level 0 last.
/// </summary>
public sealed class StreamedTextureSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Rgba8 = 56;
    private const uint Side = 64;
    private const uint Levels = 7;
    private const ulong PageBytes = 0x1000;

    private static readonly uint[] LevelColours =
    [
        0xFF0000FF, 0xFF00FF00, 0xFFFF0000, 0xFF00FFFF, 0xFFFF00FF, 0xFFFFFF00, 0xFFFFFFFF,
    ];

    // image_sample_l of the T# in s[0:7] with the S# in s[8:11] at the interpolated (u, v), lod s12 (TextureSceneTests).
    private static readonly uint[] SampleL =
    [
        0xBEFC0310,                // s_mov_b32 m0, s16
        0xC8080000,                // v_interp_p1_f32_e32 v2, v0, attr0.x
        0xC8090001,                // v_interp_p2_f32_e32 v2, v1, attr0.x
        0xC80C0100,                // v_interp_p1_f32_e32 v3, v0, attr0.y
        0xC80D0101,                // v_interp_p2_f32_e32 v3, v1, attr0.y
        0x7E08020C,                // v_mov_b32_e32 v4, s12
        0xF0900F08, 0x00400802,    // image_sample_l v[8:11], v[2:4], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x0B0A0908,    // exp mrt0 v8, v9, v10, v11 done vm
        0xBF810000,                // s_endpgm
    ];

    private static SceneVertex[] Quad()
    {
        static SceneVertex V(float x, float y, float u, float v) => SceneVertex.At(x, y, 0.5f, u, v, 0, 1);
        return [V(-1, -1, 0, 1), V(1, -1, 1, 1), V(-1, 1, 0, 0), V(-1, 1, 0, 0), V(1, -1, 1, 1), V(1, 1, 1, 0)];
    }

    /// <summary>Offsets of each level in the chain and the chain's size.</summary>
    private static (ulong[] Offsets, ulong Total) Layout()
    {
        var offsets = new ulong[Levels];
        ulong total = 0;
        for (var level = (int)Levels - 1; level >= 0; level--)
        {
            offsets[level] = total;
            var dim = Math.Max(Side >> level, 1);
            total += (ulong)((dim + 63) / 64 * 64) * dim * 4;
        }

        return (offsets, total);
    }

    private static byte[] ChainBytes(uint[] colours)
    {
        var (offsets, total) = Layout();
        var bytes = new byte[total];
        for (var level = 0; level < Levels; level++)
        {
            var dim = Math.Max(Side >> level, 1);
            var pitch = (dim + 63) / 64 * 64;
            for (var y = 0; y < dim; y++)
            {
                for (var x = 0; x < dim; x++)
                {
                    BitConverter.TryWriteBytes(bytes.AsSpan((int)(offsets[level] + ((ulong)((y * pitch) + x) * 4))), colours[level]);
                }
            }
        }

        return bytes;
    }

    private static uint[] MipTexture(ulong address, uint baseLevel) =>
        Descriptors.Texture(address, Rgba8, Side, Side, baseLevel: baseLevel, lastLevel: Levels - 1, maxMip: Levels - 1);

    private static float[] Sample(SceneRig rig, uint[] texture, float lod)
    {
        var target = rig.ColorTarget(8, 8, 16, 0xFF);
        var state = new SceneState(8, 8).ColorTarget(0, target, 8, 8, format: 14, numberType: 7);
        uint[] userData = [.. texture, .. Descriptors.Sampler(mipFilter: 1), SceneState.F(lod), 0, 0, 0];
        rig.Submit(rig.DrawMesh(new ScenePm4(), state, Quad(), SampleL, userData));
        var image = MemoryMarshal.Cast<byte, float>(rig.ReadImage(target, 8, 8, 16)).ToArray();
        // One colour over the whole target: the image is a solid texel of one level.
        for (var pixel = 1; pixel < 64; pixel++)
        {
            for (var channel = 0; channel < 4; channel++)
                Assert.Equal(image[channel], image[(pixel * 4) + channel]);
        }

        return image[..4];
    }

    private static void AssertColour(uint abgr, float[] actual, string what)
    {
        float[] expected = [(abgr & 0xFF) / 255f, ((abgr >> 8) & 0xFF) / 255f, ((abgr >> 16) & 0xFF) / 255f, ((abgr >> 24) & 0xFF) / 255f];
        for (var channel = 0; channel < 4; channel++)
        {
            Assert.True(MathF.Abs(actual[channel] - expected[channel]) <= 0.5f / 255f,
                $"{what}: got ({string.Join(", ", actual)}) expected ({string.Join(", ", expected)})");
        }
    }

    /// <summary>
    /// Level 0's pages are unmapped: a T# whose view starts at level 1 samples levels 1.. from the resident prefix and never
    /// asks for the unmapped pages (no fatal, the cache counts a resident-levels request and a floor). The pages are then
    /// mapped with new bytes; a T# whose view starts at level 0 reads them, and the view that starts at level 1 still reads level 1.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATextureWhoseLevelZeroIsUnmappedSamplesItsResidentLevelsAndPicksLevelZeroUpOnceMapped(bool baseLevelAllocation)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        // The Metal backend turns resident-levels requests on when it is created (MetalGpuBackend.ConfigureSharedGpuCode); the
        // rig does not create it, so the scene does what the backend does, and puts it back as the budget tests do.
        // The memory policy's base-level cut holds a texture from its binding level whatever is mapped; with it off the
        // texture is floored at the binding level only while the chain is not mapped (ResidentFloor).
        var builders = SharpEmu.Libs.Gpu.Images.ImageRequestBuilders.PartialMipChains;
        var allocation = SharpEmu.Gpu.Metal.V2.MetalImageCache.BaseLevelAllocation;
        SharpEmu.Libs.Gpu.Images.ImageRequestBuilders.PartialMipChains = true;
        SharpEmu.Gpu.Metal.V2.MetalImageCache.BaseLevelAllocation = baseLevelAllocation;
        try
        {
            Scene(rig, baseLevelAllocation);
        }
        finally
        {
            SharpEmu.Gpu.Metal.V2.MetalImageCache.BaseLevelAllocation = allocation;
            SharpEmu.Libs.Gpu.Images.ImageRequestBuilders.PartialMipChains = builders;
        }
    }

    /// <summary>
    /// The same chain named by a T# in a bindless heap record (BindlessHeapSceneTests' waterfall program: the record is found
    /// through the table V# by a per-lane key and sampled at lod 0). With level 0's pages unmapped, a record whose view starts
    /// at level 1 samples level 1 with no fatal and the cache takes a resident-levels request; once the pages are mapped and
    /// level 0 is streamed in, a record rewritten to start at level 0 reads level 0.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AHeapRecordTextureWhoseLevelZeroIsUnmappedSamplesItsResidentLevelsAndPicksLevelZeroUpOnceMapped(bool baseLevelAllocation)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        Assert.True(rig.Host.SupportsBindlessHeap);
        var builders = SharpEmu.Libs.Gpu.Images.ImageRequestBuilders.PartialMipChains;
        var allocation = SharpEmu.Gpu.Metal.V2.MetalImageCache.BaseLevelAllocation;
        SharpEmu.Libs.Gpu.Images.ImageRequestBuilders.PartialMipChains = true;
        SharpEmu.Gpu.Metal.V2.MetalImageCache.BaseLevelAllocation = baseLevelAllocation;
        try
        {
            HeapScene(rig);
        }
        finally
        {
            SharpEmu.Gpu.Metal.V2.MetalImageCache.BaseLevelAllocation = allocation;
            SharpEmu.Libs.Gpu.Images.ImageRequestBuilders.PartialMipChains = builders;
        }
    }

    private static void HeapScene(SceneRig rig)
    {
        const int lanes = BindlessHeapSceneTests.Lanes;
        const int records = 4;
        var (offsets, total) = Layout();
        var chain = rig.Memory.Origin + 0x100000;
        var holeStart = (chain + offsets[0] + PageBytes - 1) & ~(PageBytes - 1);
        var holeEnd = (chain + total + PageBytes - 1) & ~(PageBytes - 1);
        rig.Memory.Write(chain, ChainBytes([0xFFDEADBE, .. LevelColours[1..]]));
        rig.UnmapRange(holeStart, holeEnd - holeStart);
        Assert.False(rig.Memory.CanRead(holeStart, 1));

        var block = rig.Memory.Allocate(0x100);
        var table = rig.Memory.Allocate(records * BindlessHeapSceneTests.RecordBytes);
        var output = rig.Memory.Allocate(BindlessHeapSceneTests.KeyOffset + (lanes * 4));
        void SetRecords(uint baseLevel)
        {
            for (var record = 0; record < records; record++)
            {
                var texture = Descriptors.Texture(chain, Rgba8, Side, Side, type: BindlessHeapSceneTests.Type2DArray, baseLevel: baseLevel,
                    lastLevel: Levels - 1, maxMip: Levels - 1);
                rig.WriteGuest(table + ((ulong)record * BindlessHeapSceneTests.RecordBytes), MemoryMarshal.AsBytes(texture.AsSpan()));
            }
        }

        SetRecords(baseLevel: 1);
        rig.Memory.Write<uint>(block + 0x10, [Descriptors.Lo(table), Descriptors.Hi(table) & 0xFFFF, records * BindlessHeapSceneTests.RecordBytes, 0x00038FAC]);
        rig.Memory.Write<uint>(block + 0x20,
            [Descriptors.Lo(output), Descriptors.Hi(output) & 0xFFFF, BindlessHeapSceneTests.KeyOffset + (lanes * 4), 0x00038FAC]);
        rig.Memory.Write<uint>(block + 0x30, Descriptors.Sampler(mipFilter: 1));
        var keys = Enumerable.Range(0, lanes).Select(lane => (uint)(lane % records) << 4).ToArray();

        // The first dispatch marks the records it reads, a later one reads their textures (BindlessHeapSceneTests).
        float[][] Pass()
        {
            float[][] result = [];
            for (var pass = 0; pass < 2; pass++)
            {
                rig.Memory.Write<uint>(output, new uint[lanes * 4]);
                rig.Memory.Write<uint>(output + BindlessHeapSceneTests.KeyOffset, keys);
                rig.Submit(rig.Dispatch(new ScenePm4(), BindlessHeapSceneTests.Program, [Descriptors.Lo(block), Descriptors.Hi(block)], 1,
                    threadsX: lanes));
                var words = rig.Read<float>(output, lanes * 4);
                result = Enumerable.Range(0, lanes).Select(lane => words.AsSpan(lane * 4, 4).ToArray()).ToArray();
            }

            return result;
        }

        var requests = rig.Host.ImageCache.ResidentLevelCounters.Requests;
        var unmapped = Pass();
        Assert.Empty(rig.Fatals);
        for (var lane = 0; lane < lanes; lane++)
            AssertColour(LevelColours[1], unmapped[lane], $"unmapped level 0: lane {lane}");
        Assert.True(rig.Host.ImageCache.ResidentLevelCounters.Requests > requests, "the cache did not take a resident-levels request");

        rig.MapRange(holeStart, holeEnd - holeStart);
        rig.WriteGuest(chain, ChainBytes(LevelColours));
        SetRecords(baseLevel: 0);
        var mapped = Pass();
        Assert.Empty(rig.Fatals);
        for (var lane = 0; lane < lanes; lane++)
            AssertColour(LevelColours[0], mapped[lane], $"mapped: lane {lane}");
    }

    private static void Scene(SceneRig rig, bool baseLevelAllocation)
    {
        var (offsets, total) = Layout();
        var chain = rig.Memory.Origin + 0x100000;
        // Level 0 is the chain's tail: the pages it owns wholly (from the first page boundary after its start) are unmapped, the
        // page it shares with level 1's last rows stays mapped.
        var holeStart = (chain + offsets[0] + PageBytes - 1) & ~(PageBytes - 1);
        var holeEnd = (chain + total + PageBytes - 1) & ~(PageBytes - 1);
        var stale = ChainBytes([0xFFDEADBE, .. LevelColours[1..]]);
        rig.Memory.Write(chain, stale);
        rig.UnmapRange(holeStart, holeEnd - holeStart);
        Assert.False(rig.Memory.CanRead(holeStart, 1));
        Assert.True(rig.Memory.CanRead(chain, holeStart - chain));

        var counters = rig.Host.ImageCache.ResidentLevelCounters;
        var requests = counters.Requests;
        var floors = counters.Floors;
        for (uint lod = 0; lod < Levels - 1; lod++)
        {
            AssertColour(LevelColours[1 + lod], Sample(rig, MipTexture(chain, baseLevel: 1), lod), $"unmapped level 0: view level {lod}");
        }

        Assert.Empty(rig.Fatals);
        Assert.True(rig.Host.ImageCache.ResidentLevelCounters.Requests > requests, "the cache did not take a resident-levels request");
        if (!baseLevelAllocation)
            Assert.True(rig.Host.ImageCache.ResidentLevelCounters.Floors > floors, "the cache did not floor the chain at the binding level");

        // The guest maps the pages and streams level 0 in.
        rig.MapRange(holeStart, holeEnd - holeStart);
        rig.WriteGuest(chain, ChainBytes(LevelColours));
        AssertColour(LevelColours[0], Sample(rig, MipTexture(chain, baseLevel: 0), 0), "mapped: level 0");
        AssertColour(LevelColours[1], Sample(rig, MipTexture(chain, baseLevel: 1), 0), "mapped: view from level 1");
        AssertColour(LevelColours[3], Sample(rig, MipTexture(chain, baseLevel: 0), 3), "mapped: level 3");
        Assert.Empty(rig.Fatals);
    }
}
