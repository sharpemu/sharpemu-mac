// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.Libs.Gpu.Images;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Guest 1D images run through MetalRenderHost and its image cache with translated programs. The translator declares a
/// 1D image as a texture2d (a 1D array as a texture2d_array) addressed at row 0, and the cache holds it as a 2D texture
/// of height 1 and serves the 1D view as a 2D view of it, so the bound texture has the type the shader declares, with
/// its mip levels; and a row the T# and the shader disagree about (1D or 2D of height 1) is one image either way.
/// </summary>
public sealed class OneDimensionalImageSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Width = 64;
    private const uint Format32Uint = 20;
    private const uint BufferFormat = 20;
    private const uint Type1D = 8;
    private const uint Type2D = 9;
    private const uint Type1DArray = 12;

    private static uint Texel(uint level, uint layer, uint x) => 0xD0000000u | (level << 16) | (layer << 8) | x;

    // image_load_mip v4 at (x, [layer = v1,] level) of s[0:7] (1D, or 1D array); stored at dword (v1 << 6 | x) of
    // s[8:11]. A 1D program puts the level in v1, so its dword is (level << 6 | x).
    private static uint[] LoadMip(bool array, uint level) =>
    [
        (array ? 0x7E040280u : 0x7E020280u) | level, // v_mov_b32_e32 v2 (1D: v1), level
        array ? 0xF0041120 : 0xF0041100, 0x00000400, // image_load_mip v4, v[0:2] (1D: v[0:1]), s[0:7] dmask:0x1 dim:1D(_ARRAY) unorm
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0x340A0286,                // v_lshlrev_b32_e32 v5, 6, v1
        0x380A0105,                // v_or_b32_e32 v5, v5, v0
        0x340A0A82,                // v_lshlrev_b32_e32 v5, 2, v5
        0xE0701000, 0x80020405,    // buffer_store_dword v4, v5, s[8:11], 0 offen
        0xBF810000,                // s_endpgm
    ];

    // v4 = seed | x; image_store v4, v[0:1] (v1 = 0), s[0:7] dmask:0x1 dim:1D or 2D unorm.
    private static uint[] Store(bool oneDimensional, uint seed) =>
    [
        0x380800FF, seed,          // v_or_b32_e32 v4, seed, v0
        oneDimensional ? 0xF0201100 : 0xF0201108, 0x00000400, // image_store v4, v[0:1], s[0:7] dmask:0x1 dim:1D/2D unorm
        0xBF810000,                // s_endpgm
    ];

    // image_load v4 at (x, 0) of s[0:7] (1D or 2D); stored at dword x of s[8:11].
    private static uint[] Load(bool oneDimensional) =>
    [
        0x7E020280,                // v_mov_b32_e32 v1, 0
        oneDimensional ? 0xF0001100 : 0xF0001108, 0x00000400, // image_load v4, v[0:1], s[0:7] dmask:0x1 dim:1D/2D unorm
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0x340A0082,                // v_lshlrev_b32_e32 v5, 2, v0
        0xE0701000, 0x80020405,    // buffer_store_dword v4, v5, s[8:11], 0 offen
        0xBF810000,                // s_endpgm
    ];

    /// <summary>
    /// A three-level 1D texture: each level read with an explicit LOD gives that level's texels, which a native 1D
    /// texture (no mip levels) or a 1D texture bound where the shader declares a texture2d could not.
    /// </summary>
    [Fact]
    public void AOneDimensionalTextureReadsEveryLevel()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint levels = 3;
        var image = UploadChain(rig, levels, 1);
        var texture = Descriptors.Texture(image, Format32Uint, Width, 1, type: Type1D, lastLevel: levels - 1);
        var loaded = Fill(rig, Width * levels, 0xDEADBEEF);
        var pm4 = new ScenePm4();
        for (var level = 0u; level < levels; level++)
        {
            Dispatch(rig, pm4, LoadMip(array: false, level), Width, 1, [.. texture, .. Descriptors.Buffer(loaded, 4, Width * levels, BufferFormat)]);
            CsFlush(pm4);
        }

        rig.Submit(pm4);
        var words = rig.Read<uint>(loaded, (int)(Width * levels));
        for (var level = 0u; level < levels; level++)
        for (var x = 0u; x < Width >> (int)level; x++)
        {
            var read = words[(level << 6) | x];
            Assert.True(Texel(level, 0, x) == read, $"level {level} x {x}: 0x{read:X8} vs 0x{Texel(level, 0, x):X8}");
        }

        Assert.Equal(string.Empty, ReleaseCauses(rig));
    }

    /// <summary>A two-layer, two-level 1D array: every layer of every level reads its own texels.</summary>
    [Fact]
    public void AOneDimensionalArrayReadsEveryLayerAndLevel()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const uint levels = 2;
        const uint layers = 2;
        var image = UploadChain(rig, levels, layers);
        var texture = Descriptors.Texture(image, Format32Uint, Width, 1, type: Type1DArray, lastLevel: levels - 1,
            depthOrLastLayer: layers - 1);
        var outputs = new ulong[levels];
        var pm4 = new ScenePm4();
        for (var level = 0u; level < levels; level++)
        {
            outputs[level] = Fill(rig, Width * layers, 0xDEADBEEF);
            Dispatch(rig, pm4, LoadMip(array: true, level), Width, layers,
                [.. texture, .. Descriptors.Buffer(outputs[level], 4, Width * layers, BufferFormat)]);
            CsFlush(pm4);
        }

        rig.Submit(pm4);
        for (var level = 0u; level < levels; level++)
        {
            var words = rig.Read<uint>(outputs[level], (int)(Width * layers));
            for (var layer = 0u; layer < layers; layer++)
            for (var x = 0u; x < Width >> (int)level; x++)
            {
                var read = words[(layer << 6) | x];
                Assert.True(Texel(level, layer, x) == read,
                    $"level {level} layer {layer} x {x}: 0x{read:X8} vs 0x{Texel(level, layer, x):X8}");
            }
        }

        Assert.Equal(string.Empty, ReleaseCauses(rig));
    }

    /// <summary>
    /// One row, described by the T# as 1D or as 2D of height 1, written by the GPU through a 2D view and read through a
    /// 1D view, then written through a 1D view and read through a 2D view: each read sees the write before it, guest
    /// memory gets the last one, and the image is never released for its view's type.
    /// </summary>
    [Theory]
    [InlineData(Type1D)]
    [InlineData(Type2D)]
    public void ARowWrittenThroughOneDimensionIsReadThroughTheOther(uint descriptorType)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var image = rig.Memory.Allocate(SceneDraws.LinearPitchBytes(Width, 4), 0x10000);
        rig.Memory.Write(image, new byte[SceneDraws.LinearPitchBytes(Width, 4)]);
        var texture = Descriptors.Texture(image, Format32Uint, Width, 1, type: descriptorType);
        var throughOneDimension = Fill(rig, Width, 0xDEADBEEF);
        var throughTwoDimensions = Fill(rig, Width, 0xDEADBEEF);
        var pm4 = new ScenePm4();
        Dispatch(rig, pm4, Store(oneDimensional: false, 0xA1000000), Width, 1, texture);
        CsFlush(pm4);
        Dispatch(rig, pm4, Load(oneDimensional: true), Width, 1, [.. texture, .. Descriptors.Buffer(throughOneDimension, 4, Width, BufferFormat)]);
        CsFlush(pm4);
        Dispatch(rig, pm4, Store(oneDimensional: true, 0xB2000000), Width, 1, texture);
        CsFlush(pm4);
        Dispatch(rig, pm4, Load(oneDimensional: false), Width, 1, [.. texture, .. Descriptors.Buffer(throughTwoDimensions, 4, Width, BufferFormat)]);
        CsFlush(pm4);
        rig.Submit(pm4);

        var first = rig.Read<uint>(throughOneDimension, (int)Width);
        var second = rig.Read<uint>(throughTwoDimensions, (int)Width);
        var memory = rig.ReadImage<uint>(image, Width, 1);
        for (var x = 0u; x < Width; x++)
        {
            Assert.True((0xA1000000u | x) == first[x], $"1D read of the 2D write, x {x}: 0x{first[x]:X8}");
            Assert.True((0xB2000000u | x) == second[x], $"2D read of the 1D write, x {x}: 0x{second[x]:X8}");
            Assert.True((0xB2000000u | x) == memory[x], $"guest memory, x {x}: 0x{memory[x]:X8}");
        }

        Assert.Equal(string.Empty, ReleaseCauses(rig));
    }

    // A linear R32Uint 1D chain of `levels` levels and `layers` layers, laid out as the console lays it out (TileGeometry,
    // which the transfer follows): each layer is a whole chain, level by level at the chain's offsets.
    private static ulong UploadChain(SceneRig rig, uint levels, uint layers)
    {
        var spans = new TileLevelSpan[TiledSurfaceLayout.MaxLevels];
        Assert.True(TileGeometry.TryGetTextureSize(GuestPixelFormat.Bits32UInt, Width, 1, levels, GuestTileMode.Linear, out var chain, spans, null));
        var bytes = new byte[(ulong)chain.Size * layers];
        for (var layer = 0u; layer < layers; layer++)
        for (var level = 0u; level < levels; level++)
        {
            var span = spans[level];
            var offset = ((ulong)chain.Size * layer) + (span.SourceSize != 0 ? span.SourceOffset : span.Offset);
            for (var x = 0u; x < Math.Max(Width >> (int)level, 1); x++)
            {
                BitConverter.TryWriteBytes(bytes.AsSpan((int)(offset + (x * 4))), Texel(level, layer, x));
            }
        }

        var address = rig.Memory.Allocate((ulong)bytes.Length, 0x10000);
        rig.Memory.Write(address, bytes);
        return address;
    }

    private static string ReleaseCauses(SceneRig rig)
    {
        var causes = new StringBuilder();
        rig.Host.ImageCache.AppendReleaseCauses(causes);
        return causes.ToString();
    }

    private static void Dispatch(SceneRig rig, ScenePm4 pm4, uint[] program, uint threadsX, uint threadsY, uint[] userData)
    {
        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(program), threadsX, threadsY, 1, userData, true, threadIdComponents: 1);
        state.Emit(pm4).DispatchDirect(1, 1, 1);
    }

    private static ulong Fill(SceneRig rig, uint dwords, uint value)
    {
        var address = rig.Memory.Allocate(dwords * 4ul, 256);
        rig.Memory.Write<uint>(address, Enumerable.Repeat(value, (int)dwords).ToArray());
        return address;
    }

    private static ScenePm4 CsFlush(ScenePm4 pm4) => pm4.Event(ScenePm4.EventCsPartialFlush);
}
