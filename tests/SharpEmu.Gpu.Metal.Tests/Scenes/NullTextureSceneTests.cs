// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A sampled binding whose T# names no memory is answered from a table by the shape of the binding
/// (MetalRenderHost.NullTextures.cs). Every draw renders a stripe of one target with the texture it samples: the stripes are
/// what full lookups (SHARPEMU_METAL_V2_NULL_TEXTURES=0) render, whatever was bound through the slot before.
/// </summary>
public sealed class NullTextureSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Rgba8 = 56;
    private const uint Size = 8;
    private const uint Width = 16;
    private const uint Red = 0xFF0000FF;

    // DIM of an image instruction.
    private const uint Dim2D = 1, Dim3D = 2, DimCube = 3, Dim2DArray = 5;

    // MRT0 = the T# s[0:7] sampled through S# s[8:11] at (PARAM0.xy, 0).
    private static uint[] Code(uint dim) =>
    [
        0xBEFC030C,                        // s_mov_b32 m0, s12
        0xC8080000,                        // v_interp_p1_f32_e32 v2, v0, attr0.x
        0xC8090001,                        // v_interp_p2_f32_e32 v2, v1, attr0.x
        0xC80C0100,                        // v_interp_p1_f32_e32 v3, v0, attr0.y
        0xC80D0101,                        // v_interp_p2_f32_e32 v3, v1, attr0.y
        0x7E080280,                        // v_mov_b32_e32 v4, 0
        0xF0800F00 | (dim << 3), 0x00400802, // image_sample v[8:11], v[2:4], s[0:7], s[8:11] dmask:0xf dim
        0xBF8C3F70,                        // s_waitcnt vmcnt(0)
        0xF800180F, 0x0B0A0908,            // exp mrt0 v8, v9, v10, v11 done vm
        0xBF810000,                        // s_endpgm
    ];

    // Not a DIM: the 2D image compared with zero (image_sample_c_lz) at PARAM0.xy.
    private const uint Compare2D = 0x100;

    private static readonly uint[] CompareCode =
    [
        0xBEFC030C,                        // s_mov_b32 m0, s12
        0x7E080280,                        // v_mov_b32_e32 v4, 0
        0xC8140000,                        // v_interp_p1_f32_e32 v5, v0, attr0.x
        0xC8150001,                        // v_interp_p2_f32_e32 v5, v1, attr0.x
        0xC8180100,                        // v_interp_p1_f32_e32 v6, v0, attr0.y
        0xC8190101,                        // v_interp_p2_f32_e32 v6, v1, attr0.y
        0xF0BC0108, 0x00400804,            // image_sample_c_lz v8, v[4:6], s[0:7], s[8:11] dmask:0x1 dim:SQ_RSRC_IMG_2D
        0xBF8C3F70,                        // s_waitcnt vmcnt(0)
        0xF800180F, 0x08080808,            // exp mrt0 v8, v8, v8, v8 done vm
        0xBF810000,                        // s_endpgm
    ];

    // The rig registers a program by its array, and draws of one program are what replays.
    private static readonly Dictionary<uint, uint[]> Programs = ((uint[])[Dim2D, Dim3D, DimCube, Dim2DArray]).ToDictionary(static dim => dim, Code)
        .Append(new(Compare2D, CompareCode)).ToDictionary();

    private readonly struct Mode : IDisposable
    {
        private readonly int _saved = LiveSwitches.NullTextures.Value;

        public Mode(int value) => LiveSwitches.NullTextures.SetNow(value);

        public void Dispose() => LiveSwitches.NullTextures.SetNow(_saved);
    }

    private sealed class Scene
    {
        private readonly SceneState _state;
        private readonly ulong _target;
        private readonly SceneVertex[] _quad =
        [
            SceneVertex.At(-1, -1, 0.5f, 0, 1, 0, 1), SceneVertex.At(1, -1, 0.5f, 1, 1, 0, 1),
            SceneVertex.At(-1, 1, 0.5f, 0, 0, 0, 1), SceneVertex.At(-1, 1, 0.5f, 0, 0, 0, 1),
            SceneVertex.At(1, -1, 0.5f, 1, 1, 0, 1), SceneVertex.At(1, 1, 0.5f, 1, 0, 0, 1),
        ];

        public Scene(SceneRig rig, bool replay = false)
        {
            Rig = rig;
            rig.Host.DrawReplayEnabled = replay;
            _target = rig.ColorTarget(Width, Width, 16, 0xFF);
            _state = new SceneState(Width, Width).ColorTarget(0, _target, Width, Width, format: 14, numberType: 7);
            var texels = new uint[Size * 64];
            Array.Fill(texels, Red);
            Solid = rig.Memory.Allocate(Size * 64 * 4, 0x10000);
            rig.Memory.Write(Solid, MemoryMarshal.AsBytes(texels.AsSpan()));
        }

        public SceneRig Rig { get; }

        public ulong Solid { get; }

        // One stripe two columns wide for each T#.
        public float[] Render(params (uint Dim, uint[] Words)[] stripes)
        {
            var pm4 = new ScenePm4();
            for (var index = 0; index < stripes.Length; index++)
            {
                _state.ScreenScissor(index * 2, 0, (index * 2) + 2, (int)Width);
                Rig.DrawMesh(pm4, _state, _quad, Programs[stripes[index].Dim], [.. stripes[index].Words, .. Descriptors.Sampler()]);
            }

            Rig.Submit(pm4);
            Assert.Empty(Rig.Fatals);
            var pixels = MemoryMarshal.Cast<byte, float>(Rig.ReadImage(_target, Width, Width, 16));
            return pixels.Slice((int)(Width * 4 * 8), stripes.Length * 8).ToArray();
        }

        public (uint, uint[]) Real => (Dim2D, Descriptors.Texture(Solid, Rgba8, Size, Size));
    }

    private static (uint, uint[]) Zeros(uint dim) => (dim, new uint[8]);

    // Words a game leaves around an address of zero.
    private static (uint, uint[]) NoMemory(uint dim, uint type) =>
        (dim, Descriptors.Texture(0, Rgba8, 64, 32, type: type, depthOrLastLayer: type is 13 or 10 ? 5u : 0, lastLevel: 2, dstSelect: 0x688));

    private static void AssertRed(ReadOnlySpan<float> pixels, int stripe) =>
        Assert.Equal([1f, 0f, 0f, 1f], pixels.Slice(stripe * 8, 4).ToArray());

    [Fact]
    public void NullTexturesOfEveryShapeRenderWhatFullLookupsDo()
    {
        var rendered = new List<float[]>();
        foreach (var mode in (int[])[0, 1, 2])
        {
            using var switched = new Mode(mode);
            using var rig = CreateRig();
            if (rig is null) return;
            var scene = new Scene(rig);
            float[] frames =
            [
                .. scene.Render(Zeros(Dim2D), scene.Real, Zeros(Dim2D), NoMemory(Dim2D, 9), scene.Real, NoMemory(Dim3D, 10), Zeros(Dim3D)),
                .. scene.Render(NoMemory(Dim2DArray, 13), Zeros(Dim2DArray), NoMemory(DimCube, 11), Zeros(DimCube), scene.Real, Zeros(Dim2D)),
            ];
            AssertRed(frames, 1);
            AssertRed(frames, 4);
            AssertRed(frames, 7 + 4);
            rendered.Add(frames);
            var counts = rig.Host.NullTextureCounts;
            Output.WriteLine($"mode {mode}: {counts} {string.Join(" ", frames)}");
            if (mode == 0)
            {
                Assert.Equal((0, 0, 0), counts);
                continue;
            }

            // Ten null bindings, of three shapes (a cube is known by its T#, so an empty one is an array): each is looked up once.
            Assert.Equal(3, counts.Makes);
            Assert.Equal(7, counts.Binds);
            Assert.Equal(mode == 2 ? 7 : 0, counts.Verified);
        }

        Assert.Equal(rendered[0], rendered[1]);
        Assert.Equal(rendered[0], rendered[2]);
    }

    // A shadow map that is not there: its shape is a compared one, so it never takes the entry of a plain 2D texture.
    [Fact]
    public void AnEmptyShadowMapRendersWhatAFullLookupDoes()
    {
        var rendered = new List<float[]>();
        foreach (var mode in (int[])[0, 1, 2])
        {
            using var switched = new Mode(mode);
            using var rig = CreateRig();
            if (rig is null) return;
            var scene = new Scene(rig);
            rendered.Add([.. scene.Render(Zeros(Dim2D), Zeros(Compare2D), Zeros(Compare2D), scene.Real, Zeros(Compare2D), Zeros(Dim2D))]);
            AssertRed(rendered[^1], 3);
            var counts = rig.Host.NullTextureCounts;
            Output.WriteLine($"mode {mode}: {counts} {rig.Host.NullTextureImages.Length} kept, {string.Join(" ", rendered[^1])}");
            Assert.True(mode == 0 ? counts.Binds == 0 : counts.Makes >= 2 && counts.Binds >= 3, $"{counts}");
            Assert.Equal(mode == 2 ? counts.Binds : 0, counts.Verified);
        }

        Assert.Equal(rendered[0], rendered[1]);
        Assert.Equal(rendered[0], rendered[2]);
    }

    // The one-texel image may be dropped like any other, and get another texture; the kept binding then goes with it.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ANullImageThatWentOrChangedIsLookedUpAgain(bool dropped)
    {
        using var switched = new Mode(1);
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig);
        var before = scene.Render(Zeros(Dim2D), Zeros(Dim2D));
        var image = Assert.Single(rig.Host.NullTextureImages);
        Assert.Equal((1, 1, 0), rig.Host.NullTextureCounts);

        if (dropped)
        {
            rig.Host.ImageCache.DropForTest(image);
        }
        else
        {
            rig.Host.ImageCache.GetImage(image).BumpBindingVersion();
        }

        Assert.Equal(before, scene.Render(Zeros(Dim2D), Zeros(Dim2D)));
        Assert.Equal((dropped ? 3 : 2, 2, 0), (rig.Host.NullTextureCounts.Binds, rig.Host.NullTextureCounts.Makes, 0));
        Assert.Equal(!dropped, Assert.Single(rig.Host.NullTextureImages) == image);
        Assert.Equal(before, scene.Render(Zeros(Dim2D), Zeros(Dim2D)));
        Assert.Equal(2, rig.Host.NullTextureCounts.Makes);
    }

    // The cache drops what no submission has used for long, and what is in use only once it is not: each submission that binds
    // the image from the table says so.
    [Fact]
    public void EachSubmissionNotesItsUseOfTheNullImage()
    {
        using var switched = new Mode(1);
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig);
        scene.Render(Zeros(Dim2D));
        var image = rig.Host.ImageCache.GetImage(Assert.Single(rig.Host.NullTextureImages));
        var first = image.LastUseSerial;
        scene.Render(Zeros(Dim2D));
        Assert.Equal(1, rig.Host.NullTextureCounts.Binds);
        Assert.True(image.LastUseSerial > first, $"the image is still last used by {first}");
    }

    // A T# that names memory and describes no texture binds the same image, but it is counted each time and never kept.
    [Fact]
    public void ARejectedTextureIsNotKept()
    {
        using var switched = new Mode(1);
        using var rig = CreateRig();
        if (rig is null) return;
        var scene = new Scene(rig);
        (uint, uint[]) rejected = (Dim2D, Descriptors.Texture(scene.Solid, Rgba8, 64, 64, baseLevel: 3, lastLevel: 1, maxMip: 6));
        scene.Render(rejected, rejected);
        var first = rig.Host.DirectTextureNullBindings;
        scene.Render(rejected, rejected);
        Assert.True(first > 0);
        Assert.Equal(2 * first, rig.Host.DirectTextureNullBindings);
        Assert.Equal((0, 0, 0), rig.Host.NullTextureCounts);
    }

    // A null slot no longer keeps a draw from being replayed, and a replay of one renders the same.
    [Fact]
    public void DrawsWithNullTexturesAreReplayed()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_DRAW_REPLAY") == "0") return;
        var rendered = new List<float[]>();
        foreach (var mode in (int[])[0, 1])
        {
            using var switched = new Mode(mode);
            using var rig = CreateRig();
            if (rig is null) return;
            var scene = new Scene(rig, replay: true);
            float[] frames =
            [
                .. scene.Render(scene.Real, Zeros(Dim2D), Zeros(Dim2D), Zeros(Dim2D), scene.Real),
                .. scene.Render(Zeros(Dim2D), Zeros(Dim2D), Zeros(Dim2D), scene.Real, Zeros(Dim2D)),
            ];
            AssertRed(frames, 0);
            AssertRed(frames, 4);
            AssertRed(frames, 5 + 3);
            rendered.Add(frames);
            var draws = rig.Host.ReplayCounts.Draws;
            var unstamped = rig.Host.ReplayCount(dispatch: false, "unstamped");
            Output.WriteLine($"mode {mode}: {draws} replays, {unstamped} unstamped, {rig.Host.NullTextureCounts}");
            Assert.True(mode != 0 || unstamped > 0, "without the table it is another reason that keeps the draws from being replayed");
            Assert.True(mode == 0 ? draws == 0 : draws > 0, $"{draws} draws were replayed");
        }

        Assert.Equal(rendered[0], rendered[1]);
    }
}
