// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Unreal's clear of a shadow map: a compute shader that stores one value in every texel of the map through its
/// single-channel colour format (MetalImageCache.ImageFills). Taken as a clear of the depth texture, which the next depth
/// pass performs as its load action, it has to leave what the shader stores: every scene runs both ways, over the same
/// commands, and is compared with the values worked out here.
/// </summary>
public sealed class ImageFillSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint N = 64;
    private const uint Groups = N / 8;

    // The game's words: T# s0-7, the V# of four floats s8-11, group ids s12-14, eight by eight threads.
    private static readonly uint[] ClearProgram =
    [
        0xD7460004, 0x0401060C,    // v_lshl_add_u32 v4, s12, 3, v0
        0xF4280404, 0xFA000000,    // s_buffer_load_dwordx4 s[16:19], s[8:11], 0
        0xD7460005, 0x0405060D,    // v_lshl_add_u32 v5, s13, 3, v1
        0x7E0C020E,                // v_mov_b32 v6, s14
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x7E000210, 0x7E020211, 0x7E040212, 0x7E060213, // v_mov_b32 v0..v3, s16..s19
        0xF0200F28, 0x00000004,    // image_store v[0:3], v[4:6], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY
        0xBF810000,                // s_endpgm
    ];

    private const uint ConstantWords = 4;

    // s4 in the word of each thread: V# s0-3.
    private static readonly uint[] StoreWordProgram =
    [
        0x7E040204,                // v_mov_b32 v2, s4
        0xE0702000, 0x80000200,    // buffer_store_dword v2, v0, s[0:3], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    private sealed class Scene(SceneRig rig, bool d16, uint layers = 1, ulong map = 0)
    {
        // A layer of either format is one 64 KiB block.
        public const uint LayerBytes = 0x10000;

        public SceneRig Rig { get; } = rig;
        public ulong Map { get; } = map != 0 ? map : rig.Memory.Allocate(layers * LayerBytes, 0x10000);
        public ScenePm4 Pm4 { get; } = new();

        private uint MapFormat => d16 ? 7u : 22u;

        public Scene Clear(float value, uint groupsX = Groups, uint? clearedLayers = null, uint dstSelect = Descriptors.IdentitySelect)
        {
            return ClearFrom(Rig.Memory.Upload<float>([value, 0.125f, 0.25f, 1f]), groupsX, clearedLayers, dstSelect);
        }

        // The value from guest memory at this address.
        public Scene ClearFrom(ulong constants, uint groupsX = Groups, uint? clearedLayers = null, uint dstSelect = Descriptors.IdentitySelect)
        {
            uint[] userData =
            [
                .. Descriptors.Texture(Map, MapFormat, N, N, type: 13, tileMode: 24, depthOrLastLayer: layers - 1,
                    dstSelect: dstSelect),
                .. Descriptors.Buffer(constants, 16, 1),
            ];
            Rig.Dispatch(Pm4, ClearProgram, userData, groupsX, Groups, clearedLayers ?? layers, threadsX: 8, threadsY: 8, groupIdY: true, groupIdZ: true,
                threadIdComponents: 1);
            // Two clears with no flush between them may run side by side, on the console as here.
            Pm4.Event(ScenePm4.EventCsPartialFlush);
            return this;
        }

        // A dispatch that stores this value in the four words of a clear's constants.
        public Scene StoreConstants(ulong constants, float value)
        {
            uint[] userData = [.. Descriptors.Buffer(constants, 4, ConstantWords, format: 20), SceneState.F(value)];
            Rig.Dispatch(Pm4, StoreWordProgram, userData, 1, threadsX: ConstantWords);
            Pm4.Event(ScenePm4.EventCsPartialFlush);
            return this;
        }

        // A quad over the left part of the map, where it is nearer than what is there.
        public Scene Cast(float z, float left = -1f, float right = 0f) => Cast(CastState(), z, left, right);

        public Scene Cast(SceneState state, float z, float left = -1f, float right = 0f)
        {
            Rig.DrawMesh(Pm4, state, SceneDraws.Quad(z, 1, 1, 1, left: left, right: right));
            return this;
        }

        public SceneState CastState()
        {
            var state = new SceneState(N, N).ColorTarget(0, Rig.ColorTarget(N, N), N, N)
                .DepthTarget(Map, N, N, zFormat: d16 ? 1u : 3u).DepthControl(test: true, write: true, CompareFunc.Less);
            state.Context[Cx.DbDepthView] = (layers - 1) << 13;
            return state;
        }

        // The map's texels, as a draw samples them; attached, with the map bound as its own (read-only) depth target too.
        public ulong Sample(bool attached = false)
        {
            var target = Rig.ColorTarget(N, N);
            var state = new SceneState(N, N).ColorTarget(0, target, N, N, format: 4, numberType: 7);
            if (attached)
            {
                state.DepthTarget(Map, N, N, zFormat: d16 ? 1u : 3u).DepthControl(test: true, write: false, CompareFunc.Always);
            }

            SampleInto(state);
            return target;
        }

        // The same with the map attached, after a draw into the targets that does not sample it: into both of two colour
        // targets when the sampling draw writes only the first, or into just the one.
        public ulong SampleAfterAnotherDraw(bool second)
        {
            var target = Rig.ColorTarget(N, N);
            var other = second ? Rig.ColorTarget(N, N) : 0;
            SceneState Attached(bool both)
            {
                var state = new SceneState(N, N).ColorTarget(0, target, N, N, format: 4, numberType: 7)
                    .DepthTarget(Map, N, N, zFormat: d16 ? 1u : 3u).DepthControl(test: true, write: false, CompareFunc.Always);
                return both ? state.ColorTarget(1, other, N, N) : state;
            }

            Rig.DrawMesh(Pm4, Attached(second), SceneDraws.Quad(0.5f, 1, 1, 1));
            SampleInto(Attached(false));
            return target;
        }

        private void SampleInto(SceneState state)
        {
            uint[] userData = [.. Descriptors.Texture(Map, MapFormat, N, N, tileMode: 24), .. Descriptors.Sampler()];
            Rig.DrawMesh(Pm4, state, SceneDraws.TexturedQuad(), ScenePrograms.SampledTexture, userData);
        }
    }

    private sealed record Outcome(float[][] Images, long Fills, long Twins, long FoldedDepth, long TargetChanges, string Counters);

    private static long Counter(string counters, string name)
    {
        var start = counters.IndexOf($" {name}=", StringComparison.Ordinal) + name.Length + 2;
        var end = counters.IndexOf(' ', start);
        return long.Parse(counters.AsSpan(start, end - start), CultureInfo.InvariantCulture);
    }

    // The scene recorded and run, its targets read back.
    private Outcome? Run(bool fills, bool d16, Func<Scene, ulong[]> record)
    {
        using var rig = CreateRig();
        if (rig is null) return null;
        rig.Host.ImageCache.ImageFillsEnabled = fills;
        _ = rig.Host.TakeKernelFillCounters();
        _ = rig.Host.TakeFoldedDepthClears();
        _ = rig.Host.TakePassBreakdown();
        var scene = new Scene(rig, d16);
        var targets = record(scene);
        rig.Submit(scene.Pm4);
        var images = targets.Select(target => rig.ReadImage<float>(target, N, N)).ToArray();
        Assert.Empty(rig.Fatals);
        var counters = rig.Host.TakeKernelFillCounters();
        Output.WriteLine($"fills={fills} d16={d16}:{counters}");
        return new Outcome(images, Counter(counters, "image_fills"), Counter(counters, "image_fill_twins"),
            rig.Host.TakeFoldedDepthClears(), rig.Host.TakePassBreakdown().Target, counters);
    }

    // Both ways, checked against the value each texel has to hold.
    private (Outcome Cleared, Outcome Stored)? RunBoth(bool d16, Func<Scene, ulong[]> record, params Func<uint, uint, float>[] expected)
    {
        if (Run(fills: true, d16, record) is not { } cleared || Run(fills: false, d16, record) is not { } stored)
        {
            return null;
        }

        foreach (var (outcome, name) in new[] { (stored, "as written"), (cleared, "as a clear") })
        {
            Assert.Equal(expected.Length, outcome.Images.Length);
            for (var image = 0; image < expected.Length; image++)
            {
                for (var y = 0u; y < N; y++)
                {
                    for (var x = 0u; x < N; x++)
                    {
                        var actual = outcome.Images[image][(y * N) + x];
                        Assert.True(expected[image](x, y) == actual, $"{name}, image {image}, texel {x},{y}: expected {expected[image](x, y)}, read {actual}");
                    }
                }
            }
        }

        Assert.Equal(0, stored.Fills);
        return (cleared, stored);
    }

    private static float Stored(float z, bool d16) => d16 ? MathF.Round(z * 65535f) / 65535f : z;

    private static Func<uint, uint, float> Halves(float left, float right) => (x, _) => x < N / 2 ? left : right;

    // Two frames of a shadow map. The first clear comes before the map was ever a depth target, so the shader runs and
    // makes a colour texture of its own; the second is the depth pass's load action, and that texture is dropped.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheClearOfAShadowMapIsTheNextDepthPassesLoadAction(bool d16)
    {
        var outcome = RunBoth(d16,
            static scene =>
            {
                scene.Clear(1f).Cast(0.5f);
                var first = scene.Sample();
                scene.Clear(0f).Clear(1f).Cast(0.25f);
                return [first, scene.Sample()];
            },
            Halves(Stored(0.5f, d16), 1f), Halves(Stored(0.25f, d16), 1f));
        if (outcome is not { } both) return;
        Assert.Equal(2, both.Cleared.Fills);
        Assert.Equal(1, both.Cleared.Twins);
        // Of two clears before one pass, the older is overwritten where it lies.
        Assert.Equal(2, both.Cleared.FoldedDepth);
        Assert.Equal(0, both.Stored.FoldedDepth);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AClearNoPassFollowsIsWhatTheMapIsSampledAs(bool d16)
    {
        var outcome = RunBoth(d16,
            static scene =>
            {
                scene.Clear(1f).Cast(0.5f).Clear(0f);
                return [scene.Sample()];
            },
            static (_, _) => 0f);
        if (outcome is not { } both) return;
        Assert.Equal(1, both.Cleared.Fills);
        Assert.Equal(0, both.Cleared.FoldedDepth);
    }

    // A shader reads the map's memory, which a load action has not cleared yet while its pass is open.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADrawThatSamplesTheMapItIsAttachedToReadsTheClear(bool d16)
    {
        var outcome = RunBoth(d16,
            static scene =>
            {
                scene.Clear(1f).Cast(0.5f).Clear(0f);
                return [scene.Sample(attached: true)];
            },
            static (_, _) => 0f);
        if (outcome is not { } both) return;
        Assert.Equal(1, both.Cleared.Fills);
        Assert.Equal(0, both.Cleared.FoldedDepth);
    }

    // The clear is the load action of the pass the first draw opens. The second could be drawn in it, but samples the map,
    // whose memory the pass has not written yet: Metal leaves what it would read undefined (an M4 returns the clear), so
    // it begins a pass of its own.
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void ALaterDrawOfThePassThatSamplesTheMapReadsTheClear(bool d16, bool second)
    {
        var outcome = RunBoth(d16,
            scene =>
            {
                scene.Clear(1f).Cast(0.5f);
                // Read, so that the pass before the clear leaves its depth in the map's memory.
                var before = scene.Sample();
                scene.Clear(0f);
                return [before, scene.SampleAfterAnotherDraw(second)];
            },
            Halves(Stored(0.5f, d16), 1f), static (_, _) => 0f);
        if (outcome is not { } both) return;
        Assert.Equal(1, both.Cleared.Fills);
        Assert.Equal(1, both.Cleared.FoldedDepth);
        Assert.Equal(1, both.Cleared.TargetChanges);
    }

    // The descriptor says which of the four components the map's one channel takes (the first select that names X), and
    // that it holds zero when none does.
    [Theory]
    [InlineData(true, 0x800u, 1f)]
    [InlineData(false, 0x800u, 1f)]
    [InlineData(true, 0x000u, 0f)]
    [InlineData(false, 0x000u, 0f)]
    [InlineData(false, 0x820u, 0.125f)]
    public void TheClearIsTheComponentTheDescriptorPutsInTheMap(bool d16, uint dstSelect, float expected)
    {
        var outcome = RunBoth(d16,
            scene =>
            {
                scene.Clear(1f).Cast(0.5f).Clear(0.75f, dstSelect: dstSelect);
                return [scene.Sample()];
            },
            (_, _) => expected);
        if (outcome is not { } both) return;
        Assert.Equal(1, both.Cleared.Fills);
    }

    // The map's HTILE was cleared and no depth pass has loaded that clear yet. A sample of the depth texture would make it,
    // over what the shader stores later, so the shader keeps the map's colour texture.
    [Fact]
    public void AClearOfAMapWhoseHtileClearStillWaitsRunsAsWritten()
    {
        float[]? Read(bool fills)
        {
            using var rig = CreateRig();
            if (rig is null) return null;
            rig.Host.ImageCache.ImageFillsEnabled = fills;
            var size = SharpEmu.Libs.Gpu.Images.HtileAddressing.SliceSize(N, N);
            var htile = rig.Memory.Allocate(size, 0x8000);
            var drawn = new Scene(rig, d16: false);
            var state = drawn.CastState();
            state.Context[Cx.DbZInfo] |= 1u << 29;
            state.Context[Cx.DbHtileDataBase] = (uint)(htile >> 8);
            state.Context[0x01E] = (uint)(htile >> 40);
            state.Context[Cx.DbDepthClear] = SceneState.F(0.875f);
            drawn.Clear(1f).Cast(state, 0.5f);
            rig.Submit(drawn.Pm4);
            rig.Host.NoteMaskedHtileDepthClear(htile, size, 0.875f);
            _ = rig.Host.TakeKernelFillCounters();
            var after = new Scene(rig, d16: false, map: drawn.Map);
            var target = after.Clear(0f).Sample();
            rig.Submit(after.Pm4);
            Assert.Empty(rig.Fatals);
            var counters = rig.Host.TakeKernelFillCounters();
            Assert.Equal(0, Counter(counters, "image_fills"));
            if (fills)
            {
                Assert.Contains("image:htile-pending=1", counters, StringComparison.Ordinal);
            }

            return rig.ReadImage<float>(target, N, N);
        }

        if (Read(fills: false) is not { } stored || Read(fills: true) is not { } cleared) return;
        Assert.All(stored, static value => Assert.Equal(0f, value));
        Assert.Equal(stored, cleared);
    }

    // The second draw has the targets of the first and could be drawn in its pass, where the clear would never land.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AClearBetweenTwoDrawsIntoTheSameTargetsLandsBetweenThem(bool d16)
    {
        var outcome = RunBoth(d16,
            static scene =>
            {
                var state = scene.CastState();
                scene.Clear(1f).Cast(state, 0.25f).Clear(1f).Cast(state, 0.5f, left: 0f, right: 1f);
                return [scene.Sample()];
            },
            Halves(1f, Stored(0.5f, d16)));
        if (outcome is not { } both) return;
        Assert.Equal(1, both.Cleared.Fills);
        Assert.Equal(1, both.Cleared.FoldedDepth);
    }

    // The guest's own bytes, once the clear is written back; of a map of two layers, every layer the shader stores in.
    [Theory]
    [InlineData(true, 1u, 1u)]
    [InlineData(false, 1u, 1u)]
    [InlineData(true, 2u, 2u)]
    [InlineData(false, 2u, 2u)]
    [InlineData(true, 2u, 1u)]
    public void TheGuestReadsTheClearedMap(bool d16, uint layers, uint clearedLayers)
    {
        byte[]? Bytes(bool fills)
        {
            using var rig = CreateRig();
            if (rig is null) return null;
            rig.Host.ImageCache.ImageFillsEnabled = fills;
            var scene = new Scene(rig, d16, layers);
            scene.Clear(1f).Cast(0.5f).Clear(1f, clearedLayers: clearedLayers);
            rig.Submit(scene.Pm4);
            var bytes = rig.Read(scene.Map, (int)(layers * Scene.LayerBytes));
            Assert.Empty(rig.Fatals);
            Assert.Equal(fills && clearedLayers == layers ? 1 : 0, Counter(rig.Host.TakeKernelFillCounters(), "image_fills"));
            return bytes;
        }

        if (Bytes(fills: true) is not { } cleared || Bytes(fills: false) is not { } stored) return;
        Assert.Equal(stored, cleared);
        Assert.Contains(cleared, static value => value != 0);
    }

    // The value is one the GPU has only just been told to write (Unreal hands an exposure from a buffer to a texture so). To
    // read it now would be to wait for the GPU in the middle of the frame, so the shader runs; the next frame, when the
    // value is in memory, it is a clear again. Neither way of running waits, the shortcut switched off included.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AValueTheGpuHasYetToWriteIsNotWaitedFor(bool fills)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.ImageCache.ImageFillsEnabled = fills;
        var constants = rig.Memory.Upload<float>([0.75f, 0.75f, 0.75f, 0.75f]);
        var scene = new Scene(rig, d16: false);
        scene.Clear(1f).Cast(0.5f);
        rig.Submit(scene.Pm4);
        _ = rig.Host.TakeKernelFillCounters();

        var written = new Scene(rig, d16: false, map: scene.Map);
        var target = written.StoreConstants(constants, 0.25f).ClearFrom(constants).Sample();
        var waits = rig.Host.HostGpuWaits;
        rig.Enqueue(written.Pm4.ToArray());
        rig.RecordPending();
        Assert.Equal(waits, rig.Host.HostGpuWaits);
        rig.Drain();
        var counters = rig.Host.TakeKernelFillCounters();
        Output.WriteLine(counters);
        Assert.Equal(0, Counter(counters, "image_fills"));
        Assert.All(rig.ReadImage<float>(target, N, N), static value => Assert.Equal(0.25f, value));

        var landed = new Scene(rig, d16: false, map: scene.Map);
        target = landed.Cast(0.125f).ClearFrom(constants).Sample();
        rig.Submit(landed.Pm4);
        Assert.Equal(fills ? 1 : 0, Counter(rig.Host.TakeKernelFillCounters(), "image_fills"));
        Assert.All(rig.ReadImage<float>(target, N, N), static value => Assert.Equal(0.25f, value));
        Assert.Empty(rig.Fatals);
    }

    // What the shader stores is not a clear of the whole map: it runs, and the result is the same.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AStoreThatIsNoClearOfTheWholeMapRunsAsWritten(bool d16)
    {
        var outcome = RunBoth(d16,
            static scene =>
            {
                scene.Clear(1f).Cast(0.5f, right: 1f).Clear(0f, groupsX: Groups / 2);
                return [scene.Sample()];
            },
            Halves(0f, Stored(0.5f, d16)));
        if (outcome is not { } both) return;
        Assert.Equal(0, both.Cleared.Fills);
        Assert.Contains("image:region=1", both.Cleared.Counters, StringComparison.Ordinal);
    }

    // A depth the format rounds is left to the store, which rounds it.
    [Fact]
    public void AValueTheMapCannotHoldExactlyRunsAsWritten()
    {
        const float third = 1f / 3f;
        const float between = 0.3001f;
        Assert.Equal(third, Stored(third, d16: true));
        Assert.NotEqual(between, Stored(between, d16: true));
        var outcome = RunBoth(d16: true,
            static scene =>
            {
                scene.Clear(1f).Cast(0.5f).Clear(between);
                return [scene.Sample()];
            },
            static (_, _) => Stored(between, d16: true));
        if (outcome is not { } both) return;
        Assert.Equal(0, both.Cleared.Fills);
        Assert.Contains("image:value=1", both.Cleared.Counters, StringComparison.Ordinal);
    }

    // A map a second shader keeps storing through its colour format gets a colour texture again after every clear. The
    // clears stop dropping it, and the map still reads as the newest writer left it.
    [Fact]
    public void AColourTextureThatKeepsComingBackIsKept()
    {
        const int frames = 7;
        var outcome = RunBoth(d16: true,
            static scene =>
            {
                var targets = new ulong[frames];
                scene.Clear(1f);
                for (var frame = 0; frame < frames; frame++)
                {
                    scene.Cast(0.5f).Clear(1f).Clear(0f, groupsX: Groups / 2);
                    targets[frame] = scene.Sample();
                    scene.Clear(1f);
                }

                return targets;
            },
            [.. Enumerable.Repeat(Halves(0f, 1f), frames)]);
        if (outcome is not { } both) return;
        Assert.Equal(frames * 2, both.Cleared.Fills);
        Assert.Equal(4, both.Cleared.Twins);
    }
}
