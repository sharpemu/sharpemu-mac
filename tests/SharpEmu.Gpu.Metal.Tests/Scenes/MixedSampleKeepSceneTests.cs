// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The colour of a mixed-sample pass stays in its temporaries until something else needs the real texture
/// (MetalRenderHost.MixedSampleKeep): the picture, and what every kind of reader and writer in between sees and leaves, is
/// that of passes that write the real textures at their end.
/// </summary>
public sealed class MixedSampleKeepSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const uint Float = 7, Srgb = 6, Uint = 4;
    private static readonly (uint Format, uint NumberType, uint Bytes)[] Formats =
        [(10, 0, 4), (12, 0, 8), (12, Float, 8), (10, Srgb, 4), (9, 0, 4), (6, Float, 4)];

    // 8x8 threads: the texel (x, y) of the T# in s[0:7] to record y * 64 + x of the V# in s[8:11] (group ids in s12 and s13).
    private static readonly uint[] LoadTexels =
    [
        0x8F0E830C,                // s_lshl_b32 s14, s12, 3
        0x8F0F830D,                // s_lshl_b32 s15, s13, 3
        0x4A04000E,                // v_add_nc_u32_e32 v2, s14, v0
        0x4A06020F,                // v_add_nc_u32_e32 v3, s15, v1
        0x34100686,                // v_lshlrev_b32_e32 v8, 6, v3
        0x4A100508,                // v_add_nc_u32_e32 v8, v8, v2
        0xF0001F08, 0x00000A02,    // image_load v[10:13], v[2:3], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xE0782000, 0x80020A08,    // buffer_store_dwordx4 v[10:13], v8, s[8:11], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    private static uint[] Colours(int targets)
    {
        List<uint> code = [0xBEFC0300, 0xC8080000, 0xC8090001, 0xC80C0100, 0xC80D0101, 0xC8100200, 0xC8110201, 0xC8140300, 0xC8150301];
        for (var target = 0; target < targets; target++)
        {
            code.AddRange([0xF800000F | ((uint)target << 4) | (target == targets - 1 ? 0x1800u : 0u), 0x05040302]);
        }

        return [.. code, 0xBF810000];
    }

    private static List<SceneVertex> Triangles(Random random, int count, float z = -1f)
    {
        var vertices = new List<SceneVertex>(count * 3);
        float Next(float scale) => ((float)random.NextDouble() - 0.5f) * scale;
        for (var triangle = 0; triangle < count; triangle++)
        {
            float x = Next(2f), y = Next(2f), depth = z < 0 ? (float)random.NextDouble() : z;
            for (var corner = 0; corner < 3; corner++)
            {
                vertices.Add(SceneVertex.At(x + Next(0.7f), y + Next(0.7f), depth, (float)random.NextDouble(), (float)random.NextDouble(),
                    (float)random.NextDouble(), (float)random.NextDouble()));
            }
        }

        return vertices;
    }

    // DMA_DATA from memory to memory.
    private static void Copy(ScenePm4 pm4, ulong source, ulong destination, uint bytes) =>
        pm4.Packet(0x50, 0x6030_0000, (uint)source, (uint)(source >> 32), (uint)destination, (uint)(destination >> 32), bytes);

    private sealed class Scene
    {
        public readonly SceneRig Rig;
        public readonly Random Random = new(17);
        public readonly ulong[] Colors;
        public readonly ulong Depth;
        public readonly ulong Ids;
        public readonly ulong Elsewhere;
        public readonly List<byte[]> Seen = [];

        public Scene(SceneRig rig, bool keeps, MetalRenderHost.KeptColorCheck check)
        {
            Rig = rig;
            rig.Host.MixedColorTemporaries = true;
            rig.Host.AsynchronousGraphics = false;
            rig.Host.KeepsMixedColor = keeps;
            rig.Host.KeptColorChecks = check;
            Colors = [.. Formats.Select(format =>
            {
                var texels = new byte[Size * Size * format.Bytes];
                Random.NextBytes(texels.AsSpan());
                // No NaN and no infinity in the float targets: a blend's result would not say what it read.
                for (var at = 1; format.Format == 12 && format.NumberType == Float && at < texels.Length; at += 2) texels[at] &= 0x3B;
                if (format.Format == 6) MemoryMarshal.Cast<byte, uint>(texels.AsSpan()).Fill(0x3A0E_81C5);
                return rig.LinearImage(Size, Size, format.Bytes, texels);
            })];
            Depth = rig.Memory.Allocate(0x200000, 0x10000);
            Ids = rig.Memory.Allocate(0x100000, 0x10000);
            Elsewhere = rig.ColorTarget(Size, Size);
        }

        public SceneState State(int[] set, uint samplesLog2, bool blend, bool first = false)
        {
            var state = new SceneState(Size, Size).DepthTarget(Depth, Size, Size, zFormat: 3)
                .DepthControl(true, true, first ? CompareFunc.Always : CompareFunc.LessEqual);
            var (mask, formats) = (0u, 0u);
            for (var slot = 0u; slot < set.Length; slot++)
            {
                var format = Formats[set[slot]];
                state.ColorTarget(slot, Colors[set[slot]], Size, Size, format.Format, format.NumberType);
                mask |= 0xFu << (int)(4 * slot);
                formats |= 9u << (int)(4 * slot);
                state.Context[Cx.CbBlend0Control + slot] = blend ? 0x4000_0504u | (4u << 16) | (5u << 24) : 0u;
            }

            state.Context[Cx.CbTargetMask] = mask;
            state.Context[Cx.CbShaderMask] = mask;
            state.Context[Cx.SpiShaderColFormat] = formats;
            state.Context[Cx.DbZInfo] |= samplesLog2 << 2;
            state.Context[Cx.PaScAaConfig] = samplesLog2 | (samplesLog2 << 4);
            return state;
        }

        // A pass of one-sample colour over two-sample depth.
        public void Mixed(ScenePm4 pm4, int[] set, bool blend, int triangles, bool first = false) =>
            Rig.DrawMesh(pm4, State(set, 1, blend, first), Triangles(Random, triangles), Colours(set.Length));

        public void Cut(ScenePm4 pm4) =>
            Rig.DrawMesh(pm4, new SceneState(Size, Size).ColorTarget(0, Elsewhere, Size, Size), Triangles(new Random(1), 1));

        public void Submit(ScenePm4 pm4)
        {
            Rig.Submit(pm4);
            Assert.Empty(Rig.Fatals);
        }

        public List<byte[]> Result()
        {
            Seen.AddRange(Colors.Select((address, target) => Rig.ReadImage(address, Size, Size, Formats[target].Bytes)));
            return Seen;
        }
    }

    private static void Equal(List<byte[]> expected, List<byte[]> actual, string what)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (var image = 0; image < expected.Count; image++)
        {
            var at = expected[image].AsSpan().CommonPrefixLength(actual[image]);
            Assert.True(at == expected[image].Length, $"{what}: image {image} of {expected.Count} differs from byte {at} on");
        }
    }

    private bool Skips()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1") return false;
        Output.WriteLine("Device scene: runs with SHARPEMU_TEST_REQUIRE_DEVICE=1.");
        return true;
    }

    // Passes into the same targets, some of them or some more, cut by a pass elsewhere or by a commit.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PassesThatGoOnFromTheTemporariesLeaveTheSamePicture(bool blend)
    {
        if (Skips()) return;
        (List<byte[]> Images, long Kept, long Continued, long Landed, long Faults) Draw(bool keeps, MetalRenderHost.KeptColorCheck check)
        {
            using var rig = CreateRig()!;
            var scene = new Scene(rig, keeps, check);
            int[][] sets = [[0, 1, 2, 3], [0, 1, 2, 3], [0, 2], [3, 1, 4, 5], [0, 1, 2, 3, 4, 5]];
            for (var submission = 0; submission < 3; submission++)
            {
                var pm4 = new ScenePm4();
                for (var pass = 0; pass < sets.Length; pass++)
                {
                    scene.Mixed(pm4, sets[pass], blend, pass == 0 ? 12 : 3, first: submission == 0 && pass == 0);
                    if (pass % 2 == submission % 2) scene.Cut(pm4);
                }

                scene.Submit(pm4);
            }

            var images = scene.Result();
            var (kept, continued, landed) = rig.Host.TakeKeptColors();
            return (images, kept, continued, landed, rig.Host.TakeKeptColorFaults());
        }

        var (apart, none, _, _, _) = Draw(keeps: false, MetalRenderHost.KeptColorCheck.None);
        var (kept, targets, continued, landed, _) = Draw(keeps: true, MetalRenderHost.KeptColorCheck.None);
        Output.WriteLine($"kept {targets} continued {continued} landed {landed}");
        Assert.Equal(0, none);
        Equal(apart, kept, "kept");
        Assert.True(continued >= 24, $"{continued} targets went on from their temporaries");
        Assert.Equal(targets - continued, landed);
        Equal(apart, Draw(keeps: true, MetalRenderHost.KeptColorCheck.Poison).Images, "poison");
        var verified = Draw(keeps: true, MetalRenderHost.KeptColorCheck.Verify);
        Equal(apart, verified.Images, "verify");
        Assert.Equal(0, verified.Faults);
    }

    // Whatever reads or writes a target between two passes finds in it what the first left, and the second goes on from that.
    // With the real textures painted while they are owed their colour, a reader that is not noticed would see the paint.
    [Theory]
    [InlineData("draw")]
    [InlineData("draw into the same targets")]
    [InlineData("dispatch")]
    [InlineData("heap")]
    [InlineData("attachment")]
    [InlineData("copy")]
    [InlineData("processor write")]
    [InlineData("processor copy")]
    [InlineData("flip")]
    [InlineData("commit")]
    public void AReaderBetweenTwoPassesSeesWhatTheFirstLeft(string between)
    {
        if (Skips()) return;
        int[] set = [0, 1, 2, 3];
        List<byte[]> Draw(bool keeps, MetalRenderHost.KeptColorCheck check)
        {
            using var rig = CreateRig()!;
            var scene = new Scene(rig, keeps, check);
            uint[] texture = Descriptors.Texture(scene.Colors[0], 56, Size, Size);
            var outputs = new List<ulong>();
            for (var round = 0; round < 3; round++)
            {
                var pm4 = new ScenePm4();
                scene.Mixed(pm4, set, blend: true, 10, first: round == 0);
                scene.Cut(pm4);
                // Goes on from the temporaries, so that the real textures are behind by two passes.
                scene.Mixed(pm4, set, blend: true, 5);
                switch (between)
                {
                    case "draw":
                        outputs.Add(rig.ColorTarget(Size, Size));
                        rig.DrawMesh(pm4, new SceneState(Size, Size).ColorTarget(0, outputs[^1], Size, Size), SceneDraws.TexturedQuad(),
                            ScenePrograms.SampledTexture, [.. texture, .. Descriptors.Sampler()]);
                        break;
                    case "draw into the same targets":
                        // The first draw goes on with the open pass or its temporaries, the second reads target 0 into 1, 2 and 3.
                        scene.Cut(pm4);
                        scene.Mixed(pm4, [1, 2, 3], blend: true, 2);
                        rig.DrawMesh(pm4, scene.State([1], 1, blend: false), SceneDraws.TexturedQuad(0.001f), ScenePrograms.SampledTexture,
                            [.. texture, .. Descriptors.Sampler()]);
                        break;
                    case "dispatch":
                        outputs.Add(rig.Memory.Allocate(Size * Size * 16, 256));
                        rig.Dispatch(pm4, LoadTexels, [.. texture, .. Descriptors.Buffer(outputs[^1], 16, Size * Size, format: 20)], 8, 8, 1);
                        break;
                    case "heap":
                        var records = new uint[8 * 8];
                        for (var record = 0; record < 8; record++) texture.CopyTo(records, record * 8);
                        var program = MultisampledWaterfallSceneTests.Waterfall(walk: false).ToArray();
                        program[^2] = 0x11100F0E;
                        outputs.Add(rig.ColorTarget(Size, Size));
                        SceneVertex At(float x, float y) => SceneVertex.At(x, y, 0.5f, BitConverter.UInt32BitsToSingle(3u), (x + 1) / 2, (y + 1) / 2);
                        rig.DrawMesh(pm4, new SceneState(Size, Size).ColorTarget(0, outputs[^1], Size, Size),
                            [At(-1, -1), At(1, -1), At(-1, 1), At(-1, 1), At(1, -1), At(1, 1)], program,
                            [.. Descriptors.Buffer(rig.Memory.Upload<uint>(records, 256), 32, 8), .. Descriptors.Sampler()]);
                        break;
                    case "attachment":
                        rig.DrawMesh(pm4, scene.State([0, 2], 0, blend: true).DepthControl(false, false, CompareFunc.Always),
                            Triangles(scene.Random, 4), Colours(2));
                        break;
                }

                scene.Submit(pm4);
                if (between == "copy")
                {
                    // What guest memory holds is the image's writeback.
                    scene.Seen.Add(rig.ReadImage(scene.Colors[1], Size, Size, 8));
                }
                else if (between == "processor write")
                {
                    rig.Memory.Write<uint>(scene.Colors[0] + (SceneDraws.LinearPitchBytes(Size, 4) * 9), Enumerable.Repeat(0xFF00_FF00u, 512).ToArray());
                }

                pm4 = new ScenePm4();
                if (between == "processor copy")
                {
                    // Reads target 0's bytes and replaces some of target 3's.
                    outputs.Add(rig.ColorTarget(Size, Size));
                    Copy(pm4, scene.Colors[0], outputs[^1], Size * 4 * Size);
                    Copy(pm4, scene.Colors[0], scene.Colors[3] + 0x1000, 0x800);
                }

                scene.Mixed(pm4, set, blend: true, 5);
                scene.Submit(pm4);
                if (between == "flip")
                {
                    rig.Host.FlushForPresentForTest();
                    Assert.Equal(0, rig.Host.KeptColorCount);
                }
            }

            foreach (var address in outputs)
            {
                scene.Seen.Add(between == "dispatch" ? rig.Read<byte>(address, (int)(Size * Size * 16)) : rig.ReadImage(address, Size, Size));
            }

            var result = scene.Result();
            Assert.Equal(0, rig.Host.TakeKeptColorFaults());
            Assert.Equal(keeps, rig.Host.TakeKeptColors().Continued != 0);
            return result;
        }

        var apart = Draw(keeps: false, MetalRenderHost.KeptColorCheck.None);
        // The rounds draw different things, so a reader that saw an older state would differ.
        Equal(apart, Draw(keeps: true, MetalRenderHost.KeptColorCheck.None), "kept");
        Equal(apart, Draw(keeps: true, MetalRenderHost.KeptColorCheck.Poison), "poison");
        Equal(apart, Draw(keeps: true, MetalRenderHost.KeptColorCheck.Verify), "verify");
    }
}
