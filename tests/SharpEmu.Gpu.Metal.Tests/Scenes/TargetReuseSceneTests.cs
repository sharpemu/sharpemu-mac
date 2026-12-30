// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Draws that keep the previous draw's targets under another depth state or behind deferred fragment stores, and pipelines
/// taken by the values they were made from (RenderRecorder.TargetReuse.cs, PipelineMemo). Every scene renders with all three
/// switches off, then with each alone and all together, on and verifying: the bytes of every surface are the same.
/// </summary>
public sealed class TargetReuseSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const uint Format32UInt = 20;

    private static readonly LiveSwitch[] Switches =
        [LiveSwitches.KeepTargetsAcrossDepthState, LiveSwitches.KeepTargetsBehindStores, LiveSwitches.PipelineMemo];

    // Off, each alone, each alone verifying, all, all verifying.
    private static readonly int[][] Arms =
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0], [0, 0, 2], [1, 1, 1], [2, 2, 2]];

    // Renders the scene in every arm; the counters of the arm with everything on, by name.
    private Dictionary<string, long>? RenderEveryArm(Func<SceneRig, byte[][]> scene)
    {
        var initial = Array.ConvertAll(Switches, static item => item.Value);
        byte[][]? expected = null;
        Dictionary<string, long>? counters = null;
        try
        {
            foreach (var arm in Arms)
            {
                using var rig = CreateRig();
                if (rig is null) return null;
                for (var index = 0; index < Switches.Length; index++) Switches[index].SetNow(arm[index]);
                _ = RenderRecorderStatistics.TakeInPlaceReport();
                var surfaces = scene(rig);
                var report = RenderRecorderStatistics.TakeInPlaceReport();
                var name = string.Join(',', arm);
                Output.WriteLine($"{name}: {Regex.Match(report, @"targets_across.*?targets_verify_settled=\d+")} {Regex.Match(report, @"pipe_memo=\(.*?\)")}");
                Assert.Empty(rig.Fatals);
                expected ??= surfaces;
                Assert.Equal(expected.Length, surfaces.Length);
                for (var index = 0; index < surfaces.Length; index++)
                {
                    Assert.True(expected[index].AsSpan().SequenceEqual(surfaces[index]), $"surface {index} differs with switches {name}");
                }

                if (arm is [1, 1, 1]) counters = Counters(report);
                if (arm is [2, 2, 2])
                {
                    var verified = Counters(report);
                    Output.WriteLine($"verified targets={verified["targets_verified"]} pipelines={verified["pipe_memo.verified"]}");
                }
            }
        }
        finally
        {
            for (var index = 0; index < Switches.Length; index++) Switches[index].SetNow(initial[index]);
        }

        return counters;
    }

    // name=value, and name=(part=value,...) as name.part.
    private static Dictionary<string, long> Counters(string report)
    {
        var result = new Dictionary<string, long>();
        foreach (Match group in Regex.Matches(report, @"(\w+)=\(([^)]*)\)"))
        {
            foreach (Match part in Regex.Matches(group.Groups[2].Value, @"(\w+)=(\d+)"))
            {
                result[$"{group.Groups[1].Value}.{part.Groups[1].Value}"] = long.Parse(part.Groups[2].Value);
            }
        }

        foreach (Match item in Regex.Matches(Regex.Replace(report, @"\w+=\([^)]*\)", ""), @"(\w+)=(\d+)"))
        {
            result[item.Groups[1].Value] = long.Parse(item.Groups[2].Value);
        }

        return result;
    }

    // The state without the colour target registers: a draw behind the first writes its other registers alone, as the draws
    // of one pass do. Written again they would be another set of colour targets to the executor.
    private static SceneState Later(SceneState state)
    {
        foreach (var register in state.Context.Keys.Where(static key => key is Cx.CbTargetMask or Cx.CbColorControl or >= Cx.CbColor0Base and < 0x3C0).ToArray())
        {
            state.Context.Remove(register);
        }

        return state;
    }

    private static byte[] Bytes<T>(T[] values) where T : unmanaged => MemoryMarshal.AsBytes<T>(values).ToArray();

    // Depth tests, depth writes, stencil tests and stencil writes in turn; each draw's outcome depends on what the ones before wrote.
    [Fact]
    public void DepthAndStencilStatesInTurn()
    {
        var counters = RenderEveryArm(static rig =>
        {
            var d = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
            d.Draw(d.State().DepthControl(true, true, CompareFunc.Always), d.Full(0.5f, 0.25f, 0, 0));
            for (var step = 0; step < 24; step++)
            {
                var state = d.State();
                switch (step % 6)
                {
                    case 0: state.DepthControl(true, false, CompareFunc.LessEqual); break;
                    case 1: state.DepthControl(true, true, CompareFunc.Less); break;
                    case 2: state.DepthControl(true, false, CompareFunc.Greater); break;
                    case 3:
                        DepthSceneTests.SetStencil(state, new StencilFace(0, 5, 0));
                        state.DepthControl(true, false, CompareFunc.LessEqual, stencil: true);
                        break;
                    case 4:
                        DepthSceneTests.SetStencil(state, new StencilFace(0, 0, 0, 1, 1, 0));
                        state.DepthControl(false, false, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Equal);
                        break;
                    default: state.DepthControl(true, true, CompareFunc.Greater); break;
                }

                var left = step * 5 % 40;
                d.Draw(Later(state), d.Rect(0.1f + (step * 37 % 80 / 100f), step / 24f, 1f - (step / 24f), step % 3 / 2f, left, step, left + 24, step + 32));
            }

            var depth = d.QueueDepthReadback();
            var stencil = d.QueueStencilReadback();
            var colour = d.QueueColorReadback();
            rig.Submit(d.Pm4);
            return [Bytes(colour()), Bytes(depth()), stencil()];
        });
        if (counters is null) return;
        Assert.True(counters["targets_across_depth_state.kept"] > 8, "no draw kept its targets across a depth state");
        Assert.True(counters["pipe_memo.hit"] > 8, "no draw took a remembered pipeline");
    }

    // Read-only on the depth target, sampled before: the first write behind it reaches the next sample of the surface.
    [Fact]
    public void AWriteBehindReadOnlyDrawsReachesTheNextSample()
    {
        const uint red = 0xFF0000FF;
        var counters = RenderEveryArm(static rig =>
        {
            var d = new DepthRig(rig, Size, Size, zFormat: 3);
            d.Draw(d.State().DepthControl(true, true, CompareFunc.Always), d.Full(0.5f, 0, 0, 1));
            var first = d.QueueDepthReadback();
            // The readback drew into another target.
            d.Draw(d.State().DepthControl(true, false, CompareFunc.LessEqual), d.Rect(0.4f, 0, 1, 0, 0, 0, 32, 32));
            d.Draw(Later(d.State().DepthControl(true, false, CompareFunc.Less)), d.Rect(0.45f, 1, 1, 0, 32, 0, 64, 32));
            d.Draw(Later(d.State().DepthControl(true, true, CompareFunc.LessEqual)), d.Rect(0.25f, 1, 0, 0, 0, 32, 64, 64));
            var second = d.QueueDepthReadback();
            var colour = d.QueueColorReadback();
            rig.Submit(d.Pm4);
            Assert.All(first(), static value => Assert.Equal(0.5f, value));
            var depths = second();
            Assert.Equal(0.5f, depths[(8 * Size) + 8]);
            Assert.Equal(0.25f, depths[(48 * Size) + 8]);
            Assert.Equal(red, colour()[(48 * Size) + 8]);
            return [Bytes(colour()), Bytes(depths)];
        });
        if (counters is null) return;
        Assert.True(counters["targets_across_depth_state.kept"] > 0);
        Assert.True(counters["targets_across_depth_state.other_use"] > 0);
    }

    // Clears with two values between draws under other depth states, in one pass's worth of draws.
    [Fact]
    public void DepthClearsBetweenDraws()
    {
        const uint green = 0xFF00FF00;
        _ = RenderEveryArm(static rig =>
        {
            var d = new DepthRig(rig, Size, Size, zFormat: 3);
            SceneState Clear(float value)
            {
                var state = d.State().DepthControl(false, false, CompareFunc.Always);
                state.Context[Cx.DbRenderControl] = 1;
                state.Context[Cx.DbDepthClear] = SceneState.F(value);
                return state;
            }

            d.Draw(d.State().DepthControl(true, true, CompareFunc.Always), d.Full(0.5f, 1, 0, 0));
            d.Draw(Later(Clear(0.75f)), d.Full(0, 0, 0, 1));
            // Passes only over the first clear's value.
            d.Draw(Later(d.State().DepthControl(true, false, CompareFunc.LessEqual)), d.Rect(0.6f, 0, 1, 0, 0, 0, 32, 64));
            d.Draw(Later(Clear(0.25f)), d.Rect(0, 0, 0, 1, 32, 0, 64, 64));
            d.Draw(Later(d.State().DepthControl(true, true, CompareFunc.Less)), d.Rect(0.6f, 1, 1, 1, 32, 0, 64, 64));
            var depth = d.QueueDepthReadback();
            var colour = d.QueueColorReadback();
            rig.Submit(d.Pm4);
            var colours = colour();
            Assert.Equal(green, colours[(32 * Size) + 8]);
            Assert.NotEqual(0xFFFFFFFF, colours[(32 * Size) + 48]);
            return [Bytes(colours), Bytes(depth())];
        });
    }

    // Two depth targets in turn under one colour target: each holds only its own draws.
    [Fact]
    public void AnotherDepthTargetUnderTheSameColours()
    {
        _ = RenderEveryArm(static rig =>
        {
            var d = new DepthRig(rig, Size, Size, zFormat: 3);
            var other = rig.Memory.Allocate(0x100000, 0x10000);
            for (var step = 0; step < 8; step++)
            {
                var state = d.State();
                if (step % 2 != 0) state.DepthTarget(other, Size, Size, 3);
                state.DepthControl(true, step % 4 < 2, step < 2 ? CompareFunc.Always : CompareFunc.Greater);
                d.Draw(step == 0 ? state : Later(state), d.Rect(step % 2 == 0 ? 0.25f : 0.75f, step / 8f, 1, 0, step * 4, 0, (step * 4) + 32, 64));
            }

            var first = d.QueueDepthReadback();
            var colour = d.QueueColorReadback();
            rig.Submit(d.Pm4);
            var depths = first();
            Assert.Equal(0.25f, depths[(32 * Size) + 8]);
            Assert.DoesNotContain(0.75f, depths);
            return [Bytes(colour()), Bytes(depths)];
        });
    }

    // v2, v3 = the fragment's pixel; image[pixel] = s8; the colour is v4 as a constant.
    private static uint[] StoreOwnPixel() =>
    [
        0x7E040F00,                                         // v_cvt_u32_f32 v2, v0
        0x7E060F01,                                         // v_cvt_u32_f32 v3, v1
        0x7E080208,                                         // v_mov_b32 v4, s8
        0xF0201108, 0x00000402,                             // image_store v4, v[2:3], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0x7E0A02F0,                                         // v_mov_b32 v5, 0.5
        0xF800180F, 0x05050505,                             // exp mrt0 v5, v5, v5, v5 done vm
        0xBF810000,
    ];

    // Storing draws and plain draws in turn: the stored image lies beside the targets.
    [Fact]
    public void PlainDrawsBehindStoresBesideTheTargets()
    {
        var counters = RenderEveryArm(static rig =>
        {
            var d = new DepthRig(rig, Size, Size, zFormat: 3);
            var image = rig.LinearImage(Size, Size, 4, new byte[Size * Size * 4]);
            d.Draw(d.State().DepthControl(true, true, CompareFunc.Always), d.Full(0.5f, 0, 0, 1));
            for (var step = 0u; step < 12; step++)
            {
                var storing = d.State().DepthControl(true, false, CompareFunc.GreaterEqual);
                storing.Context[Cx.SpiPsInputEna] = storing.Context[Cx.SpiPsInputAddr] = 0x300;
                var left = (int)step * 4;
                rig.DrawMesh(d.Pm4, Later(storing), d.Rect(0.6f, 0, 0, 0, left, 0, left + 20, 48), StoreOwnPixel(),
                    [.. Descriptors.Texture(image, Format32UInt, Size, Size), step + 1]);
                d.Draw(Later(d.State().DepthControl(true, step % 2 == 0, CompareFunc.GreaterEqual)), d.Rect(0.55f + (step / 100f), step / 12f, 1, 0, left, 16, left + 12, 64));
            }

            var depth = d.QueueDepthReadback();
            var colour = d.QueueColorReadback();
            rig.Submit(d.Pm4);
            var stored = rig.ReadImage(image, Size, Size);
            Assert.Equal(12u, MemoryMarshal.Cast<byte, uint>(stored)[(8 * (int)Size) + 60]);
            return [Bytes(colour()), Bytes(depth()), stored];
        });
        if (counters is null) return;
        Assert.True(counters["targets_behind_stores.kept"] > 4, "no draw kept its targets behind a store");
    }

    // The stored image is the depth target's own memory under another description: the draws behind it must not keep the
    // depth attachment from before the store.
    [Fact]
    public void AStoreOverTheTargetsBytesDropsThem()
    {
        var counters = RenderEveryArm(static rig =>
        {
            var d = new DepthRig(rig, Size, Size, zFormat: 3);
            d.Draw(d.State().DepthControl(true, true, CompareFunc.Always), d.Full(0.5f, 0, 0, 1));
            var storing = d.State().DepthControl(true, false, CompareFunc.Always);
            storing.Context[Cx.SpiPsInputEna] = storing.Context[Cx.SpiPsInputAddr] = 0x300;
            rig.DrawMesh(d.Pm4, Later(storing), d.Full(0.5f, 0, 0, 0), StoreOwnPixel(),
                [.. Descriptors.Texture(d.Depth, Format32UInt, Size, Size, tileMode: 24), SceneState.F(0.75f)]);
            d.Draw(Later(d.State().DepthControl(true, false, CompareFunc.Less)), d.Rect(0.6f, 0, 1, 0, 0, 0, 32, 64));
            var colour = d.QueueColorReadback();
            rig.Submit(d.Pm4);
            return [Bytes(colour())];
        });
        if (counters is null) return;
        Assert.True(counters["targets_behind_stores.overlap"] > 0);
    }

    // Blend factors, culling and topology in turn under targets that stand.
    [Fact]
    public void MaterialsInTurnDrawWithTheirOwnPipelines()
    {
        var counters = RenderEveryArm(static rig =>
        {
            var d = new DepthRig(rig, Size, Size, zFormat: 3);
            d.Draw(d.State().DepthControl(true, true, CompareFunc.Always), d.Full(0.5f, 0.25f, 0.25f, 0.25f));
            for (var step = 0; step < 30; step++)
            {
                var state = d.State().DepthControl(true, false, CompareFunc.LessEqual);
                var mesh = d.Rect(0.4f, step / 30f, 0.5f, 1f - (step / 30f), step, step % 5 * 8, step + 20, (step % 5 * 8) + 24);
                switch (step % 5)
                {
                    // ONE, ONE; then SRC_ALPHA-free factors ZERO, SRC_COLOR.
                    case 0: state.Context[Cx.CbBlend0Control] = (1u << 30) | 1u | (1u << 8); break;
                    case 1: state.Context[Cx.CbBlend0Control] = (1u << 30) | (2u << 8); break;
                    case 2: state.Context[Cx.CbBlend0Control] = 1u << 30; break;
                    case 3: state.Context[Cx.PaSuScModeCntl] = 1; break;
                    default: state.Context[Cx.PaSuScModeCntl] = 2; break;
                }

                d.Draw(Later(state), mesh);
            }

            var colour = d.QueueColorReadback();
            rig.Submit(d.Pm4);
            var colours = colour();
            Assert.True(colours.Distinct().Count() > 12);
            return [Bytes(colours)];
        });
        if (counters is null) return;
        Assert.True(counters["pipe_memo.hit"] >= 20, $"{counters["pipe_memo.hit"]} remembered pipelines");
    }
}
