// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// Draw delta (SHARPEMU_DRAW_DELTA, DrawDelta): an indexed draw whose registers are the previous draw's but for the user
// data is encoded from that one's template with the stages that differ bound again, and renders what the full path does.
public sealed partial class DrawRepeatSceneTests
{
    private const int DeltaFrames = 3;

    // MRT0 = the four words of record 1 of the V# in s[0:3], so the stride counts.
    private static readonly uint[] BufferColour =
    [
        0x7E020281,                // v_mov_b32_e32 v1, 1
        0xE0382000, 0x80000201,    // buffer_load_dwordx4 v[2:5], v1, s[0:3], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    // MRT0 = the four words the table at s[4:5] holds (a scalar load materialized into the flattened resource table).
    private static readonly uint[] TableColour =
    [
        0xF4080202, 0xFA000000,    // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x7E040208, 0x7E060209,    // v_mov_b32_e32 v2, s8 ; v3, s9
        0x7E08020A, 0x7E0A020B,    // v_mov_b32_e32 v4, s10 ; v5, s11
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    private sealed class DeltaModes : IDisposable
    {
        private readonly DrawRepeat.RepeatMode _repeat = DrawRepeat.Mode;
        private readonly DrawDelta.DeltaMode _delta = DrawDelta.Mode;

        public DeltaModes(DrawDelta.DeltaMode delta, DrawRepeat.RepeatMode repeat = DrawRepeat.RepeatMode.On)
        {
            DrawRepeat.Mode = repeat;
            DrawDelta.Mode = delta;
            _ = DrawRepeat.TakeReport();
        }

        public void Dispose()
        {
            DrawRepeat.Mode = _repeat;
            DrawDelta.Mode = _delta;
        }
    }

    public enum DeltaSource
    {
        // Other words in the user data registers and nothing else.
        Words,
        // A V# of its own per draw, some with another stride.
        Buffer,
        // A flattened table of its own per draw.
        Table,
    }

    private static uint[] ProgramOf(DeltaSource source) =>
        source switch { DeltaSource.Words => ConstantColor, DeltaSource.Buffer => BufferColour, _ => TableColour };

    private static float[] DeltaColour(int index) => [((index * 5) % 16 + 1) / 16f, (index * 3 % 8) / 8f, (index % 4) / 4f, 1];

    private static uint[] DeltaUserData(SceneRig rig, DeltaSource source, int index)
    {
        var colour = DeltaColour(index);
        switch (source)
        {
            case DeltaSource.Words:
                return [.. colour.Select(SceneState.F)];
            case DeltaSource.Buffer:
            {
                var stride = index % 3 == 2 ? 32u : 16u;
                var address = rig.Memory.Allocate(stride * 2, 256);
                rig.Memory.Write<float>(address + stride, colour);
                return [.. Descriptors.Buffer(address, stride, 2), 0, 0];
            }
            default:
            {
                var table = rig.Memory.Upload<float>(colour);
                return [0, 0, 0, 0, Descriptors.Lo(table), Descriptors.Hi(table)];
            }
        }
    }

    private static bool ReplayOff => Environment.GetEnvironmentVariable("SHARPEMU_DRAW_REPLAY") == "0";

    // Frames of eight stripes, each with user data of its own and drawn as two triangles: a delta, then a repeat of it.
    private byte[] RenderDeltas(DeltaSource source, DrawDelta.DeltaMode mode, out Dictionary<string, long> counters,
        DrawRepeat.RepeatMode repeat = DrawRepeat.RepeatMode.On)
    {
        using var modes = new DeltaModes(mode, repeat);
        using var rig = CreateRig()!;
        var mesh = new StripeMesh(rig);
        List<byte> images = [];
        for (var frame = 0; frame < DeltaFrames; frame++)
        {
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                var userData = DeltaUserData(rig, source, (frame * Stripes) + stripe);
                if (stripe == 0)
                {
                    mesh.Programs(pm4, ProgramOf(source), userData);
                }
                else
                {
                    pm4.Shader(Sh.UserDataPs0, userData);
                }

                mesh.Triangle(pm4, stripe, 0);
                mesh.Triangle(pm4, stripe, 1);
            }

            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                Assert.Equal(DeltaColour((frame * Stripes) + stripe), mesh.Pixel(stripe * 2, 2));
                Assert.Equal(DeltaColour((frame * Stripes) + stripe), mesh.Pixel((stripe * 2) + 1, 13));
            }

            images.AddRange(mesh.Image());
        }

        counters = TakeCounters($"source={source} delta={mode} repeat={repeat}");
        return [.. images];
    }

    // The seven draws of each frame that follow another are deltas, each repeated once: repeat, delta, repeat, delta. The
    // first of each frame follows the draw that acquired the target, whose seal the host's replay refuses in the full path
    // too (delta_verify_missed). The image is the full path's in every mode.
    [Theory]
    [InlineData(DeltaSource.Words)]
    [InlineData(DeltaSource.Buffer)]
    [InlineData(DeltaSource.Table)]
    public void DrawsThatDifferInTheirUserDataAreDrawnAsDeltasAndRenderAsTheFullPath(DeltaSource source)
    {
        if (CreateRig() is not { } probe || ReplayOff) return;
        probe.Dispose();
        const int following = DeltaFrames * (Stripes - 1);
        var off = RenderDeltas(source, DrawDelta.DeltaMode.Off, out var offCounters);
        var on = RenderDeltas(source, DrawDelta.DeltaMode.On, out var onCounters);
        var verified = RenderDeltas(source, DrawDelta.DeltaMode.Verify, out var verifyCounters);
        var bothVerified = RenderDeltas(source, DrawDelta.DeltaMode.On, out var repeatVerifyCounters, DrawRepeat.RepeatMode.Verify);
        Assert.Equal(off, on);
        Assert.Equal(off, verified);
        Assert.Equal(off, bothVerified);

        Assert.Equal(0, offCounters["delta_candidates"]);
        Assert.Equal(0, offCounters["deltas"]);
        Assert.InRange(offCounters["other_banks"], following, following + DeltaFrames);

        Assert.InRange(onCounters["deltas"], following - DeltaFrames, following);
        Assert.Equal(source == DeltaSource.Words ? 0 : onCounters["deltas"], onCounters["deltas_rebound"]);
        Assert.Equal(DeltaFrames * Stripes, onCounters["repeated"]);

        Assert.Equal(0, verifyCounters["deltas"]);
        Assert.InRange(verifyCounters["delta_verified"], following - DeltaFrames, following);
        Assert.Equal(following, verifyCounters["delta_verified"] + verifyCounters["delta_verify_missed"]);
        Assert.Equal(DeltaFrames * Stripes, verifyCounters["repeated"]);

        // A repeat behind a delta stands on what the delta bound.
        Assert.InRange(repeatVerifyCounters["deltas"], following - DeltaFrames, following);
        Assert.Equal(DeltaFrames * Stripes, repeatVerifyCounters["verified"]);
    }

    public static TheoryData<string> DeltaRefusals => new()
    {
        "delta_pixel_images", "delta_arguments", "delta_commit_due", "delta_index_moved", "delta_host_moved",
        "delta_host_replay", "delta_host_replay_moved", "delta_no_replay",
        "moved_context_dynamic", "moved_shader_programs", "moved_color_targets",
    };

    // Stripe 0 in full, stripe 1 as a delta, and stripe 2 with something else changed too.
    private byte[] RenderRefusal(string refusal, DrawDelta.DeltaMode mode, out Dictionary<string, long> counters)
    {
        using var modes = new DeltaModes(mode);
        using var rig = CreateRig()!;
        var mesh = new StripeMesh(rig);
        var pm4 = new ScenePm4();
        var sampled = refusal == "delta_pixel_images";
        uint[] Data(int index) => sampled ? TextureData(rig, index == 2 ? 1 : 0) : DeltaUserData(rig, DeltaSource.Buffer, index);
        // The host's first replay of a target's first draw may refuse; a submission before this one leaves it acquired.
        mesh.Programs(pm4, sampled ? ScenePrograms.SampledTexture : BufferColour, Data(0));
        mesh.Stripe(pm4, 0);
        rig.Submit(pm4);
        _ = DrawRepeat.TakeReport();

        pm4 = new ScenePm4();
        mesh.Programs(pm4, sampled ? ScenePrograms.SampledTexture : BufferColour, Data(0));
        mesh.Stripe(pm4, 0);
        pm4.Shader(Sh.UserDataPs0, Data(1));
        mesh.Stripe(pm4, 1);
        pm4.Shader(Sh.UserDataPs0, Data(2));
        var probes = 0;
        var savedBudget = rig.Host.TransientCommitBytes;
        switch (refusal)
        {
            case "delta_arguments":
                pm4.NumInstances(2);
                break;
            case "delta_commit_due":
                // Every full path commits first then; none of the draws finds the previous one's submission open.
                rig.Host.TransientCommitBytes = 0;
                break;
            case "delta_index_moved" when mode == DrawDelta.DeltaMode.On:
                // A delta checks the host before anything, after its index range and after the replay: the fifth is stripe 2's second.
                rig.Host.DrawRepeatProbe = () =>
                {
                    if (++probes == 5) ((IRenderHost)rig.Host).ResetBindings();
                };
                break;
            case "delta_host_replay_moved" when mode == DrawDelta.DeltaMode.On:
                rig.Host.DrawRepeatProbe = () =>
                {
                    if (++probes == 6) ((IRenderHost)rig.Host).ResetBindings();
                };
                break;
            case "delta_host_moved" when mode == DrawDelta.DeltaMode.On:
                rig.Host.DrawRepeatProbe = () =>
                {
                    if (++probes == 4) ((IRenderHost)rig.Host).EndRendering();
                };
                break;
            case "delta_host_replay" when mode == DrawDelta.DeltaMode.On:
                rig.Host.ReplayProbe = _ =>
                {
                    if (++probes == 2) ((IRenderHost)rig.Host).EndRendering();
                };
                break;
            case "delta_no_replay":
                rig.Host.DrawReplayEnabled = false;
                rig.Host.DispatchReplayEnabled = false;
                break;
            case "moved_context_dynamic":
                pm4.Context(Cx.PaScScreenScissorBr, Width | (8u << 16));
                break;
            case "moved_shader_programs":
            {
                var program = rig.Program(TintedBufferColour);
                pm4.Shader(Sh.PgmLoPs, (uint)(program >> 8), (uint)(program >> 40));
                break;
            }
            case "moved_color_targets":
                pm4.Context(Cx.CbTargetMask, 0x3);
                break;
        }

        mesh.Stripe(pm4, 2);
        rig.Submit(pm4);
        rig.Host.TransientCommitBytes = savedBudget;
        Assert.Empty(rig.Fatals);
        counters = TakeCounters($"{refusal} delta={mode}");
        return mesh.Image();
    }

    // As BufferColour, with red and green swapped.
    private static readonly uint[] TintedBufferColour =
        [.. BufferColour[..4], BufferColour[4], 0x05040203, BufferColour[6]];

    private static uint[] TextureData(SceneRig rig, int index)
    {
        const uint edge = 8;
        var texture = rig.Memory.Upload<uint>([.. Enumerable.Repeat(index == 0 ? 0xFF2040FFu : 0xFFFF8010u, (int)(edge * edge))], 0x10000);
        return [.. Descriptors.Texture(texture, 56, edge, edge), .. Descriptors.Sampler()];
    }

    [Theory]
    [MemberData(nameof(DeltaRefusals))]
    public void WhatADeltaCannotDrawTakesTheFullPathByName(string refusal)
    {
        if (CreateRig() is not { } probe || ReplayOff) return;
        probe.Dispose();
        var off = RenderRefusal(refusal, DrawDelta.DeltaMode.Off, out _);
        var on = RenderRefusal(refusal, DrawDelta.DeltaMode.On, out var counters);
        var verified = RenderRefusal(refusal, DrawDelta.DeltaMode.Verify, out _);
        Assert.Equal(off, on);
        Assert.Equal(off, verified);
        Assert.True(counters.GetValueOrDefault(refusal) >= 1, $"no draw was refused for {refusal}");
        // Stripe 1 is a delta unless what the case changes holds for every draw.
        Assert.Equal(refusal is "delta_commit_due" or "delta_no_replay" or "delta_pixel_images" ? 0 : 1, counters["deltas"]);
    }

    // A vertex program that loads its vertices reads them from storage buffers: another mesh under the same user data
    // registers is a delta that binds the vertex stage again. The meshes' stripes differ in height, so a stale one shows.
    [Fact]
    public void ADrawOfAnotherMeshBindsItsVertexStageAgain()
    {
        if (CreateRig() is not { } probe || ReplayOff) return;
        probe.Dispose();
        byte[] Render(DrawDelta.DeltaMode mode, out Dictionary<string, long> counters)
        {
            using var modes = new DeltaModes(mode);
            using var rig = CreateRig()!;
            var mesh = new StripeMesh(rig);
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                if (stripe == 0) mesh.Programs(pm4, ConstantColor, DeltaUserData(rig, DeltaSource.Words, 3));
                else pm4.Shader(Sh.UserDataGs0, mesh.MeshWithTop(1f - (stripe / 4f)));
                mesh.Stripe(pm4, stripe);
            }

            rig.Submit(pm4);
            counters = TakeCounters($"meshes delta={mode}");
            Assert.Empty(rig.Fatals);
            return mesh.Image();
        }

        var off = Render(DrawDelta.DeltaMode.Off, out _);
        Assert.Equal(off, Render(DrawDelta.DeltaMode.On, out var on));
        Assert.Equal(off, Render(DrawDelta.DeltaMode.Verify, out var verify));
        Assert.InRange(on["deltas"], Stripes - 2, Stripes - 1);
        Assert.Equal(on["deltas"], on["deltas_rebound"]);
        Assert.InRange(verify["delta_verified"], Stripes - 2, Stripes - 1);
    }

    // Indirect draws read their records' words, offsets included, and take the user data of their own.
    [Fact]
    public void AnIndirectDrawIsADeltaWithTheWordsOfItsRecord()
    {
        if (CreateRig() is not { } probe || ReplayOff) return;
        probe.Dispose();
        byte[] Render(DrawDelta.DeltaMode mode, out Dictionary<string, long> counters)
        {
            using var modes = new DeltaModes(mode);
            using var rig = CreateRig()!;
            var mesh = new StripeMesh(rig);
            // Stripe 0's indices with a vertex offset per stripe.
            var records = rig.Memory.Upload<uint>([.. Enumerable.Range(0, Stripes).SelectMany(stripe => new uint[] { 6, 1, 0, (uint)stripe * 4, 0 })], 256);
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                var userData = DeltaUserData(rig, DeltaSource.Words, stripe);
                if (stripe == 0)
                {
                    mesh.Programs(pm4, ConstantColor, userData);
                    pm4.Raw(ScenePm4.Header(4, ScenePm4.OpSetBase), 1u, (uint)records, (uint)(records >> 32));
                    pm4.Packet(ScenePm4.OpIndexBase, (uint)mesh.Indices, (uint)(mesh.Indices >> 32)).Packet(ScenePm4.OpIndexBufferSize, 48u);
                }
                else
                {
                    pm4.Shader(Sh.UserDataPs0, userData);
                }

                pm4.Packet(ScenePm4.OpDrawIndexIndirect, (uint)stripe * 20, 0u, 0u, 0u);
            }

            rig.Submit(pm4);
            counters = TakeCounters($"indirect delta={mode}");
            Assert.Empty(rig.Fatals);
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
            }

            return mesh.Image();
        }

        var off = Render(DrawDelta.DeltaMode.Off, out _);
        Assert.Equal(off, Render(DrawDelta.DeltaMode.On, out var on));
        Assert.Equal(off, Render(DrawDelta.DeltaMode.Verify, out var verify));
        Assert.InRange(on["deltas"], Stripes - 2, Stripes - 1);
        Assert.InRange(verify["delta_verified"], Stripes - 2, Stripes - 1);
    }

    // SHARPEMU_DRAW_DELTA=verify stops at what the full path leaves other than the delta would: in the state the check described,
    // or in what the replay a delta binds through left bound.
    [Theory]
    [InlineData("viewport", false)]
    [InlineData("bindings: entries 16 != 17; vertex_buffers=0 != vertex_buffers=1", true)]
    public void VerifyStopsAtAPlantedDifference(string entry, bool inTheReplay)
    {
        using var modes = new DeltaModes(DrawDelta.DeltaMode.Verify);
        using var rig = CreateRig();
        if (rig is null || ReplayOff) return;
        var mesh = new StripeMesh(rig);
        var pm4 = new ScenePm4();
        mesh.Programs(pm4, ConstantColor, DeltaUserData(rig, DeltaSource.Words, 0));
        mesh.Stripe(pm4, 0);
        rig.Submit(pm4);
        const BindingFlags fields = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
        var stateField = typeof(MetalRenderHost).GetField("_repeatState", fields)!;
        if (inTheReplay)
        {
            // The replay of stripe 1 binds a vertex stream the sealed draw did not have, and its full path does not.
            rig.Host.ReplayProbe = _ =>
            {
                var capture = typeof(MetalRenderHost).GetField("_drawReplay", fields)!.GetValue(rig.Host)!;
                capture.GetType().GetField("VertexCount", fields)!.SetValue(capture, 1);
            };
        }
        else
        {
            rig.Host.DrawRepeatProbe = () =>
            {
                var state = ((IReadOnlyList<(string Name, object? Value)>)stateField.GetValue(rig.Host)!).ToList();
                state[state.FindIndex(item => item.Name == entry)] = (entry, "planted");
                stateField.SetValue(rig.Host, state);
            };
        }

        pm4 = new ScenePm4();
        mesh.Programs(pm4, ConstantColor, DeltaUserData(rig, DeltaSource.Words, 0));
        mesh.Stripe(pm4, 0);
        pm4.Shader(Sh.UserDataPs0, DeltaUserData(rig, DeltaSource.Words, 1));
        mesh.Stripe(pm4, 1);
        try
        {
            rig.Submit(pm4);
        }
        catch (Exception exception) when (rig.Fatals.Count != 0)
        {
            Output.WriteLine(exception.Message);
        }

        var fatal = Assert.Single(rig.Fatals);
        Assert.Contains("SHARPEMU_DRAW_DELTA=verify", fatal, StringComparison.Ordinal);
        Assert.Contains(entry, fatal, StringComparison.Ordinal);
    }

    // The switch is read at each draw: a change between two frames holds from the next one, either way.
    [Fact]
    public void TheSwitchIsReadWhereTheDrawIsDecided()
    {
        using var modes = new DeltaModes(DrawDelta.DeltaMode.Off);
        using var rig = CreateRig();
        if (rig is null || ReplayOff) return;
        var mesh = new StripeMesh(rig);
        foreach (var value in new[] { 0, 1, 2, 0, 1 })
        {
            LiveSwitches.DrawDelta.SetNow(value);
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                if (stripe == 0) mesh.Programs(pm4, ConstantColor, DeltaUserData(rig, DeltaSource.Words, value));
                else pm4.Shader(Sh.UserDataPs0, DeltaUserData(rig, DeltaSource.Words, value + stripe));
                mesh.Stripe(pm4, stripe);
            }

            rig.Submit(pm4);
            var counters = TakeCounters($"switch={value}");
            Assert.Equal(value == 1, counters["deltas"] > 0);
            Assert.Equal(value == 2, counters["delta_verified"] > 0);
            Assert.Equal(value != 0, counters["delta_candidates"] > 0);
        }

        Assert.Empty(rig.Fatals);
    }

    // The worker allocates nothing for a delta: frames of 40 and of 240 deltas cost it the same.
    [Theory]
    [InlineData(DeltaSource.Words)]
    [InlineData(DeltaSource.Buffer)]
    [InlineData(DeltaSource.Table)]
    public void ADeltaAllocatesNothingOnTheWorker(DeltaSource source)
    {
        using var modes = new DeltaModes(DrawDelta.DeltaMode.On);
        using var rig = CreateRig();
        if (rig is null || ReplayOff) return;
        var mesh = new StripeMesh(rig);
        var data = Enumerable.Range(0, 240).Select(index => DeltaUserData(rig, source, index)).ToArray();
        long Frame(int draws)
        {
            var pm4 = new ScenePm4();
            for (var draw = 0; draw <= draws; draw++)
            {
                if (draw == 0) mesh.Programs(pm4, ProgramOf(source), data[0]);
                else pm4.Shader(Sh.UserDataPs0, data[draw % data.Length]);
                mesh.Stripe(pm4, draw % Stripes);
            }

            rig.Enqueue(pm4.ToArray());
            // Time for the resolvers: a job the worker finds unresolved is not what this measures.
            Thread.Sleep(20);
            var allocated = 0L;
            rig.RecordPending(pass =>
            {
                var before = GC.GetAllocatedBytesForCurrentThread();
                pass();
                allocated += GC.GetAllocatedBytesForCurrentThread() - before;
            });
            rig.Drain();
            return allocated;
        }

        for (var warm = 0; warm < 6; warm++) _ = Frame(240);
        _ = DrawRepeat.TakeReport();
        var small = long.MaxValue;
        var large = long.MaxValue;
        for (var round = 0; round < 8; round++)
        {
            small = Math.Min(small, Frame(40));
            large = Math.Min(large, Frame(240));
        }

        var counters = TakeCounters($"allocation {source}");
        Output.WriteLine($"{source}: {small} bytes for 40 deltas, {large} for 240");
        Assert.True(counters["deltas"] > 2000, $"only {counters["deltas"]} deltas");
        Assert.True(large - small < 200, $"200 more deltas allocated {large - small} bytes");
        Assert.Empty(rig.Fatals);
    }
}
