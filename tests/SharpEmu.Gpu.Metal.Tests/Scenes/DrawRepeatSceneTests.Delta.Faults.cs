// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// What a delta or a repeat could get wrong without any refusal: fills the pass holds, another thread between the check and the
// draw, and each thing a delta carries over to the draw behind it.
public sealed partial class DrawRepeatSceneTests
{
    private static readonly DrawDelta.DeltaMode[] AllDeltaModes = [DrawDelta.DeltaMode.Off, DrawDelta.DeltaMode.On, DrawDelta.DeltaMode.Verify];

    // DMA_DATA: fills filled[0, 0xC000) with a word.
    private static void Fill(ScenePm4 pm4, ulong filled, uint word) =>
        pm4.Packet(0x50, 0x40300000u, word, 0u, (uint)filled, (uint)(filled >> 32), 0xC000u);

    // The open pass holds a fill the template does not read; the delta behind it does, at the filled address or through another
    // address of the same backing, which only the full path's own check (BeginRendering) sees.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADeltaReadsTheFillItsPassHolds(bool aliased)
    {
        if (CreateRig() is not { } probe || ReplayOff) return;
        probe.Dispose();
        foreach (var mode in AllDeltaModes)
        {
            using var modes = new DeltaModes(mode);
            using var rig = CreateRig()!;
            rig.Host.DeferPassFills = true;
            var mesh = new StripeMesh(rig);
            var filled = rig.Memory.Allocate(0x10000, 0x10000);
            var view = rig.Memory.Allocate(0x10000, 0x10000);
            rig.Memory.Write<float>(filled + 16, [0.25f, 0.25f, 0.25f, 1f]);
            if (aliased) rig.Memory.View = (view, filled, 0x10000);
            // A submission before this one leaves the target acquired.
            var pm4 = new ScenePm4();
            mesh.Programs(pm4, BufferColour, DeltaUserData(rig, DeltaSource.Buffer, 0));
            mesh.Stripe(pm4, 0);
            rig.Submit(pm4);
            _ = DrawRepeat.TakeReport();
            _ = rig.Host.TakeDeferredFills();

            pm4 = new ScenePm4();
            mesh.Programs(pm4, BufferColour, DeltaUserData(rig, DeltaSource.Buffer, 0));
            mesh.Stripe(pm4, 0);
            Fill(pm4, filled, SceneState.F(0.5f));
            mesh.Stripe(pm4, 1);
            pm4.Shader(Sh.UserDataPs0, [.. Descriptors.Buffer(aliased ? view : filled, 16, 2), 0, 0]);
            mesh.Stripe(pm4, 2);
            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            var counters = TakeCounters($"fill aliased={aliased} delta={mode}");
            Assert.Equal(1, rig.Host.TakeDeferredFills().Deferred);
            Assert.Equal(DeltaColour(0), mesh.Pixel(2, 2));
            Assert.Equal([0.5f, 0.5f, 0.5f, 0.5f], mesh.Pixel(4, 2));
            Assert.Equal(mode == DrawDelta.DeltaMode.Off ? 0 : 1, counters.GetValueOrDefault("delta_held_fills"));
        }
    }

    // The same for a repeat that draws another index range: the fill makes its indices 0, so nothing is drawn.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ARepeatOfAnotherIndexRangeReadsTheFillItsPassHolds(bool aliased)
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        foreach (var mode in new[] { DrawRepeat.RepeatMode.Off, DrawRepeat.RepeatMode.On, DrawRepeat.RepeatMode.Verify })
        {
            using var modes = new DeltaModes(DrawDelta.DeltaMode.Off, mode);
            using var rig = CreateRig()!;
            rig.Host.DeferPassFills = true;
            var mesh = new StripeMesh(rig);
            var filled = rig.Memory.Allocate(0x10000, 0x10000);
            var view = rig.Memory.Allocate(0x10000, 0x10000);
            // Stripe 2's quad, until the fill lands.
            rig.Memory.Write<ushort>(filled, [8, 9, 10, 10, 9, 11]);
            if (aliased) rig.Memory.View = (view, filled, 0x10000);
            var pm4 = new ScenePm4();
            mesh.Registers(pm4, 1, 0, 0);
            mesh.Stripe(pm4, 0);
            rig.Submit(pm4);
            _ = DrawRepeat.TakeReport();
            _ = rig.Host.TakeDeferredFills();

            pm4 = new ScenePm4();
            mesh.Registers(pm4, 1, 0, 0);
            mesh.Stripe(pm4, 0);
            Fill(pm4, filled, 0);
            mesh.Stripe(pm4, 1);
            // The template's own range again, which its full path checked, then the filled one.
            mesh.Stripe(pm4, 1);
            pm4.DrawIndexed(aliased ? view : filled, 6, 6);
            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            var counters = TakeCounters($"index fill aliased={aliased} repeat={mode}");
            Output.WriteLine($"stripe 2: {string.Join(' ', mesh.Pixel(4, 2))}");
            Assert.Equal(1, rig.Host.TakeDeferredFills().Deferred);
            Assert.Equal([1f, 0f, 0f, 1f], mesh.Pixel(2, 2));
            Assert.NotEqual([1f, 0f, 0f, 1f], mesh.Pixel(4, 2));
            if (mode != DrawRepeat.RepeatMode.Off)
            {
                Assert.Equal(1, counters.GetValueOrDefault("held_fills"));
                Assert.Equal(1, counters[mode == DrawRepeat.RepeatMode.On ? "repeated" : "verified"]);
            }
        }
    }

    // Another thread's command arrives after the delta was checked: it is refused, and verify has nothing to compare.
    [Theory]
    [InlineData(DrawDelta.DeltaMode.On)]
    [InlineData(DrawDelta.DeltaMode.Verify)]
    public void ACommandOfAnotherThreadAfterTheCheckIsNoDifference(DrawDelta.DeltaMode mode)
    {
        using var modes = new DeltaModes(mode);
        using var rig = CreateRig();
        if (rig is null || ReplayOff) return;
        var mesh = new StripeMesh(rig);
        var pm4 = new ScenePm4();
        mesh.Programs(pm4, ConstantColor, DeltaUserData(rig, DeltaSource.Words, 0));
        mesh.Stripe(pm4, 0);
        rig.Submit(pm4);
        _ = DrawRepeat.TakeReport();
        var posted = 0;
        rig.Host.DrawDeltaProbe = () =>
        {
            posted++;
            var thread = new Thread(() => rig.Relay.TryPost(static () => { }));
            thread.Start();
            thread.Join();
        };
        pm4 = new ScenePm4();
        for (var stripe = 0; stripe < Stripes; stripe++)
        {
            if (stripe == 0) mesh.Programs(pm4, ConstantColor, DeltaUserData(rig, DeltaSource.Words, 0));
            else pm4.Shader(Sh.UserDataPs0, DeltaUserData(rig, DeltaSource.Words, stripe));
            mesh.Stripe(pm4, stripe);
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var counters = TakeCounters($"relay delta={mode}");
        for (var stripe = 0; stripe < Stripes; stripe++) Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2, 2));
        Assert.True(posted >= Stripes - 1, $"{posted} commands");
        Assert.Equal(0, counters["deltas"]);
        Assert.Equal(0, counters["delta_verified"]);
        if (mode == DrawDelta.DeltaMode.Verify) Assert.Equal(posted, counters["delta_verify_missed"]);
    }

    // Verify compares what a stage bound again leaves in its argument buffer: here the backing under a buffer moves after the
    // delta was described, so the full path binds other bytes.
    [Fact]
    public void VerifyStopsAtAnotherBufferOfAStageBoundAgain()
    {
        using var modes = new DeltaModes(DrawDelta.DeltaMode.Verify);
        using var rig = CreateRig();
        if (rig is null || ReplayOff) return;
        var mesh = new StripeMesh(rig);
        var (first, second) = (DeltaUserData(rig, DeltaSource.Buffer, 0), DeltaUserData(rig, DeltaSource.Buffer, 1));
        var view = rig.Memory.Allocate(0x10000, 0x10000);
        var other = rig.Memory.Allocate(0x10000, 0x10000);
        uint[] viewed = [.. Descriptors.Buffer(view, 16, 2), 0, 0];
        ScenePm4 Frame()
        {
            var pm4 = new ScenePm4();
            mesh.Programs(pm4, BufferColour, first);
            mesh.Stripe(pm4, 0);
            pm4.Shader(Sh.UserDataPs0, second);
            mesh.Stripe(pm4, 1);
            pm4.Shader(Sh.UserDataPs0, viewed);
            mesh.Stripe(pm4, 2);
            return pm4;
        }

        // The memo has every range by the third frame, and verify finds nothing.
        for (var frame = 0; frame < 3; frame++) rig.Submit(Frame());
        Assert.Empty(rig.Fatals);
        Assert.True(TakeCounters("warm")["delta_verified"] >= 3);

        var checks = 0;
        rig.Host.DrawDeltaProbe = () => checks++;
        rig.Host.PreparationProbe = () =>
        {
            if (checks == 2) rig.Memory.View = (view, other, 0x10000);
        };
        try
        {
            rig.Submit(Frame());
        }
        catch (Exception exception) when (rig.Fatals.Count != 0)
        {
            Output.WriteLine(exception.Message);
        }

        var fatal = Assert.Single(rig.Fatals);
        Assert.Contains("SHARPEMU_DRAW_DELTA=verify", fatal, StringComparison.Ordinal);
        Assert.Contains("BufferPointers", fatal, StringComparison.Ordinal);
    }

    // Two draws' buffers by turns: each delta is compared with the one before it, not with the last whole draw. Of strides 16
    // and 32 each has a pipeline variant once that is built, which a delta switches to.
    [Theory]
    [InlineData(0, 1)]
    [InlineData(1, 2)]
    public void BuffersThatComeBackAreBoundAgain(int first, int second)
    {
        if (CreateRig() is not { } probe || ReplayOff) return;
        probe.Dispose();
        foreach (var mode in AllDeltaModes)
        {
            using var modes = new DeltaModes(mode);
            using var rig = CreateRig()!;
            var mesh = new StripeMesh(rig);
            int[] indices = [first, second];
            var data = indices.Select(index => DeltaUserData(rig, DeltaSource.Buffer, index)).ToArray();
            for (var frame = 0; frame < 4; frame++)
            {
                _ = DrawRepeat.TakeReport();
                var before = rig.Host.BufferWordCounters;
                var pm4 = new ScenePm4();
                for (var stripe = 0; stripe < Stripes; stripe++)
                {
                    // The other way round in odd frames: a stale image does not pass.
                    var userData = data[(stripe + frame) % 2];
                    if (stripe == 0) mesh.Programs(pm4, BufferColour, userData);
                    else pm4.Shader(Sh.UserDataPs0, userData);
                    mesh.Stripe(pm4, stripe);
                }

                rig.Submit(pm4);
                Assert.Empty(rig.Fatals);
                for (var stripe = 0; stripe < Stripes; stripe++)
                {
                    Assert.Equal(DeltaColour(indices[(stripe + frame) % 2]), mesh.Pixel(stripe * 2, 2));
                }

                Assert.True(rig.Host.WaitForBufferWordVariants(TimeSpan.FromSeconds(30)));
                var after = rig.Host.BufferWordCounters;
                Output.WriteLine($"{mode} frame {frame}: built={after.Built} variant={after.DrawsVariant - before.DrawsVariant}");
                var counters = TakeCounters($"turns {first},{second} delta={mode} frame={frame}");
                if (frame == 3)
                {
                    Assert.Equal(first == 0 ? 1 : 2, after.Built);
                    Assert.Equal(Stripes, after.DrawsVariant - before.DrawsVariant);
                    if (mode == DrawDelta.DeltaMode.On) Assert.InRange(counters["deltas_rebound"], Stripes - 2, Stripes - 1);
                }
            }
        }
    }

    // A vertex program that fetches its vertices through the attribute and vertex buffer tables of user data 0-3, from its
    // vertex index plus user data 4: such a direct draw takes its base vertex from that word.
    private static readonly uint[] OffsetVertex =
    [
        0x4A0A0A0C,                // v_add_nc_u32_e32 v5, s12, v5
        0xF4080304, 0xFA000000,    // s_load_dwordx4 s[12:15], s[8:9], 0x0
        0x02020B08,                // v_cndmask_b32_e32 v1, v8, v5, vcc_lo
        0xE00C2000, 0x80031401,    // buffer_load_format_xyzw v[20:23], v1, s[12:15], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF80008CF, 0x17161514,    // exp pos0 v20, v21, v22, v23 done
        0xF800020F, 0x17161514,    // exp param0 v20, v21, v22, v23
        0xBF810000,                // s_endpgm
    ];

    // Stripe 0's indices for every stripe, whose base vertex alone differs: each first triangle is a delta, each second one a
    // repeat of it, which has the delta's base vertex and not the template's.
    [Fact]
    public void TheBaseVertexOfADirectDrawIsItsOwnUserDatas()
    {
        if (CreateRig() is not { } probe || ReplayOff) return;
        probe.Dispose();
        foreach (var mode in AllDeltaModes)
        {
            using var modes = new DeltaModes(mode);
            using var rig = CreateRig()!;
            var mesh = new StripeMesh(rig);
            var positions = mesh.Positions;
            var table = rig.Memory.Upload<uint>(Descriptors.Buffer(rig.Memory.Upload<float>(positions), 16, (uint)positions.Length / 4), 16);
            var attributes = rig.Memory.Upload<uint>([0u], 16);
            var resources = new ushort[11];
            Array.Fill(resources, (ushort)0xFFFF);
            (resources[8], resources[10]) = (0, 2);
            var vertex = rig.RegisterShader(OffsetVertex, [(4u << 16) | (20u << 8)], resources);
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                if (stripe == 0)
                {
                    mesh.Programs(pm4, vertex, [Descriptors.Lo(table), Descriptors.Hi(table), Descriptors.Lo(attributes), Descriptors.Hi(attributes), 0],
                        ConstantColor, DeltaUserData(rig, DeltaSource.Words, 3));
                }
                else
                {
                    pm4.Shader(Sh.UserDataGs0 + 4, (uint)stripe * 4);
                }

                mesh.Triangle(pm4, 0, 0);
                mesh.Triangle(pm4, 0, 1);
            }

            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            var counters = TakeCounters($"base vertex delta={mode}");
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                Assert.Equal(DeltaColour(3), mesh.Pixel(stripe * 2, 2));
                Assert.Equal(DeltaColour(3), mesh.Pixel((stripe * 2) + 1, 13));
            }

            Assert.Equal(Stripes, counters["repeated"]);
            if (mode == DrawDelta.DeltaMode.On) Assert.InRange(counters["deltas"], Stripes - 2, Stripes - 1);
            if (mode == DrawDelta.DeltaMode.Verify) Assert.InRange(counters["delta_verified"], Stripes - 2, Stripes - 1);
        }
    }

    // A delta counts the bindings of its textures that keep statistics (T# MIP_STATS_ENABLE), as the full path does.
    [Fact]
    public void ADeltaCountsTheMipStatisticsOfItsTextures()
    {
        if (CreateRig() is not { } probe || ReplayOff) return;
        probe.Dispose();
        const uint slot = 0x5B;
        var latch = typeof(MipStatistics).GetField("s_titleUsesCounters", BindingFlags.Static | BindingFlags.NonPublic)!;
        var latched = latch.GetValue(null);
        try
        {
            foreach (var mode in AllDeltaModes)
            {
                using var modes = new DeltaModes(mode);
                using var rig = CreateRig()!;
                var mesh = new StripeMesh(rig);
                var texture = TextureData(rig, 0);
                texture[5] |= 1u << 25;
                texture[6] = slot;
                for (var frame = 0; frame < 2; frame++)
                {
                    _ = TakeBindings();
                    _ = DrawRepeat.TakeReport();
                    var pm4 = new ScenePm4();
                    for (var stripe = 0; stripe < Stripes; stripe++)
                    {
                        // The last four words are read by nothing.
                        uint[] userData = [.. texture, (uint)stripe, 0, 0, 0];
                        if (stripe == 0) mesh.Programs(pm4, ScenePrograms.SampledTexture, userData);
                        else pm4.Shader(Sh.UserDataPs0, userData);
                        mesh.Stripe(pm4, stripe);
                    }

                    rig.Submit(pm4);
                    Assert.Empty(rig.Fatals);
                }

                var counters = TakeCounters($"mips delta={mode}");
                Assert.Equal((uint)Stripes, TakeBindings());
                if (mode == DrawDelta.DeltaMode.On) Assert.InRange(counters["deltas"], Stripes - 2, Stripes - 1);
            }
        }
        finally
        {
            latch.SetValue(null, latched);
        }

        static uint TakeBindings()
        {
            var report = new byte[MipStatistics.ReportBytes];
            Assert.True(MipStatistics.Shared.TryWriteReport(report));
            return (BitConverter.ToUInt32(report, (int)(MipStatistics.FirstCounterOffset + (slot * 8))) & 0xFFFFFF) >> 16;
        }
    }
}
