// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Libs.Gpu.Images;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// When the LOD statistics counters are in the pipelines: from the moment the title can read them (MipStatistics.TitleUsesCounters),
/// not for a texture that only carries MIP_STATS_ENABLE. The draws sample level 0 of such a texture once per pixel.
/// </summary>
public sealed class LodStatisticsSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;
    private const uint Slot = 0x21;
    private const uint Texel = 0xFF336699;
    private const uint GetLodStats = 0x8E;
    private const uint IndirectBuffer = 0x3F;
    private const uint ResetCounters = 1u << 18;
    private static readonly FieldInfo Latch =
        typeof(MipStatistics).GetField("s_titleUsesCounters", BindingFlags.Static | BindingFlags.NonPublic)!;

    // MRT0 = the texture of the T# in s[0:7] with the S# in s[8:11] at PARAM0.xy.
    private static readonly uint[] Sample =
    [
        0xBEFC0310, 0xC8080000, 0xC8090001, 0xC80C0100, 0xC80D0101, 0xF0800F08, 0x00400802, 0xBF8C3F70,
        0xF800180F, 0x0B0A0908, 0xBF810000,
    ];

    private sealed class World
    {
        private readonly SceneRig _rig;
        private readonly ulong _color;
        private readonly ulong _depth;
        private readonly ulong _report;
        private readonly uint[] _userData;
        private readonly uint _samplesLog2;

        internal World(SceneRig rig, uint samplesLog2)
        {
            (_rig, _samplesLog2) = (rig, samplesLog2);
            _color = rig.ColorTarget(Size, Size);
            _depth = rig.Memory.Allocate(0x100000, 0x10000);
            _report = rig.Memory.Allocate(MipStatistics.ReportBytes, 0x1000);
            var texels = new uint[Size * Size];
            Array.Fill(texels, Texel);
            var texture = Descriptors.Texture(rig.LinearImage(Size, Size, 4, System.Runtime.InteropServices.MemoryMarshal.AsBytes(texels.AsSpan())),
                56, Size, Size);
            texture[5] |= 1u << 25;
            texture[6] = Slot;
            _userData = [.. texture, .. Descriptors.Sampler()];
        }

        internal uint[] Draw()
        {
            var state = new SceneState(Size, Size).ColorTarget(0, _color, Size, Size)
                .DepthTarget(_depth, Size, Size, zFormat: 3).DepthControl(true, true, CompareFunc.Always);
            state.Context[Cx.DbZInfo] |= _samplesLog2 << 2;
            state.Context[Cx.PaScAaConfig] = _samplesLog2 | (_samplesLog2 << 4);
            var pm4 = new ScenePm4();
            _rig.DrawMesh(pm4, state, SceneDraws.TexturedQuad(), Sample, _userData);
            _rig.Submit(pm4);
            Assert.Empty(_rig.Fatals);
            return _rig.ReadImage<uint>(_color, Size, Size);
        }

        internal (uint Clamped, uint Unclamped, uint Finest) Ask(int queue = 0, bool indirect = false)
        {
            var pm4 = new ScenePm4().Packet(GetLodStats, MipStatistics.ReportBytes, (uint)_report, (uint)(_report >> 32), ResetCounters);
            if (indirect)
            {
                var words = pm4.ToArray();
                var address = _rig.Memory.Upload<uint>(words, 256);
                pm4 = new ScenePm4().Packet(IndirectBuffer, (uint)address, (uint)(address >> 32), (uint)words.Length);
            }

            _rig.Submit(pm4.ToArray(), queue);
            Assert.Empty(_rig.Fatals);
            var counter = _rig.Read<uint>(_report + MipStatistics.FirstCounterOffset + (Slot * 8), 2);
            return (counter[0] & 0xFFFFFF, counter[1] & 0xFFFFFF, counter[1] >> 24);
        }

        internal (uint Finest, uint Clamped, uint Unclamped) Bank()
        {
            var bank = _rig.Host.LodStatisticsBank;
            const int entries = (int)MipStatistics.CounterWords;
            return (bank[(int)Slot], bank[entries + (int)Slot], bank[(2 * entries) + (int)Slot]);
        }
    }

    // A title that never asks has no counters in its pipelines, so Metal has no atomics to shade every sample for; its
    // picture is the one it has with them.
    [Theory]
    [InlineData(0u)]
    [InlineData(1u)]
    public void ATitleThatNeverAsksDrawsTheSamePictureWithoutCounters(uint samplesLog2)
    {
        var latched = Latch.GetValue(null);
        try
        {
            Latch.SetValue(null, 0);
            using var without = CreateRig();
            if (without is null) return;
            var never = new World(without, samplesLog2);
            var picture = never.Draw();
            Assert.False(MipStatistics.TitleUsesCounters);
            Assert.Equal((uint.MaxValue, 0u, 0u), never.Bank());
            Assert.All(picture, static pixel => Assert.Equal(Texel, pixel));

            Latch.SetValue(null, 1);
            using var with = CreateRig()!;
            var asks = new World(with, samplesLog2);
            Assert.Equal(picture, asks.Draw());
            var (finest, clamped, unclamped) = asks.Bank();
            Output.WriteLine($"samples={1u << (int)samplesLog2} finest={finest} clamped={clamped} unclamped={unclamped}");
            Assert.Equal((0u, 0u), (finest, clamped));
            Assert.True(unclamped >= Size * Size, $"{unclamped} samples counted");
        }
        finally
        {
            Latch.SetValue(null, latched);
        }
    }

    // A title whose modules link the functions is counted from its first draw on. One whose packet comes unannounced, from
    // whatever queue or buffer, gets the bound-slot answer once, for the draws before it, and exact counts from there on.
    [Theory]
    [InlineData(true, 0, false)]
    [InlineData(false, 0, false)]
    [InlineData(false, 0, true)]
    [InlineData(false, 0x20, false)]
    public void ATitleThatAsksReadsExactCounts(bool linked, int queue, bool indirect)
    {
        var latched = Latch.GetValue(null);
        try
        {
            Latch.SetValue(null, linked ? 1 : 0);
            using var rig = CreateRig();
            if (rig is null) return;
            var world = new World(rig, samplesLog2: 0);
            _ = world.Draw();
            var first = world.Ask(queue, indirect);
            Output.WriteLine($"first report {first}");
            Assert.True(MipStatistics.TitleUsesCounters);
            Assert.Equal(0u, first.Finest);
            if (linked) Assert.Equal((0u, Size * Size, 0u), first);

            _ = world.Draw();
            _ = world.Draw();
            Assert.Equal((0u, 2 * Size * Size, 0u), world.Ask(queue, indirect));
            Assert.Equal((0u, 0u, MipStatistics.NoMipSampled), world.Ask(queue, indirect));
        }
        finally
        {
            Latch.SetValue(null, latched);
        }
    }
}
