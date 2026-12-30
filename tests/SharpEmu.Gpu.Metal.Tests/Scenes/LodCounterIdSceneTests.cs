// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using System.Reflection;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A draw counts its samples into the LOD counter its T# names now. A texture streamer gives the 256 counter ids to other
/// textures after every GET_LOD_STATS report, so the same program and texture come back with another id, or with
/// MIP_STATS_ENABLE clear, and nothing else changed: the materialization they hit was built with the old id.
/// </summary>
public sealed class LodCounterIdSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Rgba8 = 56;
    private const uint Edge = 16;
    private const uint TargetSize = 32;
    private const uint Pixels = TargetSize * TargetSize;
    private const uint Enable = ResourceSnapshot.MipStatisticsEnableWordMask;

    // The counter of each draw; null is a T# with MIP_STATS_ENABLE clear, whose id word still names one.
    private static readonly uint?[][] Windows =
    [
        [0x21, 0x5B, null, 0x10],
        [0x10, null, 0x21, 0x77],
        [null, 0x77, 0x77, 0x5B],
    ];

    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void EveryDrawCountsIntoTheIdItsTextureHoldsNow(bool current, bool packets)
    {
        var (recorded, ids) = (ResourceMaterializer.RecordMipStatistics, LiveSwitches.LodCurrentIds.Value);
        var latch = typeof(MipStatistics).GetField("s_titleUsesCounters", BindingFlags.Static | BindingFlags.NonPublic)!;
        var latched = latch.GetValue(null);
        try
        {
            ResourceMaterializer.RecordMipStatistics = true;
            // The first pipeline already carries the counters.
            latch.SetValue(null, 1);
            using var rig = CreateRig();
            if (rig is null) return;
            ResourceMaterializer.RecordMipStatistics = true;
            LiveSwitches.LodCurrentIds.SetNow(current ? 1 : 0);
            rig.Host.DrawPacketsEnabled = packets;
            var image = rig.ColorTarget(Edge, Edge, 4);
            rig.Memory.Write<uint>(image, Enumerable.Repeat(0xFF336699u, (int)(Edge * Edge)).ToArray());
            var target = rig.ColorTarget(TargetSize, TargetSize, 16, 0);
            var vertexProgram = rig.Program(ScenePrograms.FetchVertex);
            var pixelProgram = rig.Program(ScenePrograms.SampledTexture);
            var mesh = rig.UploadMesh(SceneDraws.TexturedQuad());
            var misplaced = 0;
            foreach (var window in Windows)
            {
                ClearBank(rig.Host);
                var pm4 = new ScenePm4();
                foreach (var id in window)
                {
                    var texture = Descriptors.Texture(image, Rgba8, Edge, Edge).ToArray();
                    texture[5] = (texture[5] & ~Enable) | (id is null ? 0 : Enable);
                    texture[6] = (texture[6] & ~0xFFu) | (id ?? 0x33);
                    new SceneState(TargetSize, TargetSize)
                        .ColorTarget(0, target, TargetSize, TargetSize, format: 14, numberType: 7)
                        .VertexShader(vertexProgram, mesh)
                        .PixelShader(pixelProgram, [.. texture, .. Descriptors.Sampler()])
                        .Emit(pm4);
                    pm4.NumInstances(1);
                    pm4.DrawAuto(6);
                }

                rig.Submit(pm4);
                _ = rig.Read<uint>(target, 4);
                Assert.Empty(rig.Fatals);
                var counts = Counts(rig.Host);
                Output.WriteLine(string.Join(' ', counts.Select((count, id) => (count, id)).Where(entry => entry.count != 0)
                    .Select(entry => $"0x{entry.id:X2}={entry.count}")));
                for (var id = 0; id < counts.Length; id++)
                {
                    var expected = (uint)window.Count(drawn => drawn == (uint)id) * Pixels;
                    if (current) Assert.Equal((id, expected), (id, counts[id]));
                    else misplaced += counts[id] == expected ? 0 : 1;
                }
            }

            // Without the fix the draws do count into old ids, so this scene goes through the cached words.
            Assert.Equal(!current, misplaced != 0);
        }
        finally
        {
            ResourceMaterializer.RecordMipStatistics = recorded;
            LiveSwitches.LodCurrentIds.SetNow(ids);
            latch.SetValue(null, latched);
        }
    }

    [Fact]
    public void TheShaderDataNamesTheSnapshotsCounterOverTheCachedWords()
    {
        // No device: a hit's words are those of the draw that built the entry (id 0x21, counting).
        uint[] words = [0x100000, 0x280u << 8, 0, 3u << 12, 0, Enable, 0x21, 0];
        uint Field(uint[]? statistics)
        {
            var info = new ShaderResourceInfo { Images = [new() { MipStatistics = true }] };
            var resources = new SpecializedResourceInfo { Info = info };
            var layout = new BindingLayout { MipStatisticsCount = 1 };
            var program = new ShaderProgramInfo { Stage = ShaderStageKind.Pixel, Resources = resources, Bindings = layout };
            var snapshot = new ResourceSnapshot { Images = [words], MipStatistics = statistics };
            var shaderData = new uint[layout.ShaderDataDwordCount];
            Assert.True(MetalRenderHost.WriteStageShaderData(shaderData, program, layout, info, snapshot, 0));
            return shaderData[layout.MipStatisticsDword];
        }

        const uint levels = (3u << 8) | (0x280u << 16);
        Assert.Equal(0x21u | levels, Field(null));
        Assert.Equal(0x21u | levels, Field([ResourceSnapshot.NoMipStatistics]));
        Assert.Equal(0x5Bu | levels, Field([ResourceSnapshot.MipStatisticsOf(Enable, 0x5B)]));
        Assert.Equal(MipStatistics.NoCounterField, Field([ResourceSnapshot.MipStatisticsOf(0, 0x5B)]));
        words[5] = 0;
        Assert.Equal(0x5Bu | levels, Field([ResourceSnapshot.MipStatisticsOf(Enable, 0x5B)]));
    }

    private static void ClearBank(MetalRenderHost host)
    {
        var bank = host.LodStatisticsBank;
        bank[..(int)MipStatistics.CounterWords].Fill(uint.MaxValue);
        bank[(int)MipStatistics.CounterWords..].Clear();
    }

    // Every sample of a slot, clamped or not: the quad magnifies the texture.
    private static uint[] Counts(MetalRenderHost host)
    {
        var bank = host.LodStatisticsBank;
        var counts = new uint[MipStatistics.SlotCount];
        for (var id = 0; id < counts.Length; id++)
        {
            counts[id] = bank[(int)MipStatistics.CounterWords + id] + bank[(2 * (int)MipStatistics.CounterWords) + id];
        }

        return counts;
    }
}
