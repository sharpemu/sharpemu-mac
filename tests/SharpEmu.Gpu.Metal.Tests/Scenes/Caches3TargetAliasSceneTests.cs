// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Upstream's kept colour/depth target pair (GuestImageCache.KeepsTargetAliasApart / NewerKeptAlias, 3b5896ee4): a
/// colour target and a depth target over the same memory, written in turn, are read as the one the GPU wrote last. Metal
/// keeps no pair; it publishes the newer writer through guest memory (alias runs). Here a Z32F depth surface and an R32F
/// colour target share their memory, each draw fills the whole surface with one value, and a texture over that memory is
/// sampled after every write. Both use the 64KB_Z_X swizzle, so the bytes of one are the texels of the other.
/// </summary>
public sealed class Caches3TargetAliasSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 64;

    [Fact]
    public void ADepthAndAColourTargetInOneMemoryAreSampledAsTheNewestWriter()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var depth = new DepthRig(rig, Size, Size, zFormat: 3);
        var reads = new List<(string Step, float Expected, Func<float[]> Read)>();

        void DepthWrite(float z)
        {
            depth.Draw(depth.State().DepthControl(true, true, CompareFunc.Always), depth.Full(z, 0, 0, 1));
            reads.Add(($"depth {z}", z, depth.QueueDepthReadback()));
        }

        void ColourWrite(float value)
        {
            var state = new SceneState(Size, Size).ColorTarget(0, depth.Depth, Size, Size, format: 4, numberType: 7, tileMode: 24);
            rig.DrawMesh(depth.Pm4, state, depth.Full(0.5f, value, 0, 0));
            reads.Add(($"colour {value}", value, depth.QueueDepthReadback()));
        }

        DepthWrite(0.25f);
        ColourWrite(0.75f);
        DepthWrite(0.5f);
        ColourWrite(0.125f);
        ColourWrite(0.375f);
        DepthWrite(0.625f);
        rig.Submit(depth.Pm4);

        Assert.Empty(rig.Fatals);
        foreach (var (step, expected, read) in reads)
        {
            var texels = read();
            Assert.True(texels.All(value => value == expected),
                $"after the {step} write: {texels.Count(value => value == expected)}/{texels.Length} texels read {expected}, first {texels[0]}");
        }
    }
}
