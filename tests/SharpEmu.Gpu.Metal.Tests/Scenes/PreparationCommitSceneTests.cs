// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A draw or dispatch is encoded into the submission its resources were taken in (MetalRenderHost.PreparationCommits.cs):
/// one that is not is counted by what committed in between, and the first few are error lines.
/// </summary>
public sealed class PreparationCommitSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Side = 32;

    private static SceneVertex[] Quad()
    {
        static SceneVertex V(float x, float y) => SceneVertex.At(x, y, 0.5f, 0, 1, 0, 1);
        return [V(-1, -1), V(1, -1), V(-1, 1), V(-1, 1), V(1, -1), V(1, 1)];
    }

    private static void Draw(SceneRig rig)
    {
        var target = rig.ColorTarget(Side, Side);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, new SceneState(Side, Side).ColorTarget(0, target, Side, Side), Quad());
        rig.Submit(pm4);
    }

    private static void Dispatch(SceneRig rig)
    {
        var words = rig.Memory.Allocate(256, 0x100);
        rig.Memory.Write(words, new byte[256]);
        var pm4 = new ScenePm4();
        rig.Dispatch(pm4, ComputeScenePrograms.AtomicAdd, Descriptors.Buffer(words, 4, 4, 20), 1);
        rig.Submit(pm4);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ACommitBetweenPreparingAndEncodingIsReported(bool dispatch)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var lines = new StringWriter();
        rig.Host.ErrorLines = lines;
        Action<SceneRig> record = dispatch ? Dispatch : Draw;
        var prepared = 0;
        rig.Host.ResourcesPreparedForTest = () => prepared++;

        record(rig);
        record(rig);
        Assert.True(prepared >= 2, "nothing was prepared");
        Assert.Equal(0, rig.Host.EncodedAfterCommit);
        Assert.DoesNotContain("is encoded into submission", lines.ToString());

        rig.Host.ResourcesPreparedForTest = () => rig.Host.FlushCommandBuffer(MetalRenderHost.MetalFlushCause.Budget);
        for (var round = 1; round <= 6; round++)
        {
            record(rig);
            Assert.Equal(round, rig.Host.EncodedAfterCommit);
        }

        var reported = lines.ToString().Split('\n').Where(line => line.Contains("is encoded into submission", StringComparison.Ordinal)).ToArray();
        Assert.Equal(4, reported.Length);
        Assert.All(reported, line => Assert.Contains(dispatch ? "A dispatch is" : "A draw is", line));
        Assert.All(reported, line => Assert.Contains("cause=Budget", line));
        // Stacks are only taken once there is something to report, so the first line has none and the next ones do.
        Assert.Contains("not kept", reported[0]);
        Assert.All(reported[1..], line => Assert.DoesNotContain("not kept", line));
        Assert.Contains(nameof(ACommitBetweenPreparingAndEncodingIsReported), lines.ToString());
        Assert.Empty(rig.Fatals);
    }

    // Between two draws a commit is what the host does all the time.
    [Fact]
    public void ACommitBetweenTwoDrawsIsNotReported()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.PreparationProbe = () => rig.Host.FlushCommandBuffer(MetalRenderHost.MetalFlushCause.Budget);

        Draw(rig);
        Dispatch(rig);
        Draw(rig);

        Assert.Equal(0, rig.Host.EncodedAfterCommit);
        Assert.Empty(rig.Fatals);
    }
}
