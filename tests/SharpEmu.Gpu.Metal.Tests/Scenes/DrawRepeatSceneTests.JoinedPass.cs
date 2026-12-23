// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

public sealed partial class DrawRepeatSceneTests
{
    // A run of depth-only draws joined to the open colour pass draws with the pipeline made for that pass. A commit in
    // the full path of the second draw (the GPU ran dry) leaves it a pass of its own, and its own pipeline: that is the
    // place the state is encoded in, not a difference between the repeat and the full path.
    [Fact]
    public void ACommitBeforeAJoinedDepthOnlyDrawIsNoDifference()
    {
        using var repeat = new RepeatMode(DrawRepeat.RepeatMode.Verify);
        using var rig = CreateRig();
        if (rig is null) return;
        // The pipeline a joined draw takes is built before the draw, not on a background thread.
        rig.Host.AsynchronousGraphics = false;
        rig.Host.CommitWhenGpuDry = true;
        rig.Host.AssumeGpuBusy = true;
        rig.Host.GpuDryMinCommands = 1;
        rig.Host.GpuDryMinTicks = 0;
        rig.Host.GpuDrySplitPercent = 0;
        var depth = rig.Memory.Allocate(0x20000, 0x10000);
        var mesh = new StripeMesh(rig);
        mesh.Depth(depth, CompareFunc.Always, write: true);
        var joined = 0L;
        rig.Host.DrawRepeatProbe = () =>
        {
            joined += rig.Host.TakeDepthOnlyJoins().Joined;
            rig.Host.AssumeGpuBusy = false;
        };
        _ = rig.Host.TakeGpuDryCommits();
        _ = rig.Host.TakeDepthOnlyJoins();
        var pm4 = new ScenePm4();
        mesh.Registers(pm4, 1, 0, 0);
        mesh.Stripe(pm4, 7);
        mesh.DepthOnlyRegisters(pm4, depth);
        mesh.Stripe(pm4, 0);
        mesh.Stripe(pm4, 1);
        mesh.Stripe(pm4, 2);
        // Green where the depth is the depth-only draws' own: stripes 0 to 2, not 3.
        mesh.Depth(depth, CompareFunc.Equal, write: false);
        mesh.Registers(pm4, 0, 1, 0);
        for (var stripe = 0; stripe < 4; stripe++)
        {
            mesh.Stripe(pm4, stripe);
        }

        rig.Submit(pm4);
        var commits = rig.Host.TakeGpuDryCommits().Commits;
        var counters = TakeCounters($"a commit under a joined draw: joined={joined} commits={commits}");
        Assert.Empty(rig.Fatals);
        Assert.True(joined >= 1, "the first depth-only draw did not join the colour pass");
        Assert.True(commits >= 1, "no command buffer was committed");
        Assert.True(counters.GetValueOrDefault("verified_apart") >= 1, "no repeat was compared across a commit");
        Assert.Equal([true, true, true, false], Enumerable.Range(0, 4).Select(stripe => mesh.Pixel(stripe * 2)[1] == 1f));
        Assert.Equal(1f, mesh.Pixel(14, 15)[0]);
    }
}
