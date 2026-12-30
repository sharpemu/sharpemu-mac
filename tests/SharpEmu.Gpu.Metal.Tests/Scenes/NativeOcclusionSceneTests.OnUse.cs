// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// The counts of render passes are added up from the guest's first use of a counter on (OcclusionSumsOnUse).
public sealed partial class NativeOcclusionSceneTests
{
    // Three passes count and nobody asks: no pass is followed by a sum. Then a query over two passes has the samples it has
    // with every pass added up from the start, and the pictures are the same.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PassesAreAddedUpOnlyFromTheFirstDumpOnAndAQueryCountsTheSame(bool onUse)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        rig.Host.OcclusionSumsOnUse = onUse;
        var targets = new[] { rig.ColorTarget(Size, Size), rig.ColorTarget(Size, Size), rig.ColorTarget(Size, Size) };
        var unasked = new ScenePm4();
        foreach (var target in targets) CountedQuad(rig, unasked, target, 1, 0);
        rig.Submit(unasked);
        Assert.Equal(onUse ? 0 : 3, rig.Host.NativeOcclusionTotals.Reductions);
        Assert.Equal(onUse ? 3 : 0, rig.Host.OcclusionPassesNotSummed);

        var query = Query(rig);
        var asked = new ScenePm4();
        CountedQuad(rig, asked, targets[0], 0, 1);
        Dump(asked, query);
        CountedQuad(rig, asked, targets[0], 1, 0);
        CountedQuad(rig, asked, targets[1], 0, 1);
        Dump(asked, query + 8);
        rig.Submit(asked);
        Assert.Equal(2UL * Size * Size, Delta(rig, query));
        Assert.Equal(onUse ? 3 : 0, rig.Host.OcclusionPassesNotSummed);
        Assert.Equal(0xFF0000FFu, SceneDraws.Pixel(rig.ReadImage(targets[0], Size, Size), Size, Size / 2, Size / 2));
        Assert.Equal(0xFF00FF00u, SceneDraws.Pixel(rig.ReadImage(targets[1], Size, Size), Size, Size / 2, Size / 2));
        Assert.Equal(0xFF0000FFu, SceneDraws.Pixel(rig.ReadImage(targets[2], Size, Size), Size, Size / 2, Size / 2));
    }

    // A reset is a use too: what is drawn after it is in the running count.
    [Fact]
    public void AResetStartsTheCounter()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.NativeOcclusionEnabled = true;
        rig.Host.OcclusionSumsOnUse = true;
        var target = rig.ColorTarget(Size, Size);
        var before = new ScenePm4();
        CountedQuad(rig, before, target, 1, 0);
        rig.Submit(before);
        Assert.True(rig.Host.ResetOcclusionCounter(0));
        var after = new ScenePm4();
        CountedQuad(rig, after, target, 0, 1);
        rig.Submit(after);
        Assert.True(rig.Host.TryReadOcclusionCounter(0, out var count));
        Assert.Equal((ulong)Size * Size, count);
    }

    [Fact]
    public void AddingUpOnUseFollowsItsLiveSwitch()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var live = LiveSwitches.OcclusionSumsOnUse;
        var previous = live.Value;
        try
        {
            foreach (var mode in new[] { 0, 1 })
            {
                live.SetNow(mode);
                Assert.Equal(mode != 0, rig.Host.OcclusionSumsOnUse);
            }
        }
        finally
        {
            live.SetNow(previous);
        }
    }

    private static void CountedQuad(SceneRig rig, ScenePm4 pm4, ulong target, float red, float green)
    {
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        state.Context[Cx.DbCountControl] = 1u << 8;
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, red, green, 0));
    }
}
