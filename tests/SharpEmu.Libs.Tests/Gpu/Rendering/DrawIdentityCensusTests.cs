// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using static SharpEmu.Libs.Gpu.Rendering.DrawIdentityCensus;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

public sealed class DrawIdentityCensusTests
{
    private static DrawFact Fact(ulong seed = 1) => new()
    {
        Target = seed, Pipeline = seed + 1, Images = seed + 2, Geometry = seed + 3, Addresses = seed + 4, UserData = seed + 5,
        ConstantBytes = seed + 6, OtherBytes = seed + 7, VertexBytes = seed + 8, IndexBytes = seed + 9,
    };

    [Fact]
    public void ClassifyTakesTheWorstDifference()
    {
        var before = Fact();
        Assert.Equal(DrawClass.Identical, Classify(Fact(), in before, out _));
        Assert.Equal(DrawClass.Target, Classify(Fact() with { Target = 99, Pipeline = 99, ConstantBytes = 99 }, in before, out _));
        Assert.Equal(DrawClass.Pipeline, Classify(Fact() with { Pipeline = 99, Images = 99 }, in before, out _));
        Assert.Equal(DrawClass.Images, Classify(Fact() with { Images = 99, Geometry = 99 }, in before, out _));
        Assert.Equal(DrawClass.Geometry, Classify(Fact() with { Geometry = 99, ConstantBytes = 99 }, in before, out _));

        Assert.Equal(DrawClass.Contents, Classify(Fact() with { ConstantBytes = 99, Addresses = 99 }, in before, out var kinds));
        Assert.Equal(ContentKinds.Constant, kinds);
        Assert.Equal(DrawClass.Contents, Classify(Fact() with { VertexBytes = 99, IndexBytes = 99 }, in before, out kinds));
        Assert.Equal(ContentKinds.Vertex | ContentKinds.Index, kinds);
    }

    [Fact]
    public void UserDataIsAConstantUnlessARangeMovedWithIt()
    {
        var before = Fact();
        Assert.Equal(DrawClass.Contents, Classify(Fact() with { UserData = 99 }, in before, out var kinds));
        Assert.Equal(ContentKinds.UserData, kinds);
        Assert.Equal(DrawClass.Relocated, Classify(Fact() with { UserData = 99, Addresses = 99 }, in before, out kinds));
        Assert.Equal(ContentKinds.None, kinds);
        Assert.Equal(DrawClass.Relocated, Classify(Fact() with { Addresses = 99 }, in before, out _));
    }

    [Fact]
    public void PassesMatchByTargetAddressesAndOccurrenceNotPosition()
    {
        var census = new DrawIdentityCensus();
        // Frame 1: pass A (2 draws), pass B (1 draw).
        census.NoteDrawForTest(1, 0xA, Fact());
        census.NoteDrawForTest(1, 0xA, Fact(10));
        census.NoteDrawForTest(2, 0xB, Fact(20));
        Assert.Equal("", census.CloseFrameForTest());

        // Frame 2: a new pass C is inserted first; A repeats exactly, B's draw moved a constant pointer.
        census.NoteDrawForTest(3, 0xC, Fact(30));
        census.NoteDrawForTest(4, 0xA, Fact());
        census.NoteDrawForTest(4, 0xA, Fact(10));
        census.NoteDrawForTest(5, 0xB, Fact(20) with { Addresses = 77 });
        var report = census.CloseFrameForTest();

        Assert.Contains("draws/frame=4 ", report);
        Assert.Contains("identical:50.0/2,", report);
        Assert.Contains("relocated:25.0/1,", report);
        Assert.Contains("none:25.0/1 ", report);
        Assert.Contains("passes/frame matched=2.0 ", report);
        // A repeats under every set; B only under the sets that admit a relocation.
        Assert.Contains("repeat(passes/draws/%draws)=identical:1.0/2/50.0,le_contents:1.0/2/50.0,le_relocated:2.0/3/75.0,identical_or_relocated:2.0/3/75.0", report);
    }

    [Fact]
    public void ALongerPassDoesNotRepeatAndItsExtraDrawHasNoCounterpart()
    {
        var census = new DrawIdentityCensus();
        census.NoteDrawForTest(1, 0xA, Fact());
        census.CloseFrameForTest();
        census.NoteDrawForTest(2, 0xA, Fact());
        census.NoteDrawForTest(2, 0xA, Fact(5));
        var report = census.CloseFrameForTest();
        Assert.Contains("identical:50.0/1,", report);
        Assert.Contains("none:50.0/1 ", report);
        Assert.Contains("same_count=0.0 ", report);
        Assert.Contains("repeat(passes/draws/%draws)=identical:0.0/0/0.0", report);
    }

    [Fact]
    public void AnOpBeforeThePassesFirstDrawBelongsToThatPass()
    {
        var census = new DrawIdentityCensus();
        census.NoteOpForTest(1, (int)ResolvedDrawKind.ClearColorTargets);
        census.NoteDrawForTest(1, 0xA, Fact());
        census.CloseFrameForTest();
        census.NoteDrawForTest(2, 0xA, Fact());
        var report = census.CloseFrameForTest();
        Assert.Contains("ops_same=0.0 ", report);

        census.NoteOpForTest(3, (int)ResolvedDrawKind.ClearColorTargets);
        census.NoteDrawForTest(3, 0xA, Fact());
        census.CloseFrameForTest();
        census.NoteOpForTest(4, (int)ResolvedDrawKind.ClearColorTargets);
        census.NoteDrawForTest(4, 0xA, Fact());
        report = census.CloseFrameForTest();
        Assert.Contains("ops_same=1.0 ", report);
    }

    [Fact]
    public void APassAlternatingBetweenFramesIsFoundInFrameNMinus2()
    {
        var census = new DrawIdentityCensus();
        census.NoteDrawForTest(1, 0xA, Fact());
        census.CloseFrameForTest();
        census.NoteDrawForTest(2, 0xB, Fact());
        census.CloseFrameForTest();
        census.NoteDrawForTest(3, 0xA, Fact());
        var report = census.CloseFrameForTest();
        Assert.Contains("from_n_minus_2=1.0(1 draws)", report);
    }

    [Fact]
    public void FrameWideViewsMatchByIndexAndByContentKey()
    {
        var census = new DrawIdentityCensus();
        // Frame 1: draws X Y Z in one pass.
        census.NoteDrawForTest(1, 0xA, Fact(100));
        census.NoteDrawForTest(1, 0xA, Fact(200));
        census.NoteDrawForTest(1, 0xA, Fact(300));
        census.CloseFrameForTest();
        // Frame 2: the same draws in another order, split over two passes (Z's constants moved).
        census.NoteDrawForTest(2, 0xA, Fact(300) with { Addresses = 7 });
        census.NoteDrawForTest(3, 0xB, Fact(100));
        census.NoteDrawForTest(3, 0xB, Fact(200));
        var report = census.CloseFrameForTest();
        // By index: Z vs X, X vs Y, Y vs Z all differ in their target first.
        Assert.Contains("frame_pos(%)=identical:0.0,contents:0.0,relocated:0.0,geometry:0.0,images:0.0,pipeline:0.0,target:100.0,", report);
        // By key every draw finds its counterpart.
        Assert.Contains("keyed(%)=identical:66.7,contents:0.0,relocated:33.3,", report);
        Assert.Contains("pass_starts_same=50.0%", report);
    }

    [Fact]
    public void PipelineDifferencesAreBrokenDownAndRunsAreCounted()
    {
        var census = new DrawIdentityCensus();
        for (var index = 0; index < 10; index++)
        {
            census.NoteDrawForTest(1, 0xA, Fact((ulong)index * 100));
        }

        census.CloseFrameForTest();
        for (var index = 0; index < 10; index++)
        {
            var fact = Fact((ulong)index * 100);
            census.NoteDrawForTest(2, 0xA, index == 9 ? fact with { Pipeline = 1, Dynamic = 5 } : fact);
        }

        var report = census.CloseFrameForTest();
        Assert.Contains("pipeline_by/frame=handle:0,programs:0,dynamic:1,layout:0", report);
        Assert.Contains("runs_le_relocated(%draws)=ge8:90.0,ge64:0.0", report);
    }

    [Fact]
    public void RangeBytesAreHashedOncePerFrameAndFollowTheContents()
    {
        var host = new RecordingRenderHost();
        var census = new DrawIdentityCensus();
        var address = RecordingRenderHost.MemoryBase + 0x1000;
        host.WriteGuest(address, [1, 2, 3, 4]);
        var truncated = false;
        var first = census.HashRange(host, address, 4, ref truncated);
        Assert.Equal(first, census.HashRange(host, address, 4, ref truncated));
        host.WriteGuest(address + 0x100, [1, 2, 3, 4]);
        census.CloseFrameForTest();
        Assert.Equal(first, census.HashRange(host, address + 0x100, 4, ref truncated));
        host.WriteGuest(address, [1, 2, 3, 5]);
        Assert.NotEqual(first, census.HashRange(host, address, 4, ref truncated));
        Assert.False(truncated);
        Assert.Equal(0ul, census.HashRange(host, 0, 4, ref truncated));
    }
}
