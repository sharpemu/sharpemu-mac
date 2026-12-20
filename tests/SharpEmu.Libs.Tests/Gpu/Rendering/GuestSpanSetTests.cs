// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// DispatchChain's group checks ask sorted, merged span sets (GuestSpanSet) instead of walking every span of the group:
// the answers must be the walk's exactly (SHARPEMU_DISPATCH_CHAIN_SPAN_SETS).
[Collection(SchedulingStateCollection.Name)]
public sealed class GuestSpanSetTests
{
    private static bool Walk(List<GuestSpan> spans, GuestSpan query)
    {
        foreach (var other in spans)
        {
            if (query.Address < other.End && other.Address < query.End)
            {
                return true;
            }
        }

        return false;
    }

    [Fact]
    public void AnswersWhatAWalkOfEverySpanAnswers()
    {
        var random = new System.Random(1234);
        for (var round = 0; round < 2000; round++)
        {
            var set = new GuestSpanSet();
            var spans = new List<GuestSpan>();
            var count = random.Next(1, 40);
            for (var index = 0; index < count; index++)
            {
                // Small addresses so spans overlap, touch and nest often.
                var span = new GuestSpan((ulong)random.Next(0, 512), (ulong)random.Next(1, 48));
                spans.Add(span);
                set.Add(span);
            }

            Assert.False(set.HasEmpty);
            for (var query = 0; query < 64; query++)
            {
                var span = new GuestSpan((ulong)random.Next(0, 600), (ulong)random.Next(1, 40));
                Assert.Equal(Walk(spans, span), set.Overlaps(span));
            }
        }
    }

    [Fact]
    public void MergesTouchingAndOverlappingSpans()
    {
        var set = new GuestSpanSet();
        set.Add(new GuestSpan(0x100, 0x10));
        set.Add(new GuestSpan(0x120, 0x10));
        set.Add(new GuestSpan(0x110, 0x10));
        set.Add(new GuestSpan(0x200, 0x10));

        Assert.Equal(2, set.Count);
        Assert.True(set.Overlaps(new GuestSpan(0x12F, 1)));
        Assert.False(set.Overlaps(new GuestSpan(0x130, 0xD0)));
        Assert.True(set.Overlaps(new GuestSpan(0x130, 0xD1)));
    }

    // An empty span meets the walk's test against a span that strictly contains its address, which the merged set
    // cannot answer: the set only says it saw one, and the chain asks the walk.
    [Fact]
    public void AnEmptyOrWrappingSpanIsNotHeld()
    {
        var set = new GuestSpanSet();
        set.Add(new GuestSpan(0x100, 0));
        Assert.True(set.HasEmpty);
        Assert.Equal(0, set.Count);

        var wrapping = new GuestSpanSet();
        wrapping.Add(new GuestSpan(ulong.MaxValue - 4, 16));
        Assert.True(wrapping.HasEmpty);
        Assert.False(GuestSpanSet.IsByteRange(new GuestSpan(0x10, 0)));
    }

    private static BufferResourceInfo Kind(int kind) => kind switch
    {
        0 => new(false, true, false, false, false, 4),
        1 => new(true, false, false, false, false, 4),
        2 => new(true, true, true, false, false, 4, AtomicOnly: true),
        _ => new(true, true, true, false, false, 4),
    };

    private static (List<bool> Overlaps, int Barriers) RunMarkedSequence(bool spanSets, int seed)
    {
        var saved = DispatchChain.SpanSets;
        DispatchChain.SpanSets = spanSets;
        try
        {
            var host = new RecordingRenderHost { DeferBarriers = true };
            var pipelines = new FakePipelineProvider();
            var executor = new RenderExecutor(host, pipelines);
            var random = new System.Random(seed);
            for (var dispatch = 1; dispatch <= 120; dispatch++)
            {
                var buffers = random.Next(1, 4);
                var infos = new BufferResourceInfo[buffers];
                var descriptors = new uint[buffers][];
                for (var index = 0; index < buffers; index++)
                {
                    infos[index] = Kind(random.Next(0, 4));
                    var address = RecordingRenderHost.MemoryBase + 0x70_0000 + (ulong)random.Next(0, 64) * 0x40;
                    descriptors[index] = BufferDescriptor(address, 4, (uint)random.Next(1, 48));
                }

                pipelines.Compute = ComputeProgram(Stage(Program(ShaderStageKind.Compute, buffers: infos), buffers: descriptors));
                // Most are marked, so groups grow long; an unmarked one restarts the group.
                var marked = random.Next(0, 8) != 0;
                executor.Dispatch((ulong)dispatch, Banks(), 1, 1, 1, 0x41 | (marked ? RenderExecutor.DispatchMayOverlapBit : 0));
            }

            return (host.DispatchOverlaps.ToList(), host.Calls.Count(call => call == "write_hazard_barrier"));
        }
        finally
        {
            DispatchChain.SpanSets = saved;
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void TheChainOrdersMarkedDispatchesTheSameWithTheSets(int seed)
    {
        using var fatal = new FatalScope();
        var walked = RunMarkedSequence(spanSets: false, seed);
        var sets = RunMarkedSequence(spanSets: true, seed);

        Assert.Equal(120, walked.Overlaps.Count);
        Assert.Contains(false, walked.Overlaps);
        Assert.Contains(true, walked.Overlaps);
        Assert.Equal(walked.Overlaps, sets.Overlaps);
        Assert.Equal(walked.Barriers, sets.Barriers);
    }
}
