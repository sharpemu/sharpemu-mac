// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// The recorder's pipeline memo (KeptPipelineSet): draws that alternate between a few pipelines find each one kept, a hit
// is the one-entry memo's exact test against an older entry, and the least recent entry goes first.
public sealed class KeptPipelineSetTests
{
    private static PipelineKey Key(ulong contextStamp, ulong vertexProgram = 1) =>
        new(contextStamp, 1, 1, 1, 1, false, [], [], null, vertexProgram, 2, 3, false, false);

    private static RenderingState Rendering(GpuFormat format = GpuFormat.R8G8B8A8Unorm)
    {
        var rendering = new RenderingState { ColorAttachmentCount = 1, Samples = 1, Width = 16, Height = 16, Layers = 1 };
        rendering.ColorAttachments[0] = rendering.ColorAttachments[0] with { Format = format };
        return rendering;
    }

    private static PipelineHandle Handle(ulong id) => new(id, 0, false);

    [Fact]
    public void AlternatingPipelinesAreFoundAfterTheirFirstDraw()
    {
        var set = new KeptPipelineSet(KeptPipelineSet.DefaultWays);
        var rendering = Rendering();
        var lookups = 0;
        PipelineHandle Resolve(PipelineKey key, ulong id)
        {
            if (set.TryFind(in key, in rendering, 1, out var handle, out _))
            {
                return handle;
            }

            lookups++;
            set.Remember(in key, in rendering, Handle(id));
            return Handle(id);
        }

        for (var round = 0; round < 4; round++)
        {
            Assert.Equal(Handle(10), Resolve(Key(5, vertexProgram: 1), 10));
            Assert.Equal(Handle(20), Resolve(Key(5, vertexProgram: 2), 20));
            Assert.Equal(Handle(30), Resolve(Key(5, vertexProgram: 3), 30));
        }

        Assert.Equal(3, lookups);
    }

    // SHARPEMU_PIPELINE_MEMO_WAYS=1: only the previous draw's pipeline is kept, so alternation looks every draw up.
    [Fact]
    public void OneWayKeepsOnlyThePreviousDraw()
    {
        var set = new KeptPipelineSet(1);
        var rendering = Rendering();
        set.Remember(Key(5, 1), in rendering, Handle(10));
        set.Remember(Key(5, 2), in rendering, Handle(20));

        Assert.False(set.TryFind(Key(5, 1), in rendering, 1, out _, out _));
        Assert.True(set.TryFind(Key(5, 2), in rendering, 1, out var handle, out var position));
        Assert.Equal(Handle(20), handle);
        Assert.Equal(0, position);
    }

    // The key holds the register stamps: a register write after an entry was kept (a new stamp) never finds it, even
    // when an older entry has every other field equal; nor does another attachment format.
    [Fact]
    public void AnEntryKeptBeforeARegisterWriteOrForOtherFormatsIsNotFound()
    {
        var set = new KeptPipelineSet(KeptPipelineSet.DefaultWays);
        var rendering = Rendering();
        set.Remember(Key(5), in rendering, Handle(10));
        set.Remember(Key(6, vertexProgram: 9), in rendering, Handle(20));

        Assert.False(set.TryFind(Key(7), in rendering, 1, out _, out _));
        var other = Rendering(GpuFormat.R16G16B16A16Unorm);
        Assert.False(set.TryFind(Key(5), in other, 1, out _, out _));
        Assert.True(set.TryFind(Key(5), in rendering, 1, out var handle, out var position));
        Assert.Equal(Handle(10), handle);
        Assert.Equal(1, position);
    }

    [Fact]
    public void TheLeastRecentEntryIsDroppedFirst()
    {
        var set = new KeptPipelineSet(2);
        var rendering = Rendering();
        set.Remember(Key(1), in rendering, Handle(1));
        set.Remember(Key(2), in rendering, Handle(2));
        // A hit makes key 1 the most recent, so key 2 goes when key 3 comes.
        Assert.True(set.TryFind(Key(1), in rendering, 1, out _, out var position));
        Assert.Equal(1, position);
        set.Remember(Key(3), in rendering, Handle(3));

        Assert.True(set.TryFind(Key(1), in rendering, 1, out _, out _));
        Assert.False(set.TryFind(Key(2), in rendering, 1, out _, out _));
        Assert.True(set.TryFind(Key(3), in rendering, 1, out _, out _));
        Assert.Equal(Handle(3), set.Latest.Handle);
    }

    // The draw identity census takes "the host pipeline the recorder last bound" from Latest
    // (RenderRecorder.DrawIdentity.cs): a hit at any position and a full lookup's Remember both leave the draw's
    // pipeline at the front, and a miss alone moves nothing.
    [Fact]
    public void LatestIsTheDrawsPipelineAfterAHitOnAnOlderEntryAndAfterAFullLookup()
    {
        var set = new KeptPipelineSet(KeptPipelineSet.DefaultWays);
        var rendering = Rendering();
        Assert.False(set.Latest.Valid);
        set.Remember(Key(5, 1), in rendering, Handle(10));
        set.Remember(Key(5, 2), in rendering, Handle(20));
        set.Remember(Key(5, 3), in rendering, Handle(30));
        Assert.Equal(Handle(30), set.Latest.Handle);

        Assert.True(set.TryFind(Key(5, 1), in rendering, 1, out _, out var position));
        Assert.Equal(2, position);
        Assert.Equal(Handle(10), set.Latest.Handle);

        Assert.False(set.TryFind(Key(5, 4), in rendering, 1, out _, out position));
        Assert.Equal(-1, position);
        Assert.Equal(Handle(10), set.Latest.Handle);
        set.Remember(Key(5, 4), in rendering, Handle(40));
        Assert.Equal(Handle(40), set.Latest.Handle);
        Assert.True(set.Latest.Valid);
    }
}
