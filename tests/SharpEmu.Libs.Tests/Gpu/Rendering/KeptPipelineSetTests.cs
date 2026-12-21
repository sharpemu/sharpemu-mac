// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// The draw identity census takes "the host pipeline the recorder last bound" from KeptPipelineSet.Latest
// (RenderRecorder.DrawIdentity.cs). That holds only while both a memo hit at any position and a full lookup leave
// the draw's pipeline at the front.
public sealed class KeptPipelineSetTests
{
    private static PipelineKey Key(ulong program) =>
        new(1, 2, 3, 1, 1, false, [], [], null, program, program + 1, 4, false, false);

    private static PipelineHandle Handle(ulong id) => new(id, id + 0x100, false);

    [Fact]
    public void LatestIsTheDrawsPipelineAfterAFullLookupAndAfterAHitOnAnOlderEntry()
    {
        var set = new KeptPipelineSet(4);
        var rendering = default(RenderingState);
        Assert.False(set.Latest.Valid);

        set.Remember(Key(0xA0), in rendering, Handle(0xA));
        set.Remember(Key(0xB0), in rendering, Handle(0xB));
        set.Remember(Key(0xC0), in rendering, Handle(0xC));
        Assert.Equal(Handle(0xC), set.Latest.Handle);

        // An alternating material: a hit on an older entry makes it the latest.
        Assert.True(set.TryFind(Key(0xA0), in rendering, 1, out var found, out var position));
        Assert.Equal(Handle(0xA), found);
        Assert.Equal(2, position);
        Assert.Equal(Handle(0xA), set.Latest.Handle);

        Assert.True(set.TryFind(Key(0xB0), in rendering, 1, out found, out position));
        Assert.Equal(Handle(0xB), set.Latest.Handle);

        // A miss leaves the order alone until the full lookup's result is remembered.
        Assert.False(set.TryFind(Key(0xD0), in rendering, 1, out _, out position));
        Assert.Equal(-1, position);
        Assert.Equal(Handle(0xB), set.Latest.Handle);
        set.Remember(Key(0xD0), in rendering, Handle(0xD));
        Assert.Equal(Handle(0xD), set.Latest.Handle);
        Assert.True(set.Latest.Valid);
    }
}
