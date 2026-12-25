// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

public sealed class GpuWriteReachCacheTests
{
    private const ulong Page = 0x4000;
    private const ulong Address = 0x10_0000_0000;

    // Kept: "may have", for the page it was asked about, until a submission brings a newer mapping-table version.
    [Fact]
    public void AMayHaveAnswerIsKeptUntilTheMappingsChange()
    {
        var asked = 0;
        var cache = new GpuWriteReachCache((_, _, _) => { asked++; return GpuWriteReach.MayHave; });
        cache.NoteVersion(7);
        Assert.True(cache.MayGpuWriteSince(Address + 0x100, 0x100, 5));
        Assert.True(cache.MayGpuWriteSince(Address + 0x3000, 4, 6));
        Assert.Equal(1, asked);
        Assert.True(cache.MayGpuWriteSince(Address + Page, 4, 6));
        Assert.Equal(2, asked);
        cache.NoteVersion(6);
        Assert.True(cache.MayGpuWriteSince(Address, 4, 6));
        Assert.Equal(2, asked);
        cache.NoteVersion(8);
        Assert.True(cache.MayGpuWriteSince(Address, 4, 6));
        Assert.Equal(3, asked);
        Assert.Equal((3L, 2L), cache.Counts);
    }

    // "Cannot have" lets a read go ahead of the GPU: it holds only for the moment it was given.
    [Fact]
    public void ACannotHaveAnswerIsAskedForEveryTime()
    {
        var reach = GpuWriteReach.None;
        var asked = 0;
        var cache = new GpuWriteReachCache((_, _, _) => { asked++; return reach; });
        Assert.False(cache.MayGpuWriteSince(Address, 4, 0));
        reach = GpuWriteReach.MayHave;
        Assert.True(cache.MayGpuWriteSince(Address, 4, 0));
        Assert.Equal(2, asked);
    }

    // A range over several pages has an answer of its own, kept as well, that says nothing about its first page alone.
    [Fact]
    public void AnAnswerAboutSeveralPagesIsKeptForThatRangeOnly()
    {
        var asked = 0;
        var cache = new GpuWriteReachCache((address, size, _) =>
        {
            asked++;
            return address + size > Address + Page ? GpuWriteReach.MayHave : GpuWriteReach.None;
        });
        Assert.True(cache.MayGpuWriteSince(Address, 2 * Page, 0));
        Assert.True(cache.MayGpuWriteSince(Address, 2 * Page, 0));
        Assert.Equal(1, asked);
        Assert.False(cache.MayGpuWriteSince(Address, Page, 0));
        Assert.Equal(2, asked);
    }

    // The mapping table was busy: the caller waits, and the next question is asked again.
    [Fact]
    public void ABusyTableIsNotKept()
    {
        var reach = GpuWriteReach.Unknown;
        var cache = new GpuWriteReachCache((_, _, _) => reach);
        Assert.True(cache.MayGpuWriteSince(Address, 4, 0));
        reach = GpuWriteReach.None;
        Assert.False(cache.MayGpuWriteSince(Address, 4, 0));
    }
}
