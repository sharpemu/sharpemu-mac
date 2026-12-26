// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.Tests.Scenes;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The pages of a watched table of records (MetalHeapRecordWatch): a page the reader is not given holds what it held when
/// it was last compared, whoever writes and whenever, and the guest is not made to fault for a page it keeps writing.
/// </summary>
public sealed class MetalHeapRecordWatchTests
{
    private const ulong Base = 0x4_0000_0000;
    private const ulong PageBytes = SharpEmu.HLE.GpuMemory.TrackerLayout.PageBytes;

    private readonly PageGuard _pages = new(new SceneAddressSpace());
    private readonly MetalHeapRecordWatch _watch;
    private readonly List<(int From, int To)> _runs = [];

    public MetalHeapRecordWatchTests() => _watch = new MetalHeapRecordWatch(_pages);

    private int[] Take(MetalHeapRecordWatch.View view, long frame)
    {
        _watch.TakeChanged(view, frame, _runs);
        return _runs.SelectMany(static run => Enumerable.Range(run.From, run.To - run.From)).ToArray();
    }

    private bool GuestCanStore(ulong address) => _pages.Allows(address, FaultKind.Write);

    [Fact]
    public void EveryWriteMarksItsPagesAndOnlyAGuestStoreTakesTheWatch()
    {
        // The records begin and end inside a page: both belong to the view whole.
        var view = _watch.Add(Base + 0x800, 6 * PageBytes);
        Assert.True(MetalHeapRecordWatch.MayHaveChanged(view));
        Assert.Equal(Enumerable.Range(0, 7), Take(view, 0));
        Assert.False(MetalHeapRecordWatch.MayHaveChanged(view));
        Assert.Empty(Take(view, 0));
        Assert.False(GuestCanStore(Base));
        Assert.False(GuestCanStore(Base + 6 * PageBytes));
        Assert.True(GuestCanStore(Base + 7 * PageBytes));

        Assert.True(_watch.OnGuestStore(Base + 2 * PageBytes + 0x10, 8));
        Assert.True(GuestCanStore(Base + 2 * PageBytes));
        Assert.False(GuestCanStore(Base + 3 * PageBytes));
        Assert.True(MetalHeapRecordWatch.MayHaveChanged(view));

        // Past the watch, across two pages: they are marked and stay watched.
        Assert.True(_watch.OnWritten(Base + 5 * PageBytes - 4, 8));
        Assert.False(GuestCanStore(Base + 4 * PageBytes));
        Assert.Equal([2, 4, 5], Take(view, 1));

        // Page 2 waits a frame for its watch and counts as written until then.
        Assert.True(MetalHeapRecordWatch.MayHaveChanged(view));
        Assert.Equal([2], Take(view, 1));
        Assert.Equal([2], Take(view, 2));
        Assert.False(MetalHeapRecordWatch.MayHaveChanged(view));

        Assert.False(_watch.OnGuestStore(Base - PageBytes, PageBytes));
        Assert.False(_watch.OnWritten(Base + 7 * PageBytes, PageBytes));
        Assert.False(MetalHeapRecordWatch.MayHaveChanged(view));

        // A write from before the view into it, and one to the end of the address space.
        Assert.True(_watch.OnWritten(Base - PageBytes, PageBytes + 1));
        Assert.Equal([0], Take(view, 3));
        Assert.True(_watch.OnWritten(Base + 6 * PageBytes, ulong.MaxValue));
        Assert.Equal([6], Take(view, 3));
    }

    [Fact]
    public void AGpuWriteWithoutARangeMarksEveryPageItCanReach()
    {
        var near = _watch.Add(Base, 2 * PageBytes);
        var far = _watch.Add(Base + 0x100000, PageBytes);
        _ = Take(near, 0);
        _ = Take(far, 0);
        _watch.OnWrittenWithin(new MetalWriteReach([(Base + 0x100800, Base + 0x100900), (Base + 0x200000, Base + 0x300000)]));
        Assert.False(MetalHeapRecordWatch.MayHaveChanged(near));
        Assert.Equal([0], Take(far, 0));
        _watch.OnWrittenAnywhere();
        Assert.Equal([0, 1], Take(near, 0));
        Assert.Equal([0], Take(far, 0));
    }

    // Two views over one page hold one guard watch between them: a store lets it go for both, and a view that goes leaves
    // the other's in place.
    [Fact]
    public void ViewsThatShareAPageShareItsWatch()
    {
        var first = _watch.Add(Base, 2 * PageBytes);
        var second = _watch.Add(Base + PageBytes, 2 * PageBytes);
        _ = Take(first, 0);
        _ = Take(second, 0);
        _watch.Remove(first);
        Assert.True(GuestCanStore(Base));
        Assert.False(GuestCanStore(Base + PageBytes));
        first = _watch.Add(Base, 2 * PageBytes);
        _ = Take(first, 0);
        Assert.True(_watch.OnGuestStore(Base + PageBytes, 4));
        Assert.True(GuestCanStore(Base + PageBytes));
        Assert.Equal([1], Take(first, 0));
        Assert.Equal([0], Take(second, 0));

        _watch.Remove(first);
        _watch.Remove(first);
        _watch.Remove(second);
        Assert.False(_pages.HasActiveWatches());
        Assert.Equal(0, _watch.ViewCount);
    }

    // A page the guest writes in every frame costs it a fault ever more rarely; one left alone for long starts over.
    [Fact]
    public void APageTheGuestKeepsWritingIsLeftUnwatchedForLonger()
    {
        var view = _watch.Add(Base, 2 * PageBytes);
        var frame = 0L;
        for (; frame < 1000; frame++)
        {
            _ = Take(view, frame);
            if (!GuestCanStore(Base))
            {
                Assert.True(_watch.OnGuestStore(Base, 4));
            }
        }

        // Seven faults while the wait doubles to its longest, then one in each of those.
        Assert.InRange(_watch.Faults, 7, 7 + 1000 / MetalHeapRecordWatch.MaxBackoff + 1);
        Assert.False(GuestCanStore(Base + PageBytes));

        for (; GuestCanStore(Base); frame++)
        {
            _ = Take(view, frame);
        }

        // Watched and not written for longer than it had to wait: the next fault costs one frame.
        frame += 4 * MetalHeapRecordWatch.MaxBackoff;
        Assert.True(_watch.OnGuestStore(Base, 4));
        _ = Take(view, frame);
        Assert.True(GuestCanStore(Base));
        _ = Take(view, frame + 1);
        Assert.False(GuestCanStore(Base));
    }

    // Memory the page guard does not keep, unmapped for one, is never armed, and compared every time until it is kept again.
    [Fact]
    public void NoPageIsArmedWhileTheGuardDoesNotKeepTheMemory()
    {
        var view = _watch.Add(Base, 2 * PageBytes);
        _watch.TakeChanged(view, 0, _runs, arm: false);
        Assert.Equal([(0, 2)], _runs);
        Assert.False(_pages.HasActiveWatches());
        Assert.True(MetalHeapRecordWatch.MayHaveChanged(view));
        Assert.Equal([0, 1], Take(view, 0));
        Assert.False(MetalHeapRecordWatch.MayHaveChanged(view));

        // Unmapped: its watch goes, and stays away.
        Assert.True(_watch.OnGuestStore(Base, 2 * PageBytes));
        _watch.TakeChanged(view, 10, _runs, arm: false);
        Assert.Equal([(0, 2)], _runs);
        Assert.False(_pages.HasActiveWatches());
        Assert.Equal([0, 1], Take(view, 11));
        Assert.True(_pages.HasActiveWatches());
    }

    [Fact]
    public void StoppingLetsGoOfEveryWatchAndTakesNoMore()
    {
        var view = _watch.Add(Base, 4 * PageBytes);
        _ = Take(view, 0);
        _watch.StopWatching();
        Assert.False(_pages.HasActiveWatches());
        Assert.Equal([0, 1, 2, 3], Take(view, 1));
        Assert.Equal([0, 1, 2, 3], Take(view, 100));
        Assert.True(MetalHeapRecordWatch.MayHaveChanged(view));
        Assert.False(_pages.HasActiveWatches());
        _watch.Remove(view);
    }

    // A guest of real bytes, written at random by each kind of writer while a reader compares only the pages it is given:
    // its copy is the guest's bytes after every compare. A store lands without a notice only on a page the guard lets the
    // guest write, as a processor would have it.
    [Fact]
    public void ACopyKeptByTheGivenPagesAloneIsAlwaysTheGuests()
    {
        const int pageCount = 24;
        var random = new Random(1225);
        var guest = new byte[pageCount * (int)PageBytes];
        var copy = new byte[guest.Length];
        var view = _watch.Add(Base, (ulong)guest.Length);
        long given = 0, frame = 0;
        for (var step = 0; step < 6000; step++)
        {
            frame += random.Next(3) == 0 ? 1 : 0;
            for (var writes = random.Next(4); writes > 0; writes--)
            {
                var length = random.Next(1, random.Next(6) == 0 ? 3 * (int)PageBytes : 64);
                // Most writes go to a few pages, as a guest's do.
                var at = random.Next(random.Next(3) == 0 ? guest.Length - length : Math.Min(4 * (int)PageBytes, guest.Length - length));
                var address = Base + (ulong)at;
                switch (random.Next(3))
                {
                    case 0:
                        for (var page = at / (int)PageBytes; page <= (at + length - 1) / (int)PageBytes; page++)
                        {
                            if (!GuestCanStore(Base + (ulong)page * PageBytes))
                            {
                                Assert.True(_watch.OnGuestStore(Base + (ulong)page * PageBytes, 1));
                            }
                        }

                        random.NextBytes(guest.AsSpan(at, length));
                        break;
                    case 1:
                        random.NextBytes(guest.AsSpan(at, length));
                        Assert.True(_watch.OnWritten(address, (ulong)length));
                        break;
                    default:
                        Assert.True(_watch.OnWritten(address, (ulong)length));
                        random.NextBytes(guest.AsSpan(at, length));
                        break;
                }
            }

            if (MetalHeapRecordWatch.MayHaveChanged(view))
            {
                foreach (var page in Take(view, frame))
                {
                    given++;
                    guest.AsSpan(page * (int)PageBytes, (int)PageBytes).CopyTo(copy.AsSpan(page * (int)PageBytes));
                }
            }

            Assert.True(copy.AsSpan().SequenceEqual(guest), $"step {step} frame {frame}");
        }

        // It read a fraction of what comparing everything every time would have.
        Assert.InRange(given, 1, 6000L * pageCount / 3);
    }

    // The records of a page, whole: one that lies across the page's edge belongs to both.
    [Theory]
    [InlineData(0u, 32)]
    [InlineData(16u, 32)]
    [InlineData(0x7F0u, 16)]
    [InlineData(0x3FF0u, 32)]
    [InlineData(4080u, 32)]
    public void ThePagesOfAViewHoldEveryRecordThatTouchesThem(uint offset, int recordBytes)
    {
        const int records = 700;
        var view = _watch.Add(Base + offset, (ulong)(records * recordBytes));
        for (var page = 0; page < view.Pages.Length; page++)
        {
            var low = view.FirstPageAddress + (ulong)page * PageBytes;
            var touching = Enumerable.Range(0, records).Where(record =>
                Base + offset + (ulong)(record * recordBytes) < low + PageBytes &&
                Base + offset + (ulong)((record + 1) * recordBytes) > low).ToArray();
            Assert.Equal(touching[0] * recordBytes, MetalRenderHost.HeapWatchRecordFloor(view, page, recordBytes));
            Assert.Equal((touching[^1] + 1) * recordBytes, MetalRenderHost.HeapWatchRecordFloor(view, page + 1, recordBytes, roundUp: true));
        }
    }
}
