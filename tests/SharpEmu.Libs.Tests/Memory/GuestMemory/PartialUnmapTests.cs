// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;
using Xunit;
using static SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport;
using Op = SharpEmu.Libs.Tests.Memory.GuestMemory.FailingHostViews.Op;

namespace SharpEmu.Libs.Tests.Memory.GuestMemory;

/// <summary>
/// A batch map gives a run of entries one host view, so unmapping one entry takes a part out of a view other entries still
/// use, and other guest threads use them meanwhile. On a host that takes the part out
/// (<see cref="IHostViewMemory.UnmapsPartsOfViews"/>, macOS) the rest must be there all the time, with its page watches: a
/// system call that is given a pointer into it must not fail, and a store must not get past a watch.
/// </summary>
[Collection(GuestMemoryStateCollection.Name)]
public sealed class PartialUnmapTests
{
    private static bool TakesParts => Supported && HostViewMemory.Create().UnmapsPartsOfViews;

    [Fact]
    public void MacOsTakesPartsOutOfViews()
    {
        if (OperatingSystem.IsMacOS()) Assert.True(TakesParts);
    }

    // Seen from inside the host's unmap call, the moment another thread could look. The second arm is a host that maps the
    // rest again: there the rest is gone at that moment, and its watched page comes back open first.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheRestStaysMappedAndWatchedWhileAPartGoes(bool takesParts)
    {
        if (!TakesParts) return;
        using var view = new View(takesParts);
        var watched = view.Address + 2 * Segment;
        Assert.True(view.Host.ChangeAccess(watched, view.Host.PageSize, HostPageProtection.ReadOnly));
        view.Host.Log.Clear();

        var during = (Unmaps: 0, Left: false, Part: false, Right: false, Contains: false);
        view.Host.AfterUnmapView = (_, _) => during = (during.Unmaps + 1, CanRead(view.Address), CanRead(view.Address + Segment),
            CanRead(watched), view.Store.ContainsWithoutLock(watched, Segment));
        var openMoments = 0;
        view.Host.AfterMapView = () =>
        {
            if (NativePageProtection.Query(watched) == HostMemory.PAGE_READWRITE) openMoments++;
        };
        Assert.True(view.Store.Unmap(view.Address + Segment, Segment, out var preserved));
        view.Host.AfterUnmapView = null;
        view.Host.AfterMapView = null;

        Assert.True(preserved);
        Assert.Equal((1, takesParts, false, takesParts, takesParts), during);
        Assert.Equal(takesParts ? 0 : 1, openMoments);
        if (takesParts) Assert.Equal([Op.UnmapView], view.Host.Log);
        Assert.True(CanRead(view.Address));
        Assert.False(CanRead(view.Address + Segment));
        NativePageProtection.Expect(HostMemory.PAGE_READONLY, watched, "after the unmap");
        view.ExpectBytes(0, 2);
    }

    // The left end, the middle and the right end of a view, one after the other, down to nothing.
    [Theory]
    [InlineData(new[] { 0, 1, 2 })]
    [InlineData(new[] { 1, 0, 2 })]
    [InlineData(new[] { 2, 0, 1 })]
    public void EveryPartLeavesTheOthersAsTheyWere(int[] order)
    {
        if (!TakesParts) return;
        using var view = new View(takesParts: true);
        var left = new HashSet<int> { 0, 1, 2 };
        foreach (var part in order)
        {
            Assert.True(view.Store.Unmap(view.Address + (ulong)part * Segment, Segment, out _));
            left.Remove(part);
            for (var other = 0; other < 3; other++)
            {
                Assert.Equal(left.Contains(other), view.Store.Contains(view.Address + (ulong)other * Segment, Segment));
                Assert.Equal(left.Contains(other), view.Store.ContainsWithoutLock(view.Address + (ulong)other * Segment, Segment));
            }

            view.ExpectBytes([.. left]);
        }
    }

    // A host call that fails or throws leaves one record for the whole view, as before the unmap.
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void AFailedUnmapLeavesTheWholeView(int part)
    {
        if (!TakesParts) return;
        using var view = new View(takesParts: true);
        view.Host.FailNext(Op.UnmapView);
        Assert.False(view.Store.Unmap(view.Address + (ulong)part * Segment, Segment, out _));
        Assert.True(view.Store.Contains(view.Address, 3 * Segment));
        Assert.True(view.Store.ContainsWithoutLock(view.Address, 3 * Segment));
        view.ExpectBytes(0, 1, 2);

        // One record: unmapping it all takes one host call.
        view.Host.Log.Clear();
        Assert.True(view.Store.Unmap(view.Address, 3 * Segment, out _));
        Assert.Equal([Op.UnmapView], view.Host.Log);
    }

    // The host's record of what can be copied through a view keeps the rest as well, each part at its place in the backing.
    [Fact]
    public void TheHostStillKnowsTheRestForMappedCopies()
    {
        if (!TakesParts || MappedCopyViews() is not { } views) return;
        using var view = new View(takesParts: true);
        Assert.True(view.Store.Unmap(view.Address + Segment, Segment, out _));
        lock (HostViewRegions.Gate)
        {
            Assert.Equal((Segment, 0UL), (views[view.Address].Size, views[view.Address].Offset));
            Assert.False(views.ContainsKey(view.Address + Segment));
            Assert.Equal((Segment, 2 * Segment), (views[view.Address + 2 * Segment].Size, views[view.Address + 2 * Segment].Offset));
        }
    }

    private static SortedList<ulong, HostMappedCopyLedger.View>? MappedCopyViews()
    {
        const BindingFlags Any = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
        var host = HostViewMemory.Create();
        var ledger = host.GetType().Assembly.GetType("SharpEmu.Host.MacOS.MacMappedCopyState")?.GetProperty("Ledger", Any)?.GetValue(null);
        return ledger is null
            ? null
            : (SortedList<ulong, HostMappedCopyLedger.View>)typeof(HostMappedCopyLedger).GetField("views", Any)!.GetValue(ledger)!;
    }

    // The same with real threads: one hands pointers into the rest to the kernel, as a guest file read does with its buffer,
    // while the other unmaps the view from its end, one host page after the other.
    [Fact]
    public void SystemCallsWithPointersIntoTheRestNeverFail()
    {
        if (!TakesParts) return;
        using var view = new View(takesParts: true, BackingSize);
        var stop = false;
        var calls = 0;
        var failures = 0;
        var caller = new Thread(() =>
        {
            while (!Volatile.Read(ref stop))
            {
                GcSafePoint.Poll();
                failures += CanRead(view.Address) ? 0 : 1;
                Interlocked.Increment(ref calls);
            }
        });
        caller.Start();
        try
        {
            var page = view.Host.PageSize;
            for (var end = BackingSize; end > page; end -= page)
            {
                // At least one call begins and ends around every unmap or so; the unmap itself is what they race with.
                var seen = Volatile.Read(ref calls);
                Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref calls) != seen, 10_000));
                Assert.True(view.Store.Unmap(view.Address + end - page, page, out _));
            }
        }
        finally
        {
            Volatile.Write(ref stop, true);
            caller.Join();
        }

        Assert.Equal(0, failures);
        view.ExpectBytes(0);
    }

    // One view, with a marker in each of its first three segments.
    private sealed unsafe class View : IDisposable
    {
        private readonly ulong _hole;
        private readonly ulong _holeSize;

        public View(bool takesParts, ulong size = 3 * Segment)
        {
            Host = new FailingHostViews(HostViewMemory.Create()) { UnmapsPartsOfViews = takesParts };
            Store = new SharedBackingViews(Host, BackingSize);
            // At a guest page, as every guest mapping is; the host's own pages are smaller under Rosetta.
            _holeSize = Math.Max(HoleSize(Host), size + Segment);
            _hole = ReserveFreeHole(Host, _holeSize);
            Address = (_hole + Segment - 1) & ~(Segment - 1);
            Assert.True(Host.SplitHole(Address, size));
            Assert.True(Store.TryMapReservedRange(Address, size, 0, HostPageProtection.ReadWrite, out _));
            for (var part = 0UL; part < 3; part++) *(ulong*)(Address + (part * Segment) + 8) = Marker + part;
        }

        public FailingHostViews Host { get; }

        public SharedBackingViews Store { get; }

        public ulong Address { get; }

        public void ExpectBytes(params int[] parts)
        {
            foreach (var part in parts) Assert.Equal(Marker + (ulong)part, *(ulong*)(Address + ((ulong)part * Segment) + 8));
        }

        public void Dispose()
        {
            Store.Dispose();
            Host.JoinHoles(_hole, _holeSize);
            Host.FreeHole(_hole, _holeSize);
        }
    }

    // The kernel copies the byte for us, so an address with nothing behind it is an error code, not a fault.
    private static unsafe bool CanRead(ulong address)
    {
        byte value;
        nuint copied = 0;
        return mach_vm_read_overwrite(mach_task_self(), address, 1, (ulong)&value, ref copied) == 0 && copied == 1;
    }

    [DllImport("libSystem.dylib")]
    private static extern uint mach_task_self();

    [DllImport("libSystem.dylib")]
    private static extern int mach_vm_read_overwrite(uint task, ulong address, ulong size, ulong data, ref nuint copied);
}
