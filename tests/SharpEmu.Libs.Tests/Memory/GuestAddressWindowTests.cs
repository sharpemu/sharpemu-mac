// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Tests.Kernel;
using Xunit;
#if SHARPEMU_HOST_MACOS
using SharpEmu.Host.MacOS;
#endif

namespace SharpEmu.Libs.Tests.Memory;

/// <summary>
/// The window the host blocks and the twins its memory is mapped at (<see cref="GuestAddressWindow"/>), and that the
/// macOS view layer maps, protects, records and unmaps memory there under its guest address.
/// </summary>
[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed unsafe class GuestAddressWindowTests : IDisposable
{
    private const ulong Start = GuestAddressWindow.Start, End = GuestAddressWindow.End, Offset = GuestAddressWindow.TwinOffset;

    public GuestAddressWindowTests() => GuestAddressWindow.EnabledOverride = true;

    public void Dispose() => GuestAddressWindow.EnabledOverride = null;

    [Fact]
    public void AnAddressAndItsTwinTranslateIntoEachOtherAndNothingElseMoves()
    {
        foreach (var address in new[] { Start, Start + 1, 0x10_0000_0000UL, 0x6F_FFFF_FFFFUL, End - 1 })
        {
            Assert.Equal(address + Offset, GuestAddressWindow.ToHost(address));
            Assert.Equal(address, GuestAddressWindow.ToGuest(address + Offset));
            Assert.Equal(address + Offset, GuestAddressWindow.ToHost(address + Offset));
        }

        foreach (var address in new[] { 0UL, 1UL, Start - 1, End, Start + Offset - 1, End + Offset, 0x7FFF_FFFF_FFFFUL, ulong.MaxValue })
        {
            Assert.Equal(address, GuestAddressWindow.ToHost(address));
            Assert.Equal(address, GuestAddressWindow.ToGuest(address));
        }

        GuestAddressWindow.EnabledOverride = false;
        Assert.Equal(0x10_0000_0000UL, GuestAddressWindow.ToHost(0x10_0000_0000));
        Assert.Equal(0x10_0000_0000UL + Offset, GuestAddressWindow.ToGuest(0x10_0000_0000 + Offset));
    }

    [Fact]
    public void ARangeIsCutAtTheWindowsEdgesAndNowhereElse()
    {
        static GuestAddressWindow.Piece[] Pieces(ulong address, ulong size)
        {
            var pieces = new List<GuestAddressWindow.Piece>();
            foreach (var piece in GuestAddressWindow.Split(address, size)) pieces.Add(piece);
            return [.. pieces];
        }

        Assert.Empty(Pieces(Start, 0));
        Assert.Equal([new(Start - 0x1000, Start - 0x1000, 0x1000)], Pieces(Start - 0x1000, 0x1000));
        Assert.Equal([new(Start, Start + Offset, End - Start)], Pieces(Start, End - Start));
        Assert.Equal([new(End, End, 0x1000)], Pieces(End, 0x1000));
        Assert.Equal([new(End - 0x1000, End - 0x1000 + Offset, 0x1000), new(End, End, 0x3000)], Pieces(End - 0x1000, 0x4000));
        Assert.Equal(
            [new(Start - 1, Start - 1, 1), new(Start, Start + Offset, End - Start), new(End, End, 1)],
            Pieces(Start - 1, End - Start + 2));
        Assert.Equal(0x1000UL, Pieces(End - 0x1000, 0x4000)[1].OffsetFrom(End - 0x1000));

        Assert.True(GuestAddressWindow.IsContiguous(Start, End - Start));
        Assert.True(GuestAddressWindow.IsContiguous(Start - 8, 8));
        Assert.True(GuestAddressWindow.IsContiguous(End, 8));
        Assert.True(GuestAddressWindow.IsContiguous(End - 4, 0));
        Assert.False(GuestAddressWindow.IsContiguous(Start - 4, 8));
        Assert.False(GuestAddressWindow.IsContiguous(End - 4, 8));
        Assert.False(GuestAddressWindow.IsContiguous(Start - 4, End - Start + 8));
        Assert.False(GuestAddressWindow.IsContiguous(ulong.MaxValue, 2));

        GuestAddressWindow.EnabledOverride = false;
        Assert.Equal([new(End - 0x1000, End - 0x1000, 0x4000)], Pieces(End - 0x1000, 0x4000));
        Assert.True(GuestAddressWindow.IsContiguous(End - 4, 8));
    }

    [Fact]
    public void AStackRunsAtItsTwinAndIsRefusedAcrossAnEdge()
    {
        Assert.True(GuestAddressWindow.TryGetStackTop(0x20_0000_0000, 0x1_0000, out var top));
        Assert.Equal(0x20_0001_0000 + Offset, top);
        Assert.True(GuestAddressWindow.TryGetStackTop(End - 0x1_0000, 0x1_0000, out top));
        Assert.Equal(End + Offset, top);
        Assert.True(GuestAddressWindow.TryGetStackTop(0x2_0000_0000, 0x1_0000, out top));
        Assert.Equal(0x2_0001_0000UL, top);
        Assert.False(GuestAddressWindow.TryGetStackTop(End - 0x8000, 0x1_0000, out _));
    }

#if SHARPEMU_HOST_MACOS
    [Fact]
    public void ViewsInTheWindowAreMappedAtTheirTwinsAndRecordedUnderTheirGuestAddress()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var views = MacOSHost.CreateViewMemory();
        var page = views.PageSize;
        var size = 8 * page;
        Assert.True(views.TryCreateBacking(2 * size, out var backing, out _));
        using var owned = backing!;
        var outside = views.FindUnmappedRange(0xF0_0000_0000, size, 0xFC_0000_0000);
        Assert.Equal(outside, views.ReserveHole(outside, size));
        Assert.True(views.SplitHole(outside, size));
        Assert.True(views.TryMapView(backing!, outside, 0, size, HostPageProtection.ReadWrite, out _));

        // In the window, and across its end: both name the same backing bytes as the view outside. What is above the
        // end is free in the emulator's own process, an x64 one; in an arm64 one anything may be there.
        ulong[] addresses = RuntimeInformation.ProcessArchitecture == Architecture.X64 ? [0x22_0000_0000UL, End - size / 2] : [0x22_0000_0000UL];
        foreach (var address in addresses)
        {
            Assert.Equal(address, views.ReserveHole(address, size));
            // Exact or nothing: a second reservation there fails and leaves the first.
            Assert.Equal(0UL, views.ReserveHole(address, size));
            Assert.True(views.SplitHole(address, size));
            Assert.True(views.TryMapView(backing!, address, 0, size, HostPageProtection.ReadWrite, out var failure), failure.ToString());
            foreach (var offset in new[] { 0UL, size / 2 - 8, size / 2, size - 8 })
            {
                *(ulong*)GuestAddressWindow.ToHost(address + offset) = address + offset;
                Assert.Equal(address + offset, *(ulong*)(outside + offset));
            }

            // Page watches: the kernel enforces them at the twin, the record names the guest's page.
            Assert.True(views.ChangeAccess(address + 3 * page, 2 * page, HostPageProtection.ReadOnly));
            Assert.Equal(
                [new HostPageAccess(address, 3 * page, HostPageProtection.ReadWrite),
                 new HostPageAccess(address + 3 * page, 2 * page, HostPageProtection.ReadOnly),
                 new HostPageAccess(address + 5 * page, 3 * page, HostPageProtection.ReadWrite)],
                views.QueryAccess(address, size));
            Assert.Equal(HostPageProtection.ReadOnly, KernelProtection(GuestAddressWindow.ToHost(address + 3 * page)));
            Assert.Equal(HostPageProtection.ReadOnly, KernelProtection(GuestAddressWindow.ToHost(address + 4 * page)));
            Assert.Equal(HostPageProtection.ReadWrite, KernelProtection(GuestAddressWindow.ToHost(address + 5 * page)));

            Assert.True(views.UnmapView(address, size));
            Assert.True(views.FreeHole(address, size));
            Assert.Null(KernelProtection(GuestAddressWindow.ToHost(address)));
            Assert.Null(KernelProtection(GuestAddressWindow.ToHost(address + size - page)));
        }

        Assert.True(views.UnmapView(outside, size));
        Assert.True(views.FreeHole(outside, size));
    }

    [NativeX64Fact] // what is above the window is free only in an x64 process
    public void AReservationAcrossTheEndIsAllOrNothing()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var views = MacOSHost.CreateViewMemory();
        var page = views.PageSize;
        const ulong address = End - 0x1_0000;
        // The part above the window is taken by someone else: the reservation takes neither part.
        var blocker = End;
        Assert.Equal(0, mach_vm_allocate(mach_task_self(), ref blocker, page, flags: 0));
        try
        {
            Assert.Equal(0UL, views.ReserveHole(address, 0x2_0000));
            Assert.Null(KernelProtection(address + Offset));
        }
        finally
        {
            Assert.Equal(0, mach_vm_deallocate(mach_task_self(), blocker, page));
        }

        Assert.Equal(address, views.ReserveHole(address, 0x2_0000));
        Assert.True(views.FreeHole(address, 0x2_0000));
    }

    private const int VmRegionBasicInfo64 = 9;

    // What the kernel enforces at a host address; null where nothing is mapped.
    private static HostPageProtection? KernelProtection(ulong address)
    {
        var info = stackalloc int[16];
        var count = 9u;
        var start = address;
        if (mach_vm_region(mach_task_self(), ref start, out _, VmRegionBasicInfo64, info, ref count, out _) != 0 || start > address)
        {
            return null;
        }

        return (info[0] & 3) switch { 0 => HostPageProtection.NoAccess, 1 => HostPageProtection.ReadOnly, _ => HostPageProtection.ReadWrite };
    }

    [System.Runtime.InteropServices.DllImport("libSystem.dylib")]
    private static extern uint mach_task_self();

    [System.Runtime.InteropServices.DllImport("libSystem.dylib")]
    private static extern int mach_vm_region(uint task, ref ulong address, out ulong size, int flavor, int* info, ref uint count, out uint objectName);

    [System.Runtime.InteropServices.DllImport("libSystem.dylib")]
    private static extern int mach_vm_allocate(uint task, ref ulong address, ulong size, int flags);

    [System.Runtime.InteropServices.DllImport("libSystem.dylib")]
    private static extern int mach_vm_deallocate(uint task, ulong address, ulong size);
#endif
}
