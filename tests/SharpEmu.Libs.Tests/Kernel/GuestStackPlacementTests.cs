// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Core.Cpu;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Tests.Memory.GuestMemory;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

// A title may treat every address it is given as one of the console's: below the end of the application area. The
// script engine in Coherent Gameface (a ChakraCore) keeps a card table with one byte for each 4 KiB page of that
// space. It reserves the table once, commits the entries of the memory it uses, those of each thread's own stack among
// them, and ends the title with an out-of-memory exception when that fails. Its commit asks the kernel about the
// page of the table first.
[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed class GuestStackPlacementTests
{
    private const ulong Page = 0x4000;
    private const ulong ThreadStride = 0x100_0000;
    private const ulong LargestThreadStack = 0x400_0000;
    private const int ThreadSlots = 1024;
    private const int MainSlots = 32;
    private const ulong LargestMainStack = 0x800_0000;

    // One entry for each 4 KiB page below the end of the application area.
    private const ulong CardTableSize = GuestMemoryLayout.UserAreaEnd >> 12;

    public static TheoryData<ulong> Stacks => OperatingSystem.IsMacOS()
        ? new TheoryData<ulong>
        {
            CpuDispatcher.StackBaseAddress,
            DirectExecutionPlatform.Current.GuestThreadStackBaseAddress,
            DirectExecutionPlatform.Current.GuestThreadStackBaseAddress - (ThreadSlots - 1) * ThreadStride,
        }
        : new TheoryData<ulong> { GuestMemoryLayout.MainThreadStackSlot };

    [Fact]
    public void EveryStackSlotIsInTheStackArea()
    {
        if (!OperatingSystem.IsMacOS())
            return; // the other hosts still have their stacks at 47-bit addresses

        var main = CpuDispatcher.StackBaseAddress;
        var threads = DirectExecutionPlatform.Current.GuestThreadStackBaseAddress;
        // A larger stack of the main thread grows down from the top of its slot.
        Assert.True(GuestMemoryLayout.IsInStackArea(main, 0x20_0000));
        Assert.True(GuestMemoryLayout.IsInStackArea(main + 0x20_0000 - LargestMainStack - (MainSlots - 1) * ThreadStride, LargestMainStack));
        Assert.True(GuestMemoryLayout.IsInStackArea(threads, LargestThreadStack));
        Assert.True(GuestMemoryLayout.IsInStackArea(threads - (ThreadSlots - 1) * ThreadStride, LargestThreadStack));
        Assert.True(threads + LargestThreadStack <= main + 0x20_0000 - LargestMainStack, "the first slots overlap");
    }

    [Fact]
    public void TheStackAreaIsWhereNoTitleMapsAndTheHostAllowsIt()
    {
        if (!GuestMemoryLayout.LowAddressesAreGuests)
        {
            // Below what the kernel gives a title, beside the moved programs, and at addresses the console could return.
            Assert.True(GuestMemoryLayout.StackAreaStart >= GuestMemoryLayout.HostBlockedWindowEnd);
            Assert.True(GuestMemoryLayout.StackAreaEnd <= GuestMemoryLayout.ImageBase ||
                GuestMemoryLayout.StackAreaStart >= GuestMemoryLayout.ImageBase + GuestMemoryLayout.ImageAreaBytes);
            Assert.True(GuestMemoryLayout.StackAreaEnd <= GuestMemoryLayout.SearchStartPastStacks);
            Assert.True(GuestMemoryLayout.StackAreaEnd <= GuestMemoryLayout.UserAreaEnd);
            return;
        }

        Assert.True(GuestMemoryLayout.StackAreaEnd <= GuestMemoryLayout.UserAreaStart);
        Assert.True(GuestMemoryLayout.StackAreaEnd <= GuestAddressWindow.Start);
        // Modules are loaded below 0x9_0000_0000, and the code generated for one is within 2 GiB of it.
        Assert.True(GuestMemoryLayout.StackAreaStart >= 0x9_0000_0000 + 0x8000_0000);
    }

    // The console maps stacks for the CPU alone; a page watch on one would fault on the thread's own stack.
    [GuestExecutionFact]
    public void AStackIsNotRegisteredAsGpuMemoryAndATitlesOwnMappingThereIs()
    {
        if (!OperatingSystem.IsMacOS())
            return;
        using var test = new BackedKernelMemory(GuestMemoryLayout.BackingBytes);
        using var gpuMemory = new GuestGpuMemory(test.Memory);
        GuestGpuMemoryHook.Attach(gpuMemory);
        try
        {
            Assert.True(DirectExecutionBackend.TryMapGuestThreadRegionForTest(test.Memory,
                DirectExecutionPlatform.Current.GuestThreadStackBaseAddress, 0x20_0000, out var stack));
            Assert.False(GuestGpuMemoryHook.OverlapsRegistered(stack, 0x20_0000));

            var own = test.Flexible(Page, stack - 0x40_0000);
            Assert.True(GuestGpuMemoryHook.OverlapsRegistered(own, Page));
        }
        finally
        {
            GuestGpuMemoryHook.Attach(null);
        }
    }

    // Kernel-chosen addresses come from 0x2_0000_0000 up, and a title with much address space gets that far.
    public static TheoryData<ulong, ulong> HintsBetweenTheStacks => new()
    {
        { GuestMemoryLayout.StackAreaStart - Page, 2 * Page },
        { GuestMemoryLayout.StackAreaStart, Page },
        { GuestMemoryLayout.GuestThreadStackSlot - Page, Page },
        { GuestMemoryLayout.StackAreaEnd - Page, Page },
    };

    [Theory]
    [MemberData(nameof(HintsBetweenTheStacks))]
    public void AMappingTheKernelPlacesIsNeverBetweenTheStacks(ulong hint, ulong size)
    {
        if (!OperatingSystem.IsMacOS())
            return;
        using var test = new BackedKernelMemory(GuestMemoryLayout.BackingBytes);
        Assert.True(test.Context.TryWriteUInt64(test.Output, hint));
        test.Context[CpuRegister.Rdi] = test.Output;
        test.Context[CpuRegister.Rsi] = size;
        test.Context[CpuRegister.Rdx] = 0x33;
        test.Context[CpuRegister.Rcx] = 0;

        Assert.Equal(0, KernelMemoryCompatExports.KernelMapFlexibleMemory(test.Context));

        Assert.True(test.Context.TryReadUInt64(test.Output, out var address));
        Assert.True(address >= GuestMemoryLayout.SearchStartPastStacks, $"0x{address:X}");
    }

    public static TheoryData<ulong, ulong, bool> RangesAtTheStackArea => new()
    {
        { GuestMemoryLayout.StackAreaStart - Page, Page, false },
        { GuestMemoryLayout.StackAreaStart - Page, Page + 1, true },
        { 0UL, ulong.MaxValue, true },
        { GuestMemoryLayout.StackAreaStart, 1UL, true },
        { GuestMemoryLayout.StackAreaEnd - 1, 1UL, true },
        { GuestMemoryLayout.StackAreaEnd, Page, false },
    };

    [Theory]
    [MemberData(nameof(RangesAtTheStackArea))]
    public void ARangeOverlapsTheStackAreaWhenItTouchesOneByteOfIt(ulong address, ulong size, bool expected) =>
        Assert.Equal(expected && OperatingSystem.IsMacOS(), GuestMemoryLayout.OverlapsStackArea(address, size));

    [Theory]
    [MemberData(nameof(Stacks))]
    public void ACardTableForTheConsolesAddressesHasAnEntryForAThreadsStack(ulong stack)
    {
        using var test = new BackedKernelMemory(GuestMemoryLayout.BackingBytes);
        var table = test.Reserve(CardTableSize);
        var entries = (table + (stack >> 12)) & ~(Page - 1);

        // Reserved and not committed; the kernel answers for the whole table.
        Assert.Equal((table, table + CardTableSize), test.Query(entries));
        Assert.Equal(0u, test.QueryStateFlags(entries) & Committed);

        for (var round = 0; round < 3; round++)
        {
            Assert.Equal(entries, test.Flexible(Page, entries));
            Assert.Equal((entries, entries + Page), test.Query(entries));
            Assert.Equal(Committed, test.QueryStateFlags(entries) & Committed);
            // A page that is committed again starts empty.
            Assert.True(test.Context.TryReadUInt64(entries, out var old));
            Assert.Equal(0UL, old);
            Assert.True(test.Context.TryWriteUInt64(entries, 0x0101_0101_0101_0101));

            // A decommit reserves the page again: it is part of the table as before.
            Assert.Equal(entries, test.Reserve(Page, entries));
            Assert.Equal((table, table + CardTableSize), test.Query(entries));
            Assert.Equal(0u, test.QueryStateFlags(entries) & Committed);
        }

        Assert.Equal(0, test.Unmap(table, CardTableSize));
        Assert.Equal(AccessDenied, QueryResult(test, entries));
    }

    // What the title saw: the kernel is right to deny a query outside every range, so no answer of the kernel could
    // have helped it.
    [Fact]
    public void TheCardTableHasNoEntryForAStackAbove40Bits()
    {
        using var test = new BackedKernelMemory();
        var table = test.Reserve(CardTableSize);

        // The low 40 bits of such an address, and all of it.
        Assert.Equal(AccessDenied, QueryResult(test, table + ((0x6FFF_BE00_0000UL & 0xFF_FFFF_FFFF) >> 12)));
        Assert.Equal(AccessDenied, QueryResult(test, table + (0x6FFF_BE00_0000UL >> 12)));
    }

    // The real host has to let the emulator map the area. An arm64 process that runs no guest code leaves it to the system.
    // A running title's memory holds the application area from the start, where the stacks may have been moved to.
    [GuestExecutionTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheHostMapsAThreadsStackInTheStackArea(bool holdApplicationArea)
    {
        if (!OperatingSystem.IsMacOS())
            return;
        using var memory = new SharpEmu.Core.Memory.PhysicalVirtualMemory(viewHost: HostViewMemory.Create(),
            preReserveGuestAddressSpace: holdApplicationArea);
        Assert.True(DirectExecutionBackend.TryMapGuestThreadRegionForTest(memory,
            DirectExecutionPlatform.Current.GuestThreadStackBaseAddress, 0x20_0000, out var first));
        Assert.True(DirectExecutionBackend.TryMapGuestThreadRegionForTest(memory,
            DirectExecutionPlatform.Current.GuestThreadStackBaseAddress, 0x20_0000, out var second));
        Assert.NotEqual(first, second);
        foreach (var stack in new[] { first, second })
        {
            Assert.True(GuestMemoryLayout.IsInStackArea(stack, 0x20_0000), $"0x{stack:X}");
            Assert.True(memory.TryWrite(stack + 0x20_0000 - 8, BitConverter.GetBytes(stack)));
            Assert.True(SharpEmu.HLE.GpuMemory.GuestGpuMemoryHook.IsThreadStack(stack), "a page watch could take the stack's write access");
        }

        memory.Clear();
        Assert.False(SharpEmu.HLE.GpuMemory.GuestGpuMemoryHook.IsThreadStack(first));
    }

    private const uint Committed = 0x10;
    private const int AccessDenied = unchecked((int)0x8002000D);

    private static int QueryResult(BackedKernelMemory test, ulong address)
    {
        test.Context[CpuRegister.Rdi] = address;
        test.Context[CpuRegister.Rsi] = 0;
        test.Context[CpuRegister.Rdx] = test.Output + 0x100;
        test.Context[CpuRegister.Rcx] = 0x48;
        return KernelMemoryCompatExports.KernelVirtualQuery(test.Context);
    }
}
