// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Psml;
using SharpEmu.Libs.Tests.Gpu.Buffers;
using SharpEmu.Libs.Tests.Gpu.Images;
using SharpEmu.Libs.Tests.Gpu.Vulkan;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.VideoOut.Upscaling;
using Silk.NET.Vulkan;
using SharpEmu.Libs.Tests.Memory.GuestMemory;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed class KernelBackedMemoryTests
{
    // Upstream #1242: the PS5 kernel places a Gen5 title's kernel-chosen mappings from 0x2_0000_0000.
    // On macOS the x64 emulator process has that range free below the guard region
    // [0xF_C000_0000, 0x70_0000_0000) and lands there; an arm64 test host keeps the low range to
    // itself, so there the search only has to stay out of the guard. The off-switch restores the
    // fork's 0x70_0000_0000 base.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Gen5KernelChosenMappingStartsAtTheConsolePlacementBase(bool lowPlacement)
    {
        KernelMemoryCompatExports.Gen5LowPlacementOverride = lowPlacement;
        try
        {
            using var test = new BackedKernelMemory();
            test.Allocate(0, 0x10000);
            var address = test.Map(0, 0x10000);
            Assert.True(test.Memory.IsBackedRange(address, 0x10000));
            if (!lowPlacement)
            {
                Assert.True(!OperatingSystem.IsMacOS() || address >= 0x70_0000_0000UL, $"0x{address:X}");
                return;
            }

            Assert.True(address >= 0x2_0000_0000UL, $"0x{address:X}");
            if (OperatingSystem.IsMacOS())
            {
                Assert.False(address + 0x10000 > 0xF_C000_0000UL && address < 0x70_0000_0000UL, $"0x{address:X} is in the macOS guard region");
            }
        }
        finally
        {
            KernelMemoryCompatExports.Gen5LowPlacementOverride = null;
        }
    }

    [Theory]
    [InlineData(2UL, false)]
    [InlineData(298UL, false)]
    [InlineData(298UL, true)]
    public void ConfiguredFlexibleMemoryLimitsTheAllocatorAndBothSizeQueries(ulong flexibleMiB, bool pro)
    {
        using var test = new BackedKernelMemory(GuestMemoryLayout.BackingBytes);
        var size = flexibleMiB << 20;
        var budget = TitleMemoryBudget.ForPs5(size, pro: pro);
        if (pro)
            Assert.Equal(TitleMemoryBudget.ForPs5(size).DirectBytes + (1216UL << 20), budget.DirectBytes);
        KernelMemoryCompatExports.ConfigureTitleMemory(test.Memory, budget);
        var ctx = test.Context;

        ulong Query(Func<CpuContext, int> export)
        {
            ctx[CpuRegister.Rdi] = test.Output;
            Assert.Equal(0, export(ctx));
            Assert.True(ctx.TryReadUInt64(test.Output, out var value));
            return value;
        }

        _ = KernelMemoryCompatExports.KernelGetDirectMemorySize(ctx);
        Assert.Equal(budget.DirectBytes, ctx[CpuRegister.Rax]);
        Assert.Equal(size, Query(KernelMemoryCompatExports.KernelConfiguredFlexibleMemorySize));
        Assert.Equal(size, Query(KernelMemoryCompatExports.KernelAvailableFlexibleMemorySize));
        test.Allocate(budget.DirectBytes - 0x4000, 0x4000);
        var address = test.Flexible(0x4000);
        Assert.Equal(size - 0x4000, Query(KernelMemoryCompatExports.KernelAvailableFlexibleMemorySize));
        Assert.True(ctx.TryWriteUInt64(test.Output, 0));
        ctx[CpuRegister.Rdi] = test.Output;
        ctx[CpuRegister.Rsi] = size;
        ctx[CpuRegister.Rdx] = 0x33;
        ctx[CpuRegister.Rcx] = 0;
        Assert.Equal(unchecked((int)0x8002000C), KernelMemoryCompatExports.KernelMapFlexibleMemory(ctx));
        Assert.Equal(0, test.Unmap(address, 0x4000));
        Assert.Equal(size, Query(KernelMemoryCompatExports.KernelAvailableFlexibleMemorySize));
    }

    // Demon's Souls takes all direct memory at start-up, however much there is, and then asks for two blocks for the
    // upscaler. Both allocations failed, the game stopped itself and went on with pointers it had never set.
    [Theory]
    [InlineData(false, true)]
    [InlineData(false, false)] // nothing makes the title upscale: it gets what a PS5 has
    [InlineData(true, true)] // a PS5 Pro has the memory
    public void ATitleMadeToUpscaleCanAlwaysAllocateTheUpscalersMemory(bool pro, bool upscaled)
    {
        const ulong Block = 0x10000;
        using var test = new BackedKernelMemory(GuestMemoryLayout.BackingBytes);
        var budget = TitleMemoryBudget.ForPs5();
        KernelMemoryCompatExports.ConfigureTitleMemory(test.Memory, budget);
        var ctx = test.Context;
        test.Allocate(0, budget.DirectBytes);
        var previousPro = ConsoleHardware.IsPro;
        ConsoleHardware.Configure(pro);
        SuperResolutionSettings.SetForTests(upscaled ? SuperResolutionQuality.Quality : null, null);
        try
        {
            var addresses = new List<ulong>();
            foreach (var requirement in new Func<CpuContext, int>[]
                     { PsmlExports.PsmlMfsrGetSharedResourcesInitRequirement, PsmlExports.PsmlMfsrGetContextBufferRequirement800M3_2 })
            {
                ctx[CpuRegister.Rdi] = test.Output;
                Assert.Equal(0, requirement(ctx));
                Assert.Equal(0, requirement(ctx)); // asking twice does not add twice
                Assert.True(ctx.TryReadUInt64(test.Output, out var size));
                Assert.Equal(Block, size);

                ctx[CpuRegister.Rdi] = size;
                ctx[CpuRegister.Rsi] = Block;
                ctx[CpuRegister.Rdx] = 0xC;
                ctx[CpuRegister.Rcx] = test.Output;
                var result = KernelMemoryCompatExports.KernelAllocateMainDirectMemory(ctx);
                Assert.Equal(upscaled && !pro, result == 0);
                if (result != 0) continue;
                Assert.True(ctx.TryReadUInt64(test.Output, out var address));
                addresses.Add(address);
                Assert.True(test.Memory.IsBackedRange(test.Map(address, Block), Block));
            }

            _ = KernelMemoryCompatExports.KernelGetDirectMemorySize(ctx);
            Assert.Equal(budget.DirectBytes + (ulong)addresses.Count * Block, ctx[CpuRegister.Rax]);
            Assert.Equal(upscaled && !pro ? [budget.DirectBytes, budget.DirectBytes + Block] : [], addresses);
        }
        finally
        {
            SuperResolutionSettings.SetForTests(null, null);
            ConsoleHardware.Configure(previousPro);
        }
    }

    [Fact]
    public void ProTitlePageTablesAreCheckedAgainstTheProBudget()
    {
        const ulong MiB = 1UL << 20;
        Assert.Equal(TitleMemoryBudget.ForPs5(), TitleMemoryBudget.ForPs5(448 * MiB, ammTableMiB: 12352));
        var budget = TitleMemoryBudget.ForPs5(448 * MiB, ammTableMiB: 12352, pro: true);
        Assert.Equal(1216 * MiB, budget.DirectBytes);
        Assert.Equal(448 * MiB, budget.FlexibleBytes);
    }

    [Fact]
    public void BatchRemapCanExtendAnUnmappedReservationWithoutOverwritingMappings()
    {
        using var test = new BackedKernelMemory();
        var address = SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport.ProbeGuestAddress(test.Host, 0x420000);
        test.Allocate(0, 0x410000);
        test.Map(0, 0x200000, address);
        test.Map(0x200000, 0x10000, address + 0x200000);
        Assert.Equal(0, test.Unmap(address, 0x210000));

        var entriesAddress = test.Output + 0x200;
        for (var index = 0; index < 3; index++)
        {
            var entryAddress = entriesAddress + (ulong)index * 32;
            var offset = (ulong)index * 0x200000;
            Assert.True(test.Context.TryWriteUInt64(entryAddress, address + offset));
            Assert.True(test.Context.TryWriteUInt64(entryAddress + 8, offset));
            Assert.True(test.Context.TryWriteUInt64(entryAddress + 16, index == 2 ? 0x10000UL : 0x200000UL));
            Assert.True(test.Context.TryWriteUInt64(entryAddress + 24, 0xF2));
        }
        test.Context[CpuRegister.Rdi] = entriesAddress;
        test.Context[CpuRegister.Rsi] = 3;
        test.Context[CpuRegister.Rdx] = test.Output + 0x300;
        test.Context[CpuRegister.Rcx] = 0x90;
        Assert.Equal(0, KernelMemoryCompatExports.KernelBatchMap2(test.Context));
        Assert.True(test.Context.TryReadUInt32(test.Output + 0x300, out var processed));
        Assert.Equal(3u, processed);
        Assert.True(test.Memory.IsBackedRange(address, 0x410000));
        Assert.True(test.Context.TryWriteUInt64(address, 0x123456789ABCDEF0));

        Assert.Equal(unchecked((int)0x8002000C), KernelMemoryCompatExports.KernelBatchMap2(test.Context));
        Assert.True(test.Context.TryReadUInt32(test.Output + 0x300, out processed));
        Assert.Equal(0u, processed);
        Assert.True(test.Context.TryReadUInt64(address, out var value));
        Assert.Equal(0x123456789ABCDEF0UL, value);
    }

    [Fact]
    public void MacOsFlexibleMappingExcludesReservedGraphicsMemory()
    {
        if (!OperatingSystem.IsMacOS()) return;

        using var test = new BackedKernelMemory();
        var previousPool = KernelMemoryCompatExports.SetFlexibleBackingForTests(
            new FlexibleBackingPool(0x4000000, 0x4000000));
        try
        {
            // Fail on the first search in the reserved graphics memory region.
            test.Host.BeforeReserveHole = (address, size) =>
                Assert.True(address >= 0x70_0000_0000 || address + size <= 0x10_0000_0000,
                    "The allocation search entered macOS's reserved GPU window.");
            Assert.True(test.Context.TryWriteUInt64(test.Output, 0));
            test.Context[CpuRegister.Rdi] = test.Output;
            test.Context[CpuRegister.Rsi] = 20 * 1024 * 1024;
            test.Context[CpuRegister.Rdx] = 3;
            test.Context[CpuRegister.Rcx] = 0x8000;

            Assert.Equal(0, KernelMemoryCompatExports.KernelMapFlexibleMemoryInternal(test.Context));
            Assert.True(test.Context.TryReadUInt64(test.Output, out var mapped));
            Assert.True(test.Context.TryWriteUInt64(mapped, 0x123456789ABCDEF0));
            Assert.True(test.Context.TryReadUInt64(mapped, out var value));
            Assert.Equal(0x123456789ABCDEF0UL, value);
        }
        finally
        {
            KernelMemoryCompatExports.ResetBackingMappings(test.Memory);
            KernelMemoryCompatExports.SetFlexibleBackingForTests(previousPool);
        }
    }

    [NativePageProtectionTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void ReservationLetsPendingGpuReadsFinishBeforeTakingMappingLocks(bool replaceMapping)
    {
        using var test = new BackedKernelMemory();
        // A free PRT-area address: a fixed one can already be taken by the runtime's own reservations.
        var address = SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport.ProbeGuestAddress(test.Host, 0x10000);
        test.Reserve(0x10000, address);
        SetPrtAperture(test, address, 0x10000);
        using var memory = new GuestGpuMemory(test.Memory);
        GuestGpuMemoryHook.Attach(memory);
        try
        {
            test.Allocate(0, 0x4000);
            test.Map(0, 0x4000, address);
            Assert.True(memory.Covers(address, 0x4000));
            var relay = new PendingReadRelay(() =>
            {
                var bytes = new byte[0x10000];
                Assert.True(KernelMemoryCompatExports.TryReadPrtBacking(test.Memory, address, bytes));
            });
            memory.AttachGpuQueue(relay, null);
            var reserved = test.Reserve(0x10000, replaceMapping ? address : 0);
            // Replacing a GPU-registered mapping goes through the GPU queue so the pending read
            // finishes first. A kernel-placed reservation lands in free address space the GPU
            // cannot be reading, so it does not wait for the queue.
            Assert.Equal(replaceMapping ? 1 : 0, relay.DispatchCount);
            if (replaceMapping)
                Assert.Equal(address, reserved);
            else
                Assert.NotEqual(address, reserved);
            Assert.Equal(!replaceMapping, memory.Covers(address, 0x4000));
            Assert.Equal((reserved, reserved + 0x10000), test.Query(reserved));
        }
        finally
        {
            memory.AttachGpuQueue(null, null);
            GuestGpuMemoryHook.Attach(null);
            SetPrtAperture(test, address, 0);
        }
    }

    private sealed class PendingReadRelay(Action readPendingImage) : IGpuQueueRelay
    {
        public bool IsGpuQueueThread { get; private set; }
        public int DispatchCount { get; private set; }
        public void Post(Action work) => RunOnGpuQueue(work);
        public void RunOnGpuQueue(Action work) => _ = TryRunOnGpuQueue(work);

        public bool TryRunOnGpuQueue(Action work)
        {
            DispatchCount++;
            // A blocked read must fail the test, not leave its host waiting forever.
            Task.Run(readPendingImage).WaitAsync(TimeSpan.FromSeconds(10)).GetAwaiter().GetResult();
            IsGpuQueueThread = true;
            try { work(); }
            finally { IsGpuQueueThread = false; }
            return true;
        }
    }

    [NativePageProtectionTheory]
    [InlineData("direct")]
    [InlineData("flexible")]
    [InlineData("unmap")]
    [InlineData("release")]
    [InlineData("checked-release")]
    [InlineData("reset")]
    [InlineData("batch")]
    public void MappingChangesLetPendingGpuReadsFinish(string operation)
    {
        using var test = new BackedKernelMemory();
        var previousPool = KernelMemoryCompatExports.SetFlexibleBackingForTests(new FlexibleBackingPool(0x4000000, 0x4000000));
        // A free PRT-area address: a fixed one can already be taken by the runtime's own reservations.
        var address = SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport.ProbeGuestAddress(test.Host, 0x10000);
        test.Reserve(0x10000, address);
        SetPrtAperture(test, address, 0x10000);
        using var memory = new GuestGpuMemory(test.Memory);
        GuestGpuMemoryHook.Attach(memory);
        try
        {
            test.Allocate(0, 0x8000);
            test.Map(0, 0x4000, address);
            var relay = new PendingReadRelay(() =>
                Assert.True(KernelMemoryCompatExports.TryReadPrtBacking(test.Memory, address, new byte[0x10000])));
            memory.AttachGpuQueue(relay, null);
            switch (operation)
            {
                case "direct":
                    Assert.Equal(address, test.Map(0x4000, 0x4000, address));
                    break;
                case "flexible":
                    Assert.Equal(address, test.Flexible(0x4000, address));
                    break;
                case "unmap":
                    Assert.Equal(0, test.Unmap(address, 0x4000));
                    break;
                case "release":
                    test.Context[CpuRegister.Rdi] = 0;
                    test.Context[CpuRegister.Rsi] = 0x8000;
                    Assert.Equal(0, KernelMemoryCompatExports.KernelReleaseDirectMemory(test.Context));
                    break;
                case "checked-release":
                    Assert.Equal(0, test.Release(0, 0x8000));
                    break;
                case "reset":
                    KernelMemoryCompatExports.ResetBackingMappings(test.Memory);
                    break;
                case "batch":
                    var entryAddress = test.Output + 0x200;
                    Assert.True(test.Context.TryWriteUInt64(entryAddress, address));
                    Assert.True(test.Context.TryWriteUInt64(entryAddress + 8, 0x4000));
                    Assert.True(test.Context.TryWriteUInt64(entryAddress + 16, 0x4000));
                    Assert.True(test.Context.TryWriteUInt64(entryAddress + 24, 0x33));
                    test.Context[CpuRegister.Rdi] = entryAddress;
                    test.Context[CpuRegister.Rsi] = 1;
                    test.Context[CpuRegister.Rdx] = test.Output + 0x240;
                    Assert.Equal(0, KernelMemoryCompatExports.KernelBatchMap(test.Context));
                    Assert.True(test.Context.TryReadUInt32(test.Output + 0x240, out var processed));
                    Assert.Equal(1u, processed);
                    break;
            }
            Assert.Equal(1, relay.DispatchCount);
            Assert.Equal(operation is "direct" or "flexible" or "batch", memory.Covers(address, 0x4000));
        }
        finally
        {
            memory.AttachGpuQueue(null, null);
            GuestGpuMemoryHook.Attach(null);
            SetPrtAperture(test, address, 0);
            KernelMemoryCompatExports.ResetBackingMappings(test.Memory);
            KernelMemoryCompatExports.SetFlexibleBackingForTests(previousPool);
        }
    }

    // A guest munmap of a piece of a larger direct mapping maps the rest of its view again. The pages on both sides of the
    // hole keep the protection the GPU memory gave them, so a CPU store to a page the GPU owns still faults.
    [NativePageProtectionFact]
    public void PartialMunmapKeepsTheGpuWatchesOfTheRestOfTheMapping()
    {
        using var test = new BackedKernelMemory();
        var address = SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport.ProbeGuestAddress(test.Host, 0x30000);
        using var memory = new GuestGpuMemory(test.Memory);
        GuestGpuMemoryHook.Attach(memory);
        var below = address + 0xF000;
        var above = address + 0x20000;
        var watching = false;
        try
        {
            test.Allocate(0, 0x30000);
            Assert.Equal(address, test.Map(0, 0x30000, address));
            Assert.True(memory.Covers(address, 0x30000));
            memory.Pages.AddWatch(below, 0x1000, blockReads: false);
            memory.Pages.AddWatch(above, 0x1000, blockReads: true);
            watching = true;
            ExpectAccess("before the munmap");
            Assert.Equal(0, test.Unmap(address + 0x10000, 0x10000));
            Assert.False(memory.Covers(address + 0x10000, 0x10000));
            ExpectAccess("after the munmap");
        }
        finally
        {
            if (watching)
            {
                memory.Pages.RemoveWatch(below, 0x1000, blockReads: false);
                memory.Pages.RemoveWatch(above, 0x1000, blockReads: true);
            }

            GuestGpuMemoryHook.Attach(null);
        }

        void ExpectAccess(string step)
        {
            SharpEmu.Libs.Tests.Memory.NativePageProtection.Expect(HostMemory.PAGE_READONLY, below, $"write-watched page below the hole {step}");
            SharpEmu.Libs.Tests.Memory.NativePageProtection.Expect(HostMemory.PAGE_NOACCESS, above, $"read-watched page above the hole {step}");
            SharpEmu.Libs.Tests.Memory.NativePageProtection.Expect(HostMemory.PAGE_READWRITE, address, $"unwatched page {step}");
        }
    }

    [Fact]
    public void SparseImageReadCopiesResidentRangesAndClearsReservedGaps()
    {
        using var test = new BackedKernelMemory();
        const int size = 0x10000;
        var address = SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport.ProbeGuestAddress(test.Host, size);
        test.Reserve(size, address);
        test.Allocate(0, 0x8000);
        test.Map(0, 0x4000, address);
        test.Map(0x4000, 0x4000, address + 0xC000);
        SetPrtAperture(test, address, size);
        try
        {
            Assert.True(test.Memory.TryWriteBacking(address, Enumerable.Repeat((byte)0x35, 0x4000).ToArray()));
            Assert.True(test.Memory.TryWriteBacking(address + 0xC000, Enumerable.Repeat((byte)0x72, 0x4000).ToArray()));
            var result = Enumerable.Repeat((byte)0xFF, size).ToArray();
            Assert.False(test.Memory.TryReadBacking(address, result));
            Assert.True(KernelMemoryCompatExports.TryReadPrtBacking(test.Memory, address, result));
            Assert.All(result[..0x4000], value => Assert.Equal(0x35, value));
            Assert.All(result[0x4000..0xC000], value => Assert.Equal(0, value));
            Assert.All(result[0xC000..], value => Assert.Equal(0x72, value));
            Assert.True(KernelMemoryCompatExports.TryReadPrtBacking(test.Memory, address + 0x3FF0, result.AsSpan(0, 32)));
            Assert.All(result[..16], value => Assert.Equal(0x35, value));
            Assert.All(result[16..32], value => Assert.Equal(0, value));
        }
        finally
        {
            SetPrtAperture(test, address, 0);
        }
    }

    [Fact]
    public void LargeSparseImageReadPlacesEveryPieceAndClearsTheGaps()
    {
        using var test = new BackedKernelMemory();
        const int size = 0x400000;
        const int first = 0xD0000;
        const int second = 0x2B0000;
        var address = SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport.ProbeGuestAddress(test.Host, size);
        test.Reserve(size, address);
        test.Allocate(0, first + 0x90000);
        test.Map(0, first, address);
        test.Map(first, 0x90000, address + second);
        SetPrtAperture(test, address, size);
        try
        {
            var expected = new byte[size];
            new System.Random(5).NextBytes(expected.AsSpan(0, first));
            new System.Random(6).NextBytes(expected.AsSpan(second, 0x90000));
            Assert.True(test.Memory.TryWriteBacking(address, expected.AsSpan(0, first)));
            Assert.True(test.Memory.TryWriteBacking(address + second, expected.AsSpan(second, 0x90000)));
            var result = Enumerable.Repeat((byte)0xFF, size).ToArray();

            Assert.True(KernelMemoryCompatExports.TryReadPrtBacking(test.Memory, address, result));

            Assert.True(expected.AsSpan().SequenceEqual(result));
        }
        finally
        {
            SetPrtAperture(test, address, 0);
        }
    }

    [Fact]
    public void SparseImageReadZeroesUnresidentApertureRangesAndRejectsOutsideIt()
    {
        using var test = new BackedKernelMemory();
        var address = SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport.ProbeGuestAddress(test.Host, 0x20000);
        test.Reserve(0x10000, address);
        SetPrtAperture(test, address, 0x20000);
        try
        {
            var result = Enumerable.Repeat((byte)0xAB, 0x20000).ToArray();
            Assert.True(KernelMemoryCompatExports.TryReadPrtBacking(test.Memory, address, result));
            Assert.All(result, value => Assert.Equal(0, value));
            var untouched = Enumerable.Repeat((byte)0xAB, 0x4000).ToArray();
            Assert.False(KernelMemoryCompatExports.TryReadPrtBacking(test.Memory, ulong.MaxValue, untouched));
            Assert.False(KernelMemoryCompatExports.TryReadPrtBacking(test.Memory, address, Span<byte>.Empty));
            SetPrtAperture(test, address, 0);
            Assert.False(KernelMemoryCompatExports.TryReadPrtBacking(test.Memory, address, untouched));
            Assert.All(untouched, value => Assert.Equal(0xAB, value));
        }
        finally
        {
            SetPrtAperture(test, address, 0);
        }
    }

    [Fact]
    public void PrtWriteLandsOnlyInMappedSlices()
    {
        using var test = new BackedKernelMemory();
        var address = SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport.ProbeGuestAddress(test.Host, 0x10000);
        test.Reserve(0x10000, address);
        SetPrtAperture(test, address, 0x10000);
        try
        {
            test.Allocate(0, 0x8000);
            test.Map(0, 0x4000, address);
            test.Map(0x4000, 0x4000, address + 0xC000);
            var payload = Enumerable.Repeat((byte)0x66, 0x10000).ToArray();
            Assert.True(KernelMemoryCompatExports.TryWritePrtBacking(test.Memory, address, payload));
            var actual = new byte[0x10000];
            Assert.True(KernelMemoryCompatExports.TryReadPrtBacking(test.Memory, address, actual));
            Assert.All(actual.Take(0x4000), value => Assert.Equal((byte)0x66, value));
            Assert.All(actual.Skip(0x4000).Take(0x8000), value => Assert.Equal((byte)0, value));
            Assert.All(actual.Skip(0xC000), value => Assert.Equal((byte)0x66, value));
        }
        finally { SetPrtAperture(test, address, 0); }
    }

    [Fact]
    public void SparseImageLandingKeepsANewerPublishedPageWhenAnotherPageIsUnmapped()
    {
        using var device = new HeadlessVulkanFixture();
        if (device.Vulkan is not { } vulkan) return;
        using var test = new BackedKernelMemory();
        using var harness = new CacheHarness(vulkan, memory: test.Memory);
        const uint size = 0x10000;
        var address = SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport.ProbeGuestAddress(test.Host, size);
        test.Allocate(0, size);
        test.Reserve(size, address);
        SetPrtAperture(test, address, size);
        try
        {
            test.Map(0, size, address);
            harness.Gpu.Register(address, size, ImageCacheTestSupport.ReadWrite);
            var request = ImageCacheTestSupport.LinearRequest(address, size, GpuFormat.R32Uint,
                GuestPixelFormat.Bits32UInt, GuestImageType.Color2D, new GpuExtent3D(128, 128, 1), 1, 4, 1);
            var image = harness.Acquire(ref request);
            harness.Worker.Run(() =>
            {
                harness.Scheduler.Finish();
                Assert.True(harness.Images.TryClearImageFromBuffer(address, size, 0x11111111));
                Assert.True(harness.Images.TryDownloadForTest(image));
                harness.Scheduler.Wait(harness.Scheduler.CurrentTick - 1);
                Assert.Equal(0u, harness.ReadUInt32(address));
                // The old backing was fully resident when the GPU copy was recorded.
                Assert.Equal(0, test.Unmap(address + 0x4000, 0x4000));
                Assert.True(test.Memory.TryWriteBacking(address + 0x8000, BitConverter.GetBytes(0x22222222u)));
                harness.Scheduler.Finish();
                harness.Scheduler.WaitForAllPriorityOperations();
            });

            var all = new byte[size];
            Assert.True(KernelMemoryCompatExports.TryReadPrtBacking(test.Memory, address, all));
            Assert.Equal(0x11111111u, BitConverter.ToUInt32(all, 0));
            Assert.Equal(0u, BitConverter.ToUInt32(all, 0x4000));
            Assert.Equal(0x22222222u, BitConverter.ToUInt32(all, 0x8000));
            Assert.Equal(0x11111111u, BitConverter.ToUInt32(all, 0xC000));
            harness.Shutdown();
            vulkan.AssertNoValidationMessages();
        }
        finally { SetPrtAperture(test, address, 0); }
    }

    private static void SetPrtAperture(BackedKernelMemory test, ulong address, ulong size)
    {
        test.Context[CpuRegister.Rdi] = 0;
        test.Context[CpuRegister.Rsi] = address;
        test.Context[CpuRegister.Rdx] = size;
        Assert.Equal(0, KernelRuntimeCompatExports.KernelSetPrtAperture(test.Context));
    }

    [Fact]
    public void NonFixedReservationHintDoesNotReuseAnExistingReservation()
    {
        using var test = new BackedKernelMemory();
        const ulong size = 0x4000000;
        var first = test.Reserve(size);
        Assert.True(test.Context.TryWriteUInt64(test.Output, first));
        test.Context[CpuRegister.Rdi] = test.Output;
        test.Context[CpuRegister.Rsi] = 0x10000;
        test.Context[CpuRegister.Rdx] = 0;
        test.Context[CpuRegister.Rcx] = 0;

        Assert.Equal(0, KernelRuntimeCompatExports.KernelReserveVirtualRange(test.Context));
        Assert.True(test.Context.TryReadUInt64(test.Output, out var second));
        Assert.True(second >= first + size);
        // Neighbouring reservations coalesce into one map entry, as the kernel reports them.
        var expected = second == first + size
            ? (first, second + 0x10000UL)
            : (first, first + size);
        Assert.Equal(expected, test.Query(first));
        Assert.Equal(second == first + size ? expected : (second, second + 0x10000UL), test.Query(second));
    }

    // Reserves 512 GiB, which does not reliably fit beside anything else on a
    // host that withholds the low guest range. See GuestAddressSpaceRequirements.
    [RoomyGuestAddressSpaceFact]
    public void LargeVirtualReservationFallsBackToSparseGuestRange()
    {
        using var test = new BackedKernelMemory();
        const ulong size = 0x8000000000;
        test.Host.FailReserveHoleWhen = (_, requestedSize) => requestedSize >= size;

        var address = test.Reserve(size);
        Assert.NotEqual(0UL, address);
        Assert.Equal((address, address + size), test.Query(address));

        test.Allocate(0, 0x4000);
        Assert.Equal(address, test.Map(0, 0x4000, address));
        Assert.Equal((address, address + 0x4000), test.Query(address));
    }

    // Unreal's first memory call: 768 GiB of address space anywhere, hinted at the start of the application area.
    private const ulong WholeAreaHint = 0x10_0000_0000;
    private const ulong WholeAreaSize = 0xC0_0000_0000;

    private static int ReserveWholeArea(BackedKernelMemory test, out ulong address, CpuContext? context = null)
    {
        test.Host.FailReserveHoleWhen = (_, requestedSize) => requestedSize >= WholeAreaSize;
        return ReserveWithHint(test, WholeAreaHint, WholeAreaSize, 0x200000, out address, context);
    }

    // sceKernelReserveVirtualRange without the fixed flag: the address is a hint.
    private static int ReserveWithHint(BackedKernelMemory test, ulong hint, ulong size, ulong alignment, out ulong address,
        CpuContext? context = null)
    {
        context ??= test.Context;
        Assert.True(context.TryWriteUInt64(test.Output, hint));
        context[CpuRegister.Rdi] = test.Output;
        context[CpuRegister.Rsi] = size;
        context[CpuRegister.Rdx] = 0;
        context[CpuRegister.Rcx] = alignment;
        var result = KernelRuntimeCompatExports.KernelReserveVirtualRange(context);
        Assert.True(context.TryReadUInt64(test.Output, out address));
        return result;
    }

    private static int TrySetPrtAperture(BackedKernelMemory test, ulong apertureBase, ulong size)
    {
        test.Context[CpuRegister.Rdi] = 0;
        test.Context[CpuRegister.Rsi] = apertureBase;
        test.Context[CpuRegister.Rdx] = size;
        return KernelRuntimeCompatExports.KernelSetPrtAperture(test.Context);
    }

    // A host that blocks the window (or not), for one test; Dispose puts the real host back.
    private sealed class HostKind : IDisposable
    {
        private readonly BackedKernelMemory _test;

        public HostKind(BackedKernelMemory test, bool blocks, bool relocates = false)
        {
            _test = test;
            GuestVaHole.SkipsSearchOverride = true;
            GuestVaHole.BlocksFixedOverride = blocks;
            GuestVaHole.RelocatesOverride = blocks && relocates;
        }

        public void Dispose()
        {
            _ = TrySetPrtAperture(_test, 0x10_0000_0000, 0);
            GuestVaHole.SkipsSearchOverride = null;
            GuestVaHole.BlocksFixedOverride = null;
            GuestVaHole.RelocatesOverride = null;
        }
    }

    private const int NoSpace = unchecked((int)0x8002000C);
    private const ulong ConsoleAreaEnd = 0xFC_0000_0000;
    private const ulong ExtendedAreaEnd = GuestVaHole.SearchEnd + (ConsoleAreaEnd - 0x10_0000_0000);

    [Fact]
    public void ReservationTooLargeForTheSparseApertureKeepsTheGuestHint()
    {
        using var test = new BackedKernelMemory();
        // A host that maps fixed anywhere in the application area.
        using var host = new HostKind(test, blocks: false);
        Assert.Equal(0, ReserveWholeArea(test, out var address));
        Assert.Equal(WholeAreaHint, address);
        Assert.Equal((WholeAreaHint, WholeAreaHint + WholeAreaSize), test.Query(WholeAreaHint));
        Assert.Equal(ConsoleAreaEnd, KernelMemoryCompatExports.ApplicationAreaEnd);
    }

    // Where the host blocks the window the hint cannot hold the range: the title maps inside its reservation
    // at fixed addresses it derives from the base it is given, and a mapping in the window would be served
    // somewhere else while the title writes where it was told (A Game About Digging A Hole died on its first
    // such write, at base + 0x20_0000_0000). The range is placed above the window and may end past the
    // console's application area, and everything the title derives from its base is then served as asked.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ReservationTooLargeForTheAreaLeftAboveTheBlockedWindowIsPlacedAboveItAndMapsWhereAsked(bool relocates)
    {
        using var test = new BackedKernelMemory();
        using var host = new HostKind(test, blocks: true, relocates);
        Assert.Equal(ExtendedAreaEnd, GuestVaHole.ExtendedAreaEnd);
        Assert.Equal(ConsoleAreaEnd, KernelMemoryCompatExports.ApplicationAreaEnd);
        Assert.Equal(0, ReserveWholeArea(test, out var address));
        Assert.Equal(GuestVaHole.SearchEnd, address);
        Assert.False(GuestVaHole.Overlaps(address, WholeAreaSize));
        Assert.True(address + WholeAreaSize <= ExtendedAreaEnd);
        Assert.Equal((address, address + WholeAreaSize), test.Query(address));
        Assert.Equal(ExtendedAreaEnd, KernelMemoryCompatExports.ApplicationAreaEnd);

        // The title's layout: memory, then a 256 GiB PRT aperture, then 1 GiB of frame buffers.
        Assert.Equal(0, TrySetPrtAperture(test, address + 0x7F_C000_0000, 0x40_0000_0000));
        Assert.True(KernelRuntimeCompatExports.ContainsConfiguredPrtRange(address + 0xBF_BFFF_C000, 0x4000));

        // Its first fixed mapping, and one in the frame-buffer range past the console's area.
        test.Allocate(0, 0x8000);
        foreach (var (offset, target) in new[] { (0UL, address + 0x20_0000_0000), (0x4000UL, address + 0xBF_C000_0000) })
        {
            Assert.Equal(target, test.Map(offset, 0x4000, target));
            Assert.True(test.Memory.IsBackedRange(target, 0x4000));
            Assert.True(test.Context.TryWriteUInt64(target, 0x1122_3344_5566_7788));
            Assert.True(test.Context.TryReadUInt64(target, out var stored));
            Assert.Equal(0x1122_3344_5566_7788UL, stored);
            Assert.Equal((target, target + 0x4000), test.Query(target));
        }
        Assert.Equal(0, KernelMemoryCompatExports.FixedRequestsRelocatedIntoPastAreaReservation);
    }

    // A second range that size has no room left in the area: it is not put into the window either.
    [Fact]
    public void ASecondWholeAreaReservationIsNeverPlacedInTheBlockedWindow()
    {
        using var test = new BackedKernelMemory();
        using var host = new HostKind(test, blocks: true, relocates: true);
        Assert.Equal(0, ReserveWholeArea(test, out var first));
        Assert.Equal(GuestVaHole.SearchEnd, first);
        // The host refuses a hold this size (FailReserveHoleWhen), so nothing else can serve it.
        Assert.Equal(NoSpace, ReserveWholeArea(test, out _));
        Assert.Equal((first, first + WholeAreaSize), test.Query(first));
    }

    // The area is extended for the title that needed it and for no other: without such a reservation a
    // host that blocks the window hands out nothing past the console's end, and refuses an aperture there.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void WithoutSuchAReservationTheAreaEndsWhereTheConsolesDoes(bool blocks)
    {
        using var test = new BackedKernelMemory();
        using var host = new HostKind(test, blocks, relocates: true);

        // A hint just below the end, for more than is left there.
        Assert.Equal(NoSpace, ReserveWithHint(test, ConsoleAreaEnd - 0x4000, 0x8000, 0x4000, out _));
        // A range kept in the mapping table alone (64 GiB and up) stays below the end too.
        Assert.Equal(0, ReserveWithHint(test, WholeAreaHint, 0x10_0000_0000, 0x200000, out var large));
        Assert.True(large + 0x10_0000_0000 <= ConsoleAreaEnd);
        Assert.False(GuestVaHole.BlocksFixed && GuestVaHole.Overlaps(large, 0x10_0000_0000));
        // One whose hint runs into a mapping near the end: the area could hold it lower down, so it does
        // not extend the area. The hint is a lower bound, and nothing is left above it.
        const ulong taken = ConsoleAreaEnd - 0x10_0000_0000;
        Assert.Equal(taken, test.Reserve(0x4000, taken));
        test.Host.FailReserveHoleWhen = (_, requestedSize) => requestedSize >= 0x10_0000_0000;
        Assert.Equal(NoSpace, ReserveWithHint(test, taken - 0xC_0000_0000, 0x10_0000_0000, 0x200000, out _));
        // The aperture the title of the test above sets, which ends past the console's area.
        Assert.NotEqual(0, TrySetPrtAperture(test, 0xEF_C000_0000, 0x40_0000_0000));
        Assert.Equal(0, TrySetPrtAperture(test, ConsoleAreaEnd - 0x40_0000_0000, 0x40_0000_0000));
        Assert.Equal(ConsoleAreaEnd, KernelMemoryCompatExports.ApplicationAreaEnd);
    }

    // Once the reservation took everything below the console's end, what the kernel places next goes
    // into the rest of the extended area: never into the window, and not past the extended end.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AfterSuchAReservationKernelChosenPlacementsUseTheRestOfTheExtendedArea(bool relocates)
    {
        using var test = new BackedKernelMemory();
        using var host = new HostKind(test, blocks: true, relocates);
        Assert.Equal(0, ReserveWholeArea(test, out var whole));
        var wholeEnd = whole + WholeAreaSize;

        // A small range (held on the host) hinted where nothing is left.
        Assert.Equal(0, ReserveWithHint(test, ConsoleAreaEnd - 0x4000, 0x8000, 0x4000, out var small));
        Assert.True(small >= wholeEnd);
        Assert.True(small + 0x8000 <= ExtendedAreaEnd);
        // It adjoins the reservation, and the query reports the two reserved ranges as one.
        Assert.Equal(small + 0x8000, test.Query(small).End);

        // A second large range (mapping table alone).
        Assert.Equal(0, ReserveWithHint(test, WholeAreaHint, 0x10_0000_0000, 0x200000, out var large));
        Assert.True(large >= wholeEnd);
        Assert.True(large + 0x10_0000_0000 <= ExtendedAreaEnd);
        Assert.True(large >= small + 0x8000 || large + 0x10_0000_0000 <= small);

        // And one that would end past the extended area is refused.
        test.Host.FailReserveHoleWhen = (_, requestedSize) => requestedSize >= 0x10_0000_0000;
        Assert.Equal(NoSpace, ReserveWithHint(test, WholeAreaHint, 0x20_0000_0000, 0x200000, out _));
    }

    // Gen4 GPU descriptors hold 40-bit addresses: such a title is refused instead of being handed a
    // range that passes them, and is not put into the window either.
    [Fact]
    public void AGen4TitleIsRefusedARangeThatFitsOnlyPastTheApplicationArea()
    {
        using var test = new BackedKernelMemory();
        using var host = new HostKind(test, blocks: true, relocates: true);
        var gen4 = new CpuContext(test.Memory, Generation.Gen4);
        Assert.Equal(NoSpace, ReserveWholeArea(test, out _, gen4));
        Assert.Equal(ConsoleAreaEnd, KernelMemoryCompatExports.ApplicationAreaEnd);
        foreach (var address in new[] { GuestVaHole.SearchEnd, WholeAreaHint + GuestVaHole.Shift })
        {
            test.Context[CpuRegister.Rdi] = address;
            test.Context[CpuRegister.Rsi] = 0;
            test.Context[CpuRegister.Rdx] = test.Output + 0x100;
            test.Context[CpuRegister.Rcx] = 0x48;
            Assert.NotEqual(0, KernelMemoryCompatExports.KernelVirtualQuery(test.Context));
        }
    }

    // The reservation covers the range the window's addresses are kept in, so a fixed request inside the
    // window lands in it. It is served (there is nowhere else) and counted, with a warning.
    [Fact]
    public void AFixedRequestInTheWindowThatLandsInTheReservationIsCounted()
    {
        using var test = new BackedKernelMemory();
        using var host = new HostKind(test, blocks: true, relocates: true);
        Assert.Equal(0, ReserveWholeArea(test, out var whole));
        test.Allocate(0, 0x8000);
        Assert.Equal(0, KernelMemoryCompatExports.FixedRequestsRelocatedIntoPastAreaReservation);
        Assert.Equal(0, test.MapResult(0, 0x4000, 0x30_0000_0000));
        Assert.Equal(1, KernelMemoryCompatExports.FixedRequestsRelocatedIntoPastAreaReservation);
        Assert.True(test.Memory.IsBackedRange(0x30_0000_0000 + GuestVaHole.Shift, 0x4000));
        // One the title derives from its base is not such a request.
        Assert.Equal(whole + 0x20_0000_0000, test.Map(0x4000, 0x4000, whole + 0x20_0000_0000));
        Assert.Equal(1, KernelMemoryCompatExports.FixedRequestsRelocatedIntoPastAreaReservation);
    }

    [Fact]
    public void SparseSpanCoversTheReservationAroundMappedPieces()
    {
        using var test = new BackedKernelMemory();
        const ulong size = 0x400000;
        var start = test.Reserve(size);
        test.Allocate(0, 0x20000);
        Assert.Equal(start, test.Map(0, 0x10000, start));
        Assert.Equal(start + 0x30000, test.Map(0x10000, 0x10000, start + 0x30000));

        var runs = new List<GuestSpan>();
        Assert.True(KernelMemoryCompatExports.TryResolveSparseSpan(start, 0x40000, 1UL << 34, runs, out var begin, out var end));
        Assert.Equal([new GuestSpan(start, 0x10000), new GuestSpan(start + 0x30000, 0x10000)], runs);
        Assert.True(begin <= start);
        Assert.True(end >= start + size);

        // A range mapped throughout, one that starts in a hole, and a span over the limit keep their mapped prefix.
        Assert.False(KernelMemoryCompatExports.TryResolveSparseSpan(start, 0x10000, 1UL << 34, runs, out _, out _));
        Assert.False(KernelMemoryCompatExports.TryResolveSparseSpan(start + 0x10000, 0x30000, 1UL << 34, runs, out _, out _));
        Assert.False(KernelMemoryCompatExports.TryResolveSparseSpan(start, 0x40000, 0x100000, runs, out _, out _));
    }

    [Fact]
    public void AddressSearchUsesTheFullReservationExtent()
    {
        using var test = new BackedKernelMemory();
        const ulong size = 0x40000000;
        var start = test.Reserve(size);
        var query = typeof(KernelMemoryCompatExports).GetMethod("GetMappingSlices",
            System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)!;
        var regions = (Array)query.Invoke(null, [start + 0x10000, 0x10000UL, false])!;
        var region = Assert.Single(regions.Cast<object>());
        Assert.Equal(start, (ulong)region.GetType().GetProperty("Address")!.GetValue(region)!);
        Assert.Equal(size, (ulong)region.GetType().GetProperty("Length")!.GetValue(region)!);
        test.Allocate(0, 0x10000);
        // The search runs over the shared host address space, so a range another test
        // frees below the reservation may be picked; only a pick inside it is wrong.
        var mapped = test.Map(0, 0x10000);
        Assert.True(mapped >= start + size || mapped + 0x10000 <= start);
    }

    [Fact]
    public void AddressSearchSkipsReservationsBeforeCallingTheBackingStore()
    {
        using var test = new BackedKernelMemory();
        const ulong pageSize = 0x4000;
        var start = test.Reserve(64 * pageSize);
        for (var index = 0UL; index < 64; index++)
            test.Reserve(pageSize, start + index * pageSize);
        var backing = new AddressSearchRecorder();
        var method = typeof(KernelMemoryCompatExports).GetMethod("TrySelectBackingAddress",
            System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)!;
        object[] arguments = [backing, start, pageSize, pageSize, 0UL, 0UL, false, 0UL];

        Assert.True((bool)method.Invoke(null, arguments)!);

        Assert.Equal(start + 64 * pageSize, (ulong)arguments[5]);
        Assert.Equal(new[] { start + 64 * pageSize }, backing.SearchStarts);
    }

    [Fact]
    public void AddressSearchKeepsTheFirstAlignedGap()
    {
        using var test = new BackedKernelMemory();
        const ulong alignment = 0x10000;

        // Reserve with the same alignment the search below asks for. Without
        // it the reservation only has to be guest-page aligned, and then
        // start + alignment is not an aligned address, so the search correctly
        // returns the next aligned one inside the gap instead. Which of the two
        // happens depends on where the host left its free space: it was aligned
        // by luck until an Apple Silicon host started handing out ranges from
        // its own allocation base.
        var start = test.Reserve(8 * alignment, alignment: alignment);
        Assert.Equal(0UL, start % alignment);
        Assert.Equal(0, test.Unmap(start + alignment, 3 * alignment));
        var method = typeof(KernelMemoryCompatExports).GetMethod("FindAvailableMappingAddress",
            System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)!;

        Assert.Equal(start + alignment,
            (ulong)method.Invoke(null, [start + 0x4000, 2 * alignment, alignment])!);
        Assert.Equal(start + 8 * alignment,
            (ulong)method.Invoke(null, [start, 4 * alignment, alignment])!);
        Assert.Equal(0UL,
            (ulong)method.Invoke(null, [ulong.MaxValue - 0x3FFF, alignment, alignment])!);
    }

    [Fact]
    public void UnhintedAddressSearchPreservesPlatformAllocationOrder()
    {
        using var test = new BackedKernelMemory();
        var backing = new AddressSearchRecorder();
        var method = typeof(KernelMemoryCompatExports).GetMethod("TrySelectBackingAddress",
            System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)!;
        object[] arguments = [backing, 0UL, 0x4000UL, 0x4000UL, 0UL, 0UL, false, 0UL];

        Assert.True((bool)method.Invoke(null, arguments)!);
        Assert.Equal(!OperatingSystem.IsWindows(), backing.PreferredOwnedReservation);
        Assert.Single(backing.SearchStarts);
    }

    private sealed class AddressSearchRecorder : IGuestBackedSpace
    {
        public bool PreferredOwnedReservation { get; private set; }
        public List<ulong> SearchStarts { get; } = [];
        public bool TryHoldAvailableRange(ulong searchStart, ulong size, ulong alignment, out ulong address)
        {
            PreferredOwnedReservation = true;
            return TryHoldRangeAtOrAbove(searchStart, size, alignment, out address);
        }
        public bool TryHoldRangeAtOrAbove(ulong searchStart, ulong size, ulong alignment, out ulong address)
        {
            SearchStarts.Add(searchStart);
            address = searchStart;
            return true;
        }
        public bool TryHoldRange(ulong address, ulong size) => throw new NotSupportedException();
        public bool TryMapBacked(ulong address, ulong size, ulong backingOffset, GuestPageProtection protection,
            out HostViewFailure failure) => throw new NotSupportedException();
        public bool TryUnmapBacked(ulong address, ulong size) => throw new NotSupportedException();
        public bool IsBackedRange(ulong address, ulong size) => false;
        public bool IsBackedView(ulong address) => false;
        public bool TryWriteBacking(ulong address, ReadOnlySpan<byte> data) => throw new NotSupportedException();
        public bool TryReadBacking(ulong address, Span<byte> data) => throw new NotSupportedException();
        public bool TryClearBacking(ulong offset, ulong size) => throw new NotSupportedException();
    }

    [Theory]
    [InlineData(0UL, 0UL)]
    [InlineData(0x4000UL, 0UL)]
    [InlineData(0UL, 0x8000UL)]
    public void NonFixedDirectMappingReusesAReservedHint(ulong hintOffset, ulong splitOffset)
    {
        using var test = new BackedKernelMemory();
        var start = test.Reserve(0x40000);
        if (splitOffset != 0)
            test.Reserve(splitOffset, start);
        test.Allocate(0, 0x10000);
        Assert.True(test.Context.TryWriteUInt64(test.Output, start + hintOffset));
        test.Context[CpuRegister.Rdi] = test.Output;
        test.Context[CpuRegister.Rsi] = 0x10000;
        test.Context[CpuRegister.Rdx] = 0x33;
        test.Context[CpuRegister.Rcx] = 0;
        test.Context[CpuRegister.R8] = 0;
        test.Context[CpuRegister.R9] = 0;

        Assert.Equal(0, KernelMemoryCompatExports.KernelMapDirectMemory(test.Context));
        Assert.True(test.Context.TryReadUInt64(test.Output, out var address));
        Assert.Equal(start + hintOffset, address);
        Assert.True(test.Memory.IsBackedRange(address, 0x10000));
    }

    [Fact]
    public void NonFixedDirectMappingSkipsAllReservationsTouchedByACandidate()
    {
        using var test = new BackedKernelMemory();
        var start = test.Reserve(0x40000);
        Assert.Equal(0, test.Unmap(start, 0x40000));
        test.Reserve(0x4000, start);
        test.Reserve(0x4000, start + 0x8000);
        test.Allocate(0, 0x10000);
        Assert.True(test.Context.TryWriteUInt64(test.Output, start));
        test.Context[CpuRegister.Rdi] = test.Output;
        test.Context[CpuRegister.Rsi] = 0x10000;
        test.Context[CpuRegister.Rdx] = 0x33;
        test.Context[CpuRegister.Rcx] = 0;
        test.Context[CpuRegister.R8] = 0;
        test.Context[CpuRegister.R9] = 0;

        Assert.Equal(0, KernelMemoryCompatExports.KernelMapDirectMemory(test.Context));
        Assert.True(test.Context.TryReadUInt64(test.Output, out var address));
        Assert.Equal(start + 0xC000, address);
        Assert.Equal((start, start + 0x4000), test.Query(start));
        Assert.Equal((start + 0x8000, start + 0xC000), test.Query(start + 0x8000));
    }

    [Fact]
    public void ReadRangeDiagnosticsReportViewsAndReservedGaps()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var address = test.Reserve(0x10000);
        test.Map(0, 0x4000, address);
        test.Map(0x4000, 0x4000, address + 0xC000);

        var result = test.Memory.DescribeReadRange(address, 0x10000);
        Assert.Contains("guest=backed backing=True host=Committed", result);
        Assert.Contains("guest=unmapped backing=False host=Reserved", result);
        Assert.Contains($"0x{address + 0x4000:X16}..0x{address + 0xC000:X16}", result);
        Assert.False(test.Memory.CanRead(address, 0x10000));
        Assert.True(test.Memory.IsBackedRange(address, 0x4000));
        Assert.True(test.Memory.IsBackedRange(address + 0xC000, 0x4000));
        Assert.Contains("guest=private", test.Memory.DescribeReadRange(test.Output, 16));
        Assert.Equal("The diagnostic memory range is invalid.", test.Memory.DescribeReadRange(ulong.MaxValue, 2));
    }

    [Fact]
    public void TransientProtectionSkipsReservedGapsBetweenViews()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var address = test.Reserve(0x10000);
        test.Map(0, 0x4000, address);
        test.Map(0x4000, 0x4000, address + 0xC000);

        Assert.True(test.Memory.TryProtect(address, 0x10000, GuestPageProtection.Read));
        Assert.True(test.Memory.TryProtect(address + 0x4000, 0x8000, GuestPageProtection.Read));
        Assert.True(test.Memory.TryProtect(address, 0x10000, GuestPageProtection.Read | GuestPageProtection.Write));
    }

    [Fact]
    public void TransientProtectionReportsMappedViewFailure()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x4000);
        var address = test.Map(0, 0x4000);
        test.Host.FailNext(FailingHostViews.Op.ChangeAccess);
        Assert.False(test.Memory.TryProtect(address, 0x4000, GuestPageProtection.Read));
    }

    [Fact]
    public void DirectAliasesKeepContentsAcrossUnmapAndReleaseTogether()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0xC000);
        var first = test.Map(0, 0xC000);
        var second = test.Map(0, 0xC000);
        Assert.True(test.Context.TryWriteUInt64(first + 0x4000, 0x12345678));
        Assert.True(test.Context.TryReadUInt64(second + 0x4000, out var value));
        Assert.Equal(0x12345678UL, value);
        Assert.Equal(0, test.Unmap(first + 0x4000, 0x4000));
        Assert.False(test.Memory.IsBackedView(first + 0x4000));
        Assert.Equal(first + 0x4000, test.Map(0x4000, 0x4000, first + 0x4000));
        Assert.True(test.Context.TryReadUInt64(first + 0x4000, out value));
        Assert.Equal(0x12345678UL, value);
        Assert.Equal(0, test.Release(0, 0xC000));
        Assert.False(test.Memory.IsBackedView(first));
        Assert.False(test.Memory.IsBackedView(second));
    }

    [NativePageProtectionFact]
    public void FailedSecondAliasUnmapRestoresViewsAndGpuRegistration()
    {
        using var test = new BackedKernelMemory();
        using var gpu = new GuestGpuMemory(test.Memory);
        GuestGpuMemoryHook.Attach(gpu);
        try
        {
            test.Allocate(0, 0x4000);
            var first = test.Map(0, 0x4000);
            var second = test.Map(0, 0x4000);
            Assert.True(test.Context.TryWriteUInt64(first, 99));
            test.Host.FailNext(FailingHostViews.Op.UnmapView, afterCalls: 1);
            Assert.Equal(unchecked((int)0x80020002), test.Release(0, 0x4000));
            Assert.True(test.Memory.IsBackedView(first));
            Assert.True(test.Memory.IsBackedView(second));
            Assert.True(gpu.Covers(first, 0x4000));
            Assert.True(gpu.Covers(second, 0x4000));
            Assert.True(test.Context.TryReadUInt64(first, out var value));
            Assert.Equal(99UL, value);
            Assert.Equal(0, test.Release(0, 0x4000));
            Assert.False(gpu.Covers(first, 0x4000));
        }
        finally
        {
            GuestGpuMemoryHook.Attach(null);
        }
    }

    [Fact]
    public void FailedMapKeepsReservationAndUnmapKeepsHole()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x4000);
        var address = test.Reserve(0x10000);
        test.Host.FailNext(FailingHostViews.Op.MapView);
        Assert.Equal(unchecked((int)0x8002000C), test.MapResult(0, 0x4000, address));
        Assert.True(test.Memory.TryHoldRange(address, 0x10000));
        Assert.Equal((address, address + 0x10000), test.Query(address));
        Assert.Equal(address, test.Map(0, 0x4000, address));
        Assert.Equal(0, test.Unmap(address, 0x4000));
        Assert.Equal(address, test.Reserve(0x10000, address));
    }

    [Fact]
    public void VirtualQueryReportsTheApertureAtTheQueriedByte()
    {
        using var test = new BackedKernelMemory();
        var address = SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport.ProbeGuestAddress(test.Host, 0x20000);
        test.Reserve(0x20000, address);
        SetPrtAperture(test, address, 0x10000);
        try
        {
            Assert.Equal(0x20u, test.QueryStateFlags(address + 0xFFFF) & 0x20u);
            Assert.Equal(0u, test.QueryStateFlags(address + 0x10000) & 0x20u);
            test.Context[CpuRegister.Rsi] = 2;
            Assert.Equal(unchecked((int)0x80020016), KernelMemoryCompatExports.KernelVirtualQuery(test.Context));
            test.Context[CpuRegister.Rsi] = 0;
            test.Context[CpuRegister.Rcx] = 73;
            Assert.Equal(unchecked((int)0x80020016), KernelMemoryCompatExports.KernelVirtualQuery(test.Context));
            test.Context[CpuRegister.Rcx] = 72;
            test.Context[CpuRegister.Rdi] = ulong.MaxValue;
            Assert.Equal(unchecked((int)0x8002000D), KernelMemoryCompatExports.KernelVirtualQuery(test.Context));
        }
        finally
        {
            SetPrtAperture(test, address, 0);
        }
        Assert.Equal(0u, test.QueryStateFlags(address) & 0x20u);
    }

    [Fact]
    public void VirtualQueryDistinguishesCommittedMappingFromReservedTail()
    {
        using var test = new BackedKernelMemory();
        var address = test.Reserve(0x10000);
        Assert.Equal(0u, test.QueryStateFlags(address) & 0x10u);

        test.Allocate(0, 0x4000);
        Assert.Equal(address, test.Map(0, 0x4000, address));
        Assert.Equal(0x10u, test.QueryStateFlags(address) & 0x10u);
        Assert.Equal(0u, test.QueryStateFlags(address + 0x4000) & 0x10u);
    }

    [Fact]
    public void FixedReplacementRestoresOldViewsWhenUnmapFails()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var address = test.Map(0, 0x4000);
        Assert.True(test.Context.TryWriteUInt64(address, 77));
        test.Host.FailNext(FailingHostViews.Op.UnmapView);
        Assert.Equal(unchecked((int)0x8002000C), test.MapResult(0x4000, 0x4000, address));
        Assert.True(test.Context.TryReadUInt64(address, out var value));
        Assert.Equal(77UL, value);
        Assert.Equal(address, test.Map(0x4000, 0x4000, address));
        Assert.True(test.Context.TryReadUInt64(address, out value));
        Assert.Equal(0UL, value);
    }

    [Fact]
    public void ProtectionUsesTheViewOwnerAndLeavesAliasWritable()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x4000);
        var address = test.Map(0, 0x4000);
        test.Context[CpuRegister.Rdi] = address;
        test.Context[CpuRegister.Rsi] = 0x4000;
        test.Context[CpuRegister.Rdx] = 0;
        Assert.Equal(0, KernelMemoryCompatExports.KernelMprotect(test.Context));
        Assert.Contains(FailingHostViews.Op.ChangeAccess, test.Host.Log);
        Assert.True(test.Context.TryWriteUInt64(address, 100));
        Assert.True(test.Context.TryReadUInt64(address, out var value));
        Assert.Equal(100UL, value);
        test.Context[CpuRegister.Rdx] = 0x20;
        Assert.Equal(0, KernelMemoryCompatExports.KernelMprotect(test.Context));
    }

    // FreeBSD's mprotect skips pages nobody mapped and changes the rest.
    [Fact]
    public void ProtectionOverAHoleChangesTheMappingsOnBothSides()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0xC000);
        var address = test.Map(0, 0xC000);
        Assert.Equal(0, test.Unmap(address + 0x4000, 0x4000));
        test.Context[CpuRegister.Rdi] = address;
        test.Context[CpuRegister.Rsi] = 0xC000;
        test.Context[CpuRegister.Rdx] = 0x11;
        Assert.Equal(0, KernelMemoryCompatExports.KernelMprotect(test.Context));
        foreach (var page in new[] { address, address + 0x8000 })
        {
            Assert.Equal((page, page + 0x4000), test.Query(page));
            Assert.True(test.Context.TryReadUInt32(test.Output + 0x118, out var protection));
            Assert.Equal(0x11u, protection);
        }
    }

    [Fact]
    public void ClearResetsPhysicalStateBeforeTheSameMemoryMapsAgain()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x4000);
        var address = test.Map(0, 0x4000);
        Assert.True(test.Context.TryWriteUInt64(address, 55));
        KernelMemoryCompatExports.ResetBackingMappings(test.Memory);
        test.Memory.Clear();
        Assert.False(test.Memory.IsBackedView(address));
        test.ResetOutput();
        test.Allocate(0, 0x4000);
        // The second map takes a kernel-chosen address. Clear released the host range, and this fixture
        // does not reserve the guest address space the way the emulator does at startup, so in a test
        // host that runs classes in parallel another memory's host mapping can take the first address
        // before a fixed map of it (seen as ENOMEM from that map on x64).
        var again = test.Map(0, 0x4000);
        Assert.True(test.Context.TryReadUInt64(again, out var value));
        Assert.Equal(55UL, value);
    }

    // FreeBSD's munmap rounds the start down and the end up to whole pages.
    [Theory]
    [InlineData(0x1000UL, 0x2000UL)]
    [InlineData(0UL, 0x3FFFUL)]
    [InlineData(0x3FFFUL, 1UL)]
    public void AnUnalignedUnmapRemovesTheWholePagesItTouches(ulong offset, ulong length)
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var address = test.Map(0, 0x8000);
        Assert.Equal(0, test.Unmap(address + offset, length));
        Assert.False(test.Memory.IsBackedView(address));
        Assert.Equal((address + 0x4000, address + 0x8000), test.Query(address + 0x4000));
        Assert.Equal(0, test.Unmap(address, 0x8000));
    }

    [Fact]
    public void UnmappingWhatAReleaseAlreadyUnmappedSucceeds()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var address = test.Map(0, 0x8000);
        Assert.Equal(0, test.Release(0, 0x8000));
        Assert.Equal(0, test.Unmap(address, 0x8000));
    }

    [Fact]
    public void AnUnmapOverAHoleRemovesTheMappingsOnBothSides()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0xC000);
        var address = test.Map(0, 0xC000);
        Assert.Equal(0, test.Unmap(address + 0x4000, 0x4000));
        Assert.Equal(0, test.Unmap(address, 0xC000));
        Assert.False(test.Memory.IsBackedView(address));
        Assert.False(test.Memory.IsBackedView(address + 0x8000));
    }

    [Fact]
    public void ReleaseCanCrossContiguousPhysicalAllocations()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x4000);
        test.Allocate(0x4000, 0x4000);
        var address = test.Map(0, 0x8000);
        Assert.Equal(0, test.Release(0, 0x8000));
        Assert.False(test.Memory.IsBackedView(address));
    }

    [Fact]
    public void PartialPhysicalReleaseRemovesBothAliasesAndReusesOnlyTheReleasedRange()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0xC000);
        var first = test.Map(0, 0xC000);
        var second = test.Map(0, 0xC000);
        Assert.True(test.Context.TryWriteUInt64(first, 123));
        Assert.True(test.Context.TryWriteUInt64(first + 0x8000, 456));
        Assert.Equal(0, test.Release(0x4000, 0x4000));
        foreach (var address in new[] { first, second })
        {
            Assert.True(test.Memory.IsBackedView(address));
            Assert.False(test.Memory.IsBackedView(address + 0x4000));
            Assert.True(test.Memory.IsBackedView(address + 0x8000));
        }
        Assert.Equal(unchecked((int)0x8002000C), test.MapResult(0x4000, 0x4000));
        test.Allocate(0x4000, 0x4000);
        Assert.Equal(first + 0x4000, test.Map(0x4000, 0x4000, first + 0x4000));
        Assert.False(test.Memory.IsBackedView(second + 0x4000));
        Assert.True(test.Context.TryReadUInt64(second, out var left));
        Assert.True(test.Context.TryReadUInt64(second + 0x8000, out var right));
        Assert.Equal(123UL, left);
        Assert.Equal(456UL, right);
    }

    [Fact]
    public void PhysicalQueryKeepsContainingAndNextRulesAfterPartialRelease()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0xC000);
        Assert.Equal(0, test.Release(0x4000, 0x4000));

        int Query(ulong offset, ulong flags)
        {
            test.Context[CpuRegister.Rdi] = offset;
            test.Context[CpuRegister.Rsi] = flags;
            test.Context[CpuRegister.Rdx] = test.Output;
            test.Context[CpuRegister.Rcx] = 24;
            return KernelMemoryCompatExports.KernelDirectMemoryQuery(test.Context);
        }

        Assert.Equal(unchecked((int)0x8002000D), Query(0x4000, 0));
        Assert.Equal(0, Query(0x4000, 1));
        Assert.True(test.Context.TryReadUInt64(test.Output, out var start));
        Assert.True(test.Context.TryReadUInt64(test.Output + 8, out var end));
        Assert.Equal((0x8000UL, 0xC000UL), (start, end));
        Assert.Equal(0, Query(0x1000, 1));
        Assert.True(test.Context.TryReadUInt64(test.Output, out start));
        Assert.True(test.Context.TryReadUInt64(test.Output + 8, out end));
        Assert.Equal((0UL, 0x4000UL), (start, end));
        Assert.Equal(unchecked((int)0x8002000D), Query(0xC000, 1));
    }

    [Fact]
    // Adjacent pieces are unmapped in one host call, which puts back the first piece when the second fails.
    public void FailedMultiPieceUnmapKeepsEveryPieceMapped()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x8000);
        var address = test.Reserve(0x8000);
        test.Map(0, 0x4000, address);
        test.Map(0x4000, 0x4000, address + 0x4000);
        test.Host.FailNext(FailingHostViews.Op.UnmapView, afterCalls: 1);
        Assert.Equal(unchecked((int)0x8002000D), test.Unmap(address, 0x8000));
        Assert.True(test.Memory.IsBackedView(address));
        Assert.Equal((address, address + 0x4000), test.Query(address));
        Assert.True(test.Memory.IsBackedView(address + 0x4000));
        Assert.Equal((address + 0x4000, address + 0x8000), test.Query(address + 0x4000));
        Assert.Equal(0, test.Release(0, 0x8000));
    }

    [Fact]
    public void ClearAlsoResetsAllocatedButUnmappedPhysicalMemory()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x4000);
        KernelMemoryCompatExports.ResetBackingMappings(test.Memory);
        test.Memory.Clear();
        test.ResetOutput();
        test.Allocate(0, 0x4000);
    }

    [Fact]
    public void MissingPhysicalAllocationAndUnalignedReleaseHaveDistinctErrors()
    {
        using var test = new BackedKernelMemory();
        Assert.Equal(unchecked((int)0x8002000C), test.MapResult(0, 0x4000));
        Assert.Equal(unchecked((int)0x80020016), test.Release(1, 0x4000));
        Assert.Equal(unchecked((int)0x80020002), test.Release(0, 0x4000));
        test.Context[CpuRegister.Rdi] = 0;
        test.Context[CpuRegister.Rsi] = 0x4000;
        Assert.Equal(0, KernelMemoryCompatExports.KernelReleaseDirectMemory(test.Context));
    }

    [Fact]
    public void MemoryWithoutBackingCannotUseThePrivateAllocationFallback()
    {
        using var memory = new PhysicalVirtualMemory();
        try
        {
            var context = new CpuContext(memory, Generation.Gen5);
            var output = memory.AllocateAt(0, 0x4000, false);
            Assert.True(context.TryWriteUInt64(output, 0));
            context[CpuRegister.Rdi] = output;
            context[CpuRegister.Rsi] = 0x4000;
            context[CpuRegister.Rdx] = 3;
            Assert.Equal(unchecked((int)0x8002000C), KernelMemoryCompatExports.KernelMapFlexibleMemory(context));
        }
        finally
        {
            KernelMemoryCompatExports.ResetBackingMappings(memory);
        }
    }

    [Fact]
    public void OccupiedApertureFailsWithoutReplacingPrivateMemory()
    {
        using var test = new BackedKernelMemory();
        var address = SharpEmu.Libs.Tests.Memory.HostViews.HostViewTestSupport.ProbeGuestAddress(test.Host, 0x10000);
        Assert.Equal(address, test.Memory.AllocateAt(address, 0x10000, false, false));
        Assert.True(test.Context.TryWriteUInt64(address, 321));
        test.Allocate(0, 0x4000);
        Assert.Equal(unchecked((int)0x8002000C), test.MapResult(0, 0x4000, address));
        Assert.True(test.Context.TryReadUInt64(address, out var value));
        Assert.Equal(321UL, value);
    }

    [Fact]
    public void FlexibleMappingsAreZeroedOnEveryAllocation()
    {
        var previous = KernelMemoryCompatExports.SetFlexibleBackingForTests(new FlexibleBackingPool(0x4000000, 0x4000000));
        try
        {
            using var test = new BackedKernelMemory();
            var address = test.Flexible(0x8000);
            Assert.True(test.Context.TryWriteUInt64(address, 123));
            Assert.Equal(0, test.Unmap(address, 0x8000));
            Assert.Equal(address, test.Flexible(0x8000, address));
            Assert.True(test.Context.TryReadUInt64(address, out var value));
            Assert.Equal(0UL, value);
        }
        finally
        {
            KernelMemoryCompatExports.SetFlexibleBackingForTests(previous);
        }
    }

    // Unreal titles batch-map direct memory into a fresh reservation at boot. With the GPU
    // attached, the batch runs on the guest thread under the mapping lock and each entry runs
    // as a nested transaction; that entry must run inline, not fail on the lock its own batch
    // holds.
    [NativePageProtectionFact]
    public void BatchMapIntoUntouchedReservationRunsItsEntriesInsideTheBatchTransaction()
    {
        using var test = new BackedKernelMemory();
        using var gpu = new GuestGpuMemory(test.Memory);
        GuestGpuMemoryHook.Attach(gpu);
        try
        {
            test.Allocate(0, 0x20000);
            var address = test.Reserve(0x20000);
            var entries = test.Output + 0x200;
            for (var index = 0; index < 2; index++)
            {
                var entry = entries + (ulong)index * 32;
                Assert.True(test.Context.TryWriteUInt64(entry, address + (ulong)index * 0x10000));
                Assert.True(test.Context.TryWriteUInt64(entry + 8, (ulong)index * 0x10000));
                Assert.True(test.Context.TryWriteUInt64(entry + 16, 0x10000));
                Assert.True(test.Context.TryWriteUInt64(entry + 24, 0x33));
            }
            test.Context[CpuRegister.Rdi] = entries;
            test.Context[CpuRegister.Rsi] = 2;
            test.Context[CpuRegister.Rdx] = test.Output + 0x300;
            Assert.Equal(0, KernelMemoryCompatExports.KernelBatchMap(test.Context));
            Assert.True(test.Context.TryReadUInt32(test.Output + 0x300, out var processed));
            Assert.Equal(2u, processed);
            Assert.True(test.Memory.IsBackedRange(address, 0x20000));
            Assert.True(gpu.Covers(address, 0x20000));
        }
        finally
        {
            GuestGpuMemoryHook.Attach(null);
        }
    }

    private sealed class CountingRelay : IGpuQueueRelay
    {
        public int Runs;

        // Called after each parked piece of work: what the test wants to know about the state it left.
        public Action? AfterRun;

        public bool IsGpuQueueThread => false;

        public void Post(Action work) => work();

        public void RunOnGpuQueue(Action work) => _ = TryRunOnGpuQueue(work);

        public bool TryRunOnGpuQueue(Action work)
        {
            Interlocked.Increment(ref Runs);
            work();
            AfterRun?.Invoke();
            return true;
        }
    }

    private static void WriteBatchEntry(BackedKernelMemory test, ulong entry, ulong start, ulong offset, ulong length, int operation)
    {
        Assert.True(test.Context.TryWriteUInt64(entry, start));
        Assert.True(test.Context.TryWriteUInt64(entry + 8, offset));
        Assert.True(test.Context.TryWriteUInt64(entry + 16, length));
        Assert.True(test.Context.TryWriteUInt64(entry + 24, 0x33UL | ((ulong)(uint)operation << 32)));
    }

    // A batch's entries park the GPU worker as their standalone calls would: protection changes over GPU memory not
    // at all (as sceKernelMprotect), a lone unmap of GPU memory for itself only, not for the map entries after it;
    // several entries that need the worker share one park. Before, any such entry put the whole batch in one park
    // (a park of 6-8 ms per streaming batch in Demon's Souls, of which the unmap is ~1.3 ms).
    [NativePageProtectionFact]
    public void BatchOfProtectionChangesOverGpuMemoryRunsWithoutTheGpuWorker()
    {
        using var test = new BackedKernelMemory();
        using var gpu = new GuestGpuMemory(test.Memory);
        var relay = new CountingRelay();
        GuestGpuMemoryHook.Attach(gpu);
        gpu.AttachGpuQueue(relay, null);
        try
        {
            test.Allocate(0, 0x20000);
            var address = test.Reserve(0x20000);
            var entries = test.Output + 0x200;
            WriteBatchEntry(test, entries, address, 0, 0x20000, operation: 0);
            test.Context[CpuRegister.Rdi] = entries;
            test.Context[CpuRegister.Rsi] = 1;
            test.Context[CpuRegister.Rdx] = test.Output + 0x300;
            Assert.Equal(0, KernelMemoryCompatExports.KernelBatchMap(test.Context));
            Assert.True(gpu.Covers(address, 0x20000));
            var runsAfterMap = Volatile.Read(ref relay.Runs);

            // Two protect entries and a type-protect entry over the GPU-registered range.
            WriteBatchEntry(test, entries, address, 0, 0x10000, operation: 2);
            WriteBatchEntry(test, entries + 32, address + 0x10000, 0, 0x10000, operation: 2);
            WriteBatchEntry(test, entries + 64, address, 0, 0x10000, operation: 4);
            test.Context[CpuRegister.Rsi] = 3;
            Assert.Equal(0, KernelMemoryCompatExports.KernelBatchMap(test.Context));
            Assert.True(test.Context.TryReadUInt32(test.Output + 0x300, out var processed));
            Assert.Equal(3u, processed);
            Assert.Equal(runsAfterMap, Volatile.Read(ref relay.Runs));

            // Unmap GPU memory and map new pieces elsewhere: only the unmap parks the worker; the map entries run
            // after the park, on the guest thread, so the park did not leave them mapped.
            var fresh = test.Reserve(0x20000);
            test.Context[CpuRegister.Rdi] = entries;
            test.Context[CpuRegister.Rdx] = test.Output + 0x300;
            WriteBatchEntry(test, entries, address, 0, 0x20000, operation: 1);
            WriteBatchEntry(test, entries + 32, fresh, 0x10000, 0x10000, operation: 0);
            WriteBatchEntry(test, entries + 64, fresh + 0x10000, 0, 0x10000, operation: 0);
            test.Context[CpuRegister.Rsi] = 3;
            var freshMappedWhenParkEnded = new List<bool>();
            relay.AfterRun = () => freshMappedWhenParkEnded.Add(test.Memory.IsBackedRange(fresh, 0x10000));
            Assert.Equal(0, KernelMemoryCompatExports.KernelBatchMap(test.Context));
            Assert.True(test.Context.TryReadUInt32(test.Output + 0x300, out processed));
            Assert.Equal(3u, processed);
            // The unmap's own work may take the queue more than once; every run ends before the maps.
            Assert.True(Volatile.Read(ref relay.Runs) > runsAfterMap);
            Assert.NotEmpty(freshMappedWhenParkEnded);
            Assert.DoesNotContain(true, freshMappedWhenParkEnded);
            Assert.True(test.Memory.IsBackedRange(fresh, 0x20000));
            Assert.False(test.Memory.IsBackedRange(address, 0x10000));

            // Map the pieces back into the window the GPU still has registered and unmap the fresh ones: three
            // entries need the worker, and they share one park rather than taking one each.
            var stateWhenParkEnded = new List<(bool Window, bool Fresh)>();
            relay.AfterRun = () => stateWhenParkEnded.Add(
                (test.Memory.IsBackedRange(address, 0x20000), test.Memory.IsBackedRange(fresh, 0x10000)));
            WriteBatchEntry(test, entries, address, 0x10000, 0x10000, operation: 0);
            WriteBatchEntry(test, entries + 32, address + 0x10000, 0, 0x10000, operation: 0);
            WriteBatchEntry(test, entries + 64, fresh, 0, 0x20000, operation: 1);
            Assert.Equal(0, KernelMemoryCompatExports.KernelBatchMap(test.Context));
            Assert.True(test.Context.TryReadUInt32(test.Output + 0x300, out processed));
            Assert.Equal(3u, processed);
            Assert.Equal((true, false), stateWhenParkEnded[^1]);
            // A park of the first map entry alone would end with half the window mapped.
            Assert.DoesNotContain((false, true), stateWhenParkEnded);
            relay.AfterRun = null;
            Assert.True(test.Memory.IsBackedRange(address, 0x20000));
        }
        finally
        {
            gpu.AttachGpuQueue(null, null);
            GuestGpuMemoryHook.Attach(null);
        }
    }

    // The same state where no GPU can be attached (hosts with 16 KiB pages): the direct path
    // marks the thread as inside a transaction and holds the mapping lock while the batch runs.
    [Fact]
    public void BatchMapEntriesRunInlineInsideADirectTransactionHoldingTheMappingLock()
    {
        using var test = new BackedKernelMemory();
        test.Allocate(0, 0x20000);
        var address = test.Reserve(0x20000);
        var entries = test.Output + 0x200;
        for (var index = 0; index < 2; index++)
        {
            var entry = entries + (ulong)index * 32;
            Assert.True(test.Context.TryWriteUInt64(entry, address + (ulong)index * 0x10000));
            Assert.True(test.Context.TryWriteUInt64(entry + 8, (ulong)index * 0x10000));
            Assert.True(test.Context.TryWriteUInt64(entry + 16, 0x10000));
            Assert.True(test.Context.TryWriteUInt64(entry + 24, 0x33));
        }
        test.Context[CpuRegister.Rdi] = entries;
        test.Context[CpuRegister.Rsi] = 2;
        test.Context[CpuRegister.Rdx] = test.Output + 0x300;

        const System.Reflection.BindingFlags Static =
            System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic;
        var type = typeof(KernelMemoryCompatExports);
        var gate = type.GetField("_memoryGate", Static)!.GetValue(null)!;
        var inside = type.GetField("_insideMappingTransaction", Static)!;
        var direct = type.GetField("_directMappingTransaction", Static)!;
        int result;
        inside.SetValue(null, true);
        direct.SetValue(null, true);
        try
        {
            lock (gate)
                result = KernelMemoryCompatExports.KernelBatchMap(test.Context);
        }
        finally
        {
            inside.SetValue(null, false);
            direct.SetValue(null, false);
        }

        Assert.Equal(0, result);
        Assert.True(test.Context.TryReadUInt32(test.Output + 0x300, out var processed));
        Assert.Equal(2u, processed);
        Assert.True(test.Memory.IsBackedRange(address, 0x20000));
    }
}

internal sealed class BackedKernelMemory : IDisposable
{
    public FailingHostViews Host { get; } = new(HostViewMemory.Create());
    public PhysicalVirtualMemory Memory { get; }
    public CpuContext Context { get; }
    public ulong Output { get; private set; }

    public BackedKernelMemory(ulong bytes = 128UL * 1024 * 1024)
    {
        Memory = new PhysicalVirtualMemory(viewHost: Host, backingBytes: bytes);
        Context = new CpuContext(Memory, Generation.Gen5);
        ResetOutput();
    }

    public void ResetOutput() => Output = Memory.AllocateAt(0, 0x4000, false);

    public void Allocate(ulong start, ulong size)
    {
        Context[CpuRegister.Rdi] = start;
        Context[CpuRegister.Rsi] = start + size;
        Context[CpuRegister.Rdx] = size;
        Context[CpuRegister.Rcx] = 0x4000;
        Context[CpuRegister.R8] = 0;
        Context[CpuRegister.R9] = Output;
        Assert.Equal(0, KernelMemoryCompatExports.KernelAllocateDirectMemory(Context));
        Assert.True(Context.TryReadUInt64(Output, out var result));
        Assert.Equal(start, result);
    }

    public int MapResult(ulong offset, ulong size, ulong address = 0)
    {
        Assert.True(Context.TryWriteUInt64(Output, address));
        Context[CpuRegister.Rdi] = Output;
        Context[CpuRegister.Rsi] = size;
        Context[CpuRegister.Rdx] = 0x33;
        Context[CpuRegister.Rcx] = address == 0 ? 0UL : 0x10UL;
        Context[CpuRegister.R8] = offset;
        Context[CpuRegister.R9] = 0;
        return KernelMemoryCompatExports.KernelMapDirectMemory(Context);
    }

    public ulong Map(ulong offset, ulong size, ulong address = 0)
    {
        var error = MapResult(offset, size, address);
        Assert.True(error == 0, $"mapping 0x{size:X} bytes at 0x{address:X} failed with 0x{error:X8}: {DescribeHost(address, size)}");
        Assert.True(Context.TryReadUInt64(Output, out var result));
        return result;
    }

    // What the host has there: a fixed mapping can fail because of memory this process got elsewhere.
    private static string DescribeHost(ulong address, ulong size)
    {
#if SHARPEMU_HOST_MACOS
        var parts = new List<string>();
        foreach (var piece in SharpEmu.HLE.GuestMemory.GuestAddressWindow.Split(address, size))
            parts.Add(SharpEmu.Host.MacOS.MacHostViews.DescribeNativeRegion(piece.Guest, piece.Size));
        return string.Join(' ', parts);
#else
        return "";
#endif
    }

    public ulong Reserve(ulong size, ulong address = 0, ulong alignment = 0)
    {
        Assert.True(Context.TryWriteUInt64(Output, address));
        Context[CpuRegister.Rdi] = Output;
        Context[CpuRegister.Rsi] = size;
        Context[CpuRegister.Rdx] = address == 0 ? 0UL : 0x10UL;
        Context[CpuRegister.Rcx] = alignment;
        Assert.Equal(0, KernelRuntimeCompatExports.KernelReserveVirtualRange(Context));
        Assert.True(Context.TryReadUInt64(Output, out var result));
        return result;
    }

    public ulong Flexible(ulong size, ulong address = 0)
    {
        Assert.True(Context.TryWriteUInt64(Output, address));
        Context[CpuRegister.Rdi] = Output;
        Context[CpuRegister.Rsi] = size;
        Context[CpuRegister.Rdx] = 0x33;
        Context[CpuRegister.Rcx] = address == 0 ? 0UL : 0x10UL;
        Assert.Equal(0, KernelMemoryCompatExports.KernelMapFlexibleMemory(Context));
        Assert.True(Context.TryReadUInt64(Output, out var result));
        return result;
    }

    public int Unmap(ulong address, ulong size)
    {
        Context[CpuRegister.Rdi] = address;
        Context[CpuRegister.Rsi] = size;
        return KernelMemoryCompatExports.KernelMunmap(Context);
    }

    public int Release(ulong offset, ulong size)
    {
        Context[CpuRegister.Rdi] = offset;
        Context[CpuRegister.Rsi] = size;
        return KernelMemoryCompatExports.KernelCheckedReleaseDirectMemory(Context);
    }

    public (ulong Start, ulong End) Query(ulong address)
    {
        Context[CpuRegister.Rdi] = address;
        Context[CpuRegister.Rsi] = 0;
        Context[CpuRegister.Rdx] = Output + 0x100;
        Context[CpuRegister.Rcx] = 0x48;
        Assert.Equal(0, KernelMemoryCompatExports.KernelVirtualQuery(Context));
        Assert.True(Context.TryReadUInt64(Output + 0x100, out var start));
        Assert.True(Context.TryReadUInt64(Output + 0x108, out var end));
        return (start, end);
    }

    public uint QueryStateFlags(ulong address)
    {
        Context[CpuRegister.Rdi] = address;
        Context[CpuRegister.Rsi] = 0;
        Context[CpuRegister.Rdx] = Output + 0x100;
        Context[CpuRegister.Rcx] = 0x48;
        Assert.Equal(0, KernelMemoryCompatExports.KernelVirtualQuery(Context));
        Assert.True(Context.TryReadUInt32(Output + 0x120, out var stateFlags));
        return stateFlags;
    }

    public void Dispose()
    {
        KernelMemoryCompatExports.ResetBackingMappings(Memory);
        Memory.Dispose();
    }
}
