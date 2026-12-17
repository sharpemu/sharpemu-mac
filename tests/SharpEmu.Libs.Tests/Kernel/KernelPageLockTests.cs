// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

// mlock on a guest range: the kernel validates it and answers, and a host with unified memory is not asked to wire
// physical pages (wired pages are never compressed or swapped, and memory pressure there has panicked the GPU driver).
[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed class KernelPageLockTests : IDisposable
{
    private const int Enomem = 12;
    private const int Einval = 22;

    private readonly FlexibleBackingPool _previous =
        KernelMemoryCompatExports.SetFlexibleBackingForTests(new FlexibleBackingPool(0, 0x4000000));

    public KernelPageLockTests() => HostPageLocking.WiresOverride = false;

    public void Dispose()
    {
        HostPageLocking.WiresOverride = null;
        KernelMemoryCompatExports.SetFlexibleBackingForTests(_previous);
    }

    [Fact]
    public void LockedRangeSucceedsWithoutReachingTheHostLock()
    {
        Assert.False(HostPageLocking.Wires);
        using var test = new BackedKernelMemory(0x4000000);
        var address = test.Flexible(0x2000000);
        var hostCalls = KernelPosixCompatExports.HostPageLockCalls;
        var unwired = KernelPosixCompatExports.UnwiredPageLockRequests;

        Assert.Equal(0, Lock(test, address, 0x2000000, KernelPosixCompatExports.Mlock));
        Assert.Equal(0, Lock(test, address + 0x1234, 0x10, KernelPosixCompatExports.Mlock));
        Assert.Equal(0, Lock(test, address, 0x2000000, KernelPosixCompatExports.Munlock));

        Assert.Equal(hostCalls, KernelPosixCompatExports.HostPageLockCalls);
        Assert.Equal(unwired + 3, KernelPosixCompatExports.UnwiredPageLockRequests);
    }

    [Fact]
    public void AppleSiliconDoesNotWireGuestPagesByDefault()
    {
        HostPageLocking.WiresOverride = null;
        Assert.Equal(!OperatingSystem.IsMacOS(), HostPageLocking.Wires);
    }

    [Fact]
    public void UnmappedRangeStillFailsWithEnomemAndInvalidWithEinval()
    {
        using var test = new BackedKernelMemory(0x4000000);
        var address = test.Flexible(0x4000);
        test.Context.FsBase = test.Flexible(0x4000);
        var unwired = KernelPosixCompatExports.UnwiredPageLockRequests;

        Assert.Equal(-1, Lock(test, UnmappedAbove(address + 0x4000_0000), 0x4000, KernelPosixCompatExports.Mlock));
        Assert.Equal(Enomem, ReadErrno(test));
        Assert.Equal(-1, Lock(test, UnmappedAbove(address + 0x1000_0000), 0x8000, KernelPosixCompatExports.Munlock));
        Assert.Equal(Enomem, ReadErrno(test));
        Assert.Equal(-1, Lock(test, ulong.MaxValue - 0x100, 0x10000, KernelPosixCompatExports.Mlock));
        Assert.Equal(Einval, ReadErrno(test));
        Assert.Equal(unwired, KernelPosixCompatExports.UnwiredPageLockRequests);
    }

    // The guest mapping table is one per process and other tests leave records in it, so a fixed
    // distance above this test's own mapping is not always unmapped (mlock returned 0 there once in a
    // whole-suite run). The first range at or above the start that the table does not hold is.
    private static ulong UnmappedAbove(ulong start)
    {
        for (var candidate = start; candidate < start + 0x40_0000_0000; candidate += 0x1000_0000)
        {
            if (!KernelMemoryCompatExports.IsGuestRangeMapped(candidate, candidate + 0x1000))
            {
                return candidate;
            }
        }

        throw new InvalidOperationException("No unmapped guest range was found.");
    }

    private static int Lock(BackedKernelMemory test, ulong address, ulong length, Func<CpuContext, int> export)
    {
        test.Context[CpuRegister.Rdi] = address;
        test.Context[CpuRegister.Rsi] = length;
        Assert.Equal(0, export(test.Context));
        return unchecked((int)test.Context[CpuRegister.Rax]);
    }

    private static int ReadErrno(BackedKernelMemory test)
    {
        Assert.True(KernelRuntimeCompatExports.TryGetErrno(test.Context, out var errno));
        return errno;
    }
}
