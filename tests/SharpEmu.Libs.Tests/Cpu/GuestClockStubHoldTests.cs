// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Tests.Kernel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// The native monotonic and process-time stubs run on the guest clock, as the managed exports do:
/// after a hold they subtract the held time (they used to read the raw host counter and run ahead
/// by every hold the process had taken), and while a hold is on, or begins or ends, they leave the
/// call to the export, which returns the frozen guest time.
/// </summary>
[Collection(GuestClockHoldCollection.Name)]
public sealed unsafe class GuestClockStubHoldTests : IDisposable
{
    private const ulong FallbackSentinel = 0x5A5A_1234_5678_9ABCUL;
    private const ulong MonotonicClockId = 4;

    private readonly bool _canRun =
        OperatingSystem.IsMacOS() && RuntimeInformation.ProcessArchitecture == Architecture.X64;
    private readonly List<nint> _pages = [];

    public void Dispose()
    {
        foreach (var page in _pages)
        {
            _ = HostMemory.Free((void*)page, 0, HostMemory.MEM_RELEASE);
        }
    }

    [Fact]
    public void AfterAHold_TheStubsReturnTheManagedGuestTime()
    {
        if (!_canRun)
        {
            return;
        }

        var monotonic = Build(DirectExecutionBackend.GuestFastPathStub.ClockGettime);
        var processTime = Build(DirectExecutionBackend.GuestFastPathStub.ProcessTimeMicroseconds);
        GuestClockHold.Pause();
        Thread.Sleep(100);
        GuestClockHold.Resume();

        GuestClockStubTests.AssertMonotonicStubMatchesManaged(monotonic, MonotonicClockId);
        GuestClockStubTests.AssertProcessTimeStubMatchesManaged(processTime);

        // The held time really is subtracted: the stub is at least the hold behind the raw counter.
        var timespec = stackalloc long[2];
        Assert.Equal(0UL, ((delegate* unmanaged<ulong, long*, ulong>)monotonic)(MonotonicClockId, timespec));
        var raw = Stopwatch.GetTimestamp() - KernelRuntimeCompatExports.ProcessStartCounter;
        var stub = timespec[0] * 1_000_000_000L + timespec[1];
        Assert.True(raw - stub >= 90_000_000, $"raw={raw} stub={stub}");
    }

    [Fact]
    public void WhileHeld_TheStubsLeaveTheCallToTheExport()
    {
        if (!_canRun)
        {
            return;
        }

        var monotonic = Build(DirectExecutionBackend.GuestFastPathStub.ClockGettime);
        var processTime = Build(DirectExecutionBackend.GuestFastPathStub.ProcessTimeMicroseconds);
        var timespec = stackalloc long[2];
        GuestClockHold.Pause();
        try
        {
            Assert.Equal(FallbackSentinel, ((delegate* unmanaged<ulong, long*, ulong>)monotonic)(MonotonicClockId, timespec));
            Assert.Equal(FallbackSentinel, ((delegate* unmanaged<ulong>)processTime)());
        }
        finally
        {
            GuestClockHold.Resume();
        }

        Assert.Equal(0UL, ((delegate* unmanaged<ulong, long*, ulong>)monotonic)(MonotonicClockId, timespec));
    }

    [Fact]
    public void WhileAHoldBeginsOrEnds_TheStubsLeaveTheCallToTheExport()
    {
        if (!_canRun)
        {
            return;
        }

        var monotonic = Build(DirectExecutionBackend.GuestFastPathStub.ClockGettime);
        var processTime = Build(DirectExecutionBackend.GuestFastPathStub.ProcessTimeMicroseconds);
        var timespec = stackalloc long[2];
        var sequence = (long*)(GuestClockHold.NativeState + GuestClockHold.NativeSequenceOffset);
        var saved = *sequence;
        try
        {
            *sequence = saved | 1;
            Assert.Equal(FallbackSentinel, ((delegate* unmanaged<ulong, long*, ulong>)monotonic)(MonotonicClockId, timespec));
            Assert.Equal(FallbackSentinel, ((delegate* unmanaged<ulong>)processTime)());
        }
        finally
        {
            *sequence = saved;
        }

        Assert.Equal(0UL, ((delegate* unmanaged<ulong, long*, ulong>)monotonic)(MonotonicClockId, timespec));
    }

    private nint Build(DirectExecutionBackend.GuestFastPathStub kind)
    {
        var page = (byte*)HostMemory.Alloc(
            null,
            4096,
            HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE,
            HostMemory.PAGE_EXECUTE_READWRITE);
        Assert.True(page != null);
        _pages.Add((nint)page);
        return GuestClockStubTests.Build(page, kind);
    }
}
