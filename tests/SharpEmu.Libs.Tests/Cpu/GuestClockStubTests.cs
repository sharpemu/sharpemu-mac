// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// Runs the emitted clock stubs (clock_gettime, sceKernelClockGettime, gettimeofday,
/// sceKernelGetProcessTime) as machine code and holds their answers to the managed exports':
/// same epoch, same units, and a hand-off to the trampoline for every call the stub does not
/// answer.
/// </summary>
[Collection("GuestFastPath")]
public sealed unsafe class GuestClockStubTests : IDisposable
{
    private const ulong FallbackSentinel = 0x5A5A_1234_5678_9ABCUL;
    private const long SlackNanoseconds = 50_000_000;

    private readonly byte* _page;
    private readonly bool _canRun =
        OperatingSystem.IsMacOS() && RuntimeInformation.ProcessArchitecture == Architecture.X64;

    public GuestClockStubTests()
    {
        if (_canRun)
        {
            _page = (byte*)HostMemory.Alloc(
                null,
                4096,
                HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE,
                HostMemory.PAGE_EXECUTE_READWRITE);
        }
    }

    public void Dispose()
    {
        if (_page != null)
        {
            _ = HostMemory.Free(_page, 0, HostMemory.MEM_RELEASE);
        }
    }

    [Fact]
    public void ClockGettime_MonotonicIdsMatchTheManagedClock()
    {
        if (!_canRun)
        {
            return;
        }

        var stub = Build(DirectExecutionBackend.GuestFastPathStub.ClockGettime);
        foreach (var clockId in new ulong[] { 4, 5, 7, 8, 11, 12 })
        {
            AssertMonotonicStubMatchesManaged(stub, clockId);
        }
    }

    // The stub's monotonic answer lies between two managed reads around it. A guest clock hold that
    // another test (a shader compile scope) takes meanwhile sends the call to the export, which the
    // hold tests (GuestClockStubHoldTests) cover; such a sample is taken again.
    internal static void AssertMonotonicStubMatchesManaged(nint stub, ulong clockId)
    {
        var timespec = stackalloc long[2];
        for (var attempt = 0; ; attempt++)
        {
            var generation = GuestClockHold.Generation;
            KernelRuntimeCompatExports.ReadMonotonicSinceStart(out var beforeSeconds, out var beforeNanos);
            var result = ((delegate* unmanaged<ulong, long*, ulong>)stub)(clockId, timespec);
            KernelRuntimeCompatExports.ReadMonotonicSinceStart(out var afterSeconds, out var afterNanos);
            if (attempt < 100 && (GuestClockHold.Generation != generation || GuestClockHold.Paused))
            {
                Thread.Sleep(1);
                continue;
            }

            Assert.Equal(0UL, result);
            var before = beforeSeconds * 1_000_000_000L + beforeNanos;
            var after = afterSeconds * 1_000_000_000L + afterNanos;
            var actual = timespec[0] * 1_000_000_000L + timespec[1];
            Assert.InRange(timespec[1], 0, 999_999_999);
            Assert.InRange(actual, before, after);
            return;
        }
    }

    internal static void AssertProcessTimeStubMatchesManaged(nint stub)
    {
        for (var attempt = 0; ; attempt++)
        {
            var generation = GuestClockHold.Generation;
            var before = KernelRuntimeCompatExports.ReadProcessTimeMicroseconds();
            var actual = ((delegate* unmanaged<ulong>)stub)();
            var after = KernelRuntimeCompatExports.ReadProcessTimeMicroseconds();
            if (attempt < 100 && (GuestClockHold.Generation != generation || GuestClockHold.Paused))
            {
                Thread.Sleep(1);
                continue;
            }

            Assert.InRange(actual, before, after);
            return;
        }
    }

    [Fact]
    public void ClockGettime_RealtimeIdsReportUnixEpochNanoseconds()
    {
        if (!_canRun)
        {
            return;
        }

        var stub = Build(DirectExecutionBackend.GuestFastPathStub.ClockGettime);
        foreach (var clockId in new ulong[] { 0, 9, 10 })
        {
            var timespec = stackalloc long[2];
            var result = ((delegate* unmanaged<ulong, long*, ulong>)stub)(clockId, timespec);
            var now = DateTimeOffset.UtcNow;

            Assert.Equal(0UL, result);
            Assert.InRange(timespec[1], 0, 999_999_999);
            var actualTicks = timespec[0] * TimeSpan.TicksPerSecond + timespec[1] / 100;
            var expectedTicks = now.ToUnixTimeSeconds() * TimeSpan.TicksPerSecond + now.Ticks % TimeSpan.TicksPerSecond;
            Assert.InRange(actualTicks, expectedTicks - SlackNanoseconds / 100, expectedTicks + SlackNanoseconds / 100);
        }
    }

    [Theory]
    [InlineData(1UL)]
    [InlineData(2UL)]
    [InlineData(3UL)]
    [InlineData(13UL)]
    [InlineData(14UL)]
    [InlineData(15UL)]
    [InlineData(99UL)]
    [InlineData(0x1_0000_0004UL)]
    public void ClockGettime_LeavesOtherClockIdsToTheManagedExport(ulong clockId)
    {
        if (!_canRun)
        {
            return;
        }

        var stub = Build(DirectExecutionBackend.GuestFastPathStub.ClockGettime);
        var timespec = stackalloc long[2];
        timespec[0] = 111;
        timespec[1] = 222;

        Assert.Equal(FallbackSentinel, ((delegate* unmanaged<ulong, long*, ulong>)stub)(clockId, timespec));
        Assert.Equal(111, timespec[0]);
        Assert.Equal(222, timespec[1]);
    }

    [Fact]
    public void ClockGettime_LeavesANullTimespecToTheManagedExport()
    {
        if (!_canRun)
        {
            return;
        }

        var stub = Build(DirectExecutionBackend.GuestFastPathStub.ClockGettime);
        Assert.Equal(FallbackSentinel, ((delegate* unmanaged<ulong, long*, ulong>)stub)(4, null));
    }

    [Fact]
    public void GetTimeOfDay_WritesSecondsAndMicroseconds()
    {
        if (!_canRun)
        {
            return;
        }

        var stub = Build(DirectExecutionBackend.GuestFastPathStub.GetTimeOfDay);
        var timeval = stackalloc long[2];
        var result = ((delegate* unmanaged<long*, void*, ulong>)stub)(timeval, null);
        var now = DateTimeOffset.UtcNow;

        Assert.Equal(0UL, result);
        Assert.InRange(timeval[1], 0, 999_999);
        var actualMicros = timeval[0] * 1_000_000L + timeval[1];
        var expectedMicros = now.ToUnixTimeSeconds() * 1_000_000L + now.Ticks % TimeSpan.TicksPerSecond / 10;
        Assert.InRange(actualMicros, expectedMicros - SlackNanoseconds / 1000, expectedMicros + SlackNanoseconds / 1000);
    }

    [Fact]
    public void GetTimeOfDay_LeavesATimezoneOrNullTimevalToTheManagedExport()
    {
        if (!_canRun)
        {
            return;
        }

        var stub = Build(DirectExecutionBackend.GuestFastPathStub.GetTimeOfDay);
        var timeval = stackalloc long[2];
        var timezone = stackalloc int[2];
        Assert.Equal(FallbackSentinel, ((delegate* unmanaged<long*, int*, ulong>)stub)(timeval, timezone));
        Assert.Equal(FallbackSentinel, ((delegate* unmanaged<long*, int*, ulong>)stub)(null, null));
    }

    [Fact]
    public void ProcessTime_MatchesTheManagedMicrosecondCounter()
    {
        if (!_canRun)
        {
            return;
        }

        var stub = Build(DirectExecutionBackend.GuestFastPathStub.ProcessTimeMicroseconds);
        AssertProcessTimeStubMatchesManaged(stub);
    }

    [Fact]
    public void Classification_RoutesTheFourClockNids()
    {
        Assert.Equal(DirectExecutionBackend.GuestFastPathStub.ClockGettime, DirectExecutionBackend.ClassifyGuestFastPathStub("lLMT9vJAck0"));
        Assert.Equal(DirectExecutionBackend.GuestFastPathStub.ClockGettime, DirectExecutionBackend.ClassifyGuestFastPathStub("QBi7HCK03hw"));
        Assert.Equal(DirectExecutionBackend.GuestFastPathStub.GetTimeOfDay, DirectExecutionBackend.ClassifyGuestFastPathStub("n88vx3C5nW8"));
        Assert.Equal(DirectExecutionBackend.GuestFastPathStub.ProcessTimeMicroseconds, DirectExecutionBackend.ClassifyGuestFastPathStub("4J2sUJmuHZQ"));
    }

    // Emits the stub at +0x200 of an executable page and a fallback trampoline at +0x100 that
    // returns a recognisable value.
    private nint Build(DirectExecutionBackend.GuestFastPathStub kind) => Build(_page, kind);

    internal static nint Build(byte* _page, DirectExecutionBackend.GuestFastPathStub kind)
    {
        var libSystem = NativeLibrary.Load("/usr/lib/libSystem.B.dylib");
        var targets = new DirectExecutionBackend.ClockStubTargets(
            NativeLibrary.GetExport(libSystem, "mach_absolute_time"),
            KernelRuntimeCompatExports.ProcessStartCounter,
            NativeLibrary.GetExport(libSystem, "clock_gettime"),
            GuestClockHold.NativeState);

        // mov rax, imm64 / ret
        _page[0x100] = 0x48;
        _page[0x101] = 0xB8;
        *(ulong*)(_page + 0x102) = FallbackSentinel;
        _page[0x10A] = 0xC3;
        var code = DirectExecutionBackend.EmitGuestClockStub(kind, targets, (nint)(_page + 0x100));
        // The backend allocates 256 bytes per stub and installs none that does not fit.
        Assert.True(code.Count <= 256, $"{kind} stub is {code.Count} bytes");
        for (var i = 0; i < code.Count; i++)
        {
            _page[0x200 + i] = code[i];
        }

        Assert.True(HostMemory.Protect(_page, 4096, HostMemory.PAGE_EXECUTE_READ, out _));
        HostMemory.FlushInstructionCache(_page, 4096);
        return (nint)(_page + 0x200);
    }
}

// The macOS stubs and the guest clock hold (upstream #1210's NativeState): a held clock is the managed export's, and
// after a hold the stubs answer the guest clock, the time held taken off, as the managed clocks do.
[Collection(SharpEmu.Libs.Tests.Kernel.GuestClockHoldCollection.Name)]
public sealed unsafe class GuestClockStubHeldClockTests : IDisposable
{
    private const ulong FallbackSentinel = 0x5A5A_1234_5678_9ABCUL;

    private readonly byte* _page;
    private readonly bool _canRun =
        OperatingSystem.IsMacOS() && RuntimeInformation.ProcessArchitecture == Architecture.X64;

    public GuestClockStubHeldClockTests()
    {
        if (_canRun)
        {
            _page = (byte*)HostMemory.Alloc(null, 4096, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE,
                HostMemory.PAGE_EXECUTE_READWRITE);
        }
    }

    public void Dispose()
    {
        if (_page != null)
        {
            _ = HostMemory.Free(_page, 0, HostMemory.MEM_RELEASE);
        }
    }

    [Fact]
    public void AHeldClockIsTheManagedExportsAndAfterwardsTheStubsLeaveOutTheTimeHeld()
    {
        if (!_canRun)
        {
            return;
        }

        var clock = Build(DirectExecutionBackend.GuestFastPathStub.ClockGettime);
        var processTime = Build(DirectExecutionBackend.GuestFastPathStub.ProcessTimeMicroseconds, 0x800);
        var timespec = stackalloc long[2];
        GuestClockHold.Pause();
        try
        {
            Assert.Equal(FallbackSentinel, ((delegate* unmanaged<ulong, long*, ulong>)clock)(4, timespec));
            Assert.Equal(FallbackSentinel, ((delegate* unmanaged<ulong>)processTime)());
            Thread.Sleep(30);
        }
        finally
        {
            GuestClockHold.Resume();
        }

        // 30 ms held: a stub that ignored the hold would be at least that far ahead of the managed clock.
        KernelRuntimeCompatExports.ReadMonotonicSinceStart(out var beforeSeconds, out var beforeNanos);
        Assert.Equal(0UL, ((delegate* unmanaged<ulong, long*, ulong>)clock)(4, timespec));
        KernelRuntimeCompatExports.ReadMonotonicSinceStart(out var afterSeconds, out var afterNanos);
        Assert.InRange(timespec[0] * 1_000_000_000L + timespec[1],
            beforeSeconds * 1_000_000_000L + beforeNanos, afterSeconds * 1_000_000_000L + afterNanos);

        var before = KernelRuntimeCompatExports.ReadProcessTimeMicroseconds();
        var actual = ((delegate* unmanaged<ulong>)processTime)();
        var after = KernelRuntimeCompatExports.ReadProcessTimeMicroseconds();
        Assert.InRange(actual, before, after);
    }

    private nint Build(DirectExecutionBackend.GuestFastPathStub kind, int at = 0x200)
    {
        var libSystem = NativeLibrary.Load("/usr/lib/libSystem.B.dylib");
        var targets = new DirectExecutionBackend.ClockStubTargets(
            NativeLibrary.GetExport(libSystem, "mach_absolute_time"),
            KernelRuntimeCompatExports.ProcessStartCounter,
            NativeLibrary.GetExport(libSystem, "clock_gettime"),
            GuestClockHold.NativeState);
        if (HostMemory.Protect(_page, 4096, HostMemory.PAGE_EXECUTE_READWRITE, out _) is false)
        {
            throw new InvalidOperationException("The stub page could not be made writable.");
        }

        // mov rax, imm64 / ret: the managed export's stand-in.
        _page[0x100] = 0x48;
        _page[0x101] = 0xB8;
        *(ulong*)(_page + 0x102) = FallbackSentinel;
        _page[0x10A] = 0xC3;
        var code = DirectExecutionBackend.EmitGuestClockStub(kind, targets, (nint)(_page + 0x100));
        Assert.True(code.Count < 0x600);
        for (var i = 0; i < code.Count; i++)
        {
            _page[at + i] = code[i];
        }

        Assert.True(HostMemory.Protect(_page, 4096, HostMemory.PAGE_EXECUTE_READ, out _));
        HostMemory.FlushInstructionCache(_page, 4096);
        return (nint)(_page + at);
    }
}
