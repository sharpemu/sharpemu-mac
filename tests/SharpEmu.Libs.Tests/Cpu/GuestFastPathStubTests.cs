// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.LibcStdio;
using SharpEmu.Libs.Tests.Agc;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

[Collection(AgcCommandBufferChainCollection.Name)]
public sealed unsafe class GuestFastPathStubTests
{
    private const ulong Sentinel = 0x5EEDFACE_0BADF00DUL;
    private const string KeyCreateNid = "mqULNdimTn0";
    private const string KeyDeleteNid = "6BpEZuDT7YI";
    private const string SetspecificNid = "WrOLvHU0yQM";
    private const int ScanRegionBytes = 0x2000;

    [DllImport("kernel32.dll")]
    private static extern uint TlsAlloc();

    [DllImport("kernel32.dll")]
    private static extern bool TlsFree(uint index);

    [DllImport("kernel32.dll")]
    private static extern bool TlsSetValue(uint index, nint value);

    private static bool NativeWindows => OperatingSystem.IsWindows() && RuntimeInformation.ProcessArchitecture == Architecture.X64;

    private static ModuleManager CreateManager()
    {
        var manager = new ModuleManager();
        manager.RegisterExports(SharpEmu.Generated.SysAbiExportRegistry.CreateExports(Generation.Gen5));
        return manager;
    }

    private static ulong Dispatch(ModuleManager manager, ICpuMemory memory, string nid, ulong rdi, ulong rsi = 0)
    {
        var context = new CpuContext(memory, Generation.Gen5);
        context[CpuRegister.Rdi] = rdi;
        context[CpuRegister.Rsi] = rsi;
        manager.Dispatch(nid, context);
        return context[CpuRegister.Rax];
    }

    [Theory]
    [InlineData(DirectExecutionBackend.PthreadSelfStubNid)]
    [InlineData(DirectExecutionBackend.PosixPthreadSelfStubNid)]
    public void TheSelfStubAnswersOnlyForABoundGuestThread(string nid)
    {
        if (!NativeWindows)
        {
            return;
        }

        var tlsIndex = TlsAlloc();
        var block = (byte*)NativeMemory.AllocZeroed(GuestFastPath.BlockSize);
        try
        {
            if (tlsIndex >= DirectExecutionBackend.WindowsTlsMaximumSlots)
            {
                return;
            }

            using var self = new GuestStubTests.GuestStubHarness(fallback => DirectExecutionBackend.EmitGuestThreadStub(nid, tlsIndex, fallback));
            Assert.True(TlsSetValue(tlsIndex, 0));
            Assert.Equal(Sentinel, self.Call(0, 0, 0, 0, 0));
            Assert.True(TlsSetValue(tlsIndex, (nint)block));
            Assert.Equal(Sentinel, self.Call(0, 0, 0, 0, 0));
            const ulong handle = 0x0000_7F12_3456_7890UL;
            *(ulong*)(block + GuestFastPath.BlockSelfHandleOffset) = handle;
            Assert.Equal(handle, self.Call(0, 0, 0, 0, 0));
            Assert.Equal(handle, self.Call(0, 0, 0, 0, 0));
            Assert.Equal(2L, *(long*)(block + GuestFastPath.BlockSelfHitsOffset));
        }
        finally
        {
            if (tlsIndex != uint.MaxValue)
            {
                TlsSetValue(tlsIndex, 0);
                TlsFree(tlsIndex);
            }

            NativeMemory.Free(block);
        }
    }

    [Theory]
    [InlineData(DirectExecutionBackend.PthreadGetthreadidStubNid)]
    [InlineData(DirectExecutionBackend.PosixPthreadGetthreadidStubNid)]
    public void TheThreadIdStubAnswersTheIdTheExportPublished(string nid)
    {
        if (!NativeWindows)
        {
            return;
        }

        var tlsIndex = TlsAlloc();
        var block = (byte*)NativeMemory.AllocZeroed(GuestFastPath.BlockSize);
        try
        {
            if (tlsIndex >= DirectExecutionBackend.WindowsTlsMaximumSlots)
            {
                return;
            }

            using var threadId = new GuestStubTests.GuestStubHarness(fallback => DirectExecutionBackend.EmitGuestThreadStub(nid, tlsIndex, fallback));
            Assert.True(TlsSetValue(tlsIndex, 0));
            Assert.Equal(Sentinel, threadId.Call(0, 0, 0, 0, 0));
            Assert.True(TlsSetValue(tlsIndex, (nint)block));
            *(ulong*)(block + GuestFastPath.BlockOwnerHandleOffset) = KernelPthreadState.GetCurrentThreadHandle();
            Assert.Equal(Sentinel, threadId.Call(0, 0, 0, 0, 0));
            var expected = Dispatch(CreateManager(), new GuestMutexStubTests.DirectMemory(), nid, 0);
            Assert.NotEqual(0UL, expected);
            *(ulong*)(block + GuestFastPath.BlockThreadUniqueIdOffset) = expected;
            Assert.Equal(expected, threadId.Call(0, 0, 0, 0, 0));
        }
        finally
        {
            if (tlsIndex != uint.MaxValue)
            {
                TlsSetValue(tlsIndex, 0);
                TlsFree(tlsIndex);
            }

            NativeMemory.Free(block);
        }
    }

    [Theory]
    [InlineData(DirectExecutionBackend.PthreadGetspecificStubNid)]
    [InlineData(DirectExecutionBackend.PosixPthreadGetspecificStubNid)]
    public void TheGetspecificStubReturnsWhatTheExportReturns(string nid)
    {
        if (!NativeWindows)
        {
            return;
        }

        var manager = CreateManager();
        var memory = new GuestMutexStubTests.DirectMemory();
        var tlsIndex = TlsAlloc();
        var block = (byte*)NativeMemory.AllocZeroed(GuestFastPath.BlockSize);
        var keys = new List<int>();
        try
        {
            if (tlsIndex >= DirectExecutionBackend.WindowsTlsMaximumSlots)
            {
                return;
            }

            using var getspecific = new GuestStubTests.GuestStubHarness(fallback => DirectExecutionBackend.EmitGuestThreadStub(nid, tlsIndex, fallback));
            Assert.True(TlsSetValue(tlsIndex, (nint)block));
            Assert.Equal(Sentinel, getspecific.Call(1, 0, 0, 0, 0));

            var handle = KernelPthreadState.GetCurrentThreadHandle();
            *(nint*)(block + GuestFastPath.BlockTlsValuesOffset) = GuestFastPath.GetOrCreateTable(handle);
            var keyAddress = memory.Allocate(8);
            for (var index = 0; index < 6; index++)
            {
                Assert.Equal(0UL, Dispatch(manager, memory, KeyCreateNid, keyAddress));
                var key = *(int*)keyAddress;
                keys.Add(key);
                if (index % 2 == 0)
                {
                    Assert.Equal(0UL, Dispatch(manager, memory, SetspecificNid, (ulong)key, 0xABCD_0000_0000_1000UL + (ulong)index));
                }
            }

            var probes = new List<ulong> { 0, 7, GuestFastPath.TlsSlotCount - 1, GuestFastPath.TlsSlotCount, uint.MaxValue };
            foreach (var key in keys)
            {
                probes.Add((ulong)key);
                probes.Add(0xFFFF_FFFF_0000_0000UL | (uint)key);
            }

            foreach (var probe in probes)
            {
                var expected = Dispatch(manager, memory, nid, probe);
                var actual = getspecific.Call(probe, 0, 0, 0, 0);
                if ((uint)probe >= GuestFastPath.TlsSlotCount)
                {
                    Assert.Equal(Sentinel, actual);
                    continue;
                }

                Assert.Equal(expected, actual);
            }

            Assert.Equal(0UL, Dispatch(manager, memory, KeyDeleteNid, (ulong)keys[0]));
            Assert.Equal(Dispatch(manager, memory, nid, (ulong)keys[0]), getspecific.Call((ulong)keys[0], 0, 0, 0, 0));
            Assert.Equal(0UL, getspecific.Call((ulong)keys[0], 0, 0, 0, 0));
            keys.RemoveAt(0);
            Assert.True(*(long*)(block + GuestFastPath.BlockGetspecificHitsOffset) > 0);
        }
        finally
        {
            foreach (var key in keys)
            {
                Dispatch(manager, memory, KeyDeleteNid, (ulong)key);
            }

            if (tlsIndex != uint.MaxValue)
            {
                TlsSetValue(tlsIndex, 0);
                TlsFree(tlsIndex);
            }

            NativeMemory.Free(block);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheStringScanStubFindsWhatTheExportFinds(bool wide)
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
        {
            return;
        }

        var nid = wide ? DirectExecutionBackend.WcschrStubNid : DirectExecutionBackend.StrchrStubNid;
        using var harness = new GuestStubTests.GuestStubHarness(fallback => DirectExecutionBackend.TryEmitGuestQueryStub(nid, fallback)!);
        var manager = CreateManager();
        var unit = wide ? 2 : 1;
        var managedRegion = (byte*)NativeMemory.AlignedAlloc(ScanRegionBytes, 0x1000);
        var stubRegion = (byte*)NativeMemory.AlignedAlloc(ScanRegionBytes, 0x1000);
        var random = new System.Random(wide ? 0x3C4 : 0x3C1);
        var found = 0;
        try
        {
            for (var iteration = 0; iteration < 2000; iteration++)
            {
                var alphabet = random.Next(2, wide ? 0x10000 : 0x100);
                var units = ScanRegionBytes / unit;
                for (var index = 0; index < units; index++)
                {
                    var value = (uint)random.Next(1, alphabet);
                    if (random.Next(40) == 0)
                    {
                        value = 0;
                    }

                    WriteUnit(managedRegion, index, value, wide);
                }

                WriteUnit(managedRegion, units - 1, 0, wide);
                Buffer.MemoryCopy(managedRegion, stubRegion, ScanRegionBytes, ScanRegionBytes);
                var start = random.Next(0, units - 1) * unit;
                var needle = random.Next(4) switch
                {
                    0 => 0u,
                    1 => ReadUnit(managedRegion, Math.Min(start / unit + random.Next(0, 8), units - 1), wide),
                    _ => (uint)random.Next(1, alphabet),
                };
                var rsi = ((ulong)random.NextInt64() << 16) | needle;
                var expected = Dispatch(manager, new GuestStubTests.RegionMemory(managedRegion, ScanRegionBytes), nid, (ulong)(managedRegion + start), rsi);
                var actual = harness.Call((ulong)(stubRegion + start), rsi, 0, 0, 0);
                Assert.NotEqual(Sentinel, actual);
                if (expected == 0)
                {
                    Assert.Equal(0UL, actual);
                    continue;
                }

                found++;
                Assert.Equal(expected - (ulong)managedRegion, actual - (ulong)stubRegion);
            }

            Assert.True(found > 500, $"the scan found a needle only {found} times");
            Assert.Equal(Sentinel, harness.Call(0, 'a', 0, 0, 0));
            Assert.Equal(Sentinel, harness.Call(0x1000, 'a', 0, 0, 0));
            Assert.Equal(Sentinel, harness.Call(0x8000_0000_0000UL, 'a', 0, 0, 0));
        }
        finally
        {
            NativeMemory.AlignedFree(managedRegion);
            NativeMemory.AlignedFree(stubRegion);
        }
    }

    [Fact]
    public void TheCtypeStubReturnsTheExportTable()
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
        {
            return;
        }

        using var harness = new GuestStubTests.GuestStubHarness(fallback => DirectExecutionBackend.TryEmitGuestQueryStub(DirectExecutionBackend.GetpctypeStubNid, fallback)!);
        var manager = CreateManager();
        var expected = Dispatch(manager, new GuestMutexStubTests.DirectMemory(), DirectExecutionBackend.GetpctypeStubNid, 0);
        Assert.Equal(unchecked((ulong)LibcStdioExports.CtypeTableAddress), expected);
        Assert.Equal(expected, harness.Call(0, 0, 0, 0, 0));
    }

    [Fact]
    public void TheGettimeofdayStubReadsTheClockTheExportReads()
    {
        if (!NativeWindows)
        {
            return;
        }

        var stub = DirectExecutionBackend.TryEmitGuestQueryStub(DirectExecutionBackend.GettimeofdayStubNid, 0x1000);
        Assert.NotNull(stub);
        using var harness = new GuestStubTests.GuestStubHarness(fallback => DirectExecutionBackend.TryEmitGuestQueryStub(DirectExecutionBackend.GettimeofdayStubNid, fallback)!);
        var manager = CreateManager();
        var memory = new GuestMutexStubTests.DirectMemory();
        var managedTime = memory.Allocate(16);
        var stubTime = memory.Allocate(16);
        for (var iteration = 0; iteration < 20; iteration++)
        {
            Assert.Equal(0UL, Dispatch(manager, memory, DirectExecutionBackend.GettimeofdayStubNid, managedTime));
            Assert.Equal(0UL, harness.Call(stubTime, 0, 0, 0, 0));
            var managedMicroseconds = *(long*)managedTime * 1_000_000 + *(long*)(managedTime + 8);
            var stubMicroseconds = *(long*)stubTime * 1_000_000 + *(long*)(stubTime + 8);
            Assert.InRange(*(long*)(stubTime + 8), 0, 999_999);
            Assert.InRange(stubMicroseconds - managedMicroseconds, -1_000_000, 1_000_000);
        }

        var managedZone = memory.Allocate(8);
        var stubZone = memory.Allocate(8);
        *(ulong*)managedZone = ulong.MaxValue;
        *(ulong*)stubZone = ulong.MaxValue;
        Assert.Equal(0UL, Dispatch(manager, memory, DirectExecutionBackend.GettimeofdayStubNid, managedTime, managedZone));
        Assert.Equal(0UL, harness.Call(stubTime, stubZone, 0, 0, 0));
        Assert.Equal(*(ulong*)managedZone, *(ulong*)stubZone);
        Assert.Equal(0UL, *(ulong*)stubZone);
        Assert.Equal(Sentinel, harness.Call(stubTime, 0x1000, 0, 0, 0));
        Assert.Equal(Sentinel, harness.Call(0, 0, 0, 0, 0));
        Assert.Equal(Sentinel, harness.Call(0x8000_0000_0000UL, 0, 0, 0, 0));
    }

    [Fact]
    public void ThePosixMutexCallsShareTheSceStubs()
    {
        Assert.True(DirectExecutionBackend.IsMutexStubImport(DirectExecutionBackend.PosixMutexLockStubNid));
        Assert.True(DirectExecutionBackend.IsMutexStubImport(DirectExecutionBackend.PosixMutexUnlockStubNid));
        Assert.Equal(
            DirectExecutionBackend.EmitGuestMutexStub(DirectExecutionBackend.MutexLockStubNid, 3, 0x1000),
            DirectExecutionBackend.EmitGuestMutexStub(DirectExecutionBackend.PosixMutexLockStubNid, 3, 0x1000));
        Assert.Equal(
            DirectExecutionBackend.EmitGuestMutexStub(DirectExecutionBackend.MutexUnlockStubNid, 3, 0x1000),
            DirectExecutionBackend.EmitGuestMutexStub(DirectExecutionBackend.PosixMutexUnlockStubNid, 3, 0x1000));
        Assert.True(DirectExecutionBackend.IsThreadStubImport(DirectExecutionBackend.PosixPthreadSelfStubNid));
        Assert.True(DirectExecutionBackend.IsQueryStubImport(DirectExecutionBackend.WcschrStubNid));
    }

    [Theory]
    [InlineData(DirectExecutionBackend.ClockGettimeStubNid, 0)]
    [InlineData(DirectExecutionBackend.ClockGettimeStubNid, 4)]
    [InlineData(DirectExecutionBackend.KernelClockGettimeStubNid, 0)]
    [InlineData(DirectExecutionBackend.KernelClockGettimeStubNid, 4)]
    public void TheClockStubsReadTheClockTheExportReads(string nid, int clockId)
    {
        if (!NativeWindows)
        {
            return;
        }

        using var harness = new GuestStubTests.GuestStubHarness(fallback => DirectExecutionBackend.TryEmitGuestQueryStub(nid, fallback)!);
        var manager = CreateManager();
        var memory = new GuestMutexStubTests.DirectMemory();
        var managedTime = memory.Allocate(16);
        var stubTime = memory.Allocate(16);
        for (var iteration = 0; iteration < 20; iteration++)
        {
            Assert.Equal(0UL, Dispatch(manager, memory, nid, (ulong)clockId, managedTime));
            Assert.Equal(0UL, harness.Call((ulong)clockId, stubTime, 0, 0, 0));
            var managedNanoseconds = *(long*)managedTime * 1_000_000_000 + *(long*)(managedTime + 8);
            var stubNanoseconds = *(long*)stubTime * 1_000_000_000 + *(long*)(stubTime + 8);
            Assert.InRange(*(long*)(stubTime + 8), 0, 999_999_999);
            Assert.InRange(stubNanoseconds - managedNanoseconds, clockId == 0 ? -1_000_000_000 : 0, 1_000_000_000);
        }

        Assert.Equal(Sentinel, harness.Call(15, stubTime, 0, 0, 0));
        Assert.Equal(Sentinel, harness.Call((ulong)clockId, 0, 0, 0, 0));
        Assert.Equal(Sentinel, harness.Call((ulong)clockId, 0x8000_0000_0000UL, 0, 0, 0));
    }

    [Fact]
    public void TheMonotonicClockStubTakesTheExportWhileTheHoldChanges()
    {
        if (!NativeWindows)
        {
            return;
        }

        using var harness = new GuestStubTests.GuestStubHarness(fallback =>
            DirectExecutionBackend.TryEmitGuestQueryStub(DirectExecutionBackend.ClockGettimeStubNid, fallback)!);
        var memory = new GuestMutexStubTests.DirectMemory();
        var time = memory.Allocate(16);
        var sequence = (long*)(GuestClockHold.NativeState + GuestClockHold.NativeSequenceOffset);
        var paused = (long*)(GuestClockHold.NativeState + GuestClockHold.NativePausedOffset);
        var savedSequence = *sequence;
        var savedPaused = *paused;
        try
        {
            *sequence = savedSequence | 1;
            Assert.Equal(Sentinel, harness.Call(4, time, 0, 0, 0));
            *sequence = savedSequence & ~1L;
            *paused = 1;
            Assert.Equal(Sentinel, harness.Call(4, time, 0, 0, 0));
        }
        finally
        {
            *paused = savedPaused;
            *sequence = savedSequence;
        }

        Assert.Equal(0UL, harness.Call(4, time, 0, 0, 0));
    }

    [Theory]
    [InlineData(DirectExecutionBackend.SchedYieldStubNid)]
    [InlineData(DirectExecutionBackend.PosixPthreadYieldStubNid)]
    [InlineData(DirectExecutionBackend.PthreadYieldStubNid)]
    public void TheYieldStubsReturnZero(string nid)
    {
        if (!NativeWindows)
        {
            return;
        }

        using var harness = new GuestStubTests.GuestStubHarness(fallback => DirectExecutionBackend.TryEmitGuestQueryStub(nid, fallback)!);
        for (var iteration = 0; iteration < 20; iteration++)
        {
            Assert.Equal(0UL, harness.Call(0, 0, 0, 0, 0));
        }
    }

    // The native yield stub is a platform decision (DirectExecutionCapabilities.EmittedYieldStub), not an OS check in
    // shared code: a platform without it, such as macOS, keeps the HLE yield export (the guest thread naps instead of
    // spinning on a host yield).
    [Theory]
    [InlineData(DirectExecutionBackend.SchedYieldStubNid)]
    [InlineData(DirectExecutionBackend.PosixPthreadYieldStubNid)]
    [InlineData(DirectExecutionBackend.PthreadYieldStubNid)]
    public void WithoutTheYieldCapabilityTheYieldImportsKeepTheirExport(string nid)
    {
        if (RuntimeInformation.ProcessArchitecture == Architecture.X64 &&
            (DirectExecutionPlatform.Current.Capabilities & DirectExecutionCapabilities.EmittedYieldStub) != 0)
        {
            Assert.NotNull(DirectExecutionBackend.TryEmitGuestQueryStub(nid, 0));
            return;
        }

        Assert.Null(DirectExecutionBackend.TryEmitGuestQueryStub(nid, 0));
    }

    [Theory]
    [InlineData(DirectExecutionBackend.PosixPthreadOnceStubNid)]
    [InlineData(DirectExecutionBackend.PthreadOnceStubNid)]
    public void TheOnceStubAnswersOnlyACompletedOnce(string nid)
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
        {
            return;
        }

        using var harness = new GuestStubTests.GuestStubHarness(fallback => DirectExecutionBackend.TryEmitGuestQueryStub(nid, fallback)!);
        var manager = CreateManager();
        var memory = new GuestMutexStubTests.DirectMemory();
        var once = memory.Allocate(16);
        const ulong routine = 0x1000;
        *(int*)once = DirectExecutionBackend.PthreadOnceDoneState;
        Assert.Equal(0UL, Dispatch(manager, memory, nid, once, routine));
        Assert.Equal(0UL, harness.Call(once, routine, 0, 0, 0));
        Assert.Equal(Sentinel, harness.Call(once, 0, 0, 0, 0));
        Assert.Equal(Sentinel, harness.Call(0, routine, 0, 0, 0));
        foreach (var state in new[] { 0, 1 })
        {
            *(int*)once = state;
            Assert.Equal(Sentinel, harness.Call(once, routine, 0, 0, 0));
        }
    }

    private static void WriteUnit(byte* region, int index, uint value, bool wide)
    {
        if (wide)
        {
            ((ushort*)region)[index] = (ushort)value;
        }
        else
        {
            region[index] = (byte)value;
        }
    }

    private static uint ReadUnit(byte* region, int index, bool wide) => wide ? ((ushort*)region)[index] : region[index];
}

/// <summary>
/// The per-thread fast-path block is process-wide state: a scheduler that stops clears every host thread's published
/// self handle and thread id (GuestFastPath.ForgetPublishedSelves, DirectExecutionBackend's teardown), after which a
/// stub answers "take the managed path". A test in another class that tears a backend down while one of these has a
/// thread bound made a stub answer its sentinel instead of the id (x64 CI run 46901928704). So these classes run
/// outside the parallel phase, where no other test's teardown can reach their blocks.
/// </summary>
[CollectionDefinition("GuestFastPath", DisableParallelization = true)]
public sealed class GuestFastPathCollection;

/// <summary>
/// Executes the emitted pthread_self / pthread_getspecific fast-path stubs for
/// real. The stubs are the whole point of the optimization, so the tests run
/// their machine code rather than pattern-matching bytes: a stub that answers
/// the wrong value, clobbers a caller-saved-only contract, or unbalances the
/// stack fails here instead of in a game. These cover the fork's DirectExecutionBackend.FastPath.cs
/// stubs (Darwin TLS block, Rosetta-tuned copies); upstream's guest stubs are covered above.
/// </summary>
[Collection("GuestFastPath")]
public sealed unsafe class GuestFastPathBlockStubTests
{
    private const ulong RaxSentinel = 0x1122334455667788UL;

    // pthread_key_create hands out keys from 1 upwards; stay above anything a
    // test that drives the real exports can reach.
    private const int KeyBase = 700;

    [Fact]
    public void SelfStub_ReturnsTheBoundGuestThreadHandle()
    {
        if (!CanRunStubs())
        {
            return;
        }

        using var harness = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadSelf);
        const ulong handle = 0x0000700011223340UL;
        harness.Bind(handle);

        Assert.Equal(handle, harness.Call(0));
    }

    [Fact]
    public void SelfStub_FallsBackWhenNoGuestThreadIsBound()
    {
        if (!CanRunStubs())
        {
            return;
        }

        using var harness = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadSelf);
        harness.Bind(0);

        // The fallback trampoline returns the incoming RAX untouched, so this
        // asserts both that the slow path was taken and that the guest's RAX
        // (the SysV variadic vector count) survived the attempt.
        Assert.Equal(RaxSentinel, harness.Call(0));
    }

    [Fact]
    public void GetspecificStub_ReturnsValuesWrittenThroughTheManagedApi()
    {
        if (!CanRunStubs())
        {
            return;
        }

        using var harness = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadGetspecific);
        var handle = NewHandle();
        harness.Bind(handle);

        Assert.Equal(0UL, harness.Call(KeyBase + 7));

        GuestFastPath.SetSpecific(handle, KeyBase + 7, 0xDEADBEEFCAFEF00DUL);
        GuestFastPath.SetSpecific(handle, GuestFastPath.TlsSlotCount - 1, 0x55UL);

        Assert.Equal(0xDEADBEEFCAFEF00DUL, harness.Call(KeyBase + 7));
        Assert.Equal(0x55UL, harness.Call((ulong)(GuestFastPath.TlsSlotCount - 1)));
        Assert.Equal(0UL, harness.Call(KeyBase + 8));

        // pthread_key_delete must make the key read back unset everywhere.
        GuestFastPath.ClearKeyEverywhere(KeyBase + 7);
        Assert.Equal(0UL, harness.Call(KeyBase + 7));
    }

    [Fact]
    public void GetspecificStub_FallsBackForKeysTheTableCannotHold()
    {
        if (!CanRunStubs())
        {
            return;
        }

        using var harness = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadGetspecific);
        harness.Bind(NewHandle());

        Assert.Equal(RaxSentinel, harness.Call(GuestFastPath.TlsSlotCount));
        Assert.Equal(RaxSentinel, harness.Call(unchecked((ulong)-1L)));
    }

    [Fact]
    public void GetspecificStub_FallsBackWhenNoThreadIsBound()
    {
        if (!CanRunStubs())
        {
            return;
        }

        using var harness = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadGetspecific);
        harness.Bind(0);

        Assert.Equal(RaxSentinel, harness.Call(KeyBase + 3));
    }

    [Fact]
    public void GetspecificStub_AnswersOnAHostThreadWithNoGuestThreadBound()
    {
        if (!CanRunStubs())
        {
            return;
        }

        // The primary execution thread has no guest thread handle, and
        // KernelPthreadState answers it from its own synthetic handle; the stub
        // has to read that thread's values rather than bail.
        using var harness = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadGetspecific);
        var hostHandle = NewHandle();
        harness.Bind(0);
        harness.BindHost(hostHandle);
        GuestFastPath.SetSpecific(hostHandle, KeyBase + 6, 0x777UL);

        Assert.Equal(0x777UL, harness.Call(KeyBase + 6));

        // A guest thread bound on top owns the table while it runs, and the host
        // handle comes back when it unbinds.
        var guestHandle = NewHandle();
        GuestFastPath.SetSpecific(guestHandle, KeyBase + 6, 0x888UL);
        harness.Bind(guestHandle);
        Assert.Equal(0x888UL, harness.Call(KeyBase + 6));
        harness.Bind(0);
        Assert.Equal(0x777UL, harness.Call(KeyBase + 6));
    }

    [Fact]
    public void SelfStub_StaysOnTheManagedPathForHostThreads()
    {
        if (!CanRunStubs())
        {
            return;
        }

        // pthread_self registers an unbound thread's CPU context with the guest
        // scheduler, so a host thread must never be answered by the stub.
        using var harness = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadSelf);
        harness.Bind(0);
        harness.BindHost(NewHandle());

        Assert.Equal(RaxSentinel, harness.Call(0));
    }

    [Fact]
    public void SelfStub_AnswersAHostThreadOnceItsHandleIsPublished()
    {
        if (!CanRunStubs())
        {
            return;
        }

        // scePthreadSelf publishes the handle after registering the thread's context, so the
        // primary thread's later calls are answered without the managed crossing.
        using var harness = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadSelf);
        var handle = NewHandle();
        harness.Bind(0);
        Assert.Equal(RaxSentinel, harness.Call(0));

        GuestFastPath.PublishHostSelf(handle);
        Assert.Equal(handle, harness.Call(0));

        // A guest thread binding over it replaces the handle; unbinding sends the call back.
        var guest = NewHandle();
        harness.Bind(guest);
        Assert.Equal(guest, harness.Call(0));
        harness.Bind(0);
        Assert.Equal(RaxSentinel, harness.Call(0));

        // An already-published handle is not overwritten by a second publish.
        GuestFastPath.PublishHostSelf(handle);
        GuestFastPath.PublishHostSelf(NewHandle());
        Assert.Equal(handle, harness.Call(0));

        // A scheduler that forgot its threads (the loader's next session) sends the call back to
        // the managed path, which registers the thread again and publishes afresh.
        GuestFastPath.ForgetPublishedSelves();
        Assert.Equal(RaxSentinel, harness.Call(0));
        GuestFastPath.PublishHostSelf(handle);
        Assert.Equal(handle, harness.Call(0));
    }

    [Fact]
    public void GetspecificStub_ReadsTheThreadCurrentlyBound()
    {
        if (!CanRunStubs())
        {
            return;
        }

        using var harness = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadGetspecific);
        var first = NewHandle();
        var second = NewHandle();
        GuestFastPath.SetSpecific(first, KeyBase + 2, 0x1111UL);
        GuestFastPath.SetSpecific(second, KeyBase + 2, 0x2222UL);

        harness.Bind(first);
        Assert.Equal(0x1111UL, harness.Call(KeyBase + 2));

        harness.Bind(second);
        Assert.Equal(0x2222UL, harness.Call(KeyBase + 2));

        harness.Bind(first);
        Assert.Equal(0x1111UL, harness.Call(KeyBase + 2));
    }

    // scePthreadGetthreadid answers the id the managed export published for the self handle bound
    // here, and nothing else: every bind, rebind, forget, unbind and release takes it back.
    [Fact]
    public void ThreadIdStub_AnswersOnlyTheIdPublishedForTheBoundHandle()
    {
        if (!CanRunStubs())
        {
            return;
        }

        using var harness = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadGetthreadid);
        var first = NewHandle();
        var second = NewHandle();

        // Nothing bound: the export answers (and publishes nothing for a handle that is not bound).
        Assert.Equal(RaxSentinel, harness.Call(0));
        GuestFastPath.PublishThreadUniqueId(first, 41);
        Assert.Equal(RaxSentinel, harness.Call(0));

        // Bound, but the export has not answered yet.
        harness.Bind(first);
        Assert.Equal(RaxSentinel, harness.Call(0));
        GuestFastPath.PublishThreadUniqueId(first, 41);
        Assert.Equal(41UL, harness.Call(0));
        // Another handle's id never lands in this block.
        GuestFastPath.PublishThreadUniqueId(second, 42);
        Assert.Equal(41UL, harness.Call(0));

        // Rebinding clears the id until the export answers for the new handle, both ways.
        harness.Bind(second);
        Assert.Equal(RaxSentinel, harness.Call(0));
        GuestFastPath.PublishThreadUniqueId(second, 42);
        Assert.Equal(42UL, harness.Call(0));
        harness.Bind(first);
        Assert.Equal(RaxSentinel, harness.Call(0));
        GuestFastPath.PublishThreadUniqueId(first, 41);
        Assert.Equal(41UL, harness.Call(0));

        // A scheduler that forgot its threads, an unbind and a thread exit all take it back.
        GuestFastPath.ForgetPublishedSelves();
        Assert.Equal(RaxSentinel, harness.Call(0));
        harness.Bind(first);
        GuestFastPath.PublishThreadUniqueId(first, 41);
        GuestFastPath.UnbindCurrentThread();
        Assert.Equal(RaxSentinel, harness.Call(0));
        harness.Bind(first);
        GuestFastPath.PublishThreadUniqueId(first, 41);
        GuestFastPath.ReleaseThread(first);
        Assert.Equal(RaxSentinel, harness.Call(0));

        // A host self published after a forget never inherits a guest thread's id.
        harness.Bind(first);
        GuestFastPath.PublishThreadUniqueId(first, 41);
        harness.Bind(0);
        GuestFastPath.PublishHostSelf(second);
        Assert.Equal(RaxSentinel, harness.Call(0));
    }

    // The export publishes the id it answers for a bound guest thread, and the stub then answers
    // exactly that; leaving the guest thread takes it back.
    [Fact]
    public void ThreadIdStub_AnswersWhatTheExportAnsweredForTheBoundGuestThread()
    {
        if (!CanRunStubs())
        {
            return;
        }

        using var harness = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadGetthreadid);
        var handle = NewHandle();
        var previous = GuestThreadExecution.EnterGuestThread(handle);
        try
        {
            Assert.Equal(RaxSentinel, harness.Call(0));
            var ctx = new CpuContext(new FakeCpuMemory(0x1_0000_0000, 0x1000), Generation.Gen5);
            Assert.Equal(0, SharpEmu.Libs.Kernel.KernelPthreadCompatExports.PthreadGetthreadid(ctx));
            var id = ctx[CpuRegister.Rax];
            Assert.NotEqual(0UL, id);
            Assert.Equal(id, harness.Call(0));
            SharpEmu.Libs.Kernel.KernelPthreadCompatExports.PosixPthreadGetthreadidNp(ctx);
            Assert.Equal(id, ctx[CpuRegister.Rax]);
        }
        finally
        {
            GuestThreadExecution.RestoreGuestThread(previous);
        }

        Assert.Equal(RaxSentinel, harness.Call(0));
    }

    /// <summary>
    /// Measures the per-call cost the stubs replace. The managed gateway costs
    /// ~2.9 us/call as measured in-game with SHARPEMU_PERF_HLE=1; the stub must
    /// be orders of magnitude below that, so the bound is deliberately loose
    /// enough to survive a loaded CI machine while still failing if a stub ever
    /// regains a managed transition.
    /// </summary>
    [Fact]
    public void Stubs_CostFarLessThanTheManagedGateway()
    {
        if (!CanRunStubs())
        {
            return;
        }

        using var self = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadSelf);
        using var getspecific = new StubHarness(DirectExecutionBackend.GuestFastPathStub.PthreadGetspecific);
        var handle = NewHandle();
        self.Bind(handle);
        GuestFastPath.SetSpecific(handle, KeyBase + 4, 0x99UL);

        var selfNanos = MeasureNanosPerCall(self, 0);
        getspecific.Bind(handle);
        var getspecificNanos = MeasureNanosPerCall(getspecific, KeyBase + 4);

        Assert.True(
            selfNanos < 500,
            $"pthread_self stub cost {selfNanos:F1} ns/call; the managed gateway it replaces costs ~2900 ns/call.");
        Assert.True(
            getspecificNanos < 500,
            $"pthread_getspecific stub cost {getspecificNanos:F1} ns/call; the managed gateway costs ~2900 ns/call.");
    }

    private static double MeasureNanosPerCall(StubHarness harness, ulong argument)
    {
        const int iterations = 2_000_000;
        for (var i = 0; i < 100_000; i++)
        {
            _ = harness.Call(argument);
        }

        var start = Stopwatch.GetTimestamp();
        for (var i = 0; i < iterations; i++)
        {
            _ = harness.Call(argument);
        }

        var elapsed = Stopwatch.GetTimestamp() - start;
        // The measured loop includes the managed calli that a guest call does not
        // pay, so this is an upper bound on the stub's own cost.
        return elapsed * 1_000_000_000.0 / Stopwatch.Frequency / iterations;
    }

    private const ulong MemoryCopySlowPathMarker = 0x5105_1A7B_AC4E_0001UL;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MemoryCopyStub_CopiesForwardAndReturnsTheDestination(bool translated)
    {
        if (!CanCopy(translated))
        {
            return;
        }

        using var stub = new MemoryCopyStub(translated);
        var source = Enumerable.Range(1, 300).Select(value => (byte)value).ToArray();
        var destination = new byte[300];
        fixed (byte* sourcePointer = source)
        fixed (byte* destinationPointer = destination)
        {
            Assert.Equal((ulong)destinationPointer, stub.Call(destinationPointer, sourcePointer, 300));
            Assert.Equal((ulong)destinationPointer, stub.Call(destinationPointer + 7, sourcePointer, 0) - 7);
        }

        Assert.Equal(source, destination);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MemoryCopyStub_HandlesADestinationBelowAnOverlappingSource(bool translated)
    {
        if (!CanCopy(translated))
        {
            return;
        }

        using var stub = new MemoryCopyStub(translated);
        var buffer = Enumerable.Range(0, 64).Select(value => (byte)value).ToArray();
        fixed (byte* pointer = buffer)
        {
            Assert.Equal((ulong)pointer, stub.Call(pointer, pointer + 8, 40));
        }

        Assert.Equal(Enumerable.Range(8, 40).Select(value => (byte)value), buffer.Take(40));
        Assert.Equal(Enumerable.Range(40, 24).Select(value => (byte)value), buffer.Skip(40));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MemoryCopyStub_LeavesADestinationInsideTheSourceToTheManagedExport(bool translated)
    {
        if (!CanCopy(translated))
        {
            return;
        }

        using var stub = new MemoryCopyStub(translated);
        var buffer = Enumerable.Range(0, 64).Select(value => (byte)value).ToArray();
        var original = buffer.ToArray();
        fixed (byte* pointer = buffer)
        {
            Assert.Equal(MemoryCopySlowPathMarker, stub.Call(pointer + 8, pointer, 40));
            Assert.Equal(MemoryCopySlowPathMarker, stub.Call(pointer, pointer, 1));
        }

        Assert.Equal(original, buffer);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MemorySetStub_FillsEveryLengthAndLeavesTheEdgesCasesToTheManagedExport(bool translated)
    {
        if (!CanCopy(translated))
        {
            return;
        }

        using var stub = new MemoryCopyStub(translated, memset: true);
        var buffer = new byte[96];
        fixed (byte* pointer = buffer)
        {
            foreach (var length in new[] { 0, 1, 15, 16, 17, 31, 32, 33, 47, 64 })
            {
                Array.Fill(buffer, (byte)0xEE);
                Assert.Equal((ulong)(pointer + 3), stub.Call(pointer + 3, (byte*)0xAB, (nuint)length));
                for (var i = 0; i < buffer.Length; i++)
                {
                    var inside = i >= 3 && i < 3 + length;
                    Assert.Equal(inside ? (byte)0xAB : (byte)0xEE, buffer[i]);
                }
            }

            Assert.Equal(MemoryCopySlowPathMarker, stub.Call((byte*)0x1000, (byte*)0, 16));
            Assert.Equal(MemoryCopySlowPathMarker, stub.Call((byte*)0xFFFF_FFFF_FFFF_0000UL, (byte*)0, 16));
            Assert.Equal(MemoryCopySlowPathMarker, stub.Call(pointer, (byte*)0, 0x100001));
        }
    }

    /// <summary>
    /// The test in front of a copy of a page or more (GuestCopyWatchMap): any watched page under the destination, and
    /// only one under it, asks the dispatch for the managed export before a byte is written, with the stub's arguments and
    /// from the address the dispatch knows the request by. Where the answer is not the destination the stub makes the copy.
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void MemoryStubs_LeaveADestinationUnderAWatchToTheManagedExport(bool memset, bool translated)
    {
        if (!CanCopy(translated))
        {
            return;
        }

        const int page = 1 << ReadOnlyPageMap.PageShift, pages = 200;
        byte* region = null;
        for (var hint = 0x10_0000_0000UL; region == null && hint < TrackerLayout.SpaceBytes; hint += 0x10_0000_0000UL)
        {
            region = (byte*)HostMemory.Alloc((void*)hint, 2 * pages * page, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE);
        }

        Assert.True(region != null && (ulong)region + 2 * pages * page <= TrackerLayout.SpaceBytes, "no free pages below the tracked space");
        // One bit per page of the whole tracked space, as both maps have it; only the touched pages cost memory.
        var map = (ulong*)HostMemory.Alloc(null, (nuint)(TrackerLayout.SpaceBytes >> (ReadOnlyPageMap.PageShift + 3)), HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE);
        var cell = (nint*)NativeMemory.AllocZeroed((nuint)sizeof(nint));
        Assert.True(map != null);
        try
        {
            using var stub = new MemoryCopyStub(translated, memset, (nint)cell);
            var source = region + pages * page;
            new Span<byte>(source, pages * page).Fill(0x5A);
            var argument = memset ? (byte*)0x5A : source;
            var first = (ulong)region >> ReadOnlyPageMap.PageShift;
            // Longer ones are not the memset stub's.
            var longest = (int)Math.Min(199, DirectExecutionBackend.MemorySetStubMaxBytes / page) * page;
            // Page 57 starts another word of the map, or the ones around it do: every bit position is used.
            foreach (var (offset, length) in new[]
            {
                (0, page), (0, page + 1), (1, page), (page - 1, page), (3 * page, 5 * page), (0x123, Math.Min(70 * page, longest)), (0, longest),
                (199 * page - longest, longest),
            })
            {
                var destination = region + offset;
                var last = (offset + length - 1) / page;
                for (var watched = -1; watched < pages; watched++)
                {
                    *cell = (nint)map;
                    var bit = first + (ulong)Math.Max(watched, 0);
                    map[bit >> 6] = watched < 0 ? 0 : 1UL << (int)(bit & 63);
                    new Span<byte>(region, pages * page).Clear();
                    var hit = watched >= offset / page && watched <= last;
                    stub.Answer = (ulong)destination;
                    Assert.Equal((ulong)destination, stub.Call(destination, argument, (nuint)length));
                    Assert.Equal(hit ? -1 : offset, new ReadOnlySpan<byte>(region, pages * page).IndexOf((byte)0x5A));
                    Assert.Equal(hit ? 0 : length, new ReadOnlySpan<byte>(region, pages * page).Count((byte)0x5A));
                    var request = stub.TakeCall();
                    Assert.Equal(hit, request is not null);
                    if (hit)
                    {
                        Assert.Equal(((ulong)destination, (ulong)argument, (ulong)length, DirectExecutionBackend.CopyReleaseRequest,
                            DirectExecutionBackend.CopyRequestThroughExport | (memset ? DirectExecutionBackend.CopyRequestFill : 0), stub.RequestReturn), request);
                        // The guest may not make this copy, or the export could not: the stub's own stores run.
                        stub.Answer = DirectExecutionBackend.CopyRequestRunStub;
                        Assert.Equal((ulong)destination, stub.Call(destination, argument, (nuint)length));
                        Assert.Equal(offset, new ReadOnlySpan<byte>(region, pages * page).IndexOf((byte)0x5A));
                        Assert.Equal(length, new ReadOnlySpan<byte>(region, pages * page).Count((byte)0x5A));
                        Assert.NotNull(stub.TakeCall());

                        // No map published: the copy runs, whatever a map would say.
                        *cell = 0;
                        Assert.Equal((ulong)destination, stub.Call(destination, argument, (nuint)length));
                        Assert.Null(stub.TakeCall());
                    }

                    map[bit >> 6] = 0;
                }
            }

            // A shorter copy is not tested.
            *cell = (nint)map;
            map[first >> 6] = 1UL << (int)(first & 63);
            Assert.Equal((ulong)region, stub.Call(region, argument, DirectExecutionBackend.CopyWatchMinimumBytes - 1));
            Assert.Null(stub.TakeCall());
            // Nor one outside the tracked space, for which the map has no bits.
            byte* outside = null;
            for (var hint = 2 * TrackerLayout.SpaceBytes; outside == null && hint < 8 * TrackerLayout.SpaceBytes; hint += TrackerLayout.SpaceBytes / 2)
            {
                outside = (byte*)HostMemory.Alloc((void*)hint, 2 * page, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE);
            }

            Assert.True((ulong)outside >= TrackerLayout.SpaceBytes, "no free pages above the tracked space");
            try
            {
                Assert.Equal((ulong)outside, stub.Call(outside, argument, 2 * page));
                Assert.Null(stub.TakeCall());
                Assert.Equal(-1, new ReadOnlySpan<byte>(outside, 2 * page).IndexOfAnyExcept((byte)0x5A));
            }
            finally
            {
                _ = HostMemory.Free(outside, 0, HostMemory.MEM_RELEASE);
            }
        }
        finally
        {
            NativeMemory.Free(cell);
            _ = HostMemory.Free(map, 0, HostMemory.MEM_RELEASE);
            _ = HostMemory.Free(region, 0, HostMemory.MEM_RELEASE);
        }
    }

    /// <summary>The memcpy stub called with the platform (SysV) convention the guest uses.</summary>
    private sealed class MemoryCopyStub : IDisposable
    {
        private readonly byte* _page;

        // What the fallback was last entered with (RDI, RSI, RDX, RCX, R8, its return address), whether it was, and its answer.
        private readonly ulong* _slots = (ulong*)NativeMemory.AllocZeroed(8 * sizeof(ulong));

        // Runs the stub where the CPU cannot.
        private readonly DirectExecutionBackend? _backend;
        private readonly CpuContext? _context;

        public MemoryCopyStub(bool translated, bool memset = false, nint watchCell = 0)
        {
            if (RuntimeInformation.ProcessArchitecture != Architecture.X64)
            {
                var modules = new ModuleManager();
                modules.Freeze();
                _backend = new DirectExecutionBackend(modules);
                _context = new CpuContext(new FakeCpuMemory(0x10000, 0x1000), Generation.Gen5);
            }

            Answer = MemoryCopySlowPathMarker;
            _page = (byte*)HostMemory.Alloc(
                null,
                4096,
                HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE,
                HostMemory.PAGE_EXECUTE_READWRITE);
            Assert.True(_page != null);

            // Fallback at +0x400: notes its registers and answers.
            byte[] fallback =
            [
                0x48, 0xB8, .. BitConverter.GetBytes((ulong)_slots),    // mov rax, slots
                0x48, 0x89, 0x38, 0x48, 0x89, 0x70, 0x08,               // mov [rax], rdi / mov [rax+8], rsi
                0x48, 0x89, 0x50, 0x10, 0x48, 0x89, 0x48, 0x18,         // mov [rax+16], rdx / mov [rax+24], rcx
                0x4C, 0x89, 0x40, 0x20,                                 // mov [rax+32], r8
                0x48, 0x8B, 0x0C, 0x24, 0x48, 0x89, 0x48, 0x28,         // mov rcx, [rsp] / mov [rax+40], rcx
                0x48, 0xFF, 0x40, 0x30,                                 // inc qword [rax+48]
                0x48, 0x8B, 0x40, 0x38, 0xC3,                           // mov rax, [rax+56] / ret
            ];
            fallback.CopyTo(new Span<byte>(_page + 0x400, fallback.Length));

            var stub = DirectExecutionBackend.EmitGuestFastPathStub(
                memset ? DirectExecutionBackend.GuestFastPathStub.MemorySet : DirectExecutionBackend.GuestFastPathStub.MemoryCopy,
                0, (nint)(_page + 0x400), watchCell, translated);
            for (var i = 0; i < stub.Count; i++)
            {
                _page[i] = stub[i];
            }

            RequestReturn = (ulong)_page + (ulong)DirectExecutionBackend.CallReturnOffset(stub);
            Assert.True(HostMemory.Protect(_page, 4096, HostMemory.PAGE_EXECUTE_READ, out _));
        }

        public ulong RequestReturn { get; }

        public ulong Answer
        {
            get => _slots[7];
            set => _slots[7] = value;
        }

        public (ulong Rdi, ulong Rsi, ulong Rdx, ulong Rcx, ulong R8, ulong Return)? TakeCall()
        {
            var calls = _slots[6];
            _slots[6] = 0;
            Assert.True(calls <= 1, $"{calls} calls of the fallback");
            return calls == 0 ? null : (_slots[0], _slots[1], _slots[2], _slots[3], _slots[4], _slots[5]);
        }

        public ulong Call(byte* destination, byte* source, nuint count) => _backend is null
            ? ((delegate* unmanaged<byte*, byte*, nuint, ulong>)_page)(destination, source, count)
            : EmittedCode.Call(_backend, (nint)_page, _context!, (ulong)destination, (ulong)source, count);

        public void Dispose()
        {
            _backend?.Dispose();
            _ = HostMemory.Free(_page, 0, HostMemory.MEM_RELEASE);
            NativeMemory.Free(_slots);
        }
    }

    /// <summary>The stub for the translator is x86-64 code like the other one, so it runs in both kinds of process.</summary>
    private static bool CanCopy(bool translated) => CanRunStubs() ||
        translated && OperatingSystem.IsMacOS() && GuestExecution.IsTranslated;

    private static bool CanRunStubs() =>
        OperatingSystem.IsMacOS() && RuntimeInformation.ProcessArchitecture == Architecture.X64;

    private static ulong NewHandle() =>
        0x0000700020000000UL + ((ulong)Environment.CurrentManagedThreadId << 20) +
        ((ulong)Interlocked.Increment(ref _handleCounter) << 8);

    private static int _handleCounter;

    /// <summary>
    /// Owns one emitted stub, a fallback trampoline that reports "slow path
    /// taken" by returning the incoming RAX, and a caller thunk that sets up
    /// RAX/RDI the way guest code would.
    /// </summary>
    private sealed class StubHarness : IDisposable
    {
        // One native TLS key for the whole fixture: GuestFastPath publishes a
        // host thread's block exactly once, so a second key would never receive
        // it and every stub would silently take the slow path.
        private static readonly uint BlockTlsKey = EnableFastPath();

        private readonly byte* _page;
        private readonly delegate* unmanaged<ulong> _entry;
        private readonly ulong* _argumentSlot;

        private static uint EnableFastPath()
        {
            var platform = DirectExecutionPlatform.Current;
            var key = platform.AllocateTlsSlot();
            Assert.NotEqual(uint.MaxValue, key);
            GuestFastPath.Enable(block => platform.SetTlsValue(key, block));
            return key;
        }

        public StubHarness(DirectExecutionBackend.GuestFastPathStub kind)
        {
            var key = BlockTlsKey;
            // xunit reuses host threads, and the bindings are thread-local.
            GuestFastPath.UnbindCurrentThread();

            _page = (byte*)HostMemory.Alloc(
                null,
                4096,
                HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE,
                HostMemory.PAGE_EXECUTE_READWRITE);
            Assert.True(_page != null);

            // The argument the thunk loads into RDI lives outside the code page,
            // which becomes read-execute below.
            _argumentSlot = (ulong*)NativeMemory.AllocZeroed(sizeof(ulong));

            // Fallback trampoline at +0x100: `ret`, which hands back RAX exactly
            // as the stub left it.
            _page[0x100] = 0xC3;

            var stub = DirectExecutionBackend.EmitGuestFastPathStub(kind, key, (nint)(_page + 0x100));
            for (var i = 0; i < stub.Count; i++)
            {
                _page[0x200 + i] = stub[i];
            }

            // Caller thunk at +0: mov rax, sentinel / mov rdi, [argumentSlot] /
            // mov r11, stub / call r11 / ret. Only caller-saved registers are
            // touched, so the managed caller's state is safe.
            var offset = 0;
            Emit(ref offset, 0x48, 0xB8);
            EmitU64(ref offset, RaxSentinel);
            Emit(ref offset, 0x48, 0xBF);
            EmitU64(ref offset, (ulong)(nint)_argumentSlot);
            Emit(ref offset, 0x48, 0x8B, 0x3F); // mov rdi, [rdi]
            Emit(ref offset, 0x49, 0xBB);
            EmitU64(ref offset, (ulong)(nint)(_page + 0x200));
            Emit(ref offset, 0x41, 0xFF, 0xD3); // call r11
            Emit(ref offset, 0xC3);
            Assert.True(offset < 0x100);

            Assert.True(HostMemory.Protect(_page, 4096, HostMemory.PAGE_EXECUTE_READ, out _));
            HostMemory.FlushInstructionCache(_page, 4096);
            _entry = (delegate* unmanaged<ulong>)_page;
        }

        public void Bind(ulong guestThreadHandle) => GuestFastPath.BindGuestThread(guestThreadHandle);

        public void BindHost(ulong hostThreadHandle) => GuestFastPath.BindHostThread(hostThreadHandle);

        public ulong Call(ulong argument)
        {
            *_argumentSlot = argument;
            return _entry();
        }

        public void Dispose()
        {
            GuestFastPath.UnbindCurrentThread();
            NativeMemory.Free(_argumentSlot);
            _ = HostMemory.Free(_page, 0, HostMemory.MEM_RELEASE);
        }

        private void Emit(ref int offset, params byte[] bytes)
        {
            foreach (var value in bytes)
            {
                _page[offset++] = value;
            }
        }

        private void EmitU64(ref int offset, ulong value)
        {
            for (var i = 0; i < 8; i++)
            {
                _page[offset++] = (byte)(value >> (i * 8));
            }
        }
    }
}
