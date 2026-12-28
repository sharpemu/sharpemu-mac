// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Libs.Tests.Memory;

[CollectionDefinition("GuestImageWriteTracker", DisableParallelization = true)]
public sealed class GuestImageWriteTrackerCollection;

[Collection("GuestImageWriteTracker")]
public sealed unsafe class GuestImageWriteFaultTests
{
    private const nuint AllocationBytes = 16384;
    public GuestImageWriteFaultTests()
    {
        if (!OperatingSystem.IsWindows()) GuestImageWriteTracker.Configure(true);
    }

    [TrackedWriteFaultFact]
    public void FaultsDelayedBehindAnotherThreadsRestoreStillHaveNoOwnershipProof()
    {
        using var memory = new Mapping();
        GuestImageWriteTracker.Track(memory.Address, 3 * 4096);
        using var ready = new CountdownEvent(2);
        using var release = new ManualResetEventSlim();
        Task<(bool SawArmed, bool Recovered)> Pending(ulong fault) => Task.Run(() =>
        {
            // Scheduling barriers live outside the production signal path.
            var found = GuestImageWriteTracker.TryGetProtectionState(memory.Address, out _, out var armed);
            ready.Signal();
            return (found && armed, release.Wait(TimeSpan.FromSeconds(10)) &&
                GuestImageWriteTracker.TryHandleWriteFault(fault));
        });
        var first = Pending(memory.Address + 128);
        var second = Pending(memory.Address + 2 * 4096 + 256);
        try
        {
            Assert.True(ready.Wait(TimeSpan.FromSeconds(10)));
            Assert.True(GuestImageWriteTracker.TryHandleWriteFault(memory.Address + 4096 + 16));
            release.Set();
            Assert.True(Task.WaitAll([first, second], TimeSpan.FromSeconds(10)));
            Assert.True(first.Result.SawArmed);
            Assert.True(second.Result.SawArmed);
            // Address-only lookup cannot identify either pending invocation
            // after the third writer has removed the protection owner.
            Assert.False(first.Result.Recovered);
            Assert.False(second.Result.Recovered);
            Assert.True(GuestImageWriteTracker.TryGetWriteGeneration(memory.Address, out var generation));
            Assert.Equal(1, generation);
            Assert.True(GuestImageWriteTracker.PeekDirty(memory.Address));
            for (ulong offset = 0; offset < 3 * 4096; offset += 4096)
                Assert.Equal(HostMemory.PAGE_READWRITE, NativePageProtection.Query(memory.Address + offset));
            Assert.False(GuestImageWriteTracker.TryHandleWriteFault(memory.Address));
        }
        finally
        {
            release.Set();
            _ = Task.WaitAll([first, second], TimeSpan.FromSeconds(10));
        }
    }

    private sealed class Mapping : IDisposable
    {
        private readonly void* _pointer;
        public ulong Address => (ulong)_pointer;
        public Mapping()
        {
            _pointer = HostMemory.Alloc(null, AllocationBytes, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE);
            Assert.NotEqual(0, (nint)_pointer);
        }
        public void Dispose()
        {
            GuestImageWriteTracker.Untrack(Address);
            Assert.True(HostMemory.Free(_pointer, 0, HostMemory.MEM_RELEASE));
        }
    }
}

public sealed class TrackedWriteFaultFactAttribute : FactAttribute
{
    public TrackedWriteFaultFactAttribute()
    {
        if (OperatingSystem.IsWindows() || Environment.SystemPageSize != 4096)
            Skip = "The tracker fixture requires POSIX native 4 KiB protection.";
    }
}
public sealed class TrackedWriteFaultTheoryAttribute : TheoryAttribute
{
    public TrackedWriteFaultTheoryAttribute()
    {
        if (OperatingSystem.IsWindows() || Environment.SystemPageSize != 4096)
            Skip = "The tracker fixture requires POSIX native 4 KiB protection.";
    }
}
