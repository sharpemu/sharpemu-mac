// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.HLE.Host;

/// <summary>
/// A counting signal between two threads of the frame: <see cref="Release"/> wakes the thread in <see cref="Wait"/>, or lets
/// its next wait pass.
/// </summary>
/// <remarks>
/// SemaphoreSlim does the same, but its release goes through a managed monitor and the runtime's wait queues: it cost a
/// real-time GPU worker about 50 us each on a busy M4, where a libdispatch semaphore costs 0.3 us and the woken real-time
/// thread runs 2 us later. A waiting thread is in native code, so it does not hold up a garbage collection. The native object
/// goes with this one: whoever waits or releases holds a reference, so nobody has to know when the last of them is done.
/// </remarks>
public sealed partial class HostWakeSignal
{
    private const ulong Forever = ulong.MaxValue;

    private readonly SemaphoreSlim? _managed;
    private readonly nint _native;

    public HostWakeSignal()
    {
        if (OperatingSystem.IsMacOS())
        {
            _native = dispatch_semaphore_create(0);
        }

        if (_native == 0)
        {
            _managed = new SemaphoreSlim(0);
        }
    }

    public void Release()
    {
        if (_managed is { } managed)
        {
            managed.Release();
            return;
        }

        _ = dispatch_semaphore_signal(_native);
        GC.KeepAlive(this);
    }

    public void Wait()
    {
        if (_managed is { } managed)
        {
            managed.Wait();
            return;
        }

        _ = dispatch_semaphore_wait(_native, Forever);
        GC.KeepAlive(this);
    }

    ~HostWakeSignal()
    {
        if (_native != 0)
        {
            dispatch_release(_native);
        }
    }

    [LibraryImport("libSystem.B.dylib")]
    private static partial nint dispatch_semaphore_create(nint value);

    [LibraryImport("libSystem.B.dylib")]
    private static partial nint dispatch_semaphore_signal(nint semaphore);

    [LibraryImport("libSystem.B.dylib")]
    private static partial nint dispatch_semaphore_wait(nint semaphore, ulong timeout);

    [LibraryImport("libSystem.B.dylib")]
    private static partial void dispatch_release(nint semaphore);
}
