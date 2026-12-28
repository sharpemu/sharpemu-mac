// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Cpu.DirectExecution.MacOS.Arm64;

/// <summary>What the execution engine asks about host threads.</summary>
internal static unsafe partial class MacOSThreads
{
    /// <summary>A number that names the calling thread as long as it lives.</summary>
    public static uint CurrentId
    {
        get
        {
            ulong id;
            return pthread_threadid_np(0, &id) == 0 ? unchecked((uint)id) : 0;
        }
    }

    /// <summary>One minute's load average, or -1 when it cannot be read.</summary>
    public static double LoadAverage
    {
        get
        {
            double load;
            return getloadavg(&load, 1) == 1 ? load : -1;
        }
    }

    public static uint AllocateSlot()
    {
        nuint key;
        return pthread_key_create(&key, 0) == 0 ? checked((uint)key) : uint.MaxValue;
    }

    public static bool FreeSlot(uint slot) => pthread_key_delete(slot) == 0;

    public static bool SetSlot(uint slot, nint value) => pthread_setspecific(slot, value) == 0;

    public static nint GetSlot(uint slot) => pthread_getspecific(slot);

    /// <summary>The calling thread's own stack: [bottom, top).</summary>
    public static bool TryGetStack(out ulong bottom, out ulong top)
    {
        var self = pthread_self();
        top = (ulong)pthread_get_stackaddr_np(self);
        var size = (ulong)pthread_get_stacksize_np(self);
        if (top == 0 || size == 0 || size > top)
        {
            bottom = top = 0;
            return false;
        }

        bottom = top - size;
        return true;
    }

    [LibraryImport("libSystem.dylib")]
    private static partial int pthread_threadid_np(nint thread, ulong* id);

    [LibraryImport("libSystem.dylib")]
    private static partial int getloadavg(double* averages, int count);

    [LibraryImport("libSystem.dylib")]
    private static partial int pthread_key_create(nuint* key, nint destructor);

    [LibraryImport("libSystem.dylib")]
    private static partial int pthread_key_delete(nuint key);

    [LibraryImport("libSystem.dylib")]
    private static partial int pthread_setspecific(nuint key, nint value);

    [LibraryImport("libSystem.dylib")]
    private static partial nint pthread_getspecific(nuint key);

    [LibraryImport("libSystem.dylib")]
    private static partial nint pthread_self();

    [LibraryImport("libSystem.dylib")]
    private static partial nint pthread_get_stackaddr_np(nint thread);

    [LibraryImport("libSystem.dylib")]
    private static partial nuint pthread_get_stacksize_np(nint thread);
}
