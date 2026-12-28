// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Host;

namespace SharpEmu.Host.MacOS;

internal sealed unsafe partial class MacHostThreading : IHostThreading
{
    public uint AllocateTlsSlot()
    {
        nuint key;
        return pthread_key_create(&key, 0) == 0 ? (uint)key : uint.MaxValue;
    }

    public bool FreeTlsSlot(uint slot) => pthread_key_delete(slot) == 0;

    public bool SetTlsValue(uint slot, nint value) => pthread_setspecific(slot, value) == 0;

    public nint GetTlsValue(uint slot) => pthread_getspecific(slot);

    public uint CurrentThreadId
    {
        get
        {
            ulong id;
            return pthread_threadid_np(0, &id) == 0 ? unchecked((uint)id) : 0u;
        }
    }

    public void RequestTimerResolution()
    {
        // Darwin sleep primitives are already high-resolution; there is no
        // timeBeginPeriod equivalent to request.
    }

    // macOS offers no pthread-level affinity API (thread affinity sets are
    // hints the scheduler may ignore), so callers treat false as
    // "not applied".
    public bool TrySetCurrentThreadAffinity(nuint affinityMask) => false;

    /// <remarks>The entry point would be emitted x86-64 code, which the CPU here cannot run.</remarks>
    public nint CreateNativeThread(nint entry, nint parameter, nuint stackReserveBytes, out uint threadId)
    {
        threadId = 0;
        return 0;
    }

    public bool WaitForThreadExit(nint threadHandle, uint timeoutMilliseconds) => false;

    public void CloseThreadHandle(nint threadHandle)
    {
    }

    public bool TryCaptureThreadRegisters(uint threadId, out HostCapturedRegisters registers)
    {
        registers = default;
        return false;
    }

    [LibraryImport("libc")]
    private static partial int pthread_key_create(nuint* key, nint destructor);

    [LibraryImport("libc")]
    private static partial int pthread_key_delete(nuint key);

    [LibraryImport("libc")]
    private static partial int pthread_setspecific(nuint key, nint value);

    [LibraryImport("libc")]
    private static partial nint pthread_getspecific(nuint key);

    [LibraryImport("libc")]
    private static partial int pthread_threadid_np(nint thread, ulong* threadId);
}
