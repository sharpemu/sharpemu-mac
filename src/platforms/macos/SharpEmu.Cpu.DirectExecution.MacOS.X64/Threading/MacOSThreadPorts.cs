// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

#if SHARPEMU_CPU_MACOS_ARM64
namespace SharpEmu.Cpu.DirectExecution.MacOS.Arm64;
#else
namespace SharpEmu.Cpu.DirectExecution.MacOS.X64;
#endif

/// <summary>
/// The Mach ports of this process's threads, found by the id guest threads record: the low half of what
/// <c>pthread_threadid_np</c> gives.
/// </summary>
/// <remarks>
/// Finding one lists every thread of the process, so the ports are kept: a right to a thread's port stays valid as a
/// name after the thread is gone and no other thread can take that name while it is held. A list is made only when an
/// id is not known yet, and it drops the ports of the threads that have ended since.
/// </remarks>
internal static unsafe class MacOSThreadPorts
{
    private const string LibSystem = "/usr/lib/libSystem.B.dylib";
    private const int ThreadBasicInfo = 3;
    private const uint ThreadBasicInfoCount = 10;
    private const int ThreadIdentifierInfo = 4;
    private const uint ThreadIdentifierInfoCount = 6;
    private const uint SendRight = 0;
    private const long NanosecondsPerSecond = 1_000_000_000;
    private const long NanosecondsPerMicrosecond = 1000;

    private static readonly object _gate = new();
    private static readonly Dictionary<uint, uint> _ports = [];
    private static readonly uint _task = ReadTaskPort();

    /// <summary>A port of the thread for <see cref="Close"/>, or 0 when no thread of this process has the id.</summary>
    public static nint Open(uint threadId)
    {
        if (threadId == 0 || _task == 0)
        {
            return 0;
        }

        lock (_gate)
        {
            if (_ports.TryGetValue(threadId, out var known) && Retain(known))
            {
                return (nint)known;
            }

            ListThreads();
            return _ports.TryGetValue(threadId, out var listed) && Retain(listed) ? (nint)listed : 0;
        }
    }

    public static bool Close(uint port) => mach_port_deallocate(_task, port) == 0;

    public static uint ReadThreadId(uint port)
    {
        var info = stackalloc ulong[3];
        var count = ThreadIdentifierInfoCount;
        return thread_info(port, ThreadIdentifierInfo, info, ref count) == 0 ? unchecked((uint)info[0]) : 0;
    }

    public static bool TryReadCpuTime(uint port, out long nanoseconds)
    {
        // thread_basic_info: user and system time as { seconds, microseconds }, then six words not used here.
        var info = stackalloc int[(int)ThreadBasicInfoCount];
        var count = ThreadBasicInfoCount;
        if (thread_info(port, ThreadBasicInfo, info, ref count) != 0)
        {
            nanoseconds = 0;
            return false;
        }

        nanoseconds = (info[0] + info[2]) * NanosecondsPerSecond + (info[1] + info[3]) * NanosecondsPerMicrosecond;
        return true;
    }

    // A name whose thread has ended cannot take another right.
    private static bool Retain(uint port) => mach_port_mod_refs(_task, port, SendRight, 1) == 0;

    private static void ListThreads()
    {
        if (task_threads(_task, out var threads, out var count) != 0)
        {
            return;
        }

        var before = new Dictionary<uint, uint>(_ports);
        _ports.Clear();
        for (var index = 0; index < count; index++)
        {
            // The list comes with a right of its own to each port, which is the one that is kept.
            var port = ((uint*)threads)[index];
            var id = ReadThreadId(port);
            if (id == 0 || !_ports.TryAdd(id, port))
            {
                Close(port);
            }
        }

        foreach (var port in before.Values)
        {
            Close(port);
        }

        _ = vm_deallocate(_task, threads, (nuint)count * sizeof(uint));
    }

    private static uint ReadTaskPort() =>
        NativeLibrary.TryGetExport(NativeLibrary.Load(LibSystem), "mach_task_self_", out var address) ? *(uint*)address : 0;

    [DllImport(LibSystem)]
    private static extern int task_threads(uint task, out nint threads, out int threadCount);

    [DllImport(LibSystem)]
    private static extern int thread_info(uint thread, int flavor, void* info, ref uint infoCount);

    [DllImport(LibSystem)]
    private static extern int mach_port_mod_refs(uint task, uint name, uint right, int delta);

    [DllImport(LibSystem)]
    private static extern int mach_port_deallocate(uint task, uint name);

    [DllImport(LibSystem)]
    private static extern int vm_deallocate(uint task, nint address, nuint size);
}
