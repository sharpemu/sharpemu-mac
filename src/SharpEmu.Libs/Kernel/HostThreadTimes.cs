// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Libs.Kernel;

/// <summary>
/// The calling host thread's user and system CPU time, the source of the guest's
/// getrusage(RUSAGE_THREAD) and CLOCK_THREAD_CPUTIME_ID.
/// </summary>
/// <remarks>
/// macOS reads Mach thread_info(THREAD_BASIC_INFO): under Rosetta 2 the host's
/// CLOCK_THREAD_CPUTIME_ID charges a translated thread only a few percent of the
/// CPU it used (measured 2026-12-16: 7.2 ms for a 300 ms spin, where thread_info
/// reported 305 ms user), and macOS has no RUSAGE_THREAD. Linux reads
/// getrusage(RUSAGE_THREAD), Windows GetThreadTimes.
/// </remarks>
internal static unsafe class HostThreadTimes
{
    private const int MachThreadBasicInfo = 3;      // THREAD_BASIC_INFO
    private const int MachThreadBasicInfoCount = 10; // sizeof(thread_basic_info) / sizeof(natural_t)
    private const int LinuxRusageThread = 1;
    private const int HostRusageSize = 144;

    /// <summary>User and system CPU time of the calling thread in microseconds.</summary>
    public static bool TryRead(out long userMicroseconds, out long systemMicroseconds)
    {
        userMicroseconds = 0;
        systemMicroseconds = 0;
        try
        {
            if (OperatingSystem.IsMacOS())
            {
                var info = stackalloc int[MachThreadBasicInfoCount];
                var count = (uint)MachThreadBasicInfoCount;
                // pthread_mach_thread_np returns the thread's port without taking a reference.
                if (thread_info(pthread_mach_thread_np(pthread_self()), MachThreadBasicInfo, info, &count) != 0)
                {
                    return false;
                }

                // user_time { seconds, microseconds }, system_time { seconds, microseconds }
                userMicroseconds = info[0] * 1_000_000L + info[1];
                systemMicroseconds = info[2] * 1_000_000L + info[3];
                return true;
            }

            if (OperatingSystem.IsWindows())
            {
                if (!GetThreadTimes(GetCurrentThread(), out _, out _, out var kernel, out var user))
                {
                    return false;
                }

                userMicroseconds = user / 10;
                systemMicroseconds = kernel / 10;
                return true;
            }

            var usage = stackalloc byte[HostRusageSize];
            if (getrusage(LinuxRusageThread, usage) != 0)
            {
                return false;
            }

            // struct rusage: ru_utime then ru_stime, each { long tv_sec, long tv_usec }.
            var fields = (long*)usage;
            userMicroseconds = fields[0] * 1_000_000L + fields[1];
            systemMicroseconds = fields[2] * 1_000_000L + fields[3];
            return true;
        }
        catch (DllNotFoundException)
        {
            return false;
        }
        catch (EntryPointNotFoundException)
        {
            return false;
        }
    }

    [DllImport("libc")]
    private static extern nint pthread_self();

    [DllImport("libc")]
    private static extern uint pthread_mach_thread_np(nint thread);

    [DllImport("libc")]
    private static extern int thread_info(uint thread, int flavor, int* info, uint* count);

    [DllImport("libc")]
    private static extern int getrusage(int who, byte* usage);

    [DllImport("kernel32.dll")]
    private static extern nint GetCurrentThread();

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetThreadTimes(nint thread, out long creation, out long exit, out long kernel, out long user);
}
