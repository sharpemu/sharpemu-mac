// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.HLE.Host;

/// <summary>How the threads a frame waits on are scheduled (<see cref="HostFrameThreads"/>).</summary>
public enum FrameThreadPolicy
{
    /// <summary>At the QoS class they were created with (user-interactive).</summary>
    Qos,

    /// <summary>Darwin's time-constraint policy: ahead of every timeshare thread, and on a performance core.</summary>
    RealTime,

    /// <summary>
    /// Timeshare at the priority user-interactive threads get. A thread that has left its QoS class cannot return to
    /// it, so this is what an in-run comparison measures <see cref="RealTime"/> against.
    /// </summary>
    Timeshare,
}

/// <summary>
/// The threads every frame waits on (the GPU worker and the program resolver) and their scheduling
/// policy, SHARPEMU_FRAME_THREAD_POLICY=realtime|qos|timeshare (realtime when unset).
/// </summary>
/// <remarks>
/// A title's job threads share the performance cores with them, and QoS alone does not keep them there: in Demon's Souls
/// the worker spent up to a fifth of its CPU time on efficiency cores, at well under half the instructions per cycle.
/// Under the time-constraint policy it spends none there: 1.3 ms a frame on a quiet M4, far more beside other work.
/// </remarks>
public static unsafe partial class HostFrameThreads
{
    private const int StandardPolicy = 1;
    private const int TimeConstraintPolicy = 2;
    private const int PrecedencePolicy = 3;
    private const uint TimeConstraintCount = 4;
    private const uint PrecedenceCount = 1;

    // User-interactive's base priority (47) over the default thread's (31).
    private const int UserInteractiveImportance = 16;

    // The computation is what a thread may use before it gives way to other real-time threads (audio); the constraint is
    // how late it may start.
    private const long ComputationNanoseconds = 10_000_000;
    private const long ConstraintNanoseconds = 20_000_000;

    private static readonly object Gate = new();
    private static readonly List<(string Name, uint Port)> Threads = [];

    static HostFrameThreads()
    {
        LiveSwitches.FrameThreadPolicy.Subscribe(static value => ApplyToAll((FrameThreadPolicy)value));
    }

    /// <summary>Ends the calling thread's membership.</summary>
    public readonly struct Membership : IDisposable
    {
        private readonly uint _port;

        internal Membership(uint port) => _port = port;

        public void Dispose()
        {
            if (_port == 0)
            {
                return;
            }

            var port = _port;
            lock (Gate)
            {
                Threads.RemoveAll(entry => entry.Port == port);
            }
        }
    }

    /// <summary>
    /// Makes the calling thread one of the frame's threads until the result is disposed, which must happen on it before it
    /// ends. Applies the policy in force. Does nothing off macOS.
    /// </summary>
    public static Membership Enter(string name)
    {
        if (!OperatingSystem.IsMacOS())
        {
            return default;
        }

        var port = pthread_mach_thread_np(pthread_self());
        lock (Gate)
        {
            Threads.Add((name, port));
            var policy = (FrameThreadPolicy)LiveSwitches.FrameThreadPolicy.Value;
            if (policy != FrameThreadPolicy.Qos)
            {
                Apply(name, port, policy);
            }
        }

        return new Membership(port);
    }

    private static void ApplyToAll(FrameThreadPolicy policy)
    {
        lock (Gate)
        {
            foreach (var (name, port) in Threads)
            {
                Apply(name, port, policy);
            }
        }
    }

    private static void Apply(string name, uint port, FrameThreadPolicy policy)
    {
        int result;
        switch (policy)
        {
            case FrameThreadPolicy.RealTime:
                var constraint = stackalloc uint[(int)TimeConstraintCount];
                constraint[0] = 0; // no period
                constraint[1] = ToMachTicks(ComputationNanoseconds);
                constraint[2] = ToMachTicks(ConstraintNanoseconds);
                constraint[3] = 1; // preemptible
                result = thread_policy_set(port, TimeConstraintPolicy, constraint, TimeConstraintCount);
                break;
            case FrameThreadPolicy.Timeshare:
                var importance = UserInteractiveImportance;
                result = thread_policy_set(port, StandardPolicy, null, 0);
                if (result == 0)
                {
                    result = thread_policy_set(port, PrecedencePolicy, (uint*)&importance, PrecedenceCount);
                }

                break;
            default:
                Console.Error.WriteLine($"[SCHED][WARN] thread=\"{name}\" cannot return to its QoS class; it keeps its policy.");
                return;
        }

        Console.Error.WriteLine(result == 0
            ? $"[SCHED][INFO] frame thread=\"{name}\" policy={policy}"
            : $"[SCHED][WARN] frame thread=\"{name}\" policy={policy} refused: kern_return={result}");
    }

    /// <summary>For tests: whether the calling thread is under the time-constraint policy.</summary>
    internal static bool IsCurrentThreadRealTime()
    {
        var policy = stackalloc uint[(int)TimeConstraintCount];
        var count = TimeConstraintCount;
        var isDefault = 0;
        return thread_policy_get(pthread_mach_thread_np(pthread_self()), TimeConstraintPolicy, policy, &count, &isDefault) == 0 &&
            isDefault == 0;
    }

    private static uint ToMachTicks(long nanoseconds)
    {
        uint numerator, denominator;
        var timebase = stackalloc uint[2];
        _ = mach_timebase_info(timebase);
        (numerator, denominator) = (timebase[0], timebase[1]);
        return checked((uint)(nanoseconds * denominator / numerator));
    }

    [LibraryImport("libSystem.B.dylib")]
    private static partial nint pthread_self();

    [LibraryImport("libSystem.B.dylib")]
    private static partial uint pthread_mach_thread_np(nint thread);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int mach_timebase_info(uint* info);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int thread_policy_set(uint thread, int flavor, uint* policy, uint count);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int thread_policy_get(uint thread, int flavor, uint* policy, uint* count, int* getDefault);
}
