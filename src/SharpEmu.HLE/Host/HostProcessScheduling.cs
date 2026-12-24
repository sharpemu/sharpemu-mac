// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime;
using System.Runtime.InteropServices;

namespace SharpEmu.HLE.Host;

/// <summary>
/// Makes macOS honour the scheduling classes this process gives its threads.
/// </summary>
/// <remarks>
/// XNU runs user-interactive and user-initiated threads of a process without an application role at the default priority
/// (31), and still answers that they have their class. Only the process that owns the window gets a role by itself. The
/// process that runs the guest has none, so all its threads shared the processor evenly with every build or browser: beside
/// twelve busy programs a thread got a quarter of a core, and a whole one with the role.
/// The threads .NET and Rosetta make themselves have no class. Every other thread waits for the one that delivers page
/// faults and, in the process that draws, for the collector's, so those go up with the rest. (The process that runs the
/// guest has no collector threads on macOS: there the thread whose allocation starts a collection does it.) Jobs a raised thread waits
/// for run on <see cref="HostWorkScheduler"/> instead of the thread pool.
/// The role is the one of an application whose window is not in front, and stays the same when the window loses the focus:
/// a game keeps running at the pace of any other open application then. AppKit replaces it: in a process without a window
/// one question to NSScreen is enough to end up as an application without an interface, whose classes macOS ignores
/// again. So the process that runs the guest leaves AppKit alone.
/// SHARPEMU_APPLICATION_ROLE=0 leaves all of it as macOS starts it.
/// </remarks>
public static unsafe partial class HostProcessScheduling
{
    /// <summary>What a thread without a class, or one whose class macOS ignores, runs at.</summary>
    public const int DefaultBasePriority = 31;

    private const int UserInteractiveBasePriority = 46;
    private const int TaskCategoryPolicy = 1;
    private const int TaskUnspecified = 0;
    private const int TaskNonUiApplication = 6;

    // "May render an interface, focal or not": the classes count, without the lead of the application in front.
    private const int TaskDefaultApplication = 7;
    private const uint ThreadPrecedencePolicy = 3;
    private const uint ThreadExtendedInfoFlavor = 5;
    private const int ThreadNameBytes = 64;

    private static readonly HashSet<string> _serviceThreads = new(StringComparer.Ordinal)
    {
        ".NET Server GC", ".NET BGC", "com.apple.rosetta.exceptionserver",
    };

    private static int _configured;

    /// <summary>Whether <paramref name="value"/> (SHARPEMU_APPLICATION_ROLE) leaves this on.</summary>
    internal static bool IsEnabled(string? value) => value?.Trim() != "0";

    /// <summary>
    /// Call once as a process that runs or draws a game starts. It reports what a user-initiated thread really gets, since
    /// asking for its class cannot tell.
    /// </summary>
    public static void Configure(string process)
    {
        if (!OperatingSystem.IsMacOS() || Interlocked.Exchange(ref _configured, 1) != 0 ||
            !IsEnabled(Environment.GetEnvironmentVariable("SHARPEMU_APPLICATION_ROLE")))
        {
            return;
        }

        var result = EnsureApplicationRole();
        var priority = MeasureBasePriority(HostThreadQos.UserInitiated);
        Console.Error.WriteLine(Report(process, result, priority));
        RaiseServiceThreads();
        // The background collector starts its threads at its first collection, so after each full one again.
        if (GCSettings.IsServerGC || GCSettings.LatencyMode != GCLatencyMode.Batch)
        {
            _ = new AfterFullCollection();
        }
    }

    /// <summary>The log line for a role request's <paramref name="result"/> and the probe's <paramref name="priority"/>.</summary>
    internal static string Report(string process, int result, int priority) => priority switch
    {
        < 0 => $"[SCHED][WARN] {process} process: the priority of its threads could not be measured (role result {result}).",
        <= DefaultBasePriority =>
            $"[SCHED][WARN] macOS ignores the scheduling classes of the {process} process (role result {result}, priority {priority}): " +
            "other busy programs slow the game down more.",
        _ => $"[SCHED][INFO] {process} process: user-initiated threads run at priority {priority}.",
    };

    /// <summary>
    /// Takes the application role unless the process has one that makes the classes count. Returns the kernel's result, 0
    /// for success.
    /// </summary>
    internal static int EnsureApplicationRole()
    {
        var role = TaskUnspecified;
        uint count = 1;
        var isDefault = 0;
        var result = task_policy_get(CurrentTask, TaskCategoryPolicy, &role, &count, &isDefault);
        if (result != 0 || !IgnoresClasses(role))
        {
            return result;
        }

        role = TaskDefaultApplication;
        return task_policy_set(CurrentTask, TaskCategoryPolicy, &role, 1);
    }

    /// <summary>Whether macOS runs every thread of a process in <paramref name="role"/> at the default priority, whatever
    /// class it has. Only the system can give the second of the two.</summary>
    internal static bool IgnoresClasses(int role) => role is TaskUnspecified or TaskNonUiApplication;

    /// <summary>The base priority a new thread of <paramref name="qos"/> runs at, -1 when it cannot be told.</summary>
    internal static int MeasureBasePriority(HostThreadQos qos)
    {
        var priority = -1;
        var probe = HostQosThread.TryStart("SharpEmu class probe", qos, 512 * 1024, () => priority = CurrentBasePriority(), out _);
        return probe is not null && probe.Join(5_000) ? Volatile.Read(ref priority) : -1;
    }

    /// <summary>The calling thread's base priority as the scheduler has it, -1 when it cannot be told.</summary>
    internal static int CurrentBasePriority() =>
        OperatingSystem.IsMacOS() ? BasePriority(pthread_mach_thread_np(pthread_self()), out _) : -1;

    /// <summary>Raises the service threads of the runtime and of Rosetta. Returns how many it raised.</summary>
    internal static int RaiseServiceThreads() => RaiseThreads(_serviceThreads);

    internal static int RaiseThreads(IReadOnlySet<string> names)
    {
        uint* threads;
        uint count;
        if (task_threads(CurrentTask, &threads, &count) != 0)
        {
            return 0;
        }

        var raised = 0;
        for (var index = 0u; index < count; index++)
        {
            var priority = BasePriority(threads[index], out var name);
            if (priority is >= 0 and < UserInteractiveBasePriority && names.Contains(name))
            {
                // Relative to the process's default priority.
                var importance = UserInteractiveBasePriority - DefaultBasePriority;
                raised += thread_policy_set(threads[index], ThreadPrecedencePolicy, &importance, 1) == 0 ? 1 : 0;
            }

            _ = mach_port_deallocate(CurrentTask, threads[index]);
        }

        _ = vm_deallocate(CurrentTask, (nuint)threads, count * sizeof(uint));
        return raised;
    }

    private static int BasePriority(uint thread, out string name)
    {
        ThreadExtendedInfo info;
        var count = (uint)(sizeof(ThreadExtendedInfo) / sizeof(int));
        if (thread_info(thread, ThreadExtendedInfoFlavor, &info, &count) != 0)
        {
            name = string.Empty;
            return -1;
        }

        name = Marshal.PtrToStringUTF8((nint)info.Name) ?? string.Empty;
        return info.Priority;
    }

    private static uint CurrentTask { get; } = OperatingSystem.IsMacOS() ? mach_task_self() : 0;

    // Its finalizer runs after a collection that reached the generation it lives in, and keeps itself alive.
    private sealed class AfterFullCollection
    {
        ~AfterFullCollection()
        {
            if (Environment.HasShutdownStarted)
            {
                return;
            }

            RaiseServiceThreads();
            GC.ReRegisterForFinalize(this);
        }
    }

    // thread_extended_info, from <mach/thread_info.h>.
    [StructLayout(LayoutKind.Sequential)]
    private struct ThreadExtendedInfo
    {
        public ulong UserTime;
        public ulong SystemTime;
        public int CpuUsage;
        public int Policy;
        public int RunState;
        public int Flags;
        public int SleepTime;
        public int CurrentPriority;
        public int Priority;
        public int MaximumPriority;
        public fixed byte Name[ThreadNameBytes];
    }

    [LibraryImport("libSystem.B.dylib")]
    private static partial uint mach_task_self();

    [LibraryImport("libSystem.B.dylib")]
    private static partial int task_policy_get(uint task, uint flavor, int* info, uint* count, int* getDefault);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int task_policy_set(uint task, uint flavor, int* info, uint count);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int task_threads(uint task, uint** threads, uint* count);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int thread_info(uint thread, uint flavor, ThreadExtendedInfo* info, uint* count);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int thread_policy_set(uint thread, uint flavor, int* info, uint count);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int mach_port_deallocate(uint task, uint name);

    [LibraryImport("libSystem.B.dylib")]
    private static partial int vm_deallocate(uint task, nuint address, nuint size);

    [LibraryImport("libSystem.B.dylib")]
    private static partial nint pthread_self();

    [LibraryImport("libSystem.B.dylib")]
    private static partial uint pthread_mach_thread_np(nint thread);
}
