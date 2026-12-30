// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.GpuCommands;

namespace SharpEmu.FrameReplay;

/// <summary>What this process's threads have done so far, by thread name: CPU milliseconds and instructions.</summary>
internal sealed unsafe class ThreadTimes
{
    private const int ListThreads = 28;
    private const int ThreadInfo = 15;
    private const int ThreadCounts = 34;
    private const int InfoBytes = 112;
    private const int NameAt = 48;
    private const int CountsHead = 8;
    private const int CountsLevelBytes = 40;
    private const int MostLevels = 4;

    private readonly Dictionary<string, (double Milliseconds, double Instructions)> _byName = new(StringComparer.Ordinal);

    public static ThreadTimes Read()
    {
        var times = new ThreadTimes();
        var ids = stackalloc ulong[1024];
        var pid = Environment.ProcessId;
        var count = proc_pidinfo(pid, ListThreads, 0, ids, 1024 * sizeof(ulong)) / sizeof(ulong);
        var info = stackalloc byte[InfoBytes];
        var counts = stackalloc byte[CountsHead + (CountsLevelBytes * MostLevels)];
        for (var index = 0; index < count; index++)
        {
            if (proc_pidinfo(pid, ThreadInfo, ids[index], info, InfoBytes) < InfoBytes)
            {
                continue;
            }

            var name = Marshal.PtrToStringUTF8((nint)(info + NameAt)) ?? "";
            double instructions = 0;
            if (proc_pidinfo(pid, ThreadCounts, ids[index], counts, CountsHead + (CountsLevelBytes * MostLevels)) >= CountsHead)
            {
                for (var level = 0; level < Math.Min(MostLevels, (int)*(ushort*)counts); level++)
                {
                    instructions += *(ulong*)(counts + CountsHead + (level * CountsLevelBytes));
                }
            }

            var was = times._byName.GetValueOrDefault(name);
            times._byName[name] = (was.Milliseconds + ((*(ulong*)info + *(ulong*)(info + 8)) / 1e6), was.Instructions + instructions);
        }

        return times;
    }

    /// <summary>What was done since <paramref name="before"/>, the busiest first. A thread that ended meanwhile is not in it.</summary>
    public IReadOnlyList<(string Name, double Milliseconds, double Instructions)> Since(ThreadTimes before) =>
        [.. _byName.Select(entry =>
        {
            var was = before._byName.GetValueOrDefault(entry.Key);
            return (entry.Key, Math.Max(0, entry.Value.Milliseconds - was.Milliseconds), Math.Max(0, entry.Value.Instructions - was.Instructions));
        }).OrderByDescending(static entry => entry.Item2)];

    public static (double Milliseconds, double Instructions) Sum(IEnumerable<(string Name, double Milliseconds, double Instructions)> times, string part)
    {
        var matching = times.Where(entry => entry.Name.Contains(part, StringComparison.Ordinal)).ToArray();
        return (matching.Sum(static entry => entry.Milliseconds), matching.Sum(static entry => entry.Instructions));
    }

    // A thread's name is cut by the system after 63 bytes: none of these is that long.
    public const string Worker = "GPU worker";
    public const string Resolver = "program resolve";
    public const string CommandStream = DeferredCommandThread.ThreadName;

    [DllImport("libSystem.dylib")]
    private static extern int proc_pidinfo(int pid, int flavor, ulong argument, void* buffer, int bytes);
}
