// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Names a compile that runs long while it runs: every 30 s a dedicated thread prints each compile registered with
/// <see cref="Begin"/> that has run 30 s or more. A dedicated thread, not a timer: one title's loading starved the thread
/// pool, so timer callbacks for the compile the stream waited on never ran.
/// </summary>
internal static class MetalCompileWatch
{
    private static readonly ConcurrentDictionary<long, (string What, long Started)> Running = new();
    private static long _next;
    private static int _started;

    public static Scope Begin(string what)
    {
        if (Interlocked.Exchange(ref _started, 1) == 0)
        {
            new Thread(Run) { IsBackground = true, Name = "SharpEmu Metal compile watch" }.Start();
        }

        var id = Interlocked.Increment(ref _next);
        Running[id] = (what, Stopwatch.GetTimestamp());
        return new Scope(id);
    }

    private static void Run()
    {
        while (true)
        {
            Thread.Sleep(30000);
            foreach (var (_, entry) in Running)
            {
                var ms = Stopwatch.GetElapsedTime(entry.Started).TotalMilliseconds;
                if (ms >= 30000)
                {
                    Console.Error.WriteLine($"[METAL-V2][COMPILING] {entry.What}: {ms:F0} ms so far");
                }
            }
        }
    }

    public readonly struct Scope(long id) : IDisposable
    {
        public void Dispose() => Running.TryRemove(id, out _);
    }
}
