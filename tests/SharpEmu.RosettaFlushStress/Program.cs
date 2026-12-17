// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// GC stress for the Rosetta FlushProcessWriteBuffers freeze (RosettaSafeFlush). Run it as an x86-64 process:
//
//   DOTNET_ROOT=$HOME/.dotnet-x64 $HOME/.dotnet-x64/dotnet SharpEmu.RosettaFlushStress.dll [seconds] [--spawn] [--fork]
//
// It installs RosettaSafeFlush as the emulator does (SHARPEMU_ROSETTA_SAFE_FLUSH=0 keeps the runtime's own
// barrier), then for the given time (default 20 s) collects back to back while other threads allocate, JIT and
// drop dynamic methods, start and end threads, sit in system calls and run process-wide barriers; with --spawn
// it also starts /usr/bin/true children with posix_spawn (HostChildProcess), with --fork with Process.Start, which
// forks on macOS (the fork guard's case: SHARPEMU_ROSETTA_FORK_GUARD=0 shows the freeze). It prints one progress
// line a second and STRESS_OK at the end. A run that freezes prints nothing more and never exits: whoever started
// it must kill it at a deadline.

using System.Reflection.Emit;
using System.Runtime.InteropServices;
using SharpEmu.GpuRemote;

var seconds = args.Length > 0 && int.TryParse(args[0], out var requested) ? requested : 20;
var spawn = args.Contains("--spawn");
var fork = args.Contains("--fork");
var status = RosettaSafeFlush.Install();
Console.WriteLine($"status: {status}");
Console.WriteLine($"bound: {(RosettaSafeFlush.IsBound ? "yes" : "no")}");

using var stop = new CancellationTokenSource();
var token = stop.Token;
long collections = 0, methods = 0, threadsStarted = 0, barriers = 0, children = 0, forks = 0;
var workers = new List<Thread>();

void Run(string name, Action body)
{
    var thread = new Thread(() =>
    {
        while (!token.IsCancellationRequested) body();
    })
    { IsBackground = true, Name = name };
    workers.Add(thread);
    thread.Start();
}

// Back-to-back blocking collections: every one suspends the runtime and flushes.
for (var i = 0; i < 2; i++)
{
    var generation = i == 0 ? 0 : 2;
    Run("collector", () =>
    {
        GC.Collect(generation, GCCollectionMode.Forced, blocking: true);
        Interlocked.Increment(ref collections);
    });
}

// Allocation on many threads, some of it kept alive for a while.
for (var i = 0; i < 8; i++)
{
    var keep = new object[256];
    var next = 0;
    Run("allocator", () =>
    {
        keep[next++ & 255] = new byte[64 + (next * 37 & 8191)];
        _ = new string('x', next & 127);
    });
}

// JIT churn: new code written, run and dropped, so Rosetta keeps translating and invalidating.
for (var i = 0; i < 6; i++)
{
    var seed = i;
    Run("jit", () =>
    {
        var method = new DynamicMethod("churn", typeof(long), [typeof(long)]);
        var il = method.GetILGenerator();
        il.Emit(OpCodes.Ldarg_0);
        il.Emit(OpCodes.Ldc_I8, (long)seed++);
        il.Emit(OpCodes.Add);
        il.Emit(OpCodes.Ret);
        _ = ((Func<long, long>)method.CreateDelegate(typeof(Func<long, long>)))(seed);
        Interlocked.Increment(ref methods);
    });
}

// Threads created and ending all the time: the flush's thread list races with them.
Run("thread-churn", () =>
{
    var shortLived = new Thread(() => { _ = new byte[1024]; }) { IsBackground = true };
    shortLived.Start();
    shortLived.Join();
    Interlocked.Increment(ref threadsStarted);
});

// Threads sitting in system calls (preemptive mode) when the flush reaches them.
for (var i = 0; i < 4; i++)
{
    var which = i;
    Run("syscall", () =>
    {
        if ((which & 1) == 0) _ = usleep(200);
        else Thread.Sleep(1);
    });
}

// The PAL's own process-wide barrier, outside any suspension.
Run("barrier", () =>
{
    Interlocked.MemoryBarrierProcessWide();
    Interlocked.Increment(ref barriers);
});

if (spawn)
{
    Run("spawn", () =>
    {
        var result = HostChildProcess.Run(new HostChildProcessStartInfo("/usr/bin/true"), TimeSpan.FromSeconds(60));
        if (!result.Completed || result.ExitCode != 0)
        {
            Console.WriteLine($"STRESS_FAIL child exit={result.ExitCode}");
            Environment.Exit(2);
        }

        Interlocked.Increment(ref children);
    });
}

// Process.Start forks on macOS in .NET 10: two threads, so forks also overlap each other.
if (fork)
{
    for (var i = 0; i < 2; i++)
    {
        Run("fork", () =>
        {
            using var child = System.Diagnostics.Process.Start(
                new System.Diagnostics.ProcessStartInfo("/usr/bin/true") { UseShellExecute = false })!;
            child.WaitForExit();
            if (child.ExitCode != 0)
            {
                Console.WriteLine($"STRESS_FAIL forked child exit={child.ExitCode}");
                Environment.Exit(2);
            }

            Interlocked.Increment(ref forks);
        });
    }
}

var clock = System.Diagnostics.Stopwatch.StartNew();
while (clock.Elapsed < TimeSpan.FromSeconds(seconds))
{
    Thread.Sleep(1000);
    Console.WriteLine($"t={clock.Elapsed.TotalSeconds:0} gcs={Interlocked.Read(ref collections)} " +
        $"jit={Interlocked.Read(ref methods)} threads={Interlocked.Read(ref threadsStarted)} " +
        $"barriers={Interlocked.Read(ref barriers)} children={Interlocked.Read(ref children)} " +
        $"forks={Interlocked.Read(ref forks)} guarded={RosettaSafeFlush.GuardedForks} " +
        $"flushed={RosettaSafeFlush.FlushedThreads}");
}

stop.Cancel();
foreach (var worker in workers) worker.Join();
Console.WriteLine($"STRESS_OK seconds={clock.Elapsed.TotalSeconds:0} gcs={collections} barriers={barriers} " +
    $"children={children} forks={forks} guarded={RosettaSafeFlush.GuardedForks} " +
    $"flushed={RosettaSafeFlush.FlushedThreads} bound={(RosettaSafeFlush.IsBound ? "yes" : "no")} " +
    $"forkguard={(RosettaSafeFlush.IsForkGuarded ? "yes" : "no")}");
return 0;

[DllImport("libc")]
static extern int usleep(uint microseconds);
