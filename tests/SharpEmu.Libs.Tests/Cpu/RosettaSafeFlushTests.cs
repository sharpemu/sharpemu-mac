// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.GpuRemote;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

// RosettaSafeFlush, the fix for the x86-64 freeze under Rosetta: a GC's FlushProcessWriteBuffers stalls in
// thread_get_state and every managed thread waits for it. In the cases below that only mean something in a
// translated process, an arm64 run checks that nothing is bound instead. The stress runs in its own process
// (SharpEmu.RosettaFlushStress) with a deadline: a freeze kills that child and fails the test, never the run.
public sealed class RosettaSafeFlushTests
{
    private static readonly TimeSpan StressGrace = TimeSpan.FromSeconds(90);

    private static bool Translated =>
        RuntimeInformation.ProcessArchitecture == Architecture.X64 && RosettaSafeFlush.ProcessIsTranslated;

    private static bool Disabled => Environment.GetEnvironmentVariable(RosettaSafeFlush.DisableVariable) == "0";

    // The test assembly's module initializer installed it; a GC in this test host goes through the stub.
    [Fact]
    public void ThisTestHostRunsWithTheStubBoundAndCollectionsGoThroughIt()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var status = RosettaSafeFlush.Install();
        Assert.Equal(status, RosettaSafeFlush.Status);
        if (!Translated || Disabled)
        {
            Assert.False(RosettaSafeFlush.IsBound, status);
            Assert.DoesNotContain("NOT BOUND", status, StringComparison.Ordinal);
            return;
        }

        Assert.True(RosettaSafeFlush.IsBound, status);
        Assert.Contains("stub, bound", status, StringComparison.Ordinal);
        // libcoreclr's import slot points into that page: it must not stay writable (the kernel's protection).
        Assert.Contains("stub page r-x", status, StringComparison.Ordinal);
        var before = RosettaSafeFlush.FlushedThreads;
        GC.Collect(0, GCCollectionMode.Forced, blocking: true);
        Assert.True(RosettaSafeFlush.FlushedThreads > before, "a GC suspension did not go through the stub");
        Assert.Same(status, RosettaSafeFlush.Install()); // once per process
    }

    // The fork guard: Process.Start forks on macOS, and every fork must wait for the stub's lock (pthread_atfork),
    // so no suspension overlaps it. Deterministic, unlike the stress below.
    [Fact]
    public void AForkInThisTestHostGoesThroughTheForkGuard()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var status = RosettaSafeFlush.Install();
        var guarded = Translated && !Disabled && Environment.GetEnvironmentVariable(RosettaSafeFlush.ForkGuardVariable) != "0";
        Assert.Equal(guarded, RosettaSafeFlush.IsForkGuarded);
        if (guarded) Assert.Contains("fork guard on", status, StringComparison.Ordinal);

        var before = RosettaSafeFlush.GuardedForks;
        using (var child = System.Diagnostics.Process.Start(
            new System.Diagnostics.ProcessStartInfo("/usr/bin/true") { UseShellExecute = false })!)
        {
            Assert.True(child.WaitForExit(TimeSpan.FromSeconds(60)), "/usr/bin/true did not exit");
            Assert.Equal(0, child.ExitCode);
        }

        if (guarded)
        {
            Assert.True(RosettaSafeFlush.GuardedForks > before, "Process.Start forked without the guard's prepare handler");
            // The lock is free again after the fork: a flush still goes through the stub.
            var flushed = RosettaSafeFlush.FlushedThreads;
            Interlocked.MemoryBarrierProcessWide();
            Assert.True(RosettaSafeFlush.FlushedThreads > flushed, "the stub's lock stayed taken after a fork");
        }
        else
        {
            Assert.Equal(before, RosettaSafeFlush.GuardedForks);
        }
    }

    [Fact]
    public async Task TheStubIsOffWithTheSwitchAndOnByDefault()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var off = await RunStress(0, new Dictionary<string, string?> { [RosettaSafeFlush.DisableVariable] = "0" });
        Assert.True(off.Completed, off.Output);
        Assert.Contains("bound: no", off.Output, StringComparison.Ordinal);
        // The switch is checked first, so it is named on either architecture.
        Assert.Contains($"{RosettaSafeFlush.DisableVariable}=0", off.Output, StringComparison.Ordinal);

        var on = await RunStress(0, new Dictionary<string, string?> { [RosettaSafeFlush.DisableVariable] = null });
        Assert.True(on.Completed, on.Output);
        Assert.Contains(Translated ? "bound: yes" : "bound: no", on.Output, StringComparison.Ordinal);
        if (!Translated) Assert.Contains("not under Rosetta", on.Output, StringComparison.Ordinal);
    }

    // A standalone GC (DOTNET_GCName) has its own FlushProcessWriteBuffers and its own import slot: "bound" must
    // mean that slot was rebound too, not only libcoreclr's.
    [Fact]
    public async Task AStandaloneGcIsReboundToo()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var gc = Path.Combine(RuntimeEnvironment.GetRuntimeDirectory(), "libclrgc.dylib");
        if (!File.Exists(gc)) return; // the runtime ships it; nothing to check without it
        var result = await RunStress(0, new Dictionary<string, string?>
        {
            [RosettaSafeFlush.DisableVariable] = null,
            ["DOTNET_GCName"] = "libclrgc.dylib",
        });
        Assert.True(result.Completed, result.Output);
        Assert.Contains("STRESS_OK", result.Output, StringComparison.Ordinal);
        if (Translated)
        {
            Assert.Contains("bound: yes", result.Output, StringComparison.Ordinal);
            Assert.Contains("libclrgc.dylib import slot", result.Output, StringComparison.Ordinal);
        }
    }

    // The regression tests, two stress children at once under one watchdog each. Without the stub the first froze
    // 1 run in a few under Rosetta; without the fork guard the second (the same load plus two threads forking
    // through Process.Start) froze within seconds (see the measurements in the commits that added them). With both,
    // collections back to back while threads allocate, JIT, start and end, sit in system calls, run process-wide
    // barriers, and spawn or fork children must all finish. Nothing here depends on throughput: a run passes when
    // it finishes, and the fork run only has to have forked at all, every fork through the guard.
    [Fact]
    public async Task CollectionsUnderLoadFinishInAChildProcessUnderAWatchdog()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var seconds = Translated ? 20 : 5;
        // SHARPEMU_ROSETTA_FORK_GUARD passes through: with =0 this test shows the fork freeze (and fails).
        var environment = new Dictionary<string, string?> { [RosettaSafeFlush.DisableVariable] = null };
        var spawnRun = RunStress(seconds, environment, "--spawn");
        var forkRun = RunStress(seconds, environment, "--fork");
        foreach (var (mode, result) in new[] { ("--spawn", await spawnRun), ("--fork", await forkRun) })
        {
            Assert.True(result.Completed,
                $"the {mode} stress child froze and was killed {StressGrace.TotalSeconds:0} s past its {seconds} s run:\n{result.Output}");
            Assert.True(result.ExitCode == 0, result.Output);
            Assert.Contains("STRESS_OK", result.Output, StringComparison.Ordinal);
            Assert.Contains(Translated ? "bound=yes" : "bound=no", result.Output, StringComparison.Ordinal);
        }

        // posix_spawn runs no atfork handlers: the spawn run's children never waited for the guard.
        var spawn = (await spawnRun).Output;
        Assert.True(Counter(spawn, "children") > 0, $"the --spawn stress never spawned:\n{spawn}");
        Assert.Equal(0, Counter(spawn, "guarded"));

        var fork = (await forkRun).Output;
        var forks = Counter(fork, "forks");
        Assert.True(forks > 0, $"the --fork stress never forked:\n{fork}");
        if (Translated)
        {
            Assert.Contains("forkguard=yes", fork, StringComparison.Ordinal);
            Assert.True(Counter(fork, "guarded") >= forks, $"a fork bypassed the guard:\n{fork}");
        }
    }

    private static long Counter(string output, string name)
    {
        var line = output.Split('\n').Last(line => line.StartsWith("STRESS_OK", StringComparison.Ordinal));
        var field = line.Split(' ').Single(field => field.StartsWith(name + "=", StringComparison.Ordinal));
        return long.Parse(field.AsSpan(name.Length + 1), System.Globalization.CultureInfo.InvariantCulture);
    }

    private static Task<HostChildProcessResult> RunStress(int seconds, IReadOnlyDictionary<string, string?> environment,
        params string[] options)
    {
        var stress = Path.Combine(AppContext.BaseDirectory, "SharpEmu.RosettaFlushStress.dll");
        Assert.True(File.Exists(stress), $"{stress} is built with this project");
        return HostChildProcess.RunAsync(
            new HostChildProcessStartInfo(ResolveDotnetHost(), [stress, seconds.ToString(System.Globalization.CultureInfo.InvariantCulture), .. options])
            {
                EnvironmentChanges = environment,
                CaptureOutput = true,
            },
            TimeSpan.FromSeconds(seconds) + StressGrace,
            DescribeFrozenChild);
    }

    // Taken before the kill: a frozen child shows CPU time far below its elapsed time, or one core spinning in Rosetta.
    private static async Task<string> DescribeFrozenChild(int pid)
    {
        try
        {
            var ps = await HostChildProcess.RunAsync(
                new HostChildProcessStartInfo("/bin/ps", ["-o", "pid=,stat=,time=,etime=,command=", "-p", pid.ToString(System.Globalization.CultureInfo.InvariantCulture)])
                {
                    CaptureOutput = true,
                },
                TimeSpan.FromSeconds(30));
            return "\nfrozen child (pid stat cputime elapsed command): " + ps.Output.Trim();
        }
        catch (Exception exception)
        {
            return $"\n(frozen child not described: {exception.Message})";
        }
    }

    private static string ResolveDotnetHost()
    {
        var configured = Environment.GetEnvironmentVariable("DOTNET_HOST_PATH");
        if (!string.IsNullOrWhiteSpace(configured)) return configured;
        var processPath = Environment.ProcessPath;
        return processPath is not null && Path.GetFileNameWithoutExtension(processPath) == "dotnet" ? processPath : "dotnet";
    }
}
