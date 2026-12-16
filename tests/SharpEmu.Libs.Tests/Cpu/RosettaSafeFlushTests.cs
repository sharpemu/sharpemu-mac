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
        var before = RosettaSafeFlush.FlushedThreads;
        GC.Collect(0, GCCollectionMode.Forced, blocking: true);
        Assert.True(RosettaSafeFlush.FlushedThreads > before, "a GC suspension did not go through the stub");
        Assert.Same(status, RosettaSafeFlush.Install()); // once per process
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

    // The regression test. Without the stub this stress froze 1 run in a few under Rosetta (see the measurement in
    // the commit that added it); with it, collections back to back while threads allocate, JIT, start and end,
    // sit in system calls, run process-wide barriers and start children must all finish.
    [Fact]
    public async Task CollectionsUnderLoadFinishInAChildProcessUnderAWatchdog()
    {
        if (!OperatingSystem.IsMacOS()) return;
        var seconds = Translated ? 20 : 5;
        var result = await RunStress(seconds, new Dictionary<string, string?> { [RosettaSafeFlush.DisableVariable] = null },
            "--spawn");

        Assert.True(result.Completed,
            $"the stress child froze and was killed {StressGrace.TotalSeconds:0} s past its {seconds} s run:\n{result.Output}");
        Assert.True(result.ExitCode == 0, result.Output);
        Assert.Contains("STRESS_OK", result.Output, StringComparison.Ordinal);
        Assert.Contains(Translated ? "bound=yes" : "bound=no", result.Output, StringComparison.Ordinal);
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
