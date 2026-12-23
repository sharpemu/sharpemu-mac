// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using SharpEmu.HLE.Host.Sandbox;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Libs.Tests.HLE;

/// <summary>Needs macOS, the built CLI (osx-x64, under Rosetta) and GPU host (osx-arm64), and an unsandboxed test host.</summary>
public sealed class SeatbeltProbeFactAttribute : FactAttribute
{
    public SeatbeltProbeFactAttribute()
    {
        if (!OperatingSystem.IsMacOS())
        {
            Skip = "The Seatbelt sandbox exists only on macOS.";
        }
        else if (SeatbeltNative.IsCurrentProcessSandboxed())
        {
            Skip = "The test host already runs under a Seatbelt profile (a sandboxed harness): its denials could not be told apart from the probe's.";
        }
        else if (SeatbeltProbes.Cli is null || SeatbeltProbes.GpuHost is null)
        {
            Skip = $"The osx-x64 CLI or the osx-arm64 GPU host is not built next to {AppContext.BaseDirectory}.";
        }
    }
}

internal static class SeatbeltProbes
{
    public static string? Cli { get; } = Find(Path.Combine("osx-x64", "SharpEmu"));

    public static string? GpuHost { get; } = Find(Path.Combine("osx-arm64", "SharpEmu.GpuHost"));

    private static string? Find(string relative) =>
        new[] { Path.Combine(AppContext.BaseDirectory, relative), Path.Combine(AppContext.BaseDirectory, "..", relative) }
            .Select(Path.GetFullPath).FirstOrDefault(File.Exists);
}

/// <summary>
/// The synthetic proof of the macOS game sandbox: the real CLI and GPU host apply their profiles to themselves
/// (<c>--sandbox-probe</c>) and report what they could and could not do. Each denial is checked against a control: this
/// unsandboxed test process can do the same thing, so the refusal comes from the profile.
/// </summary>
public sealed class SeatbeltSandboxProbeTests : IDisposable
{
    private readonly ITestOutputHelper _log;
    private readonly string _root;
    private readonly string _data;
    private readonly string _game;
    private readonly string _outside;
    private readonly string _secret;
    private readonly TcpListener _listener;

    public SeatbeltSandboxProbeTests(ITestOutputHelper log)
    {
        _log = log;
        var root = Path.Combine(Path.GetTempPath(), $"sharpemu-seatbelt-probe-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        _root = SandboxPlan.NormalizeRealPath(root);
        _data = Path.Combine(_root, "data");
        _game = Path.Combine(_root, "games", "PPSA77777");
        _outside = Path.Combine(_root, "outside");
        Directory.CreateDirectory(Path.Combine(_game, "sce_sys"));
        Directory.CreateDirectory(_data);
        Directory.CreateDirectory(_outside);
        File.WriteAllText(Path.Combine(_game, "sce_sys", "param.json"), "{\"titleId\":\"PPSA77777\"}");
        File.WriteAllText(Path.Combine(_game, "eboot.bin"), "x");
        _secret = Path.Combine(_outside, "secret.txt");
        File.WriteAllText(_secret, "secret");
        _listener = new TcpListener(IPAddress.Loopback, 0);
        _listener.Start();
    }

    private int Port => ((IPEndPoint)_listener.LocalEndpoint).Port;

    public void Dispose()
    {
        _listener.Stop();
        Directory.Delete(_root, recursive: true);
    }

    [SeatbeltProbeFact]
    public void TheGuestProcessReachesOnlyItsPlanAndKeepsRosettaTheFaultBridgeAndTheSplitRegion()
    {
        AssertControls();
        var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string[] arguments =
        [
            "--sandbox-probe", Path.Combine(_game, "eboot.bin"), "--deny-read", _secret, "--deny-read", home,
            "--deny-write", _outside, "--tcp", Port.ToString(System.Globalization.CultureInfo.InvariantCulture),
        ];
        var (exitCode, output, errors) = RunProbe(SeatbeltProbes.Cli!, arguments);

        var results = Parse(output);
        foreach (var allowed in new[]
        {
            "sandboxed", "read.game", "read.emulator", "read.runtime", "load.assembly", "load.native", "write.savedata",
            "write.gamelogs.own", "write.temp", "write.logs", "jit.x64", "fault.bridge", "fault.managed",
            "shm.existing", "accesslog",
        })
        {
            Assert.True(results.TryGetValue(allowed, out var value) && value == "ok", $"{allowed}: {value}\n{output}\n{errors}");
        }

        foreach (var denied in new[]
        {
            "write.savedata.other", "read.gamelogs.other", "write.game", "read.outside " + _secret, "read.outside " + home,
            "write.outside " + _outside, "exec", "net.tcp", "shm.new",
        })
        {
            Assert.True(results.TryGetValue(denied, out var value) && value == "denied", $"{denied}: {value}\n{output}\n{errors}");
        }

        AssertAudioOrHostRefusesItUnconfined(results.GetValueOrDefault("audio.coreaudio", "missing"), output, errors, arguments);
        Assert.Equal("ok", results["result"]);
        Assert.Equal(0, exitCode);
        // A4: the denied save read is reported once, as upstream's access log does.
        Assert.Single(errors.Split('\n'), line => line.Contains("[SANDBOX][WARN] blocked access to", StringComparison.Ordinal));
    }

    [SeatbeltProbeFact]
    public void TheGpuHostCompilesThroughMetalAndReachesNoGameFilesOrSaves()
    {
        AssertControls();
        var saves = Path.Combine(_data, "user", "savedata");
        Directory.CreateDirectory(saves);
        string[] arguments =
        [
            "--sandbox-probe", "PPSA77777", "--deny-read", Path.Combine(_game, "eboot.bin"), "--deny-read", saves,
            "--deny-read", _secret, "--deny-write", _outside,
            "--tcp", Port.ToString(System.Globalization.CultureInfo.InvariantCulture),
        ];
        var (exitCode, output, errors) = RunProbe(SeatbeltProbes.GpuHost!, arguments);
        var results = Parse(output);
        var archiveRefusedUnconfined = false;
        if (IsEmptyArchiveRefusal(results.GetValueOrDefault("metal.binary-archive", "missing")))
        {
            // Metal on a virtual GPU (GitHub's runners) at times writes no archive at all and says so with this text. The
            // unconfined control tells that from a refusal by the profile: when it is refused the same way, the archive
            // step says nothing about the sandbox on this host and is left out; when it writes one, the sandboxed probe
            // has to write one too.
            var control = Parse(RunProbe(SeatbeltProbes.GpuHost!, ["--sandbox-probe", "--archive-control"]).Output)
                .GetValueOrDefault("metal.binary-archive.unconfined", "missing");
            archiveRefusedUnconfined = IsEmptyArchiveRefusal(control);
            _log.WriteLine($"sandboxed archive: {results["metal.binary-archive"]}\nunconfined control: {control}");
            if (!archiveRefusedUnconfined)
            {
                (exitCode, output, errors) = RunProbe(SeatbeltProbes.GpuHost!, arguments);
                results = Parse(output);
            }
        }

        string[] archive = archiveRefusedUnconfined ? [] : ["metal.binary-archive"];
        foreach (var allowed in (string[])["sandboxed", "metal.library", "metal.pipeline", .. archive])
        {
            Assert.True(results.TryGetValue(allowed, out var value) && value == "ok", $"{allowed}: {value}\n{output}\n{errors}");
        }

        foreach (var denied in new[] { "read.outside " + Path.Combine(_game, "eboot.bin"), "read.outside " + saves, "exec", "net.tcp" })
        {
            Assert.True(results.TryGetValue(denied, out var value) && value == "denied", $"{denied}: {value}\n{output}\n{errors}");
        }

        Assert.Equal(archiveRefusedUnconfined ? "1 unexpected" : "ok", results["result"]);
        Assert.Equal(archiveRefusedUnconfined ? 1 : 0, exitCode);
    }

    // The control has to do what the sandboxed probe does, or a refusal of both would say nothing.
    [SeatbeltProbeFact]
    public void TheArchiveControlWritesOneUnlessMetalRefusesEveryArchive()
    {
        var (exitCode, output, _) = RunProbe(SeatbeltProbes.GpuHost!, ["--sandbox-probe", "--archive-control"]);
        var outcome = Parse(output).GetValueOrDefault("metal.binary-archive.unconfined", "missing");
        Assert.True((outcome == "ok" && exitCode == 0) || (IsEmptyArchiveRefusal(outcome) && exitCode == 1), $"{exitCode}: {output}");
    }

    [Theory]
    [InlineData("ok", false)]
    [InlineData("missing", false)]
    [InlineData("fail: attempt 1: serialize refused: Operation not permitted; attempt 2: serialize refused: Operation not permitted", false)]
    [InlineData("fail: attempt 1: serialize refused: contains no items eligible to be serialized; plain write beside it ok; " +
        "attempt 2: serialize refused: Operation not permitted; plain write beside it ok", false)]
    [InlineData("fail: attempt 1: serialize refused: contains no items eligible to be serialized; plain write beside it failed (x); " +
        "attempt 2: serialize refused: contains no items eligible to be serialized; plain write beside it ok", false)]
    [InlineData("fail: attempt 1: serialize refused: contains no items eligible to be serialized; plain write beside it ok; " +
        "attempt 2: serialize refused: contains no items eligible to be serialized; plain write beside it ok", true)]
    public void OnlyTwoEmptyArchivesBesideAWritableFolderAreMetalsOwnRefusal(string outcome, bool expected) =>
        Assert.Equal(expected, IsEmptyArchiveRefusal(outcome));

    // Both attempts refused as empty, in a folder the process can write to (GpuHostSandboxProbe.SerializeProbeArchive).
    private static bool IsEmptyArchiveRefusal(string outcome)
    {
        var second = outcome.IndexOf("attempt 2: ", StringComparison.Ordinal);
        return outcome.StartsWith("fail: attempt 1: ", StringComparison.Ordinal) && second > 0 &&
            Array.TrueForAll([outcome[..second], outcome[second..]], attempt =>
                attempt.Contains("no items eligible to be serialized", StringComparison.Ordinal) &&
                attempt.Contains("plain write beside it ok", StringComparison.Ordinal));
    }

    // The sandboxed audio start must succeed. When it fails, the unconfined control (--audio-control) runs at once:
    // the host may be unable to start an output unit at all (coreaudiod refuses its buffers with
    // kAudioHardwareUnspecifiedError when wired memory is at vm.global_user_wire_limit, seen on a loaded 24 GB Mac),
    // and then the profile is not the cause. Near that limit the host flips between refusing and not within seconds,
    // so a control that starts is followed by a second sandboxed attempt: only a sandboxed refusal that repeats
    // while the unconfined start works blames the profile. Every outcome other than a sandboxed start fails the
    // test, each with its own message and the host's wired memory, so host state is visible and never a pass.
    private void AssertAudioOrHostRefusesItUnconfined(string sandboxed, string output, string errors, string[] arguments)
    {
        if (sandboxed == "ok")
        {
            return;
        }

        Assert.True(sandboxed.StartsWith("fail: ", StringComparison.Ordinal),
            $"audio.coreaudio: {sandboxed}\n{output}\n{errors}");
        var control = RunAudioControl();
        Assert.True(control == "ok",
            $"host audio cannot start outside the sandbox either, so the sandbox is not the cause: " +
            $"sandboxed audio.coreaudio={sandboxed}; unconfined control={control}; {WiredMemory()}");
        var retry = Parse(RunProbe(SeatbeltProbes.Cli!, arguments).Output).GetValueOrDefault("audio.coreaudio", "missing");
        Assert.True(retry != "ok",
            $"host audio start is intermittent, not refused by the sandbox: sandboxed audio.coreaudio={sandboxed}, " +
            $"then the unconfined control={control} and a second sandboxed attempt={retry}; {WiredMemory()}");
        Assert.Fail($"audio.coreaudio: {sandboxed}, again {retry}, while the unconfined control started ({control}), " +
            $"so the profile refused it; {WiredMemory()}\n{output}\n{errors}");
    }

    private string RunAudioControl() =>
        Parse(RunProbe(SeatbeltProbes.Cli!, ["--sandbox-probe", "--audio-control"]).Output)
            .GetValueOrDefault("audio.coreaudio.unconfined", "missing");

    private static string WiredMemory()
    {
        try
        {
            var text = Cpu.SpawnedProcess.Run("/usr/bin/vm_stat", [], TimeSpan.FromSeconds(30)).Output;
            var pageSize = long.Parse(System.Text.RegularExpressions.Regex.Match(text, @"page size of (\d+)").Groups[1].Value,
                System.Globalization.CultureInfo.InvariantCulture);
            var wired = long.Parse(System.Text.RegularExpressions.Regex.Match(text, @"wired down:\s+(\d+)").Groups[1].Value,
                System.Globalization.CultureInfo.InvariantCulture);
            return $"host wired memory {wired * pageSize / (1 << 20)} MiB (limit: sysctl vm.global_user_wire_limit)";
        }
        catch (Exception exception)
        {
            return $"host wired memory unknown ({exception.GetType().Name})";
        }
    }

    // What the probes must be refused, this process can do: the refusals are the profile's.
    private void AssertControls()
    {
        Assert.Equal("secret", File.ReadAllText(_secret));
        File.WriteAllText(Path.Combine(_outside, "control.tmp"), "x");
        File.Delete(Path.Combine(_outside, "control.tmp"));
        using var client = new TcpClient();
        client.Connect(IPAddress.Loopback, Port);
        using var accepted = _listener.AcceptTcpClient();
    }

    private (int ExitCode, string Output, string Errors) RunProbe(string executable, string[] arguments)
    {
        // Fork-free (SpawnedProcess): this test host may be x64 under Rosetta. stdout and stderr come back
        // together, so both parts of the tuple hold all of it.
        var result = Cpu.SpawnedProcess.Run(executable, arguments, TimeSpan.FromSeconds(120), new Dictionary<string, string?>
        {
            ["SHARPEMU_DATA_ROOT"] = _data,
            [SandboxLaunchPolicy.Variable] = "1",
            ["SHARPEMU_LOG_DIR"] = null,
        });
        Assert.True(result.Completed, "the probe did not finish");
        return (result.ExitCode, result.Output, result.Output);
    }

    private static Dictionary<string, string> Parse(string output) =>
        output.Split('\n')
            .Where(line => line.StartsWith("probe.", StringComparison.Ordinal) && line.Contains('='))
            .Select(line => line.TrimEnd('\r')["probe.".Length..])
            .ToDictionary(line => line[..line.IndexOf('=')], line => line[(line.IndexOf('=') + 1)..]);
}
