// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using SharpEmu.HLE.Host.Sandbox;
using Xunit;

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
    private readonly string _root;
    private readonly string _data;
    private readonly string _game;
    private readonly string _outside;
    private readonly string _secret;
    private readonly TcpListener _listener;

    public SeatbeltSandboxProbeTests()
    {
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
        var (exitCode, output, errors) = RunProbe(SeatbeltProbes.Cli!,
            ["--sandbox-probe", Path.Combine(_game, "eboot.bin"), "--deny-read", _secret, "--deny-read", home,
                "--deny-write", _outside, "--tcp", Port.ToString(System.Globalization.CultureInfo.InvariantCulture)]);

        var results = Parse(output);
        foreach (var allowed in new[]
        {
            "sandboxed", "read.game", "read.emulator", "read.runtime", "load.assembly", "load.native", "write.savedata",
            "write.gamelogs.own", "write.temp", "write.logs", "jit.x64", "fault.bridge", "fault.managed",
            "shm.existing", "audio.coreaudio", "accesslog",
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
        var (exitCode, output, errors) = RunProbe(SeatbeltProbes.GpuHost!,
            ["--sandbox-probe", "PPSA77777", "--deny-read", Path.Combine(_game, "eboot.bin"), "--deny-read", saves,
                "--deny-read", _secret, "--deny-write", _outside,
                "--tcp", Port.ToString(System.Globalization.CultureInfo.InvariantCulture)]);

        var results = Parse(output);
        foreach (var allowed in new[] { "sandboxed", "metal.library", "metal.pipeline", "metal.binary-archive" })
        {
            Assert.True(results.TryGetValue(allowed, out var value) && value == "ok", $"{allowed}: {value}\n{output}\n{errors}");
        }

        foreach (var denied in new[] { "read.outside " + Path.Combine(_game, "eboot.bin"), "read.outside " + saves, "exec", "net.tcp" })
        {
            Assert.True(results.TryGetValue(denied, out var value) && value == "denied", $"{denied}: {value}\n{output}\n{errors}");
        }

        Assert.Equal("ok", results["result"]);
        Assert.Equal(0, exitCode);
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
        var start = new ProcessStartInfo(executable)
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        foreach (var argument in arguments)
        {
            start.ArgumentList.Add(argument);
        }

        start.Environment["SHARPEMU_DATA_ROOT"] = _data;
        start.Environment[SandboxLaunchPolicy.Variable] = "1";
        start.Environment.Remove("SHARPEMU_LOG_DIR");
        using var process = Process.Start(start)!;
        var errors = process.StandardError.ReadToEndAsync();
        var output = process.StandardOutput.ReadToEnd();
        Assert.True(process.WaitForExit(120_000), "the probe did not finish");
        return (process.ExitCode, output, errors.GetAwaiter().GetResult());
    }

    private static Dictionary<string, string> Parse(string output) =>
        output.Split('\n')
            .Where(line => line.StartsWith("probe.", StringComparison.Ordinal) && line.Contains('='))
            .Select(line => line.TrimEnd('\r')["probe.".Length..])
            .ToDictionary(line => line[..line.IndexOf('=')], line => line[(line.IndexOf('=') + 1)..]);
}
