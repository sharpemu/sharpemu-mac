// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using SharpEmu.GpuRemote;
using SharpEmu.Logging;

namespace SharpEmu.HLE.Host.Sandbox;

/// <summary>
/// The game sandbox on macOS. With <c>SHARPEMU_SANDBOX=1</c> (the launcher's "Run games in a sandbox" setting, or
/// the variable on the command line) each process of the split confines itself with a Seatbelt profile built from the
/// launch's <see cref="SandboxPlan"/>, after the setup it legitimately does outside it:
/// <list type="bullet">
/// <item>Process A (<see cref="PrepareGuest"/> at startup, <see cref="ConfineGuest"/> before the first guest
/// instruction): guest memory reserved and served, the GPU host started (<see cref="BeforeGuestConfine"/>), the log
/// open. Then it reads the game and the emulator, writes its own save, cache, log and temp folders, and cannot read
/// the rest of the user's files, start a program or use the network.</item>
/// <item>Process B (<see cref="ConfineGpuHost"/> once its Metal backend and window exist): its executable, the shader
/// caches, the logs and Metal; no game files, no saves, no program start, no network.</item>
/// </list>
/// A profile that cannot be applied fails the launch; nothing falls back to an unconfined run.
/// </summary>
public static class SeatbeltSandbox
{
    /// <summary><c>spawn</c>: right after confining itself, process A tries one program start, which must be refused.</summary>
    public const string SelfTestVariable = "SHARPEMU_SANDBOX_SELFTEST";

    private static SandboxPlan? _guestPlan;
    private static string? _startupTempDirectory;
    private static int _guestConfined;
    private static int _gpuHostConfined;

    /// <summary>True when the environment asks for the sandbox (<c>SHARPEMU_SANDBOX=1</c>).</summary>
    public static bool IsRequested =>
        SandboxLaunchPolicy.IsForcedOn(Environment.GetEnvironmentVariable(SandboxLaunchPolicy.Variable));

    /// <summary>The plan <see cref="PrepareGuest"/> made, or null when this process is not sandboxed.</summary>
    public static SandboxPlan? GuestPlan => Volatile.Read(ref _guestPlan);

    /// <summary>True once this process applied its profile.</summary>
    public static bool IsConfined => Volatile.Read(ref _guestConfined) != 0 || Volatile.Read(ref _gpuHostConfined) != 0;

    /// <summary>
    /// Runs right before process A applies its profile: what must exist before the sandbox closes (the GPU host
    /// process, which A cannot start afterwards). Registered by the CLI; an exception fails the launch.
    /// </summary>
    public static Action? BeforeGuestConfine { get; set; }

    /// <summary>The inputs of process A's plan: this process, its data root and the runtime it loads from.</summary>
    public static SandboxInputs GuestInputs(string ebootPath, string? logFilePath) => new(
        AppContext.BaseDirectory,
        SharpEmuPaths.DataRoot,
        ebootPath,
        logFilePath,
        Environment.GetCommandLineArgs(),
        Environment.GetEnvironmentVariable,
        SandboxConfinement.Seatbelt,
        RuntimeDirectories());

    /// <summary>
    /// Process A, before the runtime exists: builds the plan, points the process (and the GPU host it will start) at
    /// the planned folders and creates the writable ones. Throws when the game is missing.
    /// </summary>
    public static SandboxPlan PrepareGuest(SandboxInputs inputs)
    {
        if (SandboxPlan.FindMissingGame(inputs) is { } missing)
        {
            throw new FileNotFoundException(missing);
        }

        var plan = SandboxPlan.Build(inputs);
        _startupTempDirectory = StartupTempDirectory();
        ApplyEnvironment(plan);
        Volatile.Write(ref _guestPlan, plan);
        Console.Error.WriteLine($"[SANDBOX][INFO] plan: {plan.Describe()}");
        return plan;
    }

    /// <summary>
    /// Process A, before the first guest instruction (SharpEmuRuntime.Run): starts what must exist first, then applies
    /// the guest profile. Does nothing when <see cref="PrepareGuest"/> did not run or the profile is already applied.
    /// </summary>
    public static void ConfineGuest()
    {
        var plan = GuestPlan;
        if (plan is null || Volatile.Read(ref _guestConfined) != 0)
        {
            return;
        }

        BeforeGuestConfine?.Invoke();
        var profile = SeatbeltProfile.Build(plan, SeatbeltRole.Guest, _startupTempDirectory);
        SeatbeltNative.Apply(profile.Source, profile.Parameters);
        Volatile.Write(ref _guestConfined, 1);
        Console.Error.WriteLine(
            $"[SANDBOX][INFO] guest process sandboxed={SeatbeltNative.IsCurrentProcessSandboxed()}; " +
            $"{plan.Folders.Count} planned paths; network and process start refused");
        RunSelfTestIfRequested();
    }

    /// <summary>
    /// Process B, once its backend and window exist: applies the GPU host profile when the sandbox was asked for
    /// (the variable is inherited from A). Throws when the profile is refused.
    /// </summary>
    public static void ConfineGpuHost(string? titleId)
    {
        if (!IsRequested || Interlocked.Exchange(ref _gpuHostConfined, 1) != 0)
        {
            return;
        }

        var inputs = new SandboxInputs(
            AppContext.BaseDirectory,
            SharpEmuPaths.DataRoot,
            null,
            Environment.GetEnvironmentVariable("SHARPEMU_GPU_HOST_LOG"),
            [],
            Environment.GetEnvironmentVariable,
            SandboxConfinement.Seatbelt,
            RuntimeDirectories());
        var plan = SandboxPlan.BuildGpuHost(inputs, titleId, MetalCacheDirectories(), Environment.ProcessPath);
        var startupTemp = StartupTempDirectory();
        ApplyEnvironment(plan);
        var profile = SeatbeltProfile.Build(plan, SeatbeltRole.GpuHost, startupTemp);
        try
        {
            SeatbeltNative.Apply(profile.Source, profile.Parameters);
        }
        catch
        {
            Volatile.Write(ref _gpuHostConfined, 0);
            throw;
        }

        Console.Error.WriteLine(
            $"[SANDBOX][INFO] GPU host sandboxed={SeatbeltNative.IsCurrentProcessSandboxed()}; plan: {plan.Describe()}");
    }

    /// <summary>
    /// The folders of the .NET runtime this process loads from (a framework-dependent build's shared framework; the
    /// executable folder for a self-contained one).
    /// </summary>
    public static string[] RuntimeDirectories() =>
        RuntimeEnvironment.GetRuntimeDirectory() is { Length: > 0 } runtime ? [runtime] : [];

    // Metal's per-user caches (DARWIN_USER_CACHE_DIR): the front end's and the archiver's, which the compiler service
    // is handed a sandbox extension for, and the shader cache.
    private static string[] MetalCacheDirectories() =>
        DarwinUserCacheDirectory() is { } cache
            ? [Path.Combine(cache, "com.apple.metalfe"), Path.Combine(cache, "com.apple.gpuarchiver"), Path.Combine(cache, "com.apple.metal")]
            : [];

    private static unsafe string? DarwinUserCacheDirectory()
    {
        const int DarwinUserCacheDir = 65538; // _CS_DARWIN_USER_CACHE_DIR
        if (!OperatingSystem.IsMacOS())
        {
            return null;
        }

        var buffer = stackalloc byte[1024];
        var length = confstr(DarwinUserCacheDir, buffer, 1024);
        return length is > 1 and <= 1024 ? Marshal.PtrToStringUTF8((nint)buffer) : null;
    }

    // The runtime made its diagnostic pipes in the temp folder it started with (resolved, as Seatbelt sees it).
    private static string StartupTempDirectory() => SandboxPlan.NormalizeRealPath(Path.GetTempPath());

    private static void ApplyEnvironment(SandboxPlan plan)
    {
        foreach (var (name, value) in plan.Environment)
        {
            Environment.SetEnvironmentVariable(name, value);
        }

        foreach (var folder in plan.Folders)
        {
            if (folder.Access == SandboxAccess.ReadWrite && !folder.IsFile)
            {
                try
                {
                    Directory.CreateDirectory(folder.Path);
                }
                catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
                {
                    Console.Error.WriteLine($"[SANDBOX][WARN] could not create {folder.Path}: {exception.Message}");
                }
            }
        }

        foreach (var warning in plan.Warnings)
        {
            Console.Error.WriteLine($"[SANDBOX][WARN] {warning}");
        }
    }

    // SHARPEMU_SANDBOX_SELFTEST=spawn: one program start the sandbox must refuse, as upstream's self-test.
    private static void RunSelfTestIfRequested()
    {
        if (Environment.GetEnvironmentVariable(SelfTestVariable) != "spawn")
        {
            return;
        }

        HostChildProcess process;
        try
        {
            // posix_spawn, as every start in the x86-64 emulator: a fork under Rosetta makes a GC stall likelier.
            process = HostChildProcess.Start(new HostChildProcessStartInfo("/usr/bin/true"));
        }
        catch (Win32Exception exception)
        {
            // Only a refused start means the sandbox works.
            Console.Error.WriteLine($"[SANDBOX][WARN] blocked process start: /usr/bin/true ({exception.Message})");
            return;
        }

        using (process)
        {
            Console.Error.WriteLine("[SANDBOX][ERROR] self-test: /usr/bin/true started inside the sandbox");
            try
            {
                process.WaitForExit();
            }
            catch (Win32Exception exception)
            {
                Console.Error.WriteLine($"[SANDBOX][ERROR] self-test: waiting for /usr/bin/true failed ({exception.Message})");
            }
        }
    }

    [DllImport("libc")]
    private static extern unsafe nuint confstr(int name, byte* buffer, nuint length);
}
