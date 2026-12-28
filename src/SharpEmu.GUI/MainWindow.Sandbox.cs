// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host.Sandbox;
using Avalonia.Threading;
using SharpEmu.HLE.Host.Windows;

namespace SharpEmu.GUI;

public partial class MainWindow
{
    // Set by "Play without sandbox" for the next Launch only; the setting itself is untouched.
    private bool _launchWithoutSandboxOnce;

    // True while the toggle is moved by code (loading settings, cancelling the confirmation), not by the user.
    private bool _sandboxToggleSyncing;

    // The running launch's sandbox state (failure lines, violations); null while no sandboxed game runs.
    private SandboxRunTracker? _sandboxRun;
    private readonly object _sandboxRunSync = new();
    private IDisposable? _sandboxDenyMonitor;

    private void InitializeSandboxControls()
    {
        // Windows: AppContainer. macOS: a Seatbelt profile the game process applies to itself (SeatbeltSandbox).
        // The emulator refuses that profile while it has no separate GPU process, so on macOS the rows appear only for
        // settings that still ask for the sandbox (SetSandboxToggle): games do not start until it is turned off here.
        SandboxRow.IsVisible = OperatingSystem.IsWindows();
        SandboxCleanupRow.IsVisible = OperatingSystem.IsWindows();
        SandboxToggle.IsCheckedChanged += (_, _) => OnSandboxToggleChanged();
        SandboxCleanupButton.Click += (_, _) => OnSandboxCleanupClicked();
        if (OperatingSystem.IsMacOS())
        {
            SandboxRow.Bind(SettingRow.DescriptionProperty, LocalizedBinding("Options.Sandbox.Desc.Mac"));
            SandboxCleanupRow.Bind(SettingRow.LabelProperty, LocalizedBinding("Options.SandboxCleanup.Label.Mac"));
            SandboxCleanupRow.Bind(SettingRow.DescriptionProperty, LocalizedBinding("Options.SandboxCleanup.Desc.Mac"));
        }
    }

    private void SetSandboxToggle(bool value)
    {
        if (value && OperatingSystem.IsMacOS())
        {
            SandboxRow.IsVisible = true;
            SandboxCleanupRow.IsVisible = true;
        }

        _sandboxToggleSyncing = true;
        try
        {
            SandboxToggle.IsChecked = value;
        }
        finally
        {
            _sandboxToggleSyncing = false;
        }
    }

    private async void OnSandboxToggleChanged()
    {
        if (_sandboxToggleSyncing)
        {
            return;
        }

        if (SandboxToggle.IsChecked == true)
        {
            _settings.RunInSandbox = true;
            _settings.RunInSandboxChosenByUser = true;
            ScheduleSettingsSave();
            return;
        }

        // Turning it off needs a yes; Cancel puts the switch back on.
        if (await ConfirmSandboxOffAsync())
        {
            _settings.RunInSandbox = false;
            ScheduleSettingsSave();
        }
        else
        {
            SetSandboxToggle(true);
        }
    }

    // Windows: removes the folder permissions the sandbox added and its profile. macOS: a Seatbelt profile keeps
    // nothing on disk, so only the sandbox's temporary folder goes. Both are --sandbox-cleanup; on macOS the emulator
    // itself runs it, so the launcher and the CLI share one implementation. The next sandboxed launch grants again
    // what it needs. Not while a game runs: it would lose access to its own folders.
    private async void OnSandboxCleanupClicked()
    {
        if (!OperatingSystem.IsWindows() && !OperatingSystem.IsMacOS())
        {
            return;
        }

        var mac = OperatingSystem.IsMacOS();
        if (_isRunning)
        {
            AppendConsoleLine(Localization.Instance.Get(mac ? "Options.SandboxCleanup.Running.Mac" : "Options.SandboxCleanup.Running"), WarningLineBrush);
            return;
        }

        SandboxCleanupButton.IsEnabled = false;
        try
        {
            var output = new StringWriter();
            var exitCode = await Task.Run(() => OperatingSystem.IsWindows()
                ? WindowsAppContainerSandbox.Cleanup(SharpEmu.Logging.SharpEmuPaths.DataRoot, output)
                : RunEmulatorSandboxCleanup(output));
            foreach (var line in output.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                AppendConsoleLine(line, DimLineBrush);
            }

            var key = exitCode == 0 ? "Options.SandboxCleanup.Done" : "Options.SandboxCleanup.Failed";
            AppendConsoleLine(Localization.Instance.Get(mac ? key + ".Mac" : key), exitCode == 0 ? SuccessLineBrush : WarningLineBrush);
        }
        finally
        {
            SandboxCleanupButton.IsEnabled = true;
        }
    }

    // Runs "SharpEmu --sandbox-cleanup" and collects what it prints.
    private int RunEmulatorSandboxCleanup(StringWriter output)
    {
        if (string.IsNullOrWhiteSpace(_emulatorExePath) || !File.Exists(_emulatorExePath))
        {
            output.WriteLine(Localization.Instance.Get("Launch.ExeNotFound"));
            return 1;
        }

        try
        {
            // macOS only (Windows cleans up in this process). posix_spawn (HostChildProcess), not Process.Start,
            // whose fork can freeze this process against the GC. Same group and working directory as Process.Start gave it.
            using var child = SharpEmu.GpuRemote.HostChildProcess.Start(
                new SharpEmu.GpuRemote.HostChildProcessStartInfo(_emulatorExePath, [SandboxCleanupArgument])
                {
                    CaptureOutput = true,
                    SeparateStandardError = true,
                    OwnProcessGroup = false,
                    WorkingDirectory = Path.GetDirectoryName(_emulatorExePath) ?? Environment.CurrentDirectory,
                });
            child.WaitForExit();
            output.Write(child.ReadOutput());
            output.Write(child.ReadError());
            return child.ExitCode;
        }
        catch (Exception exception) when (exception is System.ComponentModel.Win32Exception or InvalidOperationException or IOException)
        {
            output.WriteLine(exception.Message);
            return 1;
        }
    }

    private const string SandboxCleanupArgument = "--sandbox-cleanup";

    // Called before a launch starts: tracks its sandbox lines when the launch is sandboxed (the setting, a one-off
    // launch without it, or SHARPEMU_SANDBOX in the launch variables or the launcher's environment).
    private void BeginSandboxRun(PendingLaunch launch, bool sandboxEnabled)
    {
        EndSandboxRun();
        var variable = launch.Environment.TryGetValue(SandboxLaunchPolicy.Variable, out var value)
            ? value
            : Environment.GetEnvironmentVariable(SandboxLaunchPolicy.Variable);
        if (!OperatingSystem.IsMacOS() || !SandboxLaunchPolicy.ShouldSandbox(sandboxEnabled, variable))
        {
            return;
        }

        lock (_sandboxRunSync)
        {
            _sandboxRun = new SandboxRunTracker();
        }
    }

    // Called once the sandboxed emulator process exists: streams the kernel's refusals for it and its GPU host.
    private void StartSandboxDenyMonitor(int emulatorProcessId)
    {
        if (!OperatingSystem.IsMacOS() || emulatorProcessId == 0)
        {
            return;
        }

        lock (_sandboxRunSync)
        {
            if (_sandboxRun is null)
            {
                return;
            }
        }

        var monitor = MacSandboxDenyMonitor.TryStart(emulatorProcessId, out var error);
        if (monitor is null)
        {
            AppendConsoleLine($"[GUI][WARN] Could not watch the sandbox's reports in the system log: {error}", WarningLineBrush);
            return;
        }

        monitor.Denied += violation => OnSandboxViolation(violation, fromLog: true);
        _sandboxDenyMonitor = monitor;
    }

    // Every line of the running game's output (any thread).
    private void ObserveSandboxLine(string line)
    {
        SandboxViolation violation;
        lock (_sandboxRunSync)
        {
            if (_sandboxRun is null)
            {
                return;
            }

            _sandboxRun.ObserveLine(line);
            if (!SandboxFeedback.TryParseEmulatorLine(line, out violation))
            {
                return;
            }
        }

        // The line itself is already in the console.
        OnSandboxViolation(violation, fromLog: false);
    }

    // Any thread: lists a unified-log refusal in the console once, and raises the notice when the tracker says so.
    private void OnSandboxViolation(SandboxViolation violation, bool fromLog)
    {
        bool list;
        bool notify;
        lock (_sandboxRunSync)
        {
            if (_sandboxRun is null)
            {
                return;
            }

            _sandboxRun.Report(violation, out list, out notify);
        }

        if (!list && !notify)
        {
            return;
        }

        Dispatcher.UIThread.Post(() =>
        {
            var localization = Localization.Instance;
            if (list && fromLog)
            {
                var key = violation.Kind switch
                {
                    SandboxViolationKind.ProcessStart => "Sandbox.Blocked.Process",
                    SandboxViolationKind.File => "Sandbox.Blocked.File",
                    _ => "Sandbox.Blocked.Other",
                };
                AppendConsoleLine(localization.Format(key, violation.Target),
                    violation.Kind == SandboxViolationKind.Other ? DimLineBrush : WarningLineBrush);
            }

            if (notify && _isRunning)
            {
                SandboxNotice.Show(
                    localization.Get(violation.Kind == SandboxViolationKind.ProcessStart ? "Sandbox.Notice.Process" : "Sandbox.Notice.File"),
                    () => _emulator?.ProcessId ?? 0);
            }
        });
    }

    // UI thread, when the game process has exited: stops watching, sums up what was blocked, and explains a launch
    // the sandbox refused (exit 3 or 5). Returns true when it showed that explanation.
    private bool EndSandboxRun(int? exitCode = null)
    {
        _sandboxDenyMonitor?.Dispose();
        _sandboxDenyMonitor = null;
        SandboxNotice.Dismiss();
        SandboxRunTracker? run;
        lock (_sandboxRunSync)
        {
            run = _sandboxRun;
            _sandboxRun = null;
        }

        if (run is null || exitCode is not { } code)
        {
            return false;
        }

        var localization = Localization.Instance;
        if (run.BlockedCount > 0)
        {
            AppendConsoleLine(localization.Format("Sandbox.Blocked.Summary", run.BlockedCount), WarningLineBrush);
        }

        if (SandboxFeedback.MessageKey(run.ExitReason(code)) is not { } key)
        {
            return false;
        }

        var message = localization.Get(key);
        AppendConsoleLine(message, ErrorLineBrush);
        _ = Sheets.ShowAsync(new SandboxWarningDialog(localization.Get("Sandbox.Exit.Title"), message));
        return true;
    }

    private async Task<bool> ConfirmSandboxOffAsync() =>
        await Sheets.ShowAsync(new SandboxOffConfirmDialog()) is true;

    // The sandboxed launch failed because the game folder is on exFAT/FAT: offer the way out instead of a console line.
    private async void ShowSandboxVolumeDialog(PendingLaunch launch, SandboxVolumeProblem problem)
    {
        var entry = _allGames.FirstOrDefault(game => game.Path.Equals(launch.EbootPath, GameLibraryPath.Comparison));
        var packable = entry is null
            ? null
            : GameVersions.PackableForGame(EnabledGames(), entry)
                .FirstOrDefault(game => game.Path.Equals(launch.EbootPath, GameLibraryPath.Comparison));
        var canPlayWithout = !SandboxLaunchPolicy.IsForcedOn(
            Environment.GetEnvironmentVariable(SandboxLaunchPolicy.Variable));

        var choice = await Sheets.ShowAsync(new SandboxVolumeDialog(problem.Volume.FileSystem, packable is not null, canPlayWithout));
        if (choice is SandboxVolumeChoice.Convert && packable is not null)
        {
            await PackGameAsZarAsync(packable);
        }
        else if (choice is SandboxVolumeChoice.PlayWithoutSandbox && await ConfirmSandboxOffAsync() && !_isRunning)
        {
            _launchWithoutSandboxOnce = true;
            Launch(launch.EbootPath, launch.DisplayName, launch.TitleId, consoleModelOverride: launch.ConsoleModel);
        }
    }
}
