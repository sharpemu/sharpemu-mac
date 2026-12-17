// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.Versioning;
using System.Text.Json;
using SharpEmu.GpuRemote;

namespace SharpEmu.GUI;

/// <summary>
/// macOS counterpart of upstream's job monitor for a sandboxed game: the kernel reports every Seatbelt refusal to the
/// unified log (<c>Sandbox: SharpEmu(1234) deny(1) process-exec* /usr/bin/true</c>), which a normal user can stream
/// without extra privileges. For the game's lifetime this runs <c>/usr/bin/log stream</c> and raises
/// <see cref="Denied"/> for the refusals of the emulator process and of its children (the GPU host). A program the
/// game could not start shows up only here: the emulator sees nothing but the caller's own error.
/// </summary>
internal sealed class MacSandboxDenyMonitor : IDisposable
{
    private const string LogTool = "/usr/bin/log";
    private const string Predicate = "sender == \"Sandbox\" AND eventMessage CONTAINS \"deny(\"";

    private readonly int _emulatorProcessId;
    private readonly HashSet<int> _children = [];
    private readonly HostChildProcess _stream;
    private bool _disposed;

    private MacSandboxDenyMonitor(int emulatorProcessId, HostChildProcess stream)
    {
        _emulatorProcessId = emulatorProcessId;
        _stream = stream;
    }

    /// <summary>The <c>log stream</c> process (tests).</summary>
    internal int ToolProcessId => _stream.Id;

    /// <summary>Raised on the stream's reader thread for each refusal of the game's processes.</summary>
    public event Action<SandboxViolation>? Denied;

    /// <summary>Starts watching, or returns null (with the reason in <paramref name="error"/>) when the log tool cannot run.</summary>
    [SupportedOSPlatform("macos")]
    public static MacSandboxDenyMonitor? TryStart(int emulatorProcessId, out string? error)
    {
        error = null;
        try
        {
            // posix_spawn (HostChildProcess), not Process.Start: this GUI may be the x86-64 process, where a fork
            // under Rosetta can freeze it against the GC. Same group and stdin as Process.Start gave the tool.
            var process = HostChildProcess.Start(new HostChildProcessStartInfo(LogTool,
                ["stream", "--style", "ndjson", "--level", "default", "--predicate", Predicate])
            {
                PipeOutput = true,
                OwnProcessGroup = false,
            });

            // Reaped as soon as it exits, should it end on its own before Dispose.
            _ = process.WhenExited();
            var monitor = new MacSandboxDenyMonitor(emulatorProcessId, process);
            EmulatorProcess.StartLineReader(process.StandardOutput!, monitor.OnLine, "SharpEmu sandbox log reader");
            // Drained, so a tool that writes to stderr never blocks on a full pipe.
            EmulatorProcess.StartLineReader(process.StandardError!, static _ => { }, "SharpEmu sandbox log stderr");
            return monitor;
        }
        // IOException: the pipes could not be made (no descriptors left). A monitor that cannot start must not fail
        // the launch of the game it would watch.
        catch (Exception exception) when (exception is System.ComponentModel.Win32Exception or InvalidOperationException or IOException)
        {
            error = exception.Message;
            return null;
        }
    }

    /// <summary>The eventMessage of one ndjson record of <c>log stream</c>, or null for the header and other lines.</summary>
    internal static string? EventMessage(string line)
    {
        if (!line.StartsWith('{'))
        {
            return null;
        }

        try
        {
            using var document = JsonDocument.Parse(line);
            return document.RootElement.TryGetProperty("eventMessage", out var message) && message.ValueKind == JsonValueKind.String
                ? message.GetString()
                : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    [SupportedOSPlatform("macos")]
    private void OnLine(string? line)
    {
        if (line is null || EventMessage(line) is not { } message ||
            !SandboxFeedback.TryParseDenyMessage(message, out var processId, out var violation) || !IsGameProcess(processId))
        {
            return;
        }

        Denied?.Invoke(violation);
    }

    // The emulator, or one of its children (the GPU host); a child is remembered, since it may be gone by the time a
    // later report for it is read.
    [SupportedOSPlatform("macos")]
    private bool IsGameProcess(int processId)
    {
        if (processId == _emulatorProcessId || _children.Contains(processId))
        {
            return true;
        }

        if (!MacOverlayWindows.ChildProcessIds(_emulatorProcessId).Contains(processId))
        {
            return false;
        }

        _children.Add(processId);
        return true;
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        // The log tool, not a SharpEmu process: ending it at once is safe. Kill also reaps it (a no-op once it has
        // exited); its pipes then reach end-of-file and their reader threads close them.
        _stream.Kill();
        _stream.Dispose();
    }
}
