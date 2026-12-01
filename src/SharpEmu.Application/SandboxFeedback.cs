// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;

namespace SharpEmu.Application;

/// <summary>Why a sandboxed launch failed before the game ran, read from its exit code and its sandbox lines.</summary>
public enum SandboxExitReason
{
    /// <summary>Not a sandbox failure (or none the launcher can name).</summary>
    None,

    /// <summary>Exit 3: macOS refused the Seatbelt profile (<c>sandbox_init_with_parameters</c>).</summary>
    ProfileRefused,

    /// <summary>Exit 5: <c>SHARPEMU_SANDBOX=1</c> with <c>SHARPEMU_GPU_PROCESS=0</c>; the game refused to run unconfined.</summary>
    NeedsGpuProcess,

    /// <summary>Exit 5 (the sandbox plan could not be set up) or exit 3 (the GPU host was not running at confinement).</summary>
    SetupFailed,
}

/// <summary>What the sandbox kept the game from doing.</summary>
public enum SandboxViolationKind
{
    /// <summary>A file or folder outside the game's plan.</summary>
    File,

    /// <summary>Starting another program (process-exec / process-fork).</summary>
    ProcessStart,

    /// <summary>Any other refused operation (a service lookup, a sysctl, the network); console only.</summary>
    Other,
}

/// <param name="Kind">What kind of access was refused.</param>
/// <param name="Target">The path or program, or the operation and its argument for <see cref="SandboxViolationKind.Other"/>.</param>
/// <param name="FromGame">
/// True when the game's own call failed (the emulator logged it). Unified-log denials are false: they also cover
/// framework and runtime probes that the game never asked for.
/// </param>
public readonly record struct SandboxViolation(SandboxViolationKind Kind, string Target, bool FromGame);

/// <summary>
/// Reads what the macOS sandbox port reports, and decides what the launcher shows: the emulator's own
/// <c>[SANDBOX]</c> lines on stderr, and the kernel's <c>Sandbox: name(pid) deny(n) operation target</c> lines from
/// the unified log (which a normal user can stream).
/// </summary>
public static class SandboxFeedback
{
    public const string BlockedAccessMarker = "[SANDBOX][WARN] blocked access to ";
    public const string BlockedProcessMarker = "[SANDBOX][WARN] blocked process start: ";
    public const string ErrorMarker = "[SANDBOX][ERROR]";
    public const string NeedsGpuProcessText = "needs the GPU in its own process";
    public const string ProfileRefusedText = "sandbox_init_with_parameters refused the profile";
    public const string GpuHostMissingText = "the sandbox cannot start it later";

    /// <summary>The language key of the launcher's message for a sandbox exit reason, or null for none.</summary>
    public static string? MessageKey(SandboxExitReason reason) => reason switch
    {
        SandboxExitReason.ProfileRefused => "Sandbox.Exit.ProfileRefused",
        SandboxExitReason.NeedsGpuProcess => "Sandbox.Exit.NeedsGpuProcess",
        SandboxExitReason.SetupFailed => "Sandbox.Exit.SetupFailed",
        _ => null,
    };

    /// <summary>Parses one of the emulator's violation lines: a refused file call, or the self-test's refused spawn.</summary>
    public static bool TryParseEmulatorLine(string line, out SandboxViolation violation)
    {
        violation = default;
        var access = line.IndexOf(BlockedAccessMarker, StringComparison.Ordinal);
        if (access >= 0)
        {
            var path = line[(access + BlockedAccessMarker.Length)..].Trim();
            if (path.Length == 0)
            {
                return false;
            }

            violation = new SandboxViolation(SandboxViolationKind.File, path, FromGame: true);
            return true;
        }

        var process = line.IndexOf(BlockedProcessMarker, StringComparison.Ordinal);
        if (process >= 0)
        {
            var rest = line[(process + BlockedProcessMarker.Length)..].Trim();
            // "/usr/bin/true (Operation not permitted)": the program is the first word.
            var program = rest.Split(' ', 2, StringSplitOptions.RemoveEmptyEntries).FirstOrDefault();
            if (program is null)
            {
                return false;
            }

            violation = new SandboxViolation(SandboxViolationKind.ProcessStart, program, FromGame: true);
            return true;
        }

        return false;
    }

    /// <summary>
    /// Parses a kernel Seatbelt report, <c>Sandbox: SharpEmu(1234) deny(1) process-exec* /usr/bin/true</c>. The
    /// "N duplicate reports for ..." summaries are not new denials and are skipped.
    /// </summary>
    public static bool TryParseDenyMessage(string message, out int processId, out SandboxViolation violation)
    {
        processId = 0;
        violation = default;
        const string prefix = "Sandbox: ";
        if (!message.StartsWith(prefix, StringComparison.Ordinal))
        {
            return false;
        }

        var deny = message.IndexOf(") deny(", StringComparison.Ordinal);
        var open = deny < 0 ? -1 : message.LastIndexOf('(', deny);
        if (open < prefix.Length ||
            !int.TryParse(message.AsSpan(open + 1, deny - open - 1), NumberStyles.None, CultureInfo.InvariantCulture, out processId))
        {
            return false;
        }

        var afterCount = message.IndexOf(')', deny + ") deny(".Length);
        if (afterCount < 0)
        {
            return false;
        }

        var rest = message[(afterCount + 1)..].Trim();
        var parts = rest.Split(' ', 2, StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0)
        {
            return false;
        }

        var operation = parts[0];
        var target = parts.Length > 1 ? parts[1].Trim() : string.Empty;
        var kind = operation.StartsWith("process-exec", StringComparison.Ordinal) ||
            operation.StartsWith("process-fork", StringComparison.Ordinal)
                ? SandboxViolationKind.ProcessStart
                : operation.StartsWith("file-", StringComparison.Ordinal) && target.StartsWith('/')
                    ? SandboxViolationKind.File
                    : SandboxViolationKind.Other;
        violation = new SandboxViolation(
            kind,
            kind == SandboxViolationKind.Other ? (operation + " " + target).Trim() : target.Length == 0 ? operation : target,
            FromGame: false);
        return true;
    }
}

/// <summary>
/// One launch's sandbox state: which failure lines it printed (for <see cref="ExitReason"/>), and the violations it
/// reported, rate-limited the way upstream's are: each distinct violation is listed once and at most
/// <see cref="MaxListed"/> are listed (SandboxAccessLog), and the notification is raised once per run for each of the
/// two things the game asks for, a file outside its folders and another program (upstream's job monitor notifies on
/// the first refused spawn only).
/// </summary>
public sealed class SandboxRunTracker
{
    public const int MaxListed = 50;

    private readonly HashSet<(SandboxViolationKind, string)> _listed = [];
    private readonly HashSet<SandboxViolationKind> _notified = [];
    private bool _needsGpuProcess;
    private bool _setupError;
    private bool _profileRefused;
    private bool _gpuHostMissing;

    /// <summary>Every file or program violation seen, listed or not (other operations are not counted).</summary>
    public int BlockedCount { get; private set; }

    /// <summary>Records a line of the emulator's output that may explain a sandbox failure.</summary>
    public void ObserveLine(string line)
    {
        if (line.Contains(SandboxFeedback.ProfileRefusedText, StringComparison.Ordinal))
        {
            _profileRefused = true;
        }
        else if (line.Contains(SandboxFeedback.GpuHostMissingText, StringComparison.Ordinal))
        {
            _gpuHostMissing = true;
        }
        else if (line.Contains(SandboxFeedback.ErrorMarker, StringComparison.Ordinal))
        {
            if (line.Contains(SandboxFeedback.NeedsGpuProcessText, StringComparison.Ordinal))
            {
                _needsGpuProcess = true;
            }
            else
            {
                _setupError = true;
            }
        }
    }

    /// <summary>The sandbox failure an exit code means, given the lines this run printed.</summary>
    public SandboxExitReason ExitReason(int exitCode) => exitCode switch
    {
        5 when _needsGpuProcess => SandboxExitReason.NeedsGpuProcess,
        5 when _setupError => SandboxExitReason.SetupFailed,
        3 when _profileRefused => SandboxExitReason.ProfileRefused,
        3 when _gpuHostMissing => SandboxExitReason.SetupFailed,
        _ => SandboxExitReason.None,
    };

    /// <summary>
    /// Counts a violation. <paramref name="list"/>: show it in the console (the first time, up to
    /// <see cref="MaxListed"/>). <paramref name="notify"/>: raise the notification (the first file the game was
    /// refused and the first program it could not start, once each per run).
    /// </summary>
    public void Report(SandboxViolation violation, out bool list, out bool notify)
    {
        if (violation.Kind != SandboxViolationKind.Other)
        {
            BlockedCount++;
        }

        list = _listed.Count < MaxListed && _listed.Add((violation.Kind, violation.Target));
        notify = violation.Kind switch
        {
            SandboxViolationKind.ProcessStart => _notified.Add(SandboxViolationKind.ProcessStart),
            // A file denial in the unified log may be a framework probe the game never made; only the game's own
            // refused calls notify.
            SandboxViolationKind.File => violation.FromGame && _notified.Add(SandboxViolationKind.File),
            _ => false,
        };
    }
}
