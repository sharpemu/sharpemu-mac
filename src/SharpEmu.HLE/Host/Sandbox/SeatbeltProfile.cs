// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;

namespace SharpEmu.HLE.Host.Sandbox;

/// <summary>Which process of the split a profile confines.</summary>
public enum SeatbeltRole
{
    /// <summary>Process A: the guest, the HLE libraries and the audio output (x86-64 under Rosetta).</summary>
    Guest,

    /// <summary>Process B: the Metal backend, the window and the pads (native arm64).</summary>
    GpuHost,
}

/// <summary>
/// An SBPL profile generated from a <see cref="SandboxPlan"/>: deny by default, the system baseline
/// (<c>system.sb</c>: dyld, the system frameworks, /usr/lib, /usr/share, sysctl reads, /dev/urandom), the plan's
/// folders, and the services the role needs. Paths are passed as parameters, never spliced into the source.
/// </summary>
public sealed record SeatbeltProfile(string Source, IReadOnlyList<KeyValuePair<string, string>> Parameters)
{
    // Process A after its setup: no process start (the GPU host is already running), no network (upstream's
    // AppContainer has no network capability), no new shared-memory objects (the split's exist already). Its own
    // Mach exception ports, thread states, signals and __ulock need no rule.
    private const string GuestRules = """
        ;; This process only: its own task, threads and signals (the fault bridge, the GC's thread suspension).
        (allow process-info* (target self))
        (allow signal (target self))
        ;; CoreAudio output (MacCoreAudioOutput) and the DualSense audio route (MacDualSenseHid).
        (allow mach-lookup
               (global-name "com.apple.audio.audiohald")
               (global-name "com.apple.audio.coreaudiod")
               (global-name "com.apple.audio.AudioComponentRegistrar"))
        (allow user-preference-read (preference-domain "com.apple.coreaudio"))
        (allow file-read* (subpath "/Library/Audio/Plug-Ins/HAL") (subpath "/Library/Audio/Plug-Ins/Components"))
        (allow ipc-posix-shm-read* ipc-posix-shm-write-data (ipc-posix-name-prefix "AudioIO"))
        (allow iokit-open-user-client (iokit-user-client-class "IOHIDLibUserClient"))
        ;; Fonts for the overlay layers this process paints.
        (allow mach-lookup (global-name "com.apple.fonts"))
        (allow file-read* (subpath "/Library/Fonts"))
        """;

    // Process B after the Metal backend and the window exist: the GPU, the window server and the pads.
    private const string GpuHostRules = """
        (allow process-info* (target self))
        (allow signal (target self))
        (system-graphics)
        ;; Metal: the compiler service, the GPU's user clients.
        (allow mach-lookup
               (global-name "com.apple.MTLCompilerService")
               (xpc-service-name "com.apple.MTLCompilerService"))
        (allow iokit-open-service (iokit-registry-entry-class "IOGPU" "AGXAccelerator"))
        (allow iokit-open-user-client
               (iokit-user-client-class "AGXDeviceUserClient" "AGXSharedUserClient" "IOGPUDeviceUserClient"))
        ;; AppKit window, display link and events.
        (allow mach-lookup
               (global-name "com.apple.windowserver.active")
               (global-name "com.apple.windowmanager.server")
               (global-name "com.apple.dock.server")
               (global-name "com.apple.dock.fullscreen")
               (global-name "com.apple.iohideventsystem")
               (global-name "com.apple.coreservices.launchservicesd")
               (global-name "com.apple.pasteboard.1")
               (global-name "com.apple.tccd")
               (global-name "com.apple.tccd.system")
               (global-name "com.apple.fonts"))
        (allow file-read* (subpath "/Library/Fonts"))
        (allow user-preference-read)
        ;; Keyboard layouts and input methods for the window's typed text, the menu bar and the window proxies.
        (allow mach-lookup
               (global-name "com.apple.tsm.uiserver")
               (global-name-prefix "com.apple.inputmethodkit.")
               (global-name "com.apple.window_proxies")
               (global-name "com.apple.coreservices.appleevents")
               (global-name "com.apple.MenuBarAgent.systemservices")
               (global-name "com.apple.touchbarserver.mig"))
        (allow file-read*
               (subpath (string-append (param "HOME") "/Library/Keyboard Layouts"))
               (subpath (string-append (param "HOME") "/Library/Input Methods"))
               (subpath "/Library/Keyboard Layouts")
               (subpath "/Library/Input Methods"))
        (allow file-read-metadata (literal "/private/var/db/.AppleSetupDone"))
        ;; GameController and the pads' HID.
        (allow mach-lookup (global-name-prefix "com.apple.GameController") (global-name "com.apple.gamecontrollerd"))
        (allow iokit-open-user-client (iokit-user-client-class "IOHIDLibUserClient" "IOHIDEventServiceFastPathUserClient"))
        """;

    /// <summary>Builds the profile of <paramref name="role"/> over <paramref name="plan"/>.</summary>
    /// <param name="plan">The folders.</param>
    /// <param name="role">Which process.</param>
    /// <param name="startupTempDirectory">
    /// The temp folder the process started with, before the plan moved <c>TMPDIR</c>: the .NET runtime made its
    /// diagnostic pipes there (clr-debug-pipe-, dotnet-diagnostic-&lt;pid&gt;-) and removes them at exit.
    /// </param>
    public static SeatbeltProfile Build(SandboxPlan plan, SeatbeltRole role, string? startupTempDirectory = null)
    {
        ArgumentNullException.ThrowIfNull(plan);
        var source = new StringBuilder();
        var parameters = new List<KeyValuePair<string, string>>
        {
            new("HOME", Environment.GetFolderPath(Environment.SpecialFolder.UserProfile)),
        };
        string Param(string path)
        {
            var name = "P" + (parameters.Count - 1).ToString(CultureInfo.InvariantCulture);
            parameters.Add(new(name, path));
            return $"(param \"{name}\")";
        }

        source.AppendLine("(version 1)");
        source.AppendLine("(deny default)");
        source.AppendLine("(import \"system.sb\")");
        source.AppendLine(role == SeatbeltRole.Guest ? GuestRules : GpuHostRules);
        if (!string.IsNullOrWhiteSpace(startupTempDirectory))
        {
            var pid = Environment.ProcessId.ToString(CultureInfo.InvariantCulture);
            var temp = startupTempDirectory.TrimEnd(Path.DirectorySeparatorChar);
            source.Append("(allow file-write-unlink (prefix ").Append(Param($"{temp}/clr-debug-pipe-{pid}-"))
                .Append(") (prefix ").Append(Param($"{temp}/dotnet-diagnostic-{pid}-")).AppendLine("))");
        }

        // The last matching rule wins: parents first, so a hidden folder takes back part of a granted one and the
        // entries inside it give that part back.
        foreach (var folder in plan.Folders.OrderBy(folder => Depth(folder.Path)).ThenBy(folder => folder.Path, StringComparer.Ordinal))
        {
            var filter = folder.IsFile || folder.Access == SandboxAccess.AttributesOnly ? "literal" : "subpath";
            var target = $"({filter} {Param(folder.Path)})";
            switch (folder.Access)
            {
                case SandboxAccess.ReadWrite:
                    source.Append("(allow file-read* file-write* ").Append(target).AppendLine(")");
                    // The GPU host hands Metal's compiler service an extension for its caches.
                    if (role == SeatbeltRole.GpuHost)
                    {
                        source.Append("(allow file-issue-extension ").Append(target).AppendLine(")");
                    }

                    break;
                case SandboxAccess.ReadExecute:
                    source.Append("(allow file-read* ").Append(target).AppendLine(")");
                    // Native libraries of the emulator and the runtime are mapped executable; game files and data
                    // files (the input-settings channel) never are.
                    if (!folder.IsGame && !folder.IsData)
                    {
                        source.Append("(allow file-map-executable ").Append(target).AppendLine(")");
                        if (role == SeatbeltRole.GpuHost)
                        {
                            source.Append("(allow file-issue-extension ").Append(target).AppendLine(")");
                        }
                    }

                    break;
                case SandboxAccess.AttributesOnly:
                    source.Append("(allow file-read-metadata ").Append(target).AppendLine(")");
                    break;
                case SandboxAccess.Hidden:
                    source.Append("(deny file-read* file-write* ").Append(target).AppendLine(")");
                    break;
            }
        }

        // Each folder above a granted path answers stat (the runtime walks them to create folders), and nothing else;
        // last, so a hidden folder that holds a granted one still answers it.
        var ancestors = new SortedSet<string>(StringComparer.Ordinal);
        foreach (var folder in plan.Folders)
        {
            for (var parent = Path.GetDirectoryName(folder.Path); !string.IsNullOrEmpty(parent); parent = Path.GetDirectoryName(parent))
            {
                ancestors.Add(parent);
            }
        }

        if (ancestors.Count > 0)
        {
            source.Append("(allow file-read-metadata");
            foreach (var ancestor in ancestors)
            {
                source.Append(" (literal ").Append(Param(ancestor)).Append(')');
            }

            source.AppendLine(")");
        }

        return new SeatbeltProfile(source.ToString(), parameters);
    }

    /// <summary>The profile with every parameter written in place, for logs and tests (never for applying).</summary>
    public string Describe()
    {
        var text = Source;
        for (var index = Parameters.Count - 1; index >= 0; index--)
        {
            text = text.Replace($"(param \"{Parameters[index].Key}\")", $"\"{Parameters[index].Value}\"", StringComparison.Ordinal);
        }

        return text;
    }

    private static int Depth(string path) => path.Count(character => character == Path.DirectorySeparatorChar);
}
