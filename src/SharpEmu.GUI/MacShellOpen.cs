// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.Versioning;
using SharpEmu.GpuRemote;
using SharpEmu.Logging;

namespace SharpEmu.GUI;

/// <summary>
/// macOS: opens a URL or a folder with its default application through <c>/usr/bin/open</c>, started with
/// posix_spawn (<see cref="HostChildProcess"/>). Process.Start forks, and this GUI may be the x86-64 process, where a
/// fork under Rosetta can freeze it against the GC; a shell-execute Process.Start ran the same <c>open</c>.
/// </summary>
internal static class MacShellOpen
{
    private const string OpenTool = "/usr/bin/open";

    private static readonly SharpEmuLogger Log = SharpEmuLog.For("GUI");

    /// <summary>
    /// Starts <c>open <paramref name="target"/></c> and returns at once; a start the system refuses throws. The
    /// <c>open</c> child is reaped off the calling thread, and a failure it reports is logged. The task completes
    /// with its exit code.
    /// </summary>
    [SupportedOSPlatform("macos")]
    public static Task<int> Open(string target) => Run(OpenTool, target);

    /// <summary>As <see cref="Open"/>, with another tool in place of <c>open</c> (tests).</summary>
    internal static Task<int> Run(string tool, string target)
    {
        // A target starting with '-' would be read as one of open's options; URLs and absolute paths never are.
        if (string.IsNullOrEmpty(target) || target.StartsWith('-'))
        {
            throw new ArgumentException($"Not a URL or path to open: '{target}'.", nameof(target));
        }

        var child = HostChildProcess.Start(new HostChildProcessStartInfo(tool, [target]) { CaptureOutput = true });
        return child.WhenExited().ContinueWith(exit =>
        {
            using (child)
            {
                if (!exit.IsCompletedSuccessfully)
                {
                    Log.Error($"Lost track of {tool} {target} (pid {child.Id}): {exit.Exception?.GetBaseException().Message}");
                    return -1;
                }

                var code = exit.Result;
                if (code != 0)
                {
                    Log.Warn($"{tool} {target} failed with exit code {code}: {child.ReadOutput().Trim()}");
                }

                return code;
            }
        }, CancellationToken.None, TaskContinuationOptions.None, TaskScheduler.Default);
    }
}
