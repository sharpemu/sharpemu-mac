// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using Xunit;

namespace SharpEmu.Libs.Tests.ArchitectureRules;

/// <summary>
/// A test loop that runs until another thread sets a stop flag must reach a GC safe point in every iteration
/// (<c>GcSafePoint.Poll()</c>, or a blocking or yielding call). Without one, a collection can stop it only with the
/// runtime's activation signal, and on macOS that signal is lost when a child process exits as it is delivered: the
/// loop then spins while the thread that would set the flag waits for the collection, and the test host hangs (the
/// arm64 Libs hang in GuestPermissionLedgerTests' readers). This fixture scans the test sources for such loops.
/// </summary>
public sealed class StopFlagLoopGcPollTests
{
    // while (...) or for (...; ...; ...) whose condition reads a flag another thread sets.
    private static readonly Regex StopFlagLoop = new(
        @"\b(while|for)\s*\((?<head>[^\n]*?(Volatile\.Read\(ref (stop\w*|done|_stop\w*)\)|\b\w+\.IsSet\b|\.IsCancellationRequested\b)[^\n]*)\)\s*(?<open>\{)?",
        RegexOptions.CultureInvariant);

    private static readonly Regex SafePoint = new(
        @"GcSafePoint\.Poll\(\)|Thread\.(Sleep|Yield|SpinWait)\(|\.SpinOnce\(|\.Wait\w*\(|\.Join\(|Task\.Delay\(|Timedwait\(|\.Take\(",
        RegexOptions.CultureInvariant);

    // Files whose poll-free loops are the point, with why.
    private static readonly Dictionary<string, string> AllowedFiles = new(StringComparer.Ordinal)
    {
        ["tests/SharpEmu.Libs.Tests/Threading/GcSafePointTests.cs"] = "Its control loop must not poll; it ends at an iteration limit.",
        ["tests/SharpEmu.RosettaFlushStress/Program.cs"] = "A GC-suspension stress program, run as its own process under a watchdog.",
    };

    [Fact]
    public void EveryStopFlagLoopInTheTestsReachesASafePoint()
    {
        var root = FindRoot();
        var offenders = new List<string>();
        foreach (var file in Directory.EnumerateFiles(Path.Combine(root, "tests"), "*.cs", SearchOption.AllDirectories))
        {
            var relative = Path.GetRelativePath(root, file).Replace(Path.DirectorySeparatorChar, '/');
            if (relative.Contains("/obj/", StringComparison.Ordinal) || relative.Contains("/bin/", StringComparison.Ordinal) ||
                relative.EndsWith("/StopFlagLoopGcPollTests.cs", StringComparison.Ordinal) || AllowedFiles.ContainsKey(relative))
            {
                continue;
            }

            var text = File.ReadAllText(file);
            foreach (Match loop in StopFlagLoop.Matches(text))
            {
                // A do-while tail: its body comes before it and is checked from its own do.
                if (loop.Groups[1].Value == "while" && text.AsSpan(0, loop.Index).TrimEnd().EndsWith("}") &&
                    text.AsSpan(loop.Index + loop.Length).TrimStart().StartsWith(";"))
                {
                    continue;
                }

                var body = loop.Groups["open"].Success ? Block(text, loop.Groups["open"].Index) : Statement(text, loop.Index + loop.Length);
                if (!SafePoint.IsMatch(loop.Groups["head"].Value) && !SafePoint.IsMatch(body))
                {
                    var line = text.AsSpan(0, loop.Index).Count('\n') + 1;
                    offenders.Add($"{relative}:{line}: {loop.Value.Trim()}");
                }
            }
        }

        Assert.True(offenders.Count == 0,
            "These loops wait for a stop flag without a GC safe point; call GcSafePoint.Poll() in them:\n" + string.Join('\n', offenders));
    }

    private static string Block(string text, int open)
    {
        var depth = 0;
        for (var index = open; index < text.Length; index++)
        {
            if (text[index] == '{') depth++;
            else if (text[index] == '}' && --depth == 0) return text[open..(index + 1)];
        }

        return text[open..];
    }

    private static string Statement(string text, int start)
    {
        var end = text.IndexOf(';', start);
        return end < 0 ? text[start..] : text[start..(end + 1)];
    }

    private static string FindRoot([System.Runtime.CompilerServices.CallerFilePath] string path = "")
    {
        for (var directory = new DirectoryInfo(Path.GetDirectoryName(path)!); directory is not null; directory = directory.Parent)
        {
            if (File.Exists(Path.Combine(directory.FullName, "SharpEmu.slnx"))) return directory.FullName;
        }

        throw new DirectoryNotFoundException("The repository root (SharpEmu.slnx) was not found above " + path);
    }
}
