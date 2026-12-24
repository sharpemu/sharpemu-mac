// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Libs.Tests.HLE;

/// <summary>
/// Needs macOS and a process nobody has capped. GitHub's runner starts its jobs with a ceiling (as <c>taskpolicy -c
/// utility</c> does): there every class ends at the utility one's priority, with the role or without. A process that only
/// lacks the role still has its default class above the utility one, so a broken role fails these tests and does not skip them.
/// </summary>
public sealed class SchedulingClassFactAttribute : FactAttribute
{
    private static readonly string? _obstacle = Obstacle();

    public SchedulingClassFactAttribute()
    {
        Skip = _obstacle;
    }

    private static string? Obstacle()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return "The scheduling classes exist only on macOS.";
        }

        var normal = HostProcessScheduling.MeasureBasePriority(HostThreadQos.Default);
        var utility = HostProcessScheduling.MeasureBasePriority(HostThreadQos.Utility);
        return IsCapped(normal, utility)
            ? $"The test host was started with a ceiling on its scheduling classes (default {normal}, utility {utility})."
            : null;
    }

    /// <summary>A priority that could not be measured (-1) is no proof of a ceiling.</summary>
    internal static bool IsCapped(int normal, int utility) => normal > 0 && normal <= utility;
}

/// <summary>
/// The class a thread asked for says nothing: macOS confirms it and runs the thread at the default priority all the same
/// when the process has no application role. These read the priority the scheduler uses.
/// </summary>
[Collection(Role)]
public sealed class HostProcessSchedulingTests
{
    /// <summary>The tests that need the process's role, or take it away, run one after another.</summary>
    public const string Role = "application role";

    /// <summary>
    /// Measures with the role. A test of another collection that asks AppKit for a screen meanwhile takes it away, so a
    /// measurement that does not satisfy <paramref name="expected"/> is repeated.
    /// </summary>
    internal static T WithRole<T>(Func<T> measure, Func<T, bool> expected)
    {
        for (var attempt = 0; ; attempt++)
        {
            Assert.Equal(0, HostProcessScheduling.EnsureApplicationRole());
            var measured = measure();
            if (expected(measured) || attempt == 9)
            {
                return measured;
            }
        }
    }

    [Theory]
    [InlineData(null, true)]
    [InlineData("1", true)]
    [InlineData("0", false)]
    [InlineData(" 0 ", false)]
    public void OnlyZeroLeavesTheProcessWithoutARole(string? value, bool expected) =>
        Assert.Equal(expected, HostProcessScheduling.IsEnabled(value));

    [Theory]
    [InlineData(20, 20, true)] // taskpolicy -c utility, and GitHub's runner
    [InlineData(4, 4, true)] // taskpolicy -c background
    [InlineData(31, 20, false)] // with the role, and also without it
    [InlineData(-1, 20, false)]
    [InlineData(-1, -1, false)]
    public void OnlyACeilingSkipsTheTestsBelow(int normal, int utility, bool capped) =>
        Assert.Equal(capped, SchedulingClassFactAttribute.IsCapped(normal, utility));

    [SchedulingClassFact]
    public void WithARoleEveryClassGetsItsOwnPriority()
    {
        // Against each other: a test run started with nice has all of them lower.
        var (interactive, initiated, normal) = WithRole(static () => (
                HostProcessScheduling.MeasureBasePriority(HostThreadQos.UserInteractive),
                HostProcessScheduling.MeasureBasePriority(HostThreadQos.UserInitiated),
                HostProcessScheduling.MeasureBasePriority(HostThreadQos.Default)),
            static measured => measured.Item1 > measured.Item2 && measured.Item2 > measured.Item3);
        Assert.True(normal > 0, $"default {normal}");
        Assert.True(interactive > initiated, $"interactive {interactive}, initiated {initiated}");
        Assert.True(initiated > normal, $"initiated {initiated}, default {normal}");
    }

    // The roles of <mach/task_policy.h>. The one for no interface was taken for a role that is good enough.
    [Theory]
    [InlineData(0, true)] // unspecified
    [InlineData(1, false)] // the application in front
    [InlineData(2, false)] // another one with a window
    [InlineData(6, true)] // without an interface: what AppKit makes of a process without a window
    [InlineData(7, false)] // "default application", the one it takes
    public void ARoleWithoutEffectIsReplaced(int role, bool replaced) =>
        Assert.Equal(replaced, HostProcessScheduling.IgnoresClasses(role));

    [Theory]
    [InlineData(37, "[SCHED][INFO] game process: user-initiated threads run at priority 37.")]
    [InlineData(HostProcessScheduling.DefaultBasePriority, "[SCHED][WARN] macOS ignores the scheduling classes of the game process")]
    [InlineData(-1, "[SCHED][WARN] game process: the priority of its threads could not be measured")]
    public void TheLogTellsAnIgnoredClassFromOneItCouldNotMeasure(int priority, string expected) =>
        Assert.StartsWith(expected, HostProcessScheduling.Report("game", 0, priority));

    [SchedulingClassFact]
    public void AThreadItDidNotStartIsRaisedByName()
    {
        using var ready = new ManualResetEventSlim();
        using var raised = new ManualResetEventSlim();
        var before = 0;
        var after = 0;
        var service = new Thread(() =>
        {
            before = HostProcessScheduling.CurrentBasePriority();
            ready.Set();
            raised.Wait();
            after = HostProcessScheduling.CurrentBasePriority();
        })
        { IsBackground = true, Name = "sched-service-test" };
        service.Start();
        ready.Wait();
        var names = new HashSet<string> { "sched-service-test" };
        int first;
        try
        {
            first = HostProcessScheduling.RaiseThreads(names);
        }
        finally
        {
            raised.Set();
        }

        service.Join();
        Assert.Equal(1, first);
        Assert.True(after > before, $"before {before}, after {after}");
    }
}
