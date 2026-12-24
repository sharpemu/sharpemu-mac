// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Libs.Tests.HLE;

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

    [Fact]
    public void WithARoleEveryClassGetsItsOwnPriority()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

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

    [Fact]
    public void AThreadItDidNotStartIsRaisedByName()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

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
