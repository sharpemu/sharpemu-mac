// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Libs.Tests.HLE;

/// <summary>
/// The class a thread asked for says nothing: macOS confirms it and runs the thread at the default priority all the same
/// when the process has no application role. These read the priority the scheduler uses.
/// </summary>
public sealed class HostProcessSchedulingTests
{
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

        Assert.Equal(0, HostProcessScheduling.EnsureApplicationRole());
        Assert.Equal(0, HostProcessScheduling.EnsureApplicationRole());
        var interactive = HostProcessScheduling.MeasureBasePriority(HostThreadQos.UserInteractive);
        var initiated = HostProcessScheduling.MeasureBasePriority(HostThreadQos.UserInitiated);
        var normal = HostProcessScheduling.MeasureBasePriority(HostThreadQos.Default);
        Assert.True(interactive > initiated, $"interactive {interactive}, initiated {initiated}");
        Assert.True(initiated > normal, $"initiated {initiated}, default {normal}");
        Assert.Equal(HostProcessScheduling.DefaultBasePriority, normal);
    }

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
        Assert.Equal(1, HostProcessScheduling.RaiseThreads(names));
        Assert.Equal(0, HostProcessScheduling.RaiseThreads(names));
        raised.Set();
        service.Join();
        Assert.Equal(HostProcessScheduling.DefaultBasePriority, before);
        Assert.True(after > HostProcessScheduling.MeasureBasePriority(HostThreadQos.UserInitiated), $"{after}");
    }
}
