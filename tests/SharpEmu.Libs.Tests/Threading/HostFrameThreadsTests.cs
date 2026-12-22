// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Libs.Tests.Threading;

public sealed class HostFrameThreadsTests
{
    private static bool RunOnQosThread(Func<bool> body)
    {
        var result = false;
        Exception? failure = null;
        var thread = HostQosThread.TryStart("frame thread test", HostThreadQos.UserInteractive, 1024 * 1024, () =>
        {
            try
            {
                result = body();
            }
            catch (Exception exception)
            {
                failure = exception;
            }
        }, out var errno);
        Assert.True(thread is not null, $"errno={errno}");
        Assert.True(thread.Join(10_000));
        Assert.Null(failure);
        return result;
    }

    [Fact]
    public void TheSwitchMovesARegisteredThreadToRealTimeAndBack()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var live = LiveSwitches.FrameThreadPolicy;
        Assert.True(RunOnQosThread(() =>
        {
            live.SetNow((int)FrameThreadPolicy.Timeshare);
            using (HostFrameThreads.Enter("frame thread test"))
            {
                Assert.False(HostFrameThreads.IsCurrentThreadRealTime());
                live.SetNow((int)FrameThreadPolicy.RealTime);
                Assert.True(HostFrameThreads.IsCurrentThreadRealTime());
                live.SetNow((int)FrameThreadPolicy.Timeshare);
                Assert.False(HostFrameThreads.IsCurrentThreadRealTime());
            }

            // Not a frame thread any more: the switch leaves it alone.
            live.SetNow((int)FrameThreadPolicy.RealTime);
            Assert.False(HostFrameThreads.IsCurrentThreadRealTime());
            live.SetNow(live.Initial);
            return true;
        }));
    }

    [Fact]
    public void AThreadThatJoinsUnderRealTimeRunsUnderIt()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return;
        }

        var live = LiveSwitches.FrameThreadPolicy;
        live.SetNow((int)FrameThreadPolicy.RealTime);
        try
        {
            Assert.True(RunOnQosThread(static () =>
            {
                using var membership = HostFrameThreads.Enter("frame thread test");
                return HostFrameThreads.IsCurrentThreadRealTime();
            }));
        }
        finally
        {
            live.SetNow(live.Initial);
        }
    }

    [Fact]
    public void AScheduleCannotAskForTheQosClassBack()
    {
        Assert.Null(LiveSwitches.FrameThreadPolicy.Parse("qos"));
        Assert.Equal((int)FrameThreadPolicy.RealTime, LiveSwitches.FrameThreadPolicy.Parse("realtime"));
        Assert.Equal((int)FrameThreadPolicy.Timeshare, LiveSwitches.FrameThreadPolicy.Parse("timeshare"));
        Assert.Throws<InvalidOperationException>(() => LiveSwitches.ParseFrameThreadPolicyEnvironment("fast"));
    }

    [Theory]
    [InlineData(null, FrameThreadPolicy.RealTime)]
    [InlineData("", FrameThreadPolicy.RealTime)]
    [InlineData("realtime", FrameThreadPolicy.RealTime)]
    [InlineData("qos", FrameThreadPolicy.Qos)]
    [InlineData("0", FrameThreadPolicy.Qos)]
    [InlineData("timeshare", FrameThreadPolicy.Timeshare)]
    public void RealTimeIsThePolicyUnlessAnotherIsAskedFor(string? value, FrameThreadPolicy expected) =>
        Assert.Equal((int)expected, LiveSwitches.ParseFrameThreadPolicyEnvironment(value));
}
