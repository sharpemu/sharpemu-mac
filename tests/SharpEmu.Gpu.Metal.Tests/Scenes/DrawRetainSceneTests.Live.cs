// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// SHARPEMU_DRAW_RETAIN as a live switch (LiveSwitches.DrawRetain): changed at a frame boundary in the middle of the
/// frame plan, the scene renders every frame as a run in the new mode from the start does, and the new mode takes
/// effect at once (hits after off to on, comparisons after on to verify, no hits after on to off).
/// </summary>
public sealed partial class DrawRetainSceneTests
{
    private sealed class LiveMode : IDisposable
    {
        public LiveMode(DrawRetain.RetainMode mode)
        {
            // From a value other than the start's, so the commit to the start's runs the subscribers.
            LiveSwitches.DrawRetain.SetNow(mode == DrawRetain.RetainMode.Off ? 1 : 0);
            LiveSwitches.DrawRetain.SetNow((int)mode);
        }

        public void Dispose() => LiveSwitches.DrawRetain.SetNow(LiveSwitches.DrawRetain.Initial);
    }

    [Theory]
    [InlineData(DrawRetain.RetainMode.Off, DrawRetain.RetainMode.On)]
    [InlineData(DrawRetain.RetainMode.On, DrawRetain.RetainMode.Off)]
    [InlineData(DrawRetain.RetainMode.On, DrawRetain.RetainMode.Verify)]
    public void ALiveChangeAtAFrameBoundaryRendersAsTheNewModeFromTheStart(DrawRetain.RetainMode from, DrawRetain.RetainMode to)
    {
        if (EngineReplayOff)
        {
            return;
        }

        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        const int switchAt = 3;
        var reference = RenderFrames(to, out _, out _);
        var whole = RenderFrames(from, out _, out var wholeServed);
        var live = RenderFrames(from, out var counters, out var served, switchAt, to);
        Assert.Equal(reference.Count, live.Count);
        for (var frame = 0; frame < live.Count; frame++)
        {
            Assert.True(reference[frame].AsSpan().SequenceEqual(live[frame]),
                $"frame {frame}: {from} then {to} at frame {switchAt} renders other bytes than {to} from the start");
        }

        Output.WriteLine($"{from}->{to}: served={served} (whole run in {from}: {wholeServed}) verified={Count(counters, "verified")}");
        switch (to)
        {
            case DrawRetain.RetainMode.On:
                Assert.True(served > 0, "no draw was served from a retained capture after the change to on");
                break;
            case DrawRetain.RetainMode.Verify:
                Assert.True(Count(counters, "verified") > 0, "no retained draw was verified after the change to verify");
                Assert.True(served < wholeServed, $"verify still served draws after the change: {served} of {wholeServed}");
                break;
            default:
                Assert.True(served > 0, "no draw was served before the change to off");
                Assert.True(served < wholeServed, $"off still served draws after the change: {served} of {wholeServed}");
                break;
        }

        Assert.Equal(LiveSwitches.DrawRetain.Initial, LiveSwitches.DrawRetain.Value);
    }
}
