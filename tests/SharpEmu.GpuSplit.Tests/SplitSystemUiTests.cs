// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.GpuRemote;
using SharpEmu.HLE;
using SharpEmu.Libs.Overlay;
using SharpEmu.Libs.SystemUi;
using SharpEmu.Libs.VideoOut;
using Xunit;

namespace SharpEmu.GpuSplit.Tests;

/// <summary>Protocol 20: the pause menu and screenshots across the split, each new message round-tripped.</summary>
[Collection(SplitCollection.Name)]
public sealed class SplitSystemUiTests
{
    [MacOSFact]
    public void ACapturedFrameCrossesInPiecesAndAnswersTheRequest()
    {
        using var split = new InProcessSplit();
        var presenter = new FakePresenter();
        split.Host.SystemUiWindowSink.PresenterOverride = presenter;
        var target = new RecordingTarget();
        split.Session.UseSystemUiTarget(target);
        CapturedFrame? received = null;
        var calls = 0;
        void Callback(CapturedFrame? frame)
        {
            received = frame;
            calls++;
        }

        split.Session.SystemUi.RequestFrameCapture(Callback);
        Wait.Until(() => presenter.Requests == 1, "the capture request in the GPU process");
        // 640x360 BGRA takes many 64 KiB pieces on the 256 KiB B -> A ring.
        var pixels = Pattern(640 * 360 * 4);
        presenter.Answer(new CapturedFrame(pixels, 640, 360, IsHdr: true, SdrWhiteLevel: 2.5f));
        Wait.Until(() => calls == 1, "the captured frame in the guest process");
        Assert.NotNull(received);
        Assert.Equal((640, 360, true, 2.5f), (received!.Width, received.Height, received.IsHdr, received.SdrWhiteLevel));
        Assert.Equal(pixels, received.Pixels);
        Assert.True(pixels.Length > SplitSystemUiWindow.CapturedPiece * 4);

        // A capture the presenter cannot make is answered with no frame.
        split.Session.SystemUi.RequestFrameCapture(Callback);
        Wait.Until(() => presenter.Requests == 2, "the second request");
        presenter.Answer(null);
        Wait.Until(() => calls == 2, "the failed capture's answer");
        Assert.Null(received);
    }

    [MacOSFact]
    public void AFrameForACancelledRequestIsNotTakenForTheNextOne()
    {
        using var split = new InProcessSplit();
        var presenter = new FakePresenter();
        split.Host.SystemUiWindowSink.PresenterOverride = presenter;
        split.Session.UseSystemUiTarget(new RecordingTarget());
        var frames = new List<CapturedFrame?>();
        void Callback(CapturedFrame? frame) => frames.Add(frame);

        split.Session.SystemUi.RequestFrameCapture(Callback);
        Wait.Until(() => presenter.Requests == 1, "the first request");
        split.Session.SystemUi.CancelFrameCapture(Callback);
        Wait.Until(() => presenter.Cancels == 1, "the cancel");
        split.Session.SystemUi.RequestFrameCapture(Callback);
        Wait.Until(() => presenter.Requests == 2, "the second request");

        // The first request's frame (serial 1) arrives late: dropped. The second's is taken.
        split.Host.SystemUiWindowSink.SendCapturedFrame(new CapturedFrame(Pattern(64), 4, 4, false), serial: 1);
        split.Host.SystemUiWindowSink.SendCapturedFrame(new CapturedFrame(Pattern(64, 9), 4, 4, false), serial: 2);
        Wait.Until(() => frames.Count == 1, "the second request's frame");
        Thread.Sleep(50);
        Assert.Equal(Pattern(64, 9), Assert.Single(frames)!.Pixels);
    }

    [MacOSFact]
    public void ThePausedFrameCrossesAndClearsAndOpensTheWindowsMenuState()
    {
        using var split = new InProcessSplit();
        var presenter = new FakePresenter();
        split.Host.SystemUiWindowSink.PresenterOverride = presenter;
        split.Session.UseSystemUiTarget(new RecordingTarget());
        var pixels = Pattern(800 * 600 * 4, 3);

        split.Session.SystemUi.ShowPausedFrame(new PausedFrame(pixels, 800, 600, IsHdr: true));
        Wait.Until(() => presenter.Paused is not null, "the paused frame in the GPU process");
        Assert.Equal((800, 600, true), (presenter.Paused!.Width, presenter.Paused.Height, presenter.Paused.IsHdr));
        Assert.Equal(pixels, presenter.Paused.Pixels);
        Assert.True(split.Host.SystemUiWindowSink.IsMenuOpen);

        split.Session.SystemUi.ShowPausedFrame(null);
        Wait.Until(() => presenter.PausedCleared, "the paused frame's end");
        Assert.Null(presenter.Paused);
        Assert.False(split.Host.SystemUiWindowSink.IsMenuOpen);
    }

    [MacOSFact]
    public void TheWindowsKeysPointerStateAndScaleReachTheMenu()
    {
        using var split = new InProcessSplit();
        var target = new RecordingTarget();
        split.Session.UseSystemUiTarget(target);
        var sink = split.Host.SystemUiWindowSink;
        var fullscreen = true;
        var toggles = 0;
        sink.Attach(() => toggles++, () => fullscreen);

        sink.ToggleMenu();
        sink.TakeScreenshot(ScreenshotTrigger.Keyboard);
        sink.Pointer(SystemMenuPointer.Click, 10.5f, 20.25f, 1280, 720);
        sink.Pointer(SystemMenuPointer.WheelDown, 1, 2, 3, 4);
        sink.SetHostDisplayScale(2f);
        sink.Poll(0);
        Wait.Until(() => target.Events.Count == 5 && split.Session.SystemUi.IsFullscreen, "the window's events");
        Assert.Equal(
            ["toggle", "screenshot", "Click 10.5 20.25 1280 720", "WheelDown 1 2 3 4", "scale 2"],
            target.Events);
        Assert.Equal(PerfOverlay.Enabled, split.Session.SystemUi.PerformanceOverlayEnabled);

        // A state that did not change is not sent again; a change is.
        Wait.Until(() => Interlocked.Read(ref sink.WindowRecordsTaken) == Interlocked.Read(ref sink.WindowRecordsQueued), "the window's records written");
        var queued = Interlocked.Read(ref sink.WindowRecordsQueued);
        sink.Poll(0);
        Assert.Equal(queued, Interlocked.Read(ref sink.WindowRecordsQueued));
        fullscreen = false;
        sink.Poll(0);
        Wait.Until(() => !split.Session.SystemUi.IsFullscreen, "the windowed state");

        // The menu's fullscreen tile: the request runs on the window's own thread, at its next poll.
        split.Session.SystemUi.ToggleFullscreen();
        Assert.True(split.Session.SystemUi.IsFullscreen);
        Wait.Until(() =>
        {
            sink.Poll(0);
            return toggles == 1;
        }, "the window toggling fullscreen");
    }

    // Typed text and the display's refresh rate were still written to the ring by the window thread: a key typed into
    // a system dialog while A was not reading froze the window like the menu's records did.
    [MacOSFact]
    public void TypedTextAndTheRefreshRateWaitForAFullRingOffTheWindowThread()
    {
        using var split = new InProcessSplit();
        var sink = split.Host.SystemUiWindowSink;
        lock (split.Host.Writer.Gate)
        {
            var window = new Thread(() =>
            {
                split.Host.SendTypedText("a");
                split.Host.SendDisplayRefreshRate(60);
                split.Host.SendTypedText("b");
                split.Host.SendDisplayRefreshRate(120);
                split.Host.SendTypedText(new string('é', 5000));
            }) { IsBackground = true };
            window.Start();
            Wait.Until(() => !window.IsAlive, "the window thread back from typing while the ring is full");
            Wait.Until(() => Interlocked.Read(ref sink.WindowRecordsTaken) == 1, "the first record taken, its write waiting");
        }

        // Every typed piece arrives, in order; only the newest refresh rate does; long text is cut at a character.
        var cut = new string('é', SplitSystemUiWindow.MaxNoticeTextBytes / 2);
        Wait.Until(() => split.GuestSide.Notices.Contains((GpuSplitNotice.TypedText, cut)), "the last typed text");
        var typed = split.GuestSide.Notices.Where(notice => notice.Kind == GpuSplitNotice.TypedText).Select(notice => notice.Text).ToArray();
        Assert.Equal(["a", "b", cut], typed);
        var rates = split.GuestSide.Notices.Where(notice => notice.Kind == GpuSplitNotice.DisplayRefreshRate).Select(notice => notice.Text).ToArray();
        Assert.Equal(["120"], rates);
    }

    [MacOSFact]
    public void TheWindowThreadNeverWaitsOnAFullRingAndItsMenuRecordsArriveOnceInOrder()
    {
        using var split = new InProcessSplit();
        var target = new RecordingTarget();
        split.Session.UseSystemUiTarget(target);
        var sink = split.Host.SystemUiWindowSink;

        // Holding the ring writer's gate is what a full ring (A not reading while its menu is open) looks like.
        lock (split.Host.Writer.Gate)
        {
            var window = new Thread(() =>
            {
                sink.ToggleMenu();
                sink.Pointer(SystemMenuPointer.Move, 1, 1, 10, 10);
                sink.Pointer(SystemMenuPointer.Move, 2, 2, 10, 10);
                sink.Pointer(SystemMenuPointer.Click, 2, 2, 10, 10);
                sink.Pointer(SystemMenuPointer.Move, 3, 3, 10, 10);
                sink.Pointer(SystemMenuPointer.Move, 4, 4, 10, 10);
                sink.TakeScreenshot(ScreenshotTrigger.Keyboard);
                sink.SetHostDisplayScale(3f);
                sink.SetHostDisplayScale(2f);
                sink.ToggleMenu();
            }) { IsBackground = true };
            window.Start();
            // Before the fix the window thread wrote the toggle itself and waited here for the ring.
            Wait.Until(() => !window.IsAlive, "the window thread back from its events while the ring is full");
            Wait.Until(() => Interlocked.Read(ref sink.WindowRecordsTaken) == 1, "the first record taken, its write waiting");
            Assert.Empty(target.Events);
        }

        // Every key press, click and the last move before and after it arrive once, in order; the scale is the newest.
        Wait.Until(() => target.Events.Count == 7, "the window's records once the ring has room");
        Assert.Equal(
            ["toggle", "Move 2 2 10 10", "Click 2 2 10 10", "Move 4 4 10 10", "screenshot", "scale 2", "toggle"],
            target.Events);
        Wait.Until(() => Interlocked.Read(ref sink.WindowRecordsTaken) == 7, "the sender idle");
        Assert.Equal(7, Interlocked.Read(ref sink.WindowRecordsQueued));
        Assert.Equal(7, target.Events.Count);
    }

    [MacOSFact]
    public void TheWindowsRecordsNotWrittenWhenTheGuestProcessIsLostAreDroppedAndNoMoreAreQueued()
    {
        using var split = new InProcessSplit();
        var target = new RecordingTarget();
        split.Session.UseSystemUiTarget(target);
        var sink = split.Host.SystemUiWindowSink;

        lock (split.Host.Writer.Gate)
        {
            sink.ToggleMenu();
            sink.TakeScreenshot(ScreenshotTrigger.Keyboard);
            Wait.Until(() => Interlocked.Read(ref sink.WindowRecordsTaken) == 1, "the toggle taken, its write waiting");
            sink.PeerLost();
        }

        // The write in progress finishes; the screenshot behind it is dropped, and nothing made later is queued.
        Wait.Until(() => target.Events.Count == 1, "the toggle in the guest process");
        sink.ToggleMenu();
        Assert.Equal(2, Interlocked.Read(ref sink.WindowRecordsQueued));
        Assert.Equal(1, Interlocked.Read(ref sink.WindowRecordsTaken));
        Assert.Equal(["toggle"], target.Events);
    }

    [MacOSFact]
    public void LosingTheGpuProcessWhileTheMenuIsOpenReleasesTheGuestAndItsClock()
    {
        using var split = new InProcessSplit();
        var presenter = new FakePresenter();
        split.Host.SystemUiWindowSink.PresenterOverride = presenter;
        // A menu that holds the clock as SystemMenu does (Libs' SystemMenuTests prove the menu's own detach releases it;
        // SystemMenu reads the pad through the x64 host platform, which this arm64 test host cannot create).
        var menu = new HoldingMenu();
        split.Session.UseSystemUiTarget(menu);
        Assert.False(GuestClockHold.Paused);
        split.Session.SystemUi.Start();
        try
        {
            Wait.Until(() => ReferenceEquals(PresenterFrameCapture.Service, split.Session.SystemUi), "the seam");
            SystemUiTestAccess.Toggle(split.Session.SystemUi);
            Wait.Until(() => presenter.Requests == 1, "the menu's capture request");
            presenter.Answer(new CapturedFrame(Pattern(16 * 9 * 4), 16, 9, false));
            Wait.Until(() => menu.Open, "the open menu");
            Wait.Until(() => presenter.Paused is not null, "the backdrop in the GPU process");
            Assert.True(GuestClockHold.Paused);

            split.KillGpuSide();
            Wait.Until(() => split.GuestSide.LostReason is not null, "the loss report");
            Assert.False(menu.Open);
            Assert.True(menu.Detached);
            Assert.False(GuestClockHold.Paused);
            Assert.Null(PresenterFrameCapture.Service);
        }
        finally
        {
            menu.Detach();
        }
    }

    [MacOSFact]
    public void AMenuKeyArrivingAfterTheSessionEndedOpensNothing()
    {
        using var split = new InProcessSplit();
        var target = new RecordingTarget();
        split.Session.UseSystemUiTarget(target);
        split.Session.SystemUi.Dispose();

        // Before the fix a disposed session ran it inline: the menu opened, held the guest and nothing closed it.
        SystemUiTestAccess.Toggle(split.Session.SystemUi);
        split.Session.SystemUi.TakePointer(MemoryMarshal.AsBytes(new[] { new SystemMenuPointerMessage() }.AsSpan()));
        Assert.DoesNotContain("toggle", target.Events);
        Assert.Equal(2, split.Session.SystemUi.EventsDropped);
    }

    [MacOSFact]
    public void APausedFrameLetsOtherRecordsPassBetweenItsPieces()
    {
        using var split = new InProcessSplit();
        var presenter = new FakePresenter();
        split.Host.SystemUiWindowSink.PresenterOverride = presenter;
        split.Session.UseSystemUiTarget(new RecordingTarget());
        // 96 MiB: hundreds of pieces through the 1 MiB A -> B ring.
        var big = new PausedFrame(new byte[6144 * 4096 * 4], 6144, 4096, false);
        // The sender is held after its second piece, so the request below is made with the frame half sent however slow
        // this thread is; it must not wait for the rest of the frame.
        using var secondPieceSent = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        split.Session.SystemUi.AfterPausedPieceForTests = pieces =>
        {
            if (pieces == 2)
            {
                secondPieceSent.Set();
                release.Wait();
            }
        };
        var sender = Task.Run(() => split.Session.SystemUi.ShowPausedFrame(big));
        Assert.True(secondPieceSent.Wait(TimeSpan.FromSeconds(60)));
        split.Session.SystemUi.RequestFrameCapture(_ => { });
        try
        {
            Wait.Until(() => presenter.Requests == 1, "the capture request while the frame's sender is held");
        }
        finally
        {
            release.Set();
        }

        // Before the fix the request waited behind the whole frame (the shared outbound lock was held for all of it).
        Assert.False(presenter.PausedWhenRequested);
        Assert.True(sender.Wait(TimeSpan.FromSeconds(60)));
        Wait.Until(() => presenter.Paused is not null, "the whole paused frame");
        Assert.Equal((6144, 4096), (presenter.Paused!.Width, presenter.Paused.Height));
    }

    [MacOSFact]
    public void AMenuPollStuckPastTheDisposeWaitDetachesOnlyWhenItReturns()
    {
        using var split = new InProcessSplit();
        var target = new BlockingTarget();
        split.Session.UseSystemUiTarget(target);
        split.Session.SystemUi.Start();
        try
        {
            Assert.True(target.InPoll.Wait(TimeSpan.FromSeconds(10)));
            split.Session.SystemUi.Dispose();
            // Before the fix Dispose detached here, racing the menu thread still inside the menu.
            Assert.False(target.Detached);
        }
        finally
        {
            target.Release.Set();
        }

        Assert.True(split.Session.SystemUi.Finished.Wait(TimeSpan.FromSeconds(10)));
        Assert.True(target.Detached);
        Assert.False(target.DetachedDuringPoll);
        Assert.Null(PresenterFrameCapture.Service);
    }

    [MacOSFact]
    public void AGarbledCapturedFrameHeaderIsRefusedBeforeAnythingIsAllocated()
    {
        using var split = new InProcessSplit();
        var presenter = new FakePresenter();
        split.Host.SystemUiWindowSink.PresenterOverride = presenter;
        split.Session.UseSystemUiTarget(new RecordingTarget());
        CapturedFrame? answer = new(Array.Empty<byte>(), 0, 0, false);
        var calls = 0;
        split.Session.SystemUi.RequestFrameCapture(frame =>
        {
            answer = frame;
            calls++;
        });
        Wait.Until(() => presenter.Requests == 1, "the capture request");

        // Width * Height * 4 matches TotalBytes (almost 4 GiB): before the fix it was allocated on the ring thread.
        var header = new FramePieceMessage { Width = 32768, Height = 32767, TotalBytes = 32768u * 32767u * 4u, Serial = 1 };
        var payload = new byte[Unsafe.SizeOf<FramePieceMessage>() + 16];
        MemoryMarshal.Write(payload, in header);
        split.Session.SystemUi.TakeCapturedPiece(payload);
        Assert.Equal(1, calls);
        Assert.Null(answer);
        Assert.False(FramePieceMessage.IsValidFrame(header));
        Assert.True(FramePieceMessage.IsValidFrame(new FramePieceMessage { Width = 7680, Height = 4320, TotalBytes = 7680u * 4320u * 4u }));
    }

    [MacOSFact]
    public void APausedFrameThatCannotReachTheGpuProcessClosesTheMenu()
    {
        using var split = new InProcessSplit();
        var target = new RecordingTarget();
        split.Session.UseSystemUiTarget(target);
        split.Session.Writer.Close();

        // Before the fix the send failure was silent and the menu stayed open over a game B kept presenting.
        split.Session.SystemUi.ShowPausedFrame(new PausedFrame(Pattern(16 * 9 * 4), 16, 9, false));
        Assert.Equal(1, split.Session.SystemUi.PausedFramesFailed);
        Assert.Contains("close", target.Events);
    }

    private sealed class BlockingTarget : ISystemUiTarget
    {
        private volatile bool _polling;

        public ManualResetEventSlim InPoll { get; } = new(false);

        public ManualResetEventSlim Release { get; } = new(false);

        public volatile bool Detached;

        public volatile bool DetachedDuringPoll;

        public void Attach(ISystemMenuHost host)
        {
        }

        public void Detach()
        {
            DetachedDuringPoll |= _polling;
            Detached = true;
        }

        public void Poll(long timestamp)
        {
            _polling = true;
            InPoll.Set();
            Release.Wait();
            _polling = false;
        }

        public void ToggleMenu()
        {
        }

        public void CloseMenu()
        {
        }

        public void TakeScreenshot()
        {
        }

        public void Pointer(SystemMenuPointer action, float x, float y, float windowWidth, float windowHeight)
        {
        }

        public void SetHostDisplayScale(float scale)
        {
        }
    }

    private sealed class HoldingMenu : ISystemUiTarget
    {
        private readonly Action<CapturedFrame?> _captured;

        public HoldingMenu() => _captured = OnCaptured;

        public volatile bool Open;

        public volatile bool Detached;

        public void Attach(ISystemMenuHost host)
        {
        }

        public void Detach()
        {
            Detached = true;
            if (Open)
            {
                Open = false;
                PresenterFrameCapture.ShowPausedFrame(null);
                GuestClockHold.Resume();
            }
        }

        public void Poll(long timestamp)
        {
        }

        public void ToggleMenu() => PresenterFrameCapture.RequestFrameCapture(_captured);

        public void CloseMenu() => Detach();

        private void OnCaptured(CapturedFrame? frame)
        {
            GuestClockHold.Pause();
            Open = true;
            PresenterFrameCapture.ShowPausedFrame(new PausedFrame(frame!.Pixels, frame.Width, frame.Height, false));
        }

        public void TakeScreenshot()
        {
        }

        public void Pointer(SystemMenuPointer action, float x, float y, float windowWidth, float windowHeight)
        {
        }

        public void SetHostDisplayScale(float scale)
        {
        }
    }

    private static byte[] Pattern(int length, int seed = 1)
    {
        var bytes = new byte[length];
        for (var index = 0; index < bytes.Length; index++)
        {
            bytes[index] = (byte)(index * 7 + seed);
        }

        return bytes;
    }

    private sealed class RecordingTarget : ISystemUiTarget
    {
        public List<string> Events { get; } = [];

        public void Attach(ISystemMenuHost host) => Events.Add("attach");

        public void Detach() => Events.Add("detach");

        public void Poll(long timestamp)
        {
        }

        public void ToggleMenu() => Events.Add("toggle");

        public void CloseMenu() => Events.Add("close");

        public void TakeScreenshot() => Events.Add("screenshot");

        public void Pointer(SystemMenuPointer action, float x, float y, float windowWidth, float windowHeight) =>
            Events.Add(FormattableString.Invariant($"{action} {x} {y} {windowWidth} {windowHeight}"));

        public void SetHostDisplayScale(float scale) => Events.Add(FormattableString.Invariant($"scale {scale}"));
    }

    // The GPU process's presenter: records what the split asks of it.
    private sealed class FakePresenter : IPresenterFrameCapture
    {
        private Action<CapturedFrame?>? _callbacks;

        public int Requests { get; private set; }

        public int Cancels { get; private set; }

        public PausedFrame? Paused { get; private set; }

        public bool PausedCleared { get; private set; }

        public bool PausedWhenRequested { get; private set; }

        public void RequestFrameCapture(Action<CapturedFrame?> callback)
        {
            PausedWhenRequested = Paused is not null;
            _callbacks += callback;
            Requests++;
        }

        public void CancelFrameCapture(Action<CapturedFrame?> callback)
        {
            _callbacks -= callback;
            Cancels++;
        }

        public void ShowPausedFrame(PausedFrame? frame)
        {
            Paused = frame;
            PausedCleared = frame is null;
        }

        public void Answer(CapturedFrame? frame)
        {
            var callbacks = _callbacks;
            _callbacks = null;
            callbacks?.Invoke(frame);
        }
    }
}

internal static class SystemUiTestAccess
{
    // The menu's thread takes B's menu key as a notice; the same path here.
    public static void Toggle(SplitSystemUi systemUi) => systemUi.TakeNotice(GpuSplitNotice.ToggleSystemMenu, string.Empty);
}
