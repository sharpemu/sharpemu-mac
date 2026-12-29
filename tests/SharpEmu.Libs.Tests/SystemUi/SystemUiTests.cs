// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE;
using SharpEmu.Libs.Overlay;
using SharpEmu.Libs.Pad;
using SharpEmu.Libs.SystemUi;
using SharpEmu.Libs.Tests.Kernel;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Platform.MacOS.Windowing;
using SkiaSharp;
using Xunit;

namespace SharpEmu.Libs.Tests.SystemUi;

/// <summary>
/// The pause menu and screenshots (upstream #1212 has no tests): the menu's states with a fake presenter and injected
/// pad and key state, the screenshot file, and the guest pause with its clock hold. The menu holds the guest clock, so
/// these run in the clock's collection.
/// </summary>
[Collection(GuestClockHoldCollection.Name)]
public sealed class SystemMenuTests : IDisposable
{
    private const int KeyEnter = 0x0D;
    private const int KeyEscape = 0x1B;
    private const int KeyRight = 0x27;

    private readonly FakePresenter _presenter = new();
    private readonly IPresenterFrameCapture? _previous;
    private int _quits;

    public SystemMenuTests()
    {
        _previous = PresenterFrameCapture.Service;
        SystemMenu.ResetForTests();
        PresenterFrameCapture.Service = _presenter;
        SystemMenu.PadStateSource = () => default(PadState) with { HostWindowFocused = true };
        SystemMenu.QuitRequested = () => _quits++;
        SystemMenu.AttachWindow(new FakeHost());
    }

    public void Dispose()
    {
        SystemMenu.ResetForTests();
        PresenterFrameCapture.Service = _previous;
    }

    [GuestExecutionFact]
    public void OpeningCapturesAFramePausesTheGuestAndItsClockAndClosingGivesBothBack()
    {
        Assert.False(GuestClockHold.Paused);
        SystemMenu.Toggle();
        Assert.True(SystemMenu.IsOpening);
        Assert.Equal(1, _presenter.Requests);
        Assert.False(SystemMenu.HoldsGuest);

        var source = new byte[] { 200, 100, 40, 7, 255, 255, 255, 0 };
        _presenter.Answer(new CapturedFrame(source, 2, 1, IsHdr: false));
        Assert.True(SystemMenu.IsOpen);
        Assert.True(SystemMenu.HoldsGuest);
        Assert.True(GuestClockHold.Paused);
        // The backdrop is the captured frame dimmed to a quarter, opaque.
        var paused = Assert.IsType<PausedFrame>(_presenter.Paused);
        Assert.Equal(new byte[] { 50, 25, 10, 255, 63, 63, 63, 255 }, paused.Pixels);
        Assert.Same(source, SystemMenu.FrozenFrame!.Pixels);

        SystemMenu.Toggle();
        Assert.False(SystemMenu.IsOpen);
        Assert.False(SystemMenu.HoldsGuest);
        Assert.False(GuestClockHold.Paused);
        Assert.Null(_presenter.Paused);
        Assert.True(_presenter.PausedCleared);
    }

    [GuestExecutionFact]
    public void AMenuWhoseCaptureNeverComesOpensOverThePlainBackdropAfterItsTimeout()
    {
        SystemMenu.Toggle();
        SystemMenu.Poll(Stopwatch.GetTimestamp() + Stopwatch.Frequency);
        Assert.True(SystemMenu.IsOpen);
        Assert.Equal(0, _presenter.Outstanding);
        var paused = Assert.IsType<PausedFrame>(_presenter.Paused);
        Assert.Equal((16, 9), (paused.Width, paused.Height));
        Assert.Null(SystemMenu.FrozenFrame);
    }

    [GuestExecutionFact]
    public void HoldingL1R1R3OpensTheMenuAndKeysMoveAndCloseIt()
    {
        SystemMenu.PadStateSource = () => default(PadState) with
        {
            HostWindowFocused = true,
            ControllerButtons = OrbisPadButton.L1 | OrbisPadButton.R1 | OrbisPadButton.R3,
        };
        // The hold starts 0.7 s in the past so the second poll is "now": the menu stamps its
        // opening time with the real clock, and a future poll time would expire it at once.
        var start = Stopwatch.GetTimestamp() - Stopwatch.Frequency * 7 / 10;
        SystemMenu.Poll(start);
        Assert.False(SystemMenu.IsOpening);
        SystemMenu.Poll(Stopwatch.GetTimestamp());
        Assert.True(SystemMenu.IsOpening);
        _presenter.Answer(null);
        Assert.True(SystemMenu.IsOpen);

        SystemMenu.PadStateSource = () => default(PadState) with { HostWindowFocused = true };
        SystemDialogInput.OnKeyDown(KeyRight);
        SystemMenu.Poll(Stopwatch.GetTimestamp());
        Assert.Equal(1, SystemMenu.Focus);
        SystemDialogInput.OnKeyDown(KeyEscape);
        SystemMenu.Poll(Stopwatch.GetTimestamp());
        Assert.False(SystemMenu.IsOpen);
        Assert.False(GuestClockHold.Paused);
    }

    [GuestExecutionFact]
    public void TheWindowGoingAwayDuringAQuitStillReleasesTheGuestAndItsClock()
    {
        SystemMenu.Toggle();
        _presenter.Answer(null);
        for (var index = 0; index < 5; index++)
        {
            SystemDialogInput.OnKeyDown(KeyRight);
        }

        SystemDialogInput.OnKeyDown(KeyEnter);
        SystemMenu.Poll(Stopwatch.GetTimestamp());
        Assert.True(SystemMenu.ConfirmingQuit);
        SystemDialogInput.OnKeyDown(KeyEnter);
        SystemMenu.Poll(Stopwatch.GetTimestamp());
        Assert.True(SystemMenu.IsQuitting);
        Assert.Equal(1, _quits);
        Assert.True(GuestClockHold.Paused);

        // Before the fix a quitting menu ignored the detach and left the guest held with its clock paused.
        SystemMenu.DetachWindow();
        Assert.False(SystemMenu.HoldsGuest);
        Assert.False(GuestClockHold.Paused);
        Assert.False(SystemDialogInput.MenuActive);
    }

    [GuestExecutionFact]
    public void ClosingWhileTheCaptureIsOutstandingWithdrawsIt()
    {
        SystemMenu.Toggle();
        Assert.Equal(1, _presenter.Outstanding);
        SystemMenu.Toggle();
        Assert.Equal(0, _presenter.Outstanding);
        Assert.False(SystemMenu.HoldsGuest);
    }

    [GuestExecutionFact]
    public void AScreenshotWithNoFrameIsReportedNotSavedAndTheNextOneAsksAgain()
    {
        _ = Screenshots.TakeCompletedForTests();
        Screenshots.Take(ScreenshotTrigger.Keyboard);
        Screenshots.Take(ScreenshotTrigger.Keyboard);
        Assert.Equal(1, _presenter.Requests);
        Assert.True(Screenshots.CapturePending);
        _presenter.Answer(null);
        Assert.False(Screenshots.CapturePending);
        var result = Assert.Single(Screenshots.TakeCompletedForTests());
        Assert.False(result.Saved);
        Screenshots.Take(ScreenshotTrigger.Controller);
        Assert.Equal(2, _presenter.Requests);
        _presenter.Answer(null);
        _ = Screenshots.TakeCompletedForTests();
    }

    private sealed class FakeHost : ISystemMenuHost
    {
        public void ToggleFullscreen() => IsFullscreen = !IsFullscreen;

        public bool IsFullscreen { get; private set; }

        public void TogglePerformanceOverlay() => PerformanceOverlayEnabled = !PerformanceOverlayEnabled;

        public bool PerformanceOverlayEnabled { get; private set; }
    }
}

[Collection(GuestClockHoldCollection.Name)]
public sealed class GuestExecutionPauseTests
{
    [Fact]
    public void GuestExecutionPauseHoldsTheClockOnceHoweverOftenItEngages()
    {
        GuestExecutionPause.Engage();
        GuestExecutionPause.Engage();
        Assert.True(GuestClockHold.Paused);
        GuestExecutionPause.Release();
        Assert.False(GuestClockHold.Paused);
        GuestExecutionPause.Release();
        Assert.False(GuestClockHold.Paused);
        Assert.False(GuestExecutionPause.IsEngaged);
    }

}

internal sealed class FakePresenter : IPresenterFrameCapture
{
    private Action<CapturedFrame?>? _callbacks;

    public int Requests { get; private set; }

    public int Outstanding => _callbacks?.GetInvocationList().Length ?? 0;

    public PausedFrame? Paused { get; private set; }

    public bool PausedCleared { get; private set; }

    public void RequestFrameCapture(Action<CapturedFrame?> callback)
    {
        _callbacks += callback;
        Requests++;
    }

    public void CancelFrameCapture(Action<CapturedFrame?> callback) => _callbacks -= callback;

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

public sealed class ScreenshotFileTests
{
    [Fact]
    public void AScreenshotIsAPngUnderTheTitlesFolderNamedByTimeWithASuffixWhenTaken()
    {
        var root = Path.Combine(Path.GetTempPath(), "sharpemu-shots-" + Guid.NewGuid().ToString("N"));
        try
        {
            var pixels = new byte[4 * 2 * 4];
            for (var offset = 0; offset < pixels.Length; offset += 4)
            {
                pixels[offset] = 10;
                pixels[offset + 1] = 20;
                pixels[offset + 2] = 30;
                pixels[offset + 3] = 255;
            }

            var frame = new CapturedFrame(pixels, 4, 2, false);
            var takenAt = new DateTime(2026, 12, 16, 9, 8, 7);
            var first = Screenshots.Write(frame, "PPSA0/1", takenAt, root);
            var second = Screenshots.Write(frame, "PPSA0/1", takenAt, root);
            Assert.True(first.Saved);
            Assert.Equal("PPSA0_1_2026-12-16_09-08-07.png", first.FileName);
            Assert.Equal("PPSA0_1_2026-12-16_09-08-07_2.png", second.FileName);
            var path = Path.Combine(root, "user", "screenshots", "PPSA0_1", first.FileName!);
            using var decoded = SKBitmap.Decode(path);
            Assert.Equal((4, 2), (decoded.Width, decoded.Height));
            Assert.Equal(new SKColor(30, 20, 10, 255), decoded.GetPixel(3, 1));
            Assert.NotNull(first.Thumbnail);
            first.Thumbnail!.Dispose();
            second.Thumbnail!.Dispose();

            // An HDR capture (PQ code values) is tone-mapped to SDR: PQ black stays black, a bright code is not.
            var hdr = new byte[] { 0, 0, 0, 255, 160, 160, 160, 255 };
            var tonemapped = Screenshots.Write(new CapturedFrame(hdr, 2, 1, true, 1f), "HDR", takenAt, root);
            using var hdrDecoded = SKBitmap.Decode(Path.Combine(root, "user", "screenshots", "HDR", tonemapped.FileName!));
            Assert.Equal(SKColors.Black, hdrDecoded.GetPixel(0, 0));
            Assert.True(hdrDecoded.GetPixel(1, 0).Red > 128);
            tonemapped.Thumbnail?.Dispose();
        }
        finally
        {
            if (Directory.Exists(root))
            {
                Directory.Delete(root, recursive: true);
            }
        }
    }
}

public sealed class SystemUiKeyTests
{
    [Fact]
    public void TheMenuKeyIsF6OnMacOSAndF3ElsewhereAndHintsNameTheRoutedKey()
    {
        Assert.Equal(6, SystemUiKeys.MenuFunctionKeyFor(macOS: true));
        Assert.Equal(3, SystemUiKeys.MenuFunctionKeyFor(macOS: false));
        Assert.Equal("F5", SystemUiKeys.ScreenshotKeyName);
        Assert.Equal("F12", SystemUiKeys.CaptureKeyName);
        if (OperatingSystem.IsMacOS())
        {
            Assert.Equal("F6", SystemUiKeys.MenuKeyName);
        }
    }

    [Fact]
    public void TheMacWindowRoutesTheSystemUiKeysAndLeavesThePerformanceOverlaysKeys()
    {
        // kVK_F1..kVK_F12.
        ushort[] codes = [0x7A, 0x78, 0x63, 0x76, 0x60, 0x61, 0x62, 0x64, 0x65, 0x6D, 0x67, 0x6F];
        for (var number = 1; number <= 12; number++)
        {
            Assert.Equal(codes[number - 1], MacSystemUiKeys.FunctionKeyCode(number));
        }

        Assert.Equal(MacSystemUiKeyAction.ToggleMenu,
            MacSystemUiKeys.Route(MacSystemUiKeys.FunctionKeyCode(SystemUiKeys.MenuFunctionKey), command: false));
        Assert.Equal(MacSystemUiKeyAction.Screenshot, MacSystemUiKeys.Route(0x60, command: false));
        Assert.Equal(MacSystemUiKeyAction.GpuCapture, MacSystemUiKeys.Route(0x6F, command: false));
        if (OperatingSystem.IsMacOS())
        {
            Assert.Equal(MacSystemUiKeyAction.ToggleMenu, MacSystemUiKeys.Route(0x61, command: false));
        }

        // F1-F4 stay with the performance overlay (toggle, preset, edit, pause); command chords with the menu bar.
        foreach (var code in codes[..4])
        {
            Assert.Equal(MacSystemUiKeyAction.None, MacSystemUiKeys.Route(code, command: false));
        }

        Assert.Equal(MacSystemUiKeyAction.None, MacSystemUiKeys.Route(0x61, command: true));
        Assert.Equal(MacSystemUiKeyAction.None, MacSystemUiKeys.Route(0x67, command: false));
    }
}

public sealed class OverlayLayerPainterTests
{
    [Fact]
    public void FramesKeepTheirLayersOrderAndALayerRegisteredLaterTakesNoOtherLayersFrame()
    {
        var game = new SolidLayer(new SKColor(10, 20, 30), order: 0);
        var menu = new SolidLayer(new SKColor(40, 50, 60), order: OverlayLayer.SystemOrder);
        OverlayLayer[] layers = [game, menu];
        var painter = new OverlayLayerPainter(() => layers);
        var first = Collect(painter, 320, 180);
        Assert.Equal([0, OverlayLayer.SystemOrder], first.Select(frame => frame.Order));
        Assert.NotEqual(first[0].Id, first[1].Id);

        // A layer inserted before both (its index takes the game layer's): the game layer keeps its own frame.
        var late = new SolidLayer(new SKColor(70, 80, 90), order: -5);
        layers = [late, game, menu];
        var second = Collect(painter, 320, 180);
        Assert.Equal(3, second.Count);
        Assert.Equal(new byte[] { 90, 80, 70, 255 }, second[0].Pixels[..4]);
        Assert.Same(first[0], second[1]);
        Assert.Same(first[1], second[2]);
    }

    [Fact]
    public void ThePausedPassCollectsTheSystemLayersOnlyAndKeepsTheOthersFrames()
    {
        var game = new SolidLayer(new SKColor(1, 2, 3), order: 0);
        var menu = new SolidLayer(new SKColor(4, 5, 6), order: OverlayLayer.SystemOrder + 10);
        var painter = new OverlayLayerPainter(() => [game, menu]);
        var all = Collect(painter, 320, 180);
        var system = Collect(painter, 320, 180, systemOnly: true);
        Assert.Same(all[1], Assert.Single(system));
        Assert.Same(all[0], Collect(painter, 320, 180)[0]);
    }

    [Fact]
    public void AGameLayerChangingMovesTheVersionButNotThePausedPresentationsSystemVersion()
    {
        var game = new SolidLayer(new SKColor(1, 2, 3), order: 0);
        var menu = new SolidLayer(new SKColor(4, 5, 6), order: OverlayLayer.SystemOrder) { Offset = 0 };
        var painter = new OverlayLayerPainter(() => [game, menu]);
        var version = painter.Version;
        var system = painter.SystemVersion;

        // Before the fix the paused presentation keyed on Version, so a game layer re-presented the paused frame.
        game.Visible = false;
        Assert.NotEqual(version, painter.Version);
        Assert.Equal(system, painter.SystemVersion);

        menu.Offset = -40;
        Assert.NotEqual(system, painter.SystemVersion);
    }

    [Fact]
    public void ASlidingLayerMovesWithoutARepaintAndIsClippedNotRefused()
    {
        var banner = new SolidLayer(new SKColor(9, 9, 9), order: OverlayLayer.SystemOrder) { Offset = 0 };
        var painter = new OverlayLayerPainter(() => [banner]);
        var still = Assert.Single(Collect(painter, 320, 180));
        var version = painter.Version;

        banner.Offset = 100;
        Assert.NotEqual(version, painter.Version);
        var moved = Assert.Single(Collect(painter, 320, 180));
        Assert.Same(still.Pixels, moved.Pixels);
        Assert.Equal(still.Left + 100, moved.DrawLeft);
        // Bounds 60..260 moved 100 right: 160..360 on a 320 surface, drawn clipped to 160..320.
        Assert.True(moved.Fits(320, 180));
        Assert.Equal((160, 160), moved.VisibleColumns(320));

        banner.Offset = 400;
        var gone = Assert.Single(Collect(painter, 320, 180));
        Assert.False(gone.Fits(320, 180));
        Assert.Equal(0, gone.VisibleColumns(320).Width);
    }

    [Fact]
    public void TheRegistryInsertsALayerAfterThoseOfItsOrderAndGivesEachAnId()
    {
        var low = OverlayLayers.Register(new SolidLayer(SKColors.Red, order: -1000) { Visible = false });
        var high = OverlayLayers.Register(new SolidLayer(SKColors.Red, order: 1000) { Visible = false });
        var snapshot = OverlayLayers.Snapshot();
        Assert.True(Array.IndexOf(snapshot, low) < Array.IndexOf(snapshot, high));
        Assert.True(low.LayerId > 0);
        Assert.True(high.LayerId > low.LayerId);
    }

    private static List<OverlayLayerFrame> Collect(IOverlayLayerSource source, int width, int height, bool systemOnly = false)
    {
        var frames = new List<OverlayLayerFrame>();
        source.Collect(width, height, frames, systemOnly);
        return frames;
    }

    private sealed class SolidLayer(SKColor color, int order) : OverlayLayer
    {
        public bool Visible { get; set; } = true;

        public int Offset { get; set; }

        public override int Order => order;

        internal override int HorizontalOffset => Offset;

        public override bool IsVisible => Visible;

        public override SKRectI Bounds(int surfaceWidth, int surfaceHeight) => Centered(surfaceWidth, surfaceHeight, 200, 100);

        public override int Render(SKCanvas canvas, int width, int height, float unit)
        {
            canvas.Clear(color);
            return height;
        }
    }
}
