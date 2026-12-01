// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;
using SharpEmu.GUI.Controls;
using SharpEmu.Libs.Overlay;
using SkiaSharp;
using System.Diagnostics;

namespace SharpEmu.GUI;

// macOS: the sandbox refused the running game something (SandboxRunTracker decides when). The game keeps running, so
// instead of upstream's sheet and Windows balloon, the compile notice's banner, with a warning mark for its spinner,
// shows for a few seconds at the top right of the game's window, where trophy toasts appear. The details are in the
// console.
internal sealed class SandboxNotice : Window
{
    private const double WindowWidth = 620;
    private const double WindowHeight = 96;
    private const double FadeSeconds = 0.2;
    private const double ShowSeconds = 5;
    private const double PlaceSeconds = 0.5;

    private static SandboxNotice? _current;

    private readonly Func<int> _processId;
    private readonly string _text;
    private readonly SKColor _mark;
    private readonly OverlayPalette _palette = LauncherThemes.CurrentOverlayPalette();
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private readonly OverlaySurface _surface = new() { IsHitTestVisible = false };
    private double _time;
    private double _opacity;
    private double _placedAt = double.NegativeInfinity;
    private bool _closed;

    // Shows text for a few seconds, replacing a notice still on screen; processId names the emulator whose window it marks.
    public static void Show(string text, Func<int> processId)
    {
        _current?.Close();
        var notice = new SandboxNotice(text, processId);
        _current = notice;
        notice.Closed += (_, _) =>
        {
            if (ReferenceEquals(_current, notice))
            {
                _current = null;
            }
        };
        notice.Show();
        notice.Place();
        if (OperatingSystem.IsMacOS())
        {
            MacOverlayWindows.MakeOverlay(notice);
        }

        notice.RequestAnimationFrame(notice.OnFrame);
    }

    // Removes the notice at once, as when the emulator exits.
    public static void Dismiss() => _current?.Close();

    private SandboxNotice(string text, Func<int> processId)
    {
        _text = text;
        _processId = processId;
        _mark = LauncherThemes.Brush("WarningBrush") is ISolidColorBrush { Color: var color }
            ? new SKColor(color.R, color.G, color.B, color.A)
            : new SKColor(0xF5, 0xC4, 0x6E);
        Width = WindowWidth;
        Height = WindowHeight;
        CanResize = false;
        ShowInTaskbar = false;
        ShowActivated = false;
        Topmost = true;
        WindowDecorations = WindowDecorations.None;
        Background = Brushes.Transparent;
        TransparencyLevelHint = [WindowTransparencyLevel.Transparent];
        _surface.Paint = (canvas, size) => CompileNotice.Draw(canvas, (float)size.Width, _palette, _text, _opacity, _time, _mark);
        Content = _surface;
    }

    protected override void OnClosed(EventArgs e)
    {
        _closed = true;
        base.OnClosed(e);
    }

    private void OnFrame(TimeSpan _)
    {
        if (_closed)
        {
            return;
        }

        var now = _clock.Elapsed.TotalSeconds;
        var step = (now - _time) / FadeSeconds;
        _time = now;
        var leaving = now >= ShowSeconds;
        _opacity = Math.Clamp(_opacity + (leaving ? -step : step), 0, 1);
        if (leaving && _opacity == 0)
        {
            Close();
            return;
        }

        if (now - _placedAt >= PlaceSeconds)
        {
            Place();
        }

        _surface.InvalidateVisual();
        this.RequestAnimationFrame(OnFrame);
    }

    // The top right corner of the game's window, or of the screen when that window is not found.
    private void Place()
    {
        _placedAt = _time;
        var width = (int)(Width * RenderScaling);
        if (OperatingSystem.IsMacOS() && MacOverlayWindows.GameWindow(_processId(), RenderScaling) is { } game)
        {
            Position = new PixelPoint(game.Right - width, game.Y);
            return;
        }

        if (Screens.Primary is { } screen)
        {
            var area = screen.WorkingArea;
            Position = new PixelPoint(area.Right - width, area.Y);
        }
    }
}
