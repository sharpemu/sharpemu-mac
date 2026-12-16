// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using SharpEmu.Libs.Pad;
using SharpEmu.Libs.Psml;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Libs.VideoOut.Overlay;
using SharpEmu.Platform.MacOS.Input;

using SharpEmu.Libs.SystemUi;

namespace SharpEmu.Platform.MacOS.Windowing;

/// <summary>
/// The macOS presentation window: a native NSWindow with a layer-hosting NSView
/// backed by a CAMetalLayer, native keyboard handling, and GameController
/// gamepads. No SDL, no toolkit — AppKit, QuartzCore and GameController only.
/// </summary>
/// <remarks>
/// <para><b>Threading.</b> AppKit demands the process main thread, which is why
/// the CLI parks the real main thread in <c>HostMainThread.Pump</c> and runs
/// emulation on a worker. The Metal presenter posts <see cref="Run"/> onto that
/// pump, so this loop <i>is</i> the main thread: it drains NSApp's event queue
/// with <c>-nextEventMatchingMask:untilDate:inMode:dequeue:</c> and an
/// already-past date (never blocking), then renders, exactly matching the cadence
/// the SDL host window provided. Draining events through
/// <c>nextEventMatchingMask:</c> also spins the run loop in the default mode, so
/// main-queue work — including GameController's connect/disconnect delivery and
/// the fullscreen-transition animations — is serviced without a second thread.</para>
///
/// <para><b>Fullscreen.</b> Both <see cref="HostWindowMode.Borderless"/> and
/// <see cref="HostWindowMode.ExclusiveFullscreen"/> map onto AppKit's native
/// fullscreen (<c>-toggleFullScreen:</c>). macOS has no supported exclusive
/// display mode for a CAMetalLayer — <c>CGDisplayCapture</c> predates the modern
/// compositor and does not combine with layer-backed presentation — while native
/// fullscreen already gives a dedicated Space, a display-sized drawable and Core
/// Animation's direct-to-display path, which is as close to both as the platform
/// offers. The consequence is that <c>HostVideoOptions.RefreshRate</c> is not
/// applied on macOS: the window follows the display's current mode.</para>
///
/// <para><b>No Objective-C subclassing.</b> Window close, focus, resize and
/// backing-scale changes are read from the window each tick instead of through an
/// NSWindowDelegate, and key events are inspected before being forwarded to
/// <c>-[NSApp sendEvent:]</c>. That keeps the whole file free of
/// <c>objc_allocateClassPair</c> and of managed function pointers AppKit could
/// call on an unexpected thread.</para>
/// </remarks>
[SupportedOSPlatform("macos")]
public sealed class MacHostWindow : IMetalHostWindow
{
    // NSWindowStyleMask
    private const nuint StyleBorderless = 0;
    private const nuint StyleTitled = 1 << 0;
    private const nuint StyleClosable = 1 << 1;
    private const nuint StyleMiniaturizable = 1 << 2;
    private const nuint StyleResizable = 1 << 3;
    private const nuint StyleFullScreen = 1 << 14;
    private const nuint StyleWindowed = StyleTitled | StyleClosable | StyleMiniaturizable | StyleResizable;

    private const nuint BackingStoreBuffered = 2;
    private const nuint ActivationPolicyRegular = 0;

    // NSEventType
    private const nuint EventLeftMouseDown = 1;
    private const nuint EventLeftMouseUp = 2;
    private const nuint EventRightMouseDown = 3;
    private const nuint EventRightMouseUp = 4;
    private const nuint EventMouseMoved = 5;
    private const nuint EventLeftMouseDragged = 6;
    private const nuint EventRightMouseDragged = 7;
    private const nuint EventMouseExited = 9;
    private const nuint EventScrollWheel = 22;
    private const nuint EventKeyDown = 10;
    private const nuint EventKeyUp = 11;
    private const nuint EventFlagsChanged = 12;
    private const nuint EventOtherMouseDown = 25;
    private const nuint EventOtherMouseUp = 26;
    private const nuint EventOtherMouseDragged = 27;

    // NSEventModifierFlags
    private const nuint ModifierShift = 1 << 17;
    private const nuint ModifierControl = 1 << 18;
    private const nuint ModifierOption = 1 << 19;
    private const nuint ModifierCommand = 1 << 20;

    private const ulong EventMaskAny = ulong.MaxValue;

    private static readonly long CursorHideDelayTicks = 2 * Stopwatch.Frequency;

    private readonly HostVideoOptions _options;
    private readonly Action? _toggleBackendHud;
    private readonly nint _defaultRunLoopMode;
    private readonly MacGameControllerGamepad _gamepad = new();
    private readonly MouseCaptureController _mouseCapture;
    // Each Caps Lock toggle is a press held for about two frames at 30 fps, then released by the window's pass.
    private readonly MacCapsLockPulse _capsLock = new(Stopwatch.Frequency / 15);
    private nint _processInfo;
    private double _eventUptime;
    private long _eventTicks;
    private double _heldSinceUptime = double.PositiveInfinity;

    private nint _application;
    private nint _window;
    private nint _view;
    private nint _metalLayer;
    private nint _distantPast;

    private int _closeRequested;
    private bool _closedByUser;
    private bool _fullscreen;
    private readonly MacWindowActivation _activation = MacWindowActivation.FromEnvironment();
    private bool _focused;
    private bool _cursorVisible = true;
    private long _cursorHideDeadline;
    private bool _surfaceRestorePending = true;
    private bool _surfaceWasUnavailable;
    private bool _disposed;
    private double _contentsScale;
    private MacSize _layerSize;
    private string _baseTitle;
    private string _titleSummary = string.Empty;
    private nint _refreshScreen;
    private long _refreshCheckedAt;
    private bool _refreshUnsupportedReported;
    private static readonly long RefreshRecheckTicks = Stopwatch.Frequency / 2;

    /// <summary>Creates and shows the window, wiring input into the host seam.</summary>
    public MacHostWindow(string title, HostVideoOptions options, Action? toggleBackendHud = null)
    {
        _options = options.Normalize();
        _toggleBackendHud = toggleBackendHud;
        _baseTitle = title;
        _focused = _activation.StartsFocused;
        // Immersive keyboard and mouse (upstream #1244): the window holds the cursor while the game side wants it.
        _mouseCapture = new MouseCaptureController(HoldCursor, FreeCursor, captured => InputWindow.Sink.SetCaptured(captured));

        NativeLibrary.Load(MacObjC.AppKitFramework);
        NativeLibrary.Load(MacObjC.QuartzCoreFramework);
        _defaultRunLoopMode = MacObjC.RetainedNsString("kCFRunLoopDefaultMode");

        var pool = MacObjC.objc_autoreleasePoolPush();
        try
        {
            SetUpApplication();
            CreateWindow();
            PublishScreenRefreshRate(force: true);
            PerfOverlay.Configure(_options);
            // The pause menu and screenshots (upstream #1212): in the guest process under the split, here otherwise.
            SystemUiWindow.Attach(ToggleFullscreen, () => _fullscreen);
            SystemUiWindow.SetHostDisplayScale((float)ContentsScale);
            ApplyConfiguredMode(_activation.OpeningMode(_options.WindowMode));
            HostWindowInput.Connect(_gamepad);
            // The launch's mouse settings (in the guest process under the split, here otherwise).
            InputWindow.Sink.Attach();
            _gamepad.Poll();
            Console.Error.WriteLine(
                $"[LOADER][INFO] AppKit window ready: mode={_options.WindowMode} " +
                $"size={_options.Width}x{_options.Height} display={_options.DisplayIndex} " +
                $"scale={_contentsScale:F2} background={(_activation.Background ? 1 : 0)}");
        }
        finally
        {
            MacObjC.objc_autoreleasePoolPop(pool);
        }
    }

    /// <summary>Drawable pixels per logical point; 1 until the layer has a scale.</summary>
    public double ContentsScale => _contentsScale <= 0 ? 1.0 : _contentsScale;

    public (int Width, int Height) PixelSize
    {
        get
        {
            var scale = _contentsScale <= 0 ? 1.0 : _contentsScale;
            return (
                Math.Max((int)Math.Round(_layerSize.Width * scale), 1),
                Math.Max((int)Math.Round(_layerSize.Height * scale), 1));
        }
    }

    public bool IsMinimized =>
        _window != 0 && MacObjC.SendBool(_window, MacObjC.Selector("isMiniaturized"));

    public bool ClosedByUser => _closedByUser;

    public nint CreateMetalLayer() => _metalLayer;

    public (double Current, double Potential) EdrHeadroom
    {
        get
        {
            var screen = _window == 0 ? 0 : MacObjC.Send(_window, MacObjC.Selector("screen"));
            if (screen == 0)
            {
                screen = MacObjC.Send(MacObjC.Class("NSScreen"), MacObjC.Selector("mainScreen"));
            }

            if (screen == 0)
            {
                return (1.0, 1.0);
            }

            var current = Math.Max(1.0, MacObjC.SendDouble(
                screen, MacObjC.Selector("maximumExtendedDynamicRangeColorComponentValue")));
            // macOS 10.15+; before it the current value is all there is.
            var potentialSelector = MacObjC.Selector("maximumPotentialExtendedDynamicRangeColorComponentValue");
            var potential = MacObjC.SendBool(screen, MacObjC.Selector("respondsToSelector:"), potentialSelector)
                ? MacObjC.SendDouble(screen, potentialSelector)
                : current;
            return (current, Math.Max(current, potential));
        }
    }

    public bool ConsumeSurfaceRestore()
    {
        var pending = _surfaceRestorePending;
        _surfaceRestorePending = false;
        return pending;
    }

    public void SetTitle(string title)
    {
        _baseTitle = title;
        ApplyWindowTitle();
    }

    public void Close() => Volatile.Write(ref _closeRequested, 1);

    /// <summary>
    /// Formats the window title. RenderDoc has no macOS capture path, so unlike
    /// the SDL window there is never a capture hint to append.
    /// </summary>
    internal static string FormatWindowTitle(string title, string summary = "") =>
        string.IsNullOrEmpty(summary) ? title : $"{title} · {summary}";

    public void Run(Action initialize, Action<double> render, Action closing, Action? idle = null)
    {
        initialize();
        var timer = Stopwatch.StartNew();
        var last = timer.Elapsed.TotalSeconds;
        try
        {
            while (Volatile.Read(ref _closeRequested) == 0)
            {
                var pool = MacObjC.objc_autoreleasePoolPush();
                try
                {
                    PumpEvents();
                    RefreshOverlayTitle();
                    SyncWindowState();
                    if (Volatile.Read(ref _closeRequested) != 0)
                    {
                        break;
                    }

                    UpdateMouseCapture();
                    ReleaseCapsLockWhenDue();
                    UpdateCursorAutoHide();
                    _gamepad.Poll();
                    SystemUiWindow.Poll(Stopwatch.GetTimestamp());
                    InputWindow.Sink.Poll(Stopwatch.GetTimestamp());
                }
                finally
                {
                    MacObjC.objc_autoreleasePoolPop(pool);
                }

                var now = timer.Elapsed.TotalSeconds;
                render(now - last);
                last = now;
                if (IsMinimized)
                {
                    Thread.Sleep(10);
                }
                else
                {
                    idle?.Invoke();
                }
            }
        }
        finally
        {
            // The cursor is never left held behind a closing window.
            _mouseCapture.Close();
            closing();
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        var pool = MacObjC.objc_autoreleasePoolPush();
        try
        {
            // The menu closes with its window: the guest's pause and clock hold end here, not after the process.
            SystemUiWindow.Detach();
            PerfOverlay.Shutdown();
            _mouseCapture.Close();
            SetCursorVisible(true);
            HostWindowInput.Disconnect();
            _gamepad.Dispose();
            if (_window != 0)
            {
                MacObjC.SendVoid(_window, MacObjC.Selector("orderOut:"), 0);
                MacObjC.SendVoid(_window, MacObjC.Selector("close"));
                MacObjC.Release(_window);
                _window = 0;
            }

            MacObjC.Release(_view);
            _view = 0;
            MacObjC.Release(_metalLayer);
            _metalLayer = 0;
        }
        finally
        {
            MacObjC.objc_autoreleasePoolPop(pool);
        }
    }

    // ---- Setup ----

    private void SetUpApplication()
    {
        _application = MacObjC.Send(MacObjC.Class("NSApplication"), MacObjC.Selector("sharedApplication"));
        if (_application == 0)
        {
            throw new InvalidOperationException("NSApplication is unavailable.");
        }

        MacObjC.SendBool(
            _application,
            MacObjC.Selector("setActivationPolicy:"),
            (nint)ActivationPolicyRegular);
        BuildMenuBar();
        // finishLaunching rather than run: the loop below owns event dispatch.
        MacObjC.SendVoid(_application, MacObjC.Selector("finishLaunching"));
        // SHARPEMU_WINDOW_BACKGROUND=1: an automated run never takes the frontmost app from the person using the Mac.
        if (_activation.ActivatesApplication)
        {
            MacObjC.SendVoidBool(_application, MacObjC.Selector("activateIgnoringOtherApps:"), true);
        }
        _distantPast = MacObjC.Send(
            MacObjC.Send(MacObjC.Class("NSDate"), MacObjC.Selector("distantPast")),
            MacObjC.Selector("retain"));
        SetApplicationIcon();
    }

    /// <summary>
    /// A minimal menu bar so the app behaves like a real macOS app: without a
    /// main menu the Dock shows no application menu at all. Quit is wired to
    /// <c>-performClose:</c> so clicking it shuts the emulator down through the
    /// same window-closed path as the red button; Cmd+Q is additionally
    /// intercepted in <see cref="HandleKeyEvent"/> so it also works while the
    /// window is in fullscreen and cannot be "closed" by the responder chain.
    /// </summary>
    private void BuildMenuBar()
    {
        var mainMenu = MacObjC.Send(
            MacObjC.Send(MacObjC.Class("NSMenu"), MacObjC.Selector("alloc")),
            MacObjC.Selector("init"));
        var appItem = MacObjC.Send(
            MacObjC.Send(MacObjC.Class("NSMenuItem"), MacObjC.Selector("alloc")),
            MacObjC.Selector("init"));
        MacObjC.SendVoid(mainMenu, MacObjC.Selector("addItem:"), appItem);

        var appMenu = MacObjC.Send(
            MacObjC.Send(MacObjC.Class("NSMenu"), MacObjC.Selector("alloc")),
            MacObjC.Selector("init"));
        // Control+Command+F is the system-standard fullscreen chord.
        AddMenuItem(appMenu, "Enter Full Screen", "toggleFullScreen:", "f", ModifierControl | ModifierCommand);
        AddMenuItem(appMenu, "Quit SharpEmu", "performClose:", "q", ModifierCommand);
        MacObjC.SendVoid(appItem, MacObjC.Selector("setSubmenu:"), appMenu);
        MacObjC.SendVoid(_application, MacObjC.Selector("setMainMenu:"), mainMenu);
        MacObjC.Release(appMenu);
        MacObjC.Release(appItem);
        MacObjC.Release(mainMenu);
    }

    private static void AddMenuItem(
        nint menu,
        string title,
        string action,
        string keyEquivalent,
        nuint modifierMask)
    {
        var item = MacObjC.Send(
            MacObjC.Send(MacObjC.Class("NSMenuItem"), MacObjC.Selector("alloc")),
            MacObjC.Selector("initWithTitle:action:keyEquivalent:"),
            MacObjC.NsString(title),
            MacObjC.Selector(action),
            MacObjC.NsString(keyEquivalent));
        if (item == 0)
        {
            return;
        }

        MacObjC.SendVoidUInt(item, MacObjC.Selector("setKeyEquivalentModifierMask:"), modifierMask);
        MacObjC.SendVoid(menu, MacObjC.Selector("addItem:"), item);
        MacObjC.Release(item);
    }

    /// <summary>
    /// Uses the mounted title's own icon as the Dock icon when there is one.
    /// The path mirrors <c>PngSplashLoader</c>'s (app0/sce_sys/icon0.png) but
    /// hands the file straight to NSImage instead of decoding it here.
    /// </summary>
    private void SetApplicationIcon()
    {
        try
        {
            var app0Root = Environment.GetEnvironmentVariable("SHARPEMU_APP0_DIR");
            if (string.IsNullOrWhiteSpace(app0Root))
            {
                return;
            }

            var path = Path.Combine(app0Root, "sce_sys", "icon0.png");
            if (!File.Exists(path))
            {
                return;
            }

            var image = MacObjC.Send(
                MacObjC.Send(MacObjC.Class("NSImage"), MacObjC.Selector("alloc")),
                MacObjC.Selector("initWithContentsOfFile:"),
                MacObjC.NsString(path));
            if (image == 0)
            {
                return;
            }

            MacObjC.SendVoid(_application, MacObjC.Selector("setApplicationIconImage:"), image);
            MacObjC.Release(image);
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"[LOADER][WARN] Application icon could not be set: {exception.Message}");
        }
    }

    private void CreateWindow()
    {
        var screen = GetConfiguredScreen();
        var frame = CenteredFrame(screen, _options.Width, _options.Height);
        _window = MacObjC.SendInitWindow(
            MacObjC.Send(MacObjC.Class("NSWindow"), MacObjC.Selector("alloc")),
            MacObjC.Selector("initWithContentRect:styleMask:backing:defer:"),
            frame,
            StyleWindowed,
            BackingStoreBuffered,
            false);
        if (_window == 0)
        {
            throw new InvalidOperationException("NSWindow creation failed.");
        }

        // Without this AppKit frees the window when the user closes it, and the
        // loop would then message a dangling pointer on its way out.
        MacObjC.SendVoidBool(_window, MacObjC.Selector("setReleasedWhenClosed:"), false);
        MacObjC.SendVoidBool(_window, MacObjC.Selector("setAcceptsMouseMovedEvents:"), true);
        MacObjC.SendVoidBool(_window, MacObjC.Selector("setRestorable:"), false);
        ApplyWindowTitle();

        var contentRect = new MacRect(0, 0, _options.Width, _options.Height);
        _view = MacObjC.SendInitWithFrame(
            MacObjC.Send(MacObjC.Class("NSView"), MacObjC.Selector("alloc")),
            MacObjC.Selector("initWithFrame:"),
            contentRect);
        if (_view == 0)
        {
            throw new InvalidOperationException("NSView creation failed.");
        }

        _metalLayer = MacObjC.Send(
            MacObjC.Send(MacObjC.Class("CAMetalLayer"), MacObjC.Selector("alloc")),
            MacObjC.Selector("init"));
        if (_metalLayer == 0)
        {
            throw new InvalidOperationException("CAMetalLayer creation failed.");
        }

        // Layer-hosting (layer set before wantsLayer) rather than layer-backed:
        // AppKit then leaves the CAMetalLayer's geometry and contentsScale to us,
        // which is what lets SyncWindowState drive drawableSize deterministically.
        MacObjC.SendVoidRect(_metalLayer, MacObjC.Selector("setFrame:"), contentRect);
        MacObjC.SendVoid(_view, MacObjC.Selector("setLayer:"), _metalLayer);
        MacObjC.SendVoidBool(_view, MacObjC.Selector("setWantsLayer:"), true);
        MacObjC.SendVoid(_window, MacObjC.Selector("setContentView:"), _view);
        MacObjC.SendVoid(_window, MacObjC.Selector("makeFirstResponder:"), _view);
        // In background mode the window is still ordered in (visible, so it presents and SyncWindowState does not read
        // it as closed) but behind every other window and never key.
        MacObjC.SendVoid(
            _window,
            MacObjC.Selector(_activation.OrdersFrontAsKey ? "makeKeyAndOrderFront:" : "orderBack:"),
            0);
        SyncLayerGeometry(force: true);
    }

    private void ApplyWindowTitle()
    {
        if (_window == 0)
        {
            return;
        }

        MacObjC.SendVoid(
            _window,
            MacObjC.Selector("setTitle:"),
            MacObjC.NsString(FormatWindowTitle(_baseTitle, _titleSummary)));
    }

    private void RefreshOverlayTitle()
    {
        var summary = PerfOverlay.GetTitleBarSummary();
        if (_titleSummary != summary)
        {
            _titleSummary = summary;
            ApplyWindowTitle();
        }
    }

    // ---- Displays ----

    private nint GetConfiguredScreen()
    {
        var screens = MacObjC.Send(MacObjC.Class("NSScreen"), MacObjC.Selector("screens"));
        var count = MacObjC.ArrayCount(screens);
        if (count == 0)
        {
            return MacObjC.Send(MacObjC.Class("NSScreen"), MacObjC.Selector("mainScreen"));
        }

        var index = (nuint)Math.Clamp(_options.DisplayIndex, 0, (int)count - 1);
        return MacObjC.ArrayObjectAt(screens, index);
    }

    private static MacRect CenteredFrame(nint screen, int width, int height)
    {
        if (screen == 0)
        {
            return new MacRect(0, 0, width, height);
        }

        // Whole-point origins only: a half-point frame makes AppKit round the
        // content view up by a point, which shows up as an off-by-one drawable
        // (1442 instead of 1440 rows at 2x).
        var visible = MacObjC.SendRect(screen, MacObjC.Selector("visibleFrame"));
        return new MacRect(
            Math.Round(visible.Origin.X + Math.Max(0, (visible.Size.Width - width) / 2)),
            Math.Round(visible.Origin.Y + Math.Max(0, (visible.Size.Height - height) / 2)),
            width,
            height);
    }

    // ---- Per-tick window state ----

    /// <summary>
    /// Polls the window for everything an NSWindowDelegate would have pushed:
    /// user close, key-window focus, content resize and backing-scale change.
    /// </summary>
    private void SyncWindowState()
    {
        if (_window == 0)
        {
            return;
        }

        // -[NSWindow isVisible] also reports NO while the window is in the Dock
        // or the whole app is hidden (Cmd+H), neither of which is a close; only
        // a genuinely gone window ends the session.
        var visible = MacObjC.SendBool(_window, MacObjC.Selector("isVisible"));
        var miniaturized = MacObjC.SendBool(_window, MacObjC.Selector("isMiniaturized"));
        var hidden = MacObjC.SendBool(_application, MacObjC.Selector("isHidden"));
        var unavailable = !visible || miniaturized || hidden;
        if (_surfaceWasUnavailable && !unavailable) _surfaceRestorePending = true;
        _surfaceWasUnavailable = unavailable;
        if (!visible && !miniaturized && !hidden)
        {
            RequestUserClose();
            return;
        }

        var focused = MacObjC.SendBool(_window, MacObjC.Selector("isKeyWindow"));
        if (focused != _focused)
        {
            _focused = focused;
            UpdateCursorVisibility();
            MacFocusInput.Changed(focused, focused ? MacModifierKeys.CurrentFlags() : 0);
        }

        var nativeFullscreen = (MacObjC.SendUInt(_window, MacObjC.Selector("styleMask")) & StyleFullScreen) != 0;
        if (nativeFullscreen != _fullscreen)
        {
            _fullscreen = nativeFullscreen;
            UpdateCursorVisibility();
            _surfaceRestorePending = true;
        }

        SyncLayerGeometry(force: false);
        PublishScreenRefreshRate(force: false);
    }

    /// <summary>
    /// Publishes the highest refresh rate of the screen the window is on (HostVideoHost.PublishDisplayRefreshRate), so
    /// the video-out exports offer the 119.88 Hz mode only on a screen that shows it. Read again when the window moves
    /// to another screen, and every half second for a change of the screen's own mode (System Settings, ProMotion
    /// turned off); the polled window has no delegate to be told.
    /// </summary>
    private void PublishScreenRefreshRate(bool force)
    {
        if (_window == 0)
        {
            return;
        }

        var screen = MacObjC.Send(_window, MacObjC.Selector("screen"));
        var now = Stopwatch.GetTimestamp();
        if (!force && screen == _refreshScreen && now - _refreshCheckedAt < RefreshRecheckTicks)
        {
            return;
        }

        _refreshScreen = screen;
        _refreshCheckedAt = now;
        if (screen == 0)
        {
            screen = MacObjC.Send(MacObjC.Class("NSScreen"), MacObjC.Selector("mainScreen"));
        }

        var maximumFramesPerSecond = MacObjC.Selector("maximumFramesPerSecond");
        if (screen == 0 || !MacObjC.SendBool(screen, MacObjC.Selector("respondsToSelector:"), maximumFramesPerSecond))
        {
            if (!_refreshUnsupportedReported)
            {
                _refreshUnsupportedReported = true;
                Console.Error.WriteLine(
                    "[LOADER][WARN] The window's screen does not report its refresh rate; the 119.88 Hz output mode stays unoffered.");
            }

            return;
        }

        var rate = (int)MacObjC.SendInt(screen, maximumFramesPerSecond);
        if (rate > 0)
        {
            HostVideoHost.PublishDisplayRefreshRate(rate);
        }
    }

    /// <summary>
    /// Keeps the hosted CAMetalLayer's bounds and contentsScale on the view, so
    /// the presenter's drawable stays in real device pixels across resize, Retina
    /// and moves between displays with different scale factors.
    /// </summary>
    private void SyncLayerGeometry(bool force)
    {
        if (_view == 0 || _metalLayer == 0)
        {
            return;
        }

        var bounds = MacObjC.SendRect(_view, MacObjC.Selector("bounds"));
        var scale = _window == 0
            ? 1.0
            : MacObjC.SendDouble(_window, MacObjC.Selector("backingScaleFactor"));
        if (scale <= 0)
        {
            scale = 1.0;
        }

        if (!force &&
            bounds.Size.Width == _layerSize.Width &&
            bounds.Size.Height == _layerSize.Height &&
            scale == _contentsScale)
        {
            return;
        }

        _layerSize = bounds.Size;
        if (scale != _contentsScale)
        {
            // Banners and the menu's hints are sized by the screen's backing scale (OverlayStyle.HostDisplayScale).
            SystemUiWindow.SetHostDisplayScale((float)scale);
        }

        _contentsScale = scale;
        MacObjC.SendVoidRect(_metalLayer, MacObjC.Selector("setFrame:"), bounds);
        MacObjC.SendVoidDouble(_metalLayer, MacObjC.Selector("setContentsScale:"), scale);
        _surfaceRestorePending = true;
    }

    private void RequestUserClose()
    {
        _closedByUser = true;
        Volatile.Write(ref _closeRequested, 1);
    }

    // ---- Events ----

    private void PumpEvents()
    {
        if (_application == 0)
        {
            return;
        }

        // One sample of both clocks per pump: event times convert against it (MacEventClock).
        _eventTicks = Stopwatch.GetTimestamp();
        _eventUptime = SystemUptime();
        while (true)
        {
            var nsEvent = MacObjC.SendNextEvent(
                _application,
                MacObjC.Selector("nextEventMatchingMask:untilDate:inMode:dequeue:"),
                EventMaskAny,
                _distantPast,
                _defaultRunLoopMode,
                true);
            if (nsEvent == 0)
            {
                return;
            }

            if (!HandleEvent(nsEvent))
            {
                MacObjC.SendVoid(_application, MacObjC.Selector("sendEvent:"), nsEvent);
            }
        }
    }

    /// <summary>
    /// Returns true when the event is fully consumed here and must not reach
    /// <c>-[NSApp sendEvent:]</c>. Swallowing handled key presses is also what
    /// suppresses the system beep: the alert comes from the responder chain
    /// failing to act on a key-down, so an event that never gets there is silent.
    /// </summary>
    private bool HandleEvent(nint nsEvent)
    {
        var type = MacObjC.SendUInt(nsEvent, MacObjC.Selector("type"));
        if (_mouseCapture.Captured && HandleHeldPointer(nsEvent, type))
        {
            return true;
        }

        switch (type)
        {
            case EventKeyDown:
            case EventKeyUp:
                return HandleKeyEvent(nsEvent, type == EventKeyDown);
            case EventFlagsChanged:
                HandleFlagsChanged(nsEvent);
                // AppKit keeps its own modifier state for the menu bar.
                return false;
            case EventMouseMoved:
            case EventLeftMouseDragged:
            case EventRightMouseDragged:
                ShowCursorTemporarily();
                PointAtSystemMenu(nsEvent, SystemMenuPointer.Move);
                return ForwardPointer(nsEvent, OverlayPointerKind.Move,
                    type == EventRightMouseDragged ? OverlayMouseButton.Right : OverlayMouseButton.Left);
            case EventLeftMouseDown:
                ShowCursorTemporarily();
                // While the system menu is open it takes the clicks (no double-click fullscreen), unless the
                // performance overlay is being edited.
                if (!PerfOverlay.WantsPointer && PointAtSystemMenu(nsEvent, SystemMenuPointer.Click))
                {
                    return true;
                }

                // The overlay's widgets take clicks first; a double-click elsewhere toggles fullscreen.
                if (ForwardPointer(nsEvent, OverlayPointerKind.Down, OverlayMouseButton.Left))
                {
                    return true;
                }

                if (MacObjC.SendInt(nsEvent, MacObjC.Selector("clickCount")) == 2 &&
                    IsInsideContentView(nsEvent))
                {
                    ToggleFullscreen();
                    return true;
                }

                return false;
            case EventLeftMouseUp:
                return ForwardPointer(nsEvent, OverlayPointerKind.Up, OverlayMouseButton.Left);
            case EventRightMouseDown:
                return ForwardPointer(nsEvent, OverlayPointerKind.Down, OverlayMouseButton.Right);
            case EventRightMouseUp:
                return ForwardPointer(nsEvent, OverlayPointerKind.Up, OverlayMouseButton.Right);
            case EventScrollWheel:
            {
                var delta = MacObjC.SendDouble(nsEvent, MacObjC.Selector("scrollingDeltaY"));
                if (delta != 0 && !PerfOverlay.WantsPointer &&
                    PointAtSystemMenu(nsEvent, delta > 0 ? SystemMenuPointer.WheelUp : SystemMenuPointer.WheelDown))
                {
                    return true;
                }

                return ForwardPointer(nsEvent, OverlayPointerKind.Scroll, OverlayMouseButton.None);
            }
            case EventMouseExited:
                PerfOverlay.HandlePointer(new OverlayPointerEvent(OverlayPointerKind.Leave, -1, -1, OverlayMouseButton.None));
                return false;
            default:
                return false;
        }
    }

    private bool HandleKeyEvent(nint nsEvent, bool down)
    {
        var keyCode = MacObjC.SendUShort(nsEvent, MacObjC.Selector("keyCode"));
        var modifiers = MacObjC.SendUInt(nsEvent, MacObjC.Selector("modifierFlags"));
        var command = (modifiers & ModifierCommand) != 0;
        var repeat = down && MacObjC.SendBool(nsEvent, MacObjC.Selector("isARepeat"));
        if (down && !repeat)
        {
            // The system UI keys (one definition, SystemUiKeys: the menu on F6, screenshots on F5, the GPU capture on
            // F12); their releases stay here too.
            switch (MacSystemUiKeys.Route(keyCode, command))
            {
                case MacSystemUiKeyAction.ToggleMenu:
                    SystemUiWindow.ToggleMenu();
                    _overlayKeysDown.Add(keyCode);
                    return true;
                case MacSystemUiKeyAction.Screenshot:
                    SystemUiWindow.TakeScreenshot(ScreenshotTrigger.Keyboard);
                    _overlayKeysDown.Add(keyCode);
                    return true;
                case MacSystemUiKeyAction.GpuCapture:
                    PresenterFrameCapture.RequestGpuCapture();
                    _overlayKeysDown.Add(keyCode);
                    return true;
            }

            switch (keyCode)
            {
                case MacVirtualKeyCode.Q when command:
                    RequestUserClose();
                    return true;
                case MacVirtualKeyCode.F1 when command && _toggleBackendHud is not null:
                    _toggleBackendHud();
                    return true;
                case MacVirtualKeyCode.F1:
                    PerfOverlay.Toggle();
                    return true;
                case MacVirtualKeyCode.F2:
                    PerfOverlay.HandleKey(OverlayKey.CyclePreset);
                    return true;
                case MacVirtualKeyCode.F3:
                    PerfOverlay.HandleKey(OverlayKey.ToggleEdit);
                    return true;
                case MacVirtualKeyCode.F4:
                    PerfOverlay.HandleKey(OverlayKey.TogglePause);
                    return true;
                // Arrows, Escape and 1-4 reach the overlay only while it is paused or editing
                // (HandleKey says no otherwise), so the guest keeps them during play.
                case MacVirtualKeyCode.LeftArrow when PerfOverlay.HandleKey(OverlayKey.StepBack):
                case MacVirtualKeyCode.RightArrow when PerfOverlay.HandleKey(OverlayKey.StepForward):
                case MacVirtualKeyCode.Escape when PerfOverlay.HandleKey(OverlayKey.Escape):
                case MacVirtualKeyCode.Digit1 when PerfOverlay.HandleKey(OverlayKey.Preset1):
                case MacVirtualKeyCode.Digit2 when PerfOverlay.HandleKey(OverlayKey.Preset2):
                case MacVirtualKeyCode.Digit3 when PerfOverlay.HandleKey(OverlayKey.Preset3):
                case MacVirtualKeyCode.Digit4 when PerfOverlay.HandleKey(OverlayKey.Preset4):
                    _overlayKeysDown.Add(keyCode);
                    return true;
                case MacVirtualKeyCode.F11:
                    ToggleFullscreen();
                    return true;
                // PSSR capture of the next four dispatches (Pro mode with SHARPEMU_PSSR_CAPTURE=1); the guest keeps F10 otherwise.
                case MacVirtualKeyCode.F10 when PsmlExports.CaptureEnabled:
                    PsmlExports.RequestCaptureFromWindow();
                    return true;
            }
        }

        // The release of a key the overlay took stays with the overlay too.
        if (!down && _overlayKeysDown.Remove(keyCode))
        {
            return true;
        }

        // While a system dialog takes text (the IME keyboard), a press, repeats included, also
        // types its layout-translated characters, as SDL's text input events do for the other
        // windows; the key itself still reaches the guest below. Command chords stay with the menu bar.
        var typed = false;
        if (down && !command && HostWindowInput.WantsText)
        {
            var text = MacKeyMap.TypedText(
                MacObjC.ReadNsString(MacObjC.Send(nsEvent, MacObjC.Selector("characters"))));
            if (text.Length != 0)
            {
                HostWindowInput.SubmitText(text);
                typed = true;
            }
        }

        if (!MacKeyMap.TryMapVirtualKey(keyCode, out var virtualKey))
        {
            // Unmapped keys stay with AppKit so menu key equivalents and text
            // input in system UI keep working; one that typed text is taken.
            return typed;
        }

        // Command chords belong to the menu bar, never to the guest.
        if (command)
        {
            return false;
        }

        HostWindowInput.SetKey(virtualKey, down);
        return true;
    }

    private readonly HashSet<ushort> _overlayKeysDown = [];

    // Shift, Control, Option, Command and Caps Lock arrive only as flags-changed events (MacModifierKeys).
    private void HandleFlagsChanged(nint nsEvent)
    {
        var keyCode = MacObjC.SendUShort(nsEvent, MacObjC.Selector("keyCode"));
        if (MacModifierKeys.IsCapsLock(keyCode))
        {
            if (_capsLock.Toggle(Stopwatch.GetTimestamp()) && MacKeyMap.TryMapVirtualKey(keyCode, out var capsKey))
            {
                HostWindowInput.SetKey(capsKey, true);
            }

            return;
        }

        MacInputEvents.ReadModifier(nsEvent, out _, out var modifierFlags);
        MacFocusInput.ModifierChanged(keyCode, modifierFlags);
    }

    private void ReleaseCapsLockWhenDue()
    {
        if (_capsLock.ReleaseDue(Stopwatch.GetTimestamp()) &&
            MacKeyMap.TryMapVirtualKey(MacVirtualKeyCode.CapsLock, out var capsKey))
        {
            HostWindowInput.SetKey(capsKey, false);
        }
    }

    // ---- Immersive keyboard and mouse ----

    // Upstream's UpdateMouseCapture: held while the game side wants it (immersive mouse on, no system menu or dialog
    // taking input) and the window has focus; here also never under the open menu or the overlay's edit mode, which
    // need the cursor in this window.
    private void UpdateMouseCapture()
    {
        var allowed = MacPointerRouting.CaptureAllowed(
            InputWindow.Sink.GameWantsCapture, SystemUiWindow.IsMenuOpen, PerfOverlay.Editing);
        _mouseCapture.Update(allowed, _focused);
    }

    // While the cursor is held every pointer event belongs to the game: motion is mouse look, buttons are guest keys
    // (upstream's HandleMouseButton), the wheel is dropped as upstream drops it. True when the event was taken.
    private bool HandleHeldPointer(nint nsEvent, nuint type)
    {
        switch (type)
        {
            case EventMouseMoved:
            case EventLeftMouseDragged:
            case EventRightMouseDragged:
            case EventOtherMouseDragged:
            {
                MacInputEvents.ReadMotion(nsEvent, out var deltaX, out var deltaY, out var seconds);
                // Motion queued before the hold (and the warp to the centre) belongs to the free cursor.
                if ((deltaX != 0 || deltaY != 0) && MacEventClock.IsAfterHold(seconds, _heldSinceUptime))
                {
                    var timestamp = MacEventClock.ToStopwatch(seconds, _eventUptime, _eventTicks, Stopwatch.Frequency);
                    InputWindow.Sink.AddMotion((float)deltaX, (float)deltaY, timestamp);
                }

                return true;
            }

            case EventLeftMouseDown:
            case EventRightMouseDown:
            case EventOtherMouseDown:
            case EventLeftMouseUp:
            case EventRightMouseUp:
            case EventOtherMouseUp:
            {
                var down = type is EventLeftMouseDown or EventRightMouseDown or EventOtherMouseDown;
                if (MacInputEvents.ReadButtonKey(nsEvent) is { } key)
                {
                    HostWindowInput.SetKey(key, down);
                }

                return true;
            }

            case EventScrollWheel:
                return true;
            default:
                return false;
        }
    }

    // SDL's Cocoa relative mode: the cursor warped to the content view's centre (held clicks land in this window),
    // detached from the mouse (AppKit keeps reporting the hardware deltas) and hidden.
    private bool HoldCursor()
    {
        if (_window == 0 || _view == 0)
        {
            return false;
        }

        var held = true;
        if (TryContentCentre(out var centre))
        {
            held &= MacCursorHold.CGWarpMouseCursorPosition(centre) == 0;
        }

        held &= MacCursorHold.CGAssociateMouseAndMouseCursorPosition(0) == 0;
        _heldSinceUptime = SystemUptime();
        _cursorHideDeadline = 0;
        SetCursorVisible(false);
        return held;
    }

    private void FreeCursor()
    {
        _ = MacCursorHold.CGAssociateMouseAndMouseCursorPosition(1);
        UpdateCursorVisibility();
    }

    // The content view's centre in global display coordinates (top-left origin of the primary screen), as
    // CGWarpMouseCursorPosition takes them; AppKit's screen coordinates have their origin bottom-left.
    private bool TryContentCentre(out MacPoint centre)
    {
        centre = default;
        var screens = MacObjC.Send(MacObjC.Class("NSScreen"), MacObjC.Selector("screens"));
        var primary = screens == 0 ? 0 : MacObjC.Send(screens, MacObjC.Selector("firstObject"));
        if (primary == 0)
        {
            return false;
        }

        var window = MacObjC.SendRect(_window, MacObjC.Selector("frame"));
        var view = MacObjC.SendRect(_view, MacObjC.Selector("frame"));
        var primaryHeight = MacObjC.SendRect(primary, MacObjC.Selector("frame")).Size.Height;
        if (view.Size.Width <= 0 || view.Size.Height <= 0)
        {
            return false;
        }

        centre = MacCursorHold.ContentCentre(window, view, primaryHeight);
        return true;
    }

    private double SystemUptime()
    {
        if (_processInfo == 0)
        {
            _processInfo = MacObjC.Send(MacObjC.Class("NSProcessInfo"), MacObjC.Selector("processInfo"));
        }

        return _processInfo == 0 ? double.NaN : MacObjC.SendDouble(_processInfo, MacObjC.Selector("systemUptime"));
    }

    // Hands a mouse event to the performance overlay in content-view points, top-left origin
    // (the drawable's layout space). True when the overlay consumed it. Mouse input never
    // reaches the guest, so an unconsumed event only goes on to AppKit.
    private bool ForwardPointer(nint nsEvent, OverlayPointerKind kind, OverlayMouseButton button)
    {
        if (!PerfOverlay.Enabled || !PerfOverlay.DrawOnScreen || _view == 0 ||
            MacObjC.Send(nsEvent, MacObjC.Selector("window")) != _window)
        {
            return false;
        }

        var location = MacObjC.SendPoint(nsEvent, MacObjC.Selector("locationInWindow"));
        var frame = MacObjC.SendRect(_view, MacObjC.Selector("frame"));
        var x = (float)(location.X - frame.Origin.X);
        var y = (float)(frame.Size.Height - (location.Y - frame.Origin.Y));
        var flags = MacObjC.SendUInt(nsEvent, MacObjC.Selector("modifierFlags"));
        var modifiers = ((flags & ModifierOption) != 0 ? OverlayModifiers.Alt : 0) |
            ((flags & ModifierShift) != 0 ? OverlayModifiers.Shift : 0) |
            ((flags & ModifierControl) != 0 ? OverlayModifiers.Control : 0);
        var scroll = kind == OverlayPointerKind.Scroll
            ? (float)MacObjC.SendDouble(nsEvent, MacObjC.Selector("scrollingDeltaY"))
            : 0f;
        var consumed = PerfOverlay.HandlePointer(new OverlayPointerEvent(kind, x, y, button, modifiers, scroll));
        // A drag that starts on a widget keeps going to the overlay; plain moves stay unconsumed
        // so the cursor logic keeps running.
        return consumed && kind != OverlayPointerKind.Move;
    }

    // Hands a pointer event to the system menu while it is open, in content-view points (top-left origin) with the view's
    // size, as upstream's SDL window passes window coordinates. True when the menu is open and the event was in the view.
    private bool PointAtSystemMenu(nint nsEvent, SystemMenuPointer action)
    {
        if (!SystemUiWindow.IsMenuOpen || _view == 0 || MacObjC.Send(nsEvent, MacObjC.Selector("window")) != _window)
        {
            return false;
        }

        var location = MacObjC.SendPoint(nsEvent, MacObjC.Selector("locationInWindow"));
        var frame = MacObjC.SendRect(_view, MacObjC.Selector("frame"));
        if (frame.Size.Width <= 0 || frame.Size.Height <= 0)
        {
            return false;
        }

        var x = (float)(location.X - frame.Origin.X);
        var y = (float)(frame.Size.Height - (location.Y - frame.Origin.Y));
        SystemUiWindow.Pointer(action, x, y, (float)frame.Size.Width, (float)frame.Size.Height);
        return true;
    }

    private bool IsInsideContentView(nint nsEvent)
    {
        if (_view == 0 || MacObjC.Send(nsEvent, MacObjC.Selector("window")) != _window)
        {
            return false;
        }

        var location = MacObjC.SendPoint(nsEvent, MacObjC.Selector("locationInWindow"));
        return MacObjC.SendRect(_view, MacObjC.Selector("frame")).Contains(location);
    }

    // ---- Window mode ----

    private void ApplyConfiguredMode(HostWindowMode mode)
    {
        if (mode == HostWindowMode.Windowed)
        {
            UpdateCursorVisibility();
            return;
        }

        EnterNativeFullscreen();
    }

    private void ToggleFullscreen()
    {
        if (_window == 0)
        {
            return;
        }

        // toggleFullScreen: covers both directions and restores the pre-fullscreen
        // frame itself on the way out; the resulting styleMask is read back by
        // SyncWindowState once the transition animates in.
        MacObjC.SendVoid(_window, MacObjC.Selector("toggleFullScreen:"), 0);
    }

    private void EnterNativeFullscreen()
    {
        if (_window == 0 || _fullscreen)
        {
            return;
        }

        MacObjC.SendVoid(_window, MacObjC.Selector("toggleFullScreen:"), 0);
        _fullscreen = true;
        UpdateCursorVisibility();
        _surfaceRestorePending = true;
    }

    // ---- Cursor ----

    private void UpdateCursorVisibility()
    {
        _cursorHideDeadline = 0;
        // A held cursor stays hidden until the capture ends (FreeCursor shows it again).
        SetCursorVisible(!_mouseCapture.Captured && (!_fullscreen || !_focused));
    }

    private void ShowCursorTemporarily()
    {
        if (!_fullscreen || !_focused || _mouseCapture.Captured)
        {
            return;
        }

        SetCursorVisible(true);
        _cursorHideDeadline = Stopwatch.GetTimestamp() + CursorHideDelayTicks;
    }

    private void UpdateCursorAutoHide()
    {
        // The overlay's edit mode and hovered widgets need the cursor.
        if (!_fullscreen || !_focused || !_cursorVisible || _cursorHideDeadline == 0 ||
            Stopwatch.GetTimestamp() < _cursorHideDeadline || PerfOverlay.WantsPointer)
        {
            return;
        }

        _cursorHideDeadline = 0;
        SetCursorVisible(false);
    }

    /// <summary>
    /// NSCursor hide/unhide is reference counted, so the calls have to stay
    /// balanced or the cursor never comes back.
    /// </summary>
    private void SetCursorVisible(bool visible)
    {
        if (_cursorVisible == visible)
        {
            return;
        }

        var cursor = MacObjC.Class("NSCursor");
        if (cursor == 0)
        {
            return;
        }

        MacObjC.SendVoid(cursor, MacObjC.Selector(visible ? "unhide" : "hide"));
        _cursorVisible = visible;
    }
}
