// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using Avalonia;
using Avalonia.Controls;

namespace SharpEmu.GUI;

/// <summary>
/// macOS half of the launcher's banners over a running game (the compile notice, the sandbox notice): find the game's
/// window, and let the banner float over it, full screen included, without taking clicks. The game window belongs
/// to the GPU host (a child of the emulator process) under the two-process split, or to the emulator itself.
/// Window bounds from CGWindowList need no Screen Recording permission (only window titles would).
/// </summary>
internal static class MacOverlayWindows
{
    // NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorStationary |
    // NSWindowCollectionBehaviorIgnoresCycle | NSWindowCollectionBehaviorFullScreenAuxiliary.
    private const nint OverlayCollectionBehavior = (1 << 0) | (1 << 4) | (1 << 6) | (1 << 8);

    // NSStatusWindowLevel: above a full-screen game window's level.
    private const nint OverlayWindowLevel = 25;

    /// <param name="ProcessId">The window's owner (kCGWindowOwnerPID).</param>
    /// <param name="Layer">kCGWindowLayer; 0 is the normal application window layer.</param>
    /// <param name="Bounds">kCGWindowBounds in points, top-left origin of the main display.</param>
    internal readonly record struct WindowInfo(int ProcessId, int Layer, Rect Bounds);

    /// <summary>
    /// The largest normal-layer window owned by one of <paramref name="owners"/>, converted to screen pixels
    /// (Avalonia's <see cref="Window.Position"/> space) with <paramref name="scale"/>.
    /// </summary>
    internal static PixelRect? PickGameWindow(IEnumerable<WindowInfo> windows, IReadOnlySet<int> owners, double scale)
    {
        WindowInfo? best = null;
        foreach (var window in windows)
        {
            if (window.Layer != 0 || !owners.Contains(window.ProcessId) || window.Bounds.Width < 64 || window.Bounds.Height < 64)
            {
                continue;
            }

            if (best is not { } current || window.Bounds.Width * window.Bounds.Height > current.Bounds.Width * current.Bounds.Height)
            {
                best = window;
            }
        }

        return best is { } found
            ? new PixelRect(
                (int)Math.Round(found.Bounds.X * scale),
                (int)Math.Round(found.Bounds.Y * scale),
                (int)Math.Round(found.Bounds.Width * scale),
                (int)Math.Round(found.Bounds.Height * scale))
            : null;
    }

    /// <summary>The game's window for the emulator process <paramref name="emulatorProcessId"/>, in screen pixels.</summary>
    [SupportedOSPlatform("macos")]
    internal static PixelRect? GameWindow(int emulatorProcessId, double scale)
    {
        if (emulatorProcessId <= 0)
        {
            return null;
        }

        try
        {
            var owners = new HashSet<int>(ChildProcessIds(emulatorProcessId)) { emulatorProcessId };
            return PickGameWindow(OnScreenWindows(), owners, scale);
        }
        catch (Exception exception) when (exception is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>The processes whose parent is <paramref name="parentProcessId"/> (libproc PROC_PPID_ONLY).</summary>
    [SupportedOSPlatform("macos")]
    internal static int[] ChildProcessIds(int parentProcessId)
    {
        const uint procPpidOnly = 6;
        var buffer = new int[64];
        var bytes = proc_listpids(procPpidOnly, (uint)parentProcessId, buffer, buffer.Length * sizeof(int));
        return bytes <= 0 ? [] : buffer.Take(bytes / sizeof(int)).Where(pid => pid > 0).ToArray();
    }

    /// <summary>Makes an overlay window click-through and lets it float over full-screen windows on every Space.</summary>
    [SupportedOSPlatform("macos")]
    internal static void MakeOverlay(Window window)
    {
        if (window.TryGetPlatformHandle() is not { Handle: not 0 } handle)
        {
            return;
        }

        var nsWindow = string.Equals(handle.HandleDescriptor, "NSWindow", StringComparison.Ordinal)
            ? handle.Handle
            : Send(handle.Handle, Selector("window"));
        if (nsWindow == 0)
        {
            return;
        }

        SendBool(nsWindow, Selector("setIgnoresMouseEvents:"), 1);
        SendLong(nsWindow, Selector("setCollectionBehavior:"), OverlayCollectionBehavior);
        SendLong(nsWindow, Selector("setLevel:"), OverlayWindowLevel);
    }

    /// <summary>The system's Reduce Motion setting; null when AppKit has no shared workspace to ask.</summary>
    [SupportedOSPlatform("macos")]
    internal static bool? ReduceMotion()
    {
        // The launcher has AppKit loaded already; a process without a window (the tests) does not.
        NativeLibrary.Load(AppKit);
        var type = objc_getClass("NSWorkspace");
        var workspace = type == 0 ? 0 : Send(type, Selector("sharedWorkspace"));
        return workspace == 0
            ? null
            : SendReturningBool(workspace, Selector("accessibilityDisplayShouldReduceMotion")) != 0;
    }

    [SupportedOSPlatform("macos")]
    private static List<WindowInfo> OnScreenWindows()
    {
        const uint optionOnScreenOnly = 1 << 0;
        const uint optionExcludeDesktopElements = 1 << 4;
        var windows = new List<WindowInfo>();
        var list = CGWindowListCopyWindowInfo(optionOnScreenOnly | optionExcludeDesktopElements, 0);
        if (list == 0)
        {
            return windows;
        }

        try
        {
            var ownerKey = CoreGraphicsKey("kCGWindowOwnerPID");
            var layerKey = CoreGraphicsKey("kCGWindowLayer");
            var boundsKey = CoreGraphicsKey("kCGWindowBounds");
            var count = CFArrayGetCount(list);
            for (nint i = 0; i < count; i++)
            {
                var entry = CFArrayGetValueAtIndex(list, i);
                if (!TryGetInt(entry, ownerKey, out var owner) || !TryGetInt(entry, layerKey, out var layer))
                {
                    continue;
                }

                var boundsDictionary = CFDictionaryGetValue(entry, boundsKey);
                if (boundsDictionary == 0 || !CGRectMakeWithDictionaryRepresentation(boundsDictionary, out var rect))
                {
                    continue;
                }

                windows.Add(new WindowInfo(owner, layer, new Rect(rect.X, rect.Y, rect.Width, rect.Height)));
            }
        }
        finally
        {
            CFRelease(list);
        }

        return windows;
    }

    private static bool TryGetInt(nint dictionary, nint key, out int value)
    {
        value = 0;
        var number = key == 0 ? 0 : CFDictionaryGetValue(dictionary, key);
        // kCFNumberSInt32Type
        return number != 0 && CFNumberGetValue(number, 3, out value);
    }

    private static nint CoreGraphicsKey(string name)
    {
        var library = NativeLibrary.Load(CoreGraphics);
        return NativeLibrary.TryGetExport(library, name, out var address) ? Marshal.ReadIntPtr(address) : 0;
    }

    private static nint Selector(string name) => sel_registerName(name);

    [StructLayout(LayoutKind.Sequential)]
    private struct CGRect
    {
        public double X;
        public double Y;
        public double Width;
        public double Height;
    }

    private const string CoreGraphics = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics";
    private const string CoreFoundation = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation";
    private const string ObjC = "/usr/lib/libobjc.A.dylib";
    private const string AppKit = "/System/Library/Frameworks/AppKit.framework/AppKit";

    [DllImport(CoreGraphics)] private static extern nint CGWindowListCopyWindowInfo(uint option, uint relativeToWindow);
    [DllImport(CoreGraphics)] [return: MarshalAs(UnmanagedType.U1)]
    private static extern bool CGRectMakeWithDictionaryRepresentation(nint dictionary, out CGRect rect);
    [DllImport(CoreFoundation)] private static extern nint CFArrayGetCount(nint array);
    [DllImport(CoreFoundation)] private static extern nint CFArrayGetValueAtIndex(nint array, nint index);
    [DllImport(CoreFoundation)] private static extern nint CFDictionaryGetValue(nint dictionary, nint key);
    [DllImport(CoreFoundation)] [return: MarshalAs(UnmanagedType.U1)]
    private static extern bool CFNumberGetValue(nint number, nint type, out int value);
    [DllImport(CoreFoundation)] private static extern void CFRelease(nint value);
    [DllImport("/usr/lib/libSystem.B.dylib")] private static extern int proc_listpids(uint type, uint typeInfo, int[] buffer, int bufferSize);
    [DllImport(ObjC)] private static extern nint sel_registerName(string name);
    [DllImport(ObjC)] private static extern nint objc_getClass(string name);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] private static extern nint Send(nint receiver, nint selector);
    // An Objective-C BOOL comes back in the low byte of the return register.
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] private static extern byte SendReturningBool(nint receiver, nint selector);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] private static extern void SendBool(nint receiver, nint selector, byte value);
    [DllImport(ObjC, EntryPoint = "objc_msgSend")] private static extern void SendLong(nint receiver, nint selector, nint value);
}
