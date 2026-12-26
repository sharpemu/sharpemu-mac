// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal;

/// <summary>
/// SHARPEMU_METAL_V2_BUFFER_LIVENESS=1 (diagnostic): every buffer handed to setBuffer is checked for a freed
/// allocation first (malloc_size answers 0 for a freed block without touching the object), so a binding of a buffer
/// the host already released fails here, naming the bind site, instead of inside the driver's retain of it
/// (objc_retain from AGX setBuffer). The release paths that drop buffers the host keeps handles to (guest windows,
/// views and upload rings) note each release here with what it was, so the report also says which path released it.
/// </summary>
internal static partial class MetalBufferLiveness
{
    public static readonly bool Enabled = Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_BUFFER_LIVENESS") == "1";

    private static readonly ConcurrentDictionary<nint, string> Released = new();
    private static int _reports;

    [LibraryImport("/usr/lib/libSystem.dylib", EntryPoint = "malloc_size")]
    private static partial nuint MallocSize(nint pointer);

    /// <summary>A buffer is about to be released: what it was and the serials around it.</summary>
    public static void NoteRelease(nint buffer, string what)
    {
        if (Enabled && buffer != 0)
        {
            Released[buffer] = $"{what} at {DateTime.Now:HH:mm:ss.fff} from {Caller()}";
        }
    }

    /// <summary>A buffer was created at this handle: an older release of the same address no longer applies.</summary>
    public static void NoteCreated(nint buffer)
    {
        if (Enabled && buffer != 0)
        {
            Released.TryRemove(buffer, out _);
        }
    }

    public static void CheckBound(nint buffer, nint selector, nuint index)
    {
        if (MallocSize(buffer) != 0)
        {
            return;
        }

        var released = Released.TryGetValue(buffer, out var where) ? where : "not by a noted path";
        var message = $"A freed buffer is being bound: buffer=0x{buffer:X} selector={SelectorName(selector)} index={index} " +
            $"released={released}{Environment.NewLine}bound from:{Environment.NewLine}{Environment.StackTrace}";
        if (Interlocked.Increment(ref _reports) <= 4)
        {
            Console.Error.WriteLine($"[METAL-V2][BUFFER-LIVENESS] {message}");
        }

        throw GpuFatal.Fatal(message);
    }

    private static string Caller()
    {
        var frames = new System.Diagnostics.StackTrace(2, false).GetFrames();
        return string.Join(" <- ", frames.Take(6).Select(static frame => frame.GetMethod() is { } method
            ? $"{method.DeclaringType?.Name}.{method.Name}"
            : "?"));
    }

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "sel_getName")]
    private static partial nint SelGetName(nint selector);

    private static string SelectorName(nint selector) =>
        Marshal.PtrToStringUTF8(SelGetName(selector)) ?? $"0x{selector:X}";
}
