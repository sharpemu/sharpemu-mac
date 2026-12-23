// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_METAL_V2_TRACE_TRANSFERS=<seconds>:<lines> (diagnostic): from that many seconds after start, every transfer an
// image makes to or from guest memory or an alias, with its bytes, its cause and the stack that asked for it, and the
// passes, dispatches and guest fills between them, until so many lines were printed. The pass profile says what a
// transfer costs; this says who needed it.
internal sealed partial class MetalImageCache
{
    private static readonly (double Seconds, int Lines) TransferTrace = ParseTransferTrace(
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_TRACE_TRANSFERS"));

    private static readonly Stopwatch TransferTraceClock = Stopwatch.StartNew();
    private static int _transferTraceLines;

    internal static (double Seconds, int Lines) ParseTransferTrace(string? value)
    {
        var parts = (value ?? string.Empty).Split(':');
        return parts.Length == 2 &&
            double.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out var seconds) && seconds >= 0 &&
            int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out var lines) ? (seconds, lines) : (0, 0);
    }

    internal static bool TransferTraceActive =>
        TransferTrace.Lines != 0 && _transferTraceLines < TransferTrace.Lines &&
        TransferTraceClock.Elapsed.TotalSeconds >= TransferTrace.Seconds;

    internal static void TraceTransferLine(string text)
    {
        if (Interlocked.Increment(ref _transferTraceLines) <= TransferTrace.Lines)
        {
            Console.Error.WriteLine($"[METAL-V2][TRANSFER] {text}");
        }
    }

    private static void TraceTransfer(string what, MetalCachedImage image, ulong start, ulong end, string detail)
    {
        if (!TransferTraceActive)
        {
            return;
        }

        ref readonly var description = ref image.Description;
        TraceTransferLine(
            $"{what} 0x{description.Data.Address:X}+0x{description.Data.Size:X} {description.PixelFormat} " +
            $"{description.Extent.Width}x{description.Extent.Height}x{description.Extent.Depth} run=0x{start:X}..0x{end:X} " +
            $"{detail} stack={TraceStack()}");
    }
}
