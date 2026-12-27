// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;

namespace SharpEmu.HLE;

/// <summary>
/// Diagnostic: SHARPEMU_GUEST_PEEK=<c>path:length[;path:length...]</c> samples guest memory every 200 ms and logs
/// a line whenever the bytes change, so a value the title computes once (a resolution, a mode flag) can be watched
/// being written without a debugger. A path is <c>base[,offset...]</c>: start at base, then for each offset read the
/// 64-bit pointer at the current address and add the offset (so <c>G,8,0xC18</c> is <c>*(*G + 8) + 0xC18</c>).
/// Numbers are hex with or without 0x. SHARPEMU_GUEST_PEEK_MS=<c>1..1000</c> sets another interval, for a value that
/// lives for one frame only. A path is logged at most 5,000 times. Off unless the variable is set.
/// </summary>
public static class GuestPeek
{
    internal const int DefaultIntervalMs = 200;
    private const int MaxLinesPerPath = 5000;
    private static int _started;

    public static void Start(ICpuMemory memory)
    {
        var spec = Environment.GetEnvironmentVariable("SHARPEMU_GUEST_PEEK") ?? string.Empty;
        // The slot trap (SHARPEMU_TRAP_ADDRESS) adopts its address at a GPU submission boundary, after a title's early
        // writes; this thread also re-arms it every 200 ms from boot, so it watches the address once it is mapped.
        if ((string.IsNullOrWhiteSpace(spec) && !SharpEmu.HLE.GpuMemory.GuestSlotTrap.Armed) ||
            Interlocked.Exchange(ref _started, 1) != 0)
        {
            return;
        }

        var entries = new List<(string Text, ulong[] Path, int Length)>();
        foreach (var item in spec.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var colon = item.LastIndexOf(':');
            var pathText = colon > 0 ? item[..colon] : item;
            var length = colon > 0 ? (int)ParseHex(item[(colon + 1)..]) : 16;
            var path = pathText.Split(',', StringSplitOptions.TrimEntries).Select(ParseHex).ToArray();
            if (path.Length > 0 && length is > 0 and <= 4096)
            {
                entries.Add((pathText, path, length));
            }
        }

        var interval = ParseInterval(Environment.GetEnvironmentVariable("SHARPEMU_GUEST_PEEK_MS"));
        var thread = new Thread(() => Run(memory, entries, interval)) { IsBackground = true, Name = "GuestPeek" };
        thread.Start();
    }

    internal static int ParseInterval(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return DefaultIntervalMs;
        }

        if (int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out var interval) && interval is >= 1 and <= 1000)
        {
            return interval;
        }

        Console.Error.WriteLine($"[PEEK] SHARPEMU_GUEST_PEEK_MS='{text}' is not a number from 1 to 1000; using {DefaultIntervalMs}.");
        return DefaultIntervalMs;
    }

    private static ulong ParseHex(string text)
    {
        text = text.Trim();
        if (text.StartsWith("0x", StringComparison.OrdinalIgnoreCase))
        {
            text = text[2..];
        }

        return ulong.Parse(text, NumberStyles.HexNumber, CultureInfo.InvariantCulture);
    }

    private static void Run(ICpuMemory memory, List<(string Text, ulong[] Path, int Length)> entries, int interval)
    {
        var lines = new int[entries.Count];
        var last = new string?[entries.Count];
        var lastAddress = new ulong[entries.Count];
        var clock = System.Diagnostics.Stopwatch.StartNew();
        Span<byte> pointer = stackalloc byte[8];
        while (true)
        {
            if (SharpEmu.HLE.GpuMemory.GuestSlotTrap.Armed)
            {
                SharpEmu.HLE.GpuMemory.GuestSlotTrap.Rearm();
            }

            for (var i = 0; i < entries.Count; i++)
            {
                if (lines[i] > MaxLinesPerPath)
                {
                    continue;
                }

                var (text, path, length) = entries[i];
                var address = path[0];
                var resolved = true;
                for (var step = 1; step < path.Length && resolved; step++)
                {
                    resolved = memory.TryRead(address, pointer);
                    address = BitConverter.ToUInt64(pointer) + path[step];
                }

                var bytes = new byte[length];
                var hex = resolved && memory.TryRead(address, bytes) ? Convert.ToHexString(bytes) : "unreadable";
                if (hex != last[i] || address != lastAddress[i])
                {
                    last[i] = hex;
                    lastAddress[i] = address;
                    if (++lines[i] > MaxLinesPerPath)
                    {
                        Console.Error.WriteLine($"[PEEK] path={text} changed {MaxLinesPerPath} times; no longer logged");
                        continue;
                    }

                    Console.Error.WriteLine(
                        $"[PEEK] t={clock.ElapsedMilliseconds}ms path={text} address=0x{address:X16} bytes={hex}");
                }
            }

            Thread.Sleep(interval);
        }
    }
}
