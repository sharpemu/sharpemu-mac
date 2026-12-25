// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Cpu.Translation;

/// <summary>Where the code of a guest instruction begins, in ascending order of words.</summary>
internal readonly record struct GuestSite(int Word, ulong Guest);

/// <summary>
/// The <see cref="GuestSite"/>s of a region as differences, about two bytes for each instruction. A whole game has
/// millions of them, and they are only looked at after a fault or when code has changed.
/// </summary>
internal static class SiteMap
{
    public static byte[] Encode(List<GuestSite> sites)
    {
        var bytes = new List<byte>(sites.Count * 2);
        var last = default(GuestSite);
        foreach (var site in sites)
        {
            Write(bytes, (ulong)(site.Word - last.Word));
            var distance = (long)(site.Guest - last.Guest);
            Write(bytes, (ulong)(distance << 1 ^ distance >> 63));
            last = site;
        }

        return [.. bytes];
    }

    /// <summary>The guest instruction that the host instruction at a word offset belongs to.</summary>
    public static ulong Find(ReadOnlySpan<byte> map, int word)
    {
        var (at, guest) = (0, 0ul);
        for (var next = 0; next < map.Length;)
        {
            at += (int)Read(map, ref next);
            var distance = Read(map, ref next);
            if (at > word)
            {
                break;
            }

            guest += distance >> 1 ^ (0 - (distance & 1));
        }

        return guest;
    }

    private static void Write(List<byte> bytes, ulong value)
    {
        for (; value > 0x7F; value >>= 7)
        {
            bytes.Add((byte)(value | 0x80));
        }

        bytes.Add((byte)value);
    }

    private static ulong Read(ReadOnlySpan<byte> map, ref int next)
    {
        var value = 0ul;
        for (var shift = 0; ; shift += 7)
        {
            var part = map[next++];
            value |= (ulong)(part & 0x7F) << shift;
            if (part < 0x80)
            {
                return value;
            }
        }
    }
}
