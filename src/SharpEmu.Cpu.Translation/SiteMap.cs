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
        var guest = 0ul;
        foreach (var site in Decode(map))
        {
            if (site.Word > word)
            {
                break;
            }

            guest = site.Guest;
        }

        return guest;
    }

    /// <summary>The first host instruction of a guest instruction that has any (<see cref="Owners"/>).</summary>
    public static bool TryFind(ReadOnlySpan<byte> map, ulong guest, out int word)
    {
        foreach (var site in Owners(map))
        {
            if (site.Guest == guest)
            {
                word = site.Word;
                return true;
            }
        }

        word = 0;
        return false;
    }

    /// <summary>What <see cref="Encode"/> was given.</summary>
    public static Sites Decode(ReadOnlySpan<byte> map) => new(map, false);

    /// <summary>
    /// The sites without those of instructions that needed no code, whose word is the next site's. An instruction may
    /// need none only because of what ran before it (VZEROUPPER where the upper halves are zero already), so who comes
    /// from elsewhere must not start at the code behind it.
    /// </summary>
    public static Sites Owners(ReadOnlySpan<byte> map) => new(map, true);

    /// <summary>For <c>foreach</c>.</summary>
    public ref struct Sites(ReadOnlySpan<byte> map, bool owners)
    {
        private readonly ReadOnlySpan<byte> _map = map;
        private int _next;

        public GuestSite Current { get; private set; }

        public readonly Sites GetEnumerator() => this;

        public bool MoveNext()
        {
            if (_next >= _map.Length)
            {
                return false;
            }

            do
            {
                var word = Current.Word + (int)Read(_map, ref _next);
                var distance = Read(_map, ref _next);
                Current = new GuestSite(word, Current.Guest + (distance >> 1 ^ (0 - (distance & 1))));
            }
            while (owners && _next < _map.Length && _map[_next] == 0); // the next site has the same word
            return true;
        }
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
