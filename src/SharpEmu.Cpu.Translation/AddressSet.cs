// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;

namespace SharpEmu.Cpu.Translation;

/// <summary>Guest addresses, one bit for each byte of a page that has any.</summary>
/// <remarks>Adding and removing need a lock from outside; reading does not.</remarks>
internal sealed class AddressSet
{
    private const int PageShift = 14;

    private readonly ConcurrentDictionary<ulong, ulong[]> _pages = [];

    public bool Contains(ulong address) =>
        _pages.TryGetValue(address >> PageShift, out var bits) && (Volatile.Read(ref bits[WordOf(address)]) & BitOf(address)) != 0;

    public void Add(ulong address)
    {
        if (!_pages.TryGetValue(address >> PageShift, out var bits))
        {
            _pages[address >> PageShift] = bits = new ulong[(1 << PageShift) / 64];
        }

        ref var word = ref bits[WordOf(address)];
        Volatile.Write(ref word, word | BitOf(address));
    }

    public void Remove(ulong address)
    {
        if (_pages.TryGetValue(address >> PageShift, out var bits))
        {
            ref var word = ref bits[WordOf(address)];
            Volatile.Write(ref word, word & ~BitOf(address));
        }
    }

    private static int WordOf(ulong address) => (int)(address & ((1 << PageShift) - 1)) / 64;

    private static ulong BitOf(ulong address) => 1ul << (int)(address & 63);
}
