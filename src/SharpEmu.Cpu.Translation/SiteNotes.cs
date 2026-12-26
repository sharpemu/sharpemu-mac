// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;

namespace SharpEmu.Cpu.Translation;

/// <summary>What the usual translation of an instruction leaves out, because almost none needs it.</summary>
internal enum SiteNeed
{
    /// <summary>To look whether an address lies in the <see cref="MovedRange"/>.</summary>
    LookUp,

    /// <summary>To order its accesses with barriers: one crossed a 16-byte boundary, where the instructions that order themselves fault.</summary>
    Barriers,
}

/// <summary>
/// The guest instructions that turned out to need something when they ran. Each note has a number, so that one can tell
/// which of them a translation already knew: those up to the <see cref="Count"/> from before it was made.
/// </summary>
/// <remarks>Adding needs a lock from outside; reading does not.</remarks>
internal sealed class SiteNotes
{
    private readonly ConcurrentDictionary<(ulong Site, SiteNeed Need), int> _numbers = [];
    private readonly int[] _counts = new int[2];
    private int _count;

    public int Count => Volatile.Read(ref _count);

    public int CountOf(SiteNeed need) => Volatile.Read(ref _counts[(int)need]);

    public bool Has(ulong site, SiteNeed need) => _numbers.ContainsKey((site, need));

    /// <summary>The number of the note, which may have been there before.</summary>
    public int Add(ulong site, SiteNeed need)
    {
        if (!_numbers.TryGetValue((site, need), out var number))
        {
            number = _count + 1;
            _numbers[(site, need)] = number;
            Volatile.Write(ref _counts[(int)need], _counts[(int)need] + 1);
            // Last, so that whoever sees the count also finds the note.
            Volatile.Write(ref _count, number);
        }

        return number;
    }
}
