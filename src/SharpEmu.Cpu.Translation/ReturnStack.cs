// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// The guest and host return addresses of a guest thread's recent calls, for pairing returns with them.
/// </summary>
/// <remarks>
/// It is only a prediction: every return compares the guest address and falls back to a lookup. So it is a
/// ring that overwrites its oldest entries, and a guest that switches stacks or unwinds costs time, not
/// correctness. Its size is a power of two and its address a multiple of it, so translated code wraps the
/// pointer with a bit-field insert.
/// </remarks>
internal sealed unsafe class ReturnStack : IDisposable
{
    public const int Log2Bytes = 14;
    public const int EntryBytes = 16;

    /// <summary>How many older entries a return that does not match looks through.</summary>
    public const int SearchDepth = 8;

    /// <summary>The guest address of an empty entry. It is not canonical, so no code is there.</summary>
    private const ulong Nowhere = 1ul << 63;

    private readonly ulong* _entries;

    /// <param name="dispatcher">Host code that continues at a guest address, for a return to where empty entries are for.</param>
    public ReturnStack(nint dispatcher)
    {
        _entries = (ulong*)NativeMemory.AlignedAlloc(1 << Log2Bytes, 1 << Log2Bytes);
        for (var i = 0; i < 1 << (Log2Bytes - 3); i += 2)
        {
            _entries[i] = Nowhere;
            _entries[i + 1] = (ulong)dispatcher;
        }
    }

    public ulong Start => (ulong)_entries;

    /// <summary>
    /// Takes the newest entry if it is for this guest address, and returns its host address or 0. For a
    /// callee that the host ran and returned from.
    /// </summary>
    public static ulong TakeIfNewest(ref ulong pointer, ulong guest)
    {
        var entry = (ulong*)pointer;
        if (entry[0] != guest || guest == Nowhere)
        {
            return 0;
        }

        const ulong mask = (1ul << Log2Bytes) - 1;
        pointer = (pointer & ~mask) | ((pointer + EntryBytes) & mask);
        return entry[1];
    }

    public void Dispose() => NativeMemory.AlignedFree(_entries);
}
