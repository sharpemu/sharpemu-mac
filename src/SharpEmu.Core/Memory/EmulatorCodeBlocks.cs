// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Core.Memory;

/// <summary>
/// The blocks next to a guest image that the emulator filled with code: the trampolines the loader's patchers move guest
/// instructions into. They are mapped writable, but the guest does not know of them and never writes there, which
/// separates them from the code a JIT of the guest writes.
/// </summary>
internal static class EmulatorCodeBlocks
{
    private static readonly object Gate = new();
    private static (ulong Start, ulong End, object Owner)[] _blocks = [];

    internal static void Add(object owner, ulong start, ulong size)
    {
        lock (Gate)
        {
            Volatile.Write(ref _blocks, [.. _blocks, (start, checked(start + size), owner)]);
        }
    }

    /// <summary>Forgets the blocks of a memory that frees them.</summary>
    internal static void Remove(object owner)
    {
        lock (Gate)
        {
            Volatile.Write(ref _blocks, [.. _blocks.Where(block => !ReferenceEquals(block.Owner, owner))]);
        }
    }

    internal static bool Contains(ulong address)
    {
        foreach (var (start, end, _) in Volatile.Read(ref _blocks))
        {
            if (address >= start && address < end)
            {
                return true;
            }
        }

        return false;
    }
}
