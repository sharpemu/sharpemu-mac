// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// How many of a set of guest addresses lie in each 2 MiB block, for asking whether any may lie in a range of any size
/// without a walk over the set: an arena of hundreds of MiB is a few hundred counts, looked at as whole vectors. Not
/// synchronized; the holder's lock covers it.
/// </summary>
internal sealed class MetalStartBlocks
{
    internal const int BlockBits = 21;
    private const int LastBlock = (1 << (MetalImagePageOwners.AddressSpaceBits - BlockBits)) - 1;

    // Made with the first address: most hosts of a test run, and titles without such metadata, never have one.
    private int[]? _counts;

    // Whatever lies past the tracked address space shares the last block.
    private static int BlockOf(ulong address) => (int)Math.Min(address >> BlockBits, LastBlock);

    public void Add(ulong address) => (_counts ??= new int[LastBlock + 1])[BlockOf(address)]++;

    public void Remove(ulong address)
    {
        if (_counts is null || --_counts[BlockOf(address)] < 0)
        {
            throw GpuFatal.Fatal($"An address left a block it was never counted in: address=0x{address:X16}.");
        }
    }

    /// <summary>False only when none of the addresses lies in [first, last].</summary>
    public bool MayHold(ulong first, ulong last)
    {
        if (_counts is not { } counts)
        {
            return false;
        }

        var block = BlockOf(first);
        return counts.AsSpan(block, BlockOf(last) - block + 1).ContainsAnyExcept(0);
    }
}
