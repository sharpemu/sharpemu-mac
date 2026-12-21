// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace SharpEmu.Core.Memory;

/// <summary>
/// Exact byte-range equality for guest-memory compares (<see cref="PhysicalVirtualMemory.TryCompare(ulong, ReadOnlySpan{byte}, out bool)"/>).
/// <see cref="MemoryExtensions.SequenceEqual{T}(ReadOnlySpan{T}, ReadOnlySpan{T})"/> tests a mask after every vector;
/// under Rosetta 2 that per-vector test (pmovmskb and a branch) translates poorly, so large compares XOR 64-byte runs,
/// OR the differences into one accumulator and test it once per block. A block ends after
/// <see cref="FirstBlockBytes"/> and then every <see cref="BlockBytes"/>, so a difference near the start still exits
/// early. Only Vector128 is used: Vector256 is not hardware accelerated in the x64 process under Rosetta.
/// </summary>
internal static class GuestBytesCompare
{
    /// <summary>
    /// Below this length the compare is SequenceEqual: the accumulating loop needs one whole 64-byte run (x64 under
    /// Rosetta, 2026-12-21: 64 B equal 1.13x, 128 B 1.5-1.8x, 4 KiB ~4x, 1-3 MiB 2.1-2.4x faster than SequenceEqual).
    /// </summary>
    internal const int SequenceEqualBelow = 64;

    /// <summary>
    /// Bytes before the first accumulator test, so a difference in the first line exits as early as SequenceEqual
    /// does (measured at parity, ~5 ns, at every size; a 256-byte first block cost ~+2 ns).
    /// </summary>
    internal const int FirstBlockBytes = 64;

    /// <summary>Bytes between accumulator tests after the first block.</summary>
    internal const int BlockBytes = 4096;

    /// <summary>True when both ranges have the same length and the same bytes.</summary>
    public static bool Equal(ReadOnlySpan<byte> left, ReadOnlySpan<byte> right)
    {
        if (left.Length != right.Length)
        {
            return false;
        }

        if (left.Length < SequenceEqualBelow || !Vector128.IsHardwareAccelerated)
        {
            return left.SequenceEqual(right);
        }

        return AccumulatedEqual(
            ref MemoryMarshal.GetReference(left),
            ref MemoryMarshal.GetReference(right),
            (nuint)left.Length);
    }

    // length >= 64. Runs of 64 bytes up to the last whole run, then the last 64 bytes (overlapping the previous run,
    // which is exact for equality) cover any tail.
    private static bool AccumulatedEqual(ref byte x, ref byte y, nuint length)
    {
        var runsEnd = length & ~(nuint)63;
        nuint index = 0;
        nuint blockEnd = Math.Min(runsEnd, FirstBlockBytes);
        while (true)
        {
            var difference = Vector128<byte>.Zero;
            for (; index < blockEnd; index += 64)
            {
                difference |= Run(ref x, ref y, index);
            }

            if (difference != Vector128<byte>.Zero)
            {
                return false;
            }

            if (index >= runsEnd)
            {
                break;
            }

            blockEnd = Math.Min(runsEnd, index + BlockBytes);
        }

        return index == length || Run(ref x, ref y, length - 64) == Vector128<byte>.Zero;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<byte> Run(ref byte x, ref byte y, nuint index) =>
        (Vector128.LoadUnsafe(ref x, index) ^ Vector128.LoadUnsafe(ref y, index)) |
        (Vector128.LoadUnsafe(ref x, index + 16) ^ Vector128.LoadUnsafe(ref y, index + 16)) |
        (Vector128.LoadUnsafe(ref x, index + 32) ^ Vector128.LoadUnsafe(ref y, index + 32)) |
        (Vector128.LoadUnsafe(ref x, index + 48) ^ Vector128.LoadUnsafe(ref y, index + 48));
}
