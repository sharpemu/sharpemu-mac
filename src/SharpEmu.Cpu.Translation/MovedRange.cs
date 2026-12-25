// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// Guest addresses the host cannot map, from <see cref="Start"/> up to but not including <see cref="End"/>. Their bytes
/// are <see cref="Offset"/> higher, and nothing is ever mapped at the addresses themselves.
/// </summary>
/// <remarks>
/// Translated code uses guest addresses as they are. An instruction that meets one of these therefore faults, once: it is
/// then translated again, with a look at every address it uses. The guest sees none of this. The stack pointer is not
/// looked at, so a guest stack in here has to be given out under its real address.
/// </remarks>
public readonly record struct MovedRange
{
    /// <param name="start">The first address.</param>
    /// <param name="end">The first one behind them.</param>
    /// <param name="offset">How much higher the bytes are: a power of two.</param>
    public MovedRange(ulong start, ulong end, ulong offset)
    {
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(end, start);
        Start = start;
        End = end;
        Offset = offset;
        if (!BitOperations.IsPow2(offset) || !Arm64Emitter.IsAddImmediate(First) || !Arm64Emitter.IsAddImmediate(Count))
        {
            throw new ArgumentException($"Translated code cannot look for 0x{start:X}-0x{end:X} (+0x{offset:X}).", nameof(start));
        }
    }

    public ulong Start { get; }

    public ulong End { get; }

    public ulong Offset { get; }

    /// <summary>Both ends are a multiple of two to the power of this.</summary>
    internal int GranuleShift => Math.Min(BitOperations.TrailingZeroCount(Start), BitOperations.TrailingZeroCount(End));

    internal ulong First => Start >> GranuleShift;

    internal ulong Count => (End - Start) >> GranuleShift;

    public bool Contains(ulong address) => address - Start < End - Start;

    /// <summary>Where the bytes of a guest address are.</summary>
    public ulong ToHost(ulong address) => Contains(address) ? address + Offset : address;
}
