// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;

namespace SharpEmu.Cpu.Translation;

/// <summary>What an 80-bit pattern stands for.</summary>
internal enum ExtendedKind
{
    Zero,
    Denormal,
    Normal,
    Infinity,
    QuietNaN,
    SignalingNaN,

    /// <summary>A pattern without the leading 1 it should have, which every CPU since the 387 rejects.</summary>
    Unsupported,
}

/// <summary>An x87 register: 1 bit sign, 15 bits exponent, 64 bits significand with an explicit leading 1.</summary>
internal readonly record struct ExtendedNumber(ushort Head, ulong Significand)
{
    public const int Bias = 16383;
    public const int MaxExponent = 0x7FFF;
    public const ulong LeadingOne = 1ul << 63;
    private const ulong QuietBit = 1ul << 62;

    /// <summary>What an invalid operation gives.</summary>
    public static readonly ExtendedNumber Indefinite = new(0xFFFF, LeadingOne | QuietBit);

    public ExtendedNumber(bool negative, int exponent, ulong significand)
        : this((ushort)((negative ? 0x8000 : 0) | exponent), significand)
    {
    }

    public bool IsNegative => Head >> 15 != 0;

    public int Exponent => Head & MaxExponent;

    public bool IsNaN => Kind is ExtendedKind.QuietNaN or ExtendedKind.SignalingNaN;

    public ExtendedKind Kind => (Exponent, Significand) switch
    {
        (0, 0) => ExtendedKind.Zero,
        (0, _) => ExtendedKind.Denormal,
        (_, < LeadingOne) => ExtendedKind.Unsupported,
        (MaxExponent, LeadingOne) => ExtendedKind.Infinity,
        (MaxExponent, _) => (Significand & QuietBit) != 0 ? ExtendedKind.QuietNaN : ExtendedKind.SignalingNaN,
        _ => ExtendedKind.Normal,
    };

    public ExtendedNumber Negated => new((ushort)(Head ^ 0x8000), Significand);

    public ExtendedNumber Magnitude => new((ushort)(Head & MaxExponent), Significand);

    public ExtendedNumber Quieted => new(Head, Significand | QuietBit);

    public static ExtendedNumber Zero(bool negative) => new(negative, 0, 0);

    public static ExtendedNumber Infinity(bool negative) => new(negative, MaxExponent, LeadingOne);

    /// <summary>The exponent and significand with the leading 1 in place; the exponent of a denormal can be negative.</summary>
    public (int Exponent, ulong Significand) Normalized()
    {
        var shift = BitOperations.LeadingZeroCount(Significand);
        return (Math.Max(Exponent, 1) - shift, Significand << shift);
    }

    public static ExtendedNumber FromInteger(long value)
    {
        if (value == 0)
        {
            return default;
        }

        var magnitude = value < 0 ? 0 - (ulong)value : (ulong)value;
        var shift = BitOperations.LeadingZeroCount(magnitude);
        return new(value < 0, Bias + 63 - shift, magnitude << shift);
    }
}
