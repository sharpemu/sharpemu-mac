// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;

namespace SharpEmu.Cpu.Translation;

/// <summary>The rounding control of x87 and SSE.</summary>
internal enum ExtendedRounding
{
    Nearest,
    Down,
    Up,
    Zero,
}

/// <summary>
/// The arithmetic of one x87 instruction, exact to the last bit. ARM64 has nothing for 80-bit numbers.
/// All exceptions count as masked: they are collected in <see cref="Flags"/> and give the masked result.
/// </summary>
/// <param name="rounding">How to round.</param>
/// <param name="precision">How many bits of a significand add, sub, mul, div and sqrt keep: 64, 53 or 24.</param>
internal ref struct ExtendedMath(ExtendedRounding rounding, int precision)
{
    // Positions in the status word.
    public const int Invalid = 0x01;
    public const int DenormalOperand = 0x02;
    public const int DivideByZero = 0x04;
    public const int Overflow = 0x08;
    public const int Underflow = 0x10;
    public const int Inexact = 0x20;

    /// <summary>C1: the magnitude was rounded up.</summary>
    public const int RoundedUp = 0x200;

    /// <summary>What the instruction raised, as bits of the status word.</summary>
    public int Flags { get; private set; }

    /// <summary>
    /// A memory operand was a denormal in its own format. Next to a NaN or an empty register that does not count.
    /// </summary>
    private bool _hadDenormal;

    public ExtendedNumber Add(ExtendedNumber a, ExtendedNumber b)
    {
        if (TryPropagate(a, b, out var result))
        {
            return result;
        }

        var (first, second) = (a.Kind, b.Kind);
        if (first == ExtendedKind.Infinity || second == ExtendedKind.Infinity)
        {
            if (first == second && a.IsNegative != b.IsNegative)
            {
                return Fail();
            }

            NoteDenormals(a, b);
            return first == ExtendedKind.Infinity ? a : b;
        }

        NoteDenormals(a, b);
        if (first == ExtendedKind.Zero && second == ExtendedKind.Zero)
        {
            return ExtendedNumber.Zero(a.IsNegative == b.IsNegative ? a.IsNegative : rounding == ExtendedRounding.Down);
        }

        if (first == ExtendedKind.Zero || second == ExtendedKind.Zero)
        {
            // Still rounded: the precision may be less than the operand has.
            var other = first == ExtendedKind.Zero ? b : a;
            var (e, significand) = other.Normalized();
            return Rounded(other.IsNegative, e, significand, 0, precision);
        }

        var (exponentA, significandA) = a.Normalized();
        var (exponentB, significandB) = b.Normalized();
        if (exponentA < exponentB || exponentA == exponentB && significandA < significandB)
        {
            (a, b) = (b, a);
            (exponentA, exponentB) = (exponentB, exponentA);
            (significandA, significandB) = (significandB, significandA);
        }

        // One bit is left for a carry; 63 below keep what the shift loses exact enough to round.
        var large = (UInt128)significandA << 63;
        var small = ShiftRight((UInt128)significandB << 63, exponentA - exponentB);
        var sum = a.IsNegative == b.IsNegative ? large + small : large - small;
        if (sum == UInt128.Zero)
        {
            return ExtendedNumber.Zero(rounding == ExtendedRounding.Down);
        }

        var shift = (int)UInt128.LeadingZeroCount(sum);
        sum <<= shift;
        return Rounded(a.IsNegative, exponentA + 1 - shift, (ulong)(sum >> 64), (ulong)sum, precision);
    }

    public ExtendedNumber Subtract(ExtendedNumber a, ExtendedNumber b) => Add(a, b.IsNaN ? b : b.Negated);

    public ExtendedNumber Multiply(ExtendedNumber a, ExtendedNumber b)
    {
        if (TryPropagate(a, b, out var result))
        {
            return result;
        }

        var negative = a.IsNegative != b.IsNegative;
        var (first, second) = (a.Kind, b.Kind);
        if (first == ExtendedKind.Infinity || second == ExtendedKind.Infinity)
        {
            if (first == ExtendedKind.Zero || second == ExtendedKind.Zero)
            {
                return Fail();
            }

            NoteDenormals(a, b);
            return ExtendedNumber.Infinity(negative);
        }

        NoteDenormals(a, b);
        if (first == ExtendedKind.Zero || second == ExtendedKind.Zero)
        {
            return ExtendedNumber.Zero(negative);
        }

        var (exponentA, significandA) = a.Normalized();
        var (exponentB, significandB) = b.Normalized();
        var high = Math.BigMul(significandA, significandB, out var low);
        var exponent = exponentA + exponentB - ExtendedNumber.Bias + 1;
        if (high < ExtendedNumber.LeadingOne)
        {
            high = high << 1 | low >> 63;
            low <<= 1;
            exponent--;
        }

        return Rounded(negative, exponent, high, low, precision);
    }

    public ExtendedNumber Divide(ExtendedNumber a, ExtendedNumber b)
    {
        if (TryPropagate(a, b, out var result))
        {
            return result;
        }

        var negative = a.IsNegative != b.IsNegative;
        var (first, second) = (a.Kind, b.Kind);
        if (first == second && first is ExtendedKind.Infinity or ExtendedKind.Zero)
        {
            return Fail();
        }

        if (first == ExtendedKind.Infinity)
        {
            NoteDenormals(a, b);
            return ExtendedNumber.Infinity(negative);
        }

        if (second == ExtendedKind.Zero)
        {
            Flags |= DivideByZero;
            return ExtendedNumber.Infinity(negative);
        }

        NoteDenormals(a, b);
        if (first == ExtendedKind.Zero || second == ExtendedKind.Infinity)
        {
            return ExtendedNumber.Zero(negative);
        }

        var (exponentA, significandA) = a.Normalized();
        var (exponentB, significandB) = b.Normalized();
        var exponent = exponentA - exponentB + ExtendedNumber.Bias;
        var dividend = (UInt128)significandA << 63;
        if (significandA < significandB)
        {
            dividend <<= 1;
            exponent--;
        }

        var (quotient, rest) = UInt128.DivRem(dividend, significandB);
        var (fraction, sticky) = UInt128.DivRem(rest << 64, significandB);
        return Rounded(negative, exponent, (ulong)quotient, (ulong)fraction | (sticky != UInt128.Zero ? 1ul : 0), precision);
    }

    public ExtendedNumber SquareRoot(ExtendedNumber a)
    {
        if (TryPropagate(a, out var result))
        {
            return result;
        }

        if (a.Kind == ExtendedKind.Zero)
        {
            return a;
        }

        if (a.IsNegative)
        {
            return Fail();
        }

        if (a.Kind == ExtendedKind.Infinity)
        {
            return a;
        }

        NoteDenormals(a, a);
        var (exponent, significand) = a.Normalized();
        var power = exponent - ExtendedNumber.Bias;

        // The square root of a number between 2^126 and 2^128 has 64 bits.
        var square = (UInt128)significand << ((power & 1) == 0 ? 63 : 64);
        ulong root = 0;
        for (var bit = ExtendedNumber.LeadingOne; bit != 0; bit >>= 1)
        {
            var tried = root | bit;
            if ((UInt128)tried * tried <= square)
            {
                root = tried;
            }
        }

        // (root + 1/2)^2 is root^2 + root + 1/4, so a larger rest means more than half a unit. Exactly half cannot be.
        var rest = square - ((UInt128)root * root);
        var fraction = rest == UInt128.Zero ? 0 : rest > root ? 3ul << 62 : 1ul << 62;
        return Rounded(false, (power >> 1) + ExtendedNumber.Bias, root, fraction, precision);
    }

    /// <summary>
    /// fprem and fprem1: the exact rest of a division whose quotient is rounded towards zero or to the nearest
    /// integer. Like the CPU it does at most 63 bits of the quotient; <paramref name="partial"/> asks for another call.
    /// </summary>
    public ExtendedNumber Remainder(ExtendedNumber a, ExtendedNumber b, bool nearest, out int quotient, out bool partial)
    {
        (quotient, partial) = (0, false);
        if (TryPropagate(a, b, out var result))
        {
            return result;
        }

        if (a.Kind == ExtendedKind.Infinity || b.Kind == ExtendedKind.Zero)
        {
            return Fail();
        }

        NoteDenormals(a, b);
        if (a.Kind == ExtendedKind.Zero || b.Kind == ExtendedKind.Infinity)
        {
            return Unchanged(a);
        }

        var (exponentA, significandA) = a.Normalized();
        var (exponentB, significandB) = b.Normalized();
        var distance = exponentA - exponentB;
        if (distance < (nearest ? -1 : 0))
        {
            return Unchanged(a);
        }

        if (distance >= 64)
        {
            // Takes a multiple of b off that leaves a smaller number with the same rest.
            partial = true;
            var step = (distance & 31) | 32;
            var left = ((UInt128)significandA << step) % significandB;
            return Exact(a.IsNegative, exponentA - step, (ulong)left);
        }

        // In units of the smaller exponent, which is a's only when it is just one below.
        UInt128 dividend = significandA, divisor = significandB;
        var unit = exponentB;
        if (distance < 0)
        {
            divisor <<= 1;
            unit = exponentA;
        }
        else
        {
            dividend <<= distance;
        }

        var (whole, rest) = UInt128.DivRem(dividend, divisor);
        var negative = a.IsNegative;
        if (nearest && (rest << 1 > divisor || rest << 1 == divisor && !UInt128.IsEvenInteger(whole)))
        {
            rest = divisor - rest;
            whole += UInt128.One;
            negative = !negative;
        }

        quotient = (int)((ulong)whole & 7);
        return rest == UInt128.Zero ? ExtendedNumber.Zero(a.IsNegative) : Exact(negative, unit, (ulong)rest);
    }

    /// <summary>frndint.</summary>
    public ExtendedNumber RoundToInteger(ExtendedNumber a)
    {
        if (TryPropagate(a, out var result))
        {
            return result;
        }

        NoteDenormals(a, a);
        if (a.Kind is ExtendedKind.Zero or ExtendedKind.Infinity || a.Exponent >= ExtendedNumber.Bias + 63)
        {
            return a;
        }

        var integer = Integer(a, rounding);
        if (integer == 0)
        {
            return ExtendedNumber.Zero(a.IsNegative);
        }

        var shift = BitOperations.LeadingZeroCount(integer);
        return new(a.IsNegative, ExtendedNumber.Bias + 63 - shift, integer << shift);
    }

    /// <summary>fist and fisttp. What does not fit becomes the most negative integer.</summary>
    public long ToInteger(ExtendedNumber a, int bits, bool truncate)
    {
        var indefinite = long.MinValue >> (64 - bits);
        if (a.Kind == ExtendedKind.Zero)
        {
            return 0;
        }

        if (a.Kind is not (ExtendedKind.Normal or ExtendedKind.Denormal) || a.Exponent > ExtendedNumber.Bias + 63)
        {
            Flags |= Invalid;
            return indefinite;
        }

        var before = Flags;
        var integer = Integer(a, truncate ? ExtendedRounding.Zero : rounding);
        var limit = 1ul << (bits - 1);
        if (integer > limit || integer == limit && !a.IsNegative)
        {
            Flags = before | Invalid;
            return indefinite;
        }

        return a.IsNegative ? (long)(0 - integer) : (long)integer;
    }

    /// <summary>fscale: a times two to the integer part of b.</summary>
    public ExtendedNumber Scale(ExtendedNumber a, ExtendedNumber b)
    {
        if (TryPropagate(a, b, out var result))
        {
            return result;
        }

        var (first, second) = (a.Kind, b.Kind);
        if (second == ExtendedKind.Infinity)
        {
            if (first == (b.IsNegative ? ExtendedKind.Infinity : ExtendedKind.Zero))
            {
                return Fail();
            }

            NoteDenormals(a, b);
            return b.IsNegative ? ExtendedNumber.Zero(a.IsNegative) : ExtendedNumber.Infinity(a.IsNegative);
        }

        NoteDenormals(a, b);
        if (first is ExtendedKind.Zero or ExtendedKind.Infinity || b.Exponent < ExtendedNumber.Bias)
        {
            return Unchanged(a);
        }

        // More than this overflows or underflows from anywhere.
        const int furthest = 1 << 16;
        var power = b.Exponent > ExtendedNumber.Bias + 16 ? furthest : (int)(b.Significand >> (ExtendedNumber.Bias + 63 - b.Exponent));
        var (exponent, significand) = a.Normalized();
        return Rounded(a.IsNegative, exponent + (b.IsNegative ? -power : power), significand, 0, 64);
    }

    /// <summary>fxtract: the exponent and the significand as numbers.</summary>
    public (ExtendedNumber Exponent, ExtendedNumber Significand) Extract(ExtendedNumber a)
    {
        if (TryPropagate(a, out var result))
        {
            return (result, result);
        }

        switch (a.Kind)
        {
            case ExtendedKind.Zero:
                Flags |= DivideByZero;
                return (ExtendedNumber.Infinity(true), a);
            case ExtendedKind.Infinity:
                return (ExtendedNumber.Infinity(false), a);
        }

        NoteDenormals(a, a);
        var (exponent, significand) = a.Normalized();
        return (ExtendedNumber.FromInteger(exponent - ExtendedNumber.Bias), new(a.IsNegative, ExtendedNumber.Bias, significand));
    }

    /// <summary>
    /// Null when the two have no order. <paramref name="quiet"/> accepts quiet NaNs, as fucom does.
    /// </summary>
    public int? Compare(ExtendedNumber a, ExtendedNumber b, bool quiet)
    {
        var (first, second) = (a.Kind, b.Kind);
        if (first is ExtendedKind.Unsupported or ExtendedKind.SignalingNaN || second is ExtendedKind.Unsupported or ExtendedKind.SignalingNaN)
        {
            Flags |= Invalid;
            return null;
        }

        if (first == ExtendedKind.QuietNaN || second == ExtendedKind.QuietNaN)
        {
            Flags |= quiet ? 0 : Invalid;
            return null;
        }

        NoteDenormals(a, b);
        if (first == ExtendedKind.Zero && second == ExtendedKind.Zero)
        {
            return 0;
        }

        if (a.IsNegative != b.IsNegative)
        {
            return a.IsNegative ? -1 : 1;
        }

        // With the leading 1 stored, a denormal has the exponent of the smallest normal number.
        var order = Math.Max(a.Exponent, 1).CompareTo(Math.Max(b.Exponent, 1));
        order = order != 0 ? order : a.Significand.CompareTo(b.Significand);
        return a.IsNegative ? -order : order;
    }

    /// <summary>What fld makes of a single or double that <see cref="FromDouble"/> or <see cref="FromSingle"/> returned.</summary>
    public ExtendedNumber Load(ExtendedNumber a)
    {
        if (TryPropagate(a, out var result))
        {
            return result;
        }

        NoteDenormals(a, a);
        return a;
    }

    /// <summary>The same number as an operand of this instruction. A signaling NaN stays one.</summary>
    public ExtendedNumber FromDouble(ulong bits) => FromBinary(bits >> 63 != 0, (int)(bits >> 52) & 0x7FF, bits << 12, 11);

    public ExtendedNumber FromSingle(uint bits) => FromBinary(bits >> 31 != 0, (int)(bits >> 23) & 0xFF, (ulong)bits << 41, 8);

    public ulong ToDouble(ExtendedNumber a) => ToBinary(a, 53, 11);

    public uint ToSingle(ExtendedNumber a) => (uint)ToBinary(a, 24, 8);

    /// <param name="negative">The sign.</param>
    /// <param name="exponent">The exponent as stored.</param>
    /// <param name="fraction">The fraction, moved to the top.</param>
    /// <param name="exponentBits">How long the exponent is.</param>
    private ExtendedNumber FromBinary(bool negative, int exponent, ulong fraction, int exponentBits)
    {
        var top = (1 << exponentBits) - 1;
        if (exponent == top)
        {
            return new(negative, ExtendedNumber.MaxExponent, ExtendedNumber.LeadingOne | fraction >> 1);
        }

        var bias = ExtendedNumber.Bias - (top >> 1);
        if (exponent != 0)
        {
            return new(negative, exponent + bias, ExtendedNumber.LeadingOne | fraction >> 1);
        }

        if (fraction == 0)
        {
            return ExtendedNumber.Zero(negative);
        }

        _hadDenormal = true;
        var shift = BitOperations.LeadingZeroCount(fraction);
        return new(negative, bias - shift, fraction << shift);
    }

    private ulong ToBinary(ExtendedNumber a, int significandBits, int exponentBits)
    {
        var top = (1 << exponentBits) - 1;
        if (TryPropagate(a, out var special) || a.Kind == ExtendedKind.Infinity)
        {
            special = a.Kind == ExtendedKind.Infinity ? a : special;
            return Pack(special.IsNegative, top, special.Significand);
        }

        if (a.Kind == ExtendedKind.Zero)
        {
            return Pack(a.IsNegative, 0, 0);
        }

        var (exponent, significand) = a.Normalized();
        (exponent, significand) = Round(a.IsNegative, exponent - ExtendedNumber.Bias + (top >> 1), significand, 0, significandBits, top);
        return Pack(a.IsNegative, exponent, significand);

        ulong Pack(bool negative, int stored, ulong bits) =>
            (negative ? 1ul << (significandBits - 1 + exponentBits) : 0) | (ulong)stored << (significandBits - 1) |
            bits << 1 >> (65 - significandBits);
    }

    private ExtendedNumber Fail()
    {
        Flags |= Invalid;
        return ExtendedNumber.Indefinite;
    }

    private void NoteDenormals(ExtendedNumber a, ExtendedNumber b) =>
        Flags |= _hadDenormal || a.Kind == ExtendedKind.Denormal || b.Kind == ExtendedKind.Denormal ? DenormalOperand : 0;

    /// <summary>A result that is the operand itself, with the exponent every CPU gives a denormal that has its leading 1.</summary>
    private static ExtendedNumber Unchanged(ExtendedNumber a) =>
        a.Exponent == 0 && a.Significand >= ExtendedNumber.LeadingOne ? new(a.IsNegative, 1, a.Significand) : a;

    private bool TryPropagate(ExtendedNumber a, out ExtendedNumber result) => TryPropagate(a, default, out result);

    /// <summary>
    /// The result if an operand is a NaN or has no meaning. Of two NaNs a quiet one wins, then the one with the larger
    /// significand, then the positive one.
    /// </summary>
    private bool TryPropagate(ExtendedNumber a, ExtendedNumber b, out ExtendedNumber result)
    {
        var (first, second) = (a.Kind, b.Kind);
        result = default;
        if (first == ExtendedKind.Unsupported || second == ExtendedKind.Unsupported)
        {
            result = Fail();
            return true;
        }

        if (!a.IsNaN && !b.IsNaN)
        {
            // The conversion raises this even for a division by zero, where a denormal register does not.
            Flags |= _hadDenormal ? DenormalOperand : 0;
            return false;
        }

        Flags |= first == ExtendedKind.SignalingNaN || second == ExtendedKind.SignalingNaN ? Invalid : 0;
        if (!a.IsNaN || !b.IsNaN)
        {
            result = a.IsNaN ? a : b;
        }
        else if (first != second)
        {
            result = first == ExtendedKind.QuietNaN ? a : b;
        }
        else if (a.Significand != b.Significand)
        {
            result = a.Significand > b.Significand ? a : b;
        }
        else
        {
            result = a.IsNegative ? b : a;
        }

        result = result.Quieted;
        return true;
    }

    /// <summary>The integer part of a number below 2^64 after rounding.</summary>
    private ulong Integer(ExtendedNumber a, ExtendedRounding mode)
    {
        var shift = ExtendedNumber.Bias + 63 - a.Exponent;
        var value = ShiftRight(new UInt128(a.Significand, 0), shift);
        var integer = (ulong)(value >> 64);
        var fraction = (ulong)value;
        if (fraction == 0)
        {
            return integer;
        }

        Flags |= Inexact;
        if (RoundsUp(mode, a.IsNegative, (integer & 1) != 0, fraction.CompareTo(ExtendedNumber.LeadingOne)))
        {
            Flags |= RoundedUp;
            integer++;
        }

        return integer;
    }

    /// <summary>A result that needs no rounding: the significand is counted in units of the exponent's last bit.</summary>
    private static ExtendedNumber Exact(bool negative, int exponent, ulong significand)
    {
        if (significand == 0)
        {
            return ExtendedNumber.Zero(negative);
        }

        var shift = BitOperations.LeadingZeroCount(significand);
        exponent -= shift;
        significand <<= shift;
        return exponent > 0 ? new(negative, exponent, significand) : new(negative, 0, significand >> (1 - exponent));
    }

    private ExtendedNumber Rounded(bool negative, int exponent, ulong high, ulong low, int bits)
    {
        (exponent, var significand) = Round(negative, exponent, high, low, bits, ExtendedNumber.MaxExponent);
        return new(negative, exponent, significand);
    }

    /// <summary>
    /// Rounds a normalized significand of 128 bits, the last of which may stand for any number of further ones, to
    /// <paramref name="bits"/>. Exponent 0 is that of zero and denormals, <paramref name="top"/> that of infinity.
    /// </summary>
    private (int Exponent, ulong Significand) Round(bool negative, int exponent, ulong high, ulong low, int bits, int top)
    {
        var value = new UInt128(high, low);
        var unit = UInt128.One << (128 - bits);
        var half = unit >> 1;
        var rest = value & (unit - UInt128.One);

        // Too small is judged by the result without a limit on the exponent.
        var tiny = exponent < 0 || exponent == 0 &&
            !(value - rest == UInt128.Zero - unit && RoundsUp(rounding, negative, true, rest.CompareTo(half), rest != UInt128.Zero));
        if (exponent <= 0)
        {
            value = ShiftRight(value, 1 - exponent);
            rest = value & (unit - UInt128.One);
            exponent = 0;
        }

        value -= rest;
        if (rest != UInt128.Zero)
        {
            Flags |= Inexact | (tiny ? Underflow : 0);
            if (RoundsUp(rounding, negative, (value & unit) != UInt128.Zero, rest.CompareTo(half)))
            {
                Flags |= RoundedUp;
                value += unit;
                if (value == UInt128.Zero)
                {
                    value = UInt128.One << 127;
                    exponent++;
                }
            }
        }

        if (exponent == 0 && value >> 127 != UInt128.Zero)
        {
            exponent = 1;
        }

        if (exponent < top)
        {
            return (exponent, (ulong)(value >> 64));
        }

        Flags = (Flags & ~RoundedUp) | Overflow | Inexact;
        if (!RoundsUp(rounding, negative, true, 1))
        {
            return (top - 1, ulong.MaxValue << (64 - bits));
        }

        Flags |= RoundedUp;
        return (top, ExtendedNumber.LeadingOne);
    }

    /// <param name="mode">The rounding.</param>
    /// <param name="negative">The sign.</param>
    /// <param name="odd">Whether the last bit that stays is set.</param>
    /// <param name="toHalf">How the part that goes compares to half a unit.</param>
    /// <param name="inexact">Whether there is such a part.</param>
    private static bool RoundsUp(ExtendedRounding mode, bool negative, bool odd, int toHalf, bool inexact = true) => inexact && mode switch
    {
        ExtendedRounding.Nearest => toHalf > 0 || toHalf == 0 && odd,
        ExtendedRounding.Down => negative,
        ExtendedRounding.Up => !negative,
        _ => false,
    };

    /// <summary>Shifts right; the last bit also stands for everything that falls out.</summary>
    private static UInt128 ShiftRight(UInt128 value, int count)
    {
        if (count == 0)
        {
            return value;
        }

        if (count >= 128)
        {
            return value == UInt128.Zero ? value : UInt128.One;
        }

        var lost = value << (128 - count);
        return value >> count | (lost == UInt128.Zero ? UInt128.Zero : UInt128.One);
    }
}
