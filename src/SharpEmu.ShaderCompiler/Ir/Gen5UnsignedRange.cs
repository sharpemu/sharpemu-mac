// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;

namespace SharpEmu.ShaderCompiler.Ir;

/// <summary>
/// What is known of a 32-bit register read as an unsigned number: it lies in <see cref="Low"/>..<see cref="High"/> and has
/// none of the bits in <see cref="Zeros"/>. Every operation here gives a range that holds the instruction's result for all
/// operands in the ranges it was given; a sum or product that may pass 2^32 for some of them and not for others is
/// <see cref="Any"/>, because the results lie at both ends.
/// </summary>
public readonly record struct Gen5UnsignedRange
{
    private const long Wrap = 1L << 32;

    public static readonly Gen5UnsignedRange Any = new(0, uint.MaxValue, 0);

    private Gen5UnsignedRange(uint low, uint high, uint zeros)
    {
        Low = low;
        High = high;
        Zeros = zeros;
    }

    public uint Low { get; }

    public uint High { get; }

    /// <summary>Bits that are 0 in every value.</summary>
    public uint Zeros { get; }

    public bool IsConstant => Low == High;

    public bool IsAny => Low == 0 && High == uint.MaxValue && Zeros == 0;

    public static Gen5UnsignedRange Constant(uint value) => new(value, value, ~value);

    public static Gen5UnsignedRange Between(uint low, uint high) => Make(low, high, 0);

    /// <summary>Whether <paramref name="value"/> is one of the values described.</summary>
    public bool Contains(uint value) => value >= Low && value <= High && (value & Zeros) == 0;

    // The two descriptions tighten each other: no value passes the bits that may be set, and none has a bit above the
    // highest one of the upper bound. A contradiction (a path that cannot run) keeps a range that is not empty.
    private static Gen5UnsignedRange Make(uint low, uint high, uint zeros)
    {
        high = Math.Min(high, ~zeros);
        zeros |= ~BitsBelowOrAt(high);
        return low >= high ? Constant(high) : new Gen5UnsignedRange(low, high, zeros);
    }

    private static uint BitsBelowOrAt(uint value) =>
        value == 0 ? 0 : uint.MaxValue >> BitOperations.LeadingZeroCount(value);

    private static uint LowBits(int count) => count >= 32 ? uint.MaxValue : (1u << count) - 1;

    // How many low bits are 0 in every value.
    private int TrailingZeros => Zeros == uint.MaxValue ? 32 : BitOperations.TrailingZeroCount(~Zeros);

    /// <summary>The values of either: what a register holds where two paths meet.</summary>
    public static Gen5UnsignedRange Union(Gen5UnsignedRange a, Gen5UnsignedRange b) =>
        a == b ? a : new(Math.Min(a.Low, b.Low), Math.Max(a.High, b.High), a.Zeros & b.Zeros);

    /// <summary>A union that ends: a bound that moved since <paramref name="known"/> goes to its limit at once.</summary>
    public static Gen5UnsignedRange Widen(Gen5UnsignedRange known, Gen5UnsignedRange next)
    {
        var union = Union(known, next);
        if (union == known)
        {
            return known;
        }

        // Known zero bits only ever get fewer, at most 32 times. Those above the bound were derived from it.
        var zeros = union.High > known.High ? union.Zeros & BitsBelowOrAt(known.High) : union.Zeros;
        // The limit is the largest signed number first: a signed test in the loop bounds only what cannot be negative.
        var high = union.High == known.High ? union.High : union.High <= int.MaxValue ? int.MaxValue : uint.MaxValue;
        return Make(union.Low < known.Low ? 0 : union.Low, high, zeros);
    }

    /// <summary>The sum of the terms, each added or subtracted, modulo 2^32.</summary>
    public static Gen5UnsignedRange Sum(params ReadOnlySpan<(Gen5UnsignedRange Value, bool Subtract)> terms)
    {
        long low = 0, high = 0;
        var trailing = 32;
        foreach (var (value, subtract) in terms)
        {
            low += subtract ? -(long)value.High : value.Low;
            high += subtract ? -(long)value.Low : value.High;
            trailing = Math.Min(trailing, value.TrailingZeros);
        }

        // One multiple of 2^32 has to come off all the sums, or they are spread over both ends.
        var turns = FloorDivide(low);
        return turns == FloorDivide(high)
            ? Make((uint)(low - (turns * Wrap)), (uint)(high - (turns * Wrap)), LowBits(trailing))
            : Make(0, uint.MaxValue, LowBits(trailing));
    }

    private static long FloorDivide(long value) => value >> 32;

    public static Gen5UnsignedRange operator +(Gen5UnsignedRange a, Gen5UnsignedRange b) => Sum((a, false), (b, false));

    public static Gen5UnsignedRange operator -(Gen5UnsignedRange a, Gen5UnsignedRange b) => Sum((a, false), (b, true));

    public static Gen5UnsignedRange operator *(Gen5UnsignedRange a, Gen5UnsignedRange b)
    {
        var zeros = LowBits(a.TrailingZeros + b.TrailingZeros);
        var high = (ulong)a.High * b.High;
        return high <= uint.MaxValue ? Make(a.Low * b.Low, (uint)high, zeros) : Make(0, uint.MaxValue, zeros);
    }

    /// <summary>The upper 32 bits of the unsigned product.</summary>
    public static Gen5UnsignedRange MultiplyHigh(Gen5UnsignedRange a, Gen5UnsignedRange b) =>
        Make((uint)(((ulong)a.Low * b.Low) >> 32), (uint)(((ulong)a.High * b.High) >> 32), 0);

    public static Gen5UnsignedRange operator &(Gen5UnsignedRange a, Gen5UnsignedRange b)
    {
        if (a.IsConstant && b.IsConstant)
        {
            return Constant(a.Low & b.Low);
        }

        // A mask that covers every bit the other may have leaves it alone.
        if (b.IsConstant && (~a.Zeros & ~b.Low) == 0)
        {
            return a;
        }

        return a.IsConstant && (~b.Zeros & ~a.Low) == 0 ? b : Make(0, Math.Min(a.High, b.High), a.Zeros | b.Zeros);
    }

    public static Gen5UnsignedRange operator |(Gen5UnsignedRange a, Gen5UnsignedRange b) =>
        Disjoint(a, b) ? a + b : a.IsConstant && b.IsConstant ? Constant(a.Low | b.Low)
        : Make(Math.Max(a.Low, b.Low), AtMostSum(a, b), a.Zeros & b.Zeros);

    public static Gen5UnsignedRange operator ^(Gen5UnsignedRange a, Gen5UnsignedRange b) =>
        Disjoint(a, b) ? a + b : a.IsConstant && b.IsConstant ? Constant(a.Low ^ b.Low)
        : Make(0, AtMostSum(a, b), a.Zeros & b.Zeros);

    public static Gen5UnsignedRange operator ~(Gen5UnsignedRange a) => Make(~a.High, ~a.Low, 0);

    // No bit set in both: OR and XOR are the sum.
    private static bool Disjoint(Gen5UnsignedRange a, Gen5UnsignedRange b) => (~a.Zeros & ~b.Zeros) == 0;

    private static uint AtMostSum(Gen5UnsignedRange a, Gen5UnsignedRange b) =>
        (uint)Math.Min((ulong)a.High + b.High, uint.MaxValue);

    // A shift amount's low five bits are what the hardware takes.
    private static Gen5UnsignedRange ShiftAmount(Gen5UnsignedRange amount) => amount & Constant(31);

    public static Gen5UnsignedRange ShiftLeft(Gen5UnsignedRange value, Gen5UnsignedRange amount)
    {
        amount = ShiftAmount(amount);
        int least = (int)amount.Low, most = (int)amount.High;
        var zeros = amount.IsConstant ? (value.Zeros << least) | LowBits(least) : LowBits(Math.Min(value.TrailingZeros + least, 32));
        return (ulong)value.High << most <= uint.MaxValue
            ? Make(value.Low << least, value.High << most, zeros)
            : Make(0, uint.MaxValue, zeros);
    }

    public static Gen5UnsignedRange ShiftRight(Gen5UnsignedRange value, Gen5UnsignedRange amount)
    {
        amount = ShiftAmount(amount);
        return Make(value.Low >> (int)amount.High, value.High >> (int)amount.Low,
            amount.IsConstant ? (value.Zeros >> (int)amount.Low) | ~(uint.MaxValue >> (int)amount.Low) : 0);
    }

    /// <summary>An arithmetic shift is the logical one while the sign is known to be clear.</summary>
    public static Gen5UnsignedRange ShiftRightSigned(Gen5UnsignedRange value, Gen5UnsignedRange amount) =>
        value.High <= int.MaxValue ? ShiftRight(value, amount) : Any;

    /// <summary>The bits of value at offset, <paramref name="width"/> of them.</summary>
    public static Gen5UnsignedRange Field(Gen5UnsignedRange value, Gen5UnsignedRange offset, uint width) =>
        ShiftRight(value, offset) & Constant(LowBits((int)width));

    public static Gen5UnsignedRange Min(Gen5UnsignedRange a, Gen5UnsignedRange b) =>
        Make(Math.Min(a.Low, b.Low), Math.Min(a.High, b.High), a.Zeros & b.Zeros);

    public static Gen5UnsignedRange Max(Gen5UnsignedRange a, Gen5UnsignedRange b) =>
        Make(Math.Max(a.Low, b.Low), Math.Max(a.High, b.High), a.Zeros & b.Zeros);

    /// <summary>The number of bits set.</summary>
    public static Gen5UnsignedRange PopCount(Gen5UnsignedRange value) =>
        value.IsConstant ? Constant((uint)BitOperations.PopCount(value.Low))
        : Make(value.Low == 0 ? 0u : 1u, (uint)BitOperations.PopCount(~value.Zeros), 0);

    /// <summary>The same values as signed numbers.</summary>
    public (int Low, int High) Signed =>
        High <= int.MaxValue || Low > int.MaxValue ? ((int)Low, (int)High) : (int.MinValue, int.MaxValue);

    /// <summary>The signed numbers low..high read as unsigned ones.</summary>
    public static Gen5UnsignedRange FromSigned(int low, int high) =>
        low >= 0 || high < 0 ? Between((uint)low, (uint)high) : Any;

    /// <summary>The values that compare below, at or above <paramref name="other"/> as <paramref name="relation"/> says.</summary>
    public Gen5UnsignedRange Where(Gen5Relation relation, Gen5UnsignedRange other, bool signed)
    {
        if (relation is Gen5Relation.Equal)
        {
            return Make(Math.Max(Low, other.Low), Math.Min(High, other.High), Zeros | other.Zeros);
        }

        if (relation is Gen5Relation.NotEqual)
        {
            return !other.IsConstant || IsConstant ? this
                : other.Low == Low ? Make(Low + 1, High, Zeros)
                : other.Low == High ? Make(Low, High - 1, Zeros)
                : this;
        }

        if (!signed)
        {
            return relation switch
            {
                Gen5Relation.Less when other.High > 0 => AtMost(other.High - 1),
                Gen5Relation.LessOrEqual => AtMost(other.High),
                Gen5Relation.Greater when other.Low < uint.MaxValue => AtLeast(other.Low + 1),
                Gen5Relation.GreaterOrEqual => AtLeast(other.Low),
                _ => this,
            };
        }

        // Below a signed bound lie all the negative numbers too, so it bounds only what is known not to be one.
        var (low, high) = Signed;
        var (otherLow, otherHigh) = other.Signed;
        switch (relation)
        {
            case Gen5Relation.Less when otherHigh > int.MinValue:
                high = Math.Min(high, otherHigh - 1);
                break;
            case Gen5Relation.LessOrEqual:
                high = Math.Min(high, otherHigh);
                break;
            case Gen5Relation.Greater when otherLow < int.MaxValue:
                low = Math.Max(low, otherLow + 1);
                break;
            case Gen5Relation.GreaterOrEqual:
                low = Math.Max(low, otherLow);
                break;
        }

        if (low > high || (low < 0 && high >= 0))
        {
            return this;
        }

        return Make(Math.Max(Low, (uint)low), Math.Min(High, (uint)high), Zeros);
    }

    private Gen5UnsignedRange AtMost(uint bound) => bound < Low ? this : Make(Low, Math.Min(High, bound), Zeros);

    private Gen5UnsignedRange AtLeast(uint bound) => bound > High ? this : Make(Math.Max(Low, bound), High, Zeros);

    public override string ToString() => $"{Low}..{High} zeros 0x{Zeros:X8}";
}

public enum Gen5Relation : byte
{
    Less,
    LessOrEqual,
    Equal,
    NotEqual,
    GreaterOrEqual,
    Greater,
}
