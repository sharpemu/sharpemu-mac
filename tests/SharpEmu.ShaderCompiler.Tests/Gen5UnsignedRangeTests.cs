// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using SharpEmu.ShaderCompiler.Ir;
using Xunit;
using Range = SharpEmu.ShaderCompiler.Ir.Gen5UnsignedRange;

namespace SharpEmu.ShaderCompiler.Tests;

// Every operation on ranges against the operation on numbers taken from them: the result must hold them all.
public sealed class Gen5UnsignedRangeTests
{
    private static readonly uint[] Edges = [0, 1, 2, 3, 7, 8, 31, 32, 33, 63, 64, 127, 255, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFC0, 0xFFFFFFFE, 0xFFFFFFFF];

    private static uint Number(Random random) => random.Next(3) switch
    {
        0 => Edges[random.Next(Edges.Length)],
        1 => (uint)random.NextInt64(1L << random.Next(1, 33)),
        _ => (uint)random.Next(200),
    };

    // A range and numbers in it: an interval, sometimes with bits masked out or scaled.
    private static (Range Range, uint[] Values) Sample(Random random)
    {
        uint a = Number(random), b = Number(random);
        if (random.Next(4) == 0)
        {
            return (Range.Constant(a), [a]);
        }

        uint low = Math.Min(a, b), high = Math.Max(a, b);
        var range = Range.Between(low, high);
        uint[] values = [low, high, low + ((high - low) / 2), low + (uint)random.NextInt64((long)(high - low) + 1)];
        switch (random.Next(3))
        {
            case 0:
                var mask = Number(random);
                return (range & Range.Constant(mask), values.Select(value => value & mask).ToArray());
            case 1:
                var shift = (uint)random.Next(5);
                return (Range.ShiftLeft(range, Range.Constant(shift)), values.Select(value => value << (int)shift).ToArray());
            default:
                return (range, values);
        }
    }

    private static readonly Dictionary<string, (Func<Range, Range, Range> Ranges, Func<uint, uint, uint> Numbers)> Operations = new()
    {
        ["add"] = (static (a, b) => a + b, static (a, b) => a + b),
        ["subtract"] = (static (a, b) => a - b, static (a, b) => a - b),
        ["multiply"] = (static (a, b) => a * b, static (a, b) => a * b),
        ["multiply high"] = (Range.MultiplyHigh, static (a, b) => (uint)(((ulong)a * b) >> 32)),
        ["and"] = (static (a, b) => a & b, static (a, b) => a & b),
        ["or"] = (static (a, b) => a | b, static (a, b) => a | b),
        ["xor"] = (static (a, b) => a ^ b, static (a, b) => a ^ b),
        ["not"] = (static (a, _) => ~a, static (a, _) => ~a),
        ["shift left"] = (Range.ShiftLeft, static (a, b) => a << (int)(b & 31)),
        ["shift right"] = (Range.ShiftRight, static (a, b) => a >> (int)(b & 31)),
        ["shift right signed"] = (Range.ShiftRightSigned, static (a, b) => (uint)((int)a >> (int)(b & 31))),
        ["min"] = (Range.Min, Math.Min),
        ["max"] = (Range.Max, Math.Max),
        ["bit count"] = (static (a, _) => Range.PopCount(a), static (a, _) => (uint)BitOperations.PopCount(a)),
        ["union, first"] = (Range.Union, static (a, _) => a),
        ["union, second"] = (Range.Union, static (_, b) => b),
        ["widened, first"] = (Range.Widen, static (a, _) => a),
        ["widened, second"] = (Range.Widen, static (_, b) => b),
        ["field"] = (static (a, b) => Range.Field(a, b, 5), static (a, b) => (a >> (int)(b & 31)) & 31),
        ["signed"] = (static (a, _) => Range.FromSigned(a.Signed.Low, a.Signed.High), static (a, _) => a),
        ["difference of three"] = (static (a, b) => Range.Sum((a, false), (b, true), (Range.Constant(0xFFFFFFFF), false)), static (a, b) => a - b - 1),
    };

    public static TheoryData<string> OperationNames() => new(Operations.Keys);

    [Theory]
    [MemberData(nameof(OperationNames))]
    public void ARangeHoldsEveryResultOfItsOperands(string name)
    {
        var (ranges, numbers) = Operations[name];
        var random = new Random(name.Length * 7919);
        for (var round = 0; round < 40_000; round++)
        {
            var (a, first) = Sample(random);
            var (b, second) = Sample(random);
            var result = ranges(a, b);
            foreach (var x in first)
            {
                Assert.True(a.Contains(x), $"sample {x} of {a}");
                foreach (var y in second)
                {
                    Assert.True(result.Contains(numbers(x, y)), $"{name}({x}, {y}) = {numbers(x, y)} is not in {result}, of {a} and {b}");
                }
            }
        }
    }

    [Fact]
    public void AComparisonKeepsEveryValueItHoldsFor()
    {
        var random = new Random(41);
        for (var round = 0; round < 200_000; round++)
        {
            var (a, first) = Sample(random);
            var (b, second) = Sample(random);
            var relation = (Gen5Relation)random.Next(6);
            var signed = random.Next(2) == 0;
            var kept = a.Where(relation, b, signed);
            foreach (var x in first)
            {
                foreach (var y in second)
                {
                    var order = signed ? ((int)x).CompareTo((int)y) : x.CompareTo(y);
                    var holds = relation switch
                    {
                        Gen5Relation.Less => order < 0,
                        Gen5Relation.LessOrEqual => order <= 0,
                        Gen5Relation.Equal => order == 0,
                        Gen5Relation.NotEqual => order != 0,
                        Gen5Relation.GreaterOrEqual => order >= 0,
                        _ => order > 0,
                    };
                    Assert.True(!holds || kept.Contains(x), $"{x} {relation} {y} (signed {signed}) but not in {kept}, of {a} and {b}");
                }
            }
        }
    }

    [Fact]
    public void ASumThatMayWrapHasNoBound()
    {
        Assert.Equal(uint.MaxValue, (Range.Between(0, 1) + Range.Constant(uint.MaxValue)).High);
        // Every sum wraps: x - 64 written as x + 0xFFFFFFC0.
        Assert.Equal((0u, 63u), Bounds(Range.Between(64, 127) + Range.Constant(0xFFFFFFC0)));
        Assert.Equal(uint.MaxValue, (Range.Between(63, 127) - Range.Constant(64)).High);
        Assert.Equal((4u, 7u), Bounds(Range.Sum((Range.Between(5, 8), false), (Range.Constant(uint.MaxValue), false))));
    }

    [Fact]
    public void ASignedMinimumOfAValueThatMayBeNegativeHasNoUnsignedBound()
    {
        Assert.Equal(uint.MaxValue, Range.FromSigned(int.MinValue, 63).High);
        Assert.Equal(uint.MaxValue, Range.Any.Where(Gen5Relation.Less, Range.Constant(64), signed: true).High);
        Assert.Equal(63u, Range.Between(0, 1000).Where(Gen5Relation.Less, Range.Constant(64), signed: true).High);
        Assert.Equal(uint.MaxValue, Range.ShiftRightSigned(Range.Any, Range.Constant(24)).High);
    }

    [Fact]
    public void AMaskKeepsTheZeroBitsBelowIt()
    {
        var aligned = Range.ShiftLeft(Range.Any & Range.Constant(15), Range.Constant(2));
        Assert.Equal(3u, aligned.Zeros & 3);
        Assert.Equal(63u, (aligned | Range.Constant(3)).High);
        Assert.Equal(60u, (aligned & Range.Constant(0xFFFC)).High);
    }

    private static (uint, uint) Bounds(Range range) => (range.Low, range.High);
}
