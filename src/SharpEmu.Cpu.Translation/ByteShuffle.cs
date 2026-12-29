// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Collections.Concurrent;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// Picks NEON instructions for a constant byte shuffle of two registers. Every x86 shuffle, unpack, blend
/// and align with an immediate is one of these.
/// </summary>
/// <remarks>
/// A selector byte 0-15 takes that byte of the first source, 16-31 one of the second. One instruction is
/// found by comparing with everything a single NEON permute can do, two by adding an element insert to
/// that; the rest go through a table lookup.
/// </remarks>
internal static class ByteShuffle
{
    private const int First = 0;
    private const int Second = 1;

    private enum Kind
    {
        Move,
        Extract,
        Permute,
        Reverse,
        Duplicate,
        Insert,
    }

    /// <summary>One instruction. X and Y name sources; for Insert, element Index gets element From of X.</summary>
    private readonly record struct Step(Kind Kind, int X, int Y = 0, int Size = 0, int Index = 0, int From = 0, uint Operation = 0);

    /// <summary>The steps, or none for a table lookup.</summary>
    private sealed record Plan(params Step[] Steps);

    private static readonly Dictionary<UInt128, Step> Single = BuildSingle();
    private static readonly ConcurrentDictionary<UInt128, Plan> Plans = new();

    /// <summary>
    /// rd = the selected bytes of a and b. rd may be a or b. <paramref name="temporary"/> and the two
    /// registers behind it are overwritten.
    /// </summary>
    public static void Emit(Arm64Emitter code, int rd, int a, int b, ReadOnlySpan<byte> selector, int temporary)
    {
        Span<byte> bytes = stackalloc byte[16];
        selector.CopyTo(bytes);
        var usesFirst = false;
        var usesSecond = false;
        for (var i = 0; i < 16; i++)
        {
            if (a == b)
            {
                bytes[i] &= 15;
            }

            usesFirst |= bytes[i] < 16;
            usesSecond |= bytes[i] >= 16;
        }

        if (!usesFirst)
        {
            // One source is always called the first.
            a = b;
            usesSecond = false;
            for (var i = 0; i < 16; i++)
            {
                bytes[i] -= 16;
            }
        }

        var key = BinaryPrimitives.ReadUInt128LittleEndian(bytes);
        var plan = Plans.GetOrAdd(key, Choose);
        if (plan.Steps.Length == 0)
        {
            if (usesSecond)
            {
                code.MoveVector(temporary + 1, a);
                code.MoveVector(temporary + 2, b);
                a = temporary + 1;
            }

            code.LoadConstant(temporary, key);
            code.TableLookup(usesSecond, rd, a, temporary);
            return;
        }

        // Later steps read the sources again, so they must not be overwritten by the first one.
        var target = plan.Steps.Skip(1).Any(s => (s.X == First ? a : b) == rd) ? temporary : rd;
        foreach (var step in plan.Steps)
        {
            var x = step.X == First ? a : b;
            var y = step.Y == First ? a : b;
            switch (step.Kind)
            {
                case Kind.Move when target != x:
                    code.MoveVector(target, x);
                    break;
                case Kind.Extract:
                    code.ExtractBytes(target, x, y, step.Index);
                    break;
                case Kind.Permute:
                    code.Permute((NeonPermute)step.Operation, step.Size, target, x, y);
                    break;
                case Kind.Reverse:
                    code.Vector((Neon2)step.Operation, step.Size, target, x);
                    break;
                case Kind.Duplicate:
                    code.DuplicateElement(step.Size, target, x, step.From);
                    break;
                case Kind.Insert:
                    code.InsertElement(step.Size, target, step.Index, x, step.From);
                    break;
            }
        }

        if (target != rd)
        {
            code.MoveVector(rd, target);
        }
    }

    private static Plan Choose(UInt128 key)
    {
        if (Single.TryGetValue(key, out var only))
        {
            return new Plan(only);
        }

        // One permute, then one element from elsewhere. Moving first and inserting once or twice is part
        // of this, because the move is one of the single steps.
        Plan? best = null;
        foreach (var (start, step) in Single)
        {
            if (TryInserts(start, key, out var inserts) && inserts.Length <= (step.Kind == Kind.Move ? 2 : 1) &&
                (best is null || inserts.Length < best.Steps.Length - 1))
            {
                best = new Plan([step, .. inserts]);
            }
        }

        return best ?? new Plan();
    }

    /// <summary>The element inserts that turn one shuffle into another, with the largest elements that fit.</summary>
    private static bool TryInserts(UInt128 start, UInt128 wanted, out Step[] inserts)
    {
        for (var size = 3; size >= 0; size--)
        {
            var width = 1 << size;
            var steps = new List<Step>();
            var possible = true;
            for (var element = 0; element < 16 >> size && possible; element++)
            {
                var shift = element * width * 8;
                var mask = (UInt128.One << (width * 8)) - 1;
                var want = (wanted >> shift) & mask;
                if (((start >> shift) & mask) == want)
                {
                    continue;
                }

                var from = (int)(want & 31);
                possible = from % width == 0 && want == Run(from, width) && steps.Count < 2;
                steps.Add(new Step(Kind.Insert, from / 16, 0, size, element, from % 16 / width));
            }

            if (possible)
            {
                inserts = [.. steps];
                return true;
            }
        }

        inserts = [];
        return false;
    }

    /// <summary>The selector bytes first, first+1, and so on.</summary>
    private static UInt128 Run(int first, int width)
    {
        UInt128 value = 0;
        for (var i = 0; i < width; i++)
        {
            value |= (UInt128)(byte)(first + i) << (i * 8);
        }

        return value;
    }

    private static Dictionary<UInt128, Step> BuildSingle()
    {
        var steps = new Dictionary<UInt128, Step>();
        void Add(Func<int, int> selector, Step step)
        {
            UInt128 key = 0;
            for (var i = 0; i < 16; i++)
            {
                key |= (UInt128)(byte)selector(i) << (i * 8);
            }

            steps.TryAdd(key, step);
        }

        for (var x = First; x <= Second; x++)
        {
            var fromX = x * 16;
            Add(i => fromX + i, new Step(Kind.Move, x));
            for (var size = 0; size < 4; size++)
            {
                var width = 1 << size;
                for (var element = 0; element < 16 >> size; element++)
                {
                    var at = fromX + (element * width);
                    Add(i => at + (i % width), new Step(Kind.Duplicate, x, 0, size, 0, element));
                }
            }

            foreach (var (operation, group) in new[] { (Neon2.Reverse64, 8), (Neon2.Reverse32, 4), (Neon2.Reverse16, 2) })
            {
                for (var size = 0; 1 << size < group; size++)
                {
                    var width = 1 << size;
                    Add(i => fromX + (i / group * group) + (group - width - (i % group / width * width)) + (i % width),
                        new Step(Kind.Reverse, x, 0, size, 0, 0, (uint)operation));
                }
            }

            for (var y = First; y <= Second; y++)
            {
                var fromY = y * 16;
                for (var first = 1; first < 16; first++)
                {
                    var start = first;
                    Add(i => start + i < 16 ? fromX + start + i : fromY + start + i - 16, new Step(Kind.Extract, x, y, 0, start));
                }

                for (var size = 0; size < 4; size++)
                {
                    var width = 1 << size;
                    var count = 16 >> size;
                    foreach (var operation in Enum.GetValues<NeonPermute>())
                    {
                        Add(i =>
                        {
                            var element = i / width;
                            var odd = element % 2;
                            var (source, index) = operation switch
                            {
                                NeonPermute.ZipLow => (odd == 0 ? fromX : fromY, element / 2),
                                NeonPermute.ZipHigh => (odd == 0 ? fromX : fromY, (count / 2) + (element / 2)),
                                NeonPermute.TransposeEven => (odd == 0 ? fromX : fromY, element - odd),
                                NeonPermute.TransposeOdd => (odd == 0 ? fromX : fromY, element - odd + 1),
                                NeonPermute.UnzipEven => (element < count / 2 ? fromX : fromY, element % (count / 2) * 2),
                                _ => (element < count / 2 ? fromX : fromY, (element % (count / 2) * 2) + 1),
                            };
                            return source + (index * width) + (i % width);
                        }, new Step(Kind.Permute, x, y, size, 0, 0, (uint)operation));
                    }
                }
            }
        }

        return steps;
    }
}
