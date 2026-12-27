// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

public static partial class DispatchBufferFootprint
{
    private enum WordOperation : byte { Add, Subtract, Multiply, MultiplyHigh, And, Or, Xor, ShiftLeft, ShiftRight }

    private enum WordComparison : byte { Equal, NotEqual, Less, LessOrEqual, Greater, GreaterOrEqual }

    private readonly record struct Word(uint Min, uint Max)
    {
        public static Word Unknown => new(0, uint.MaxValue);
        public static Word Of(uint value) => new(value, value);
        public bool Exact => Min == Max;
        public Word Join(Word other) => new(Math.Min(Min, other.Min), Math.Max(Max, other.Max));
        public Word Not() => new(uint.MaxValue - Max, uint.MaxValue - Min);

        public static Word Binary(WordOperation operation, Word a, Word b)
        {
            if (a.Exact && b.Exact)
            {
                var x = a.Min; var y = b.Min;
                return Of(operation switch
                {
                    WordOperation.Add => unchecked(x + y), WordOperation.Subtract => unchecked(x - y), WordOperation.Multiply => unchecked(x * y),
                    WordOperation.MultiplyHigh => (uint)((ulong)x * y >> 32), WordOperation.And => x & y, WordOperation.Or => x | y, WordOperation.Xor => x ^ y,
                    WordOperation.ShiftLeft => x << (int)(y & 31), WordOperation.ShiftRight => x >> (int)(y & 31),
                    _ => throw new ArgumentOutOfRangeException(nameof(operation)),
                });
            }
            switch (operation)
            {
                case WordOperation.Add when (ulong)a.Max + b.Max <= uint.MaxValue: return new(a.Min + b.Min, a.Max + b.Max);
                case WordOperation.Subtract when a.Min >= b.Max: return new(a.Min - b.Max, a.Max - b.Min);
                case WordOperation.Multiply when (ulong)a.Max * b.Max <= uint.MaxValue: return new(a.Min * b.Min, a.Max * b.Max);
                case WordOperation.MultiplyHigh: return new((uint)((ulong)a.Min * b.Min >> 32), (uint)((ulong)a.Max * b.Max >> 32));
                case WordOperation.And: return new(0, Math.Min(a.Max, b.Max));
                case WordOperation.Or: case WordOperation.Xor:
                    var top = Math.Max(a.Max, b.Max);
                    top |= top >> 1; top |= top >> 2; top |= top >> 4; top |= top >> 8; top |= top >> 16;
                    return new(0, top);
                case WordOperation.ShiftRight when b.Exact: return new(a.Min >> (int)(b.Min & 31), a.Max >> (int)(b.Min & 31));
                case WordOperation.ShiftLeft when b.Exact && (ulong)a.Max << (int)(b.Min & 31) <= uint.MaxValue:
                    return new(a.Min << (int)(b.Min & 31), a.Max << (int)(b.Min & 31));
                default: return Unknown;
            }
        }

        public static Word Compare(WordComparison operation, Word a, Word b)
        {
            switch (operation)
            {
                case WordComparison.Equal:
                    if (a.Max < b.Min || b.Max < a.Min) return Of(0);
                    if (a.Exact && a == b) return Of(1);
                    break;
                case WordComparison.NotEqual:
                    var equal = Compare(WordComparison.Equal, a, b);
                    return equal.Exact ? Of(1 - equal.Min) : equal;
                case WordComparison.Less:
                    if (a.Max < b.Min) return Of(1);
                    if (a.Min >= b.Max) return Of(0);
                    break;
                case WordComparison.LessOrEqual:
                    if (a.Max <= b.Min) return Of(1);
                    if (a.Min > b.Max) return Of(0);
                    break;
                case WordComparison.Greater: return Compare(WordComparison.Less, b, a);
                case WordComparison.GreaterOrEqual: return Compare(WordComparison.LessOrEqual, b, a);
            }
            return new(0, 1);
        }
    }
}
