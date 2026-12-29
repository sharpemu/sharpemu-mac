// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>Floating-point arithmetic, conversions, compares and the instructions that make masks.</summary>
/// <remarks>
/// <para>With the alternate mode of FEAT_AFP the CPU follows the x86 rules itself: results that are not a
/// number are negative, the first operand's NaN wins, min and max return the second operand when in
/// doubt, and scalar operations keep the rest of the register.</para>
/// <para>Without it the last two are spelled out in instructions, and which NaN results (its sign and
/// payload) can differ from x86.</para>
/// </remarks>
internal sealed partial class RegionTranslator
{
    private enum MultiplyAddKind
    {
        Add,
        Sub,
        NegatedAdd,
        NegatedSub,

        /// <summary>Even elements subtract, odd ones add.</summary>
        SubEven,

        /// <summary>Even elements add, odd ones subtract.</summary>
        AddEven,
    }

    private static readonly Dictionary<Mnemonic, (Scalar2 Scalar, Neon3 Packed)> FloatBinary = new()
    {
        [Mnemonic.Addss] = (Scalar2.Add, Neon3.FloatAdd),
        [Mnemonic.Subss] = (Scalar2.Sub, Neon3.FloatSub),
        [Mnemonic.Mulss] = (Scalar2.Multiply, Neon3.FloatMultiply),
        [Mnemonic.Divss] = (Scalar2.Divide, Neon3.FloatDivide),
        [Mnemonic.Minss] = (Scalar2.Min, Neon3.FloatMin),
        [Mnemonic.Maxss] = (Scalar2.Max, Neon3.FloatMax),
    };

    /// <summary>The ss form of an arithmetic mnemonic, and what the given one is.</summary>
    private static readonly Dictionary<Mnemonic, (Mnemonic Single, bool IsDouble, bool IsScalar)> FloatShapes = BuildShapes();

    private static readonly Dictionary<Mnemonic, (MultiplyAddKind Kind, int Form, bool IsDouble, bool IsScalar)> MultiplyAdds =
        BuildMultiplyAdds();

    private static Dictionary<Mnemonic, (Mnemonic, bool, bool)> BuildShapes()
    {
        var shapes = new Dictionary<Mnemonic, (Mnemonic, bool, bool)>();
        foreach (var name in new[] { "Add", "Sub", "Mul", "Div", "Min", "Max", "Sqrt", "Cmp", "Round", "Rcp", "Rsqrt" })
        {
            foreach (var suffix in new[] { "ps", "pd", "ss", "sd" })
            {
                if (Enum.TryParse<Mnemonic>(name + suffix, out var mnemonic))
                {
                    shapes[mnemonic] = (Enum.Parse<Mnemonic>(name + "ss"), suffix[1] == 'd', suffix[0] == 's');
                }
            }
        }

        return shapes;
    }

    private static Dictionary<Mnemonic, (MultiplyAddKind, int, bool, bool)> BuildMultiplyAdds()
    {
        var all = new Dictionary<Mnemonic, (MultiplyAddKind, int, bool, bool)>();
        foreach (var (name, kind) in new[]
                 {
                     ("Vfmadd", MultiplyAddKind.Add), ("Vfmsub", MultiplyAddKind.Sub), ("Vfnmadd", MultiplyAddKind.NegatedAdd),
                     ("Vfnmsub", MultiplyAddKind.NegatedSub), ("Vfmaddsub", MultiplyAddKind.SubEven), ("Vfmsubadd", MultiplyAddKind.AddEven),
                 })
        {
            foreach (var form in new[] { 132, 213, 231 })
            {
                foreach (var suffix in new[] { "ps", "pd", "ss", "sd" })
                {
                    if (Enum.TryParse<Mnemonic>($"{name}{form}{suffix}", out var mnemonic))
                    {
                        all[mnemonic] = (kind, form, suffix[1] == 'd', suffix[0] == 's');
                    }
                }
            }
        }

        return all;
    }

    private bool EmitVectorFloat(in Instruction i, Mnemonic mnemonic)
    {
        if (MultiplyAdds.TryGetValue(mnemonic, out var fused))
        {
            EmitMultiplyAdd(i, fused.Kind, fused.Form, fused.IsDouble, fused.IsScalar);
            return true;
        }

        if (FloatShapes.TryGetValue(mnemonic, out var shape))
        {
            return EmitFloatArithmetic(i, shape.Single, shape.IsDouble, shape.IsScalar);
        }

        switch (mnemonic)
        {
            case Mnemonic.Haddps:
                return Packed(i, Neon3.FloatAddPairwise);
            case Mnemonic.Haddpd:
                return Packed(i, Neon3.FloatAddPairwise, 1);
            case Mnemonic.Hsubps:
                return EmitHorizontalSubtract(i, 0);
            case Mnemonic.Hsubpd:
                return EmitHorizontalSubtract(i, 1);
            case Mnemonic.Addsubps:
                return EmitAlternatingAdd(i, 0);
            case Mnemonic.Addsubpd:
                return EmitAlternatingAdd(i, 1);
            case Mnemonic.Dpps:
                return EmitDotProduct(i, false);
            case Mnemonic.Dppd:
                return EmitDotProduct(i, true);
            default:
                return false;
        }
    }

    private bool EmitFloatArithmetic(in Instruction i, Mnemonic single, bool isDouble, bool isScalar)
    {
        var size = isDouble ? 1 : 0;
        if (FloatBinary.TryGetValue(single, out var operation))
        {
            var needsHelp = !alternateFloat && single is Mnemonic.Minss or Mnemonic.Maxss;
            if (!isScalar)
            {
                return needsHelp
                    ? Packed(i, (rd, rn, rm) => EmitMinMax(single == Mnemonic.Maxss, size, rd, rn, rm))
                    : Packed(i, operation.Packed, size);
            }

            var first = FirstSource(i);
            var left = VectorAt(i, first);
            var (right, _) = Source(i, first + 1, V6, V7);
            if (alternateFloat)
            {
                var target = VectorAt(i, 0);
                _code.Scalar(operation.Scalar, isDouble, target, left, right);
                ZeroUpperIfVex(i, target);
                return true;
            }

            if (needsHelp)
            {
                EmitMinMax(single == Mnemonic.Maxss, size, V1, left, right);
            }
            else
            {
                _code.Scalar(operation.Scalar, isDouble, V1, left, right);
            }

            FinishScalar(i, V1, isDouble);
            return true;
        }

        switch (single)
        {
            case Mnemonic.Sqrtss:
                return isScalar
                    ? ScalarUnary(i, isDouble, (rd, rn) => _code.Scalar(Scalar1.SquareRoot, isDouble, rd, rn))
                    : Packed(i, (rd, rn) => _code.Vector(Neon2.FloatSquareRoot, size, rd, rn));
            case Mnemonic.Roundss:
            {
                var (scalar, packed) = RoundingOperations(i.Immediate8);
                return isScalar
                    ? ScalarUnary(i, isDouble, (rd, rn) => _code.Scalar(scalar, isDouble, rd, rn))
                    : Packed(i, (rd, rn) => _code.Vector(packed, size, rd, rn));
            }

            // The estimates: x86 promises an error below 1.5 * 2^-12 and leaves the bits to the CPU. This
            // returns the correctly rounded value. Denormals are zeros to them whatever MXCSR says.
            case Mnemonic.Rcpss:
                if (isScalar)
                {
                    return ScalarUnary(i, false, (rd, rn) =>
                    {
                        FlushDenormals(V2, rn);
                        _code.OneVector(false, V0);
                        _code.Scalar(Scalar2.Divide, false, V2, V0, V2);
                        FlushDenormals(rd, V2);
                    }, true);
                }

                return Packed(i, (rd, rn) =>
                {
                    FlushDenormals(V1, rn);
                    _code.OneVector(false, V0);
                    _code.Vector(Neon3.FloatDivide, 0, V1, V0, V1);
                    FlushDenormals(rd, V1);
                });
            case Mnemonic.Rsqrtss:
                if (isScalar)
                {
                    return ScalarUnary(i, false, (rd, rn) =>
                    {
                        FlushDenormals(V2, rn);
                        _code.Scalar(Scalar1.SquareRoot, false, V2, V2);
                        _code.OneVector(false, V0);
                        _code.Scalar(Scalar2.Divide, false, rd, V0, V2);
                    }, true);
                }

                return Packed(i, (rd, rn) =>
                {
                    FlushDenormals(V1, rn);
                    _code.Vector(Neon2.FloatSquareRoot, 0, V1, V1);
                    _code.OneVector(false, V0);
                    _code.Vector(Neon3.FloatDivide, 0, rd, V0, V1);
                });
            case Mnemonic.Cmpss:
            {
                var predicate = i.Immediate8 & (IsVex(i) ? 31 : 7);
                if (!isScalar)
                {
                    return Packed(i, (rd, rn, rm) => EmitCompare(predicate, size, rd, rn, rm));
                }

                var first = FirstSource(i);
                var (right, _) = Source(i, first + 1, V6, V7);
                EmitCompare(predicate, size, V2, VectorAt(i, first), right);
                FinishScalar(i, V2, isDouble);
                return true;
            }

            default:
                return false;
        }
    }

    /// <summary>Puts a computed element 0 into the destination, whose other elements come from the first source.</summary>
    private void FinishScalar(in Instruction i, int value, bool isDouble)
    {
        var target = VectorAt(i, 0);
        MoveUnlessSame(target, VectorAt(i, FirstSource(i)));
        _code.InsertElement(isDouble ? 3 : 2, target, 0, value, 0);
        ZeroUpperIfVex(i, target);
    }

    /// <summary>
    /// An operation on element 0 of the last register or memory operand. <paramref name="isDouble"/> is the
    /// precision of the result, and <paramref name="indirect"/> says the operation must not write the
    /// destination directly because its last instruction does not keep the other elements.
    /// </summary>
    private bool ScalarUnary(in Instruction i, bool isDouble, UnaryHalf operation, bool indirect = false)
    {
        var target = VectorAt(i, 0);
        var first = FirstSource(i);
        var rest = VectorAt(i, first);
        var (source, _) = Source(i, first + 1, V6, V7);
        if (alternateFloat && !indirect && (target == rest || target != source))
        {
            // The alternate mode keeps the destination's other elements.
            MoveUnlessSame(target, rest);
            operation(target, source);
            ZeroUpperIfVex(i, target);
            return true;
        }

        operation(V1, source);
        FinishScalar(i, V1, isDouble);
        return true;
    }

    /// <summary>a &lt; b ? a : b, or a &gt; b ? a : b: anything unordered or equal gives b.</summary>
    private void EmitMinMax(bool max, int size, int rd, int rn, int rm)
    {
        _code.Vector(Neon3.FloatGreater, size, V0, max ? rn : rm, max ? rm : rn);
        _code.Bitwise(Neon3.Select, V0, rn, rm);

        // The smaller of a number and itself is the number, but with denormals flushed if that is on. A NaN stays as it is.
        _code.Vector(Neon3.FloatEqual, size, V2, V0, V0);
        _code.Vector(Neon3.FloatMin, size, V3, V0, V0);
        _code.Bitwise(Neon3.Select, V2, V3, V0);
        MoveUnlessSame(rd, V2);
    }

    /// <summary>Turns denormal singles into zeros of the same sign. Changes V0; <paramref name="rd"/> must not be V0.</summary>
    private void FlushDenormals(int rd, int rn)
    {
        // All bits below the sign where the exponent is zero.
        _code.ShiftLeft(2, V0, rn, 1);
        _code.ShiftRight(NeonShift.RightUnsigned, 2, V0, V0, 24);
        _code.Vector(Neon2.EqualZero, 2, V0, V0);
        _code.ShiftRight(NeonShift.RightUnsigned, 2, V0, V0, 1);
        _code.Bitwise(Neon3.AndNot, rd, rn, V0);
    }

    private static (Scalar1 Scalar, Neon2 Packed) RoundingOperations(int immediate) => (immediate & 12, immediate & 3) switch
    {
        (4, _) => (Scalar1.RoundCurrentExact, Neon2.RoundCurrentExact),
        (12, _) => (Scalar1.RoundCurrent, Neon2.RoundCurrent),
        (_, 0) => (Scalar1.RoundNearest, Neon2.RoundNearest),
        (_, 1) => (Scalar1.RoundDown, Neon2.RoundDown),
        (_, 2) => (Scalar1.RoundUp, Neon2.RoundUp),
        _ => (Scalar1.RoundToZero, Neon2.RoundToZero),
    };

    /// <summary>The 32 predicates of cmpps; the upper 16 differ only in which NaNs set the invalid flag.</summary>
    private void EmitCompare(int predicate, int size, int rd, int rn, int rm)
    {
        var invert = false;
        switch (predicate & 15)
        {
            case 0:
                _code.Vector(Neon3.FloatEqual, size, rd, rn, rm);
                break;
            case 1:
                _code.Vector(Neon3.FloatGreater, size, rd, rm, rn);
                break;
            case 2:
                _code.Vector(Neon3.FloatGreaterEqual, size, rd, rm, rn);
                break;
            case 3 or 7:
                // Only a NaN differs from itself.
                _code.Vector(Neon3.FloatEqual, size, V0, rn, rn);
                _code.Vector(Neon3.FloatEqual, size, V1, rm, rm);
                _code.Bitwise(Neon3.And, rd, V0, V1);
                invert = (predicate & 15) == 3;
                break;
            case 4:
                _code.Vector(Neon3.FloatEqual, size, rd, rn, rm);
                invert = true;
                break;
            case 5:
                _code.Vector(Neon3.FloatGreater, size, rd, rm, rn);
                invert = true;
                break;
            case 6:
                _code.Vector(Neon3.FloatGreaterEqual, size, rd, rm, rn);
                invert = true;
                break;
            case 8 or 12:
                _code.Vector(Neon3.FloatGreater, size, V0, rm, rn);
                _code.Vector(Neon3.FloatGreater, size, V1, rn, rm);
                _code.Bitwise(Neon3.Or, rd, V0, V1);
                invert = (predicate & 15) == 8;
                break;
            case 9 or 13:
                _code.Vector(Neon3.FloatGreaterEqual, size, rd, rn, rm);
                invert = (predicate & 15) == 9;
                break;
            case 10 or 14:
                _code.Vector(Neon3.FloatGreater, size, rd, rn, rm);
                invert = (predicate & 15) == 10;
                break;
            default:
                _code.ZeroVector(rd);
                invert = (predicate & 15) == 15;
                break;
        }

        if (invert)
        {
            _code.Vector(Neon2.Not, 0, rd, rd);
        }
    }

    private bool EmitHorizontalSubtract(in Instruction i, int size) => Packed(i, (rd, rn, rm) =>
    {
        _code.Permute(NeonPermute.UnzipEven, size + 2, V0, rn, rm);
        _code.Permute(NeonPermute.UnzipOdd, size + 2, V1, rn, rm);
        _code.Vector(Neon3.FloatSub, size, rd, V0, V1);
    });

    /// <summary>addsub: even elements subtract, odd ones add.</summary>
    private bool EmitAlternatingAdd(in Instruction i, int size) => Packed(i, (rd, rn, rm) =>
    {
        _code.Vector(Neon3.FloatSub, size, V0, rn, rm);
        _code.Vector(Neon3.FloatAdd, size, V1, rn, rm);
        Interleave(size, rd, V0, V1);
    });

    /// <summary>Even elements of one register and odd ones of the other; overwrites both temporaries.</summary>
    private void Interleave(int size, int rd, int even, int odd)
    {
        if (size == 1)
        {
            _code.InsertElement(3, even, 1, odd, 1);
            _code.MoveVector(rd, even);
            return;
        }

        _code.Vector(Neon2.Reverse64, 2, odd, odd);
        _code.Permute(NeonPermute.TransposeEven, 2, rd, even, odd);
    }

    private bool EmitDotProduct(in Instruction i, bool isDouble)
    {
        var count = isDouble ? 2 : 4;
        var size = isDouble ? 1 : 0;
        var sources = (i.Immediate8 >> 4) & ((1 << count) - 1);
        var results = i.Immediate8 & ((1 << count) - 1);
        var all = (1 << count) - 1;
        return Packed(i, (rd, rn, rm) =>
        {
            _code.Vector(Neon3.FloatMultiply, size, V0, rn, rm);
            KeepElements(V0, sources);
            _code.Vector(Neon3.FloatAddPairwise, size, V0, V0, V0);
            if (!isDouble)
            {
                _code.Vector(Neon3.FloatAddPairwise, size, V0, V0, V0);
            }

            KeepElements(V0, results);
            _code.MoveVector(rd, V0);
        });

        void KeepElements(int rd, int which)
        {
            if (which == all)
            {
                return;
            }

            UInt128 mask = 0;
            var width = 128 / count;
            for (var n = 0; n < count; n++)
            {
                mask |= (which & (1 << n)) != 0 ? ((UInt128.One << width) - 1) << (n * width) : 0;
            }

            _code.LoadConstant(V1, mask);
            _code.Bitwise(Neon3.And, rd, rd, V1);
        }
    }

    /// <summary>x * y + z, where the form says which operand is which.</summary>
    private void EmitMultiplyAdd(in Instruction i, MultiplyAddKind kind, int form, bool isDouble, bool isScalar)
    {
        var target = VectorAt(i, 0);
        var third = Source(i, 2, V6, V7);
        if (isScalar)
        {
            var (x, y, z) = Arrange(target, VectorAt(i, 1), third.Low);

            // The other elements come from the destination, and the alternate mode keeps those of z.
            var direct = alternateFloat && z == target;
            _code.MultiplyAdd(isDouble, kind is MultiplyAddKind.Sub or MultiplyAddKind.NegatedSub,
                kind is MultiplyAddKind.Sub or MultiplyAddKind.NegatedAdd, direct ? target : V0, x, y, z);
            if (!direct)
            {
                _code.InsertElement(isDouble ? 3 : 2, target, 0, V0, 0);
            }

            ZeroUpper(target);
            return;
        }

        var size = isDouble ? 1 : 0;
        if (IsWide(i))
        {
            var upper = ReadUpper(target, V5);
            Half(upper, ReadUpper(VectorAt(i, 1), V4), third.High);
            WriteUpper(target, upper);
        }

        Half(target, VectorAt(i, 1), third.Low);
        if (!IsWide(i))
        {
            ZeroUpper(target);
        }

        (int X, int Y, int Z) Arrange(int a, int b, int c) => form switch
        {
            132 => (a, c, b),
            213 => (b, a, c),
            _ => (b, c, a),
        };

        void Half(int a, int b, int c)
        {
            var (x, y, z) = Arrange(a, b, c);
            switch (kind)
            {
                case MultiplyAddKind.Add or MultiplyAddKind.NegatedAdd:
                {
                    var sum = z == a ? a : V0;
                    MoveUnlessSame(sum, z);
                    _code.Vector(kind == MultiplyAddKind.Add ? Neon3.FloatMultiplyAdd : Neon3.FloatMultiplySubtract, size, sum, x, y);
                    MoveUnlessSame(a, sum);
                    break;
                }

                case MultiplyAddKind.Sub or MultiplyAddKind.NegatedSub:
                    _code.Vector(Neon2.FloatNegate, size, V0, z);
                    _code.Vector(kind == MultiplyAddKind.Sub ? Neon3.FloatMultiplyAdd : Neon3.FloatMultiplySubtract, size, V0, x, y);
                    _code.MoveVector(a, V0);
                    break;
                default:
                    _code.Vector(Neon2.FloatNegate, size, V0, z);
                    _code.Vector(Neon3.FloatMultiplyAdd, size, V0, x, y);
                    _code.MoveVector(V1, z);
                    _code.Vector(Neon3.FloatMultiplyAdd, size, V1, x, y);
                    if (kind == MultiplyAddKind.SubEven)
                    {
                        Interleave(size, a, V0, V1);
                    }
                    else
                    {
                        Interleave(size, a, V1, V0);
                    }

                    break;
            }
        }
    }

    // Conversions

    private bool EmitVectorConversion(in Instruction i, Mnemonic mnemonic)
    {
        switch (mnemonic)
        {
            case Mnemonic.Cvtdq2ps:
                return Packed(i, (rd, rn) => _code.Vector(Neon2.SignedToFloat, 0, rd, rn));
            case Mnemonic.Cvtps2dq:
                return EmitToWords(i, Neon2.RoundToInt32Current);
            case Mnemonic.Cvttps2dq:
                return EmitToWords(i, Neon2.RoundToInt32TowardZero);
            case Mnemonic.Cvtdq2pd:
                return EmitWiden(i, (high, rd, rn) =>
                {
                    _code.Extend(true, high, 2, rd, rn);
                    _code.Vector(Neon2.SignedToFloat, 1, rd, rd);
                });
            case Mnemonic.Cvtps2pd:
                return EmitWiden(i, (high, rd, rn) => _code.Resize(Neon2.FloatWiden, high, 1, rd, rn));
            case Mnemonic.Vcvtph2ps:
                return EmitWiden(i, (high, rd, rn) => _code.Resize(Neon2.FloatWiden, high, 0, rd, rn));
            case Mnemonic.Cvtpd2ps:
                return EmitNarrow(i, (high, rd, rn) => _code.Resize(Neon2.FloatNarrow, high, 1, rd, rn));
            case Mnemonic.Cvtpd2dq:
                return EmitDoublesToWords(i, Neon2.RoundToInt32Current);
            case Mnemonic.Cvttpd2dq:
                return EmitDoublesToWords(i, Neon2.RoundToInt32TowardZero);
            case Mnemonic.Vcvtps2ph:
                EmitToHalf(i);
                return true;
            case Mnemonic.Cvtss2sd:
                return ScalarUnary(i, true, (rd, rn) => _code.Scalar(Scalar1.ToDouble, false, rd, rn));
            case Mnemonic.Cvtsd2ss:
                return ScalarUnary(i, false, (rd, rn) => _code.Scalar(Scalar1.ToSingle, true, rd, rn));
            case Mnemonic.Cvtsi2ss:
                return EmitFromGeneral(i, false);
            case Mnemonic.Cvtsi2sd:
                return EmitFromGeneral(i, true);
            case Mnemonic.Cvtss2si:
                return EmitToGeneral(i, false, false);
            case Mnemonic.Cvttss2si:
                return EmitToGeneral(i, false, true);
            case Mnemonic.Cvtsd2si:
                return EmitToGeneral(i, true, false);
            case Mnemonic.Cvttsd2si:
                return EmitToGeneral(i, true, true);
            default:
                return false;
        }
    }

    /// <summary>The rounding step turns what does not fit into -2^31, which is what x86 returns.</summary>
    private bool EmitToWords(in Instruction i, Neon2 rounding) => Packed(i, (rd, rn) =>
    {
        _code.Vector(rounding, 0, rd, rn);
        _code.Vector(Neon2.FloatToSigned, 0, rd, rd);
    });

    private delegate void ResizeHalf(bool high, int rd, int rn);

    /// <summary>The lower half of the source fills the lower half of the result, the upper half the upper one.</summary>
    private bool EmitWiden(in Instruction i, ResizeHalf operation)
    {
        var target = VectorAt(i, 0);
        var (source, _) = Source(i, 1, V6, V7);
        if (IsWide(i))
        {
            var upper = UpperTarget(target, V5);
            operation(true, upper, source);
            WriteUpper(target, upper);
        }

        operation(false, target, source);
        if (!IsWide(i))
        {
            ZeroUpperIfVex(i, target);
        }

        return true;
    }

    private bool EmitNarrow(in Instruction i, ResizeHalf operation)
    {
        var wide = i.Op1Kind == OpKind.Memory ? i.MemorySize.GetSize() == 32 : i.Op1Register.IsYMM();
        var (low, high) = Source(i, 1, V6, V7);
        operation(false, V0, low);
        if (wide)
        {
            operation(true, V0, high);
        }

        var target = VectorAt(i, 0);
        _code.MoveVector(target, V0);
        ZeroUpperIfVex(i, target);
        return true;
    }

    private bool EmitDoublesToWords(in Instruction i, Neon2 rounding) => EmitNarrow(i, (high, rd, rn) =>
    {
        _code.Vector(rounding, 1, V1, rn);
        _code.Vector(Neon2.FloatToSigned, 1, V1, V1);
        _code.Resize(Neon2.Narrow, high, 2, rd, V1);
    });

    private void EmitToHalf(in Instruction i)
    {
        var immediate = (int)i.Immediate8;
        var wide = i.Op1Register.IsYMM();
        var (low, high) = Source(i, 1, V6, V7);
        if ((immediate & 4) == 0)
        {
            // Rounding of its own: nearest, down, up, zero are 0, 2, 1, 3 on ARM64.
            _code.MrsFpcr(T2);
            _code.Mov(true, T3, T2);
            _code.MovImmediate(T4, (immediate & 3) switch { 0 => 0, 1 => 2, 2 => 1, _ => 3 });
            _code.Bfi(true, T3, T4, 22, 2);
            _code.MsrFpcr(T3);
        }

        _code.Resize(Neon2.FloatNarrow, false, 0, V0, low);
        if (wide)
        {
            _code.Resize(Neon2.FloatNarrow, true, 0, V0, high);
        }

        if ((immediate & 4) == 0)
        {
            _code.MsrFpcr(T2);
        }

        if (i.Op0Kind == OpKind.Memory)
        {
            StoreMemory(i, V0, 0);
            return;
        }

        var target = VectorAt(i, 0);
        _code.MoveVector(target, V0);
        ZeroUpper(target);
    }

    private bool EmitFromGeneral(in Instruction i, bool isDouble)
    {
        var operand = FirstSource(i) + 1;
        var value = ReadOperand(i, operand, T2);
        _code.SignedToScalar(OperandBits(i, operand) == 64, isDouble, V1, value);
        FinishScalar(i, V1, isDouble);
        return true;
    }

    private bool EmitToGeneral(in Instruction i, bool isDouble, bool truncate)
    {
        var to64 = i.Op0Register.IsGPR64();
        var (source, _) = Source(i, 1, V6, V7);
        _code.Scalar((to64, truncate) switch
        {
            (false, false) => Scalar1.RoundToInt32Current,
            (false, true) => Scalar1.RoundToInt32TowardZero,
            (true, false) => Scalar1.RoundToInt64Current,
            _ => Scalar1.RoundToInt64TowardZero,
        }, isDouble, V0, source);
        _code.ScalarToSigned(to64, isDouble, GuestIndex(i.Op0Register), V0);
        return true;
    }

    // Compares and masks

    private bool EmitVectorTest(in Instruction i, Mnemonic mnemonic, RflagsBits live)
    {
        switch (mnemonic)
        {
            case Mnemonic.Comiss:
                EmitCompareToFlags(i, false, true, live);
                return true;
            case Mnemonic.Ucomiss:
                EmitCompareToFlags(i, false, false, live);
                return true;
            case Mnemonic.Comisd:
                EmitCompareToFlags(i, true, true, live);
                return true;
            case Mnemonic.Ucomisd:
                EmitCompareToFlags(i, true, false, live);
                return true;
            case Mnemonic.Ptest:
                EmitTestBits(i, -1, live);
                return true;
            case Mnemonic.Vtestps:
                EmitTestBits(i, 2, live);
                return true;
            case Mnemonic.Vtestpd:
                EmitTestBits(i, 3, live);
                return true;
            case Mnemonic.Movmskps:
                EmitSignMask(i, false);
                return true;
            case Mnemonic.Movmskpd:
                EmitSignMask(i, true);
                return true;
            case Mnemonic.Pmovmskb:
                EmitByteMask(i);
                return true;
            default:
                return false;
        }
    }

    private void EmitCompareToFlags(in Instruction i, bool isDouble, bool signaling, RflagsBits live)
    {
        var (right, _) = Source(i, 1, V6, V7);
        _code.CompareScalar(isDouble, signaling, VectorAt(i, 0), right);
        if ((live & RflagsBits.PF) != 0)
        {
            // PF reports a NaN. The register holds a byte with that parity, so 1 means clear.
            _code.Cset(ParityRegister, Cond.Vc);
        }

        _code.AxFlag();
        ClearAuxiliary(live);
    }

    private void ClearAuxiliary(RflagsBits live)
    {
        if ((live & RflagsBits.AF) != 0)
        {
            _code.MovImmediate(AuxiliaryRegister, 0);
        }
    }

    /// <summary>
    /// ZF: first and second have no bit in common. CF: the second has no bit outside the first. With a size,
    /// only the sign bits of the elements count.
    /// </summary>
    private void EmitTestBits(in Instruction i, int size, RflagsBits live)
    {
        var second = Source(i, 1, V6, V7);
        var (low, high) = Source(i, 0, V4, V5);
        _code.Bitwise(Neon3.And, V0, low, second.Low);
        _code.Bitwise(Neon3.AndNot, V1, second.Low, low);
        if (IsWide(i))
        {
            _code.Bitwise(Neon3.And, V2, high, second.High);
            _code.Bitwise(Neon3.AndNot, V3, second.High, high);
            _code.Bitwise(Neon3.Or, V0, V0, V2);
            _code.Bitwise(Neon3.Or, V1, V1, V3);
        }

        foreach (var (vector, general) in new[] { (V0, T2), (V1, T3) })
        {
            if (size >= 0)
            {
                _code.ShiftRight(NeonShift.RightUnsigned, size, vector, vector, (8 << size) - 1);
            }

            _code.MaxAcrossWords(vector, vector);
            _code.ScalarToGeneral(false, general, vector);
        }

        _code.AddSubImmediate(false, true, Zr, T3, 0, true);
        _code.Cset(T3, Cond.Ne);
        _code.Ands(true, Zr, T2, T2);
        _code.BitToCarry(T3, 0);
        if ((live & RflagsBits.PF) != 0)
        {
            _code.MovImmediate(ParityRegister, 1);
        }

        ClearAuxiliary(live);
    }

    /// <summary>movmskps and movmskpd: the sign bits as a number.</summary>
    private void EmitSignMask(in Instruction i, bool isDouble)
    {
        var target = GuestIndex(i.Op0Register);
        var (low, high) = Source(i, 1, V6, V7);
        var wide = IsWide(i);
        _code.LoadConstant(V1, new UInt128(0x00000003_00000002, 0x00000001_00000000));
        if (isDouble)
        {
            // The upper words of up to four doubles are four singles.
            if (!wide)
            {
                _code.ZeroVector(V2);
                high = V2;
            }

            _code.Permute(NeonPermute.UnzipOdd, 2, V0, low, high);
            SignsOf(V0, T2);
        }
        else
        {
            SignsOf(low, T2);
            if (wide)
            {
                SignsOf(high, T3);
                _code.Orr(false, T2, T2, T3, Shift.Lsl, 4);
            }
        }

        _code.Mov(false, target, T2);

        void SignsOf(int source, int general)
        {
            _code.ShiftRight(NeonShift.RightUnsigned, 2, V0, source, 31);
            _code.Vector(Neon3.ShiftUnsigned, 2, V0, V0, V1);
            _code.SumWords(V0, V0);
            _code.ScalarToGeneral(false, general, V0);
        }
    }

    private void EmitByteMask(in Instruction i)
    {
        var (low, high) = Source(i, 1, V6, V7);
        SignsOf(low, T2);
        if (IsWide(i))
        {
            SignsOf(high, T3);
            _code.Orr(false, T2, T2, T3, Shift.Lsl, 16);
        }

        _code.Mov(false, GuestIndex(i.Op0Register), T2);

        void SignsOf(int source, int general)
        {
            // Gathers neighbours: 1 bit per byte, 2 per half word, 4 per word, 8 per double word.
            _code.ShiftRight(NeonShift.RightUnsigned, 0, V0, source, 7);
            _code.ShiftRight(NeonShift.RightUnsignedAccumulate, 1, V0, V0, 7);
            _code.ShiftRight(NeonShift.RightUnsignedAccumulate, 2, V0, V0, 14);
            _code.ShiftRight(NeonShift.RightUnsignedAccumulate, 3, V0, V0, 28);
            _code.MoveToGeneral(0, general, V0, 0);
            _code.MoveToGeneral(0, T4, V0, 8);
            _code.Orr(false, general, general, T4, Shift.Lsl, 8);
        }
    }
}
