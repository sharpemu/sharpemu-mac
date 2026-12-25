// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>Vector integer arithmetic, shuffles and AES.</summary>
internal sealed partial class RegionTranslator
{
    private static readonly Dictionary<Mnemonic, (Neon3 Operation, int Size)> PackedInteger = new()
    {
        [Mnemonic.Paddb] = (Neon3.Add, 0),
        [Mnemonic.Paddw] = (Neon3.Add, 1),
        [Mnemonic.Paddd] = (Neon3.Add, 2),
        [Mnemonic.Paddq] = (Neon3.Add, 3),
        [Mnemonic.Psubb] = (Neon3.Sub, 0),
        [Mnemonic.Psubw] = (Neon3.Sub, 1),
        [Mnemonic.Psubd] = (Neon3.Sub, 2),
        [Mnemonic.Psubq] = (Neon3.Sub, 3),
        [Mnemonic.Paddsb] = (Neon3.AddSaturateSigned, 0),
        [Mnemonic.Paddsw] = (Neon3.AddSaturateSigned, 1),
        [Mnemonic.Paddusb] = (Neon3.AddSaturateUnsigned, 0),
        [Mnemonic.Paddusw] = (Neon3.AddSaturateUnsigned, 1),
        [Mnemonic.Psubsb] = (Neon3.SubSaturateSigned, 0),
        [Mnemonic.Psubsw] = (Neon3.SubSaturateSigned, 1),
        [Mnemonic.Psubusb] = (Neon3.SubSaturateUnsigned, 0),
        [Mnemonic.Psubusw] = (Neon3.SubSaturateUnsigned, 1),
        [Mnemonic.Pmullw] = (Neon3.Multiply, 1),
        [Mnemonic.Pmulld] = (Neon3.Multiply, 2),
        [Mnemonic.Pcmpeqb] = (Neon3.Equal, 0),
        [Mnemonic.Pcmpeqw] = (Neon3.Equal, 1),
        [Mnemonic.Pcmpeqd] = (Neon3.Equal, 2),
        [Mnemonic.Pcmpeqq] = (Neon3.Equal, 3),
        [Mnemonic.Pcmpgtb] = (Neon3.GreaterSigned, 0),
        [Mnemonic.Pcmpgtw] = (Neon3.GreaterSigned, 1),
        [Mnemonic.Pcmpgtd] = (Neon3.GreaterSigned, 2),
        [Mnemonic.Pcmpgtq] = (Neon3.GreaterSigned, 3),
        [Mnemonic.Pmaxsb] = (Neon3.MaxSigned, 0),
        [Mnemonic.Pmaxsw] = (Neon3.MaxSigned, 1),
        [Mnemonic.Pmaxsd] = (Neon3.MaxSigned, 2),
        [Mnemonic.Pmaxub] = (Neon3.MaxUnsigned, 0),
        [Mnemonic.Pmaxuw] = (Neon3.MaxUnsigned, 1),
        [Mnemonic.Pmaxud] = (Neon3.MaxUnsigned, 2),
        [Mnemonic.Pminsb] = (Neon3.MinSigned, 0),
        [Mnemonic.Pminsw] = (Neon3.MinSigned, 1),
        [Mnemonic.Pminsd] = (Neon3.MinSigned, 2),
        [Mnemonic.Pminub] = (Neon3.MinUnsigned, 0),
        [Mnemonic.Pminuw] = (Neon3.MinUnsigned, 1),
        [Mnemonic.Pminud] = (Neon3.MinUnsigned, 2),
        [Mnemonic.Pavgb] = (Neon3.AverageUnsigned, 0),
        [Mnemonic.Pavgw] = (Neon3.AverageUnsigned, 1),
        [Mnemonic.Phaddw] = (Neon3.AddPairwise, 1),
        [Mnemonic.Phaddd] = (Neon3.AddPairwise, 2),
    };

    private static readonly Dictionary<Mnemonic, (bool Signed, int From, int To)> Extensions = new()
    {
        [Mnemonic.Pmovsxbw] = (true, 0, 1),
        [Mnemonic.Pmovsxbd] = (true, 0, 2),
        [Mnemonic.Pmovsxbq] = (true, 0, 3),
        [Mnemonic.Pmovsxwd] = (true, 1, 2),
        [Mnemonic.Pmovsxwq] = (true, 1, 3),
        [Mnemonic.Pmovsxdq] = (true, 2, 3),
        [Mnemonic.Pmovzxbw] = (false, 0, 1),
        [Mnemonic.Pmovzxbd] = (false, 0, 2),
        [Mnemonic.Pmovzxbq] = (false, 0, 3),
        [Mnemonic.Pmovzxwd] = (false, 1, 2),
        [Mnemonic.Pmovzxwq] = (false, 1, 3),
        [Mnemonic.Pmovzxdq] = (false, 2, 3),
    };

    private bool EmitVectorInteger(in Instruction i, Mnemonic mnemonic)
    {
        if (PackedInteger.TryGetValue(mnemonic, out var simple))
        {
            return Packed(i, simple.Operation, simple.Size);
        }

        if (Extensions.TryGetValue(mnemonic, out var extension))
        {
            EmitExtension(i, extension.Signed, extension.From, extension.To);
            return true;
        }

        switch (mnemonic)
        {
            case Mnemonic.Pand or Mnemonic.Andps or Mnemonic.Andpd:
                return Packed(i, Neon3.And);
            case Mnemonic.Por or Mnemonic.Orps or Mnemonic.Orpd:
                return Packed(i, Neon3.Or);
            case Mnemonic.Pandn or Mnemonic.Andnps or Mnemonic.Andnpd:
                return Packed(i, (rd, rn, rm) => _code.Bitwise(Neon3.AndNot, rd, rm, rn));
            case Mnemonic.Pxor or Mnemonic.Xorps or Mnemonic.Xorpd:
            {
                var first = FirstSource(i);
                if (i.GetOpKind(first + 1) == OpKind.Register && i.GetOpRegister(first) == i.GetOpRegister(first + 1))
                {
                    // The usual way to write zero. As such it depends on nothing.
                    var target = VectorAt(i, 0);
                    _code.ZeroVector(target);
                    ZeroUpperIfVex(i, target);
                    return true;
                }

                return Packed(i, Neon3.Xor);
            }

            case Mnemonic.Pabsb:
                return Packed(i, (rd, rn) => _code.Vector(Neon2.Absolute, 0, rd, rn));
            case Mnemonic.Pabsw:
                return Packed(i, (rd, rn) => _code.Vector(Neon2.Absolute, 1, rd, rn));
            case Mnemonic.Pabsd:
                return Packed(i, (rd, rn) => _code.Vector(Neon2.Absolute, 2, rd, rn));
            case Mnemonic.Psignb:
                return EmitCopySign(i, 0);
            case Mnemonic.Psignw:
                return EmitCopySign(i, 1);
            case Mnemonic.Psignd:
                return EmitCopySign(i, 2);
            case Mnemonic.Phsubw:
                return EmitSplitPairs(i, Neon3.Sub, 1);
            case Mnemonic.Phsubd:
                return EmitSplitPairs(i, Neon3.Sub, 2);
            case Mnemonic.Phaddsw:
                return EmitSplitPairs(i, Neon3.AddSaturateSigned, 1);
            case Mnemonic.Phsubsw:
                return EmitSplitPairs(i, Neon3.SubSaturateSigned, 1);
            case Mnemonic.Pmulhw:
                return EmitMultiplyHigh(i, NeonLong.MultiplySigned);
            case Mnemonic.Pmulhuw:
                return EmitMultiplyHigh(i, NeonLong.MultiplyUnsigned);
            case Mnemonic.Pmulhrsw:
                return Packed(i, (rd, rn, rm) =>
                {
                    _code.Long(NeonLong.MultiplySigned, false, 1, V0, rn, rm);
                    _code.Long(NeonLong.MultiplySigned, true, 1, V1, rn, rm);
                    _code.ShiftRightNarrow(true, false, 1, rd, V0, 15);
                    _code.ShiftRightNarrow(true, true, 1, rd, V1, 15);
                });
            case Mnemonic.Pmuludq:
                return EmitMultiplyEven(i, NeonLong.MultiplyUnsigned);
            case Mnemonic.Pmuldq:
                return EmitMultiplyEven(i, NeonLong.MultiplySigned);
            case Mnemonic.Pmaddwd:
                return Packed(i, (rd, rn, rm) =>
                {
                    _code.Long(NeonLong.MultiplySigned, false, 1, V0, rn, rm);
                    _code.Long(NeonLong.MultiplySigned, true, 1, V1, rn, rm);
                    _code.Vector(Neon3.AddPairwise, 2, rd, V0, V1);
                });
            case Mnemonic.Pmaddubsw:
                return Packed(i, (rd, rn, rm) =>
                {
                    // Unsigned times signed bytes; each product fits 16 bits, only the sum saturates.
                    _code.Extend(false, false, 0, V0, rn);
                    _code.Extend(true, false, 0, V1, rm);
                    _code.Vector(Neon3.Multiply, 1, V0, V0, V1);
                    _code.Extend(false, true, 0, V1, rn);
                    _code.Extend(true, true, 0, V2, rm);
                    _code.Vector(Neon3.Multiply, 1, V1, V1, V2);
                    _code.Permute(NeonPermute.UnzipEven, 1, V2, V0, V1);
                    _code.Permute(NeonPermute.UnzipOdd, 1, V1, V0, V1);
                    _code.Vector(Neon3.AddSaturateSigned, 1, rd, V2, V1);
                });
            case Mnemonic.Psadbw:
                return Packed(i, (rd, rn, rm) =>
                {
                    _code.Vector(Neon3.AbsoluteDifferenceUnsigned, 0, rd, rn, rm);
                    _code.Vector(Neon2.PairLongUnsigned, 0, rd, rd);
                    _code.Vector(Neon2.PairLongUnsigned, 1, rd, rd);
                    _code.Vector(Neon2.PairLongUnsigned, 2, rd, rd);
                });
            case Mnemonic.Packsswb:
                return EmitPack(i, Neon2.NarrowSaturateSigned, 0);
            case Mnemonic.Packssdw:
                return EmitPack(i, Neon2.NarrowSaturateSigned, 1);
            case Mnemonic.Packuswb:
                return EmitPack(i, Neon2.NarrowSaturateToUnsigned, 0);
            case Mnemonic.Packusdw:
                return EmitPack(i, Neon2.NarrowSaturateToUnsigned, 1);
            case Mnemonic.Psllw:
                return EmitVectorShift(i, Shift.Lsl, 1);
            case Mnemonic.Pslld:
                return EmitVectorShift(i, Shift.Lsl, 2);
            case Mnemonic.Psllq:
                return EmitVectorShift(i, Shift.Lsl, 3);
            case Mnemonic.Psrlw:
                return EmitVectorShift(i, Shift.Lsr, 1);
            case Mnemonic.Psrld:
                return EmitVectorShift(i, Shift.Lsr, 2);
            case Mnemonic.Psrlq:
                return EmitVectorShift(i, Shift.Lsr, 3);
            case Mnemonic.Psraw:
                return EmitVectorShift(i, Shift.Asr, 1);
            case Mnemonic.Psrad:
                return EmitVectorShift(i, Shift.Asr, 2);
            case Mnemonic.Vpsllvd:
                return EmitShiftEach(i, Shift.Lsl, 2);
            case Mnemonic.Vpsllvq:
                return EmitShiftEach(i, Shift.Lsl, 3);
            case Mnemonic.Vpsrlvd:
                return EmitShiftEach(i, Shift.Lsr, 2);
            case Mnemonic.Vpsrlvq:
                return EmitShiftEach(i, Shift.Lsr, 3);
            case Mnemonic.Vpsravd:
                return EmitShiftEach(i, Shift.Asr, 2);
            case Mnemonic.Aesenc or Mnemonic.Aesenclast or Mnemonic.Aesdec or Mnemonic.Aesdeclast:
                return Packed(i, (rd, rn, rm) =>
                {
                    // ARM64 adds its key before the round, x86 after it.
                    _code.ZeroVector(V1);
                    _code.MoveVector(V0, rn);
                    if (mnemonic is Mnemonic.Aesenc or Mnemonic.Aesenclast)
                    {
                        _code.AesEncrypt(V0, V1);
                        if (mnemonic == Mnemonic.Aesenc)
                        {
                            _code.AesMixColumns(V0, V0);
                        }
                    }
                    else
                    {
                        _code.AesDecrypt(V0, V1);
                        if (mnemonic == Mnemonic.Aesdec)
                        {
                            _code.AesInverseMixColumns(V0, V0);
                        }
                    }

                    _code.Bitwise(Neon3.Xor, rd, V0, rm);
                });
            case Mnemonic.Aesimc:
                return Packed(i, (rd, rn) => _code.AesInverseMixColumns(rd, rn));
            case Mnemonic.Aeskeygenassist:
                return EmitKeyAssist(i);
            case Mnemonic.Pclmulqdq:
            {
                var selector = i.Immediate8;
                return Packed(i, (rd, rn, rm) =>
                {
                    _code.DuplicateElement(3, V0, rn, selector & 1);
                    _code.DuplicateElement(3, V1, rm, (selector >> 4) & 1);
                    _code.Long(NeonLong.MultiplyPolynomial, false, 3, rd, V0, V1);
                });
            }

            case Mnemonic.Mpsadbw:
            {
                // Eight sums of the differences between four bytes of the second source and those at each of
                // eight neighbouring places in the first. The halves have three bits of the immediate each.
                int control = i.Immediate8;
                var upper = IsWide(i);
                return Packed(i, (rd, rn, rm) =>
                {
                    var half = upper ? control >> 3 : control;
                    upper = false;
                    for (var n = 0; n < 4; n++)
                    {
                        _code.ExtractBytes(V1, rn, rn, (half & 4) + n);
                        _code.DuplicateElement(0, V2, rm, ((half & 3) * 4) + n);
                        _code.Long(n == 0 ? NeonLong.AbsoluteDifference : NeonLong.AbsoluteDifferenceAccumulate, false, 0, V0, V1, V2);
                    }

                    _code.MoveVector(rd, V0);
                });
            }

            case Mnemonic.Phminposuw:
            {
                // With each element's number below it, the smallest pair is the smallest element, first come.
                var (source, _) = Source(i, 1, V6, V7);
                var target = VectorAt(i, 0);
                _code.LoadConstant(V1, new UInt128(0x0007_0006_0005_0004, 0x0003_0002_0001_0000));
                _code.Permute(NeonPermute.ZipLow, 1, V0, V1, source);
                _code.Permute(NeonPermute.ZipHigh, 1, V1, V1, source);
                _code.Vector(Neon3.MinUnsigned, 2, V0, V0, V1);
                _code.MinAcrossWords(V0, V0);
                _code.ScalarToGeneral(false, T2, V0);
                _code.RorImmediate(false, T2, T2, 16);
                _code.GeneralToScalar(false, target, T2);
                ZeroUpperIfVex(i, target);
                return true;
            }

            default:
                return false;
        }
    }

    private void EmitExtension(in Instruction i, bool signed, int from, int to)
    {
        var target = VectorAt(i, 0);
        var (source, _) = Source(i, 1, V6, V7);

        // The last step decides which half of the result it makes.
        for (; from < to - 1; from++)
        {
            _code.Extend(signed, false, from, V6, source);
            source = V6;
        }

        if (IsWide(i))
        {
            var upper = UpperTarget(target, V5);
            _code.Extend(signed, true, from, upper, source);
            WriteUpper(target, upper);
        }

        _code.Extend(signed, false, from, target, source);
        if (!IsWide(i))
        {
            ZeroUpperIfVex(i, target);
        }
    }

    /// <summary>psign: negate, clear or keep each element by the sign of the other operand.</summary>
    private bool EmitCopySign(in Instruction i, int size) => Packed(i, (rd, rn, rm) =>
    {
        _code.Vector(Neon2.LessThanZero, size, V0, rm);
        _code.Vector(Neon2.Negate, size, V1, rn);
        _code.Bitwise(Neon3.Select, V0, V1, rn);
        _code.Vector(Neon2.EqualZero, size, V1, rm);
        _code.Bitwise(Neon3.AndNot, rd, V0, V1);
    });

    /// <summary>Pairwise operations NEON has no single instruction for.</summary>
    private bool EmitSplitPairs(in Instruction i, Neon3 operation, int size) => Packed(i, (rd, rn, rm) =>
    {
        _code.Permute(NeonPermute.UnzipEven, size, V0, rn, rm);
        _code.Permute(NeonPermute.UnzipOdd, size, V1, rn, rm);
        _code.Vector(operation, size, rd, V0, V1);
    });

    private bool EmitMultiplyHigh(in Instruction i, NeonLong operation) => Packed(i, (rd, rn, rm) =>
    {
        _code.Long(operation, false, 1, V0, rn, rm);
        _code.Long(operation, true, 1, V1, rn, rm);
        _code.Permute(NeonPermute.UnzipOdd, 1, rd, V0, V1);
    });

    private bool EmitMultiplyEven(in Instruction i, NeonLong operation) => Packed(i, (rd, rn, rm) =>
    {
        _code.Resize(Neon2.Narrow, false, 2, V0, rn);
        _code.Resize(Neon2.Narrow, false, 2, V1, rm);
        _code.Long(operation, false, 2, rd, V0, V1);
    });

    private bool EmitPack(in Instruction i, Neon2 operation, int size) => Packed(i, (rd, rn, rm) =>
    {
        _code.Resize(operation, false, size, V0, rn);
        _code.Resize(operation, true, size, V0, rm);
        _code.MoveVector(rd, V0);
    });

    /// <summary>Shifts all elements by one count: an immediate or the low 64 bits of a register or memory.</summary>
    private bool EmitVectorShift(in Instruction i, Shift kind, int size)
    {
        var bits = 8 << size;
        var first = FirstSource(i);
        if (i.GetOpKind(first + 1) == OpKind.Immediate8)
        {
            var count = (int)i.Immediate8;
            return Packed(i, (rd, rn) =>
            {
                if (count >= bits && kind != Shift.Asr)
                {
                    _code.ZeroVector(rd);
                }
                else if (count == 0)
                {
                    MoveUnlessSame(rd, rn);
                }
                else if (kind == Shift.Lsl)
                {
                    _code.ShiftLeft(size, rd, rn, count);
                }
                else
                {
                    _code.ShiftRight(kind == Shift.Asr ? NeonShift.RightSigned : NeonShift.RightUnsigned, size, rd, rn,
                        Math.Min(count, bits - (kind == Shift.Asr ? 1 : 0)));
                }
            }, first);
        }

        // NEON reads the count from the lowest byte of each element, so it is limited to what fits there
        // and still shifts everything out.
        var (counts, _) = Source(i, first + 1, V6, V7);
        _code.Resize(Neon2.NarrowSaturateUnsigned, false, 2, V3, counts);
        _code.MoveVectorImmediate(2, V2, kind == Shift.Asr ? bits - 1 : bits);
        _code.Vector(Neon3.MinUnsigned, 2, V3, V3, V2);
        if (kind != Shift.Lsl)
        {
            _code.Vector(Neon2.Negate, 2, V3, V3);
        }

        _code.DuplicateElement(size, V3, V3, 0);
        return Packed(i, (rd, rn) => _code.Vector(kind == Shift.Asr ? Neon3.ShiftSigned : Neon3.ShiftUnsigned, size, rd, rn, V3), first);
    }

    /// <summary>Shifts each element by the matching one of the second source.</summary>
    private bool EmitShiftEach(in Instruction i, Shift kind, int size) => Packed(i, (rd, rn, rm) =>
    {
        if (size == 3)
        {
            _code.ShiftRight(NeonShift.RightUnsigned, 3, V0, rm, 6);
            _code.Vector(Neon2.EqualZero, 3, V0, V0);
            var count = rm;
            if (kind != Shift.Lsl)
            {
                _code.Vector(Neon2.Negate, 3, V1, rm);
                count = V1;
            }

            _code.Vector(Neon3.ShiftUnsigned, 3, V1, rn, count);
            _code.Bitwise(Neon3.And, rd, V1, V0);
            return;
        }

        _code.MoveVectorImmediate(2, V0, kind == Shift.Asr ? 31 : 32);
        _code.Vector(Neon3.MinUnsigned, 2, V0, rm, V0);
        if (kind != Shift.Lsl)
        {
            _code.Vector(Neon2.Negate, 2, V0, V0);
        }

        _code.Vector(kind == Shift.Asr ? Neon3.ShiftSigned : Neon3.ShiftUnsigned, 2, rd, rn, V0);
    });

    private bool EmitKeyAssist(in Instruction i)
    {
        var constant = (uint)i.Immediate8;
        return Packed(i, (rd, rn) =>
        {
            // The round also shifts the rows; the shuffle takes each byte from where that put it.
            _code.ZeroVector(V1);
            _code.MoveVector(V0, rn);
            _code.AesEncrypt(V0, V1);
            Span<byte> from = stackalloc byte[16];
            ReadOnlySpan<byte> source = [4, 5, 6, 7, 5, 6, 7, 4, 12, 13, 14, 15, 13, 14, 15, 12];
            for (var n = 0; n < 16; n++)
            {
                // Row r of column c moved to column c - r.
                var row = source[n] % 4;
                from[n] = (byte)(((((source[n] / 4) - row + 4) % 4) * 4) + row);
            }

            ByteShuffle.Emit(_code, rd, V0, V0, from, V2);
            _code.LoadConstant(V1, new UInt128((ulong)constant << 32, (ulong)constant << 32));
            _code.Bitwise(Neon3.Xor, rd, rd, V1);
        });
    }

    // Shuffles

    private bool EmitVectorShuffle(in Instruction i, Mnemonic mnemonic)
    {
        switch (mnemonic)
        {
            case Mnemonic.Punpcklbw:
                return EmitUnpack(i, NeonPermute.ZipLow, 0);
            case Mnemonic.Punpcklwd:
                return EmitUnpack(i, NeonPermute.ZipLow, 1);
            case Mnemonic.Punpckldq or Mnemonic.Unpcklps:
                return EmitUnpack(i, NeonPermute.ZipLow, 2);
            case Mnemonic.Punpcklqdq or Mnemonic.Unpcklpd or Mnemonic.Movlhps:
                return EmitUnpack(i, NeonPermute.ZipLow, 3);
            case Mnemonic.Punpckhbw:
                return EmitUnpack(i, NeonPermute.ZipHigh, 0);
            case Mnemonic.Punpckhwd:
                return EmitUnpack(i, NeonPermute.ZipHigh, 1);
            case Mnemonic.Punpckhdq or Mnemonic.Unpckhps:
                return EmitUnpack(i, NeonPermute.ZipHigh, 2);
            case Mnemonic.Punpckhqdq or Mnemonic.Unpckhpd:
                return EmitUnpack(i, NeonPermute.ZipHigh, 3);
            case Mnemonic.Movhlps:
                return Packed(i, (rd, rn, rm) => _code.Permute(NeonPermute.ZipHigh, 3, rd, rm, rn));
            case Mnemonic.Movddup:
                return Packed(i, (rd, rn) => _code.DuplicateElement(3, rd, rn, 0));
            case Mnemonic.Movsldup:
                return Packed(i, (rd, rn) => _code.Permute(NeonPermute.TransposeEven, 2, rd, rn, rn));
            case Mnemonic.Movshdup:
                return Packed(i, (rd, rn) => _code.Permute(NeonPermute.TransposeOdd, 2, rd, rn, rn));
            case Mnemonic.Shufps:
                return EmitSelect(i, 2, static (imm, lane, n) => ((imm >> (n * 2)) & 3) + (n < 2 ? 0 : 4));
            case Mnemonic.Shufpd:
                return EmitSelect(i, 3, static (imm, lane, n) => ((imm >> ((lane * 2) + n)) & 1) + (n * 2));
            case Mnemonic.Blendps or Mnemonic.Vpblendd:
                return EmitSelect(i, 2, static (imm, lane, n) => n + (((imm >> ((lane * 4) + n)) & 1) * 4));
            case Mnemonic.Blendpd:
                return EmitSelect(i, 3, static (imm, lane, n) => n + (((imm >> ((lane * 2) + n)) & 1) * 2));
            case Mnemonic.Pblendw:
                return EmitSelect(i, 1, static (imm, lane, n) => n + (((imm >> n) & 1) * 8));
            case Mnemonic.Pshufd:
                return EmitArrange(i, 2, static (imm, lane, n) => (imm >> (n * 2)) & 3);
            case Mnemonic.Pshuflw:
                return EmitArrange(i, 1, static (imm, lane, n) => n < 4 ? (imm >> (n * 2)) & 3 : n);
            case Mnemonic.Pshufhw:
                return EmitArrange(i, 1, static (imm, lane, n) => n < 4 ? n : ((imm >> ((n - 4) * 2)) & 3) + 4);
            case Mnemonic.Vpermilps when i.Op2Kind == OpKind.Immediate8:
                return EmitArrange(i, 2, static (imm, lane, n) => (imm >> (n * 2)) & 3);
            case Mnemonic.Vpermilpd when i.Op2Kind == OpKind.Immediate8:
                return EmitArrange(i, 3, static (imm, lane, n) => (imm >> ((lane * 2) + n)) & 1);
            case Mnemonic.Vpermilps:
                return Packed(i, (rd, rn, rm) =>
                {
                    WordIndicesToBytes(V0, rm, 3);
                    _code.TableLookup(false, rd, rn, V0);
                });
            case Mnemonic.Vpermilpd:
                return Packed(i, (rd, rn, rm) =>
                {
                    // Bit 1 of each index picks the element.
                    _code.ShiftLeft(3, V0, rm, 62);
                    _code.Vector(Neon2.LessThanZero, 3, V0, V0);
                    _code.DuplicateElement(3, V1, rn, 1);
                    _code.DuplicateElement(3, V2, rn, 0);
                    _code.Bitwise(Neon3.Select, V0, V1, V2);
                    _code.MoveVector(rd, V0);
                });
            case Mnemonic.Pshufb:
                return Packed(i, (rd, rn, rm) =>
                {
                    // A set top bit clears the byte, and only the low four bits index: keep just those.
                    _code.MoveVectorImmediate(0, V0, 0x8F);
                    _code.Bitwise(Neon3.And, V0, rm, V0);
                    _code.TableLookup(false, rd, rn, V0);
                });
            case Mnemonic.Palignr:
            {
                var count = (int)i.Immediate8;
                return Packed(i, (rd, rn, rm) =>
                {
                    switch (count)
                    {
                        case 0:
                            MoveUnlessSame(rd, rm);
                            break;
                        case < 16:
                            _code.ExtractBytes(rd, rm, rn, count);
                            break;
                        default:
                            ShiftBytesRight(rd, rn, count - 16);
                            break;
                    }
                });
            }

            case Mnemonic.Psrldq:
            {
                var count = (int)i.Immediate8;
                return Packed(i, (rd, rn) => ShiftBytesRight(rd, rn, count), FirstSource(i));
            }

            case Mnemonic.Pslldq:
            {
                var count = (int)i.Immediate8;
                return Packed(i, (rd, rn) =>
                {
                    if (count is > 0 and < 16)
                    {
                        _code.ZeroVector(V0);
                        _code.ExtractBytes(rd, V0, rn, 16 - count);
                    }
                    else
                    {
                        ShiftBytesRight(rd, rn, count);
                    }
                }, FirstSource(i));
            }

            case Mnemonic.Insertps:
                EmitInsertSingle(i);
                return true;
            case Mnemonic.Blendvps:
                return EmitBlendBySign(i, 2);
            case Mnemonic.Blendvpd:
                return EmitBlendBySign(i, 3);
            case Mnemonic.Pblendvb:
                return EmitBlendBySign(i, 0);
            case Mnemonic.Vbroadcastss or Mnemonic.Vpbroadcastd:
                return EmitBroadcast(i, 2);
            case Mnemonic.Vbroadcastsd or Mnemonic.Vpbroadcastq:
                return EmitBroadcast(i, 3);
            case Mnemonic.Vpbroadcastb:
                return EmitBroadcast(i, 0);
            case Mnemonic.Vpbroadcastw:
                return EmitBroadcast(i, 1);
            case Mnemonic.Vbroadcastf128 or Mnemonic.Vbroadcasti128:
            {
                var target = VectorAt(i, 0);
                LoadMemory(i, target, 0);
                WriteUpper(target, target);
                return true;
            }

            case Mnemonic.Vextractf128 or Mnemonic.Vextracti128:
                EmitExtractHalf(i);
                return true;
            case Mnemonic.Vinsertf128 or Mnemonic.Vinserti128:
                EmitInsertHalf(i);
                return true;
            case Mnemonic.Vperm2f128 or Mnemonic.Vperm2i128:
                EmitPermuteHalves(i);
                return true;
            case Mnemonic.Vpermq or Mnemonic.Vpermpd when i.Op2Kind == OpKind.Immediate8:
                EmitPermuteQuarters(i);
                return true;
            case Mnemonic.Vpermd or Mnemonic.Vpermps:
                EmitPermuteWords(i);
                return true;
            default:
                return false;
        }
    }

    private bool EmitUnpack(in Instruction i, NeonPermute operation, int size) =>
        Packed(i, (rd, rn, rm) => _code.Permute(operation, size, rd, rn, rm));

    private void ShiftBytesRight(int rd, int rn, int count)
    {
        switch (count)
        {
            case 0:
                MoveUnlessSame(rd, rn);
                break;
            case < 16:
                _code.ZeroVector(V0);
                _code.ExtractBytes(rd, rn, V0, count);
                break;
            default:
                _code.ZeroVector(rd);
                break;
        }
    }

    /// <summary>
    /// Says where element n of a 16-byte half comes from: elements of the first source, then those of
    /// the second.
    /// </summary>
    private delegate int ElementSelector(int immediate, int lane, int element);

    private static void FillSelector(Span<byte> bytes, int size, int immediate, int lane, ElementSelector select)
    {
        var width = 1 << size;
        for (var n = 0; n < 16; n++)
        {
            bytes[n] = (byte)((select(immediate, lane, n / width) * width) + (n % width));
        }
    }

    /// <summary>A constant shuffle of two sources.</summary>
    private bool EmitSelect(in Instruction i, int size, ElementSelector select)
    {
        var immediate = i.Immediate8;
        var lane = IsWide(i) ? 1 : 0;
        return Packed(i, (rd, rn, rm) =>
        {
            // "Packed" does the upper half first.
            Span<byte> bytes = stackalloc byte[16];
            FillSelector(bytes, size, immediate, lane--, select);
            ByteShuffle.Emit(_code, rd, rn, rm, bytes, V0);
        });
    }

    /// <summary>A constant shuffle of one source.</summary>
    private bool EmitArrange(in Instruction i, int size, ElementSelector select)
    {
        var immediate = i.Immediate8;
        var lane = IsWide(i) ? 1 : 0;
        return Packed(i, (rd, rn) =>
        {
            Span<byte> bytes = stackalloc byte[16];
            FillSelector(bytes, size, immediate, lane--, select);
            ByteShuffle.Emit(_code, rd, rn, rn, bytes, V0);
        });
    }

    /// <summary>Turns 32-bit element indices into the byte indices of a table lookup.</summary>
    private void WordIndicesToBytes(int rd, int rn, int mask)
    {
        _code.MoveVectorImmediate(2, V1, mask);
        _code.Bitwise(Neon3.And, rd, rn, V1);
        _code.MoveVectorImmediate(0, V1, 4);
        _code.Vector(Neon3.Multiply, 2, rd, rd, V1);
        _code.LoadConstant(V1, new UInt128(0x03020100_03020100, 0x03020100_03020100));
        _code.Vector(Neon3.Add, 2, rd, rd, V1);
    }

    private void EmitInsertSingle(in Instruction i)
    {
        var target = VectorAt(i, 0);
        var first = FirstSource(i);
        var immediate = (int)i.Immediate8;
        var fromMemory = i.GetOpKind(first + 1) == OpKind.Memory;
        var (source, _) = Source(i, first + 1, V6, V7);
        _code.MoveVector(V0, VectorAt(i, first));
        _code.InsertElement(2, V0, (immediate >> 4) & 3, source, fromMemory ? 0 : immediate >> 6);
        if ((immediate & 15) != 0)
        {
            _code.ZeroVector(V1);
            for (var n = 0; n < 4; n++)
            {
                if ((immediate & (1 << n)) != 0)
                {
                    _code.InsertElement(2, V0, n, V1, 0);
                }
            }
        }

        _code.MoveVector(target, V0);
        ZeroUpperIfVex(i, target);
    }

    private bool EmitBlendBySign(in Instruction i, int size)
    {
        // SSE names the mask implicitly as xmm0, VEX as a fourth operand.
        var mask = i.OpCount > 3 ? VectorAt(i, 3) : 0;
        var upperNext = IsWide(i);
        return Packed(i, (rd, rn, rm) =>
        {
            var half = upperNext ? ReadUpper(mask, V3) : mask;
            upperNext = false;
            _code.Vector(Neon2.LessThanZero, size, V0, half);
            _code.Bitwise(Neon3.Select, V0, rm, rn);
            _code.MoveVector(rd, V0);
        });
    }

    private bool EmitBroadcast(in Instruction i, int size)
    {
        var target = VectorAt(i, 0);
        var (source, _) = Source(i, 1, V6, V7);
        _code.DuplicateElement(size, target, source, 0);
        if (IsWide(i))
        {
            WriteUpper(target, target);
        }
        else
        {
            ZeroUpper(target);
        }

        return true;
    }

    private void EmitExtractHalf(in Instruction i)
    {
        var source = VectorAt(i, 1);
        var half = (i.Immediate8 & 1) != 0 ? ReadUpper(source, V7) : source;
        if (i.Op0Kind == OpKind.Memory)
        {
            StoreMemory(i, half, 0);
            return;
        }

        var target = VectorAt(i, 0);
        MoveUnlessSame(target, half);
        ZeroUpper(target);
    }

    private void EmitInsertHalf(in Instruction i)
    {
        var target = VectorAt(i, 0);
        var first = VectorAt(i, 1);
        var (inserted, _) = Source(i, 2, V6, V7);
        if ((i.Immediate8 & 1) != 0)
        {
            WriteUpper(target, inserted);
            MoveUnlessSame(target, first);
        }
        else
        {
            if (target != first)
            {
                WriteUpper(target, ReadUpper(first, V7));
            }

            MoveUnlessSame(target, inserted);
        }
    }

    private void EmitPermuteHalves(in Instruction i)
    {
        var target = VectorAt(i, 0);
        var second = Source(i, 2, V6, V7);
        var (low, high) = Source(i, 1, V4, V5);
        var immediate = (int)i.Immediate8;
        Pick(V0, immediate);
        Pick(V1, immediate >> 4);
        _code.MoveVector(target, V0);
        WriteUpper(target, V1);

        void Pick(int rd, int selector)
        {
            if ((selector & 8) != 0)
            {
                _code.ZeroVector(rd);
            }
            else
            {
                _code.MoveVector(rd, (selector & 3) switch { 0 => low, 1 => high, 2 => second.Low, _ => second.High });
            }
        }
    }

    /// <summary>vpermq and vpermpd: any of the four quarters into each.</summary>
    private void EmitPermuteQuarters(in Instruction i)
    {
        var target = VectorAt(i, 0);
        var (low, high) = Source(i, 1, V6, V7);
        var immediate = (int)i.Immediate8;
        Span<byte> bytes = stackalloc byte[16];
        FillSelector(bytes, 3, immediate, 0, static (imm, _, n) => (imm >> (n * 2)) & 3);
        ByteShuffle.Emit(_code, V4, low, high, bytes, V0);
        FillSelector(bytes, 3, immediate, 1, static (imm, _, n) => (imm >> (4 + (n * 2))) & 3);
        ByteShuffle.Emit(_code, V5, low, high, bytes, V0);
        _code.MoveVector(target, V4);
        WriteUpper(target, V5);
    }

    /// <summary>vpermd and vpermps: any of the eight words into each. The indices are the first source.</summary>
    private void EmitPermuteWords(in Instruction i)
    {
        var target = VectorAt(i, 0);
        var (low, high) = Source(i, 2, V2, V3);
        MoveUnlessSame(V2, low);
        MoveUnlessSame(V3, high);
        var indices = VectorAt(i, 1);
        WordIndicesToBytes(V0, ReadUpper(indices, V0), 7);
        _code.TableLookup(true, V4, V2, V0);
        WordIndicesToBytes(V0, indices, 7);
        _code.TableLookup(true, target, V2, V0);
        WriteUpper(target, V4);
    }
}
