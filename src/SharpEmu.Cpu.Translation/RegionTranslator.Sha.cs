// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>SHA-1 and SHA-256. x86 keeps the first word of a block in the highest element, ARM64 in the lowest.</summary>
internal sealed partial class RegionTranslator
{
    private static ReadOnlySpan<uint> Sha1Constants => [0x5A82_7999, 0x6ED9_EBA1, 0x8F1B_BCDC, 0xCA62_C1D6];

    private bool EmitSha(in Instruction i, Mnemonic mnemonic)
    {
        if (mnemonic is not (Mnemonic.Sha1msg1 or Mnemonic.Sha1msg2 or Mnemonic.Sha1nexte or Mnemonic.Sha1rnds4 or
                Mnemonic.Sha256msg1 or Mnemonic.Sha256msg2 or Mnemonic.Sha256rnds2))
        {
            return false;
        }

        var target = VectorAt(i, 0);
        var source = Source(i, 1, V6, V7).Low;
        switch (mnemonic)
        {
            case Mnemonic.Sha1msg1:
                _code.ExtractBytes(V0, source, target, 8);
                _code.Bitwise(Neon3.Xor, target, target, V0);
                return true;
            case Mnemonic.Sha1msg2:
                // Each new word needs the one three before it, so the last needs the first of these.
                _code.ZeroVector(V3);
                _code.ExtractBytes(V0, V3, source, 12);
                _code.Bitwise(Neon3.Xor, V0, V0, target);
                RotateLeft(V1, V0, 1);
                _code.ExtractBytes(V0, V1, V3, 12);
                RotateLeft(V2, V0, 1);
                _code.Bitwise(Neon3.Xor, target, V1, V2);
                return true;
            case Mnemonic.Sha1nexte:
                _code.ZeroVector(V0);
                _code.InsertElement(2, V0, 3, target, 3);
                RotateLeft(V1, V0, 30);
                _code.Vector(Neon3.Add, 2, target, source, V1);
                return true;
            case Mnemonic.Sha1rnds4:
            {
                // The source already contains E, which ARM64 wants on its own.
                var function = i.Immediate8 & 3;
                _code.MovImmediate(T0, Sha1Constants[function]);
                _code.DuplicateGeneral(2, V1, T0);
                ReverseWords(V0, source);
                _code.Vector(Neon3.Add, 2, V1, V1, V0);
                ReverseWords(V0, target);
                _code.ZeroVector(V2);
                _code.Sha1Rounds(function switch { 0 => Sha1Function.Choose, 2 => Sha1Function.Majority, _ => Sha1Function.Parity }, V0, V2, V1);
                ReverseWords(target, V0);
                return true;
            }

            case Mnemonic.Sha256msg1:
                _code.Sha256Schedule0(target, source);
                return true;
            case Mnemonic.Sha256msg2:
                // ARM64 also adds the words seven before, which a program for x86 has done already. With zeros
                // there, the only thing too much is the lowest word of the source.
                _code.ZeroVector(V0);
                _code.InsertElement(2, V0, 3, source, 0);
                _code.MoveVector(V1, source);
                _code.Vector(Neon3.Sub, 2, target, target, V0);
                _code.ZeroVector(V0);
                _code.Sha256Schedule1(target, V0, V1);
                return true;
            default:
                EmitSha256Rounds(target, source);
                return true;
        }
    }

    private void RotateLeft(int rd, int rn, int bits)
    {
        _code.ShiftLeft(2, rd, rn, bits);
        _code.ShiftRight(NeonShift.RightUnsignedAccumulate, 2, rd, rn, 32 - bits);
    }

    private void ReverseWords(int rd, int rn)
    {
        _code.Vector(Neon2.Reverse64, 2, rd, rn);
        _code.ExtractBytes(rd, rd, rd, 8);
    }

    /// <summary>
    /// Two rounds; ARM64 only does four at once. The target holds C, D, G and H from the highest word down, the
    /// source A, B, E and F, and xmm0 the two sums of a message word and a constant.
    /// </summary>
    private void EmitSha256Rounds(int target, int source)
    {
        const int a = T5, b = T6, c = AddressRegister, e = T0, f = T1, g = T2, sum = T3, next = T4, scratch = LinkRegister;
        _code.MoveToGeneral(2, e, source, 1);
        _code.MoveToGeneral(2, f, source, 0);
        _code.MoveToGeneral(2, g, target, 1);
        Sigma(sum, e, 6, 11, 25);
        Choose(scratch, e, f, g);
        _code.Add(false, sum, sum, scratch);
        AddWord(sum, target, 0, scratch);
        AddWord(sum, 0, 0, scratch);
        _code.MoveToGeneral(2, next, target, 2);
        _code.Add(false, next, next, sum);
        _code.MoveToGeneral(2, a, source, 3);
        _code.MoveToGeneral(2, b, source, 2);
        _code.MoveToGeneral(2, c, target, 3);
        Sigma(scratch, a, 2, 13, 22);
        _code.Add(false, sum, sum, scratch);
        Majority(scratch, a, b, c);
        _code.Add(false, sum, sum, scratch);

        // The second round: sum, a, b and the old C are now A to D; next, e, f and g are E to H.
        AddWord(g, 0, 1, scratch);
        Sigma(scratch, next, 6, 11, 25);
        _code.Add(false, g, g, scratch);
        Choose(scratch, next, e, f);
        _code.Add(false, g, g, scratch);
        _code.MoveToGeneral(2, e, target, 3);
        _code.Add(false, e, e, g);
        Sigma(scratch, sum, 2, 13, 22);
        _code.Add(false, g, g, scratch);
        Majority(scratch, sum, a, b);
        _code.Add(false, g, g, scratch);

        _code.Bfi(true, next, e, 32, 32);
        _code.Bfi(true, sum, g, 32, 32);
        _code.GeneralToScalar(true, target, next);
        _code.InsertGeneral(3, target, 1, sum);
    }

    private void AddWord(int rd, int vector, int element, int scratch)
    {
        _code.MoveToGeneral(2, scratch, vector, element);
        _code.Add(false, rd, rd, scratch);
    }

    private void Sigma(int rd, int rn, int first, int second, int third)
    {
        _code.RorImmediate(false, rd, rn, first);
        _code.Eor(false, rd, rd, rn, Shift.Ror, second);
        _code.Eor(false, rd, rd, rn, Shift.Ror, third);
    }

    /// <summary>rd = (x and y) or (not x and z)</summary>
    private void Choose(int rd, int x, int y, int z)
    {
        _code.Eor(false, rd, y, z);
        _code.And(false, rd, rd, x);
        _code.Eor(false, rd, rd, z);
    }

    /// <summary>rd = the bits set in at least two of the three. z is overwritten.</summary>
    private void Majority(int rd, int x, int y, int z)
    {
        _code.Eor(false, rd, x, y);
        _code.Eor(false, z, y, z);
        _code.And(false, rd, rd, z);
        _code.Eor(false, rd, rd, y);
    }
}
