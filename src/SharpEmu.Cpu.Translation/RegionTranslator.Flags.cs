// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>Instructions that move the flags themselves, and rotates through the carry.</summary>
internal sealed partial class RegionTranslator
{
    private const int DirectionBit = 10;

    /// <summary>What user code sees set at all times: the reserved bit 1 and the interrupt flag.</summary>
    private const ulong FixedFlags = 0x202;

    private bool EmitFlagMove(in Instruction i, RflagsBits live)
    {
        switch (i.Mnemonic)
        {
            case Mnemonic.Clc:
                // The host's carry is the inverted CF.
                _code.MovImmediate(T0, 1);
                _code.BitToCarry(T0, 0);
                return true;
            case Mnemonic.Stc:
                _code.BitToCarry(Zr, 0);
                return true;
            case Mnemonic.Cmc:
                _code.Cfinv();
                return true;
            case Mnemonic.Cld:
                _code.LoadStore(false, 3, Zr, StateRegister, GuestState.DirectionOffset);
                return true;
            case Mnemonic.Std:
                _code.MovImmediate(T0, 1);
                _code.LoadStore(false, 3, T0, StateRegister, GuestState.DirectionOffset);
                return true;
            case Mnemonic.Lahf:
                CollectLowFlags(2);
                _code.Bfi(true, GuestRax, T2, 8, 8);
                return true;
            case Mnemonic.Sahf:
                _code.LsrImmediate(true, T2, GuestRax, 8);
                SetLowFlags(T2);
                return true;
            case Mnemonic.Pushfq:
                CollectLowFlags(FixedFlags);
                _code.Cset(T0, Cond.Vs);
                _code.Bfi(true, T2, T0, 11, 1);
                _code.LoadStore(true, 3, T0, StateRegister, GuestState.DirectionOffset);
                _code.Bfi(true, T2, T0, DirectionBit, 1);
                Push(T2);
                return true;
            case Mnemonic.Popfq:
                EmitPopFlags(i);
                return true;
            case Mnemonic.Rcl or Mnemonic.Rcr:
                EmitRotateThroughCarry(i, live);
                return true;
            default:
                return false;
        }
    }

    /// <summary>T2 = <paramref name="constant"/> with CF, PF, AF, ZF and SF in their places.</summary>
    private void CollectLowFlags(ulong constant)
    {
        _code.MovImmediate(T2, constant);
        _code.Cset(T0, Cond.Cc);
        _code.Bfi(true, T2, T0, 0, 1);
        EmitOddParity(T0);
        _code.FlipBit0(T0, T0);
        _code.Bfi(true, T2, T0, 2, 1);
        _code.LsrImmediate(true, T0, AuxiliaryRegister, 4);
        _code.Bfi(true, T2, T0, 4, 1);
        _code.Cset(T0, Cond.Eq);
        _code.Bfi(true, T2, T0, 6, 1);
        _code.Cset(T0, Cond.Mi);
        _code.Bfi(true, T2, T0, 7, 1);
    }

    /// <summary>The reverse, leaving OF alone.</summary>
    private void SetLowFlags(int source)
    {
        _code.Mvn(true, T0, source);
        _code.BitToCarry(T0, 0);
        _code.BitToZero(source, 6);
        _code.BitToNegative(source, 7);
        _code.Ubfx(true, ParityRegister, T0, 2, 1);
        _code.Mov(true, AuxiliaryRegister, source);
    }

    private void EmitPopFlags(in Instruction i)
    {
        Load(3, T2, GuestRsp, 0);

        // Single-stepping and alignment checks are not implemented, so asking for them is refused.
        // tbnz would not reach the exit of a large region.
        var refused = SideExit(i.IP, GuestExit.Unsupported);
        foreach (var bit in (ReadOnlySpan<int>)[8, 18])
        {
            _code.Ubfx(true, T0, T2, bit, 1);
            _code.Cbnz(true, T0, refused);
        }

        _code.AddSubImmediate(true, false, GuestRsp, GuestRsp, 8);
        SetLowFlags(T2);
        _code.BitToOverflow(T2, 11);
        _code.Ubfx(true, T0, T2, DirectionBit, 1);
        _code.LoadStore(false, 3, T0, StateRegister, GuestState.DirectionOffset);
    }

    private void EmitRotateThroughCarry(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var left = i.Mnemonic == Mnemonic.Rcl;
        var variable = CountIsRegister(i, 1);
        var source = ReadOperand(i, 0, T2);
        var unchanged = NewLabel();
        var count = 0;
        if (bits == 32)
        {
            _code.Mov(false, T2, source);
            source = T2;
            if (variable && i.Op0Kind == OpKind.Register)
            {
                // The upper half is cleared even when the count is zero.
                _code.Mov(false, GuestIndex(i.Op0Register), T2);
            }
        }

        // The operand and CF form one number of bits + 1 bits. T6 = how far that turns left, 1 to bits.
        if (variable)
        {
            _code.Ubfx(true, T6, GuestRcx, 0, bits == 64 ? 6 : 5);
            if (bits < 32)
            {
                _code.MovImmediate(T0, (ulong)bits + 1);
                _code.Udiv(true, T1, T6, T0);
                _code.Msub(true, T6, T1, T0, T6);
            }

            _code.Cbz(true, T6, unchanged);
            if (!left)
            {
                _code.MovImmediate(T0, (ulong)bits + 1);
                _code.Sub(true, T6, T0, T6);
            }
        }
        else
        {
            count = i.GetOpKind(1) == OpKind.Immediate8 ? i.Immediate8 & (bits == 64 ? 63 : 31) : 1;
            count %= bits + 1;
            if (count == 0)
            {
                if (i.Op0Kind == OpKind.Register)
                {
                    WriteOperand(i, 0, source);
                }

                return;
            }

            _code.MovImmediate(T6, (ulong)(left ? count : bits + 1 - count));
        }

        // result = source << n | CF << (n - 1) | source >> (bits + 1 - n), and CF = bit (bits - n).
        // At 64 bits, n can be 64 and register shifts take their amounts modulo 64, hence the two steps.
        _code.Cset(T0, Cond.Cc);
        _code.AddSubImmediate(true, true, T5, T6, 1);
        _code.LslImmediate(true, T4, source, 1);
        _code.Orr(true, T4, T4, T0);
        _code.ShiftVariable(true, Shift.Lsl, T4, T4, T5);
        _code.MovImmediate(T0, (ulong)bits);
        _code.Sub(true, T5, T0, T6);
        _code.ShiftVariable(true, Shift.Lsr, T5, source, T5);
        _code.Orr(true, T4, T4, T5, Shift.Lsr, 1);
        if ((live & (RflagsBits.CF | RflagsBits.OF)) != 0)
        {
            _code.Mvn(true, T0, T5);
            _code.BitToCarry(T0, 0);

            // Defined for a count of one only. Left: the sign changed. Right: the top two bits differ.
            _code.Eor(true, T0, T4, left ? source : T4, Shift.Lsl, left ? 0 : 1);
            _code.BitToOverflow(T0, bits - 1);
        }

        if (i.Op0Kind == OpKind.Memory)
        {
            WriteOperand(i, 0, T4, true);
            _code.Bind(unchanged);
        }
        else
        {
            WriteOperand(i, 0, T4);
            _code.Bind(unchanged);
        }
    }
}
