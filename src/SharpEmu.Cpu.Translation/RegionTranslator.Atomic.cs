// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>Locked instructions, xchg, xadd and cmpxchg.</summary>
/// <remarks>
/// <para>Every one of these is a full barrier on x86. An ARM64 atomic with acquire and release is one too,
/// except a compare-and-swap that does not store, which gets a barrier of its own.</para>
/// <para>ARM64 raises an alignment fault when an atomic crosses a 16-byte boundary, where x86 locks the
/// bus. Native/guest-faults.c then does its work.</para>
/// </remarks>
internal sealed partial class RegionTranslator
{
    /// <summary>
    /// Set while only the flags and registers of an instruction are emitted: T2 already has the old value of the
    /// memory operand, and the new one is already stored.
    /// </summary>
    private bool _memoryIsDone;

    /// <summary>The address of the memory operand in one register, because atomics take no offset.</summary>
    private void EmitPlainAddress(in Instruction i)
    {
        AddConstantTo(AddressRegister, EmitAddress(i, 0));
        _address = (AddressRegister, 0);
    }

    /// <summary>An instruction with a lock prefix that is not atomic without one.</summary>
    private bool EmitLocked(in Instruction i, RflagsBits live)
    {
        if (i.Op0Kind != OpKind.Memory || !OperandsAreInteger(i))
        {
            return false;
        }

        var bits = OperandBits(i, 0);
        var log2 = Log2(bits / 8);
        switch (i.Mnemonic)
        {
            case Mnemonic.Add or Mnemonic.Sub or Mnemonic.Adc or Mnemonic.Sbb or Mnemonic.And or Mnemonic.Or or Mnemonic.Xor:
            {
                EmitPlainAddress(i);
                var value = ReadSecond(i, T3);
                if (i.Mnemonic is Mnemonic.Adc or Mnemonic.Sbb)
                {
                    // The host carry is the inverted CF, and neither instruction here changes it.
                    _code.Cset(T5, Cond.Cc);
                    _code.Add(true, T5, T5, value);
                    value = T5;
                }

                if (i.Mnemonic is Mnemonic.Sub or Mnemonic.Sbb)
                {
                    _code.Sub(true, T5, Zr, value);
                    value = T5;
                }
                else if (i.Mnemonic == Mnemonic.And)
                {
                    _code.Mvn(true, T5, value);
                    value = T5;
                }

                _code.Atomic(i.Mnemonic switch
                {
                    Mnemonic.And => AtomicOperation.Clear,
                    Mnemonic.Or => AtomicOperation.Set,
                    Mnemonic.Xor => AtomicOperation.Xor,
                    _ => AtomicOperation.Add,
                }, log2, value, T2, AddressRegister);
                break;
            }

            case Mnemonic.Inc or Mnemonic.Dec or Mnemonic.Not:
                EmitPlainAddress(i);
                _code.MovImmediate(T5, i.Mnemonic == Mnemonic.Inc ? 1 : ulong.MaxValue);
                _code.Atomic(i.Mnemonic == Mnemonic.Not ? AtomicOperation.Xor : AtomicOperation.Add, log2, T5, T2, AddressRegister);
                break;
            case Mnemonic.Neg:
            {
                EmitPlainAddress(i);
                var retry = NewLabel();
                _code.Bind(retry);
                _code.LoadStore(true, log2, T2, AddressRegister);
                _code.Sub(true, T4, Zr, T2);
                _code.Mov(true, T5, T2);
                _code.CompareSwap(log2, T5, T4, AddressRegister);
                _code.Eor(true, T5, T5, T2);
                _code.Cbnz(true, T5, retry);
                break;
            }

            case Mnemonic.Bts or Mnemonic.Btr or Mnemonic.Btc:
                EmitBitAddress(i);
                _code.MovImmediate(T3, 1);
                _code.ShiftVariable(bits == 64, Shift.Lsl, T3, T3, T6);
                _code.Atomic(i.Mnemonic switch
                {
                    Mnemonic.Bts => AtomicOperation.Set,
                    Mnemonic.Btr => AtomicOperation.Clear,
                    _ => AtomicOperation.Xor,
                }, log2, T3, T2, AddressRegister);
                break;
            default:
                return false;
        }

        _memoryIsDone = true;
        var done = TryEmitInteger(i, live);
        _memoryIsDone = false;
        return done ? true : throw new InvalidOperationException($"{i} was refused after its atomic was emitted.");
    }

    /// <summary>
    /// Leaves the bit number in T6 and the address of its word in <see cref="AddressRegister"/>. A bit number
    /// in a register reaches beyond the operand, in both directions.
    /// </summary>
    private void EmitBitAddress(in Instruction i)
    {
        var bits = OperandBits(i, 0);
        if (i.Op1Kind != OpKind.Register)
        {
            EmitPlainAddress(i);
            _code.MovImmediate(T6, i.Immediate8 & (uint)(bits - 1));
            return;
        }

        AddConstantTo(AddressRegister, AddressOf(i, 0));
        var log2 = Log2(bits / 8);
        var number = GuestIndex(i.Op1Register);
        _code.Sbfx(true, T5, number, log2 + 3, bits - log2 - 3);
        _code.Add(true, AddressRegister, AddressRegister, T5, Shift.Lsl, log2);
        LookUp(AddressRegister);
        _address = (AddressRegister, 0);
        _code.Ubfx(true, T6, number, 0, log2 + 3);
    }

    private void EmitExchange(in Instruction i)
    {
        // Atomic with or without a lock prefix.
        var memory = i.Op0Kind == OpKind.Memory ? 0 : 1;
        EmitPlainAddress(i);
        _code.Atomic(AtomicOperation.Swap, Log2(OperandBits(i, 0) / 8), ReadOperand(i, 1 - memory, T3), T2, AddressRegister);
        WriteOperand(i, 1 - memory, T2);
    }

    private void EmitExchangeAdd(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        if (i.Op0Kind == OpKind.Memory)
        {
            EmitPlainAddress(i);
            var added = ReadOperand(i, 1, T3);
            _code.Atomic(AtomicOperation.Add, Log2(bits / 8), added, T2, AddressRegister);
            AddSubCore(false, bits, T4, T2, added, live);
            WriteOperand(i, 1, T2);
            return;
        }

        _code.Mov(true, T2, ReadOperand(i, 0, T2));
        AddSubCore(false, bits, T4, T2, ReadOperand(i, 1, T3), live);
        WriteOperand(i, 1, T2);
        WriteOperand(i, 0, T4);
    }

    /// <summary>
    /// For x86 a locked instruction comes after everything before it and before everything behind it, also if it stores
    /// nothing. casal is like that only when it stores. When it does not, it is an acquiring load, which comes before
    /// what is behind it, but may pass a store that is still on its way. It cannot pass a releasing store, and that
    /// cannot pass anything, so one to a place of this thread's own closes the gap, at a thirtieth of a barrier's price.
    /// </summary>
    private void EmitReleaseFence() => _code.StoreRelease(3, Zr, StateRegister, GuestState.FenceOffset);

    private void EmitCompareExchange(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var memory = i.Op0Kind == OpKind.Memory;
        if (memory)
        {
            EmitPlainAddress(i);
        }

        ZeroExtend(bits, T2, GuestRax);
        var source = ReadOperand(i, 1, T3);
        if (memory)
        {
            _code.Mov(true, T5, T2);
            EmitReleaseFence();
            _code.CompareSwap(Log2(bits / 8), T5, source, AddressRegister);
        }
        else
        {
            ZeroExtend(bits, T5, ReadOperand(i, 0, T5));
        }

        var equal = NewLabel();
        var done = NewLabel();
        _code.Eor(true, T0, T5, T2);
        _code.Cbz(true, T0, equal);
        if (bits < 32)
        {
            _code.Bfi(true, GuestRax, T5, 0, bits);
        }
        else
        {
            _code.Mov(true, GuestRax, T5);
        }

        if (memory)
        {
            _code.Bind(equal);
        }
        else
        {
            _code.B(done);
            _code.Bind(equal);
            WriteOperand(i, 0, source);
            _code.Bind(done);
        }

        AddSubCore(true, bits, T4, T2, T5, live);
    }

    private void ZeroExtend(int bits, int rd, int rn)
    {
        if (bits < 32)
        {
            _code.Ubfx(false, rd, rn, 0, bits);
        }
        else
        {
            _code.Mov(bits == 64, rd, rn);
        }
    }

    /// <summary>cmpxchg8b and cmpxchg16b: rdx:rax against memory, rcx:rbx to store. Only ZF changes.</summary>
    private void EmitCompareExchangePair(in Instruction i, RflagsBits live)
    {
        var is64 = i.Mnemonic == Mnemonic.Cmpxchg16b;
        EmitPlainAddress(i);
        _code.Mov(is64, T0, GuestRax);
        _code.Mov(is64, T1, GuestRdx);
        _code.Mov(is64, T3, GuestRbx);
        _code.Mov(is64, T4, GuestRcx);
        EmitReleaseFence();
        _code.CompareSwapPair(is64, T0, T3, AddressRegister);
        var equal = NewLabel();
        _code.Eor(is64, T5, T0, GuestRax);
        _code.Eor(is64, T2, T1, GuestRdx);
        _code.Orr(true, T5, T5, T2);
        _code.Cbz(true, T5, equal);
        _code.Mov(true, GuestRax, T0);
        _code.Mov(true, GuestRdx, T1);
        _code.Bind(equal);
        if ((live & RflagsBits.ZF) != 0)
        {
            // Bit 6 of the count of leading zeros is set for zero alone.
            _code.Clz(true, T5, T5);
            _code.BitToZero(T5, 6);
        }
    }
}
