// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>Integer instructions of the later extensions: ADX, pdep and pext, crc32, cache control and the like.</summary>
internal sealed partial class RegionTranslator
{
    private const int CacheLineBytes = 64;

    /// <summary>Those without operands, or with ones that are nothing like the others'.</summary>
    private bool? EmitUnusual(in Instruction i)
    {
        switch (i.Mnemonic)
        {
            case Mnemonic.Clzero:
                if (i.SegmentPrefix is Register.FS or Register.GS)
                {
                    return false;
                }

                _code.Mov(i.Code == Code.Clzeroq, AddressRegister, GuestRax);
                _code.LsrImmediate(true, AddressRegister, AddressRegister, 6);
                _code.LslImmediate(true, AddressRegister, AddressRegister, 6);
                LookUp(AddressRegister);
                _code.ZeroVector(V0);
                StoreBarrier();
                for (var offset = 0; offset < CacheLineBytes; offset += 32)
                {
                    _code.LoadStoreVectorPair(false, V0, V0, AddressRegister, offset);
                }

                return true;
            case Mnemonic.Monitorx:
                if (i.SegmentPrefix is Register.FS or Register.GS)
                {
                    return false;
                }

                // Nothing watches the address, because mwaitx may end for any reason, but reading it can fault.
                _code.Mov(i.Code == Code.Monitorxq, AddressRegister, GuestRax);
                LookUp(AddressRegister);
                Load(0, Zr, AddressRegister, 0);
                return true;
            case Mnemonic.Mwaitx:
                EmitYield();
                return true;
            case Mnemonic.Xlatb:
                _code.Ubfx(true, T2, GuestRax, 0, 8);
                _code.Add(i.MemoryBase == Register.RBX, AddressRegister, T2, GuestRbx);
                AddSegmentBase(i);
                LookUp(AddressRegister);
                Load(0, T2, AddressRegister, 0);
                _code.Bfi(true, GuestRax, T2, 0, 8);
                return true;
            case Mnemonic.Rdfsbase or Mnemonic.Rdgsbase:
                _code.LoadStore(true, i.Op0Register.IsGPR64() ? 3 : 2, GuestIndex(i.Op0Register), StateRegister,
                    i.Mnemonic == Mnemonic.Rdfsbase ? GuestState.FsBaseOffset : GuestState.GsBaseOffset);
                return true;
            case Mnemonic.Wrfsbase or Mnemonic.Wrgsbase:
                _code.Mov(i.Op0Register.IsGPR64(), T2, GuestIndex(i.Op0Register));
                _code.LoadStore(false, 3, T2, StateRegister,
                    i.Mnemonic == Mnemonic.Wrfsbase ? GuestState.FsBaseOffset : GuestState.GsBaseOffset);
                return true;
            case Mnemonic.Clflush or Mnemonic.Clflushopt or Mnemonic.Clwb:
            {
                // The host keeps its caches coherent, with the GPU too, so only the fault and the order are left.
                var (register, offset) = EmitAddress(i, 0, true);
                Load(0, Zr, register, offset);
                if (i.Mnemonic == Mnemonic.Clflush)
                {
                    _code.DmbIsh();
                }

                return true;
            }

            case Mnemonic.Maskmovdqu or Mnemonic.Vmaskmovdqu:
                return EmitMaskedBytes(i);
            case Mnemonic.Vgatherdps or Mnemonic.Vgatherdpd or Mnemonic.Vgatherqps or Mnemonic.Vgatherqpd or Mnemonic.Vpgatherdd or
                Mnemonic.Vpgatherdq or Mnemonic.Vpgatherqd or Mnemonic.Vpgatherqq:
                return EmitGather(i);
            default:
                return null;
        }
    }

    private void EmitYield() => _code.Word(0xD503_203F);

    /// <summary>Adds the base of a segment prefix to a finished address.</summary>
    private void AddSegmentBase(in Instruction i)
    {
        if (i.SegmentPrefix is Register.FS or Register.GS)
        {
            _code.LoadStore(true, 3, T6, StateRegister, i.SegmentPrefix == Register.FS ? GuestState.FsBaseOffset : GuestState.GsBaseOffset);
            _code.Add(true, AddressRegister, AddressRegister, T6);
        }
    }

    /// <summary>adcx and adox: an addition whose carry comes from CF or OF, goes back there and leaves the rest alone.</summary>
    private void EmitSeparateCarry(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var target = GuestIndex(i.Op0Register);
        var overflow = i.Mnemonic == Mnemonic.Adox;
        ZeroExtend(bits, T3, ReadOperand(i, 1, T3));
        ZeroExtend(bits, T2, target);
        _code.Cset(T5, overflow ? Cond.Vs : Cond.Cc);
        _code.Add(true, T4, T2, T3);
        _code.Add(true, T4, T4, T5);
        if ((live & (overflow ? RflagsBits.OF : RflagsBits.CF)) != 0)
        {
            var bit = 32;
            if (bits == 64)
            {
                // A carry leaves bit 63 if both have it, or if one has it and the sum has lost it.
                _code.Orr(true, T1, T2, T3);
                _code.Bic(true, T1, T1, T4);
                _code.And(true, T0, T2, T3);
                _code.Orr(true, T1, T1, T0);
                bit = 63;
            }
            else
            {
                _code.Mov(true, T1, T4);
            }

            if (overflow)
            {
                _code.BitToOverflow(T1, bit);
            }
            else
            {
                _code.Mvn(true, T1, T1);
                _code.BitToCarry(T1, bit);
            }
        }

        _code.Mov(bits == 64, target, T4);
    }

    /// <summary>pdep: hands the low bits of operand 1 to the places of the bits set in operand 2, one by one.</summary>
    private void EmitDeposit(in Instruction i)
    {
        var bits = OperandBits(i, 0);
        var next = NewLabel();
        var done = NewLabel();
        ZeroExtend(bits, T3, ReadOperand(i, 2, T3));
        _code.Mov(true, T2, GuestIndex(i.Op1Register));
        _code.Mov(true, T4, Zr);
        _code.Bind(next);
        _code.Cbz(true, T3, done);
        _code.Sub(true, T5, Zr, T3);
        _code.And(true, T5, T5, T3);
        _code.Eor(true, T3, T3, T5);
        _code.Sbfx(true, T1, T2, 0, 1);
        _code.And(true, T1, T1, T5);
        _code.Orr(true, T4, T4, T1);
        _code.LsrImmediate(true, T2, T2, 1);
        _code.B(next);
        _code.Bind(done);
        _code.Mov(true, GuestIndex(i.Op0Register), T4);
    }

    /// <summary>pext: collects the bits of operand 1 at the places set in operand 2, from the highest down.</summary>
    private void EmitExtractBits(in Instruction i)
    {
        var bits = OperandBits(i, 0);
        var next = NewLabel();
        var done = NewLabel();
        ZeroExtend(bits, T3, ReadOperand(i, 2, T3));
        _code.Mov(true, T2, GuestIndex(i.Op1Register));
        _code.Mov(true, T4, Zr);
        _code.Bind(next);
        _code.Cbz(true, T3, done);
        _code.Clz(true, T5, T3);
        _code.ShiftVariable(true, Shift.Lsl, T3, T3, T5);
        _code.ShiftVariable(true, Shift.Lsl, T2, T2, T5);
        _code.Extr(true, T4, T4, T2, 63);
        _code.LslImmediate(true, T3, T3, 1);
        _code.LslImmediate(true, T2, T2, 1);
        _code.B(next);
        _code.Bind(done);
        _code.Mov(true, GuestIndex(i.Op0Register), T4);
    }

    /// <summary>
    /// shld and shrd on 16 bits. The count goes up to 31; past 16 the manuals leave the result open, and CPUs take
    /// the bits of the target once more.
    /// </summary>
    private void EmitSmallDoubleShift(in Instruction i, RflagsBits live)
    {
        var left = i.Mnemonic == Mnemonic.Shld;
        var unchanged = NewLabel();
        ZeroExtend(16, T2, ReadOperand(i, 0, T2));
        if (CountIsRegister(i, 2))
        {
            _code.Ubfx(false, T6, GuestRcx, 0, 5);
            _code.Cbz(false, T6, unchanged);
        }
        else
        {
            var count = i.Immediate8 & 31;
            if (count == 0)
            {
                return;
            }

            _code.MovImmediate(T6, (uint)count);
        }

        // Target, filler, target.
        _code.Mov(true, T3, T2);
        _code.Bfi(true, T3, GuestIndex(i.Op1Register), 16, 16);
        _code.Bfi(true, T3, T2, 32, 16);
        _code.ShiftVariable(true, left ? Shift.Lsl : Shift.Lsr, T4, T3, T6);
        _code.Ubfx(true, T4, T4, left ? 32 : 0, 16);
        if ((live & HostFlags) != 0)
        {
            SetSignAndZero(16, T4);
            if (left)
            {
                _code.MovImmediate(T5, 48);
                _code.Sub(false, T5, T5, T6);
            }
            else
            {
                _code.AddSubImmediate(false, true, T5, T6, 1);
            }

            _code.ShiftVariable(true, Shift.Lsr, T1, T3, T5);
            _code.Mvn(true, T1, T1);
            _code.BitToCarry(T1, 0);
            _code.Eor(true, T1, T2, T4);
            _code.BitToOverflow(T1, 15);
        }

        SetParity(T4, live);
        WriteOperand(i, 0, T4, true);
        _code.Bind(unchanged);
    }

    /// <summary>pop of 8 or 2 bytes. An address that uses rsp means the one after the pop.</summary>
    private void EmitPop(in Instruction i)
    {
        var log2 = Log2(OperandBits(i, 0) / 8);
        Load(log2, T2, GuestRsp, 0);
        if (i.Op0Kind == OpKind.Memory)
        {
            var moved = i;
            if (i.MemoryBase is Register.RSP or Register.ESP)
            {
                moved.MemoryDisplacement64 += 1ul << log2;
            }

            var (register, offset) = EmitAddress(moved, log2, true);
            Store(log2, T2, register, offset);
            _code.AddSubImmediate(true, false, GuestRsp, GuestRsp, 1ul << log2);
            return;
        }

        _code.AddSubImmediate(true, false, GuestRsp, GuestRsp, 1ul << log2);
        WriteOperand(i, 0, T2);
    }
}
