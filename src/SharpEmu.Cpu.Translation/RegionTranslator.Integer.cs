// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>The integer instructions.</summary>
internal sealed partial class RegionTranslator
{
    internal const int StateRegister = 28;
    internal const int ParityRegister = 26;
    internal const int AuxiliaryRegister = 27;
    private const int GuestRax = 0;
    private const int GuestRcx = 1;
    private const int GuestRdx = 2;
    private const int GuestRbx = 3;
    private const int GuestRsp = 4;
    private const int GuestRbp = 5;
    private const int Zr = Arm64Emitter.Zr;
    private const int T0 = 16;
    private const int T1 = 17;
    private const int T2 = 19;
    private const int T3 = 20;
    private const int T4 = 21;
    private const int T5 = 22;
    private const int AddressRegister = 23;
    private const int T6 = 24;

    /// <summary>Points at the newest entry of the return stack, see <see cref="ReturnStack"/>.</summary>
    internal const int ReturnStackRegister = 25;
    private const int VectorScratch = 16;

    /// <summary>Emits one instruction, or returns false before emitting anything.</summary>
    private bool TryEmit(in Instruction i, RflagsBits live)
    {
        if (!ExistsOnTheConsole(i.Code))
        {
            return false;
        }

        live &= i.RflagsModified;
        if (i.HasLockPrefix && i.Mnemonic is not (Mnemonic.Xchg or Mnemonic.Xadd or Mnemonic.Cmpxchg or Mnemonic.Cmpxchg8b or
                Mnemonic.Cmpxchg16b))
        {
            return EmitLocked(i, live);
        }

        if (i.IsStringInstruction)
        {
            return EmitString(i, live);
        }

        return (live & Tracked) != 0 && ChangesMemoryAndFlags(i) ? EmitChangeOfMemory(i, live) : TryEmitInteger(i, live);
    }

    /// <summary>These set their flags before they store. The bit tests store first, and the rest are atomics.</summary>
    private static bool ChangesMemoryAndFlags(in Instruction i) => i.OpCount > 0 && i.Op0Kind == OpKind.Memory &&
        i.Mnemonic is Mnemonic.Add or Mnemonic.Sub or Mnemonic.Adc or Mnemonic.Sbb or Mnemonic.And or Mnemonic.Or or
            Mnemonic.Xor or Mnemonic.Inc or Mnemonic.Dec or Mnemonic.Neg or Mnemonic.Shl or Mnemonic.Sal or Mnemonic.Shr or
            Mnemonic.Sar or Mnemonic.Rol or Mnemonic.Ror or Mnemonic.Rcl or Mnemonic.Rcr or Mnemonic.Shld or Mnemonic.Shrd;

    /// <summary>
    /// Emits the instruction twice: first without flags, then only the flags, from the old value that is still in
    /// T2. A store that faults then leaves the flags of the instruction before it, which adc and sbb need when
    /// the guest runs them again.
    /// </summary>
    private bool EmitChangeOfMemory(in Instruction i, RflagsBits live)
    {
        if (!TryEmitInteger(i, 0))
        {
            return false;
        }

        _memoryIsDone = true;
        var done = TryEmitInteger(i, live);
        _memoryIsDone = false;
        return done ? true : throw new InvalidOperationException($"{i} was refused after its store was emitted.");
    }

    /// <summary>
    /// The console's CPU (Zen 2) has neither XOP nor AVX-512, and AES and carry-less multiplication only on
    /// 128 bits. Some of those share a mnemonic with instructions it has: TBM's bextr with BMI's.
    /// </summary>
    private static bool ExistsOnTheConsole(Code code)
    {
        if (code.Encoding() is not (EncodingKind.Legacy or EncodingKind.VEX))
        {
            return false;
        }

        foreach (var feature in code.CpuidFeatures())
        {
            if (feature is CpuidFeature.VAES or CpuidFeature.VPCLMULQDQ)
            {
                return false;
            }
        }

        return true;
    }

    private bool TryEmitInteger(in Instruction i, RflagsBits live)
    {
        switch (i.Mnemonic)
        {
            case Mnemonic.Nop or Mnemonic.Endbr64 or Mnemonic.Prefetcht0 or Mnemonic.Prefetcht1 or
                Mnemonic.Prefetcht2 or Mnemonic.Prefetchnta or Mnemonic.Prefetchw or Mnemonic.Prefetch:
                return true;
            case Mnemonic.Pause:
                EmitPause(i);
                return true;
            case Mnemonic.Lfence:
                _code.DmbIshld();
                return true;
            case Mnemonic.Mfence or Mnemonic.Sfence:
                _code.DmbIsh();
                return true;
            case Mnemonic.Clc or Mnemonic.Stc or Mnemonic.Cmc or Mnemonic.Cld or Mnemonic.Std or Mnemonic.Lahf or
                Mnemonic.Sahf or Mnemonic.Pushfq or Mnemonic.Popfq or Mnemonic.Rcl or Mnemonic.Rcr:
                return EmitFlagMove(i, live);
            case Mnemonic.Extrq or Mnemonic.Insertq:
                return EmitBitField(i);
            case Mnemonic.Enter when i.Code == Code.Enterq_imm16_imm8 && i.Immediate8_2nd == 0:
                Push(GuestRbp);
                _code.Mov(true, GuestRbp, GuestRsp);
                AddConstant(GuestRsp, GuestRsp, -(long)i.Immediate16);
                return true;
        }

        if (EmitUnusual(i) is { } done)
        {
            return done;
        }

        if (!OperandsAreInteger(i))
        {
            return EmitVector(i, live);
        }

        switch (i.Mnemonic)
        {
            case Mnemonic.Mov or Mnemonic.Movnti:
                WriteOperand(i, 0, ReadOperand(i, 1, T2));
                return true;
            case Mnemonic.Movzx:
                WriteOperand(i, 0, ReadOperand(i, 1, T2));
                return true;
            case Mnemonic.Movsx or Mnemonic.Movsxd:
                _code.Sbfx(true, T2, ReadOperand(i, 1, T2), 0, OperandBits(i, 1));
                WriteOperand(i, 0, T2);
                return true;
            case Mnemonic.Movbe:
                EmitMovbe(i);
                return true;
            case Mnemonic.Lea:
                EmitLea(i);
                return true;
            case Mnemonic.Add or Mnemonic.Sub or Mnemonic.Cmp:
                return EmitAddSub(i, live);
            case Mnemonic.Adc or Mnemonic.Sbb:
                return EmitWithCarry(i, live);
            case Mnemonic.And or Mnemonic.Or or Mnemonic.Xor or Mnemonic.Test or Mnemonic.Andn:
                EmitLogic(i, live);
                return true;
            case Mnemonic.Inc or Mnemonic.Dec:
                EmitIncDec(i, live);
                return true;
            case Mnemonic.Neg:
            {
                var bits = OperandBits(i, 0);
                var value = ReadOperand(i, 0, T2);
                AddSubCore(true, bits, T4, Zr, value, live);
                WriteOperand(i, 0, T4, true);
                return true;
            }

            case Mnemonic.Not:
                _code.Mvn(true, T4, ReadOperand(i, 0, T2));
                WriteOperand(i, 0, T4, true);
                return true;
            case Mnemonic.Shl or Mnemonic.Sal or Mnemonic.Shr or Mnemonic.Sar:
                EmitShift(i, live);
                return true;
            case Mnemonic.Rol or Mnemonic.Ror:
                EmitRotate(i, live);
                return true;
            case Mnemonic.Shld or Mnemonic.Shrd:
                return EmitDoubleShift(i, live);
            case Mnemonic.Shlx or Mnemonic.Shrx or Mnemonic.Sarx:
            {
                var is64 = OperandBits(i, 0) == 64;
                var value = ReadOperand(i, 1, T2);
                var kind = i.Mnemonic == Mnemonic.Shlx ? Shift.Lsl : i.Mnemonic == Mnemonic.Shrx ? Shift.Lsr : Shift.Asr;
                _code.ShiftVariable(is64, kind, GuestIndex(i.Op0Register), value, GuestIndex(i.Op2Register));
                return true;
            }

            case Mnemonic.Rorx:
            {
                var bits = OperandBits(i, 0);
                _code.RorImmediate(bits == 64, GuestIndex(i.Op0Register), ReadOperand(i, 1, T2), i.Immediate8 & (bits - 1));
                return true;
            }

            case Mnemonic.Imul when i.OpCount >= 2:
                EmitImul(i, live);
                return true;
            case Mnemonic.Mul or Mnemonic.Imul:
                EmitWideMultiply(i, live);
                return true;
            case Mnemonic.Mulx:
                EmitMulx(i);
                return true;
            case Mnemonic.Adcx or Mnemonic.Adox:
                EmitSeparateCarry(i, live);
                return true;
            case Mnemonic.Pdep:
                EmitDeposit(i);
                return true;
            case Mnemonic.Pext:
                EmitExtractBits(i);
                return true;
            case Mnemonic.Crc32:
                _code.Crc32c(Log2(OperandBits(i, 1) / 8), GuestIndex(i.Op0Register), GuestIndex(i.Op0Register), ReadOperand(i, 1, T3));
                return true;
            case Mnemonic.Div or Mnemonic.Idiv:
                return EmitDivide(i);
            case Mnemonic.Cbw:
                _code.Sbfx(false, T2, GuestRax, 0, 8);
                _code.Bfi(true, GuestRax, T2, 0, 16);
                return true;
            case Mnemonic.Cwde:
                _code.Sbfx(false, GuestRax, GuestRax, 0, 16);
                return true;
            case Mnemonic.Cdqe:
                _code.Sbfx(true, GuestRax, GuestRax, 0, 32);
                return true;
            case Mnemonic.Cwd:
                _code.Sbfx(false, T2, GuestRax, 15, 1);
                _code.Bfi(true, GuestRdx, T2, 0, 16);
                return true;
            case Mnemonic.Cdq:
                _code.AsrImmediate(false, GuestRdx, GuestRax, 31);
                return true;
            case Mnemonic.Cqo:
                _code.AsrImmediate(true, GuestRdx, GuestRax, 63);
                return true;
            case Mnemonic.Bswap when OperandBits(i, 0) >= 32:
            {
                // The 16-bit form is architecturally undefined, so it is refused.
                var is64 = OperandBits(i, 0) == 64;
                _code.Rev(is64, GuestIndex(i.Op0Register), GuestIndex(i.Op0Register));
                return true;
            }

            case Mnemonic.Xchg when i.Op0Kind == OpKind.Register && i.Op1Kind == OpKind.Register:
                _code.Mov(true, T2, ReadOperand(i, 0, T2));
                _code.Mov(true, T3, ReadOperand(i, 1, T3));
                WriteOperand(i, 0, T3);
                WriteOperand(i, 1, T2);
                return true;
            case Mnemonic.Xchg:
                EmitExchange(i);
                return true;
            case Mnemonic.Xadd:
                EmitExchangeAdd(i, live);
                return true;
            case Mnemonic.Cmpxchg:
                EmitCompareExchange(i, live);
                return true;
            case Mnemonic.Cmpxchg8b or Mnemonic.Cmpxchg16b:
                EmitCompareExchangePair(i, live);
                return true;
            case Mnemonic.Push:
                return EmitPush(i);
            case Mnemonic.Pop:
                EmitPop(i);
                return true;
            case Mnemonic.Leave when i.Code == Code.Leaveq:
                Load(3, T2, GuestRbp, 0);
                _code.AddSubImmediate(true, false, GuestRsp, GuestRbp, 8);
                _code.Mov(true, GuestRbp, T2);
                return true;
            case Mnemonic.Bt or Mnemonic.Bts or Mnemonic.Btr or Mnemonic.Btc:
                return EmitBitTest(i, live);
            case Mnemonic.Tzcnt or Mnemonic.Lzcnt or Mnemonic.Popcnt or Mnemonic.Bsf or Mnemonic.Bsr:
                EmitCount(i, live);
                return true;
            case Mnemonic.Blsr or Mnemonic.Blsi or Mnemonic.Blsmsk:
                EmitLowestSet(i, live);
                return true;
            case Mnemonic.Bextr:
                EmitBextr(i);
                return true;
            case Mnemonic.Bzhi:
                EmitBzhi(i, live);
                return true;
        }

        if (i.ConditionCode != ConditionCode.None && i.FlowControl == FlowControl.Next)
        {
            return i.OpCount switch
            {
                1 => EmitSetcc(i),
                2 => EmitCmov(i),
                _ => false,
            };
        }

        return EmitVector(i, live);
    }

    // Operands

    private static bool OperandsAreInteger(in Instruction i)
    {
        for (var n = 0; n < i.OpCount; n++)
        {
            var kind = i.GetOpKind(n);
            if (kind == OpKind.Register)
            {
                var register = i.GetOpRegister(n);
                if (!register.IsGPR8() && !register.IsGPR16() && !register.IsGPR32() && !register.IsGPR64())
                {
                    return false;
                }
            }
            else if (kind is not (OpKind.Memory or OpKind.Immediate8 or OpKind.Immediate16 or OpKind.Immediate32 or
                     OpKind.Immediate64 or OpKind.Immediate8to16 or OpKind.Immediate8to32 or OpKind.Immediate8to64 or
                     OpKind.Immediate32to64))
            {
                return false;
            }
        }

        return true;
    }

    private static int OperandBits(in Instruction i, int operand) => i.GetOpKind(operand) switch
    {
        OpKind.Register => i.GetOpRegister(operand).GetSize() * 8,
        OpKind.Memory => i.MemorySize.GetSize() * 8,
        _ => OperandBits(i, 0),
    };

    private static int GuestIndex(Register register) => register.GetFullRegister() - Register.RAX;

    private static bool IsHighByte(Register register) => register is Register.AH or Register.CH or Register.DH or Register.BH;

    /// <summary>
    /// Returns a host register holding the operand. 8- and 16-bit values arrive zero-extended in
    /// <paramref name="temporary"/>; a 32-bit register operand may have garbage above bit 31.
    /// </summary>
    private int ReadOperand(in Instruction i, int operand, int temporary)
    {
        var kind = i.GetOpKind(operand);
        if (kind == OpKind.Register)
        {
            var register = i.GetOpRegister(operand);
            var index = GuestIndex(register);
            switch (register.GetSize())
            {
                case 1:
                    _code.Ubfx(false, temporary, index, IsHighByte(register) ? 8 : 0, 8);
                    return temporary;
                case 2:
                    _code.Ubfx(false, temporary, index, 0, 16);
                    return temporary;
                default:
                    return index;
            }
        }

        if (kind == OpKind.Memory)
        {
            if (_memoryIsDone)
            {
                return T2;
            }

            var log2 = Log2(i.MemorySize.GetSize());
            var (register, offset) = EmitAddress(i, log2, true);
            Load(log2, temporary, register, offset);
            return temporary;
        }

        _code.MovImmediate(temporary, Immediate(i, operand));
        return temporary;
    }

    private static ulong Immediate(in Instruction i, int operand)
    {
        var bits = OperandBits(i, operand);
        var value = i.GetImmediate(operand);
        return bits == 64 ? value : value & ((1ul << bits) - 1);
    }

    /// <summary>
    /// Writes a result. For memory, <paramref name="sameAddress"/> says the address of an earlier read of
    /// the same operand is still valid, as in a read-modify-write.
    /// </summary>
    private void WriteOperand(in Instruction i, int operand, int source, bool sameAddress = false)
    {
        if (i.GetOpKind(operand) == OpKind.Memory)
        {
            if (_memoryIsDone)
            {
                return;
            }

            var log2 = Log2(i.MemorySize.GetSize());
            var (register, offset) = sameAddress ? _address : EmitAddress(i, log2, true);
            Store(log2, source, register, offset);
            return;
        }

        var target = i.GetOpRegister(operand);
        var index = GuestIndex(target);
        switch (target.GetSize())
        {
            case 1:
                _code.Bfi(true, index, source, IsHighByte(target) ? 8 : 0, 8);
                break;
            case 2:
                _code.Bfi(true, index, source, 0, 16);
                break;
            case 4:
                _code.Mov(false, index, source);
                break;
            default:
                if (index != source)
                {
                    _code.Mov(true, index, source);
                }

                break;
        }
    }

    private static int Log2(int size) => size switch { 1 => 0, 2 => 1, 4 => 2, _ => 3 };

    // Memory

    private (int Register, long Offset) _address;

    /// <param name="i">The instruction.</param>
    /// <param name="log2">The size of the access.</param>
    /// <param name="general">Whether <see cref="Load"/> or <see cref="Store"/> is to make it.</param>
    private (int Register, long Offset) EmitAddress(in Instruction i, int log2, bool general = false)
    {
        _address = AddressOf(i, log2, general && ordering == MemoryOrdering.Barriers);
        if (_looks)
        {
            AddConstantTo(AddressRegister, _address);
            LookUp(AddressRegister);
            _address = (AddressRegister, 0);
        }

        return _address;
    }

    /// <summary>
    /// A base register and an offset one load or store of this size can encode. This is the address as the guest knows
    /// it; an access needs <see cref="EmitAddress"/>.
    /// </summary>
    private (int Register, long Offset) AddressOf(in Instruction i, int log2, bool isNear = false)
    {
        var baseRegister = i.MemoryBase;
        var index = i.MemoryIndex;
        var displacement = (long)i.MemoryDisplacement64;
        var narrow = baseRegister.IsGPR32() || index.IsGPR32() || baseRegister == Register.EIP;
        var segment = i.SegmentPrefix is Register.FS or Register.GS;
        if (baseRegister is Register.RIP or Register.EIP || baseRegister == Register.None && index == Register.None)
        {
            _code.MovImmediate(AddressRegister, narrow ? (uint)displacement : (ulong)displacement);
            displacement = 0;
            baseRegister = Register.None;
        }
        else if (index == Register.None)
        {
            if (!narrow && !segment && Encodes(displacement))
            {
                return (GuestIndex(baseRegister), displacement);
            }

            AddConstant(AddressRegister, GuestIndex(baseRegister), displacement);
            displacement = 0;
        }
        else
        {
            var scale = Log2(i.MemoryIndexScale);
            if (baseRegister == Register.None)
            {
                _code.LslImmediate(true, AddressRegister, GuestIndex(index), scale);
            }
            else
            {
                _code.Add(true, AddressRegister, GuestIndex(baseRegister), GuestIndex(index), Shift.Lsl, scale);
            }

            if (narrow || segment || !Encodes(displacement))
            {
                AddConstant(AddressRegister, AddressRegister, displacement);
                displacement = 0;
            }
        }

        if (narrow)
        {
            _code.Mov(false, AddressRegister, AddressRegister);
        }

        if (segment)
        {
            _code.LoadStore(true, 3, T6, StateRegister,
                i.SegmentPrefix == Register.FS ? GuestState.FsBaseOffset : GuestState.GsBaseOffset);
            _code.Add(true, AddressRegister, AddressRegister, T6);
        }

        return (AddressRegister, displacement);

        bool Encodes(long offset) => log2 == Log2Pair
            ? Arm64Emitter.IsVectorPairOffset(offset)
            : !isNear && Arm64Emitter.IsScaledOffset(offset, log2) || Arm64Emitter.IsUnscaledOffset(offset);
    }

    private void AddConstant(int rd, int rn, long value)
    {
        var magnitude = value < 0 ? 0ul - (ulong)value : (ulong)value;
        if (Arm64Emitter.IsAddImmediate(magnitude))
        {
            _code.AddSubImmediate(true, value < 0, rd, rn, magnitude);
            return;
        }

        _code.MovImmediate(T6, (ulong)value);
        _code.Add(true, rd, rn, T6);
    }

    /// <summary>
    /// Whether this instruction's accesses by general registers are the kind that comes before all later ones, for a
    /// load, or after all earlier ones, for a store. That is the x86 order. They cost much less than barriers but fault
    /// where they cross a 16-byte boundary, and take only small offsets.
    /// </summary>
    private bool OrdersItself => ordering == MemoryOrdering.Barriers && !_splits;

    /// <summary>Set while an instruction is emitted that made an access across a 16-byte boundary.</summary>
    private bool _splits;

    private static bool Crosses(ulong address, int size) => (address & 15) + (ulong)size > 16;

    private void Load(int log2, int rt, int rn, long offset)
    {
        if (OrdersItself)
        {
            _code.LoadAcquire(log2, rt, rn, offset);
            return;
        }

        var parts = log2 == 3 && ordering == MemoryOrdering.Barriers;
        if (parts)
        {
            AddConstant(LinkRegister, rn, offset);
        }

        _code.LoadStore(true, log2, rt, rn, offset);
        if (parts)
        {
            // See LoadMemory: the parts order the whole.
            ByAlignment(true, () => _code.LoadAcquire(3, LinkRegister, LinkRegister, 0), () =>
            {
                _code.LoadAcquire(2, Zr, LinkRegister, 0);
                _code.LoadAcquire(2, LinkRegister, LinkRegister, 4);
            }, LoadBarrier);
        }
        else
        {
            LoadBarrier();
        }
    }

    /// <summary>
    /// For an instruction that has made an access of 8 bytes across a 16-byte boundary, which one with an order of its
    /// own cannot. It looks at the address each time, in x30: one of the first two does if that is a multiple of 8 or of 4,
    /// as almost all are. A barrier can take 30 times as long.
    /// </summary>
    /// <param name="isAlone">
    /// Whether the 8 bytes at this address are all there is. They then cross nothing in the first half of 16 bytes,
    /// whatever the address, and must be accessed at once there, as on x86.
    /// </param>
    /// <param name="whole">Accesses 8 bytes at a time.</param>
    /// <param name="halves">Accesses 4 bytes at a time.</param>
    /// <param name="otherwise">Uses a barrier.</param>
    private void ByAlignment(bool isAlone, Action whole, Action halves, Action otherwise)
    {
        var not8 = NewLabel();
        var not4 = NewLabel();
        var fits = NewLabel();
        var done = NewLabel();
        if (isAlone)
        {
            _code.Tbz(LinkRegister, 3, fits);
        }

        _code.Tbnz(LinkRegister, 0, not4);
        _code.Tbnz(LinkRegister, 1, not4);
        _code.Tbnz(LinkRegister, 2, not8);
        _code.Bind(fits);
        whole();
        _code.B(done);
        _code.Bind(not8);
        halves();
        _code.B(done);
        _code.Bind(not4);
        otherwise();
        _code.Bind(done);
    }

    private void Store(int log2, int rt, int rn, long offset)
    {
        if (OrdersItself)
        {
            _code.StoreRelease(log2, rt, rn, offset);
            return;
        }

        if (log2 == 3 && ordering == MemoryOrdering.Barriers && Arm64Emitter.IsUnscaledOffset(offset) && Arm64Emitter.IsUnscaledOffset(offset + 4))
        {
            AddConstant(LinkRegister, rn, offset);
            ByAlignment(true, () => _code.StoreRelease(3, rt, rn, offset), () =>
            {
                _code.StoreRelease(2, rt, rn, offset);
                _code.LsrImmediate(true, LinkRegister, rt, 32);
                _code.StoreRelease(2, LinkRegister, rn, offset + 4);
            }, WithBarrier);
            return;
        }

        WithBarrier();

        void WithBarrier()
        {
            StoreBarrier();
            _code.LoadStore(false, log2, rt, rn, offset);
        }
    }

    /// <summary>The stack pointer moves only once the store has succeeded.</summary>
    private void Push(int register, int log2 = 3)
    {
        if (OrdersItself)
        {
            _code.StoreRelease(log2, register, GuestRsp, -(1 << log2));
            _code.AddSubImmediate(true, true, GuestRsp, GuestRsp, 1ul << log2);
            return;
        }

        StoreBarrier();
        _code.StorePreIndex(log2, register, GuestRsp, -(1 << log2));
    }

    private void PushConstant(ulong value, int log2 = 3)
    {
        _code.MovImmediate(T2, value);
        Push(T2, log2);
    }

    private bool EmitPush(in Instruction i)
    {
        var log2 = Log2(-i.StackPointerIncrement);
        if (i.Op0Kind is OpKind.Register or OpKind.Memory)
        {
            // Copied first: "push rsp" stores the old value, and ARM64 forbids storing a written-back base.
            _code.Mov(true, T2, ReadOperand(i, 0, T2));
            Push(T2, log2);
        }
        else
        {
            PushConstant(i.GetImmediate(0), log2);
        }

        return true;
    }

    private void EmitMovbe(in Instruction i)
    {
        var bits = OperandBits(i, 0);
        var source = ReadOperand(i, 1, T2);
        _code.Rev(bits == 64, T2, source);
        if (bits == 16)
        {
            _code.LsrImmediate(false, T2, T2, 16);
        }

        WriteOperand(i, 0, T2);
    }

    private void EmitLea(in Instruction i)
    {
        // The segment base is not part of an effective address.
        var plain = i;
        plain.SegmentPrefix = Register.None;
        var (register, offset) = AddressOf(plain, 0);
        AddConstant(T2, register, offset);
        WriteOperand(i, 0, T2);
    }

    // Arithmetic

    private bool EmitAddSub(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var subtract = i.Mnemonic != Mnemonic.Add;
        var left = ReadOperand(i, 0, T2);
        var compare = i.Mnemonic == Mnemonic.Cmp;
        var direct = bits >= 32 && i.Op0Kind == OpKind.Register;
        var result = direct && !compare ? left : T4;
        if (bits >= 32 && (live & RflagsBits.AF) == 0 && i.Op1Kind != OpKind.Register && i.Op1Kind != OpKind.Memory)
        {
            var value = Immediate(i, 1);
            var signed = bits == 64 ? (long)value : (int)value;
            var negative = signed < 0;
            var magnitude = negative ? (ulong)-signed : (ulong)signed;
            if (Arm64Emitter.IsAddImmediate(magnitude))
            {
                // x + (-n) and x - n agree in result and in every flag, for n other than zero.
                var flags = (live & HostFlags) != 0;
                _code.AddSubImmediate(bits == 64, subtract != negative, result, left, magnitude, flags);
                FinishAddSub(subtract, result, live);
                if (!direct && !compare)
                {
                    WriteOperand(i, 0, result, true);
                }

                return true;
            }
        }

        var right = ReadSecond(i, T3);
        AddSubCore(subtract, bits, result, left, right, live);
        if (!compare && !direct)
        {
            WriteOperand(i, 0, result, true);
        }

        return true;
    }

    /// <summary>Reads operand 1 without losing the address of a memory operand 0.</summary>
    private int ReadSecond(in Instruction i, int temporary)
    {
        var address = _address;
        var register = ReadOperand(i, 1, temporary);
        if (i.Op1Kind != OpKind.Memory)
        {
            _address = address;
        }

        return register;
    }

    private void AddSubCore(bool subtract, int bits, int result, int left, int right, RflagsBits live)
    {
        var auxiliary = (live & RflagsBits.AF) != 0;
        if (auxiliary)
        {
            _code.Eor(true, AuxiliaryRegister, left, right);
        }

        var flags = (live & HostFlags) != 0;
        if (bits >= 32)
        {
            if (subtract)
            {
                _code.Sub(bits == 64, result, left, right, flags: flags);
            }
            else
            {
                _code.Add(bits == 64, result, left, right, flags: flags);
            }
        }
        else if (!flags)
        {
            if (subtract)
            {
                _code.Sub(false, result, left, right);
            }
            else
            {
                _code.Add(false, result, left, right);
            }
        }
        else
        {
            // At the top of the register, the narrow sum's carry, sign and overflow are the register's own.
            var shift = 32 - bits;
            _code.LslImmediate(false, T0, left == Zr ? Zr : left, shift);
            if (subtract)
            {
                _code.Sub(false, result, T0, right, Shift.Lsl, shift, true);
            }
            else
            {
                _code.Add(false, result, T0, right, Shift.Lsl, shift, true);
            }

            _code.LsrImmediate(false, result, result, shift);
        }

        FinishAddSub(subtract, result, live);
        if (auxiliary)
        {
            _code.Eor(true, AuxiliaryRegister, AuxiliaryRegister, result);
        }
    }

    private void FinishAddSub(bool subtract, int result, RflagsBits live)
    {
        if (!subtract && (live & RflagsBits.CF) != 0)
        {
            _code.Cfinv();
        }

        SetParity(result, live);
    }

    private void SetParity(int result, RflagsBits live)
    {
        if ((live & RflagsBits.PF) != 0)
        {
            _code.Mov(false, ParityRegister, result);
        }
    }

    private bool EmitWithCarry(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var left = ReadOperand(i, 0, T2);
        var right = ReadSecond(i, T3);
        if ((live & RflagsBits.AF) != 0)
        {
            _code.Eor(true, AuxiliaryRegister, left, right);
        }

        if (bits < 32)
        {
            NarrowWithCarry(i.Mnemonic == Mnemonic.Sbb, bits, left, right, live);
        }
        else if (i.Mnemonic == Mnemonic.Sbb)
        {
            if ((live & HostFlags) != 0)
            {
                _code.Sbcs(bits == 64, T4, left, right);
            }
            else
            {
                _code.Sbc(bits == 64, T4, left, right);
            }
        }
        else
        {
            _code.Cfinv();
            if ((live & HostFlags) != 0)
            {
                _code.Adcs(bits == 64, T4, left, right);
            }
            else
            {
                _code.Adc(bits == 64, T4, left, right);
            }

            _code.Cfinv();
        }

        SetParity(T4, live);
        if ((live & RflagsBits.AF) != 0)
        {
            _code.Eor(true, AuxiliaryRegister, AuxiliaryRegister, T4);
        }

        WriteOperand(i, 0, T4, true);
        return true;
    }

    /// <summary>T4 = left +- right +- carry for zero-extended 8- and 16-bit values, with host flags.</summary>
    private void NarrowWithCarry(bool subtract, int bits, int left, int right, RflagsBits live)
    {
        // The host carry is the inverted CF.
        _code.Cset(T5, Cond.Cc);
        if (subtract)
        {
            _code.Sub(false, T4, left, right);
            _code.Sub(false, T4, T4, T5);
        }
        else
        {
            _code.Add(false, T4, left, right);
            _code.Add(false, T4, T4, T5);
        }

        if ((live & HostFlags) == 0)
        {
            return;
        }

        SetSignAndZero(bits, T4);
        _code.Mvn(false, T1, T4);
        _code.BitToCarry(T1, bits);

        // Overflow: the operands agree in sign (differ, for a subtraction) and the result does not.
        _code.Eor(false, T1, left, T4);
        _code.Eor(false, T5, subtract ? left : right, subtract ? right : T4);
        _code.And(false, T1, T1, T5);
        _code.BitToOverflow(T1, bits - 1);
    }

    private void EmitLogic(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var is64 = bits == 64;
        var first = i.Mnemonic == Mnemonic.Andn ? 1 : 0;
        var left = ReadOperand(i, first, T2);
        int right;
        if (i.Mnemonic == Mnemonic.Andn)
        {
            right = ReadOperand(i, 2, T3);
            _code.Bic(is64, T4, right, left);
        }
        else
        {
            right = ReadSecond(i, T3);
            switch (i.Mnemonic)
            {
                case Mnemonic.Or:
                    _code.Orr(is64, T4, left, right);
                    break;
                case Mnemonic.Xor:
                    _code.Eor(is64, T4, left, right);
                    break;
                default:
                    _code.And(is64, T4, left, right);
                    break;
            }
        }

        SetLogicFlags(bits, T4, live);
        if (i.Mnemonic != Mnemonic.Test)
        {
            WriteOperand(i, 0, T4, i.Mnemonic != Mnemonic.Andn);
        }
    }

    /// <summary>SF, ZF and PF from a zero-extended result, CF and OF clear.</summary>
    private void SetLogicFlags(int bits, int result, RflagsBits live)
    {
        if ((live & HostFlags) != 0)
        {
            SetSignAndZero(bits, result);
            if ((live & RflagsBits.CF) != 0)
            {
                _code.Cfinv();
            }
        }

        SetParity(result, live);
    }

    /// <summary>Sets N and Z from the result and clears C and V.</summary>
    private void SetSignAndZero(int bits, int result)
    {
        if (bits >= 32)
        {
            _code.Ands(bits == 64, Zr, result, result);
            return;
        }

        _code.LslImmediate(false, T0, result, 32 - bits);
        _code.Ands(false, Zr, T0, T0);
    }

    private void EmitIncDec(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var value = ReadOperand(i, 0, T2);
        _code.MovImmediate(T3, 1);
        var host = (live & HostFlags) != 0;
        if (host)
        {
            // CF is not touched by inc and dec.
            _code.Cset(T5, Cond.Cs);
        }

        AddSubCore(i.Mnemonic == Mnemonic.Dec, bits, T4, value, T3, live & ~RflagsBits.CF);
        if (host)
        {
            _code.BitToCarry(T5, 0);
        }

        WriteOperand(i, 0, T4, true);
    }

    // Shifts

    private static bool CountIsRegister(in Instruction i, int operand) => i.GetOpKind(operand) == OpKind.Register;

    private void EmitShift(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var is64 = bits == 64;
        var kind = i.Mnemonic == Mnemonic.Shr ? Shift.Lsr : i.Mnemonic == Mnemonic.Sar ? Shift.Asr : Shift.Lsl;
        var source = ReadOperand(i, 0, T2);
        if (bits == 32)
        {
            _code.Mov(false, T2, source);
            source = T2;
        }

        if (kind == Shift.Asr && !is64)
        {
            _code.Sbfx(true, T2, source, 0, bits);
            source = T2;
        }

        // Everything below 64 bits works on 64-bit registers, so the bit shifted out stays visible.
        var skip = NewLabel();
        if (CountIsRegister(i, 1))
        {
            if (bits == 32 && i.Op0Kind == OpKind.Register)
            {
                _code.Mov(false, GuestIndex(i.Op0Register), GuestIndex(i.Op0Register));
            }

            _code.Ubfx(false, T6, GuestRcx, 0, is64 ? 6 : 5);
            _code.Cbz(false, T6, skip);
            _code.ShiftVariable(true, kind, T4, source, T6);
            if ((live & (RflagsBits.CF | RflagsBits.OF)) != 0)
            {
                if (kind != Shift.Lsl)
                {
                    _code.AddSubImmediate(false, true, T1, T6, 1);
                    _code.ShiftVariable(true, Shift.Lsr, T5, source, T1);
                }
                else if (is64)
                {
                    _code.Sub(false, T1, Zr, T6);
                    _code.ShiftVariable(true, Shift.Lsr, T5, source, T1);
                }
                else
                {
                    _code.LsrImmediate(true, T5, T4, bits);
                }
            }

            FinishShift(i, kind, bits, source, live);
            _code.Bind(skip);
            return;
        }

        var count = i.GetOpKind(1) == OpKind.Immediate8 ? i.Immediate8 & (is64 ? 63 : 31) : 1;
        if (count == 0)
        {
            if (i.Op0Kind == OpKind.Register)
            {
                WriteOperand(i, 0, source);
            }

            return;
        }

        switch (kind)
        {
            case Shift.Lsl:
                _code.LslImmediate(true, T4, source, count);
                _code.LsrImmediate(true, T5, is64 ? source : T4, is64 ? 64 - count : bits);
                break;
            case Shift.Lsr:
                _code.LsrImmediate(true, T4, source, count);
                _code.LsrImmediate(true, T5, source, count - 1);
                break;
            default:
                _code.AsrImmediate(true, T4, source, count);
                _code.LsrImmediate(true, T5, source, count - 1);
                break;
        }

        FinishShift(i, kind, bits, source, live);
    }

    /// <summary>T4 holds the shifted value, bit 0 of T5 the last bit shifted out.</summary>
    private void FinishShift(in Instruction i, Shift kind, int bits, int source, RflagsBits live)
    {
        if (bits < 64)
        {
            _code.Ubfx(true, T4, T4, 0, bits);
        }

        if ((live & HostFlags) != 0)
        {
            SetSignAndZero(bits, T4);
            if ((live & RflagsBits.CF) != 0)
            {
                _code.FlipBit0(T1, T5);
                _code.BitToCarry(T1, 0);
            }

            // OF is defined for a count of one only; the same formula is harmless for the others.
            if ((live & RflagsBits.OF) != 0 && kind == Shift.Lsl)
            {
                _code.Eor(true, T1, T5, T4, Shift.Lsr, bits - 1);
                _code.BitToOverflow(T1, 0);
            }
            else if ((live & RflagsBits.OF) != 0 && kind == Shift.Lsr)
            {
                _code.BitToOverflow(source, bits - 1);
            }
        }

        SetParity(T4, live);
        WriteOperand(i, 0, T4, true);
    }

    private void EmitRotate(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var is64 = bits == 64;
        var left = i.Mnemonic == Mnemonic.Rol;
        var source = ReadOperand(i, 0, T2);
        if (bits < 32)
        {
            // A narrow rotate is a 32-bit rotate of the value repeated across the register.
            if (bits == 8)
            {
                _code.Orr(false, T2, source, source, Shift.Lsl, 8);
                source = T2;
            }

            _code.Orr(false, T2, source, source, Shift.Lsl, 16);
            source = T2;
        }

        var skip = NewLabel();
        if (CountIsRegister(i, 1))
        {
            if (bits == 32 && i.Op0Kind == OpKind.Register)
            {
                _code.Mov(false, GuestIndex(i.Op0Register), GuestIndex(i.Op0Register));
            }

            _code.Ubfx(false, T6, GuestRcx, 0, is64 ? 6 : 5);
            _code.Cbz(false, T6, skip);
            if (left)
            {
                _code.Sub(false, T6, Zr, T6);
            }

            _code.ShiftVariable(is64, Shift.Ror, T4, source, T6);
        }
        else
        {
            var last = is64 ? 63 : 31;
            var count = i.GetOpKind(1) == OpKind.Immediate8 ? i.Immediate8 & last : 1;
            if (count == 0)
            {
                if (bits < 32)
                {
                    _code.Ubfx(false, T2, source, 0, bits);
                }

                if (i.Op0Kind == OpKind.Register)
                {
                    WriteOperand(i, 0, source);
                }

                return;
            }

            _code.RorImmediate(is64, T4, source, left ? -count & last : count);
        }

        if (bits < 32)
        {
            _code.Ubfx(false, T4, T4, 0, bits);
        }

        if ((live & RflagsBits.CF) != 0)
        {
            _code.Mvn(true, T1, T4);
            _code.BitToCarry(T1, left ? 0 : bits - 1);
        }

        if ((live & RflagsBits.OF) != 0)
        {
            // Rol: the new top bit against CF. Ror: the new top two bits against each other.
            _code.LsrImmediate(true, T1, T4, bits - 1);
            _code.Eor(true, T1, T1, T4, Shift.Lsr, left ? 0 : bits - 2);
            _code.BitToOverflow(T1, 0);
        }

        WriteOperand(i, 0, T4, true);
        _code.Bind(skip);
    }

    private bool EmitDoubleShift(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        if (bits == 16)
        {
            EmitSmallDoubleShift(i, live);
            return true;
        }

        var is64 = bits == 64;
        if (CountIsRegister(i, 2))
        {
            EmitDoubleShiftByRegister(i, live);
            return true;
        }

        var count = i.Immediate8 & (bits - 1);
        var target = ReadOperand(i, 0, T2);
        var filler = GuestIndex(i.Op1Register);
        if (count == 0)
        {
            if (i.Op0Kind == OpKind.Register)
            {
                WriteOperand(i, 0, target);
            }

            return true;
        }

        var left = i.Mnemonic == Mnemonic.Shld;
        var lsb = left ? bits - count : count;
        _code.Extr(is64, T4, left ? target : filler, left ? filler : target, lsb);
        if ((live & HostFlags) != 0)
        {
            SetSignAndZero(bits, T4);
            _code.Mvn(true, T1, target);
            _code.BitToCarry(T1, left ? bits - count : count - 1);
            _code.Eor(true, T1, target, T4);
            _code.BitToOverflow(T1, bits - 1);
        }

        SetParity(T4, live);
        WriteOperand(i, 0, T4, true);
        return true;
    }

    // Multiplication and division

    private void EmitDoubleShiftByRegister(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var is64 = bits == 64;
        var left = i.Mnemonic == Mnemonic.Shld;
        ZeroExtend(bits, T2, ReadOperand(i, 0, T2));
        var filler = GuestIndex(i.Op1Register);
        var unchanged = NewLabel();
        _code.Ubfx(false, T6, GuestRcx, 0, is64 ? 6 : 5);
        _code.Mov(true, T4, T2);
        _code.Cbz(false, T6, unchanged);

        // Host shifts take the count modulo the width, so minus the count is the rest of the width.
        _code.Sub(false, T5, Zr, T6);
        _code.ShiftVariable(is64, left ? Shift.Lsl : Shift.Lsr, T4, T2, T6);
        _code.ShiftVariable(is64, left ? Shift.Lsr : Shift.Lsl, T3, filler, T5);
        _code.Orr(is64, T4, T4, T3);
        if ((live & HostFlags) != 0)
        {
            SetSignAndZero(bits, T4);
            if (!left)
            {
                _code.AddSubImmediate(false, true, T5, T6, 1);
            }

            _code.ShiftVariable(is64, Shift.Lsr, T1, T2, T5);
            _code.Mvn(true, T1, T1);
            _code.BitToCarry(T1, 0);
            _code.Eor(true, T1, T2, T4);
            _code.BitToOverflow(T1, bits - 1);
        }

        SetParity(T4, live);
        if (i.Op0Kind == OpKind.Memory)
        {
            // A count of zero must not store: another thread could have written in between.
            WriteOperand(i, 0, T4, true);
            _code.Bind(unchanged);
        }
        else
        {
            _code.Bind(unchanged);
            WriteOperand(i, 0, T4);
        }
    }

    private void EmitImul(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var left = ReadOperand(i, i.OpCount == 3 ? 1 : 0, T2);
        var right = ReadOperand(i, i.OpCount == 3 ? 2 : 1, T3);
        SignedMultiply(bits, left, right);
        if ((live & HostFlags) != 0)
        {
            OverflowToFlags();
        }

        WriteOperand(i, 0, T4);
    }

    /// <summary>T4 = low half, T5 = high half (64-bit only); NE says the low half alone is not the product.</summary>
    private void SignedMultiply(int bits, int left, int right)
    {
        switch (bits)
        {
            case 64:
                _code.Smulh(T5, left, right);
                _code.Madd(true, T4, left, right, Zr);
                _code.Sub(true, Zr, T5, T4, Shift.Asr, 63, true);
                break;
            case 32:
                _code.Smull(T4, left, right);
                _code.CmpSxtw(T4, T4);
                break;
            default:
                _code.Sbfx(true, T2, left, 0, bits);
                _code.Sbfx(true, T3, right, 0, bits);
                _code.Madd(true, T4, T2, T3, Zr);
                _code.Sbfx(true, T5, T4, 0, bits);
                _code.Sub(true, Zr, T5, T4, flags: true);
                break;
        }
    }

    /// <summary>CF = OF = the host's NE.</summary>
    private void OverflowToFlags()
    {
        _code.Cset(T1, Cond.Ne);
        _code.BitToOverflow(T1, 0);
        _code.FlipBit0(T1, T1);
        _code.BitToCarry(T1, 0);
    }

    private void EmitWideMultiply(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var signed = i.Mnemonic == Mnemonic.Imul;
        var right = ReadOperand(i, 0, T3);
        var left = GuestRax;
        if (bits < 32)
        {
            _code.Ubfx(false, T2, GuestRax, 0, bits);
            left = T2;
        }

        if (signed)
        {
            SignedMultiply(bits, left, right);
        }
        else if (bits == 64)
        {
            _code.Umulh(T5, left, right);
            _code.Madd(true, T4, left, right, Zr);
            _code.Sub(true, Zr, T5, Zr, flags: true);
        }
        else
        {
            _code.Umull(T4, left, right);
            _code.Sub(true, Zr, Zr, T4, Shift.Lsr, bits, true);
        }

        if ((live & HostFlags) != 0)
        {
            OverflowToFlags();
        }

        switch (bits)
        {
            case 64:
                _code.Mov(true, GuestRax, T4);
                _code.Mov(true, GuestRdx, T5);
                break;
            case 32:
                _code.Mov(false, GuestRax, T4);
                _code.LsrImmediate(true, GuestRdx, T4, 32);
                break;
            case 16:
                _code.Bfi(true, GuestRax, T4, 0, 16);
                _code.LsrImmediate(true, T5, T4, 16);
                _code.Bfi(true, GuestRdx, T5, 0, 16);
                break;
            default:
                _code.Bfi(true, GuestRax, T4, 0, 16);
                break;
        }
    }

    private void EmitMulx(in Instruction i)
    {
        var right = ReadOperand(i, 2, T3);
        var high = GuestIndex(i.Op0Register);
        var low = GuestIndex(i.Op1Register);
        if (OperandBits(i, 0) == 64)
        {
            _code.Umulh(T5, GuestRdx, right);
            _code.Madd(true, T4, GuestRdx, right, Zr);
        }
        else
        {
            _code.Umull(T4, GuestRdx, right);
            _code.LsrImmediate(true, T5, T4, 32);
            _code.Mov(false, T4, T4);
        }

        // When both destinations are the same register, the high half wins.
        _code.Mov(true, low, T4);
        _code.Mov(true, high, T5);
    }

    private bool EmitDivide(in Instruction i)
    {
        var bits = OperandBits(i, 0);
        var signed = i.Mnemonic == Mnemonic.Idiv;
        var divisor = ReadOperand(i, 0, T3);
        if (bits == 64)
        {
            var wide = SideExit(i.IP, GuestExit.WideDivide, divisor);
            _code.Cbz(true, divisor, SideExit(i.IP, GuestExit.DivideError));
            if (signed)
            {
                // -1 overflows for the smallest dividend; the managed path sorts that out.
                _code.AddSubImmediate(true, false, T0, divisor, 1);
                _code.Cbz(true, T0, wide);
                _code.Eor(true, T0, GuestRdx, GuestRax, Shift.Asr, 63);
                _code.Cbnz(true, T0, wide);
                _code.Sdiv(true, T4, GuestRax, divisor);
            }
            else
            {
                _code.Cbnz(true, GuestRdx, wide);
                _code.Udiv(true, T4, GuestRax, divisor);
            }

            _code.Msub(true, T5, T4, divisor, GuestRax);
            _code.Mov(true, GuestRax, T4);
            _code.Mov(true, GuestRdx, T5);
            return true;
        }

        var error = SideExit(i.IP, GuestExit.DivideError);
        if (bits == 8)
        {
            // ax alone is the dividend.
            _code.Ubfx(false, T2, GuestRax, 0, 16);
        }
        else
        {
            _code.Ubfx(true, T2, GuestRax, 0, bits);
            _code.Bfi(true, T2, GuestRdx, bits, bits);
        }

        if (signed)
        {
            if (bits < 32)
            {
                _code.Sbfx(true, T2, T2, 0, bits * 2);
            }

            _code.Sbfx(true, T3, divisor, 0, bits);
            _code.Cbz(true, T3, error);
            _code.Sdiv(true, T4, T2, T3);
            _code.Sbfx(true, T0, T4, 0, bits);
            _code.Eor(true, T0, T0, T4);
        }
        else
        {
            _code.Ubfx(true, T3, divisor, 0, bits);
            _code.Cbz(true, T3, error);
            _code.Udiv(true, T4, T2, T3);
            _code.LsrImmediate(true, T0, T4, bits);
        }

        _code.Cbnz(true, T0, error);
        _code.Msub(true, T5, T4, T3, T2);
        if (bits == 32)
        {
            _code.Mov(false, GuestRax, T4);
            _code.Mov(false, GuestRdx, T5);
        }
        else
        {
            _code.Bfi(true, GuestRax, T4, 0, bits);
            _code.Bfi(true, bits == 8 ? GuestRax : GuestRdx, T5, bits == 8 ? 8 : 0, bits);
        }

        return true;
    }

    // Bits

    private bool EmitBitTest(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var variable = i.Op1Kind == OpKind.Register;
        var is64 = bits == 64;
        int value;
        if (i.Op0Kind == OpKind.Memory && variable && !_memoryIsDone)
        {
            EmitBitAddress(i);
            Load(Log2(bits / 8), T2, AddressRegister, 0);
            value = T2;
        }
        else
        {
            value = ReadOperand(i, 0, T2);
        }

        if (variable)
        {
            _code.Ubfx(true, T6, GuestIndex(i.Op1Register), 0, is64 ? 6 : bits == 32 ? 5 : 4);
        }
        else
        {
            _code.MovImmediate(T6, i.Immediate8 & (uint)(bits - 1));
        }

        _code.ShiftVariable(is64, Shift.Lsr, T5, value, T6);
        if (i.Mnemonic != Mnemonic.Bt)
        {
            _code.MovImmediate(T3, 1);
            _code.ShiftVariable(is64, Shift.Lsl, T3, T3, T6);
            switch (i.Mnemonic)
            {
                case Mnemonic.Bts:
                    _code.Orr(is64, T4, value, T3);
                    break;
                case Mnemonic.Btr:
                    _code.Bic(is64, T4, value, T3);
                    break;
                default:
                    _code.Eor(is64, T4, value, T3);
                    break;
            }

            WriteOperand(i, 0, T4, true);
        }

        if ((live & RflagsBits.CF) != 0)
        {
            _code.FlipBit0(T1, T5);
            _code.BitToCarry(T1, 0);
        }

        return true;
    }

    private void EmitCount(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var is64 = bits == 64;
        var source = ReadOperand(i, 1, T2);
        if (!is64)
        {
            ZeroExtend(bits, T2, source);
            source = T2;
        }

        // The bit behind the 16 of a small operand ends the count there.
        var counted = source;
        if (bits == 16 && i.Mnemonic is Mnemonic.Tzcnt or Mnemonic.Lzcnt)
        {
            counted = T3;
            if (i.Mnemonic == Mnemonic.Tzcnt)
            {
                _code.MovImmediate(T3, 0x1_0000);
                _code.Orr(false, T3, T3, source);
            }
            else
            {
                _code.MovImmediate(T3, 0x8000);
                _code.Orr(false, T3, T3, source, Shift.Lsl, 16);
            }
        }

        switch (i.Mnemonic)
        {
            case Mnemonic.Popcnt:
                _code.PopCount(T4, source, VectorScratch);
                SetLogicFlags(bits, T4, live & ~RflagsBits.PF);
                if ((live & RflagsBits.PF) != 0)
                {
                    _code.MovImmediate(ParityRegister, 1);
                }

                if ((live & RflagsBits.AF) != 0)
                {
                    _code.MovImmediate(AuxiliaryRegister, 0);
                }

                WriteOperand(i, 0, T4);
                return;
            case Mnemonic.Tzcnt or Mnemonic.Bsf:
                _code.Rbit(is64, T4, counted);
                _code.Clz(is64, T4, T4);
                break;
            default:
                _code.Clz(is64, T4, counted);
                break;
        }

        // Zero input: the count is the operand size, or the target keeps its value for bsf and bsr.
        _code.Sub(true, Zr, source, Zr, flags: true);
        if (i.Mnemonic is Mnemonic.Bsf or Mnemonic.Bsr)
        {
            if (i.Mnemonic == Mnemonic.Bsr)
            {
                _code.MovImmediate(T3, is64 ? 63u : 31u);
                _code.Sub(true, T4, T3, T4);
            }

            var target = GuestIndex(i.Op0Register);
            if (bits == 16)
            {
                _code.Mov(true, T3, target);
                _code.Bfi(true, T3, T4, 0, 16);
                _code.Mov(true, T4, T3);
            }

            _code.Csel(true, target, target, T4, Cond.Eq);
            return;
        }

        _code.Cset(T1, Cond.Ne);
        SetSignAndZero(bits, T4);
        _code.BitToCarry(T1, 0);
        WriteOperand(i, 0, T4);
    }

    private void EmitLowestSet(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var is64 = bits == 64;
        var source = ReadOperand(i, 1, T2);
        if (i.Mnemonic == Mnemonic.Blsi)
        {
            _code.Sub(is64, T4, Zr, source);
            _code.And(is64, T4, T4, source);
        }
        else
        {
            _code.AddSubImmediate(is64, true, T4, source, 1);
            if (i.Mnemonic == Mnemonic.Blsr)
            {
                _code.And(is64, T4, T4, source);
            }
            else
            {
                _code.Eor(is64, T4, T4, source);
            }
        }

        if ((live & HostFlags) != 0)
        {
            // CF: the source was zero, or for blsi was not. C holds the opposite.
            _code.Sub(is64, Zr, source, Zr, flags: true);
            _code.Cset(T1, i.Mnemonic == Mnemonic.Blsi ? Cond.Eq : Cond.Ne);
            SetSignAndZero(bits, T4);
            _code.BitToCarry(T1, 0);
        }

        WriteOperand(i, 0, T4);
    }

    /// <summary>Takes the bits from "start" on, "length" of them, both from the control register.</summary>
    private void EmitBextr(in Instruction i)
    {
        var bits = OperandBits(i, 0);
        var source = ReadOperand(i, 1, T2);
        var control = GuestIndex(i.Op2Register);

        // In 64 bits, only a start or length of 64 and more needs help. All flags are written, so the
        // compares may use them.
        ZeroExtend(bits, T2, source);
        _code.Ubfx(false, T3, control, 0, 8);
        _code.Ubfx(false, T5, control, 8, 8);
        _code.ShiftVariable(true, Shift.Lsr, T4, T2, T3);
        _code.AddSubImmediate(false, true, Zr, T3, 63, true);
        _code.Csel(true, T4, T4, Zr, Cond.Ls);
        _code.MovImmediate(T1, ulong.MaxValue);
        _code.ShiftVariable(true, Shift.Lsl, T6, T1, T5);
        _code.AddSubImmediate(false, true, Zr, T5, 63, true);
        _code.Csel(true, T6, T6, Zr, Cond.Ls);
        _code.Bic(true, T4, T4, T6);
        SetSignAndZero(bits, T4);
        _code.Cfinv();
        WriteOperand(i, 0, T4);
    }

    private void EmitBzhi(in Instruction i, RflagsBits live)
    {
        var bits = OperandBits(i, 0);
        var is64 = bits == 64;
        var source = ReadOperand(i, 1, T2);
        _code.Ubfx(false, T3, GuestIndex(i.Op2Register), 0, 8);
        _code.MovImmediate(T5, ulong.MaxValue);
        _code.ShiftVariable(is64, Shift.Lsl, T5, T5, T3);
        _code.Bic(is64, T4, source, T5);
        _code.AddSubImmediate(false, true, Zr, T3, (uint)bits, true);
        _code.Csel(is64, T4, source, T4, Cond.Cs);
        if ((live & HostFlags) != 0)
        {
            _code.Cset(T1, Cond.Cc);
            SetSignAndZero(bits, T4);
            _code.BitToCarry(T1, 0);
        }

        WriteOperand(i, 0, T4);
    }

    // Conditions

    /// <summary>C holds the inverted x86 carry, as after an ARM64 compare, so each condition is one test.</summary>
    private static Cond HostCondition(ConditionCode condition) => condition switch
    {
        ConditionCode.o => Cond.Vs,
        ConditionCode.no => Cond.Vc,
        ConditionCode.b => Cond.Cc,
        ConditionCode.ae => Cond.Cs,
        ConditionCode.e => Cond.Eq,
        ConditionCode.ne => Cond.Ne,
        ConditionCode.be => Cond.Ls,
        ConditionCode.a => Cond.Hi,
        ConditionCode.s => Cond.Mi,
        ConditionCode.ns => Cond.Pl,
        ConditionCode.l => Cond.Lt,
        ConditionCode.ge => Cond.Ge,
        ConditionCode.le => Cond.Le,
        ConditionCode.g => Cond.Gt,
        _ => throw new ArgumentOutOfRangeException(nameof(condition)),
    };

    /// <summary>Bit 0 of <paramref name="rd"/> = 1 when the parity byte has an odd number of ones, so PF is 0.</summary>
    private void EmitOddParity(int rd)
    {
        _code.Eor(false, rd, ParityRegister, ParityRegister, Shift.Lsr, 4);
        _code.Eor(false, rd, rd, rd, Shift.Lsr, 2);
        _code.Eor(false, rd, rd, rd, Shift.Lsr, 1);
    }

    private bool EmitSetcc(in Instruction i)
    {
        if (i.ConditionCode is ConditionCode.p or ConditionCode.np)
        {
            EmitOddParity(T4);
            if (i.ConditionCode == ConditionCode.p)
            {
                _code.FlipBit0(T4, T4);
            }

            _code.Ubfx(false, T4, T4, 0, 1);
        }
        else
        {
            _code.Cset(T4, HostCondition(i.ConditionCode));
        }

        WriteOperand(i, 0, T4);
        return true;
    }

    private bool EmitCmov(in Instruction i)
    {
        var bits = OperandBits(i, 0);
        var target = GuestIndex(i.Op0Register);
        var source = ReadOperand(i, 1, T2);
        if (bits == 16)
        {
            _code.Mov(true, T4, target);
            _code.Bfi(true, T4, source, 0, 16);
            source = T4;
            bits = 64;
        }

        if (i.ConditionCode is ConditionCode.p or ConditionCode.np)
        {
            var skip = NewLabel();
            EmitOddParity(T0);
            if (bits == 32)
            {
                _code.Mov(false, T3, source);
                _code.Mov(false, target, target);
                source = T3;
            }

            if (i.ConditionCode == ConditionCode.p)
            {
                _code.Tbnz(T0, 0, skip);
            }
            else
            {
                _code.Tbz(T0, 0, skip);
            }

            _code.Mov(true, target, source);
            _code.Bind(skip);
            return true;
        }

        _code.Csel(bits == 64, target, source, target, HostCondition(i.ConditionCode));
        return true;
    }
}
