// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>SSE, AVX, AVX2, FMA, F16C and AES: operands, register halves and the choice of instruction.</summary>
/// <remarks>
/// v0-v15 are the lower halves of ymm0-ymm15 and v24-v31 the upper halves of ymm0-ymm7. The other upper
/// halves stay in <see cref="GuestState"/>: compilers reach for the low registers first, and v16-v23 are
/// needed as temporaries. A memory operand is always loaded before anything is written, so an instruction
/// that faults has changed nothing.
/// </remarks>
internal sealed partial class RegionTranslator
{
    private const int V0 = 16;
    private const int V1 = 17;
    private const int V2 = 18;
    private const int V3 = 19;
    private const int V4 = 20;
    private const int V5 = 21;
    private const int V6 = 22;
    private const int V7 = 23;
    private const int UpperHalves = 24;
    private const int UpperHalvesInRegisters = 8;

    /// <summary>Stands for two registers in <see cref="Encodes"/>: a 32-byte load or store.</summary>
    private const int Log2Pair = 5;

    /// <summary>VEX mnemonics by the SSE mnemonic they extend.</summary>
    private static readonly Dictionary<Mnemonic, Mnemonic> Legacy = Enum.GetNames<Mnemonic>()
        .Where(name => name[0] == 'V' && Enum.TryParse<Mnemonic>(char.ToUpperInvariant(name[1]) + name[2..], out _))
        .ToDictionary(Enum.Parse<Mnemonic>, name => Enum.Parse<Mnemonic>(char.ToUpperInvariant(name[1]) + name[2..]));

    /// <summary>Upper halves already known to be zero in the block being emitted.</summary>
    private uint _upperIsZero;

    private bool EmitVector(in Instruction i, RflagsBits live)
    {
        if (!OperandsAreVector(i))
        {
            return false;
        }

        var mnemonic = Legacy.GetValueOrDefault(i.Mnemonic, i.Mnemonic);
        return EmitVectorMove(i, mnemonic) || EmitSha(i, mnemonic) || EmitVectorInteger(i, mnemonic) || EmitVectorShuffle(i, mnemonic) ||
               EmitVectorFloat(i, mnemonic) || EmitVectorConversion(i, mnemonic) || EmitVectorTest(i, mnemonic, live) ||
               EmitVectorControl(i, mnemonic);
    }

    private static bool OperandsAreVector(in Instruction i)
    {
        if (i.Encoding is not (EncodingKind.Legacy or EncodingKind.VEX))
        {
            return false;
        }

        for (var n = 0; n < i.OpCount; n++)
        {
            if (i.GetOpKind(n) == OpKind.Register)
            {
                var register = i.GetOpRegister(n);
                if (!(register.IsXMM() || register.IsYMM() || register.IsGPR32() || register.IsGPR64()))
                {
                    return false;
                }
            }
            else if (i.GetOpKind(n) is not (OpKind.Memory or OpKind.Immediate8))
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsVex(in Instruction i) => i.Encoding == EncodingKind.VEX;

    private static bool IsWide(in Instruction i)
    {
        for (var n = 0; n < i.OpCount; n++)
        {
            if (i.GetOpKind(n) == OpKind.Register && i.GetOpRegister(n).IsYMM())
            {
                return true;
            }
        }

        return false;
    }

    private static int VectorIndex(Register register) => register.GetFullRegister() - Register.ZMM0;

    private static int VectorAt(in Instruction i, int operand) => VectorIndex(i.GetOpRegister(operand));

    // Upper halves

    /// <summary>The register with the upper half; loaded into the temporary when it lives in memory.</summary>
    private int ReadUpper(int index, int temporary)
    {
        if (index < UpperHalvesInRegisters)
        {
            return UpperHalves + index;
        }

        _code.LoadStoreVector(true, 4, temporary, StateRegister, GuestState.UpperOffset + (index * 16));
        return temporary;
    }

    /// <summary>Where to compute a new upper half; <see cref="WriteUpper"/> finishes it.</summary>
    private static int UpperTarget(int index, int temporary) =>
        index < UpperHalvesInRegisters ? UpperHalves + index : temporary;

    private void WriteUpper(int index, int source)
    {
        _upperIsZero &= ~(1u << index);
        if (index >= UpperHalvesInRegisters)
        {
            _code.LoadStoreVector(false, 4, source, StateRegister, GuestState.UpperOffset + (index * 16));
        }
        else if (source != UpperHalves + index)
        {
            _code.MoveVector(UpperHalves + index, source);
        }
    }

    /// <summary>What every 128-bit VEX instruction does to the upper half of its destination.</summary>
    private void ZeroUpper(int index)
    {
        if ((_upperIsZero & (1u << index)) != 0)
        {
            return;
        }

        _upperIsZero |= 1u << index;
        if (index < UpperHalvesInRegisters)
        {
            _code.ZeroVector(UpperHalves + index);
        }
        else
        {
            _code.StorePair(Zr, Zr, StateRegister, GuestState.UpperOffset + (index * 16));
        }
    }

    private void ZeroUpperIfVex(in Instruction i, int index)
    {
        if (IsVex(i))
        {
            ZeroUpper(index);
        }
    }

    // Operands

    /// <summary>
    /// The registers with the lower and, for a 32-byte operand, upper half. The temporaries are used for
    /// memory and for upper halves that live there.
    /// </summary>
    private (int Low, int High) Source(in Instruction i, int operand, int low, int high)
    {
        if (i.GetOpKind(operand) == OpKind.Memory)
        {
            LoadMemory(i, low, high);
            return (low, high);
        }

        var register = i.GetOpRegister(operand);
        var index = VectorIndex(register);
        return (index, register.IsYMM() ? ReadUpper(index, high) : high);
    }

    /// <summary>
    /// The first source: the destination itself for SSE, a register of its own for VEX instructions that
    /// have one.
    /// </summary>
    private static int FirstSource(in Instruction i) => IsVex(i) ? 1 : 0;

    /// <summary>One half of an operation. The result register may be one of the sources.</summary>
    private delegate void BinaryHalf(int rd, int rn, int rm);

    private delegate void UnaryHalf(int rd, int rn);

    /// <summary>dst = operation(first, second), the same in both halves.</summary>
    private bool Packed(in Instruction i, BinaryHalf operation)
    {
        var first = FirstSource(i);
        var target = VectorAt(i, 0);
        var second = Source(i, first + 1, V6, V7);
        var (low, high) = Source(i, first, V4, V5);
        if (IsWide(i))
        {
            var upper = UpperTarget(target, V5);
            operation(upper, high, second.High);
            WriteUpper(target, upper);
        }

        operation(target, low, second.Low);
        if (!IsWide(i))
        {
            ZeroUpperIfVex(i, target);
        }

        return true;
    }

    /// <summary>dst = operation(source), the same in both halves.</summary>
    private bool Packed(in Instruction i, UnaryHalf operation, int operand = 1)
    {
        var target = VectorAt(i, 0);
        var (low, high) = Source(i, operand, V6, V7);
        if (IsWide(i))
        {
            var upper = UpperTarget(target, V5);
            operation(upper, high);
            WriteUpper(target, upper);
        }

        operation(target, low);
        if (!IsWide(i))
        {
            ZeroUpperIfVex(i, target);
        }

        return true;
    }

    private bool Packed(in Instruction i, Neon3 operation, int size = 0) =>
        Packed(i, (rd, rn, rm) => _code.Vector(operation, size, rd, rn, rm));

    // Moves

    private bool EmitVectorMove(in Instruction i, Mnemonic mnemonic)
    {
        switch (mnemonic)
        {
            case Mnemonic.Movaps or Mnemonic.Movups or Mnemonic.Movapd or Mnemonic.Movupd or Mnemonic.Movdqa or
                Mnemonic.Movdqu or Mnemonic.Lddqu or Mnemonic.Movntps or Mnemonic.Movntpd or Mnemonic.Movntdq or
                Mnemonic.Movntdqa:
                EmitWholeMove(i, mnemonic);
                return true;
            case Mnemonic.Movss or Mnemonic.Movsd:
                EmitScalarMove(i, mnemonic == Mnemonic.Movss ? 2 : 3);
                return true;
            case Mnemonic.Movntss or Mnemonic.Movntsd:
                StoreMemory(i, VectorAt(i, 1), 0);
                return true;
            case Mnemonic.Movd or Mnemonic.Movq:
                EmitGeneralMove(i, mnemonic);
                return true;
            case Mnemonic.Movlps or Mnemonic.Movlpd or Mnemonic.Movhps or Mnemonic.Movhpd:
                EmitHalfMove(i, mnemonic is Mnemonic.Movhps or Mnemonic.Movhpd ? 1 : 0);
                return true;
            case Mnemonic.Pinsrb:
                return EmitInsertGeneral(i, 0);
            case Mnemonic.Pinsrw:
                return EmitInsertGeneral(i, 1);
            case Mnemonic.Pinsrd:
                return EmitInsertGeneral(i, 2);
            case Mnemonic.Pinsrq:
                return EmitInsertGeneral(i, 3);
            case Mnemonic.Pextrb:
                return EmitExtractGeneral(i, 0);
            case Mnemonic.Pextrw:
                return EmitExtractGeneral(i, 1);
            case Mnemonic.Pextrd or Mnemonic.Extractps:
                return EmitExtractGeneral(i, 2);
            case Mnemonic.Pextrq:
                return EmitExtractGeneral(i, 3);
            case Mnemonic.Vmaskmovps or Mnemonic.Vpmaskmovd:
                EmitMaskedMove(i, 2);
                return true;
            case Mnemonic.Vmaskmovpd or Mnemonic.Vpmaskmovq:
                EmitMaskedMove(i, 3);
                return true;
            case Mnemonic.Vzeroupper or Mnemonic.Vzeroall:
                for (var n = 0; n < 16; n++)
                {
                    if (mnemonic == Mnemonic.Vzeroall)
                    {
                        _code.ZeroVector(n);
                    }

                    ZeroUpper(n);
                }

                return true;
            default:
                return false;
        }
    }

    private void EmitWholeMove(in Instruction i, Mnemonic mnemonic)
    {
        if (i.Op0Kind == OpKind.Memory)
        {
            var (low, high) = Source(i, 1, V6, V7);
            StoreMemory(i, low, high, mnemonic switch
            {
                Mnemonic.Movntps or Mnemonic.Movntpd or Mnemonic.Movntdq => WideStore.Unordered,
                Mnemonic.Movaps or Mnemonic.Movapd or Mnemonic.Movdqa => WideStore.Whole,
                _ => WideStore.Ordered,
            });
            return;
        }

        var target = VectorAt(i, 0);
        if (i.Op1Kind == OpKind.Memory)
        {
            var upper = UpperTarget(target, V7);
            LoadMemory(i, target, upper);
            if (IsWide(i))
            {
                WriteUpper(target, upper);
                return;
            }
        }
        else
        {
            var source = VectorAt(i, 1);
            if (source != target)
            {
                _code.MoveVector(target, source);
                if (IsWide(i))
                {
                    WriteUpper(target, ReadUpper(source, V7));
                }
            }

            if (IsWide(i))
            {
                return;
            }
        }

        ZeroUpperIfVex(i, target);
    }

    private void EmitScalarMove(in Instruction i, int size)
    {
        if (i.Op0Kind == OpKind.Memory)
        {
            StoreMemory(i, VectorAt(i, 1), 0);
            return;
        }

        var target = VectorAt(i, 0);
        if (i.Op1Kind == OpKind.Memory)
        {
            // Loading clears the rest of the lower half, as on x86.
            LoadMemory(i, target, 0);
        }
        else
        {
            var first = FirstSource(i);
            var rest = VectorAt(i, first);
            var source = VectorAt(i, first + 1);
            if (target == source && target != rest)
            {
                _code.MoveVector(V0, source);
                source = V0;
            }

            MoveUnlessSame(target, rest);
            if (source != target)
            {
                _code.InsertElement(size, target, 0, source, 0);
            }
        }

        ZeroUpperIfVex(i, target);
    }

    private void MoveUnlessSame(int rd, int rn)
    {
        if (rd != rn)
        {
            _code.MoveVector(rd, rn);
        }
    }

    /// <summary>movd and movq: between a vector register and a general one, memory or another vector register.</summary>
    private void EmitGeneralMove(in Instruction i, Mnemonic mnemonic)
    {
        var is64 = mnemonic == Mnemonic.Movq;
        if (i.Op0Kind == OpKind.Memory)
        {
            StoreMemory(i, VectorAt(i, 1), 0);
            return;
        }

        if (!i.Op0Register.IsXMM())
        {
            _code.ScalarToGeneral(is64, GuestIndex(i.Op0Register), VectorAt(i, 1));
            return;
        }

        var target = VectorAt(i, 0);
        if (i.Op1Kind == OpKind.Memory)
        {
            LoadMemory(i, target, 0);
        }
        else if (i.Op1Register.IsXMM())
        {
            _code.ZeroVector(V0);
            _code.Permute(NeonPermute.ZipLow, 3, target, VectorAt(i, 1), V0);
        }
        else
        {
            _code.GeneralToScalar(is64, target, GuestIndex(i.Op1Register));
        }

        ZeroUpperIfVex(i, target);
    }

    /// <summary>movlps and movhps with memory: one half of the lower half.</summary>
    private void EmitHalfMove(in Instruction i, int element)
    {
        if (i.Op0Kind == OpKind.Memory)
        {
            var source = VectorAt(i, 1);
            if (element == 1)
            {
                _code.DuplicateElement(3, V0, source, 1);
                source = V0;
            }

            StoreMemory(i, source, 0);
            return;
        }

        var target = VectorAt(i, 0);
        var first = FirstSource(i);
        LoadMemory(i, V0, 0);
        MoveUnlessSame(target, VectorAt(i, first));
        _code.InsertElement(3, target, element, V0, 0);
        ZeroUpperIfVex(i, target);
    }

    private bool EmitInsertGeneral(in Instruction i, int size)
    {
        var target = VectorAt(i, 0);
        var first = FirstSource(i);
        int value;
        if (i.GetOpKind(first + 1) == OpKind.Memory)
        {
            var (register, offset) = EmitAddress(i, size, true);
            Load(size, T2, register, offset);
            value = T2;
        }
        else
        {
            value = GuestIndex(i.GetOpRegister(first + 1));
        }

        MoveUnlessSame(target, VectorAt(i, first));
        _code.InsertGeneral(size, target, i.Immediate8 & ((16 >> size) - 1), value);
        ZeroUpperIfVex(i, target);
        return true;
    }

    private bool EmitExtractGeneral(in Instruction i, int size)
    {
        var element = i.Immediate8 & ((16 >> size) - 1);
        if (i.Op0Kind == OpKind.Memory)
        {
            _code.MoveToGeneral(size, T2, VectorAt(i, 1), element);
            var (register, offset) = EmitAddress(i, size, true);
            Store(size, T2, register, offset);
        }
        else
        {
            _code.MoveToGeneral(size, GuestIndex(i.Op0Register), VectorAt(i, 1), element);
        }

        return true;
    }

    /// <summary>Elements whose mask sign is clear are neither read nor written, and cannot fault.</summary>
    private void EmitMaskedMove(in Instruction i, int size)
    {
        var store = i.Op0Kind == OpKind.Memory;
        var wide = IsWide(i);
        var count = 16 >> size;
        var mask = VectorAt(i, 1);
        var target = store ? -1 : VectorAt(i, 0);
        var (dataLow, dataHigh) = store ? Source(i, 2, V6, V7) : (V6, V7);
        AddConstantTo(AddressRegister, EmitAddress(i, 0));
        for (var half = 0; half < (wide ? 2 : 1); half++)
        {
            var maskHalf = half == 0 ? mask : ReadUpper(mask, V5);
            var data = half == 0 ? dataLow : dataHigh;
            if (!store)
            {
                _code.ZeroVector(data);
            }

            for (var element = 0; element < count; element++)
            {
                var skip = NewLabel();
                _code.MoveToGeneral(size, T2, maskHalf, element);
                _code.Tbz(T2, (8 << size) - 1, skip);
                AddConstant(T3, AddressRegister, ((half * count) + element) << size);
                if (store)
                {
                    StoreBarrier();
                }

                _code.LoadStoreElement(!store, size, data, element, T3);
                if (!store)
                {
                    LoadBarrier();
                }

                _code.Bind(skip);
            }
        }

        if (store)
        {
            return;
        }

        _code.MoveVector(target, V6);
        if (wide)
        {
            WriteUpper(target, V7);
        }
        else
        {
            ZeroUpper(target);
        }
    }

    private void AddConstantTo(int rd, (int Register, long Offset) address) => AddConstant(rd, address.Register, address.Offset);

    // Control

    private bool EmitVectorControl(in Instruction i, Mnemonic mnemonic)
    {
        switch (mnemonic)
        {
            case Mnemonic.Ldmxcsr:
                EmitLoadControl(i);
                return true;
            case Mnemonic.Stmxcsr:
                EmitStoreControl(i);
                return true;
            default:
                return false;
        }
    }

    /// <summary>
    /// MXCSR in FPCR and FPSR terms; <see cref="GuestState.Mxcsr"/> does the same for the host side.
    /// </summary>
    private void EmitLoadControl(in Instruction i)
    {
        var (register, offset) = EmitAddress(i, 2, true);
        Load(2, T2, register, offset);

        // Unmasked exceptions would have to trap; Apple's cores do not.
        _code.Mvn(false, T3, T2);
        _code.Ubfx(false, T3, T3, 7, 6);
        _code.Cbnz(false, T3, SideExit(i.IP, GuestExit.Unsupported));

        // Sticky flags: IE ZE OE PE to IOC DZC OFC IXC. DE and UE stay with the control bits (GuestState.Control).
        _code.Ubfx(false, T3, T2, 0, 1);
        _code.Ubfx(false, T4, T2, 2, 2);
        _code.Bfi(false, T3, T4, 1, 2);
        _code.Ubfx(false, T4, T2, 5, 1);
        _code.Bfi(false, T3, T4, 4, 1);
        _code.MsrFpsr(T3);

        _code.Ubfx(false, T4, T2, 6, 10);
        _code.LslImmediate(false, T4, T4, 6);
        _code.Ubfx(false, T5, T2, 1, 1);
        _code.Bfi(false, T4, T5, 1, 1);
        _code.Ubfx(false, T5, T2, 4, 1);
        _code.Bfi(false, T4, T5, 4, 1);
        _code.LoadStore(false, 2, T4, StateRegister, GuestState.ControlOffset);

        // Rounding: 01 is down on x86 and up on ARM64.
        _code.MovImmediate(T3, alternateFloat ? GuestState.AlternateFloat : 0);
        _code.Ubfx(false, T4, T2, 13, 1);
        _code.Bfi(false, T3, T4, 23, 1);
        _code.Ubfx(false, T4, T2, 14, 1);
        _code.Bfi(false, T3, T4, 22, 1);
        _code.Ubfx(false, T4, T2, 15, 1);
        _code.Ubfx(false, T5, T2, 6, 1);
        if (alternateFloat)
        {
            _code.Orr(false, T3, T3, T5);
        }
        else
        {
            // Without the alternate mode one bit flushes inputs and results alike.
            _code.Orr(false, T4, T4, T5);
        }

        _code.Bfi(false, T3, T4, 24, 1);
        _code.MsrFpcr(T3);
    }

    private void EmitStoreControl(in Instruction i)
    {
        _code.LoadStore(true, 2, T2, StateRegister, GuestState.ControlOffset);
        _code.MrsFpsr(T3);
        _code.Bfi(false, T2, T3, 0, 1);
        _code.Ubfx(false, T4, T3, 7, 1);
        _code.Ubfx(false, T5, T2, 6, 1);
        _code.Bic(false, T4, T4, T5);
        _code.Orr(false, T2, T2, T4, Shift.Lsl, 1);
        _code.Ubfx(false, T4, T3, 1, 2);
        _code.Bfi(false, T2, T4, 2, 2);
        _code.Ubfx(false, T4, T3, 3, 1);
        _code.Orr(false, T2, T2, T4, Shift.Lsl, 4);
        _code.Ubfx(false, T5, T3, 4, 1);
        _code.Orr(false, T4, T4, T5);
        _code.Orr(false, T2, T2, T4, Shift.Lsl, 5);
        var (register, offset) = EmitAddress(i, 2, true);
        Store(2, T2, register, offset);
    }
}
