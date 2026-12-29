// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// Carries out single x87 instructions. Compilers use them only for "long double", so games reach them through
/// their C library, and the time between two of them matters little.
/// </summary>
/// <remarks>
/// Not implemented, and therefore refused by the translator: the transcendental functions, whose last bits differ
/// between CPUs, packed decimals, the 16-bit environment, and unmasking an exception.
/// </remarks>
internal unsafe ref struct X87Unit
{
    private const int C0 = 0x0100;
    private const int C1 = 0x0200;
    private const int C2 = 0x0400;
    private const int C3 = 0x4000;
    private const int StackFault = 0x40;
    private const int MaskedExceptions = 0x3F;
    private const int EnvironmentBytes = 28;
    private const int SaveBytes = 108;

    private readonly GuestState* _state;
    private readonly GuestFaults.Record* _thread;
    private GuestExit _failure = GuestExit.MemoryFault;

    private X87Unit(GuestState* state, GuestFaults.Record* thread)
    {
        _state = state;
        _thread = thread;
    }

    public static bool Supports(in Instruction i)
    {
        switch (i.Code)
        {
            case Code.Fldenv_m14byte or Code.Fnstenv_m14byte or Code.Frstor_m94byte or Code.Fnsave_m94byte:
                return false;
        }

        return i.Mnemonic is Mnemonic.Fadd or Mnemonic.Faddp or Mnemonic.Fiadd or Mnemonic.Fsub or Mnemonic.Fsubp or
            Mnemonic.Fisub or Mnemonic.Fsubr or Mnemonic.Fsubrp or Mnemonic.Fisubr or Mnemonic.Fmul or Mnemonic.Fmulp or
            Mnemonic.Fimul or Mnemonic.Fdiv or Mnemonic.Fdivp or Mnemonic.Fidiv or Mnemonic.Fdivr or Mnemonic.Fdivrp or
            Mnemonic.Fidivr or Mnemonic.Fcom or Mnemonic.Fcomp or Mnemonic.Fcompp or Mnemonic.Fucom or Mnemonic.Fucomp or
            Mnemonic.Fucompp or Mnemonic.Ficom or Mnemonic.Ficomp or Mnemonic.Fcomi or Mnemonic.Fcomip or Mnemonic.Fucomi or
            Mnemonic.Fucomip or Mnemonic.Ftst or Mnemonic.Fxam or Mnemonic.Fld or Mnemonic.Fild or Mnemonic.Fst or
            Mnemonic.Fstp or Mnemonic.Fist or Mnemonic.Fistp or Mnemonic.Fisttp or Mnemonic.Fld1 or Mnemonic.Fldz or
            Mnemonic.Fldpi or Mnemonic.Fldl2e or Mnemonic.Fldl2t or Mnemonic.Fldlg2 or Mnemonic.Fldln2 or Mnemonic.Fxch or
            Mnemonic.Fcmovb or Mnemonic.Fcmove or Mnemonic.Fcmovbe or Mnemonic.Fcmovu or Mnemonic.Fcmovnb or
            Mnemonic.Fcmovne or Mnemonic.Fcmovnbe or Mnemonic.Fcmovnu or Mnemonic.Fchs or Mnemonic.Fabs or Mnemonic.Fsqrt or
            Mnemonic.Frndint or Mnemonic.Fscale or Mnemonic.Fxtract or Mnemonic.Fprem or Mnemonic.Fprem1 or
            Mnemonic.Fincstp or Mnemonic.Fdecstp or Mnemonic.Ffree or Mnemonic.Ffreep or Mnemonic.Fnop or Mnemonic.Wait or
            Mnemonic.Fneni or Mnemonic.Fndisi or Mnemonic.Fnsetpm or
            Mnemonic.Fninit or Mnemonic.Fnclex or Mnemonic.Fnstcw or Mnemonic.Fldcw or Mnemonic.Fnstsw or Mnemonic.Fnstenv or
            Mnemonic.Fldenv or Mnemonic.Fnsave or Mnemonic.Frstor;
    }

    /// <summary>
    /// Runs one instruction without moving Rip. False means that it has not happened, for the reason in
    /// <paramref name="failure"/>: the registers are then those from before it.
    /// </summary>
    public static bool TryExecute(in Instruction i, GuestState* state, GuestFaults.Record* thread, out GuestExit failure)
    {
        var before = state->X87;
        var unit = new X87Unit(state, thread);
        var done = unit.Execute(i);
        failure = unit._failure;
        if (!done)
        {
            state->X87 = before;
        }

        return done;
    }

    private readonly ref X87State Registers => ref _state->X87;

    private readonly int Top => Registers.Status >> 11 & 7;

    private readonly ExtendedMath NewMath() => new((ExtendedRounding)(Registers.Control >> 10 & 3), (Registers.Control >> 8 & 3) switch
    {
        0 => 24,
        2 => 53,
        _ => 64,
    });

    private bool Execute(in Instruction i)
    {
        var math = NewMath();
        switch (i.Mnemonic)
        {
            case Mnemonic.Fadd or Mnemonic.Fsub or Mnemonic.Fsubr or Mnemonic.Fmul or Mnemonic.Fdiv or Mnemonic.Fdivr or
                Mnemonic.Faddp or Mnemonic.Fsubp or Mnemonic.Fsubrp or Mnemonic.Fmulp or Mnemonic.Fdivp or Mnemonic.Fdivrp or
                Mnemonic.Fiadd or Mnemonic.Fisub or Mnemonic.Fisubr or Mnemonic.Fimul or Mnemonic.Fidiv or Mnemonic.Fidivr:
                return Arithmetic(i, math);
            case Mnemonic.Fcom or Mnemonic.Fcomp or Mnemonic.Fcompp or Mnemonic.Fucom or Mnemonic.Fucomp or Mnemonic.Fucompp or
                Mnemonic.Ficom or Mnemonic.Ficomp or Mnemonic.Fcomi or Mnemonic.Fcomip or Mnemonic.Fucomi or Mnemonic.Fucomip or
                Mnemonic.Ftst:
                return Compare(i, math);
            case Mnemonic.Fld or Mnemonic.Fild:
            {
                if (!TryOperand(i, 0, ref math, out var value, out var empty))
                {
                    return false;
                }

                if (i.Op0Kind == OpKind.Memory && i.MemorySize is MemorySize.Float32 or MemorySize.Float64)
                {
                    value = math.Load(value);
                }

                Push(value, math.Flags, empty);
                return true;
            }

            case Mnemonic.Fst or Mnemonic.Fstp or Mnemonic.Fist or Mnemonic.Fistp or Mnemonic.Fisttp:
                return Store(i, math);
            case Mnemonic.Fld1:
                Push(ExtendedNumber.FromInteger(1), 0);
                return true;
            case Mnemonic.Fldz:
                Push(default, 0);
                return true;

            // The next bits decide how the directed modes round; nothing is reported as inexact.
            case Mnemonic.Fldl2t:
                PushConstant(0x4000, 0xD49A_784B_CD1B_8AFE, false);
                return true;
            case Mnemonic.Fldl2e:
                PushConstant(0x3FFF, 0xB8AA_3B29_5C17_F0BB, true);
                return true;
            case Mnemonic.Fldpi:
                PushConstant(0x4000, 0xC90F_DAA2_2168_C234, true);
                return true;
            case Mnemonic.Fldlg2:
                PushConstant(0x3FFD, 0x9A20_9A84_FBCF_F798, true);
                return true;
            case Mnemonic.Fldln2:
                PushConstant(0x3FFE, 0xB172_17F7_D1CF_79AB, true);
                return true;
            case Mnemonic.Fxch:
            {
                var other = StackIndex(i, 1);
                var missing = !IsFull(0) || !IsFull(other);
                var (a, b) = (Read(0), Read(other));
                Write(0, b);
                Write(other, a);
                Finish(0, missing);
                return true;
            }

            case Mnemonic.Fcmovb or Mnemonic.Fcmove or Mnemonic.Fcmovbe or Mnemonic.Fcmovu or Mnemonic.Fcmovnb or
                Mnemonic.Fcmovne or Mnemonic.Fcmovnbe or Mnemonic.Fcmovnu:
            {
                var other = StackIndex(i, 1);
                var missing = !IsFull(0) || !IsFull(other);
                if (missing)
                {
                    Write(0, ExtendedNumber.Indefinite);
                }
                else if (IsMet(i.Mnemonic))
                {
                    Write(0, Read(other));
                }

                Finish(0, missing);
                return true;
            }

            case Mnemonic.Fchs or Mnemonic.Fabs:
            {
                var missing = !IsFull(0);
                var value = Read(0);
                Write(0, missing ? value : i.Mnemonic == Mnemonic.Fchs ? value.Negated : value.Magnitude);
                Finish(0, missing);
                return true;
            }

            case Mnemonic.Fsqrt or Mnemonic.Frndint:
            {
                var missing = !IsFull(0);
                Write(0, missing ? ExtendedNumber.Indefinite : i.Mnemonic == Mnemonic.Fsqrt ? math.SquareRoot(Read(0)) : math.RoundToInteger(Read(0)));
                Finish(math.Flags, missing);
                return true;
            }

            case Mnemonic.Fscale:
            {
                var missing = !IsFull(0) || !IsFull(1);
                Write(0, missing ? ExtendedNumber.Indefinite : math.Scale(Read(0), Read(1)));
                Finish(math.Flags, missing);
                return true;
            }

            case Mnemonic.Fprem or Mnemonic.Fprem1:
            {
                var missing = !IsFull(0) || !IsFull(1);
                var (quotient, partial) = (0, false);
                Write(0, missing ? ExtendedNumber.Indefinite
                    : math.Remainder(Read(0), Read(1), i.Mnemonic == Mnemonic.Fprem1, out quotient, out partial));
                Finish(math.Flags, missing);
                SetConditions(((quotient & 4) != 0 ? C0 : 0) | ((quotient & 2) != 0 ? C3 : 0) | ((quotient & 1) != 0 ? C1 : 0) | (partial ? C2 : 0),
                    C0 | C2 | C3 | (missing ? 0 : C1));
                return true;
            }

            case Mnemonic.Fxtract:
            {
                var missing = !IsFull(0);
                var (exponent, significand) = missing ? (ExtendedNumber.Indefinite, ExtendedNumber.Indefinite) : math.Extract(Read(0));
                if (IsFull(7))
                {
                    // There is no room for the second result, and then the first is not one either.
                    exponent = ExtendedNumber.Indefinite;
                }

                Write(0, exponent);
                Push(significand, math.Flags, missing);
                return true;
            }

            case Mnemonic.Fxam:
                Examine();
                return true;
            case Mnemonic.Fincstp:
                Move(1);
                Finish(0);
                return true;
            case Mnemonic.Fdecstp:
                Move(-1);
                Finish(0);
                return true;
            case Mnemonic.Ffree or Mnemonic.Ffreep:
                Registers.Full &= (ushort)~Bit(StackIndex(i, 0));
                if (i.Mnemonic == Mnemonic.Ffreep)
                {
                    Pop();
                }

                return true;
            case Mnemonic.Fnop or Mnemonic.Wait or Mnemonic.Fneni or Mnemonic.Fndisi or Mnemonic.Fnsetpm:
                // Everything is masked, so nothing can be waiting. The last three meant something to an 8087 and an 80287.
                return true;
            case Mnemonic.Fninit:
                Reset();
                return true;
            case Mnemonic.Fnclex:
                Registers.Status &= 0x7F00;
                return true;
            case Mnemonic.Fnstcw:
                return StoreWord(i, Registers.Control);
            case Mnemonic.Fnstsw:
                if (i.Op0Kind == OpKind.Memory)
                {
                    return StoreWord(i, Registers.Status);
                }

                _state->Gpr[0] = (_state->Gpr[0] & ~0xFFFFul) | Registers.Status;
                return true;
            case Mnemonic.Fldcw:
            {
                Span<byte> word = stackalloc byte[2];
                if (!TryRead(i, word))
                {
                    return false;
                }

                return TrySetControl(BinaryPrimitives.ReadUInt16LittleEndian(word));
            }

            case Mnemonic.Fnstenv or Mnemonic.Fnsave:
                return StoreEnvironment(i);
            case Mnemonic.Fldenv or Mnemonic.Frstor:
                return LoadEnvironment(i);
            default:
                throw new InvalidOperationException($"{i} is not an x87 instruction that can run here.");
        }
    }

    private bool Arithmetic(in Instruction i, ExtendedMath math)
    {
        var (target, source) = i.Op0Kind == OpKind.Memory ? (0, 0) : (StackIndex(i, 0), 1);
        if (!TryOperand(i, source, ref math, out var b, out var missing))
        {
            return false;
        }

        missing |= !IsFull(target);
        var result = ExtendedNumber.Indefinite;
        if (!missing)
        {
            var a = Read(target);
            result = i.Mnemonic switch
            {
                Mnemonic.Fadd or Mnemonic.Faddp or Mnemonic.Fiadd => math.Add(a, b),
                Mnemonic.Fsub or Mnemonic.Fsubp or Mnemonic.Fisub => math.Subtract(a, b),
                Mnemonic.Fsubr or Mnemonic.Fsubrp or Mnemonic.Fisubr => math.Subtract(b, a),
                Mnemonic.Fmul or Mnemonic.Fmulp or Mnemonic.Fimul => math.Multiply(a, b),
                Mnemonic.Fdiv or Mnemonic.Fdivp or Mnemonic.Fidiv => math.Divide(a, b),
                _ => math.Divide(b, a),
            };
        }

        Write(target, result);
        Finish(math.Flags, missing);
        if (i.Mnemonic is Mnemonic.Faddp or Mnemonic.Fsubp or Mnemonic.Fsubrp or Mnemonic.Fmulp or Mnemonic.Fdivp or Mnemonic.Fdivrp)
        {
            Pop();
        }

        return true;
    }

    private bool Compare(in Instruction i, ExtendedMath math)
    {
        ExtendedNumber b = default;
        var missing = false;
        if (i.OpCount == 0)
        {
            if (i.Mnemonic != Mnemonic.Ftst)
            {
                (b, missing) = (Read(1), !IsFull(1));
            }
        }
        else if (!TryOperand(i, i.OpCount - 1, ref math, out b, out missing))
        {
            return false;
        }

        missing |= !IsFull(0);
        var quiet = i.Mnemonic is Mnemonic.Fucom or Mnemonic.Fucomp or Mnemonic.Fucompp or Mnemonic.Fucomi or Mnemonic.Fucomip;
        var order = missing ? null : math.Compare(Read(0), b, quiet);
        Finish(math.Flags, missing);
        if (i.Mnemonic is Mnemonic.Fcomi or Mnemonic.Fcomip or Mnemonic.Fucomi or Mnemonic.Fucomip)
        {
            // ZF, PF and CF; the others are cleared.
            _state->Flags = order switch { null => 0x45, 0 => 0x40, < 0 => 0x01, _ => 0 };
        }
        else
        {
            SetConditions(order switch { null => C0 | C2 | C3, 0 => C3, < 0 => C0, _ => 0 }, C0 | C2 | C3);
        }

        var pops = i.Mnemonic switch
        {
            Mnemonic.Fcompp or Mnemonic.Fucompp => 2,
            Mnemonic.Fcomp or Mnemonic.Fucomp or Mnemonic.Ficomp or Mnemonic.Fcomip or Mnemonic.Fucomip => 1,
            _ => 0,
        };
        while (pops-- > 0)
        {
            Pop();
        }

        return true;
    }

    private bool Store(in Instruction i, ExtendedMath math)
    {
        var missing = !IsFull(0);
        var value = Read(0);
        if (i.Op0Kind != OpKind.Memory)
        {
            Write(StackIndex(i, 0), value);
        }
        else
        {
            Span<byte> bytes = stackalloc byte[10];
            var size = i.MemorySize.GetSize();
            switch (i.MemorySize)
            {
                case MemorySize.Float80:
                    BinaryPrimitives.WriteUInt64LittleEndian(bytes, value.Significand);
                    BinaryPrimitives.WriteUInt16LittleEndian(bytes[8..], value.Head);
                    break;
                case MemorySize.Float64:
                    BinaryPrimitives.WriteUInt64LittleEndian(bytes, math.ToDouble(value));
                    break;
                case MemorySize.Float32:
                    BinaryPrimitives.WriteUInt32LittleEndian(bytes, math.ToSingle(value));
                    break;
                default:
                    BinaryPrimitives.WriteInt64LittleEndian(bytes, math.ToInteger(value, size * 8, i.Mnemonic == Mnemonic.Fisttp));
                    break;
            }

            if (!TryWrite(i, bytes[..size]))
            {
                return false;
            }
        }

        // Of an empty register the indefinite value was stored, which is not a mistake of its own.
        Finish(missing ? 0 : math.Flags, missing);
        if (i.Mnemonic is Mnemonic.Fstp or Mnemonic.Fistp or Mnemonic.Fisttp)
        {
            Pop();
        }

        return true;
    }

    /// <summary>C1 is the sign, and C3, C2 and C0 say what ST(0) is.</summary>
    private void Examine()
    {
        var index = Top * 2;
        var value = new ExtendedNumber((ushort)Registers.Registers[index + 1], Registers.Registers[index]);
        var kind = !IsFull(0) ? C3 | C0 : value.Kind switch
        {
            ExtendedKind.Unsupported => 0,
            ExtendedKind.QuietNaN or ExtendedKind.SignalingNaN => C0,
            ExtendedKind.Normal => C2,
            ExtendedKind.Infinity => C2 | C0,
            ExtendedKind.Zero => C3,
            _ => C3 | C2,
        };
        SetConditions(kind | (value.IsNegative ? C1 : 0), C0 | C1 | C2 | C3);
    }

    /// <summary>
    /// fnstenv and fnsave in their 32-bit format, the one used in 64-bit mode. The addresses of the last instruction
    /// and operand are for exception handlers, which nothing here can start; they read as zero.
    /// </summary>
    private bool StoreEnvironment(in Instruction i)
    {
        Span<byte> bytes = stackalloc byte[SaveBytes];
        bytes.Clear();
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, 0xFFFF_0000 | Registers.Control);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes[4..], 0xFFFF_0000 | Registers.Status);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes[8..], 0xFFFF_0000 | Tags());
        BinaryPrimitives.WriteUInt32LittleEndian(bytes[24..], 0xFFFF_0000);
        if (i.Mnemonic == Mnemonic.Fnstenv)
        {
            // It also masks all exceptions, as they already are.
            return TryWrite(i, bytes[..EnvironmentBytes]);
        }

        for (var n = 0; n < 8; n++)
        {
            var index = ((Top + n) & 7) * 2;
            BinaryPrimitives.WriteUInt64LittleEndian(bytes[(EnvironmentBytes + (n * 10))..], Registers.Registers[index]);
            BinaryPrimitives.WriteUInt16LittleEndian(bytes[(EnvironmentBytes + (n * 10) + 8)..], (ushort)Registers.Registers[index + 1]);
        }

        if (!TryWrite(i, bytes))
        {
            return false;
        }

        Reset();
        return true;
    }

    private bool LoadEnvironment(in Instruction i)
    {
        Span<byte> bytes = stackalloc byte[SaveBytes];
        var restore = i.Mnemonic == Mnemonic.Frstor;
        if (!TryRead(i, bytes[..(restore ? SaveBytes : EnvironmentBytes)]) || !TrySetControl(BinaryPrimitives.ReadUInt16LittleEndian(bytes)))
        {
            return false;
        }

        // Bits 7 and 15 say that an unmasked exception waits, which cannot be.
        Registers.Status = (ushort)(BinaryPrimitives.ReadUInt16LittleEndian(bytes[4..]) & 0x7F7F);
        var tags = BinaryPrimitives.ReadUInt16LittleEndian(bytes[8..]);
        Registers.Full = 0;
        for (var n = 0; n < 8; n++)
        {
            Registers.Full |= (ushort)((tags >> (n * 2) & 3) != 3 ? 1 << n : 0);
        }

        for (var n = 0; restore && n < 8; n++)
        {
            var index = ((Top + n) & 7) * 2;
            Registers.Registers[index] = BinaryPrimitives.ReadUInt64LittleEndian(bytes[(EnvironmentBytes + (n * 10))..]);
            Registers.Registers[index + 1] = BinaryPrimitives.ReadUInt16LittleEndian(bytes[(EnvironmentBytes + (n * 10) + 8)..]);
        }

        return true;
    }

    /// <summary>Two bits for each register: valid, zero, special or empty.</summary>
    private ushort Tags()
    {
        var tags = 0;
        for (var n = 0; n < 8; n++)
        {
            var value = new ExtendedNumber((ushort)Registers.Registers[(n * 2) + 1], Registers.Registers[n * 2]);
            var tag = (Registers.Full >> n & 1) == 0 ? 3 : value.Kind switch
            {
                ExtendedKind.Normal => 0,
                ExtendedKind.Zero => 1,
                _ => 2,
            };
            tags |= tag << (n * 2);
        }

        return (ushort)tags;
    }

    /// <summary>
    /// Guest code that unmasks an exception wants a signal for it, which does not exist here. Better to stop than to
    /// go on as if nothing had happened.
    /// </summary>
    private bool TrySetControl(ushort control)
    {
        if ((control & MaskedExceptions) != MaskedExceptions)
        {
            _failure = GuestExit.Unsupported;
            return false;
        }

        // Bit 6 always reads as 1; bits 7 and 13-15 do not exist.
        Registers.Control = (ushort)((control & 0x1F3F) | 0x40);
        return true;
    }

    private void Reset()
    {
        Registers.Control = X87State.Initial.Control;
        Registers.Status = 0;
        Registers.Full = 0;
    }

    /// <summary>A register or memory operand as a number.</summary>
    private bool TryOperand(in Instruction i, int operand, ref ExtendedMath math, out ExtendedNumber value, out bool missing)
    {
        missing = false;
        if (i.GetOpKind(operand) != OpKind.Memory)
        {
            var index = StackIndex(i, operand);
            missing = !IsFull(index);
            value = Read(index);
            return true;
        }

        value = default;
        Span<byte> bytes = stackalloc byte[10];
        bytes.Clear();
        var size = i.MemorySize.GetSize();
        if (!TryRead(i, bytes[..size]))
        {
            return false;
        }

        var bits = BinaryPrimitives.ReadUInt64LittleEndian(bytes);
        value = i.MemorySize switch
        {
            MemorySize.Float80 => new ExtendedNumber(BinaryPrimitives.ReadUInt16LittleEndian(bytes[8..]), bits),
            MemorySize.Float64 => math.FromDouble(bits),
            MemorySize.Float32 => math.FromSingle((uint)bits),
            _ => ExtendedNumber.FromInteger((long)bits << (64 - (size * 8)) >> (64 - (size * 8))),
        };
        return true;
    }

    private bool IsMet(Mnemonic mnemonic)
    {
        var flags = _state->Flags;
        var (carry, parity, zero) = ((flags & 0x01) != 0, (flags & 0x04) != 0, (flags & 0x40) != 0);
        return mnemonic switch
        {
            Mnemonic.Fcmovb => carry,
            Mnemonic.Fcmovnb => !carry,
            Mnemonic.Fcmove => zero,
            Mnemonic.Fcmovne => !zero,
            Mnemonic.Fcmovbe => carry || zero,
            Mnemonic.Fcmovnbe => !carry && !zero,
            Mnemonic.Fcmovu => parity,
            _ => !parity,
        };
    }

    // The register stack

    private static int StackIndex(in Instruction i, int operand) => i.GetOpRegister(operand) - Register.ST0;

    private int Bit(int index) => 1 << ((Top + index) & 7);

    private bool IsFull(int index) => (Registers.Full & Bit(index)) != 0;

    /// <summary>ST(index), or the indefinite value if that is empty.</summary>
    private ExtendedNumber Read(int index)
    {
        var at = ((Top + index) & 7) * 2;
        return IsFull(index) ? new((ushort)Registers.Registers[at + 1], Registers.Registers[at]) : ExtendedNumber.Indefinite;
    }

    private void Write(int index, ExtendedNumber value)
    {
        var at = ((Top + index) & 7) * 2;
        Registers.Registers[at] = value.Significand;
        Registers.Registers[at + 1] = value.Head;
        Registers.Full |= (ushort)Bit(index);
    }

    private void Move(int by) => Registers.Status = (ushort)((Registers.Status & ~(7 << 11)) | ((Top + by) & 7) << 11);

    private void Push(ExtendedNumber value, int flags, bool missing = false)
    {
        Finish(flags, missing);
        if (missing)
        {
            value = ExtendedNumber.Indefinite;
        }

        Move(-1);
        if (IsFull(0))
        {
            // Overflow, which C1 tells from underflow.
            Registers.Status |= StackFault | ExtendedMath.Invalid | C1;
            value = ExtendedNumber.Indefinite;
        }

        Write(0, value);
    }

    private void PushConstant(ushort head, ulong below, bool nearestIsAbove)
    {
        var up = (ExtendedRounding)(Registers.Control >> 10 & 3) switch
        {
            ExtendedRounding.Nearest => nearestIsAbove,
            ExtendedRounding.Up => true,
            _ => false,
        };
        Push(new(head, below + (up ? 1ul : 0)), 0);
    }

    private void Pop()
    {
        Registers.Full &= (ushort)~Bit(0);
        Move(1);
    }

    /// <summary>Notes what an instruction raised. C1 is only ever about the last one.</summary>
    private void Finish(int flags, bool missing = false) =>
        Registers.Status = (ushort)((Registers.Status & ~C1) | (missing ? flags & ~C1 | StackFault | ExtendedMath.Invalid : flags));

    private void SetConditions(int set, int among) => Registers.Status = (ushort)((Registers.Status & ~among) | set);

    // Guest memory

    private bool StoreWord(in Instruction i, ushort value)
    {
        Span<byte> bytes = stackalloc byte[2];
        BinaryPrimitives.WriteUInt16LittleEndian(bytes, value);
        return TryWrite(i, bytes);
    }

    private bool TryRead(in Instruction i, Span<byte> bytes) => ManagedCode.TryRead(i, _state, _thread, bytes);

    private bool TryWrite(in Instruction i, ReadOnlySpan<byte> bytes) => ManagedCode.TryWrite(i, _state, _thread, bytes);
}
