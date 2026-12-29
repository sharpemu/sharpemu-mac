// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using System.Runtime.InteropServices;
using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>The string comparisons of SSE4.2: pcmpestri, pcmpestrm, pcmpistri and pcmpistrm.</summary>
internal static unsafe class TextCompare
{
    public static bool Supports(in Instruction i) => HasImplicitLengths(i) || ReturnsIndex(i) || i.Mnemonic is Mnemonic.Pcmpestrm or
        Mnemonic.Pcmpestrm64 or Mnemonic.Vpcmpestrm or Mnemonic.Vpcmpestrm64;

    /// <summary>The strings end at the first zero, and not where rax and rdx say.</summary>
    private static bool HasImplicitLengths(in Instruction i) => i.Mnemonic is Mnemonic.Pcmpistri or Mnemonic.Pcmpistrm or
        Mnemonic.Vpcmpistri or Mnemonic.Vpcmpistrm;

    /// <summary>The result goes to ecx, and not to xmm0 as a mask.</summary>
    private static bool ReturnsIndex(in Instruction i) => i.Mnemonic is Mnemonic.Pcmpestri or Mnemonic.Pcmpestri64 or
        Mnemonic.Pcmpistri or Mnemonic.Vpcmpestri or Mnemonic.Vpcmpestri64 or Mnemonic.Vpcmpistri;

    public static bool TryExecute(in Instruction i, GuestState* state, GuestFaults.Record* thread, out GuestExit failure)
    {
        failure = GuestExit.MemoryFault;
        Span<byte> first = stackalloc byte[16];
        Span<byte> second = stackalloc byte[16];
        ReadRegister(state, i.Op0Register, first);
        if (i.Op1Kind == OpKind.Memory)
        {
            if (!ManagedCode.TryRead(i, state, thread, second))
            {
                return false;
            }
        }
        else
        {
            ReadRegister(state, i.Op1Register, second);
        }

        int control = i.Immediate8;
        var count = (control & 1) != 0 ? 8 : 16;
        Span<int> a = stackalloc int[16];
        Span<int> b = stackalloc int[16];
        Widen(first, a, control);
        Widen(second, b, control);
        int lengthA;
        int lengthB;
        if (HasImplicitLengths(i))
        {
            lengthA = LengthOf(a[..count]);
            lengthB = LengthOf(b[..count]);
        }
        else
        {
            var is64 = i.Mnemonic is Mnemonic.Pcmpestri64 or Mnemonic.Pcmpestrm64 or Mnemonic.Vpcmpestri64 or Mnemonic.Vpcmpestrm64;
            lengthA = LengthOf(state->Gpr[0], is64, count);
            lengthB = LengthOf(state->Gpr[2], is64, count);
        }

        var result = Aggregate(a[..count], b[..count], lengthA, lengthB, control >> 2 & 3);
        if ((control & 0x10) != 0)
        {
            // Negative polarity, for all elements or for those of the second string.
            result ^= (1 << ((control & 0x20) != 0 ? lengthB : count)) - 1;
        }

        // CF, ZF, SF and OF; AF and PF are cleared.
        state->Flags = (result != 0 ? 0x001u : 0) | (lengthB < count ? 0x040u : 0) | (lengthA < count ? 0x080u : 0) |
            ((result & 1) != 0 ? 0x800u : 0);
        if (ReturnsIndex(i))
        {
            state->Gpr[1] = (ulong)(result == 0 ? count :
                (control & 0x40) != 0 ? BitOperations.Log2((uint)result) : BitOperations.TrailingZeroCount(result));
            return true;
        }

        first.Clear();
        if ((control & 0x40) == 0)
        {
            MemoryMarshal.Write(first, result);
        }
        else
        {
            for (var n = 0; n < 16; n++)
            {
                first[n] = (result >> (n * count / 16) & 1) != 0 ? (byte)0xFF : (byte)0;
            }
        }

        state->Lower[0] = MemoryMarshal.Read<ulong>(first);
        state->Lower[1] = MemoryMarshal.Read<ulong>(first[8..]);
        if (i.Encoding == EncodingKind.VEX)
        {
            state->Upper[0] = 0;
            state->Upper[1] = 0;
        }

        return true;
    }

    /// <summary>One bit for each element of the second string. Elements past the end of a string are invalid.</summary>
    private static int Aggregate(ReadOnlySpan<int> a, ReadOnlySpan<int> b, int lengthA, int lengthB, int operation)
    {
        var result = 0;
        for (var j = 0; j < b.Length; j++)
        {
            var found = false;
            switch (operation)
            {
                case 0: // Is it one of the characters in a?
                    found = j < lengthB && a[..lengthA].Contains(b[j]);
                    break;
                case 1: // Is it within one of the ranges in a?
                    for (var n = 0; j < lengthB && n + 1 < lengthA; n += 2)
                    {
                        found |= b[j] >= a[n] && b[j] <= a[n + 1];
                    }

                    break;
                case 2: // Is it the same in both strings?
                    found = j < lengthA && j < lengthB ? a[j] == b[j] : j >= lengthA && j >= lengthB;
                    break;
                default: // Does a begin here, as far as can be seen?
                    found = true;
                    for (var n = 0; n < lengthA && j + n < b.Length; n++)
                    {
                        found &= j + n < lengthB && a[n] == b[j + n];
                    }

                    break;
            }

            result |= found ? 1 << j : 0;
        }

        return result;
    }

    private static void ReadRegister(GuestState* state, Register register, Span<byte> bytes)
    {
        var index = (register - Register.XMM0) * 2;
        MemoryMarshal.Write(bytes, state->Lower[index]);
        MemoryMarshal.Write(bytes[8..], state->Lower[index + 1]);
    }

    private static void Widen(ReadOnlySpan<byte> bytes, Span<int> elements, int control)
    {
        for (var n = 0; n < ((control & 1) != 0 ? 8 : 16); n++)
        {
            elements[n] = (control & 3) switch
            {
                0 => bytes[n],
                1 => MemoryMarshal.Read<ushort>(bytes[(n * 2)..]),
                2 => (sbyte)bytes[n],
                _ => MemoryMarshal.Read<short>(bytes[(n * 2)..]),
            };
        }
    }

    /// <summary>Up to the first zero.</summary>
    private static int LengthOf(ReadOnlySpan<int> elements) => elements.IndexOf(0) is >= 0 and var end ? end : elements.Length;

    /// <summary>The absolute value of a register, up to a whole vector.</summary>
    private static int LengthOf(ulong register, bool is64, int count)
    {
        var value = is64 ? (long)register : (int)register;
        return (int)Math.Min(value < 0 ? 0ul - (ulong)value : (ulong)value, (ulong)count);
    }
}
