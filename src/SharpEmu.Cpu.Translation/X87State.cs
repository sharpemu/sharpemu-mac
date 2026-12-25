// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Cpu.Translation;

/// <summary>The x87 part of a thread's registers.</summary>
[StructLayout(LayoutKind.Sequential)]
public unsafe struct X87State
{
    /// <summary>The eight registers by number, not by distance from the top: a significand, then sign and exponent.</summary>
    public fixed ulong Registers[16];

    /// <summary>The control word: masked exceptions, precision and rounding.</summary>
    public ushort Control;

    /// <summary>The status word, whose bits 11-13 are the number of ST(0).</summary>
    public ushort Status;

    /// <summary>One bit for each register that holds something.</summary>
    public ushort Full;

    /// <summary>What fninit gives, and a new process: everything masked, 64-bit precision, no register in use.</summary>
    public static X87State Initial => new() { Control = 0x037F };
}
