// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Security.Cryptography;
using Iced.Intel;
using SharpEmu.Cpu.Translation;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Core.Cpu;

/// <summary>
/// Answers the instructions that ask the CPU about itself, for translated guest code. Under Rosetta the guest gets
/// Rosetta's answers; here it gets those of the console's Zen 2.
/// </summary>
internal static unsafe class ConsoleCpu
{
    private const int Rax = 0, Rcx = 1, Rdx = 2, Rbx = 3;

    // Family 17h, model 47h, stepping 0.
    private const uint Signature = 0x0084_0F70;
    private const uint LogicalProcessors = 16;

    // CLFLUSH works on 8 quadwords.
    private const uint BrandClflushCount = (LogicalProcessors << 16) | (8 << 8);

    // SSE3, PCLMULQDQ, MONITOR, SSSE3, FMA, CMPXCHG16B, SSE4.1, SSE4.2, MOVBE, POPCNT, AES, XSAVE, OSXSAVE, AVX, F16C, RDRAND.
    private const uint Leaf1Ecx = 0x7ED8_320B;
    private const uint Leaf1Edx = 0x178B_FBFF;

    // FSGSBASE, BMI1, AVX2, SMEP, BMI2, CQM, PQE, RDSEED, ADX, SMAP, CLFLUSHOPT, CLWB, SHA.
    private const uint Leaf7Ebx = 0x219C_91A9;
    private const uint Leaf7Ecx = 0x0040_0004;

    // SSE4a, ABM, misaligned SSE, prefetch, topology, MWAITX.
    private const uint Extended1Ecx = 0x75C2_37FF;
    private const uint Extended1Edx = 0x2FD3_FBFF;
    private const uint InvariantTsc = 1 << 8;
    private const uint HighestLeaf = 0x10;
    private const uint HighestExtendedLeaf = 0x8000_0020;

    /// <summary>x87, SSE and AVX state.</summary>
    private const uint EnabledState = 0b111;

    // Legacy area, header and the upper halves.
    private const uint StateBytes = 512 + 64 + 256;

    /// <summary>Carries out the instruction at Rip and moves Rip behind it. False means that it is none of these.</summary>
    public static bool TryExecute(GuestState* state, in Instruction instruction)
    {
        switch (instruction.Mnemonic)
        {
            case Mnemonic.Cpuid:
                var (eax, ebx, ecx, edx) = Identify((uint)state->Gpr[Rax], (uint)state->Gpr[Rcx]);
                state->Gpr[Rax] = eax;
                state->Gpr[Rbx] = ebx;
                state->Gpr[Rcx] = ecx;
                state->Gpr[Rdx] = edx;
                break;
            case Mnemonic.Xgetbv when (uint)state->Gpr[Rcx] == 0:
                SetPair(state, EnabledState);
                break;
            case Mnemonic.Rdtsc:
                SetPair(state, KernelRuntimeCompatExports.ReadTscCounter());
                break;
            case Mnemonic.Rdtscp:
                SetPair(state, KernelRuntimeCompatExports.ReadTscCounter());
                state->Gpr[Rcx] = KernelSystemInfoExports.CurrentGuestCpu();
                break;
            case Mnemonic.Rdpru when (uint)state->Gpr[Rcx] <= 1:
                // MPERF and APERF: a console whose clock never changes counts both at the rate of the TSC.
                SetPair(state, KernelRuntimeCompatExports.ReadTscCounter());
                break;
            case Mnemonic.Rdpid:
                SetRegister(state, instruction.Op0Register, KernelSystemInfoExports.CurrentGuestCpu());
                break;
            case Mnemonic.Rdrand or Mnemonic.Rdseed:
                ulong random;
                RandomNumberGenerator.Fill(new Span<byte>(&random, sizeof(ulong)));
                SetRegister(state, instruction.Op0Register, random);

                // Carry: there was a random number. The other flags are 0.
                state->Flags = 1;
                break;
            default:
                return false;
        }

        state->Rip = instruction.NextIP;
        return true;
    }

    internal static (uint Eax, uint Ebx, uint Ecx, uint Edx) Identify(uint leaf, uint subleaf) => leaf switch
    {
        // "AuthenticAMD"
        0 => (HighestLeaf, 0x6874_7541, 0x444D_4163, 0x6974_6E65),
        0x8000_0000 => (HighestExtendedLeaf, 0x6874_7541, 0x444D_4163, 0x6974_6E65),
        1 => (Signature, BrandClflushCount, Leaf1Ecx, Leaf1Edx),
        7 when subleaf == 0 => (0, Leaf7Ebx, Leaf7Ecx, 0),
        0xD when subleaf == 0 => (EnabledState, StateBytes, StateBytes, 0),
        0xD when subleaf == 2 => (256, 512 + 64, 0, 0),
        0x8000_0001 => (Signature, 0, Extended1Ecx, Extended1Edx),

        // L1: 32 KiB each, 8 ways, 64-byte lines. L2: 512 KiB, 8 ways. L3: 4 MiB for each group of four cores, 16 ways.
        0x8000_0005 => (0xFF40_FF40, 0xFF40_FF40, 0x2008_0140, 0x2008_0140),
        0x8000_0006 => (0x4800_6400, 0x6800_6400, 0x0200_6140, 0x0040_9140),
        0x8000_0007 => (0, 0, 0, InvariantTsc),

        // 48-bit addresses, and one less than the number of threads.
        0x8000_0008 => (0x3030, 0, LogicalProcessors - 1, 0),
        _ => default,
    };

    private static void SetPair(GuestState* state, ulong value)
    {
        state->Gpr[Rax] = (uint)value;
        state->Gpr[Rdx] = value >> 32;
    }

    private static void SetRegister(GuestState* state, Register register, ulong value)
    {
        ref var target = ref state->Gpr[register.GetFullRegister() - Register.RAX];
        target = register.GetSize() switch
        {
            2 => (target & ~0xFFFFul) | (ushort)value,
            4 => (uint)value,
            _ => value,
        };
    }
}
