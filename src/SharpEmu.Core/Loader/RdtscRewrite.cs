// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.Intrinsics.X86;
using Iced.Intel;
using SharpEmu.Libs.Kernel;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Core.Loader;

internal static class RdtscRewrite
{
    // The expansion emits RORX and MULX (BMI2) so it leaves EFLAGS alone, as RDTSC does. Without BMI2 in CPUID there
    // is no rewrite: the multiplier is 0 (KernelRuntimeCompatExports logs a WARN), titles read the host counter and
    // sceKernelGetTscFrequency reports its rate, the same pairing as SHARPEMU_GUEST_TSC=0. Rosetta 2 does not report
    // BMI2 unless the process starts with ROSETTA_ADVERTISE_AVX=1.
    internal static ulong Multiplier { get; } =
        KernelRuntimeCompatExports.HostTscIsRdtsc && Bmi2.X64.IsSupported ? KernelRuntimeCompatExports.GuestTscMultiplier : 0;

    /// <summary>
    /// Whether CPUID reports RDTSCP (leaf 8000_0001h, EDX bit 27). Without it a rewritten or trapped RDTSCP reads
    /// RDTSC and reports TSC_AUX 0 instead of executing an instruction the host would fault on. Rosetta 2 reports and
    /// executes it (with TSC_AUX 0xAAAAAAAB).
    /// </summary>
    internal static bool HostHasRdtscp { get; } = DetectHostRdtscp();

    internal static bool DetectHostRdtscp()
    {
        if (!X86Base.IsSupported)
        {
            return false;
        }

        var maximumExtendedLeaf = unchecked((uint)X86Base.CpuId(unchecked((int)0x8000_0000), 0).Eax);
        return maximumExtendedLeaf >= 0x8000_0001 &&
            (unchecked((uint)X86Base.CpuId(unchecked((int)0x8000_0001), 0).Edx) & (1u << 27)) != 0;
    }

    internal static bool IsRequired => Multiplier != 0;

    internal const int MaximumExpansionBytes = 64;

    internal static bool CanRewrite(in Instruction instruction) =>
        instruction.Code is Code.Rdtsc or Code.Rdtscp;

    internal static IList<Instruction> Expand(IList<Instruction> instructions) => Expand(instructions, Multiplier);

    internal static IList<Instruction> Expand(IList<Instruction> instructions, ulong multiplier) =>
        Expand(instructions, multiplier, HostHasRdtscp);

    internal static IList<Instruction> Expand(IList<Instruction> instructions, ulong multiplier, bool hostHasRdtscp)
    {
        var expanded = new List<Instruction>(instructions.Count);
        foreach (var instruction in instructions)
        {
            if (!CanRewrite(instruction))
            {
                expanded.Add(instruction);
                continue;
            }

            var assembler = new Assembler(64);
            EmitExpansion(assembler, instruction, multiplier, hostHasRdtscp);
            var first = true;
            ulong generatedIp = 0xFFFB_0000_0000_0000UL + ((instruction.IP & 0xFFFF_FFFF) << 12);
            foreach (var generated in assembler.Instructions)
            {
                var copy = generated;
                copy.IP = first ? instruction.IP : generatedIp++;
                first = false;
                expanded.Add(copy);
            }
        }

        return expanded;
    }

    internal static void EmitExpansion(Assembler a, in Instruction instruction, ulong multiplier) =>
        EmitExpansion(a, instruction, multiplier, HostHasRdtscp);

    internal static void EmitExpansion(Assembler a, in Instruction instruction, ulong multiplier, bool hostHasRdtscp)
    {
        if (instruction.Code == Code.Rdtscp && hostHasRdtscp)
        {
            a.rdtscp();
        }
        else if (instruction.Code == Code.Rdtscp)
        {
            // RDTSC, then TSC_AUX 0 in RCX; MOV, not XOR, keeps EFLAGS as RDTSCP does.
            a.rdtsc();
            a.mov(ecx, 0);
        }
        else
        {
            a.rdtsc();
        }

        a.rorx(rdx, rdx, 32);
        a.lea(rax, __[rax + rdx]);
        a.mov(rdx, multiplier);
        a.mulx(rdx, rax, rax);
        a.rorx(rax, rax, 32);
        a.mov(eax, eax);
        a.mov(edx, edx);
    }
}
