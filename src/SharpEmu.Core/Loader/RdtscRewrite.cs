// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.Intrinsics.X86;
using Iced.Intel;
using SharpEmu.Core.Cpu.Native.Platform;
using SharpEmu.Libs.Kernel;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Core.Loader;

internal static class RdtscRewrite
{
    // The expansion emits RORX and MULX (BMI2) so it leaves EFLAGS alone, as RDTSC does. The host must execute them:
    // CPUID says so, or the host package ran them (Rosetta 2 executes them without reporting BMI2). Otherwise there is
    // no rewrite: the multiplier is 0 (KernelRuntimeCompatExports logs a WARN with the evidence), titles read the host
    // counter and sceKernelGetTscFrequency reports its rate, the same pairing as SHARPEMU_GUEST_TSC=0.
    internal static ulong Multiplier { get; } =
        KernelRuntimeCompatExports.HostTscIsRdtsc && KernelRuntimeCompatExports.HostExecutesTscScaling
            ? KernelRuntimeCompatExports.GuestTscMultiplier
            : 0;

    /// <summary>Where a rewritten RDTSCP's TSC_AUX (ECX) comes from.</summary>
    internal enum TscAuxSource
    {
        /// <summary>The host RDTSCP: its TSC_AUX is a CPU number, as the console's (upstream passes it through).</summary>
        HostRdtscp,

        /// <summary>
        /// <c>mov rcx, gs:[key * 8]</c>: a per-thread TLS key holding the guest-visible CPU number
        /// (<see cref="KernelSystemInfoExports.GetCurrentCpu"/>), published with the thread's fast-path block. Used where
        /// the host's TSC_AUX is no CPU number (Rosetta 2: 0xAAAAAAAB) or RDTSCP is missing, on gs-indexed TLS hosts.
        /// A thread with nothing published reads CPU 0.
        /// </summary>
        ThreadKey,

        /// <summary>CPU 0, a constant: no usable host TSC_AUX and no gs-indexed TLS key.</summary>
        Zero,
    }

    private static readonly Lazy<(TscAuxSource Source, uint Key)> LazyAux = new(ResolveAuxSource);

    internal static TscAuxSource AuxSource => LazyAux.Value.Source;

    internal static uint AuxKey => LazyAux.Value.Key;

    private static (TscAuxSource, uint) ResolveAuxSource()
    {
        if (HostHasRdtscp && KernelRuntimeCompatExports.HostTscAuxIsCpuNumber)
        {
            return (TscAuxSource.HostRdtscp, uint.MaxValue);
        }

        if (DirectExecutionPlatform.IsRegistered)
        {
            var platform = DirectExecutionPlatform.Current;
            var capabilities = platform.Capabilities;
            if ((capabilities & DirectExecutionCapabilities.EmittedTlsFastPath) != 0 &&
                (capabilities & DirectExecutionCapabilities.EmittedThreadBlockTlsSlots) == 0)
            {
                var key = platform.AllocateTlsSlot();
                if (key != uint.MaxValue)
                {
                    Console.Error.WriteLine(
                        $"[LOADER][INFO] Guest RDTSCP TSC_AUX: the guest CPU number from TLS key {key} (host TSC_AUX is no CPU number).");
                    return (TscAuxSource.ThreadKey, key);
                }
            }
        }

        Console.Error.WriteLine("[LOADER][WARN] Guest RDTSCP TSC_AUX: CPU 0 for every thread (no usable host TSC_AUX, no TLS key).");
        return (TscAuxSource.Zero, uint.MaxValue);
    }

    /// <summary>The TSC_AUX a trapped RDTSCP reports when the host's is no CPU number: the guest CPU number.</summary>
    internal static uint GuestTscAux() => (uint)KernelSystemInfoExports.GetCurrentCpu();

    /// <summary>Publishes the calling thread's guest CPU number in <see cref="AuxKey"/> (no-op unless it is used).</summary>
    internal static void PublishThreadTscAux(Func<uint, nint, bool> setTlsValue)
    {
        if (Multiplier != 0 && AuxSource == TscAuxSource.ThreadKey)
        {
            _ = setTlsValue(AuxKey, (nint)GuestTscAux());
        }
    }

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
        Expand(instructions, multiplier, AuxSource, AuxKey);

    internal static IList<Instruction> Expand(IList<Instruction> instructions, ulong multiplier, bool hostHasRdtscp) =>
        Expand(instructions, multiplier, hostHasRdtscp ? TscAuxSource.HostRdtscp : TscAuxSource.Zero, uint.MaxValue);

    internal static IList<Instruction> Expand(IList<Instruction> instructions, ulong multiplier, TscAuxSource auxSource, uint auxKey)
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
            EmitExpansion(assembler, instruction, multiplier, auxSource, auxKey);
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
        EmitExpansion(a, instruction, multiplier, AuxSource, AuxKey);

    internal static void EmitExpansion(Assembler a, in Instruction instruction, ulong multiplier, TscAuxSource auxSource, uint auxKey)
    {
        if (instruction.Code == Code.Rdtscp && auxSource == TscAuxSource.HostRdtscp)
        {
            a.rdtscp();
        }
        else if (instruction.Code == Code.Rdtscp && auxSource == TscAuxSource.ThreadKey)
        {
            // RDTSC, then the guest CPU number from the thread's TLS key: one load, EFLAGS kept as RDTSCP keeps them.
            a.rdtsc();
            a.AddInstruction(Instruction.Create(Code.Mov_r64_rm64, Register.RCX,
                new MemoryOperand(Register.None, Register.None, 1, checked((long)auxKey * 8), 4, false, Register.GS)));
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
