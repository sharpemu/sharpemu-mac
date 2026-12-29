// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Cpu.Translation.Tests;

/// <summary>Keeps the list of what the translator does not do honest.</summary>
public sealed class InstructionSetTests(ITestOutputHelper output)
{
    /// <summary>What a PS5's CPU, a Zen 2, can run outside the kernel.</summary>
    private static readonly HashSet<CpuidFeature> Console =
    [
        CpuidFeature.INTEL8086, CpuidFeature.INTEL186, CpuidFeature.INTEL286, CpuidFeature.INTEL386, CpuidFeature.INTEL486, CpuidFeature.X64,
        CpuidFeature.ADX, CpuidFeature.AES, CpuidFeature.AVX, CpuidFeature.AVX2, CpuidFeature.BMI1, CpuidFeature.BMI2, CpuidFeature.CLFLUSHOPT,
        CpuidFeature.CLFSH, CpuidFeature.CLWB, CpuidFeature.CLZERO, CpuidFeature.CMOV, CpuidFeature.CMPXCHG16B, CpuidFeature.CPUID,
        CpuidFeature.CX8, CpuidFeature.F16C, CpuidFeature.FMA, CpuidFeature.FPU, CpuidFeature.FPU287, CpuidFeature.FPU387, CpuidFeature.FSGSBASE,
        CpuidFeature.FXSR, CpuidFeature.LZCNT, CpuidFeature.MMX, CpuidFeature.MONITORX, CpuidFeature.MOVBE, CpuidFeature.MULTIBYTENOP,
        CpuidFeature.PAUSE, CpuidFeature.PCLMULQDQ, CpuidFeature.POPCNT, CpuidFeature.PREFETCHW, CpuidFeature.RDPID, CpuidFeature.RDPRU,
        CpuidFeature.RDRAND, CpuidFeature.RDSEED, CpuidFeature.RDTSCP, CpuidFeature.SHA, CpuidFeature.SSE, CpuidFeature.SSE2, CpuidFeature.SSE3,
        CpuidFeature.SSE4_1, CpuidFeature.SSE4_2, CpuidFeature.SSE4A, CpuidFeature.SSSE3, CpuidFeature.SYSCALL, CpuidFeature.TSC,
        CpuidFeature.XSAVE, CpuidFeature.XSAVEC, CpuidFeature.XSAVEOPT,
    ];

    /// <summary>
    /// Refused, so a guest that reaches one stops there with <see cref="GuestExit.Unsupported"/>. MMX is not listed:
    /// all of it is refused.
    /// </summary>
    private static readonly string[] Refused =
    [
        // The result is undefined.
        "Bswap_r16",

        // Branches and frames with an operand-size prefix, which cut rip or rsp to 16 bits.
        .. Words("""
            Call_rel16 Call_rm16 Enterw_imm16_imm8 Ja_rel16 Ja_rel8_16 Jae_rel16 Jae_rel8_16 Jb_rel16 Jb_rel8_16 Jbe_rel16 Jbe_rel8_16
            Je_rel16 Je_rel8_16 Jecxz_rel8_16 Jg_rel16 Jg_rel8_16 Jge_rel16 Jge_rel8_16 Jl_rel16 Jl_rel8_16 Jle_rel16 Jle_rel8_16 Jmp_rel16
            Jmp_rel8_16 Jmp_rm16 Jne_rel16 Jne_rel8_16 Jno_rel16 Jno_rel8_16 Jnp_rel16 Jnp_rel8_16 Jns_rel16 Jns_rel8_16 Jo_rel16 Jo_rel8_16
            Jp_rel16 Jp_rel8_16 Jrcxz_rel8_16 Js_rel16 Js_rel8_16 Leavew Loop_rel8_16_ECX Loop_rel8_16_RCX Loope_rel8_16_ECX Loope_rel8_16_RCX
            Loopne_rel8_16_ECX Loopne_rel8_16_RCX Popfw Pushfw Retnw Retnw_imm16
            """),

        // Far transfers, segment registers and descriptor tables.
        .. Words("""
            Call_m1616 Call_m1632 Call_m1664 Iretd Iretq Iretw Jmp_m1616 Jmp_m1632 Jmp_m1664 Lar_r16_rm16 Lar_r32_r32m16 Lar_r64_r64m16
            Lfs_r16_m1616 Lfs_r32_m1632 Lfs_r64_m1664 Lgs_r16_m1616 Lgs_r32_m1632 Lgs_r64_m1664 Lsl_r16_rm16 Lsl_r32_r32m16 Lsl_r64_r64m16
            Lss_r16_m1616 Lss_r32_m1632 Lss_r64_m1664 Mov_Sreg_r32m16 Mov_Sreg_r64m16 Mov_Sreg_rm16 Mov_r32m16_Sreg Mov_r64m16_Sreg
            Mov_rm16_Sreg Popq_FS Popq_GS Popw_FS Popw_GS Pushq_FS Pushq_GS Pushw_FS Pushw_GS Retfd Retfd_imm16 Retfq Retfq_imm16 Retfw
            Retfw_imm16 Sgdt_m1664 Sidt_m1664 Sldt_r32m16 Sldt_r64m16 Sldt_rm16 Smsw_r32m16 Smsw_r64m16 Smsw_rm16 Str_r32m16 Str_r64m16
            Str_rm16 Verr_r32m16 Verr_r64m16 Verr_rm16 Verw_r32m16 Verw_r64m16 Verw_rm16
            """),

        // x87: the transcendental functions, packed decimals and the 16-bit environment.
        .. Words("""
            F2xm1 Fbld_m80bcd Fbstp_m80bcd Fcos Fldenv_m14byte Fnsave_m94byte Fnstenv_m14byte Fpatan Fptan Frstor_m94byte Fsin Fsincos
            Fstpnce_sti Fyl2x Fyl2xp1
            """),

        // Saving all vector registers at once.
        .. Words("""
            Xrstor64_mem Xrstor_mem Xsave64_mem Xsave_mem Xsavec64_mem Xsavec_mem Xsaveopt64_mem Xsaveopt_mem
            """),
    ];

    private static string[] Words(string text) => text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);

    [Fact]
    public void OnlyTheListedInstructionsAreRefused()
    {
        var refused = new SortedSet<string>(StringComparer.Ordinal);
        foreach (var code in Enum.GetValues<Code>().Distinct())
        {
            // Fwait: two instructions that an assembler writes as one.
            var info = code.ToOpCode();
            if (!info.IsInstruction || !info.Mode64 || !info.Cpl3 || info.IsPrivileged || info.IsInputOutput || info.IsReservedNop || info.Fwait ||
                info.DecoderOption != DecoderOptions.None || info.Encoding is not (EncodingKind.Legacy or EncodingKind.VEX) ||
                !code.CpuidFeatures().All(Console.Contains))
            {
                continue;
            }

            var (register, memory) = Support(code);
            if (UsesMmx(info))
            {
                Assert.True(register != true && memory != true, $"{code} runs: list the rest of MMX.");
            }
            else if (register != true && memory != true)
            {
                refused.Add(code.ToString());
            }
            else if (register == false || memory == false)
            {
                refused.Add($"{code}({(memory == false ? "memory" : "register")})");
            }
        }

        output.WriteLine(string.Join(' ', refused));
        Assert.Equal(Refused.Order(StringComparer.Ordinal), refused);
    }

    private static bool UsesMmx(OpCodeInfo info) => info.Code.CpuidFeatures().Contains(CpuidFeature.MMX) ||
        Enumerable.Range(0, info.OpCount).Any(n => info.GetOpKind(n).ToString().StartsWith("mm_", StringComparison.Ordinal));

    /// <summary>Whether the forms without and with a memory operand run, or null if there is no such form.</summary>
    private static (bool? Register, bool? Memory) Support(Code code)
    {
        (bool? register, bool? memory) = (null, null);
        for (var attempt = 0; attempt < 64; attempt++)
        {
            if (Create(code, new Random(attempt)) is not { } instruction)
            {
                continue;
            }

            var supported = RegionTranslator.Supports(instruction);
            if (Enumerable.Range(0, instruction.OpCount).Any(n => instruction.GetOpKind(n) == OpKind.Memory))
            {
                memory = memory == true || supported;
            }
            else
            {
                register = register == true || supported;
            }
        }

        return (register, memory);
    }

    private static Instruction? Create(Code code, Random random)
    {
        if (RandomPrograms.TryCreate(code, random, out var instruction))
        {
            return instruction;
        }

        instruction = new Instruction { Code = code };
        var info = code.ToOpCode();
        for (var n = 0; n < info.OpCount; n++)
        {
            var kind = info.GetOpKind(n);
            var name = kind.ToString();
            if (kind is OpCodeOperandKind.br64_1 or OpCodeOperandKind.br64_4)
            {
                return Instruction.CreateBranch(code, 0x1000);
            }

            var (register, operand) = name switch
            {
                "mem_offs" => (Register.None, OpKind.Memory),
                "seg_rSI" => (Register.None, OpKind.MemorySegRSI),
                "seg_rDI" => (Register.None, OpKind.MemorySegRDI),
                "es_rDI" => (Register.None, OpKind.MemoryESRDI),
                "seg_rBX_al" => (Register.None, OpKind.Memory),
                _ when name.StartsWith("mem", StringComparison.Ordinal) => (Register.None, OpKind.Memory),
                _ when name.EndsWith("_or_mem", StringComparison.Ordinal) && random.Next(2) == 0 => (Register.None, OpKind.Memory),
                _ when name.StartsWith("imm8", StringComparison.Ordinal) => (Register.None, OpKind.Immediate8),
                _ when name.StartsWith("imm16", StringComparison.Ordinal) => (Register.None, OpKind.Immediate16),
                _ when name.StartsWith("imm32", StringComparison.Ordinal) => (Register.None, OpKind.Immediate32),
                _ => (Enum.TryParse<Register>(name.Split('_')[0].Replace("st0", "ST0", StringComparison.Ordinal), true, out var named) ? named : name.Split('_')[0] switch
                {
                    "r8" => Register.BL,
                    "r16" => Register.BX,
                    "r32" => Register.EBX,
                    "r64" => Register.RBX,
                    "mm" => Register.MM1,
                    "xmm" => Register.XMM1 + n,
                    "ymm" => Register.YMM1 + n,
                    "sti" => Register.ST1,
                    "seg" => Register.FS,
                    _ => Register.None,
                }, OpKind.Register),
            };
            if (operand == OpKind.Register && register == Register.None)
            {
                return null;
            }

            instruction.SetOpKind(n, operand);
            if (operand == OpKind.Register)
            {
                instruction.SetOpRegister(n, register);
            }
            else if (operand == OpKind.Memory)
            {
                instruction.MemoryBase = name == "seg_rBX_al" ? Register.RBX : Register.R15;
                instruction.MemoryDisplSize = 8;
                if (name.StartsWith("mem_vib", StringComparison.Ordinal))
                {
                    instruction.MemoryIndex = (name.EndsWith('y') ? Register.YMM7 : Register.XMM7);
                }
                else if (name == "seg_rBX_al")
                {
                    instruction.MemoryIndex = Register.AL;
                }
            }
        }

        return instruction;
    }
}
