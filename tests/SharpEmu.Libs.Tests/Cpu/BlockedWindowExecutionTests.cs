// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using Iced.Intel;
using SharpEmu.Core.Cpu;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Loader;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Fiber;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Tests.Kernel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// Guest code using addresses inside the window the host blocks, run natively with the real fault handler, each test
/// in a worker process of its own. The instruction cases run one site four times: on ordinary memory, in the window
/// (where it faults and is rewritten), in the window again and on ordinary memory again through the rewritten site.
/// All four must leave the same registers, flags, vector registers, memory and stack behind.
/// Plain arm64 `dotnet test` returns early: run these with the x64 SDK (docs/macos/testing.md).
/// </summary>
public sealed partial class BlockedWindowExecutionTests
{
    private static bool IsSupportedHost =>
        GuestExecution.IsAvailable && OperatingSystem.IsMacOS();

    private static bool IsWorker => string.Equals(
        Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.WorkerEnvironmentVariable), "1", StringComparison.Ordinal);

    private const string Completed = "[BLOCKED-WINDOW] completed";
    private const string WindowEndTaken = "[BLOCKED-WINDOW] the runtime has memory at the window's end";

    // Where the runtime's memory goes is random in every process, so another worker gets the window's end soon.
    private const int WorkersForAFreeWindowEnd = 20;

    private static Task InWorker(string method, Action<Guest> body, bool usesWindowEnd = false) =>
        InWorker(typeof(BlockedWindowExecutionTests), method, body, usesWindowEnd);

    /// <summary>Runs a test of another class in a worker process of its own, with the real fault handler installed.</summary>
    internal static Task WithFaultHandler(Type tests, string method, Action body) => InWorker(tests, method, _ => body());

    private static async Task InWorker(Type tests, string method, Action<Guest> body, bool usesWindowEnd = false)
    {
        if (!IsSupportedHost)
        {
            return;
        }

        if (IsWorker)
        {
            // On a host that maps the window the twins serve it all the same.
            GuestAddressWindow.EnabledOverride = true;
            if (usesWindowEnd && GuestExecution.WindowEndOwner is not null)
            {
                File.WriteAllText(Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.FaultWorkerReportVariable)!, WindowEndTaken);
                return;
            }

            using var guest = new Guest();
            body(guest);
            File.WriteAllText(Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.FaultWorkerReportVariable)!, Completed);
            return;
        }

        var report = Path.GetTempFileName();
        try
        {
            for (var worker = 1; ; worker++)
            {
                var result = await Gen5NativeReturnSmokeTests.RunIsolatedWorker(tests, method, report);
                Assert.True(result.Completed, result.Output);
                Assert.True(result.ExitCode == 0, result.Output);
                var outcome = File.ReadAllText(report);
                if (outcome == WindowEndTaken && worker < WorkersForAFreeWindowEnd)
                {
                    continue;
                }

                Assert.True(outcome == Completed, $"{outcome}\n{result.Output}");
                return;
            }
        }
        finally
        {
            File.Delete(report);
        }
    }

    [Fact]
    public Task EveryInstructionFormLeavesTheSameStateInTheWindowAsOutsideIt() =>
        InWorker(nameof(EveryInstructionFormLeavesTheSameStateInTheWindowAsOutsideIt), guest =>
        {
            var failures = new List<string>();
            var count = 0;
            foreach (var test in InstructionCases())
            {
                Console.Error.WriteLine($"[BLOCKED-WINDOW] {test.Name}");
                guest.RunCase(test, failures);
                count++;
            }

            Assert.True(count > 100);
            Assert.True(failures.Count == 0, string.Join('\n', failures));
            Assert.Equal(0, guest.Backend.WindowAccessCounters.Unpatched);
        });

    /// <summary>What Rosetta loses once is forgiven, a parity flag that is wrong each time is not.</summary>
    [Fact]
    public Task AParityFlagThatIsWrongEachTimeIsReported() =>
        InWorker(nameof(AParityFlagThatIsWrongEachTimeIsReported), guest =>
        {
            var failures = new List<string>();
            guest.RunCase(new Case("mov rax, [rbx], and PF changed in the window", (c, target) =>
            {
                c.mov(rax, __qword_ptr[rbx]);
                if (GuestAddressWindow.Contains(target))
                {
                    c.movq(xmm9, rax);
                    c.lahf();
                    c.xor(ah, 4);
                    c.sahf();
                    c.movq(rax, xmm9);
                }
            })
            { PerAddress = true }, failures);
            Assert.Equal(2, failures.Count);
            Assert.All(failures, failure => Assert.Contains("flags 0x", failure));
        });

    private sealed record Case(string Name, Action<Assembler, ulong> Emit)
    {
        public Action<Registers, ulong>? Setup { get; init; }
        public Action<Assembler, ulong>? Before { get; init; }
        public Action<Assembler, ulong>? After { get; init; }
        public Action<ulong, ulong>? Data { get; init; }

        // A call: what is below the return address belongs to nobody.
        public bool IsCall { get; init; }
        public int Sites { get; init; } = 1;
        public bool PerAddress { get; init; }

        // Its first fault would end the process, so the scan of the code has to find it.
        public bool IsMasked { get; init; }
    }

    private static Case C(string name, Action<Assembler> emit, Action<Registers, ulong>? setup = null) =>
        new(name, (c, _) => emit(c)) { Setup = setup };

    private static Case M(string name, Action<Assembler> emit) => new(name, (c, _) => emit(c)) { IsMasked = true };

    // rbx is the address by default; the other registers hold distinct values.
    private static IEnumerable<Case> InstructionCases()
    {
        // Moves of every size, register and immediate, with and without displacement and index.
        yield return C("mov [rbx], rax", c => c.mov(__qword_ptr[rbx], rax));
        yield return C("mov [rbx], eax", c => c.mov(__dword_ptr[rbx], eax));
        yield return C("mov [rbx], ax", c => c.mov(__word_ptr[rbx], ax));
        yield return C("mov [rbx], al", c => c.mov(__byte_ptr[rbx], al));
        yield return C("mov [rbx], ah", c => c.mov(__byte_ptr[rbx], ah));
        yield return C("mov ch, [rbx]", c => c.mov(ch, __byte_ptr[rbx]));
        yield return C("mov [rbx], dil", c => c.mov(__byte_ptr[rbx], dil));
        yield return C("mov [rbx], r13", c => c.mov(__qword_ptr[rbx], r13));
        yield return C("mov qword [r15], 0", c => c.mov(__qword_ptr[r15], 0), (r, p) => r.R15 = p);
        yield return C("mov byte [rbx+7], 5", c => c.mov(__byte_ptr[rbx + 7], 5));
        yield return C("mov rax, [rbx]", c => c.mov(rax, __qword_ptr[rbx]));
        yield return C("mov rbx, [rbx]", c => c.mov(rbx, __qword_ptr[rbx]));
        yield return C("mov eax, [rbx]", c => c.mov(eax, __dword_ptr[rbx]));
        yield return C("mov ax, [rbx]", c => c.mov(ax, __word_ptr[rbx]));
        yield return C("mov r12, [r12+8]", c => c.mov(r12, __qword_ptr[r12 + 8]), (r, p) => r.R12 = p);
        yield return C("mov r13, [r13]", c => c.mov(r13, __qword_ptr[r13]), (r, p) => r.R13 = p);
        yield return C("mov [rbp-16], rcx", c => c.mov(__qword_ptr[rbp - 16], rcx), (r, p) => r.Rbp = p);
        yield return C("mov [rbx+rcx*8+0x40], r9d", c => c.mov(__dword_ptr[rbx + rcx * 8 + 0x40], r9d));
        yield return C("mov rax, [rcx+rbx]", c => c.mov(rax, __qword_ptr[rcx + rbx]));
        yield return C("mov rcx, [rbx+rcx*4-0x80]", c => c.mov(rcx, __qword_ptr[rbx + rcx * 4 - 0x80]));
        yield return C("mov rax, [rbx+0x12345]", c => c.mov(rax, __qword_ptr[rbx + 0x12345]), (r, p) => r.Rbx = p - 0x12345);
        yield return C("the base below the window, the index inside it", c => c.mov(rax, __qword_ptr[rdx + rbx]), (r, _) => r.Rdx = 0x10);
        yield return C("mov rax, [rbx+rcx] with a negative index", c => c.mov(rax, __qword_ptr[rbx + rcx]), (r, _) => r.Rcx = unchecked((ulong)-0x40));
        yield return C("movzx eax, byte [rbx+5]", c => c.movzx(eax, __byte_ptr[rbx + 5]));
        yield return C("movsx r8, word [rbx+6]", c => c.movsx(r8, __word_ptr[rbx + 6]));
        yield return C("movsxd rdx, dword [rbx+4]", c => c.movsxd(rdx, __dword_ptr[rbx + 4]));
        yield return C("movbe eax, [rbx]", c => c.movbe(eax, __dword_ptr[rbx]));
        yield return C("movnti [rbx], rax", c => c.movnti(__qword_ptr[rbx], rax));

        // Arithmetic: flags in, flags out.
        yield return C("add [rbx], rax", c => c.add(__qword_ptr[rbx], rax));
        yield return C("adc [rbx], rax", c => c.adc(__qword_ptr[rbx], rax));
        yield return C("sbb rax, [rbx]", c => c.sbb(rax, __qword_ptr[rbx]));
        yield return C("sub [rbx], ecx", c => c.sub(__dword_ptr[rbx], ecx));
        yield return C("cmp [rbx], rax", c => c.cmp(__qword_ptr[rbx], rax));
        yield return C("cmp byte [rbx], 3", c => c.cmp(__byte_ptr[rbx], 3));
        yield return C("test [rbx], rdx", c => c.test(__qword_ptr[rbx], rdx));
        yield return C("and [rbx], 0x7F", c => c.and(__qword_ptr[rbx], 0x7F));
        yield return C("or [rbx], r14", c => c.or(__qword_ptr[rbx], r14));
        yield return C("xor eax, [rbx]", c => c.xor(eax, __dword_ptr[rbx]));
        yield return C("inc qword [rbx]", c => c.inc(__qword_ptr[rbx]));
        yield return C("dec byte [rbx]", c => c.dec(__byte_ptr[rbx]));
        yield return C("neg qword [rbx]", c => c.neg(__qword_ptr[rbx]));
        yield return C("not dword [rbx]", c => c.not(__dword_ptr[rbx]));
        yield return C("shl qword [rbx], cl", c => c.shl(__qword_ptr[rbx], cl));
        yield return C("sar dword [rbx], 3", c => c.sar(__dword_ptr[rbx], 3));
        yield return C("rcl qword [rbx], 1", c => c.rcl(__qword_ptr[rbx], 1));
        yield return C("shld [rbx], rax, cl", c => c.shld(__qword_ptr[rbx], rax, cl));
        yield return C("mul qword [rbx]", c => c.mul(__qword_ptr[rbx]));
        yield return C("imul rax, [rbx], 7", c => c.imul(rax, __qword_ptr[rbx], 7));
        yield return C("div qword [rbx]", c => c.div(__qword_ptr[rbx]), (r, _) => r.Rdx = 1);
        yield return C("cmovne rax, [rbx]", c => c.cmovne(rax, __qword_ptr[rbx]));
        yield return C("cmove eax, [rbx]", c => c.cmove(eax, __dword_ptr[rbx]));
        yield return C("setb [rbx]", c => c.setb(__byte_ptr[rbx]));
        yield return C("bsf rax, [rbx]", c => c.bsf(rax, __qword_ptr[rbx]));
        yield return C("popcnt rax, [rbx]", c => c.popcnt(rax, __qword_ptr[rbx]));
        yield return C("tzcnt rax, [rbx]", c => c.tzcnt(rax, __qword_ptr[rbx]));
        yield return C("crc32 eax, [rbx]", c => c.crc32(eax, __dword_ptr[rbx]));
        yield return C("andn rax, rcx, [rbx]", c => c.andn(rax, rcx, __qword_ptr[rbx]));
        yield return C("shlx rax, [rbx], rcx", c => c.shlx(rax, __qword_ptr[rbx], rcx));
        yield return C("rorx rcx, [rbx], 13", c => c.rorx(rcx, __qword_ptr[rbx], 13));
        yield return C("bt qword [rbx], 9", c => c.bt(__qword_ptr[rbx], 9));
        yield return C("bts dword [rbx], 30", c => c.bts(__dword_ptr[rbx], 30));
        yield return C("btr [rbx], rcx reaching past the operand", c => c.btr(__qword_ptr[rbx], rcx), (r, _) => r.Rcx = 200);

        // Atomic forms.
        yield return C("xchg [rbx], rax", c => c.xchg(__qword_ptr[rbx], rax));
        yield return C("xchg [rbx], rbx", c => c.xchg(__qword_ptr[rbx], rbx));
        yield return C("lock xadd [rbx], rdx", c => c.@lock.xadd(__qword_ptr[rbx], rdx));
        yield return C("lock inc dword [rbx]", c => c.@lock.inc(__dword_ptr[rbx]));
        yield return C("lock or [rbx], r8", c => c.@lock.or(__qword_ptr[rbx], r8));
        yield return C("lock bts dword [rbx], 4", c => c.@lock.bts(__dword_ptr[rbx], 4));
        yield return C("lock cmpxchg [rbx], rcx, different", c => c.@lock.cmpxchg(__qword_ptr[rbx], rcx));
        yield return C("lock cmpxchg [rbx], rcx, equal", c => c.@lock.cmpxchg(__qword_ptr[rbx], rcx), (r, p) => r.Rax = Guest.PatternAt(0));
        yield return C("lock cmpxchg [rdi], ebx", c => c.@lock.cmpxchg(__dword_ptr[rdi], ebx), (r, p) => { r.Rdi = p; r.Rbx = 77; });
        yield return C("lock cmpxchg8b [rsi]", c => c.@lock.cmpxchg8b(__qword_ptr[rsi]), (r, p) => { r.Rsi = p; r.Rbx = 4; });
        yield return C("lock cmpxchg16b [rsi], different", c => c.@lock.cmpxchg16b(__xmmword_ptr[rsi]), (r, p) => { r.Rsi = p; r.Rbx = 4; });
        yield return C("lock cmpxchg16b [rsi], equal", c => c.@lock.cmpxchg16b(__xmmword_ptr[rsi]), (r, p) =>
        {
            r.Rsi = p;
            r.Rbx = 4;
            r.Rax = Guest.PatternAt(0);
            r.Rdx = Guest.PatternAt(8);
        });

        // Vectors.
        yield return C("movups [rbx+1], xmm0", c => c.movups(__xmmword_ptr[rbx + 1], xmm0));
        yield return C("movaps xmm1, [rbx]", c => c.movaps(xmm1, __xmmword_ptr[rbx]));
        yield return C("movntdq [rbx], xmm2", c => c.movntdq(__xmmword_ptr[rbx], xmm2));
        yield return C("movss xmm0, [rbx]", c => c.movss(xmm0, __dword_ptr[rbx]));
        yield return C("movhps xmm0, [rbx]", c => c.movhps(xmm0, __qword_ptr[rbx]));
        yield return C("movq [rbx], xmm3", c => c.movq(__qword_ptr[rbx], xmm3));
        yield return C("paddd xmm0, [rbx]", c => c.paddd(xmm0, __xmmword_ptr[rbx]));
        yield return C("pshufd xmm0, [rbx], 0x1B", c => c.pshufd(xmm0, __xmmword_ptr[rbx], 0x1B));
        yield return C("pinsrw xmm1, [rbx], 3", c => c.pinsrw(xmm1, __word_ptr[rbx], 3));
        yield return C("pextrq [rbx], xmm1, 1", c => c.pextrq(__qword_ptr[rbx], xmm1, 1));
        yield return C("cvtsi2sd xmm0, qword [rbx]", c => c.cvtsi2sd(xmm0, __qword_ptr[rbx]));
        yield return C("ptest xmm0, [rbx]", c => c.ptest(xmm0, __xmmword_ptr[rbx]));
        yield return C("vmovdqu ymm1, [rbx+8]", c => c.vmovdqu(ymm1, __ymmword_ptr[rbx + 8]));
        yield return C("vmovdqu [rbx+rcx*2], ymm2", c => c.vmovdqu(__ymmword_ptr[rbx + rcx * 2], ymm2));
        yield return C("vpaddq ymm0, ymm1, [rbx]", c => c.vpaddq(ymm0, ymm1, __ymmword_ptr[rbx]));
        yield return C("vbroadcastss ymm3, [rbx+4]", c => c.vbroadcastss(ymm3, __dword_ptr[rbx + 4]));
        yield return M("vpmaskmovd [rbx], xmm1, xmm2", c => c.vpmaskmovd(__xmmword_ptr[rbx], xmm1, xmm2));
        yield return M("vpmaskmovq [rbx+rcx*8], ymm1, ymm2", c => c.vpmaskmovq(__ymmword_ptr[rbx + rcx * 8], ymm1, ymm2));
        yield return M("vmaskmovps [rbx+0x20], ymm3, ymm0", c => c.vmaskmovps(__ymmword_ptr[rbx + 0x20], ymm3, ymm0));
        yield return M("vmaskmovps ymm1, ymm2, [rbx]", c => c.vmaskmovps(ymm1, ymm2, __ymmword_ptr[rbx]));
        yield return M("vcvtps2ph [rbx+8], xmm1, 8", c => c.vcvtps2ph(__qword_ptr[rbx + 8], xmm1, 8));
        yield return M("vcvtps2ph [rbx+0x10], ymm2, 0", c => c.vcvtps2ph(__xmmword_ptr[rbx + 0x10], ymm2, 0));
        yield return M("vpmaskmovd xmm1, xmm2, [rbx+4]", c => c.vpmaskmovd(xmm1, xmm2, __xmmword_ptr[rbx + 4]));
        // Gathers: an address for every element, some of them switched off by the mask (xmm3, from the pattern).
        foreach (var (code, destination, index, mask, quads) in new[]
        {
            (Code.VEX_Vgatherdps_xmm_vm32x_xmm, Register.XMM1, Register.XMM2, Register.XMM3, false),
            (Code.VEX_Vgatherdps_ymm_vm32y_ymm, Register.YMM1, Register.YMM2, Register.YMM3, false),
            (Code.VEX_Vgatherqps_xmm_vm64x_xmm, Register.XMM1, Register.XMM2, Register.XMM3, true),
            (Code.VEX_Vgatherqps_xmm_vm64y_xmm, Register.XMM1, Register.YMM2, Register.XMM3, true),
            (Code.VEX_Vgatherdpd_xmm_vm32x_xmm, Register.XMM1, Register.XMM2, Register.XMM3, false),
            (Code.VEX_Vgatherdpd_ymm_vm32x_ymm, Register.YMM1, Register.XMM2, Register.YMM3, false),
            (Code.VEX_Vgatherqpd_xmm_vm64x_xmm, Register.XMM1, Register.XMM2, Register.XMM3, true),
            (Code.VEX_Vgatherqpd_ymm_vm64y_ymm, Register.YMM1, Register.YMM2, Register.YMM3, true),
            (Code.VEX_Vpgatherdd_xmm_vm32x_xmm, Register.XMM1, Register.XMM2, Register.XMM3, false),
            (Code.VEX_Vpgatherdd_ymm_vm32y_ymm, Register.YMM1, Register.YMM2, Register.YMM3, false),
            (Code.VEX_Vpgatherqd_xmm_vm64x_xmm, Register.XMM1, Register.XMM2, Register.XMM3, true),
            (Code.VEX_Vpgatherqd_xmm_vm64y_xmm, Register.XMM1, Register.YMM2, Register.XMM3, true),
            (Code.VEX_Vpgatherdq_xmm_vm32x_xmm, Register.XMM1, Register.XMM2, Register.XMM3, false),
            (Code.VEX_Vpgatherdq_ymm_vm32x_ymm, Register.YMM1, Register.XMM2, Register.YMM3, false),
            (Code.VEX_Vpgatherqq_xmm_vm64x_xmm, Register.XMM1, Register.XMM2, Register.XMM3, true),
            (Code.VEX_Vpgatherqq_ymm_vm64y_ymm, Register.YMM1, Register.YMM2, Register.YMM3, true),
        })
        {
            foreach (var (scale, displacement) in new[] { (1, 0L), (4, 0x10L), (8, -0x80L) })
            {
                yield return new Case($"{code}, scale {scale}", (c, _) =>
                    c.AddInstruction(Instruction.Create(code, destination, new MemoryOperand(Register.RBX, index, scale, displacement, displacement == 0 ? 0 : 1), mask)))
                {
                    IsMasked = true,
                    Before = (c, _) =>
                    {
                        c.mov(rax, 0x0B_F6_09_07_05_FE_02_03UL);
                        c.vmovq(xmm2, rax);
                        if (quads) c.vpmovsxbq(ymm2, xmm2);
                        else c.vpmovsxbd(ymm2, xmm2);
                    },
                };
            }
        }

        yield return new Case("vgatherqpd ymm1, [rsp+ymm2], ymm3", (c, _) =>
        {
            c.vmovq(xmm2, rbx);
            c.vpbroadcastq(ymm2, xmm2);
            c.AddInstruction(Instruction.Create(Code.VEX_Vgatherqpd_ymm_vm64y_ymm, Register.YMM1, new MemoryOperand(Register.RSP, Register.YMM2, 1), Register.YMM3));
            c.vpxor(ymm2, ymm2, ymm2);
        })
        { IsMasked = true, Setup = (r, p) => r.Rbx = p - r.Rsp };
        yield return C("maskmovdqu xmm1, xmm2", c => c.maskmovdqu(xmm1, xmm2), (r, p) => r.Rdi = p);

        // x87 and control words: the register state shows in the memory the code behind the site stores it to. Where
        // guest code is translated, managed code runs the x87 instructions and moves their addresses without a site.
        var fpuSites = GuestExecution.IsTranslated ? 0 : 1;
        yield return new Case("fld tbyte [rbx]", (c, _) => c.fld(__tbyte_ptr[rbx]))
        {
            Sites = fpuSites,
            Data = static (p, _) => { Put(p, 0xC90F_DAA2_2168_C235); Put(p + 8, 0x4000); },
            After = static (c, scratch) => c.AddInstruction(Instruction.Create(Code.Fstp_m80fp, At(scratch))),
        };
        yield return new Case("fstp tbyte [rbx]", (c, _) => c.fstp(__tbyte_ptr[rbx]))
        {
            Sites = fpuSites,
            Before = static (c, _) => c.fldpi(),
        };
        yield return new Case("fadd qword [rbx]", (c, _) => c.fadd(__qword_ptr[rbx]))
        {
            Sites = fpuSites,
            Data = static (p, _) => Put(p, BitConverter.DoubleToUInt64Bits(2.5)),
            Before = static (c, _) => c.fld1(),
            After = static (c, scratch) => c.AddInstruction(Instruction.Create(Code.Fstp_m64fp, At(scratch))),
        };
        yield return C("fnstcw [rbx]", c => c.fnstcw(__word_ptr[rbx])) with { Sites = fpuSites };
        yield return C("stmxcsr [rbx]", c => c.stmxcsr(__dword_ptr[rbx]));
        yield return new Case("ldmxcsr [rbx]", (c, _) => c.ldmxcsr(__dword_ptr[rbx]))
        {
            Data = static (p, _) => Put(p, 0x9FC0),
            Before = static (c, scratch) => c.AddInstruction(Instruction.Create(Code.Stmxcsr_m32, At(scratch + 8))),
            After = static (c, scratch) =>
            {
                c.AddInstruction(Instruction.Create(Code.Stmxcsr_m32, At(scratch)));
                c.AddInstruction(Instruction.Create(Code.Ldmxcsr_m32, At(scratch + 8)));
            },
        };

        // The stack and control flow.
        yield return C("push qword [rbx]", c => c.push(__qword_ptr[rbx]));
        yield return C("push qword [rbx+rcx*8]", c => c.push(__qword_ptr[rbx + rcx * 8]));
        yield return C("pop qword [rbx]", c => c.pop(__qword_ptr[rbx]));
        yield return C("mov [rbx], rsp", c => c.mov(__qword_ptr[rbx], rsp));
        yield return new Case("mov rsp, [rbx]", (c, _) => c.mov(rsp, __qword_ptr[rbx])) { Data = static (p, stack) => Put(p, stack + 0x80) };
        yield return new Case("xchg [rbx], rsp", (c, _) => c.xchg(__qword_ptr[rbx], rsp)) { Data = static (p, stack) => Put(p, stack - 0x80) };
        yield return new Case("cmp rsp, [rbx]", (c, _) => c.cmp(rsp, __qword_ptr[rbx])) { Data = static (p, stack) => Put(p, stack) };
        yield return C("mov rax, [rsp+rbx]", c => c.mov(rax, __qword_ptr[rsp + rbx]), (r, p) => r.Rbx = p - r.Rsp);
        yield return C("mov [rsp+rbx*1+8], rcx", c => c.mov(__qword_ptr[rsp + rbx + 8], rcx), (r, p) => r.Rbx = p - r.Rsp);
        yield return C("pop [rsp+rbx]", c => c.pop(__qword_ptr[rsp + rbx]), (r, p) => r.Rbx = p - r.Rsp);
        yield return C("push [rsp+rbx]", c => c.push(__qword_ptr[rsp + rbx]), (r, p) => r.Rbx = p - r.Rsp);
        yield return new Case("call [rbx+0x18]", (c, _) => c.call(__qword_ptr[rbx + 0x18])) { IsCall = true };
        yield return new Case("call [r11]", (c, _) => c.call(__qword_ptr[r11])) { IsCall = true, Setup = (r, p) => r.R11 = p + 0x18 };
        yield return new Case("jmp [rbx+0x18]", (c, _) => c.jmp(__qword_ptr[rbx + 0x18]));
        yield return new Case("jmp [rbx+rcx*8]", (c, _) => c.jmp(__qword_ptr[rbx + rcx * 8]));

        // 64-bit absolute addresses are part of the code, so each address has code of its own.
        yield return new Case("mov rax, [abs64]", (c, address) => c.db(MoffsBytes([0x48, 0xA1], address))) { PerAddress = true };
        yield return new Case("mov [abs64], al", (c, address) => c.db(MoffsBytes([0xA2], address))) { PerAddress = true };
        yield return new Case("mov [abs64], eax", (c, address) => c.db(MoffsBytes([0xA3], address))) { PerAddress = true };

        // Strings: each pointer may be in the window or not.
        yield return C("rep stosb", c => c.rep.stosb(), (r, p) => { r.Rdi = p; r.Rcx = 0x73; });
        yield return C("rep stosq", c => c.rep.stosq(), (r, p) => { r.Rdi = p; r.Rcx = 0x20; });
        yield return C("rep stosb, nothing to do", c => c.rep.stosb(), (r, p) => { r.Rdi = p; r.Rcx = 0; });
        yield return C("rep movsb, both", c => c.rep.movsb(), (r, p) => { r.Rsi = p + 0x100; r.Rdi = p; r.Rcx = 0x55; });
        yield return C("rep movsq, from the stack", c => c.rep.movsq(), (r, p) => { r.Rsi = r.Rsp; r.Rdi = p; r.Rcx = 0x10; });
        yield return C("rep movsd, to the stack", c => c.rep.movsd(), (r, p) => { r.Rsi = p; r.Rdi = r.Rsp + 0x40; r.Rcx = 0x10; });
        yield return C("rep movsb, backwards", c => c.rep.movsb(), (r, p) =>
        {
            r.Rsi = p + 0x80;
            r.Rdi = p + 0x90;
            r.Rcx = 0x60;
            r.Flags |= 0x400;
        });
        yield return C("movsq", c => c.movsq(), (r, p) => { r.Rsi = p + 8; r.Rdi = p + 0x40; });
        yield return C("stosd", c => c.stosd(), (r, p) => r.Rdi = p);
        yield return C("lodsb", c => c.lodsb(), (r, p) => r.Rsi = p);
        // These write the whole of RAX before the pointer gets its value back.
        yield return C("lodsd", c => c.lodsd(), (r, p) => r.Rsi = p);
        yield return C("lodsq", c => c.lodsq(), (r, p) => r.Rsi = p);
        yield return C("rep lodsq", c => c.rep.lodsq(), (r, p) => { r.Rsi = p; r.Rcx = 5; });
        yield return new Case("lodsq with dead registers behind it", (c, _) => c.lodsq())
        {
            Setup = (r, p) => r.Rsi = p,
            After = static (c, _) => { c.mov(rcx, rax); c.mov(edx, 1); c.mov(edi, 2); },
        };
        yield return C("repne scasb, found", c => c.repne.scasb(), (r, p) => { r.Rdi = p; r.Rcx = 0x40; r.Rax = Guest.PatternByteAt(0x21); });
        yield return C("repne scasb, not found", c => c.repne.scasb(), (r, p) => { r.Rdi = p; r.Rcx = 3; r.Rax = Guest.PatternByteAt(0x21); });
        yield return new Case("repe cmpsb, equal to the end", (c, _) => c.repe.cmpsb())
        {
            Setup = (r, p) => { r.Rsi = p; r.Rdi = p + 0x100; r.Rcx = 0x40; },
            Data = static (p, _) => CopyOperand(p, differentAt: -1),
        };
        yield return new Case("repe cmpsb, different", (c, _) => c.repe.cmpsb())
        {
            Setup = (r, p) => { r.Rsi = p; r.Rdi = p + 0x100; r.Rcx = 0x40; },
            Data = static (p, _) => CopyOperand(p, differentAt: 0x13),
        };

        // Registers the code behind the site overwrites are not saved; it must not be able to tell.
        yield return new Case("add [rbx], rax with dead registers behind it", (c, _) => c.add(__qword_ptr[rbx], rax))
        {
            After = static (c, _) => { c.mov(ecx, 5); c.mov(rdx, rbx); c.setc(sil); },
        };
        yield return new Case("mov rax, [rbx+rsi*2] with dead registers behind it", (c, _) => c.mov(rax, __qword_ptr[rbx + rsi * 2]))
        {
            Setup = (r, _) => r.Rsi = 0x10,
            After = static (c, _) => { c.mov(rcx, rax); c.xor(edx, edx); },
        };

        // The first loop of the title that faulted at 0x11_0020_0000: a free list written into fresh memory.
        yield return new Case("free list loop", (c, _) =>
        {
            var next = c.CreateLabel();
            c.Label(ref next);
            c.mov(__qword_ptr[r15 + 8], rax);
            c.mov(rax, r15);
            c.add(r15, 0x10);
            c.dec(rcx);
            c.jne(next);
        })
        { Setup = (r, p) => { r.R15 = p; r.Rcx = 12; r.Rax = 0; } };
    }

    // The state is reached relative to RIP: no register is free around the site.
    private static MemoryOperand At(ulong address) => new(Register.RIP, unchecked((long)address), 8);

    private static unsafe void Put(ulong pointer, ulong value) => *(ulong*)pointer = value;

    private static unsafe void CopyOperand(ulong pointer, int differentAt)
    {
        Buffer.MemoryCopy((void*)pointer, (void*)(pointer + 0x100), 0x40, 0x40);
        if (differentAt >= 0)
        {
            *(byte*)(pointer + 0x100 + (ulong)differentAt) ^= 0x80;
        }
    }

    private static byte[] MoffsBytes(byte[] opcode, ulong address) => [.. opcode, .. BitConverter.GetBytes(address)];

    [Fact]
    public Task ACallOrJumpThroughTheWindowHandsEveryRegisterToItsTarget() =>
        InWorker(nameof(ACallOrJumpThroughTheWindowHandsEveryRegisterToItsTarget), guest =>
        {
            // The code behind a call sets the argument registers anew for the next one, so they look unused there; the
            // callee reads them. A title crashed on a comparison function that got its return address for a string.
            AssemblerRegister64[] registers = [rax, rcx, rdx, rbx, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15];
            AssemblerRegister32[] halves = [ecx, edx, ebx, ebp, esi, edi, r8d, r9d, r10d, r11d, r12d, r13d, r14d, r15d, eax];
            var window = guest.MapFixed(0x16_0000_0000, 0x10000);
            var ordinary = guest.Map(0x10000);
            var record = guest.Map(0x4000);
            // Notes every register and where it would return to.
            var target = guest.Emit(c =>
            {
                c.db(MoffsBytes([0x48, 0xA3], record)); // mov [abs64], rax
                c.mov(rax, record);
                for (var index = 1; index < registers.Length; index++)
                {
                    c.mov(__qword_ptr[rax + 8 * index], registers[index]);
                }

                c.mov(rcx, __qword_ptr[rsp]);
                c.mov(__qword_ptr[rax + 8 * registers.Length], rcx);
                c.ret();
            });
            foreach (var (name, site) in new (string, Action<Assembler>)[]
            {
                ("call [rbx+0x10]", c => c.call(__qword_ptr[rbx + 0x10])),
                ("jmp [rbx+0x10]", c => c.jmp(__qword_ptr[rbx + 0x10])),
            })
            {
                var function = guest.Emit(c =>
                {
                    var body = c.CreateLabel();
                    var end = c.CreateLabel();
                    AssemblerRegister64[] kept = [rbx, rbp, r12, r13, r14, r15];
                    foreach (var register in kept)
                    {
                        c.push(register);
                    }

                    c.mov(rbx, rdi);
                    for (var index = 0; index < registers.Length; index++)
                    {
                        if (index != 3)
                        {
                            c.mov(registers[index], 0x7000_0000_1000UL + (ulong)index);
                        }
                    }

                    c.call(body); // so that the target of the jump has somewhere to return to
                    c.jmp(end);
                    c.Label(ref body);
                    site(c);
                    foreach (var half in halves)
                    {
                        c.xor(half, half);
                    }

                    c.ret();
                    c.Label(ref end);
                    foreach (var register in Enumerable.Reverse(kept))
                    {
                        c.pop(register);
                    }

                    c.mov(eax, 0x600D);
                    c.ret();
                });
                var returns = 0UL;
                foreach (var (pass, address) in new[] { ("outside", ordinary), ("first access", window), ("through the jump", window), ("outside, through the jump", ordinary) })
                {
                    Assert.True(guest.Memory.TryWrite(address + 0x10, BitConverter.GetBytes(target)));
                    Assert.True(guest.Memory.TryWrite(record, new byte[0x100]));
                    Assert.Equal(0x600DUL, guest.Call(function, address));
                    for (var index = 0; index < registers.Length; index++)
                    {
                        var wanted = index == 3 ? address : 0x7000_0000_1000UL + (ulong)index;
                        var got = guest.Read(record + 8 * (ulong)index);
                        Assert.True(got == wanted, $"{name}, {pass}: {registers[index].Value} reached the target as 0x{got:X}, not 0x{wanted:X}");
                    }

                    var returnsTo = guest.Read(record + 8 * (ulong)registers.Length);
                    returns = returns == 0 ? returnsTo : returns;
                    Assert.Equal(returns, returnsTo);
                }
            }

            Assert.Equal(2, guest.Backend.WindowAccessCounters.Patched);
        });

    [Fact]
    public Task AStringRunsOverTheWindowsEndInEitherDirection() =>
        InWorker(nameof(AStringRunsOverTheWindowsEndInEitherDirection), guest =>
        {
            const ulong size = 0x20000;
            var across = guest.MapFixed(GuestAddressWindow.End - size / 2, size);
            var ordinary = guest.Map(size);
            var other = guest.Map(size);
            var pattern = new byte[size];
            new System.Random(7).NextBytes(pattern);
            Assert.True(guest.Memory.TryWrite(other, pattern));
            var read = new byte[size];

            // rep movsb and rep movsq into the range, forwards: rdi, rsi and rcx as the instruction leaves them.
            var copy = guest.Emit(c => { c.mov(rcx, rdx); c.rep.movsb(); c.mov(rax, rdi); c.sub(rax, rsi); c.add(rax, rcx); c.ret(); });
            Assert.Equal(across - other, guest.Call(copy, across, other, size));
            Assert.True(guest.Memory.TryRead(across, read));
            Assert.Equal(pattern, read);

            // Out of it, by quadwords.
            var copyQuads = guest.Emit(c => { c.mov(rcx, rdx); c.shr(rcx, 3); c.rep.movsq(); c.mov(rax, rdi); c.ret(); });
            Assert.Equal(ordinary + size, guest.Call(copyQuads, ordinary, across, size));
            Assert.True(guest.Memory.TryRead(ordinary, read));
            Assert.Equal(pattern, read);

            // Backwards, from the last byte.
            Array.Reverse(pattern);
            Assert.True(guest.Memory.TryWrite(other, pattern));
            var copyBack = guest.Emit(c =>
            {
                c.mov(rcx, rdx);
                c.lea(rdi, __[rdi + rdx - 1]);
                c.lea(rsi, __[rsi + rdx - 1]);
                c.std();
                c.rep.movsb();
                c.cld();
                c.mov(rax, rdi);
                c.ret();
            });
            Assert.Equal(across - 1, guest.Call(copyBack, across, other, size));
            Assert.True(guest.Memory.TryRead(across, read));
            Assert.Equal(pattern, read);

            // A fill, and a comparison that ends at a difference on the far side.
            var fill = guest.Emit(c => { c.mov(rcx, rdx); c.mov(eax, esi); c.rep.stosb(); c.mov(rax, rdi); c.ret(); });
            Assert.Equal(across + size, guest.Call(fill, across, 0x5A, size));
            Assert.True(guest.Memory.TryRead(across, read));
            Assert.All(read, value => Assert.Equal(0x5A, value));
            Assert.Equal(ordinary + size, guest.Call(fill, ordinary, 0x5A, size));
            Assert.True(guest.Memory.TryWrite(across + size / 2 + 0x123, new byte[] { 1 }));
            var compare = guest.Emit(c => { c.mov(rcx, rdx); c.repe.cmpsb(); c.setne(al); c.movzx(eax, al); c.shl(rax, 63); c.or(rax, rcx); c.ret(); });
            Assert.Equal((1UL << 63) | (size / 2 - 0x124), guest.Call(compare, across, ordinary, size));
        }, usesWindowEnd: true);

    [Fact]
    public Task TheTwoTitlesThatFailedAtBootGetThroughTheirFirstUseOfTheWindow() =>
        InWorker(nameof(TheTwoTitlesThatFailedAtBootGetThroughTheirFirstUseOfTheWindow), guest =>
        {
            // A free list over fresh direct memory mapped fixed at 0x11_0020_0000.
            const ulong listBase = 0x11_0020_0000;
            const ulong listSize = 0x20_0000;
            Assert.Equal(listBase, guest.MapFixed(listBase, listSize));
            var list = guest.Emit(c =>
            {
                c.push(r15);
                c.mov(r15, rdi);
                c.mov(rcx, rsi);
                c.xor(eax, eax);
                c.db(0x49, 0xC7, 0x07, 0, 0, 0, 0); // mov qword ptr [r15], 0: the instruction of the report
                var next = c.CreateLabel();
                c.Label(ref next);
                c.mov(__qword_ptr[r15 + 8], rax);
                c.mov(rax, r15);
                c.add(r15, 0x10);
                c.dec(rcx);
                c.jne(next);
                c.pop(r15);
                c.ret();
            });
            const ulong nodes = listSize / 0x10;
            // The guest gets back the pointers it computed, not where they are here.
            Assert.Equal(listBase + (nodes - 1) * 0x10, guest.Call(list, listBase, nodes));
            for (var node = 0UL; node < nodes; node += 0x1357)
            {
                Assert.Equal(node == 0 ? 0 : listBase + (node - 1) * 0x10, guest.Read(listBase + node * 0x10 + 8));
            }

            // The emulator's own memset called for 0x20_0000_0000, batch-mapped, and re-protected before.
            const ulong poolBase = 0x20_0000_0000;
            const ulong poolSize = 0x1_0000;
            guest.BatchMapFixed(poolBase, poolSize);
            guest.Protect(poolBase, poolSize);
            var before = guest.Backend.WindowAccessCounters;
            var memset = guest.EmitStub(EmittedStubLayout.WithRoomForJumps(DirectExecutionBackend.EmitGuestRosettaMemorySetStub(guest.UnexpectedSlowPath)));
            Assert.Equal(poolBase, guest.Call(memset, poolBase, 0xFF, poolSize));
            var pool = new byte[poolSize];
            Assert.True(guest.Memory.TryRead(poolBase, pool));
            Assert.All(pool, value => Assert.Equal(0xFF, value));
            Assert.True(guest.Backend.WindowAccessCounters.Patched > before.Patched, "the stub's stores were not translated");

            // And the memcpy stub, into, out of and inside the window.
            var memcpy = guest.EmitStub(EmittedStubLayout.WithRoomForJumps(DirectExecutionBackend.EmitGuestRosettaMemoryCopyStub(guest.UnexpectedSlowPath)));
            var ordinary = guest.Map(poolSize);
            new System.Random(3).NextBytes(pool);
            Assert.True(guest.Memory.TryWrite(ordinary, pool));
            foreach (var (to, from, length) in new[]
            {
                (poolBase + 3, ordinary, poolSize - 3), (listBase, poolBase + 3, 0x4321UL), (ordinary + 1, listBase, 0x4321UL), (ordinary + 0x8000, listBase, 7UL),
            })
            {
                Assert.Equal(to, guest.Call(memcpy, to, from, length));
                Assert.Equal(guest.ReadBytes(from, length), guest.ReadBytes(to, length));
            }

            Assert.Equal(0, guest.Backend.WindowAccessCounters.Unpatched);
        });

    [NativeX64Fact]
    public Task ASiteTooShortForAJumpIsRewrittenThroughTheBytesBehindItOrWhatStandsThereIsMoved() =>
        InWorker(nameof(ASiteTooShortForAJumpIsRewrittenThroughTheBytesBehindItOrWhatStandsThereIsMoved), guest =>
        {
            var window = guest.MapFixed(0x12_0000_0000, 0x10000);
            (byte[] Site, ulong Offset, Func<ulong, ulong> Stored)[] stores =
            [
                ([0x89, 0x0F], 0, value => (uint)value),                                  // mov [rdi], ecx
                ([0x48, 0x89, 0x0F], 0, value => value),                                  // mov [rdi], rcx
                ([0x48, 0x89, 0x4F, 0x08], 8, value => value),                            // mov [rdi+8], rcx
                ([0x48, 0x89, 0x4C, 0x27, 0x10], 0x10, value => value),                   // mov [rdi+0x10], rcx with an idle index
                ([0x48, 0xC7, 0x07, 0x44, 0x33, 0x22, 0x11], 0, _ => 0x1122_3344),        // mov qword [rdi], 0x11223344
            ];
            var serial = 0;
            foreach (var (site, offset, stored) in stores)
            {
                // How many forms of the jump (without a prefix, with one, ...) find what they reach taken.
                var forms = site.Length >= 5 ? 1 : site.Length;
                // The last round has all of them taken and something behind the site that stays where it is.
                foreach (var (blocked, stays) in site.Length >= 5 ? [(0, false)] : new[] { (0, false), (1, false), (forms, false), (forms, true) })
                {
                    // The bytes behind a short site become part of its jump: they must keep their meaning, and a jump
                    // to them must still find them. Different ones each time, so every case has targets of its own.
                    serial++;
                    // add, or, xor eax, imm32: with EAX zero each leaves the constant.
                    byte opcode = blocked == 0 ? (byte)0x05 : blocked == 1 ? (byte)0x0D : (byte)0x35;
                    byte[] behind = [opcode, (byte)(0x10 + serial), (byte)(0x20 + serial), (byte)(0x30 + serial), 0x00];
                    var added = (ulong)BitConverter.ToUInt32(behind, 1);
                    // rdtsc; mov eax, imm32
                    behind = stays ? [0x0F, 0x31, 0xB8, .. behind.AsSpan(1)] : behind;
                    var function = guest.Emit(c =>
                    {
                        var skip = c.CreateLabel();
                        c.mov(rcx, rsi);
                        c.xor(eax, eax);
                        c.test(rdx, rdx);
                        c.jne(skip);
                        c.db(site);
                        c.Label(ref skip);
                        c.db(behind);
                        c.ret();
                    });
                    byte[] whole = [.. site, .. behind];
                    var at = function + (ulong)guest.ReadCode(function, 0x40).AsSpan().IndexOf(whole);
                    var label = $"{site.Length} bytes, {blocked} of {forms} forms blocked, stays {stays}";
                    for (var form = 0; form < blocked; form++)
                    {
                        // What stays has the same bytes every time: an earlier round may have taken what they reach.
                        Assert.True(guest.BlockJumpTarget(at, site.Length, form) || stays, $"{label}: form {form}");
                    }

                    var before = guest.Backend.WindowAccessCounters;
                    const ulong calls = 5;
                    for (var call = 1UL; call <= calls; call++)
                    {
                        var target = window + 0x100 * call;
                        var value = 0x7766_5544_1111_0000 + call;
                        Assert.Equal(added, guest.Call(function, target, value));
                        Assert.Equal(stored(value), site.Length == 2 ? (uint)guest.Read(target + offset) : guest.Read(target + offset));
                        Assert.Equal(added, guest.Call(function, target, value, 1)); // past the store, onto the bytes behind it
                    }

                    var after = guest.Backend.WindowAccessCounters;
                    var rewritten = !stays;
                    var moved = blocked == forms && !stays;
                    Assert.True(after.Moved - before.Moved == (moved ? 1 : 0), label);
                    Assert.True(after.Patched - before.Patched == (rewritten ? 1 : 0), label);
                    Assert.True(after.Unpatched - before.Unpatched == (rewritten ? 0 : 1), label);
                    // One that stays as it is works all the same: every access faults and is done in the trampoline.
                    Assert.True(after.SlowFaults - before.SlowFaults == (rewritten ? 0 : (long)calls - 1), label);
                    Assert.True(!guest.ReadCode(at, site.Length).AsSpan().SequenceEqual(site) == rewritten, label);
                    Assert.True(guest.ReadCode(at + (ulong)site.Length, behind.Length).AsSpan().SequenceEqual(behind) == !moved, label);
                }
            }
        });

    [NativeX64Fact]
    public Task WhatIsMovedToMakeRoomDoesWhatItDidWhereItStood() =>
        InWorker(nameof(WhatIsMovedToMakeRoomDoesWhatItDidWhereItStood), guest =>
        {
            var window = guest.MapFixed(0x12_0000_0000, 0x10000);
            var ordinary = guest.Map(0x10000);
            var returnsTwelve = guest.Emit(c => { c.mov(rax, 12); c.ret(); });
            // rax = what the return address points at: the bytes behind the call, whatever they are by now, tell its place.
            var returnAddress = guest.Emit(c => { c.mov(rax, __qword_ptr[rsp]); c.ret(); });
            foreach (var pointer in new[] { window, ordinary })
            {
                guest.Memory.TryWrite(pointer + 0x20, BitConverter.GetBytes(returnsTwelve));
                guest.Memory.TryWrite(pointer + 0x28, BitConverter.GetBytes(returnAddress));
            }

            // rdi and r8 are the pointer, rsi the value; what comes out in rax must not depend on any rewriting.
            (string Name, byte[] Site, Action<Assembler> Behind)[] cases =
            [
                // First, as what it reaches is close by, where trampolines go.
                ("a return", [0x48, 0x8B, 0x07], c => { c.ret(0); c.ud2(); }),
                ("mov edx, 4", [0x48, 0x8B, 0x07], c => c.mov(edx, 4)),
                ("a short register move", [0x48, 0x8B, 0x07], c => c.mov(rdx, rsi)),
                ("a taken branch", [0x48, 0x8B, 0x07], c => { var skip = c.CreateLabel(); c.jmp(skip); c.mov(rax, 0xBAD); c.Label(ref skip); c.nop(); }),
                ("a conditional branch", [0x48, 0x39, 0x37], c => { var skip = c.CreateLabel(); c.je(skip); c.mov(rsi, 0x700); c.Label(ref skip); c.mov(rax, rsi); }),
                ("a loop back to it", [0x48, 0x8B, 0x07], c => { var top = c.CreateLabel(); c.mov(ecx, 5); c.Label(ref top); c.add(rax, 0x12345678); c.dec(ecx); c.jnz(top); }),
                ("push and pop", [0x48, 0x8B, 0x07], c => { c.push(rax); c.push(rsi); c.pop(rdx); c.pop(rax); c.add(rax, rdx); }),
                ("its own stack slot", [0x48, 0x89, 0x37], c => { c.mov(__qword_ptr[rsp - 16], rsi); c.mov(rax, __qword_ptr[rsp - 16]); }),
                ("another access of the window", [0x48, 0x8B, 0x07], c => { c.mov(__qword_ptr[r8 + 0x40], rsi); c.add(rax, __qword_ptr[r8 + 0x40]); }),
                ("an address relative to it", [0x48, 0x8B, 0x07], c => { var here = c.CreateLabel(); c.lea(rdx, __[here]); c.Label(ref here); c.xor(rax, rdx); }),
                ("a load relative to it", [0x48, 0x8B, 0x07], c => { var here = c.CreateLabel(); c.mov(edx, __dword_ptr[here]); c.nop(); c.Label(ref here); c.nop(); c.mov(edx, 0x1234567); c.xor(rax, rdx); }),
                ("a call", [0x48, 0x8B, 0x07], c => { c.call(returnAddress); c.nop(); }),
                ("a call through a register", [0x4D, 0x8B, 0x08], c => { c.call(r10); c.nop(); }),
                ("behind a call through the window", [0xFF, 0x57, 0x20], c => { c.mov(edx, 4); c.add(rax, rdx); }),
                ("behind a call that looks where it came from", [0xFF, 0x57, 0x28], c => { c.mov(rdx, rsi); c.add(rax, rdx); }),
                ("two bytes", [0x8B, 0x07], c => { c.mov(edx, 0x01020304); c.add(rax, rdx); }),
                ("four bytes", [0x48, 0x8B, 0x47, 0x08], c => { c.cwde(); c.lea(edx, __[rsi + 4]); c.add(rax, rdx); }), // one byte is moved, and its jump reaches one address
            ];
            foreach (var (name, site, behind) in cases)
            {
                Console.Error.WriteLine($"[BLOCKED-WINDOW] {name}");
                var function = guest.Emit(c =>
                {
                    c.mov(r8, rdi);
                    c.mov(r10, returnAddress);
                    c.xor(eax, eax);
                    c.push(rax); // the stack is aligned for the call
                    c.pop(rcx);
                    c.db(site);
                    behind(c);
                    c.ret();
                });
                var at = function + (ulong)guest.ReadCode(function, 0x40).AsSpan().IndexOf(site);
                guest.Memory.TryWrite(ordinary, BitConverter.GetBytes(0x1111_2222_3333UL));
                guest.Memory.TryWrite(ordinary + 8, BitConverter.GetBytes(0x4444UL));
                var expected = guest.Call(function, ordinary, 0x55);
                for (var form = 0; form < site.Length; form++)
                {
                    // What one form reaches may be what an earlier case took.
                    guest.BlockJumpTarget(at, site.Length, form);
                }

                var before = guest.Backend.WindowAccessCounters;
                for (var call = 0; call < 4; call++)
                {
                    foreach (var pointer in new[] { window, ordinary })
                    {
                        guest.Memory.TryWrite(pointer, BitConverter.GetBytes(0x1111_2222_3333UL));
                        guest.Memory.TryWrite(pointer + 8, BitConverter.GetBytes(0x4444UL));
                        Assert.True(expected == guest.Call(function, pointer, 0x55), $"{name}: call {call} at 0x{pointer:X}");
                    }
                }

                var after = guest.Backend.WindowAccessCounters;
                Assert.True(after.Moved > before.Moved, $"{name}: nothing was moved, {after}");
                Assert.True((before.Unpatched, before.SlowFaults) == (after.Unpatched, after.SlowFaults), $"{name}: {after}");
            }
        });

    [NativeX64Fact]
    public Task ThreadsRunThroughCodeWhileWhatStandsBesideASiteIsMoved() =>
        InWorker(nameof(ThreadsRunThroughCodeWhileWhatStandsBesideASiteIsMoved), guest =>
        {
            const int Threads = 6, Rounds = 60, Loops = 2000;
            var window = guest.MapFixed(0x12_0000_0000, 0x10000);
            var ordinary = guest.Map(0x10000);
            var moved = guest.Backend.WindowAccessCounters.Moved;
            for (var round = 0; round < Rounds; round++)
            {
                // The site is rewritten once rdi changes to the window, late in a loop all threads are in. The moved
                // instruction is entered from the site and by a branch.
                var function = guest.Emit(c =>
                {
                    var top = c.CreateLabel();
                    var beside = c.CreateLabel();
                    c.mov(rax, rdi);
                    c.mov(ecx, Loops);
                    c.Label(ref top);
                    c.cmp(ecx, Loops / 2);
                    c.cmove(rax, rsi);
                    c.test(ecx, 1);
                    c.jne(beside);
                    c.db(0xF0, 0xFF, 0x00); // lock inc dword [rax]
                    c.Label(ref beside);
                    c.mov(edx, 4);
                    c.db(0xF0, 0x01, 0x90, 0x00, 0x01, 0x00, 0x00); // lock add [rax+0x100], edx
                    c.dec(ecx);
                    c.jnz(top);
                    c.ret();
                });
                var at = function + (ulong)guest.ReadCode(function, 0x40).AsSpan().IndexOf((ReadOnlySpan<byte>)[0xF0, 0xFF, 0x00]);
                for (var form = 0; form < 3; form++)
                {
                    guest.BlockJumpTarget(at, 3, form);
                }

                foreach (var pointer in new[] { ordinary, window })
                {
                    guest.Memory.TryWrite(pointer, new byte[0x200]);
                }

                guest.RunThreads(Threads, function, ordinary, window);
                Assert.Equal((ulong)(Threads * Loops / 2), (guest.Read(ordinary) & uint.MaxValue) + (guest.Read(window) & uint.MaxValue));
                Assert.Equal((ulong)(Threads * Loops * 4), (guest.Read(ordinary + 0x100) & uint.MaxValue) + (guest.Read(window + 0x100) & uint.MaxValue));
            }

            Assert.True(guest.Backend.WindowAccessCounters.Moved - moved >= Rounds / 2, guest.Backend.WindowAccessCounters.ToString());
        });

    /// <summary>
    /// A title's code is execute-only, so whoever reads it through guest memory opens the page for that and closes it
    /// again. A site of the same page that is rewritten meanwhile must not find the page closed between the two steps of
    /// its own: the write is managed code on a guest thread, where a fault ends the process.
    /// </summary>
    [Fact]
    public Task CodeIsRewrittenWhileItIsReadThroughGuestMemory() =>
        InWorker(nameof(CodeIsRewrittenWhileItIsReadThroughGuestMemory), guest =>
        {
            // Each site lies across two pages, which are opened one after the other: time for a reader to close the first.
            const int PageBytes = 0x1000, Before = 4;
            // Translated code is not rewritten any more once so many instructions have met the window: all new code looks.
            var Pages = GuestExecution.IsTranslated ? SharpEmu.Cpu.Translation.RegionTranslator.ManyLookUps : 2000;
            // The readers and the rewrite take turns at one lock and at the pages' protection, which costs a busy host with
            // few cores 100 ms a page. It then stops early: every page is a try of its own, so fewer of them prove less, not
            // something else.
            const int LeastPages = 100;
            var budget = TimeSpan.FromSeconds(45);
            var Code = ProgramAddresses.Beside(0xA_0000_0000);
            var window = guest.MapFixed(0x12_0000_0000, 0x10000);
            var image = new byte[(Pages + 1) * PageBytes];
            for (var page = 1; page <= Pages; page++)
            {
                // mov [rdi+disp32], rsi; ret
                byte[] function = [0x48, 0x89, 0xB7, .. BitConverter.GetBytes(page * 8), 0xC3];
                function.CopyTo(image, page * PageBytes - Before);
            }

            guest.Memory.Map(Code, (ulong)image.Length, 0, image, ProgramHeaderFlags.Execute);
            var current = Code;
            var done = false;
            var reads = 0L;
            var readers = Enumerable.Range(0, 2).Select(_ => new Thread(() =>
            {
                var bytes = new byte[64];
                while (!Volatile.Read(ref done))
                {
                    Assert.True(guest.Memory.TryRead(Volatile.Read(ref current), bytes));
                    Interlocked.Increment(ref reads);
                    GcSafePoint.Poll();
                }
            })).ToArray();
            var clock = Stopwatch.StartNew();
            Array.ForEach(readers, static reader => reader.Start());
            var rewritten = 0;
            for (var page = 1; page <= Pages && (rewritten < LeastPages || clock.Elapsed < budget); page++)
            {
                Volatile.Write(ref current, Code + (ulong)((page - 1) * PageBytes));
                guest.Call(Code + (ulong)(page * PageBytes - Before), window, (ulong)page);
                Assert.Equal((ulong)page, guest.Read(window + (ulong)page * 8));
                rewritten = page;
            }

            Volatile.Write(ref done, true);
            Array.ForEach(readers, static reader => reader.Join());
            Console.WriteLine($"[BLOCKED-WINDOW] {rewritten} pages rewritten, {reads} reads, {clock.Elapsed.TotalSeconds:F1} s");
            Assert.True(reads > rewritten, $"{reads} reads, {rewritten} pages");
            Assert.Equal(rewritten, guest.Backend.WindowAccessCounters.Patched);
            Assert.Equal(0, guest.Backend.WindowAccessCounters.SlowFaults);
        });

    /// <summary>
    /// What stands behind a short site decides where its jump can go, mostly somewhere no other has a jump yet. A title
    /// has tens of thousands of them, so the memory each of those places takes counts.
    /// </summary>
    [NativeX64Fact]
    public Task ShortSitesTakeOnePageEachWhereTheirJumpsGo() =>
        InWorker(nameof(ShortSitesTakeOnePageEachWhereTheirJumpsGo), guest =>
        {
            const int Sites = 100;
            var window = guest.MapFixed(0x12_0000_0000, 0x10000);
            guest.Memory.TryWrite(window, BitConverter.GetBytes(3UL));
            var function = guest.Emit(c =>
            {
                c.xor(eax, eax);
                for (var index = 0; index < Sites; index++)
                {
                    c.add(rax, __qword_ptr[rdi]); // three bytes; the two behind them are the highest of the jump's distance
                    c.mov(edx, 0x100 + index);
                }

                c.ret();
            });

            Assert.Equal(3UL * Sites, guest.Call(function, window, 0));
            var counters = guest.Backend.WindowAccessCounters;
            Assert.Equal((Sites, 0L), (counters.Patched, counters.Unpatched));
            Assert.InRange(counters.CodeBytes, Sites * 0x1000, Sites * 0x1000 + 0x20000);
        });

    /// <summary>
    /// Rosetta closes a page to writes when a thread runs code of it that is not translated yet, whatever this process
    /// asked for a moment before, and passes some of the faults that follow on. Without anyone here changing a
    /// protection, a write to a page other threads run must still be made, and be seen by all of them.
    /// </summary>
    [NativeX64Fact]
    public Task CodeIsRewrittenWhileOtherThreadsRunItsPage() =>
        InWorker(nameof(CodeIsRewrittenWhileOtherThreadsRunItsPage), _ =>
        {
            const int Threads = 4, Writes = 3000, Functions = 256, FunctionBytes = 16;
            nint code;
            unsafe
            {
                code = (nint)HostMemory.Alloc(null, Functions * FunctionBytes, HostMemory.MEM_RESERVE | HostMemory.MEM_COMMIT, HostMemory.PAGE_READWRITE);
                Assert.NotEqual(0, code);
                for (var index = 0; index < Functions; index++)
                {
                    // mov eax, 0x11223300; ret
                    ((ReadOnlySpan<byte>)[0xB8, 0x00, 0x33, 0x22, 0x11, 0xC3]).CopyTo(new Span<byte>((void*)(code + index * FunctionBytes), FunctionBytes));
                }

                Assert.True(HostMemory.Protect((void*)code, Functions * FunctionBytes, HostMemory.PAGE_EXECUTE, out var _));
            }

            // The version of a function is odd while it is being rewritten.
            var versions = new int[Functions];
            var values = new int[Functions];
            var done = false;
            long checkedRuns = 0, wrong = 0;
            var runners = Enumerable.Range(1, Threads).Select(seed => new Thread(() =>
            {
                var random = new System.Random(seed);
                while (!Volatile.Read(ref done))
                {
                    var index = random.Next(Functions);
                    var version = Volatile.Read(ref versions[index]);
                    var value = Volatile.Read(ref values[index]);
                    var result = Run(index);
                    if ((version & 1) == 0 && Volatile.Read(ref versions[index]) == version)
                    {
                        Interlocked.Increment(ref checkedRuns);
                        Interlocked.Add(ref wrong, result == (0x11223300 | value) ? 0 : 1);
                    }

                    GcSafePoint.Poll();
                }
            })).ToArray();
            Array.ForEach(runners, static runner => runner.Start());
            var choices = new System.Random(99);
            // On a loaded machine the runners may hardly be scheduled during the first writes: it goes on until they have run.
            var limit = System.Diagnostics.Stopwatch.StartNew();
            for (var write = 0; write < Writes || (Volatile.Read(ref checkedRuns) <= Writes && limit.Elapsed < TimeSpan.FromSeconds(60)); write++)
            {
                var index = choices.Next(Functions);
                var value = choices.Next(256);
                Interlocked.Increment(ref versions[index]);
                unsafe
                {
                    Assert.True(HostMemory.WriteCode((void*)(code + index * FunctionBytes + 1), [(byte)value]), $"write {write}");
                }

                Assert.Equal(0x11223300 | value, Run(index));
                Volatile.Write(ref values[index], value);
                Interlocked.Increment(ref versions[index]);
            }

            Volatile.Write(ref done, true);
            Array.ForEach(runners, static runner => runner.Join());
            Assert.True(checkedRuns > Writes, $"{checkedRuns} runs");
            Assert.Equal(0, wrong);

            unsafe int Run(int index) => ((delegate* unmanaged<int>)(code + index * FunctionBytes))();
        });

    /// <summary>The same for trampolines: a new one is written into a page whose others are running.</summary>
    [NativeX64Fact]
    public Task SitesAreRewrittenWhileThreadsRunTheTrampolinesBesideTheirs() =>
        InWorker(nameof(SitesAreRewrittenWhileThreadsRunTheTrampolinesBesideTheirs), guest =>
        {
            const int Threads = 4, Sites = 6000, SiteBytes = 16, Near = 32;
            const ulong Code = 0xA_0000_0000;
            var window = guest.MapFixed(0x12_0000_0000, 0x10000);
            var image = new byte[Sites * SiteBytes];
            for (var site = 0; site < Sites; site++)
            {
                // mov [rdi+disp32], rsi; ret
                byte[] function = [0x48, 0x89, 0xB7, .. BitConverter.GetBytes(site * 8), 0xC3];
                function.CopyTo(image, site * SiteBytes);
            }

            guest.Memory.Map(Code, (ulong)image.Length, 0, image, ProgramHeaderFlags.Execute);
            var rewritten = 0;
            var done = false;
            var runs = 0L;
            var runners = Enumerable.Range(1, Threads).Select(seed => new Thread(() =>
            {
                var random = new System.Random(seed);
                while (!Volatile.Read(ref done))
                {
                    GcSafePoint.Poll();
                    var count = Volatile.Read(ref rewritten);
                    if (count == 0)
                    {
                        continue;
                    }

                    // Those written last are in the page the next one goes to. None of these faults any more.
                    var site = count - 1 - random.Next(Math.Min(count, Near));
                    unsafe
                    {
                        ((delegate* unmanaged<ulong, ulong, void>)(Code + (ulong)(site * SiteBytes)))(window, (ulong)site);
                    }

                    Interlocked.Increment(ref runs);
                }
            })).ToArray();
            Array.ForEach(runners, static runner => runner.Start());
            for (var site = 0; site < Sites; site++)
            {
                guest.Call(Code + (ulong)(site * SiteBytes), window, (ulong)site);
                Assert.Equal((ulong)site, guest.Read(window + (ulong)site * 8));
                Volatile.Write(ref rewritten, site + 1);
            }

            Volatile.Write(ref done, true);
            Array.ForEach(runners, static runner => runner.Join());
            Assert.True(runs > Sites, $"{runs} runs");
            Assert.Equal(Sites, guest.Backend.WindowAccessCounters.Patched);
            Assert.Equal(0, guest.Backend.WindowAccessCounters.SlowFaults);
        });

    /// <summary>The first again, made to happen: the page is closed while its recorded protection says it is open.</summary>
    [NativeX64Fact]
    public Task CodeIsWrittenToAPageThatIsClosedBehindItsRecordedProtection() =>
        InWorker(nameof(CodeIsWrittenToAPageThatIsClosedBehindItsRecordedProtection), _ =>
        {
            unsafe
            {
                const int PageBytes = 0x1000, ReadAndExecute = 5;
                var code = (byte*)HostMemory.Alloc(null, 2 * PageBytes, HostMemory.MEM_RESERVE | HostMemory.MEM_COMMIT, HostMemory.PAGE_EXECUTE_READWRITE);
                Assert.True(code != null);
                Assert.Equal(0, ChangeNativeProtection((nint)code, 2 * PageBytes, ReadAndExecute));

                // mov eax, 0x11223344; ret, across both pages
                var function = code + PageBytes - 3;
                byte[] bytes = [0xB8, 0x44, 0x33, 0x22, 0x11, 0xC3];
                Assert.True(HostMemory.WriteCode(function, bytes));
                Assert.Equal(bytes, new ReadOnlySpan<byte>(function, bytes.Length).ToArray());
                Assert.Equal(0x11223344, ((delegate* unmanaged<int>)function)());
                Assert.NotEqual((nuint)0, HostMemory.Query(code, out var information));
                Assert.Equal(HostMemory.PAGE_EXECUTE_READWRITE, information.Protect);
            }
        });

    // The worker runs a fault that is refused: it ends there, and says why.
    private static async Task DiesInWorker(string method, Action<Guest> body, params string[] expected)
    {
        if (!IsSupportedHost)
        {
            return;
        }

        if (IsWorker)
        {
            await InWorker(method, body);
            return;
        }

        var report = Path.GetTempFileName();
        try
        {
            var result = await Gen5NativeReturnSmokeTests.RunIsolatedWorker(typeof(BlockedWindowExecutionTests), method, report);
            Assert.True(result.Completed, result.Output);
            Assert.True(result.ExitCode != 0 && File.ReadAllText(report).Length == 0, result.Output);
            Assert.All(expected, text => Assert.Contains(text, result.Output));
        }
        finally
        {
            File.Delete(report);
        }
    }

    [DllImport("libc", EntryPoint = "mprotect")]
    private static extern int ChangeNativeProtection(nint address, nuint bytes, int protection);

    [DllImport("libc", EntryPoint = "mmap")]
    private static extern nint MapNative(nint address, nuint bytes, int protection, int flags, int file, long offset);

    [NativeX64Fact]
    public Task NeighbouringShortSitesKeepTheirJumpsWhateverTheOrderTheyAreRewrittenIn() =>
        InWorker(nameof(NeighbouringShortSitesKeepTheirJumpsWhateverTheOrderTheyAreRewrittenIn), guest =>
        {
            var window = guest.MapFixed(0x16_0000_0000, 0x10000);
            var ordinary = guest.Map(0x10000);
            // Stores of rcx through rdi, rsi and rdx. A site is rewritten when its own pointer is in the window, so the
            // pointers choose the order; a short one's jump ends in the bytes of the next.
            byte[][][] rows =
            [
                [[0x89, 0x0F], [0x89, 0x0E], [0x89, 0x0A]],
                [[0x48, 0x89, 0x0F], [0x48, 0x89, 0x0E], [0x48, 0x89, 0x0A]],
                [[0x48, 0x89, 0x4F, 0x00], [0x48, 0x89, 0x4E, 0x00], [0x48, 0x89, 0x4A, 0x00]],
                [[0x89, 0x0F], [0x48, 0x89, 0x0E], [0x48, 0x89, 0x4A, 0x00]],
                [[0x48, 0x89, 0x4F, 0x00], [0x89, 0x0E], [0x48, 0x89, 0x8A, 0, 0, 0, 0]],
                [[0x89, 0x0F], [0x48, 0x89, 0x8E, 0, 0, 0, 0], [0x89, 0x0A]],
            ];
            int[][] orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
            var value = 0x1000UL;
            foreach (var row in rows)
            {
                foreach (var order in orders)
                {
                    var function = guest.Emit(c =>
                    {
                        c.mov(rcx, rdi);
                        c.shr(rcx, 48);
                        c.shl(rdi, 16);
                        c.shr(rdi, 16);
                        foreach (var site in row)
                        {
                            c.db(site);
                        }

                        c.mov(eax, 0x600D);
                        c.ret();
                    });
                    var before = guest.Backend.WindowAccessCounters;
                    for (var step = 1; step <= order.Length; step++)
                    {
                        // The step's site for the first time, then every mix of those rewritten so far.
                        var known = order[..step];
                        foreach (var mix in Enumerable.Range(0, 8).Where(mix => known.Contains(order[step - 1]) && Enumerable.Range(0, 3).All(site => (mix & (1 << site)) == 0 || known.Contains(site))).Reverse())
                        {
                            value++;
                            var pointers = new ulong[3];
                            for (var site = 0; site < 3; site++)
                            {
                                pointers[site] = ((mix & (1 << site)) != 0 ? window : ordinary) + 0x100 * (ulong)(site + 1);
                            }

                            Assert.Equal(0x600DUL, guest.Call(function, pointers[0] | (value << 48), pointers[1], pointers[2]));
                            Assert.All(pointers, pointer => Assert.Equal(value, guest.Read(pointer) & 0xFFFF));
                        }

                        var now = guest.Backend.WindowAccessCounters;
                        // One may have been moved for its neighbour before its own turn.
                        Assert.InRange(now.Patched + now.Unpatched + now.Moved - before.Patched - before.Unpatched - before.Moved, step, order.Length + 1);
                    }

                    // One whose jump leaned on a site rewritten after it may have lost it, until its next fault.
                    var after = guest.Backend.WindowAccessCounters;
                    Assert.True(after.Unpatched == before.Unpatched, $"[{string.Join(' ', row.Select(Convert.ToHexString))}] in order {string.Join(' ', order)}: {before} {after}");
                    Assert.True(after.SlowFaults - before.SlowFaults <= 2, $"{before} {after}");
                }
            }

            var counters = guest.Backend.WindowAccessCounters;
            Assert.True(counters.AimedAnew > 0, "no jump leaned on a neighbour");
        });

    [Fact]
    public Task ASiteBesideAnInstructionRewrittenForAnotherReasonKeepsItsJump() =>
        InWorker(nameof(ASiteBesideAnInstructionRewrittenForAnotherReasonKeepsItsJump), guest =>
        {
            var window = guest.MapFixed(0x16_0000_0000, 0x10000);
            // ADCX faults under Rosetta and is rewritten after some faults (HotSitePatch): next to a short store, and with
            // an operand in the window itself.
            var function = guest.Emit(c =>
            {
                c.mov(rax, rsi);
                c.mov(rcx, rsi);
                c.clc();
                c.mov(__qword_ptr[rdi], rcx);
                c.adcx(rax, rcx);
                c.adcx(rax, __qword_ptr[rdi]);
                c.ret();
            });
            for (var call = 1UL; call <= 50; call++)
            {
                Assert.Equal(3 * call, guest.Call(function, window + 0x10 * call, call));
                Assert.Equal(call, guest.Read(window + 0x10 * call));
            }
        });

    [NativeX64Fact]
    public Task SteppedAccessesAreRewrittenBeforeOneOfThemMeetsTheWindow() =>
        InWorker(nameof(SteppedAccessesAreRewrittenBeforeOneOfThemMeetsTheWindow), guest =>
        {
            var window = guest.MapFixed(0x16_0000_0000, 0x10000);
            var ordinary = guest.Map(0x10000);
            var stepped = guest.Emit(c =>
            {
                c.vpcmpeqd(xmm0, xmm0, xmm0);
                c.vmovq(xmm1, rsi);
                c.vmaskmovps(__xmmword_ptr[rdi], xmm0, xmm1);
                c.vpmaskmovq(xmm2, xmm0, __xmmword_ptr[rdi]);
                c.vmovq(rax, xmm2);
                c.vxorps(xmm3, xmm3, xmm3);
                c.vcvtps2ph(__qword_ptr[rdi + 0x10], xmm3, 0);
                c.vcvtps2ph(__xmmword_ptr[rdi + 0x10], ymm3, 0);
                c.ret();
            });
            var plain = guest.Emit(c => { c.mov(__qword_ptr[rdi], rsi); c.ret(); });
            guest.Scan(stepped, plain);
            // A title that stays out of the window runs its code as it is.
            var code = guest.ReadCode(stepped, 0x30);
            Assert.Equal(7UL, guest.Call(stepped, ordinary, 7));
            Assert.Equal(code, guest.ReadCode(stepped, 0x30));
            Assert.Equal(0, guest.Backend.WindowAccessCounters.Patched);
            // The first access of any kind in there takes them along.
            guest.Call(plain, window, 1);
            Assert.Equal(5, guest.Backend.WindowAccessCounters.Patched);
            Assert.Equal(8UL, guest.Call(stepped, window + 0x20, 8));
            Assert.Equal(8UL, guest.Read(window + 0x20));
            Assert.Equal(9UL, guest.Call(stepped, ordinary, 9));
        });

    /// <summary>
    /// Rosetta does some instructions in steps, and where a fault meets it between two it ends the process before any
    /// handler runs. Each form a title for the console can contain faults here once, with two sets of vector registers:
    /// all ones, and ones above a clear lower half, for which a masked access starts in the middle.
    /// </summary>
    [NativeX64Fact]
    public async Task EveryFormThatEndsTheProcessWhenItFaultsIsFoundAtLoad()
    {
        if (!IsSupportedHost)
        {
            return;
        }

        var forms = FaultingForms().ToArray();
        if (IsWorker)
        {
            GuestAddressWindow.EnabledOverride = true;
            using var guest = new Guest();
            guest.FaultInEachForm(forms, Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.FaultWorkerReportVariable)!);
            return;
        }

        Assert.True(forms.Length > 700, $"{forms.Length} forms");
        var report = Path.GetTempFileName();
        var ended = new List<string>();
        try
        {
            // The worker writes down what it is about to run. When it ends early the next one goes on behind that.
            while (true)
            {
                var result = await Gen5NativeReturnSmokeTests.RunIsolatedWorker(typeof(BlockedWindowExecutionTests), nameof(EveryFormThatEndsTheProcessWhenItFaultsIsFoundAtLoad), report);
                var last = File.ReadAllLines(report)[^1];
                if (last == Completed)
                {
                    Assert.True(result.ExitCode == 0, result.Output);
                    break;
                }

                var why = result.Output.Split('\n').FirstOrDefault(static line => line.Contains("rosetta error") || line.Contains("[FATAL]")) ?? result.Output;
                ended.Add($"{forms[int.Parse(last) / 2].Code} ({(int.Parse(last) % 2 == 0 ? "ones" : "upper half")}): {why.Trim()}");
                Assert.True(ended.Count < 200, string.Join('\n', ended));
            }
        }
        finally
        {
            File.Delete(report);
        }

        Assert.True(ended.Count == 0, $"{ended.Count} ended the process:\n{string.Join('\n', ended)}");
    }

    // Every form with a memory operand of the instruction sets the console's CPU has, on [rdi], less those the scan at load finds.
    private static IEnumerable<Instruction> FaultingForms()
    {
        CpuidFeature[] features =
        [
            CpuidFeature.INTEL8086, CpuidFeature.INTEL186, CpuidFeature.INTEL286, CpuidFeature.INTEL386, CpuidFeature.INTEL486, CpuidFeature.X64, CpuidFeature.CMOV,
            CpuidFeature.CX8, CpuidFeature.CMPXCHG16B, CpuidFeature.FPU, CpuidFeature.FPU287, CpuidFeature.FPU387, CpuidFeature.MMX, CpuidFeature.SSE, CpuidFeature.SSE2, CpuidFeature.SSE3,
            CpuidFeature.SSSE3, CpuidFeature.SSE4_1, CpuidFeature.SSE4_2, CpuidFeature.POPCNT, CpuidFeature.LZCNT, CpuidFeature.BMI1, CpuidFeature.BMI2, CpuidFeature.MOVBE,
            CpuidFeature.AVX, CpuidFeature.AVX2, CpuidFeature.FMA, CpuidFeature.F16C, CpuidFeature.AES, CpuidFeature.PCLMULQDQ,
        ];
        foreach (var code in Enum.GetValues<Code>())
        {
            var info = code.ToOpCode();
            if (!info.IsInstruction || !info.Mode64 || info.IsPrivileged || info.Encoding is not (EncodingKind.Legacy or EncodingKind.VEX) || info.OpCount == 0 ||
                !code.CpuidFeatures().All(features.Contains) || code.FlowControl() != FlowControl.Next || code.IsStackInstruction() ||
                info.Mnemonic is Mnemonic.Lea or Mnemonic.Prefetchnta or Mnemonic.Prefetcht0 or Mnemonic.Prefetcht1 or Mnemonic.Prefetcht2 or Mnemonic.Prefetch or Mnemonic.Prefetchw or
                    Mnemonic.Nop or Mnemonic.Reservednop or Mnemonic.Bound or Mnemonic.Les or Mnemonic.Lds ||
                // They load what the CPU works by: control words, whole states, segments and descriptor tables.
                info.Mnemonic is Mnemonic.Fldcw or Mnemonic.Fldenv or Mnemonic.Frstor or Mnemonic.Ldmxcsr or Mnemonic.Vldmxcsr or Mnemonic.Lss or Mnemonic.Lfs or Mnemonic.Lgs or
                    Mnemonic.Sgdt or Mnemonic.Sidt or Mnemonic.Sldt or Mnemonic.Str or Mnemonic.Smsw or Mnemonic.Lar or Mnemonic.Lsl or Mnemonic.Verr or Mnemonic.Verw ||
                code.ToString().Contains("Sreg", StringComparison.Ordinal))
            {
                continue;
            }

            var instruction = new Instruction { Code = code };
            var memory = false;
            var known = true;
            for (var operand = 0; operand < info.OpCount; operand++)
            {
                var kind = info.GetOpKind(operand).ToString();
                if (kind.StartsWith("seg_r", StringComparison.Ordinal) && info.Mnemonic is Mnemonic.Maskmovq or Mnemonic.Maskmovdqu or Mnemonic.Vmaskmovdqu)
                {
                    memory = true;
                    instruction.SetOpKind(operand, OpKind.MemorySegRDI);
                }
                else if (kind.StartsWith("mem", StringComparison.Ordinal) && !kind.StartsWith("mem_offs", StringComparison.Ordinal) || kind.Contains("_or_mem", StringComparison.Ordinal))
                {
                    memory = true;
                    instruction.SetOpKind(operand, OpKind.Memory);
                    instruction.MemoryBase = Register.RDI;
                    instruction.MemoryIndex = kind.Contains("vsib", StringComparison.Ordinal) ? kind.EndsWith('y') ? Register.YMM3 : Register.XMM3 : Register.None;
                }
                else if (kind.StartsWith("imm", StringComparison.Ordinal))
                {
                    instruction.SetOpKind(operand, kind switch
                    {
                        "imm8" or "imm8_const_1" => OpKind.Immediate8, "imm8sex16" => OpKind.Immediate8to16, "imm8sex32" => OpKind.Immediate8to32, "imm8sex64" => OpKind.Immediate8to64,
                        "imm16" => OpKind.Immediate16, "imm32" => OpKind.Immediate32, "imm32sex64" => OpKind.Immediate32to64, _ => OpKind.Immediate8,
                    });
                    instruction.SetImmediate(operand, 1);
                }
                else
                {
                    var number = operand + 1; // rcx, rdx and rax among others: none is rdi, and every operand has its own
                    var register = kind.StartsWith("r8", StringComparison.Ordinal) ? Register.AL + number
                        : kind.StartsWith("r16", StringComparison.Ordinal) ? Register.AX + number
                        : kind.StartsWith("r32", StringComparison.Ordinal) ? Register.EAX + number
                        : kind.StartsWith("r64", StringComparison.Ordinal) ? Register.RAX + number
                        : kind.StartsWith("mm", StringComparison.Ordinal) ? Register.MM0 + number
                        : kind.StartsWith("xmm", StringComparison.Ordinal) ? Register.XMM0 + (kind == "xmm0" ? 0 : number + 3)
                        : kind.StartsWith("ymm", StringComparison.Ordinal) ? Register.YMM0 + number + 3
                        : Enum.TryParse<Register>(kind, ignoreCase: true, out var named) ? named
                        : Register.None;
                    known &= register != Register.None;
                    instruction.SetOpKind(operand, OpKind.Register);
                    instruction.SetOpRegister(operand, register);
                }
            }

            if (memory && known && !DirectExecutionBackend.IsSteppedAccess(in instruction))
            {
                yield return instruction;
            }
        }
    }

    [Fact]
    public Task AGatherTakesElementsFromBothSidesOfTheWindowsEdges() =>
        InWorker(nameof(AGatherTakesElementsFromBothSidesOfTheWindowsEdges), guest =>
        {
            const ulong end = GuestAddressWindow.End;
            var across = guest.MapFixed(end - 0x8000, 0x10000);
            var window = guest.MapFixed(0x16_0000_0000, 0x10000);
            var ordinary = guest.Map(0x10000);
            var gather = guest.Emit(c =>
            {
                c.vmovdqu(ymm0, __ymmword_ptr[rdi]);
                c.vpcmpeqd(ymm1, ymm1, ymm1);
                c.AddInstruction(Instruction.Create(Code.VEX_Vpgatherqq_ymm_vm64y_ymm, Register.YMM2, new MemoryOperand(Register.None, Register.YMM0, 1, 0, 8), Register.YMM1));
                c.vmovdqu(__ymmword_ptr[rsi], ymm2);
                c.vzeroupper();
                c.xor(eax, eax);
                c.ret();
            });
            var plain = guest.Emit(c => { c.mov(__qword_ptr[rdi], rsi); c.ret(); });
            guest.Scan(gather, plain);
            guest.Call(plain, window, 1);
            ulong[] places = [window, ordinary, across, end - 8, end, end + 0x7FF8, window + 0xFFF8, ordinary + 0xFFF8];
            for (var index = 0; index < places.Length; index++)
            {
                Assert.True(guest.Memory.TryWrite(places[index], BitConverter.GetBytes(0xE1E0_0000UL + (ulong)index)));
            }

            var list = ordinary + 0x100;
            for (var first = 0; first < places.Length; first++)
            {
                for (var element = 0; element < 4; element++)
                {
                    Assert.True(guest.Memory.TryWrite(list + 8 * (ulong)element, BitConverter.GetBytes(places[(first + 3 * element) % places.Length])));
                }

                Assert.Equal(0UL, guest.Call(gather, list, list + 0x100));
                for (var element = 0; element < 4; element++)
                {
                    Assert.Equal(0xE1E0_0000UL + (ulong)((first + 3 * element) % places.Length), guest.Read(list + 0x100 + 8 * (ulong)element));
                }
            }
        }, usesWindowEnd: true);

    [Fact]
    public Task TheEmulatorsOwnStubsAreRewrittenOnTheirFirstAccessWhateverTheBytesBehindIt() =>
        InWorker(nameof(TheEmulatorsOwnStubsAreRewrittenOnTheirFirstAccessWhateverTheBytesBehindIt), guest =>
        {
            const ulong text = 0, other = 0x100, wide = 0x200, otherWide = 0x300, target = 0x400;
            var window = guest.MapFixed(0x16_0000_0000, 0x10000);
            var ordinary = guest.Map(0x10000);
            foreach (var place in new[] { window, ordinary })
            {
                Assert.True(guest.Memory.TryWrite(place + text, "a window in memory\0"u8.ToArray()));
                Assert.True(guest.Memory.TryWrite(place + other, "a winDow\0"u8.ToArray()));
                Assert.True(guest.Memory.TryWrite(place + other + 0x20, "dow\0"u8.ToArray()));
                Assert.True(guest.Memory.TryWrite(place + wide, System.Text.Encoding.Unicode.GetBytes("a window\0")));
                Assert.True(guest.Memory.TryWrite(place + otherWide, System.Text.Encoding.Unicode.GetBytes("a winner\0")));
            }

            byte[] Intrinsic(string nid) => DirectExecutionBackend.NativeImportIntrinsicCode(nid, 0).ToArray();
            var slow = guest.UnexpectedSlowPath;
            // Second arguments below 0x1000 that are places in the memory are marked as pointers.
            foreach (var (name, code, first, second, isPointer, third) in new (string, IReadOnlyList<byte>, ulong, ulong, bool, ulong)[]
            {
                ("strlen", Intrinsic("j4ViWNHEgww"), text, 0, false, 0),
                ("strnlen", Intrinsic("5jNubw4vlAA"), text, 5, false, 0),
                ("wcslen", Intrinsic("LHMrG7e8G78"), wide, 0, false, 0),
                ("strcmp", Intrinsic("Ovb2dSJOAuE"), text, other, true, 0),
                ("strncmp", Intrinsic("aesyjrHVWy4"), text, other, true, 5),
                ("strcasecmp", Intrinsic("AV6ipCNa4Rw"), text, other, true, 0),
                ("strstr", Intrinsic("viiwFMaNamA"), text, other + 0x20, true, 0),
                ("wcscmp", Intrinsic("pNtJdE3x49E"), wide, otherWide, true, 0),
                ("wcsncmp", Intrinsic("E8wCoUEbfzk"), wide, otherWide, true, 6),
                ("strcpy", Intrinsic("kiZSXIWd9vg"), target, text, true, 0),
                ("byte memcpy", Intrinsic("Q3VBxCXhUHs"), target, text, true, 0x33),
                ("byte memset", Intrinsic("8zTFvBIAIN8"), target, 0x5A, false, 0x33),
                ("memcpy", DirectExecutionBackend.EmitGuestMemoryCopyStub(slow), target, text, true, 0x7B),
                ("memset", DirectExecutionBackend.EmitGuestMemorySetStub(slow), target, 0x5B, false, 0x7B),
                ("fast memcpy", DirectExecutionBackend.EmitGuestRosettaMemoryCopyStub(slow), target, other, true, 0x7B),
                ("fast memset", DirectExecutionBackend.EmitGuestRosettaMemorySetStub(slow), target, 0x5C, false, 0x7B),
                ("strchr", DirectExecutionBackend.EmitGuestStrchrStub(slow), text, 'w', false, 0),
                ("wcschr", DirectExecutionBackend.EmitGuestWcschrStub(slow), wide, 'w', false, 0),
            })
            {
                var stub = guest.EmitStub(EmittedStubLayout.WithRoomForJumps(code));
                var results = new List<ulong>();
                var before = guest.Backend.WindowAccessCounters;
                foreach (var place in new[] { ordinary, window, window, ordinary, window })
                {
                    var value = guest.Call(stub, place + first, isPointer ? place + second : second, third);
                    results.Add(value - place < 0x1000 ? value - place : value);
                    Assert.True(guest.ReadBytes(place, 0x500).AsSpan().SequenceEqual(guest.ReadBytes(ordinary, 0x500)), name);
                }

                Assert.True(results.TrueForAll(value => value == results[0]), $"{name}: {string.Join(", ", results.Select(value => value.ToString("X")))}");
                var after = guest.Backend.WindowAccessCounters;
                Assert.True(after.Patched > before.Patched, $"{name}: nothing was rewritten");
                Assert.True(after.Unpatched == 0 && after.SlowFaults == 0, $"{name}: {after}");
            }
        });

    [Fact]
    public Task CodeTheGuestReplacesIsTranslatedAgain() =>
        InWorker(nameof(CodeTheGuestReplacesIsTranslatedAgain), guest =>
        {
            var window = guest.MapFixed(0x16_0000_0000, 0x10000);
            byte[] store = [0x48, 0x89, 0x37, 0x31, 0xC0, 0xC3, 0x90, 0x90]; // mov [rdi], rsi; xor eax, eax; ret
            byte[] load = [0x48, 0x8B, 0x07, 0x48, 0x01, 0xF0, 0xC3, 0x90]; // mov rax, [rdi]; add rax, rsi; ret
            var function = guest.Emit(c => c.db(store));
            Assert.Equal(0UL, guest.Call(function, window, 0x111));
            Assert.Equal(0UL, guest.Call(function, window + 8, 0x222));
            guest.ReplaceCode(function, load);
            Assert.Equal(0x111UL + 5, guest.Call(function, window, 5));
            Assert.Equal(0x222UL + 6, guest.Call(function, window + 8, 6));
            guest.ReplaceCode(function, store);
            Assert.Equal(0UL, guest.Call(function, window, 0x333));
            Assert.Equal(0x333UL, guest.Read(window));
        });

    /// <summary>
    /// A JIT writes over the constant behind a short access. A jump there would lean on the constant's bytes and go
    /// elsewhere with the new ones, so in code the guest can write a short access stays and faults.
    /// </summary>
    [NativeX64Fact]
    public Task AShortSiteDoesNotLeanOnCodeTheGuestCanWrite() =>
        InWorker(nameof(AShortSiteDoesNotLeanOnCodeTheGuestCanWrite), guest =>
        {
            const ulong Code = 0xB_0000_0000;
            var window = guest.MapFixed(0x16_0000_0000, 0x10000);
            Assert.True(guest.Memory.TryWrite(window, BitConverter.GetBytes(0x7_0000_0000UL)));
            byte[] code =
            [
                0x48, 0x8B, 0x07,                               // mov rax, [rdi]
                0xB9, 0x21, 0x32, 0x43, 0x14,                   // mov ecx, 0x14433221
                0x48, 0x01, 0xC8,                               // add rax, rcx
                0x48, 0x89, 0x87, 0x00, 0x01, 0x00, 0x00, 0xC3, // mov [rdi+0x100], rax; ret
            ];
            guest.Memory.Map(Code, 0x1000, 0, code, ProgramHeaderFlags.Read | ProgramHeaderFlags.Write | ProgramHeaderFlags.Execute);
            foreach (var constant in new uint[] { 0x1443_3221, 0x2554_4332, 0x0665_5443, 0x1443_3221 })
            {
                Assert.True(guest.Memory.TryWrite(Code + 4, BitConverter.GetBytes(constant)));
                for (var call = 0; call < 3; call++)
                {
                    Assert.Equal(0x7_0000_0000UL + constant, guest.Call(Code, window));
                    Assert.Equal(0x7_0000_0000UL + constant, guest.Read(window + 0x100));
                }
            }

            Assert.Equal(code.AsSpan(0, 3).ToArray(), guest.ReadCode(Code, 3));
            var counters = guest.Backend.WindowAccessCounters;
            // The long one behind it stands on bytes of its own.
            Assert.Equal((1L, 1L, 0L, 11L), (counters.Patched, counters.Unpatched, counters.Moved, counters.SlowFaults));
        });

    /// <summary>
    /// The loader moves instructions of the image into trampolines of its own, in memory that is writable. Nobody writes
    /// there afterwards, so a short access is rewritten as in the image. Taken for the guest's own code, 2,811 accesses of
    /// one title kept faulting, 3.9 million times in four minutes, and it ran at 2 to 7 fps instead of 43.
    /// </summary>
    [NativeX64Fact]
    public Task AShortSiteInTheLoadersTrampolinesIsRewritten() =>
        InWorker(nameof(AShortSiteInTheLoadersTrampolinesIsRewritten), guest =>
        {
            var window = guest.MapFixed(0x16_0000_0000, 0x10000);
            Assert.True(guest.Memory.TryWrite(window, BitConverter.GetBytes(0x7_0000_0000UL)));
            Assert.True(guest.Memory.TryAllocateWithinRange(0xB_0000_0000, 0xB_1000_0000, 0x1000, out var trampolines));
            byte[] code =
            [
                0x48, 0x8B, 0x07,                               // mov rax, [rdi]
                0xB9, 0x21, 0x32, 0x43, 0x14,                   // mov ecx, 0x14433221
                0x48, 0x01, 0xC8, 0xC3,                         // add rax, rcx; ret
            ];
            Assert.True(guest.Memory.TryWrite(trampolines, code));
            for (var call = 0; call < 4; call++)
            {
                Assert.Equal(0x7_1443_3221UL, guest.Call(trampolines, window));
            }

            var counters = guest.Backend.WindowAccessCounters;
            Assert.Equal((1L, 0L, 0L), (counters.Patched, counters.Unpatched, counters.SlowFaults));
        });

    /// <summary>
    /// The instruction behind a short site is to be moved, its first byte is written and the rest cannot be: it lies
    /// across the end of the memory code can be written to. #UD stands there from then on and has to lead to what the
    /// instruction did.
    /// </summary>
    [NativeX64Fact]
    public Task AnInstructionThatWasRewrittenOnlyHalfWayStillRuns() =>
        InWorker(nameof(AnInstructionThatWasRewrittenOnlyHalfWayStillRuns), guest =>
        {
            const ulong Page = 0xB_0000_0000, End = Page + 0x10000, Function = End - 4;
            const int ReadAndExecute = 5, AllProtections = 7, PrivateFixedAnonymous = 0x1012;
            var window = guest.MapFixed(0x16_0000_0000, 0x10000);
            byte[] code = [0x48, 0x8B, 0x07, 0xB9, 0x21, 0x32, 0x43, 0x14, 0x48, 0x01, 0xC8, 0xC3]; // mov rax, [rdi]; mov ecx, imm32; add rax, rcx; ret
            unsafe
            {
                Assert.True(HostMemory.Alloc((void*)Page, 0x10000, HostMemory.MEM_RESERVE | HostMemory.MEM_COMMIT, HostMemory.PAGE_READWRITE) == (void*)Page);
                // Memory of a view: it is known and can be run, but is not written to as code.
                Assert.Equal((nint)End, MapNative((nint)End, 0x10000, AllProtections, PrivateFixedAnonymous, -1, 0));
                code.CopyTo(new Span<byte>((void*)Function, code.Length));
                Assert.True(HostMemory.Protect((void*)Page, 0x10000, HostMemory.PAGE_EXECUTE_READ, out var _));
                Assert.Equal(0, ChangeNativeProtection((nint)End, 0x10000, ReadAndExecute));
                lock (HostViewRegions.Gate)
                {
                    HostViewRegions.Replace(End, 0x10000, HostMemory.MEM_COMMIT, HostMemory.PAGE_EXECUTE_READ);
                }

                Assert.False(HostMemory.WriteCode((void*)End, [code[4]]));
            }

            for (var form = 0; form < 3; form++)
            {
                guest.BlockJumpTarget(Function, 3, form);
            }

            for (var call = 1UL; call <= 4; call++)
            {
                Assert.True(guest.Memory.TryWrite(window + 8 * call, BitConverter.GetBytes(call << 32)));
                Assert.Equal((call << 32) + 0x1443_3221, guest.Call(Function, window + 8 * call));
            }

            // The case is the one meant: #UD over the first byte, the instruction's own bytes behind it.
            Assert.Equal<byte>([0x06, 0x21, 0x32, 0x43, 0x14], guest.ReadCode(Function + 3, 5));
        });

    /// <summary>
    /// What HLE writes into code goes the way of the emulator's own rewriting: the page may be closed by Rosetta at any
    /// moment, whatever is recorded of it, and a store would end the process. Made to happen here by closing it.
    /// </summary>
    [Fact]
    public Task GuestMemoryWritesCodeToAPageThatIsClosedBehindItsRecordedProtection() =>
        InWorker(nameof(GuestMemoryWritesCodeToAPageThatIsClosedBehindItsRecordedProtection), guest =>
        {
            var Code = ProgramAddresses.Beside(0xB_0000_0000);
            const int ReadAndExecute = 5, Bytes = 0x5000;
            foreach (var (address, flags) in new[]
            {
                (Code, ProgramHeaderFlags.Read | ProgramHeaderFlags.Write | ProgramHeaderFlags.Execute),
                (Code + 0x10_0000, ProgramHeaderFlags.Execute),
            })
            {
                guest.Memory.Map(address, Bytes, 0, new byte[Bytes], flags);
                Assert.Equal(0, ChangeNativeProtection((nint)address, Bytes, ReadAndExecute));

                // Over more pages than one write of code takes, and not at the start of one.
                var code = new byte[0x3456];
                new System.Random(5).NextBytes(code);
                ((ReadOnlySpan<byte>)[0xB8, 0x44, 0x33, 0x22, 0x11, 0xC3]).CopyTo(code); // mov eax, 0x11223344; ret
                var before = Protections(address);
                Assert.True(guest.Memory.TryWrite(address + 0x7F3, code));
                Assert.Equal(before, Protections(address));
                Assert.Equal(code, guest.ReadBytes(address + 0x7F3, (ulong)code.Length));
                Assert.Equal(0x1122_3344UL, guest.Call(address + 0x7F3, 0));
            }

            static unsafe uint[] Protections(ulong address) => [.. Enumerable.Range(0, Bytes / 0x1000).Select(page =>
            {
                Assert.NotEqual((nuint)0, HostMemory.Query((void*)(address + (ulong)page * 0x1000), out var information));
                return information.Protect;
            })];
        });

    /// <summary>
    /// The same as it happens: threads run a page's code while guest memory writes to it. No write may fault: the fault
    /// handler rescues most of those, not all.
    /// </summary>
    [NativeX64Fact]
    public Task GuestMemoryWritesCodeWhileOtherThreadsRunItsPage() =>
        InWorker(nameof(GuestMemoryWritesCodeWhileOtherThreadsRunItsPage), guest =>
        {
            const int Threads = 4, Writes = 3000, Functions = 256, FunctionBytes = 16;
            const ulong Code = 0xB_0000_0000;
            var image = new byte[Functions * FunctionBytes];
            for (var index = 0; index < Functions; index++)
            {
                ((ReadOnlySpan<byte>)[0xB8, 0x00, 0x33, 0x22, 0x11, 0xC3]).CopyTo(image.AsSpan(index * FunctionBytes)); // mov eax, 0x11223300; ret
            }

            guest.Memory.Map(Code, (ulong)image.Length, 0, image, ProgramHeaderFlags.Execute);
            var done = false;
            long runs = 0, wrong = 0;
            var runners = Enumerable.Range(1, Threads).Select(seed => new Thread(() =>
            {
                var random = new System.Random(seed);
                while (!Volatile.Read(ref done))
                {
                    // Any value a function had is one of these.
                    Interlocked.Add(ref wrong, (Run(random.Next(Functions)) & ~0xFF) == 0x11223300 ? 0 : 1);
                    Interlocked.Increment(ref runs);
                    GcSafePoint.Poll();
                }
            })).ToArray();
            var errors = Console.Error;
            using var report = new StringWriter();
            Console.SetError(report);
            Array.ForEach(runners, static runner => runner.Start());
            var choices = new System.Random(99);
            // On a loaded machine the runners may hardly be scheduled during the first writes: it goes on until they have run.
            var limit = System.Diagnostics.Stopwatch.StartNew();
            for (var write = 0; write < Writes || (Volatile.Read(ref runs) <= Writes && limit.Elapsed < TimeSpan.FromSeconds(60)); write++)
            {
                var index = choices.Next(Functions);
                var value = choices.Next(256);
                Assert.True(guest.Memory.TryWrite(Code + (ulong)(index * FunctionBytes) + 1, [(byte)value]), $"write {write}");
                Assert.Equal(0x11223300 | value, Run(index));
            }

            Volatile.Write(ref done, true);
            Array.ForEach(runners, static runner => runner.Join());
            Console.SetError(errors);
            Assert.DoesNotContain($"fault=0x{Code >> 12:X13}", report.ToString());
            Assert.True(runs > Writes, $"{runs} runs");
            Assert.Equal(0, wrong);

            static unsafe int Run(int index) => ((delegate* unmanaged<int>)(Code + (ulong)(index * FunctionBytes)))();
        });

    [Fact]
    public Task ThreadsMeetingAtFreshSitesLoseNoUpdate() =>
        InWorker(nameof(ThreadsMeetingAtFreshSitesLoseNoUpdate), guest =>
        {
            const int threads = 4, sites = 64, rounds = 12;
            const ulong passes = 50;
            var window = guest.MapFixed(0x13_0000_0000, 0x10000);
            for (var round = 0; round < rounds; round++)
            {
                // Fresh code every round, so all threads arrive at sites that are not rewritten yet, short ones among them.
                var function = guest.Emit(c =>
                {
                    var again = c.CreateLabel();
                    c.Label(ref again);
                    for (var site = 0; site < sites; site++)
                    {
                        c.@lock.inc(site == 0 ? __qword_ptr[rdi] : __qword_ptr[rdi + 8 * site]);
                    }

                    c.dec(rsi);
                    c.jne(again);
                    c.xor(eax, eax);
                    c.ret();
                });
                var counters = window + (ulong)round * 0x400;
                guest.RunThreads(threads, function, counters, passes);
                for (var site = 0; site < sites; site++)
                {
                    Assert.Equal(threads * passes, guest.Read(counters + 8 * (ulong)site));
                }
            }

            // Translated, the first site that meets the window makes the whole function look. A thread that is in the old
            // translation then may still meet it at another.
            var met = guest.Backend.WindowAccessCounters.Patched + guest.Backend.WindowAccessCounters.Unpatched;
            Assert.InRange(met, GuestExecution.IsTranslated ? rounds : sites * rounds, sites * rounds);
        });

    [Fact]
    public Task AWatchedPageInTheWindowReportsTheGuestsAddressAndTheAccessResumes() =>
        InWorker(nameof(AWatchedPageInTheWindowReportsTheGuestsAddressAndTheAccessResumes), guest =>
        {
            const GuestPageProtection readWrite = GuestPageProtection.Read | GuestPageProtection.Write;
            const ulong size = 0x10000;
            var window = guest.MapFixed(0x14_0000_0000, size);
            using var gpu = new GuestGpuMemory(guest.Memory);
            gpu.Register(window, size, readWrite);
            var store = new WatchingStore(() => gpu.Pages.RemoveWatch(window + 0x4000, 0x4000, blockReads: false));
            gpu.AttachStores(store, null);
            GuestGpuMemoryHook.Attach(gpu);
            try
            {
                var write = guest.Emit(c => { c.mov(__qword_ptr[rdi + 0x18], rsi); c.mov(rax, __qword_ptr[rdi + 0x18]); c.ret(); });
                // Watched before the site was ever translated, and again after it was: two faults the first time.
                foreach (var value in new[] { 0x1234UL, 0x5678UL })
                {
                    gpu.Pages.AddWatch(window + 0x4000, 0x4000, blockReads: false);
                    Assert.Equal(value, guest.Call(write, window + 0x4000, value));
                    Assert.Equal(value, guest.Read(window + 0x4018));
                    Assert.Equal(window + 0x4018, Assert.Single(store.Writes)); // the store, by the guest's address
                    store.Writes.Clear();
                }
            }
            finally
            {
                GuestGpuMemoryHook.Attach(null);
            }
        });

    /// <summary>
    /// The guest's memcpy and memset imports over pages a GPU cache watches: one report of the whole range instead of a
    /// fault for every page, and a page that is watched beside the range, or by a small copy, changes nothing.
    /// </summary>
    [Fact]
    public Task ANativeCopyOverWatchedPagesReportsItsRangeOnceInsteadOfFaulting() =>
        InWorker(nameof(ANativeCopyOverWatchedPagesReportsItsRangeOnceInsteadOfFaulting), guest =>
        {
            const ulong page = TrackerLayout.PageBytes, size = 0x40 * page;
            foreach (var target in new[] { guest.Map(size), guest.MapFixed(0x14_0000_0000, size) })
            {
                var source = guest.Map(size);
                var bytes = new byte[size];
                new System.Random(5).NextBytes(bytes);
                Assert.True(guest.Memory.TryWrite(source, bytes));
                using var gpu = new GuestGpuMemory(guest.Memory);
                gpu.Register(target, size, GuestPageProtection.Read | GuestPageProtection.Write);
                var watched = new List<ulong>();
                var store = new RangeStore((address, length) =>
                {
                    for (var at = address & ~(page - 1); at < address + length; at += page)
                    {
                        if (watched.Remove(at)) gpu.Pages.RemoveWatch(at, page, blockReads: false);
                    }
                });
                gpu.AttachStores(store, null);
                GuestGpuMemoryHook.Attach(gpu);
                try
                {
                    var memcpy = guest.InstallImport(DirectExecutionBackend.MemcpyStubNid);
                    var memset = guest.InstallImport(DirectExecutionBackend.MemsetStubNid);
                    void Watch(params ulong[] pages)
                    {
                        foreach (var index in pages)
                        {
                            watched.Add(target + index * page);
                            gpu.Pages.AddWatch(target + index * page, page, blockReads: false);
                        }
                    }

                    // Six watched pages in the middle of a copy of forty: one report, before the bytes land.
                    Watch(10, 11, 12, 13, 14, 20);
                    Assert.Equal(target + 0x10, guest.Call(memcpy, target + 0x10, source + 0x10, 40 * page));
                    Assert.Equal((target + 0x10, 40 * page), Assert.Single(store.Writes));
                    Assert.Empty(watched);
                    Assert.Equal(bytes.AsSpan(0x10, (int)(40 * page)).ToArray(), guest.ReadBytes(target + 0x10, 40 * page));
                    store.Writes.Clear();

                    // The pages beside the range are watched, not one inside it.
                    Watch(9, 40);
                    Assert.Equal(target + 10 * page, guest.Call(memcpy, target + 10 * page, source, 30 * page));
                    Assert.Empty(store.Writes);
                    Assert.Equal(2, watched.Count);

                    // A small copy the stub makes at once, and the watched page faults as it always did.
                    const ulong small = DirectExecutionBackend.CopyWatchMinimumBytes - 1;
                    Assert.Equal(target + 9 * page, guest.Call(memcpy, target + 9 * page, source, small));
                    Assert.True(Assert.Single(store.Writes).Size <= 8);
                    store.Writes.Clear();

                    Watch(41, 42, 43);
                    Assert.Equal(target + 39 * page, guest.Call(memset, target + 39 * page, 0x5A, 6 * page));
                    Assert.All(store.Writes, write => Assert.True(write.Size >= page, $"a fault at 0x{write.Address:X}"));
                    Assert.Empty(watched);
                    Assert.All(guest.ReadBytes(target + 39 * page, 6 * page), value => Assert.Equal(0x5A, value));
                }
                finally
                {
                    GuestGpuMemoryHook.Attach(null);
                }
            }
        });

    private sealed class RangeStore(Action<ulong, ulong> release) : IGuestBufferStore
    {
        public List<(ulong Address, ulong Size)> Writes { get; } = [];

        public bool MarkCpuWrite(ulong address, ulong size)
        {
            Writes.Add((address, size));
            release(address, size);
            return true;
        }

        public bool DownloadToCpu(ulong address, ulong size) => true;
    }

    private sealed class WatchingStore(Action release) : IGuestBufferStore
    {
        public List<ulong> Writes { get; } = [];

        public bool MarkCpuWrite(ulong address, ulong size)
        {
            Writes.Add(address);
            release();
            return true;
        }

        public bool DownloadToCpu(ulong address, ulong size) => true;
    }

    /// <summary>
    /// A call of an import stores the guest's registers on the guest's stack. While one runs, a GPU cache may begin to
    /// watch that page: the next call then faults outside of guest code, and has to go on like a fault inside it.
    /// </summary>
    [Fact]
    public Task AnImportCanBeCalledOnAStackPageThatIsWatched() =>
        InWorker(nameof(AnImportCanBeCalledOnAStackPageThatIsWatched), guest =>
        {
            const ulong page = TrackerLayout.PageBytes, size = 4 * page;
            const int calls = 5;
            foreach (var stack in new[] { guest.Map(size), guest.MapFixed(0x15_0000_0000, size) })
            {
                using var gpu = new GuestGpuMemory(guest.Memory);
                gpu.Register(stack, size, GuestPageProtection.Read | GuestPageProtection.Write);
                var isWatched = false;
                var store = new WatchingStore(() =>
                {
                    if (isWatched)
                    {
                        isWatched = false;
                        gpu.Pages.RemoveWatch(stack + 3 * page, page, blockReads: false);
                    }
                });
                gpu.AttachStores(store, null);
                GuestGpuMemoryHook.Attach(gpu);
                try
                {
                    var import = guest.InstallImport();
                    var function = guest.Emit(c =>
                    {
                        var loop = c.CreateLabel();
                        c.push(rbx);
                        c.push(r12);
                        c.push(r13);
                        c.mov(rbx, import);
                        c.mov(r12, calls);
                        c.xor(r13d, r13d);
                        c.Label(ref loop);
                        c.call(rbx);
                        c.add(r13, rax);
                        c.dec(r12);
                        c.jnz(loop);
                        c.mov(rax, r13);
                        c.pop(r13);
                        c.pop(r12);
                        c.pop(rbx);
                        c.ret();
                    });
                    guest.DuringImport = () =>
                    {
                        isWatched = true;
                        gpu.Pages.AddWatch(stack + 3 * page, page, blockReads: false);
                    };
                    Assert.Equal(calls * Guest.ImportResult, guest.Call(function, 0, stack: stack, stackSize: size));
                    Assert.True(store.Writes.Count >= calls - 1, $"{store.Writes.Count} faults");
                }
                finally
                {
                    guest.DuringImport = null;
                    if (isWatched) gpu.Pages.RemoveWatch(stack + 3 * page, page, blockReads: false);
                    GuestGpuMemoryHook.Attach(null);
                }
            }
        });

    [Fact]
    public Task CodeRunsOnAStackInTheWindow() =>
        InWorker(nameof(CodeRunsOnAStackInTheWindow), guest =>
        {
            const ulong size = 0x10000;
            var stack = guest.MapFixed(0x15_0000_0000, size);
            // Pushes, a call, the red zone, and a pointer to a local handed on as an address.
            var function = guest.Emit(c =>
            {
                var callee = c.CreateLabel();
                var end = c.CreateLabel();
                c.push(rbp);
                c.mov(rbp, rsp);
                c.sub(rsp, 0x40);
                c.mov(__qword_ptr[rsp + 0x10], rsi);
                c.lea(rax, __[rsp + 0x10]);
                c.mov(__qword_ptr[rdi], rax); // where the local is, for the test
                c.call(callee);
                c.jmp(end);
                c.Label(ref callee);
                c.mov(__qword_ptr[rsp - 0x40], rax);
                c.mov(rax, __qword_ptr[rsp - 0x40]);
                c.mov(rax, __qword_ptr[rax]);
                c.ret();
                c.Label(ref end);
                c.leave();
                c.ret();
            });
            var result = guest.Map(0x4000);
            Assert.Equal(0xABCDUL, guest.Call(function, result, 0xABCD, stack: stack, stackSize: size));
            // The emulator takes that pointer for guest memory: the same bytes as the guest's own address names.
            var local = guest.Read(result);
            Assert.True(GuestAddressWindow.ContainsTwin(local));
            Assert.Equal(0xABCDUL, guest.Read(local));
            Assert.Equal(0xABCDUL, guest.Read(GuestAddressWindow.ToGuest(local)));
            Assert.InRange(GuestAddressWindow.ToGuest(local), stack, stack + size - 1);

            // A stack across the window's edge is refused before anything runs on it.
            var across = guest.MapFixed(GuestAddressWindow.End - 0x8000, size);
            Assert.False(guest.TryCall(function, result, 1, 0, across, size, out _, out var error));
            Assert.Contains("not contiguous", error);
        }, usesWindowEnd: true);

    /// <summary>
    /// A title maps memory at a hint inside the window, writes code there, makes it executable and calls it, as a JIT
    /// does. The code uses its own constants, calls and memory in the window, and a second address of itself.
    /// </summary>
    [Fact]
    public Task CodeTheTitleMadeExecutableInTheWindowRuns() =>
        InWorker(nameof(CodeTheTitleMadeExecutableInTheWindowRuns), guest =>
        {
            const ulong size = 0x10000;
            var code = guest.MapAtHint(0x15_0000_0000, size);
            Assert.Equal(0x15_0000_0000UL, code);
            var data = guest.MapFixed(0x16_0000_0000, size);
            var bytes = Guest.Assemble(c =>
            {
                var constant = c.CreateLabel();
                var callee = c.CreateLabel();
                c.push(rbx);
                c.mov(rbx, rdi);
                c.mov(rax, __qword_ptr[constant]);
                c.mov(__qword_ptr[rbx], rax);
                c.call(callee);
                c.mov(rcx, code + 0x800); // by the address the title knows
                c.call(rcx);
                c.pop(rbx);
                c.ret();
                c.Label(ref callee);
                c.add(rax, __qword_ptr[rbx]);
                c.ret();
                c.Label(ref constant);
                c.dq(0x1111);
            }, code);
            Assert.True(guest.Memory.TryWrite(code, bytes));
            Assert.True(guest.Memory.TryWrite(code + 0x800, Guest.Assemble(c => { c.add(rax, rsi); c.ret(); }, code + 0x800)));
            guest.Protect(code, size, 0x35);
            var caller = guest.Emit(c =>
            {
                c.push(rbx);
                c.mov(rax, rdx);
                c.call(rax);
                c.pop(rbx);
                c.ret();
            });
            for (var call = 1UL; call <= 3; call++)
            {
                Assert.Equal(0x2222UL + call, guest.Call(caller, data, call, code));
            }

            Assert.Equal(0x1111UL, guest.Read(data));
            // Translated code is read from the twin and runs under its own address: no way in faults.
            Assert.Equal(GuestExecution.IsTranslated ? 0 : 6, guest.Backend.WindowCodeEntries);

            // A JIT writes over what it has run.
            guest.Protect(code, size, 0x33);
            Assert.True(guest.Memory.TryWrite(code + 0x800, Guest.Assemble(c => { c.sub(rax, rsi); c.ret(); }, code + 0x800)));
            guest.Protect(code, size, 0x35);
            Assert.Equal(0x2222UL - 7, guest.Call(caller, data, 7, code));
        });

    /// <summary>What the title did not make executable does not run at the twin either.</summary>
    [Fact]
    public Task MemoryInTheWindowThatIsNotExecutableDoesNotRun() =>
        DiesInWorker(nameof(MemoryInTheWindowThatIsNotExecutableDoesNotRun), guest =>
        {
            var window = guest.MapFixed(0x15_0000_0000, 0x10000);
            Assert.True(guest.Memory.TryWrite(window, new byte[] { 0x31, 0xC0, 0xC3 })); // xor eax, eax; ret
            guest.Call(guest.Emit(c => c.jmp(rdi)), window);
        });

    /// <summary>
    /// An import's arguments past the sixth are on the stack, and where they start a new page the emulator asks whether
    /// it can read them. Code on a stack in the window has RSP at the twin, so that is the address it asks by.
    /// </summary>
    [Fact]
    public Task AnImportCalledOnAStackInTheWindowGetsItsStackArguments() =>
        InWorker(nameof(AnImportCalledOnAStackInTheWindowGetsItsStackArguments), guest =>
        {
            const ulong size = 0x10000;
            const int arguments = 6;
            var import = guest.InstallImport();
            // The return slot is the last quadword of a page, the arguments the first ones of the next.
            var function = guest.Emit(c =>
            {
                c.push(rbp);
                c.mov(rbp, rsp);
                c.sub(rsp, 0x100);
                c.and(rsp, -0x1000);
                for (var index = 0; index < arguments; index++)
                {
                    c.lea(rax, __[rdi + index]);
                    c.mov(__qword_ptr[rsp + 8 * index], rax);
                }

                c.call(import);
                c.leave();
                c.ret();
            });
            foreach (var stack in new[] { guest.Map(size), guest.MapFixed(0x15_0000_0000, size) })
            {
                var unreadable = DirectExecutionBackend.UnreadableImportStackArguments;
                Assert.Equal(Guest.ImportResult, guest.Call(function, 0xA020, stack: stack, stackSize: size));
                Assert.Equal([0xA020, 0xA021, 0xA022, 0xA023, 0xA024, 0xA025], guest.ImportArguments);
                Assert.Equal(unreadable, DirectExecutionBackend.UnreadableImportStackArguments);
            }

            // At the very end of a stack there are none. The import gets zeros, which is said once and counted.
            var atTheEnd = guest.Emit(c =>
            {
                c.push(rbx);
                c.mov(rbx, rsp);
                c.mov(rsp, rdi);
                c.call(import);
                c.mov(rsp, rbx);
                c.pop(rbx);
                c.ret();
            });
            var end = guest.MapFixed(0x15_1000_0000, size) + size;
            var log = Console.Error;
            using var written = new StringWriter();
            Console.SetError(written);
            try
            {
                for (var call = 1; call <= 2; call++)
                {
                    var before = DirectExecutionBackend.UnreadableImportStackArguments;
                    Assert.Equal(Guest.ImportResult, guest.Call(atTheEnd, GuestAddressWindow.ToHost(end)));
                    Assert.Equal(new ulong[arguments], guest.ImportArguments);
                    Assert.True(DirectExecutionBackend.UnreadableImportStackArguments - before >= arguments, $"call {call}");
                }
            }
            finally
            {
                Console.SetError(log);
            }

            Assert.Equal(2, written.ToString().Split("the import sees 0").Length);
        });

    /// <summary>Its accesses made longer, a stub can outgrow its allocation. The import then works without it, and the log names it.</summary>
    [NativeX64Fact]
    public Task AStubThatOutgrowsItsRoomIsLeftOutAndNamed() =>
        InWorker(nameof(AStubThatOutgrowsItsRoomIsLeftOutAndNamed), guest =>
        {
            var log = Console.Error;
            using var written = new StringWriter();
            Console.SetError(written);
            ulong import;
            try
            {
                import = guest.InstallImport(Guest.OversizedImportNid);
            }
            finally
            {
                Console.SetError(log);
            }

            Assert.Equal(1, guest.Backend.OversizedStubCount);
            Assert.Contains($"The native stub of import {Guest.OversizedImportNid} takes {Guest.OversizedStubBytes} bytes and has room for 1024", written.ToString());
            Assert.Equal(Guest.ImportResult, guest.Call(guest.Emit(c => { c.sub(rsp, 0x38); c.call(import); c.add(rsp, 0x38); c.ret(); }), 0));
        });

    /// <summary>What the emulator reads by an address of guest code: a register holds a twin, memory the guest's own address.</summary>
    [Fact]
    public Task TheEmulatorReadsTheStackByEitherNameOfAnAddressInTheWindow() =>
        InWorker(nameof(TheEmulatorReadsTheStackByEitherNameOfAnAddressInTheWindow), guest =>
        {
            const ulong size = 0x10000;
            foreach (var memory in new[] { guest.MapFixed(0x15_0000_0000, size), guest.MapFixed(GuestAddressWindow.End - size, size) })
            {
                Assert.True(guest.Memory.TryWrite(memory + size - 8, BitConverter.GetBytes(0x1234_5678_9ABCUL)));
                foreach (var address in new[] { memory, GuestAddressWindow.ToHost(memory) })
                {
                    Assert.True(DirectExecutionBackend.TryReadStackU64(address + size - 8, out var value), $"0x{address:X}");
                    Assert.Equal(0x1234_5678_9ABCUL, value);
                    Assert.False(DirectExecutionBackend.TryReadStackU64(address + size - 4, out _), $"past the end of 0x{address:X}");
                }
            }
        });

    // Instructions that are given a null pointer in RBX (or as the string's destination or source), each with what
    // stands behind it: registers that code overwrites are ones the trampoline would not have to keep.
    private static readonly (string Name, Action<Assembler> Emit)[] NullAccesses =
    [
        ("a load, whose destination keeps its value", c => c.mov(rax, __qword_ptr[rbx + 0x10])),
        ("a load that needs no displacement", c => c.mov(eax, __dword_ptr[rbx])),
        ("a store with every register in use", c => c.mov(__qword_ptr[rbx + 0x10], rcx)),
        ("a store before registers are set anew", c => { c.mov(__qword_ptr[rbx + 0x10], rcx); c.mov(edx, 5); c.mov(rsi, rcx); c.xor(edi, edi); }),
        ("an indexed read, change and write", c => c.add(__qword_ptr[rbx + rcx * 8 + 0x10], rdx)),
        ("a locked exchange", c => c.@lock.cmpxchg(__qword_ptr[rbx + 0x20], rdx)),
        ("a comparison, whose flags are the old ones", c => c.cmp(__dword_ptr[rbx + 0x10], ecx)),
        ("a store of a vector", c => c.vmovups(__ymmword_ptr[rbx + 0x20], ymm1)),
        ("a store of the stack pointer", c => c.mov(__qword_ptr[rbx + 0x10], rsp)),
        ("a push", c => c.push(__qword_ptr[rbx + 0x10])),
        ("a pop", c => c.pop(__qword_ptr[rbx + 0x10])),
        ("a call", c => c.call(__qword_ptr[rbx + 0x10])),
        ("a jump", c => c.jmp(__qword_ptr[rbx + 0x10])),
        ("a string's destination", c => { c.lea(rdi, __[rbx + 0x10]); c.nop(); c.rep.movsb(); }),
        ("a string's source", c => { c.lea(rsi, __[rbx + 0x10]); c.nop(); c.rep.movsb(); }),
        ("a loaded string", c => { c.lea(rsi, __[rbx + 0x10]); c.nop(); c.lodsq(); }),
        ("a filled string", c => { c.lea(rdi, __[rbx + 0x10]); c.nop(); c.rep.stosb(); }),
    ];

    /// <summary>
    /// A guest that handles its own null pointers gets the registers of the instruction that used one, whether that
    /// instruction still stands where the guest has it or is performed in a trampoline.
    /// </summary>
    [Fact]
    public Task AFaultHandlerOfTheGuestSeesTheFaultAtTheSiteWithTheSitesRegisters() =>
        InWorker(nameof(AFaultHandlerOfTheGuestSeesTheFaultAtTheSiteWithTheSitesRegisters), guest =>
        {
            const ulong size = 0x10000;
            var window = guest.MapFixed(0x15_0000_0000, size);
            var ordinary = guest.Map(size);
            var stack = guest.Map(size);
            guest.InstallFaultHandler();
            var failures = new List<string>();
            foreach (var (name, emit) in NullAccesses)
            {
                Console.Error.WriteLine($"[BLOCKED-WINDOW] {name}");
                var untouched = guest.EmitFaulting(emit, ordinary, out var untouchedSite, out _);
                var rewritten = guest.EmitFaulting(emit, ordinary, out var site, out var behind);
                // Where the call and the jump go while the pointer is one.
                Assert.True(guest.Memory.TryWrite(window + 0x810, BitConverter.GetBytes(behind)));
                var before = guest.Backend.WindowAccessCounters.Patched;
                Assert.Equal(1UL, guest.Call(rewritten, window + 0x800, stack: stack, stackSize: size));
                Assert.True(guest.Backend.WindowAccessCounters.Patched == before + 1, $"{name}: not rewritten");

                Assert.Equal(1UL, guest.Call(untouched, 0, stack: stack, stackSize: size));
                var expected = guest.TakeFault(untouchedSite);
                Assert.True(expected[20] == 0, $"{name}: the untouched one faulted at 0x{expected[20]:X} past its site");
                for (var time = 0; time < 2; time++)
                {
                    Assert.Equal(1UL, guest.Call(rewritten, 0, stack: stack, stackSize: size));
                    var actual = guest.TakeFault(site);
                    for (var slot = 0; slot < expected.Length; slot++)
                    {
                        if (expected[slot] != actual[slot])
                        {
                            failures.Add($"{name}: mcontext+0x{8 * slot:X} is 0x{actual[slot]:X}, not 0x{expected[slot]:X}");
                        }
                    }
                }
            }

            Assert.True(failures.Count == 0, string.Join('\n', failures));
            Assert.Equal(0, guest.Backend.RefusedGuestSignalCount);
            Assert.Equal(3 * NullAccesses.Length, guest.Backend.GuestSignalDeliveryCount);
        });

    /// <summary>A string runs off mapped memory in the window: the registers say how far it got, in the guest's addresses.</summary>
    [Fact]
    public Task AFaultHandlerOfTheGuestSeesHowFarAStringInTheWindowGot() =>
        InWorker(nameof(AFaultHandlerOfTheGuestSeesHowFarAStringInTheWindowGot), guest =>
        {
            const int rcxSlot = 4, rdiSlot = 1, rsiSlot = 2, addressSlot = 17;
            var end = guest.MapFixed(0x15_0000_0000, 0x10000) + 0x10000;
            var source = guest.Map(0x4000);
            guest.InstallFaultHandler();
            var function = guest.EmitFaulting(c => { c.mov(rdi, rbx); c.nop(); c.rep.movsb(); }, source, out var site, out _);
            for (var time = 0; time < 2; time++)
            {
                Assert.Equal(1UL, guest.Call(function, end - 3));
                var fault = guest.TakeFault(site);
                Assert.Equal((0UL, end, end), (fault[20], fault[rdiSlot], fault[addressSlot]));
                Assert.Equal((source + 0x803, Guest.StringBytes - 3), (fault[rsiSlot], fault[rcxSlot]));
            }
        });

    /// <summary>The guest installs its handler after a site was rewritten without the registers the code behind it sets anew.</summary>
    [NativeX64Fact]
    public Task AFaultWhoseRegistersAreGoneIsNotDelivered() =>
        DiesInWorker(nameof(AFaultWhoseRegistersAreGoneIsNotDelivered), guest =>
        {
            var window = guest.MapFixed(0x15_0000_0000, 0x10000);
            var function = guest.EmitFaulting(c => c.mov(rax, __qword_ptr[rbx + 0x10]), window, out _, out _);
            Assert.Equal(1UL, guest.Call(function, window));
            guest.InstallFaultHandler();
            guest.Call(function, 0);
        }, "Guest SIGSEGV is not delivered", "does not have the values of RAX");

    [NativeX64Fact]
    public Task AFaultInAGathersTrampolineIsNotDelivered() =>
        DiesInWorker(nameof(AFaultInAGathersTrampolineIsNotDelivered), guest =>
        {
            var window = guest.MapFixed(0x15_0000_0000, 0x10000);
            guest.InstallFaultHandler();
            var function = guest.EmitFaulting(c =>
            {
                c.vpxor(ymm2, ymm2, ymm2);
                c.vpcmpeqd(ymm3, ymm3, ymm3);
                c.vpgatherdd(ymm1, __dword_ptr[rbx + ymm2 * 4 + 0x10], ymm3);
            }, window, out _, out _);
            guest.Scan(function, function + 0x200);
            // Any first use of the window rewrites it.
            guest.Call(guest.Emit(c => { c.mov(rax, __qword_ptr[rdi]); c.ret(); }), window);
            Assert.Equal(1UL, guest.Call(function, window));
            guest.Call(function, 0);
        }, "Guest SIGSEGV is not delivered", "vector registers");

    /// <summary>The registers a case starts with.</summary>
    private sealed class Registers
    {
        public ulong Rax = 0x1111_2222_3333_4444, Rcx = 3, Rdx = 0x8765_4321_0000_00FF, Rbx, Rsp, Rbp = 0xB0B0_0001, Rsi = 0x51,
            Rdi = 0xD1D1_D1D1, R8 = 0x0808_0808_0808_0808, R9 = 0x99, R10 = 0xA0A, R11 = 0xB0B, R12 = 0xC0C, R13 = 0xD0D, R14 = 0xE0E0_0000,
            R15 = 0xF0F, Flags = 0x203; // carry set

        public ulong[] InOrder() => [Rax, Rcx, Rdx, Rbx, Rsp, Rbp, Rsi, Rdi, R8, R9, R10, R11, R12, R13, R14, R15];
    }

    /// <summary>A loaded guest with backed memory in and out of the window.</summary>
    private sealed unsafe class Guest : IDisposable
    {
        private const int CodeBytes = 0x40_0000;
        private static readonly Register[] Order =
        [
            Register.RAX, Register.RCX, Register.RDX, Register.RBX, Register.RSP, Register.RBP, Register.RSI, Register.RDI, Register.R8,
            Register.R9, Register.R10, Register.R11, Register.R12, Register.R13, Register.R14, Register.R15,
        ];

        private const int In = 0, InFlags = 0x80, InVectors = 0x100, Out = 0x200, OutFlags = 0x280, OutVectors = 0x300, HostStack = 0x400, Scratch = 0x440;
        private const int ScratchBytes = 0x10;

        private const int DataBefore = 0x200, DataBytes = 0x600;
        private const int StackAbove = 0x200, RedZone = 128;

        private readonly BackedKernelMemory _kernel = new(256UL * 1024 * 1024);
        private readonly CpuDispatcher _dispatcher;
        private readonly CpuContext _context;
        private readonly ulong _code;
        private readonly ulong _state;
        private readonly ulong _ordinary;
        private readonly ulong _window;
        private readonly ulong _stack;
        private ulong _codeUsed;
        private ulong _direct;

        public Guest()
        {
            var modules = new ModuleManager();
            modules.RegisterExports([
                new ExportedFunction("blocked-window", ImportNid, "takes twelve arguments", Generation.Gen5, TakeImportArguments),
                new ExportedFunction("blocked-window", OversizedImportNid, "has a stub of its own", Generation.Gen5, TakeImportArguments),
                new ExportedFunction("blocked-window", ManagedImportNid, "runs what the test gives it", Generation.Gen5, context => ManagedImport!(context)),
                new ExportedFunction("libc", DirectExecutionBackend.MemcpyStubNid, "memcpy", Generation.Gen5, KernelMemoryCompatExports.Memcpy),
                new ExportedFunction("libc", DirectExecutionBackend.MemsetStubNid, "memset", Generation.Gen5, KernelMemoryCompatExports.Memset),
            ]);
            modules.Freeze();
            var image = new SelfLoader().Load(Gen5NativeReturnSmokeTests.BuildSyntheticElf([0xC3]), _kernel.Memory);
            _kernel.ResetOutput(); // loading an image clears the memory it is loaded into
            Backend = new DirectExecutionBackend(modules);
            _dispatcher = new CpuDispatcher(_kernel.Memory, modules, Backend);
            // The entry (xor eax, eax; ret) sets up the native session and installs the fault bridge.
            Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, _dispatcher.DispatchEntry(image.EntryPoint, Generation.Gen5, image.ImportStubs,
                image.RuntimeSymbols, "blocked-window", new CpuExecutionOptions
                {
                    CpuEngine = CpuExecutionEngine.NativeOnly,
                    EnableDisasmDiagnostics = false,
                    StrictDynlibResolution = true,
                    ImportTraceLimit = 0,
                    DebugHook = null,
                    ModeGuestStubs = static (nid, _) => nid == OversizedImportNid ? [.. Enumerable.Repeat((byte)0xC3, OversizedStubBytes)] : null,
                }));
            _context = new CpuContext(new TrackedCpuMemory(_kernel.Memory), Generation.Gen5);
            // One allocation: the code and, out of its pages, the state it reaches relative to RIP.
            _code = (ulong)HostMemory.Alloc((void*)ProgramAddresses.Beside(0x9_0000_0000), CodeBytes, HostMemory.MEM_RESERVE | HostMemory.MEM_COMMIT, HostMemory.PAGE_EXECUTE_READWRITE);
            Assert.NotEqual(0UL, _code);
            _state = _code + CodeBytes - 0x10000;
            Assert.True(HostMemory.Protect((void*)_code, CodeBytes - 0x10000, HostMemory.PAGE_EXECUTE_READ, out _));
            Assert.True(HostMemory.Protect((void*)_state, 0x10000, HostMemory.PAGE_READWRITE, out _));
            UnexpectedSlowPath = (nint)Emit(c => { c.mov(rax, 0xBAD_0BAD_0BAD); c.ret(); });
            _ordinary = Map(0x40000);
            _window = MapFixed(0x18_0000_0000, 0x40000);
            _stack = Map(0x10000) + 0x8000;
            _fault = Map(0x4000);
        }

        public DirectExecutionBackend Backend { get; }
        public SharpEmu.Core.Memory.PhysicalVirtualMemory Memory => _kernel.Memory;

        private const string ImportNid = "blockedWin#";
        public const string OversizedImportNid = "blockedWin+";
        public const int OversizedStubBytes = 1025;
        public const string ManagedImportNid = "blockedWin/";

        /// <summary>The managed code behind <see cref="ManagedImportNid"/>.</summary>
        public Func<CpuContext, int>? ManagedImport { get; set; }
        public const ulong ImportResult = 0x1337;

        /// <summary>The stack arguments the last call of the import got.</summary>
        public ulong[] ImportArguments { get; private set; } = [];

        /// <summary>What else the import does.</summary>
        public Action? DuringImport { get; set; }

        private int TakeImportArguments(CpuContext context)
        {
            DuringImport?.Invoke();
            ImportArguments = [.. Enumerable.Range(0, 6).Select(index => context.TryGetImportStackArgument(index, out var value) ? value : throw new InvalidOperationException())];
            context[CpuRegister.Rax] = ImportResult;
            return (int)ImportResult;
        }

        /// <summary>The address guest code calls to reach the import.</summary>
        public ulong InstallImport(string nid = ImportNid)
        {
            var stub = Place(static _ => [.. Enumerable.Repeat((byte)0x90, 16)]);
            Assert.True(Backend.TryInstallAdditionalModule(new Dictionary<ulong, string> { [stub] = nid }, new Dictionary<string, ulong>(), out var error), error);
            return stub;
        }

        // The words of the FreeBSD mcontext up to its stack segment, and in front of them where the handler goes on.
        private const int FaultWords = 25, SaSiginfo = 0x40, Sigsegv = 11;
        public const ulong StringBytes = 0x20;
        private readonly ulong _fault;

        /// <summary>A guest handler of SIGSEGV that stores the registers it is given and goes on behind the instruction.</summary>
        public void InstallFaultHandler()
        {
            var handler = Emit(c =>
            {
                c.mov(r8, _fault);
                for (var word = 1; word < FaultWords; word++)
                {
                    c.mov(rax, __qword_ptr[rdx + 0x40 + 8 * word]);
                    c.mov(__qword_ptr[r8 + 8 * word], rax);
                }

                c.mov(rax, __qword_ptr[r8]);
                c.mov(__qword_ptr[rdx + 0x40 + 160], rax);
                c.ret();
            });
            var action = new byte[28];
            BitConverter.TryWriteBytes(action, handler);
            BitConverter.TryWriteBytes(action.AsSpan(8), SaSiginfo);
            Assert.True(Memory.TryWrite(_fault + 0x1000, action));
            _context[CpuRegister.Rdi] = Sigsegv;
            _context[CpuRegister.Rsi] = _fault + 0x1000;
            _context[CpuRegister.Rdx] = 0;
            Assert.Equal(0, KernelSystemInfoExports.PosixSigaction(_context));
        }

        /// <summary>The fault the handler saw, RIP as its distance from the site. Fails if there was none.</summary>
        public ulong[] TakeFault(ulong site)
        {
            var words = Enumerable.Range(0, FaultWords).Select(word => word == 0 ? 0 : Read(_fault + 8 * (ulong)word)).ToArray();
            Assert.True(words[20] != 0, "the handler was not called");
            words[20] -= site;
            Assert.True(Memory.TryWrite(_fault, new byte[8 * FaultWords]));
            return words;
        }

        /// <summary>
        /// f(pointer): RBX is the pointer, RSI and RDI are ordinary memory, RCX is a small count and every other register
        /// has a value of its own when emit's code runs. The site is its first access. Returns 1, also where the handler
        /// went on behind the site.
        /// </summary>
        public ulong EmitFaulting(Action<Assembler> emit, ulong ordinary, out ulong site, out ulong behind)
        {
            var (found, end) = (0UL, 0UL);
            var function = Place(at =>
            {
                var bodyAt = at + (ulong)Prologue(0).Length;
                var body = Assemble(emit, bodyAt);
                var decoder = Decoder.Create(64, new ByteArrayCodeReader(body), bodyAt);
                Instruction instruction;
                do
                {
                    decoder.Decode(out instruction);
                    Assert.False(instruction.IsInvalid);
                }
                while (!WindowAccessTrampoline.AccessesMemory(in instruction));
                (found, end) = (instruction.IP, bodyAt + (ulong)body.Length);
                return [.. Prologue(instruction.NextIP), .. body, .. Assemble(Epilogue, end)];
            });
            (site, behind) = (found, end);
            return function;

            byte[] Prologue(ulong next) => Assemble(c =>
            {
                foreach (var register in new[] { rbx, rbp, r12, r13, r14, r15 })
                {
                    c.push(register);
                }

                c.sub(rsp, 0x108);
                Set(c, Register.RAX, _state + HostStack);
                c.mov(__qword_ptr[rax], rsp);
                Set(c, Register.RAX, _fault);
                Set(c, Register.RCX, next);
                c.mov(__qword_ptr[rax], rcx);
                c.push(0xA93); // carry, auxiliary, sign and overflow, but not parity and zero
                c.popfq();
                c.mov(rbx, rdi);
                foreach (var register in Order)
                {
                    if (register is not (Register.RSP or Register.RBX))
                    {
                        Set(c, register, register switch
                        {
                            Register.RCX => StringBytes,
                            Register.RSI => ordinary + 0x800,
                            Register.RDI => ordinary + 0xC00,
                            _ => 0x1111_0000_0000_0000UL * (ulong)(register - Register.RAX + 1) | 0xABCD,
                        });
                    }
                }
            }, 0);

            void Epilogue(Assembler c)
            {
                Set(c, Register.RAX, _state + HostStack);
                c.mov(rsp, __qword_ptr[rax]);
                c.add(rsp, 0x108);
                foreach (var register in new[] { r15, r14, r13, r12, rbp, rbx })
                {
                    c.pop(register);
                }

                c.cld();
                c.mov(eax, 1);
                c.ret();
            }

            static void Set(Assembler c, Register register, ulong value) => c.AddInstruction(Instruction.Create(Code.Mov_r64_imm64, register, value));
        }

        internal static byte[] Assemble(Action<Assembler> emit, ulong address)
        {
            var assembler = new Assembler(64);
            emit(assembler);
            using var stream = new MemoryStream();
            assembler.Assemble(new StreamCodeWriter(stream), address);
            return stream.ToArray();
        }

        public nint UnexpectedSlowPath { get; }

        public static byte PatternByteAt(int offset) => unchecked((byte)(offset * 37 + (offset >> 8) * 11 + 0x5B));

        public static ulong PatternAt(int offset)
        {
            var value = 0UL;
            for (var index = 7; index >= 0; index--)
            {
                value = (value << 8) | PatternByteAt(offset + index);
            }

            return value;
        }

        public ulong Map(ulong size) => MapAt(0, size);

        public ulong MapFixed(ulong address, ulong size)
        {
            Assert.Equal(address, MapAt(address, size));
            return address;
        }

        private ulong MapAt(ulong address, ulong size)
        {
            var offset = _direct;
            _direct += size;
            _kernel.Allocate(offset, size);
            return _kernel.Map(offset, size, address);
        }

        /// <summary>A map call without the fixed flag; returns where the memory is.</summary>
        public ulong MapAtHint(ulong hint, ulong size)
        {
            var offset = _direct;
            _direct += size;
            _kernel.Allocate(offset, size);
            return KernelBlockedWindowTests.MapAtHint(_kernel, hint, size, offset, alignment: 0);
        }

        public void BatchMapFixed(ulong address, ulong size)
        {
            var offset = _direct;
            _direct += size;
            _kernel.Allocate(offset, size);
            KernelBlockedWindowTests.BatchMapOne(_kernel, address, offset, size);
        }

        public void Protect(ulong address, ulong size, int protection = 0x33) => KernelBlockedWindowTests.Protect(_kernel, address, size, protection);

        public ulong Read(ulong address)
        {
            Span<byte> value = stackalloc byte[8];
            Assert.True(Memory.TryRead(address, value));
            return BitConverter.ToUInt64(value);
        }

        public byte[] ReadBytes(ulong address, ulong size)
        {
            var bytes = new byte[size];
            Assert.True(Memory.TryRead(address, bytes));
            return bytes;
        }

        public byte[] ReadCode(ulong address, int length) => new ReadOnlySpan<byte>((void*)address, length).ToArray();

        public ulong EmitStub(IReadOnlyList<byte> code)
        {
            var bytes = new byte[code.Count];
            for (var index = 0; index < bytes.Length; index++)
            {
                bytes[index] = code[index];
            }

            return Place(_ => bytes);
        }

        public ulong Emit(Action<Assembler> emit) => Place(address => Assemble(emit, address));

        /// <summary>What happens to code when it is loaded.</summary>
        public void Scan(ulong start, ulong end) => Backend.RescanTlsPatternsIfExecutable(start, end - start, HostMemory.PAGE_EXECUTE_READ);

        private ulong Place(Func<ulong, byte[]> encode)
        {
            var address = _code + _codeUsed;
            var bytes = encode(address);
            _codeUsed = (_codeUsed + (ulong)bytes.Length + 0x1F) & ~0xFUL;
            Assert.True(_codeUsed < CodeBytes - 0x10000);
            ReplaceCode(address, bytes);
            return address;
        }

        public void ReplaceCode(ulong address, byte[] bytes)
        {
            // Rewriting a site leaves its page read-execute.
            Assert.True(HostMemory.Protect((void*)address, (nuint)bytes.Length, HostMemory.PAGE_EXECUTE_READWRITE, out _));
            Marshal.Copy(bytes, 0, (nint)address, bytes.Length);
            Assert.True(HostMemory.Protect((void*)address, (nuint)bytes.Length, HostMemory.PAGE_EXECUTE_READ, out _));
        }

        public ulong Call(ulong function, ulong first, ulong second = 0, ulong third = 0, ulong stack = 0, ulong stackSize = 0)
        {
            Assert.True(TryCall(function, first, second, third, stack, stackSize, out var value, out var error), error);
            return value;
        }

        public bool TryCall(ulong function, ulong first, ulong second, ulong third, ulong stack, ulong stackSize, out ulong value, out string? error) =>
            Backend.TryCallGuestFunction(_context, function, first, second, third, stack, stackSize, "blocked-window", out value, out error);

        public void RunThreads(int count, ulong function, ulong first, ulong second)
        {
            using var start = new Barrier(count);
            var errors = new string?[count];
            var threads = new Thread[count];
            for (var index = 0; index < count; index++)
            {
                var slot = index;
                Assert.True(Memory.TryAllocateAtOrAbove(0x3_0000_0000, 0x10000, executable: false, 0x4000, out var stack));
                threads[slot] = new Thread(() =>
                {
                    var context = new CpuContext(new TrackedCpuMemory(Memory), Generation.Gen5);
                    start.SignalAndWait();
                    errors[slot] = Backend.TryCallGuestFunction(context, function, first, second, 0, stack, 0x10000, $"blocked-window-{slot}", out _, out var error)
                        ? null
                        : error ?? "failed";
                });
                threads[slot].Start();
            }

            foreach (var thread in threads)
            {
                Assert.True(thread.Join(TimeSpan.FromSeconds(30)), "a guest thread did not return");
            }

            Assert.All(errors, Assert.Null);
        }

        /// <summary>Runs each form on memory in the window: twice, as sites of their own. Goes on behind the last line of the report.</summary>
        public void FaultInEachForm(Instruction[] forms, string report)
        {
            var first = File.ReadAllLines(report) is { Length: > 0 } lines ? int.Parse(lines[^1]) + 1 : 0;
            for (var index = first; index < 2 * forms.Length; index++)
            {
                var form = forms[index / 2];
                var function = Emit(c =>
                {
                    c.push(rbx);
                    c.xor(eax, eax);
                    c.mov(ecx, 1);
                    c.xor(edx, edx);
                    c.xor(ebx, ebx);
                    c.vpcmpeqd(ymm0, ymm0, ymm0);
                    if (index % 2 != 0)
                    {
                        c.vpslldq(ymm0, ymm0, 8);
                    }

                    c.vpxor(ymm3, ymm3, ymm3);
                    foreach (var register in new[] { ymm4, ymm5, ymm6, ymm7 })
                    {
                        c.vmovdqa(register, ymm0);
                    }

                    c.movdq2q(mm1, xmm0);
                    c.movdq2q(mm2, xmm0);
                    c.AddInstruction(form);
                    c.fninit();
                    c.pop(rbx);
                    c.ret();
                });
                // Any divisor but zero, and as a control or a mask nothing special.
                Assert.True(Memory.TryWrite(_window, Enumerable.Repeat((byte)0x01, 0x400).ToArray()));
                File.AppendAllText(report, $"{index}\n");
                var before = Backend.WindowAccessCounters;
                Call(function, _window + 0x100);
                Assert.True(Backend.WindowAccessCounters.Patched + Backend.WindowAccessCounters.Unpatched > before.Patched + before.Unpatched, $"{form} never met the window");
            }

            File.AppendAllText(report, Completed);
        }

        /// <summary>Takes the pages that one form of the jump at a short site can reach.</summary>
        public bool BlockJumpTarget(ulong site, int length, int prefixes)
        {
            var free = length - prefixes - 1;
            uint high = 0;
            for (var index = free; index < 4; index++)
            {
                high |= (uint)*(byte*)(site + (ulong)(length + index - free)) << (8 * index);
            }

            var target = unchecked(site + (ulong)(prefixes + 5) + (ulong)(long)(int)high);
            var page = target & ~0x3FFFUL;
            var end = (target + (1UL << (8 * free)) + 5 + 0x3FFF) & ~0x3FFFUL;
            var all = true;
            for (; page < end; page += 0x4000)
            {
                // Part of it may be taken already.
                all &= HostMemory.Alloc((void*)page, 0x4000, HostMemory.MEM_RESERVE | HostMemory.MEM_COMMIT, HostMemory.PAGE_READWRITE) == (void*)page;
            }

            return all;
        }

        private sealed record Snapshot(ulong[] Registers, ulong Flags, byte[] Vectors, byte[] Scratch, byte[] Data, byte[] Stack);

        private const ulong ParityAndAdjust = 0x14;

        /// <summary>
        /// Runs a case and collects what differs. On CI machines Rosetta now and then loses PF and AF between two
        /// instructions, in programs without a fault too (RosettaOracle in the translator's tests). A case in which only
        /// those differ runs again from new code, and what differs then counts.
        /// </summary>
        public void RunCase(Case test, List<string> failures)
        {
            var doubtful = new List<string>();
            RunCase(test, failures, doubtful);
            if (doubtful.Count != 0)
            {
                Console.Error.WriteLine($"[BLOCKED-WINDOW] once more, for PF and AF: {string.Join("; ", doubtful)}");
                RunCase(test, failures, failures);
            }
        }

        private void RunCase(Case test, List<string> failures, List<string> doubtful)
        {
            var ordinary = _ordinary + 0x20000;
            var window = _window + 0x20000;
            var function = BuildCase(test, ordinary, out var behind);
            var windowFunction = function;
            if (test.PerAddress)
            {
                windowFunction = BuildCase(test, window, out _);
            }

            var before = Backend.WindowAccessCounters.Patched;
            var expected = Run(test, function, ordinary, behind);
            if (Backend.WindowAccessCounters.Patched != before)
            {
                failures.Add($"{test.Name}: rewritten without a fault in the window");
            }

            if (test.IsMasked)
            {
                Scan(function, behind);
            }

            Compare(test, "first access", expected, Run(test, windowFunction, window, behind), failures, doubtful);
            var patched = Backend.WindowAccessCounters.Patched - before;
            // An access the window's instruction never makes (a string of length zero) does not fault.
            if (patched != test.Sites && !test.Name.Contains("nothing to do", StringComparison.Ordinal))
            {
                failures.Add($"{test.Name}: {patched} sites rewritten, expected {test.Sites}");
            }

            Compare(test, "through the jump", expected, Run(test, windowFunction, window, behind), failures, doubtful);
            if (!test.PerAddress)
            {
                Compare(test, "through the jump, outside the window", expected, Run(test, windowFunction, ordinary, behind), failures, doubtful);
            }

            if (Backend.WindowAccessCounters.Patched - before != patched)
            {
                failures.Add($"{test.Name}: a rewritten site was rewritten again");
            }
        }

        // Loads the state, runs the case's instruction, stores the state. behind is the code after the instruction.
        private ulong BuildCase(Case test, ulong target, out ulong behind)
        {
            var afterOffset = 0UL;
            MemoryOperand State(int offset) => At(_state + (ulong)offset);
            var address = Place(at =>
            {
                var c = new Assembler(64);
                foreach (var register in new[] { rbx, rbp, r12, r13, r14, r15 })
                {
                    c.push(register);
                }

                c.AddInstruction(Instruction.Create(Code.Mov_rm64_r64, State(HostStack), Register.RSP));
                for (var index = 0; index < 4; index++)
                {
                    c.AddInstruction(Instruction.Create(Code.VEX_Vmovdqu_ymm_ymmm256, Register.YMM0 + index, State(InVectors + 32 * index)));
                }

                test.Before?.Invoke(c, _state + Scratch);
                c.AddInstruction(Instruction.Create(Code.Push_rm64, State(InFlags)));
                c.popfq();
                for (var index = 0; index < Order.Length; index++)
                {
                    c.AddInstruction(Instruction.Create(Code.Mov_r64_rm64, Order[index], State(In + 8 * index)));
                }

                test.Emit(c, target);
                var after = c.CreateLabel();
                c.Label(ref after);
                c.nop(); // holds the label where the site's code may end in a branch
                test.After?.Invoke(c, _state + Scratch);
                for (var index = 0; index < Order.Length; index++)
                {
                    c.AddInstruction(Instruction.Create(Code.Mov_rm64_r64, State(Out + 8 * index), Order[index]));
                }

                c.AddInstruction(Instruction.Create(Code.Mov_r64_rm64, Register.RSP, State(HostStack)));
                c.pushfq();
                c.AddInstruction(Instruction.Create(Code.Pop_rm64, State(OutFlags)));
                c.cld();
                for (var index = 0; index < 4; index++)
                {
                    c.AddInstruction(Instruction.Create(Code.VEX_Vmovdqu_ymmm256_ymm, State(OutVectors + 32 * index), Register.YMM0 + index));
                }

                foreach (var register in new[] { r15, r14, r13, r12, rbp, rbx })
                {
                    c.pop(register);
                }

                c.ret();
                using var stream = new MemoryStream();
                var result = c.Assemble(new StreamCodeWriter(stream), at, BlockEncoderOptions.ReturnNewInstructionOffsets);
                afterOffset = result.GetLabelRIP(after) - at;
                return stream.ToArray();
            });
            behind = address + afterOffset;
            return address;
        }

        private Snapshot Run(Case test, ulong function, ulong target, ulong behind)
        {
            var data = (byte*)GuestAddressWindow.ToHost(target);
            for (var offset = -DataBefore; offset < DataBytes - DataBefore; offset++)
            {
                data[offset] = PatternByteAt(offset);
            }

            // A pointer to the code behind the site, for the forms that go where memory says.
            *(ulong*)(data + 0x18) = behind;
            test.Data?.Invoke((ulong)data, _stack);
            for (var offset = -StackAbove; offset < StackAbove; offset++)
            {
                *(byte*)(_stack + (ulong)offset) = unchecked((byte)(offset * 13 + 7));
            }

            var registers = new Registers { Rbx = target, Rsp = _stack };
            test.Setup?.Invoke(registers, target);
            var state = (byte*)_state;
            new Span<byte>(state, 0x500).Clear();
            var values = registers.InOrder();
            for (var index = 0; index < values.Length; index++)
            {
                ((ulong*)(state + In))[index] = values[index];
            }

            *(ulong*)(state + InFlags) = registers.Flags;
            for (var index = 0; index < 128; index++)
            {
                state[InVectors + index] = unchecked((byte)(index * 29 + 0x61));
            }

            Call(function, 0);
            // Pointers to the operand compare by their distance from it.
            var outRegisters = new ulong[16];
            for (var index = 0; index < outRegisters.Length; index++)
            {
                var value = ((ulong*)(state + Out))[index];
                outRegisters[index] = value - (target - 0x20000) < 0x40000 ? value - target + 0xAAAA_0000_0000 : value;
            }

            if (values[3] == target - _stack && outRegisters[3] == values[3])
            {
                outRegisters[3] = 0xAAAA_0000_0001; // the operand's distance from RSP
            }

            var stackLow = test.IsCall ? -8 : -RedZone;
            return new Snapshot(
                outRegisters,
                *(ulong*)(state + OutFlags),
                new Span<byte>(state + OutVectors, 128).ToArray(),
                new Span<byte>(state + Scratch, ScratchBytes).ToArray(),
                Relative(new Span<byte>(data - DataBefore, DataBytes), target),
                new Span<byte>((byte*)_stack + stackLow, StackAbove - stackLow).ToArray());
        }

        // Memory with the pointers a case stored in it replaced the same way.
        private static byte[] Relative(ReadOnlySpan<byte> memory, ulong target)
        {
            var copy = memory.ToArray();
            for (var offset = 0; offset + 8 <= copy.Length; offset += 8)
            {
                var value = BitConverter.ToUInt64(copy, offset);
                if (value - (target - 0x20000) < 0x40000)
                {
                    BitConverter.TryWriteBytes(copy.AsSpan(offset), value - target + 0xAAAA_0000_0000);
                }
            }

            return copy;
        }

        private static void Compare(Case test, string pass, Snapshot expected, Snapshot actual, List<string> failures, List<string> doubtful)
        {
            for (var index = 0; index < 16; index++)
            {
                if (expected.Registers[index] != actual.Registers[index])
                {
                    failures.Add($"{test.Name}, {pass}: {Order[index]} is 0x{actual.Registers[index]:X}, expected 0x{expected.Registers[index]:X}");
                }
            }

            if (expected.Flags != actual.Flags)
            {
                var list = ((expected.Flags ^ actual.Flags) & ~ParityAndAdjust) == 0 ? doubtful : failures;
                list.Add($"{test.Name}, {pass}: flags 0x{actual.Flags:X}, expected 0x{expected.Flags:X}");
            }

            Differ("vectors", expected.Vectors, actual.Vectors);
            Differ("stored state", expected.Scratch, actual.Scratch);
            Differ("memory", expected.Data, actual.Data);
            Differ("stack", expected.Stack, actual.Stack);

            void Differ(string what, byte[] wanted, byte[] got)
            {
                var at = wanted.AsSpan().CommonPrefixLength(got);
                if (at != wanted.Length)
                {
                    failures.Add($"{test.Name}, {pass}: {what} differ at +0x{at:X}: 0x{got[at]:X2}, expected 0x{wanted[at]:X2}");
                }
            }
        }

        public void Dispose()
        {
            FiberExports.ResetRuntimeState();
            _dispatcher.Dispose();
            _kernel.Dispose();
        }
    }
}
