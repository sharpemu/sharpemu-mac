// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using Iced.Intel;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Cpu;

// Instructions the console's Zen 2 has and Rosetta 2 raises #UD for, run for real with the fault handler. The code is
// placed after loading, so the loader's rewrites do not see it: each instruction takes the fault path, as one does that
// the loader finds no span for.
public sealed partial class BlockedWindowExecutionTests
{
    // A leaf function keeps its locals in the 128 bytes below RSP.
    [Fact]
    public Task ARecoveredInstructionLeavesTheWholeRedZoneAlone() =>
        InWorker(nameof(ARecoveredInstructionLeavesTheWholeRedZoneAlone), guest =>
        {
            var function = guest.Emit(c =>
            {
                for (var slot = 1; slot <= 16; slot++)
                {
                    c.lea(rcx, __[rsi + slot]);
                    c.mov(__qword_ptr[rsp - 8 * slot], rcx);
                }

                c.movq(xmm1, rdi);
                c.extrq(xmm1, 8, 8);
                c.xor(eax, eax);
                for (var slot = 1; slot <= 16; slot++)
                {
                    c.lea(rcx, __[rsi + slot]);
                    c.xor(rcx, __qword_ptr[rsp - 8 * slot]);
                    c.or(rax, rcx);
                }

                c.movq(rdx, xmm1);
                c.shl(rdx, 56);
                c.or(rax, rdx);
                c.ret();
            });
            Assert.Equal(0x5A00_0000_0000_0000UL, guest.Call(function, 0x1111_1111_1111_5A11, 0x7000));

            // A division by zero in managed code on such a thread is still an exception.
            Assert.Throws<DivideByZeroException>(() => Divide(7, 0));
            Assert.Equal(0x5A00_0000_0000_0000UL, guest.Call(function, 0x1111_1111_1111_5A11, 0x7000));
        });

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int Divide(int dividend, int divisor) => dividend / divisor;
}
