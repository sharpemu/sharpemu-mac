// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using Iced.Intel;
using SharpEmu.Core.Cpu.Emulation;
using SharpEmu.HLE;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Cpu;

// Instructions the console's Zen 2 has and Rosetta 2 raises #UD for, run for real with the fault handler. The code is
// placed after loading, so the loader's rewrites do not see it: each instruction takes the fault path, as one does that
// the loader finds no span for.
public sealed partial class BlockedWindowExecutionTests
{
    [Fact]
    public Task AScalarStreamingStoreStoresAndFaultsOnlyOnce() =>
        InWorker(nameof(AScalarStreamingStoreStoresAndFaultsOnlyOnce), guest =>
        {
            var store = guest.Emit(c =>
            {
                c.movq(xmm1, rsi);
                c.movq(xmm9, rdx);
                c.movntss(__dword_ptr[rdi], xmm1);
                c.movntsd(__qword_ptr[rdi + 8], xmm9);
                c.mov(rax, __qword_ptr[rdi + 8]);
                c.ret();
            });
            foreach (var memory in new[] { guest.Map(0x4000), guest.MapFixed(0x16_0000_0000, 0x4000) })
            {
                for (var call = 1UL; call <= 3; call++)
                {
                    Assert.True(guest.Memory.TryWrite(memory, BitConverter.GetBytes(ulong.MaxValue)));
                    Assert.Equal(0x1111_2222_3333_0000 + call, guest.Call(store, memory, 0xAAAA_BBBB_0000_0000 + call, 0x1111_2222_3333_0000 + call));
                    Assert.Equal(0xFFFF_FFFF_0000_0000 + call, guest.Read(memory));
                }
            }
        });

    [Fact]
    public Task ThreadsThatMeetAScalarStreamingStoreTogetherAllGoOn() =>
        InWorker(nameof(ThreadsThatMeetAScalarStreamingStoreTogetherAllGoOn), guest =>
        {
            var memory = guest.Map(0x4000);
            for (var round = 0; round < 20; round++)
            {
                var store = guest.Emit(c =>
                {
                    c.movq(xmm1, rsi);
                    c.movntss(__dword_ptr[rdi], xmm1);
                    c.ret();
                });
                guest.RunThreads(4, store, memory, 0x5151_0000 + (ulong)round);
                Assert.Equal(0x5151_0000 + (ulong)round, guest.Read(memory));
            }
        });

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

    [Fact]
    public Task CacheLineZeroClearsItsLineWhereTheLoaderCouldNotRewriteIt() =>
        InWorker(nameof(CacheLineZeroClearsItsLineWhereTheLoaderCouldNotRewriteIt), guest =>
        {
            // The red zone, the flags and RAX stay as they are.
            var zero = guest.Emit(c =>
            {
                c.mov(__qword_ptr[rsp - 8], rsi);
                c.mov(rax, rdi);
                c.stc();
                c.clzero();
                c.mov(rcx, __qword_ptr[rsp - 8]);
                c.adc(rcx, 0);
                c.sub(rax, rdi);
                c.add(rax, rcx);
                c.clwb(__byte_ptr[rdi]);
                c.ret();
            });
            foreach (var memory in new[] { guest.Map(0x4000), guest.MapFixed(0x16_0000_0000, 0x4000) })
            {
                for (var call = 0; call < 3; call++)
                {
                    Assert.True(guest.Memory.TryWrite(memory, Enumerable.Repeat((byte)0xEE, 192).ToArray()));
                    Assert.Equal(0x7001UL, guest.Call(zero, memory + 64 + 13, 0x7000));
                    var expected = Enumerable.Repeat((byte)0xEE, 192).ToArray();
                    expected.AsSpan(64, 64).Clear();
                    Assert.Equal(expected, guest.ReadBytes(memory, 192));
                }
            }
        });

    [Fact]
    public Task TheRegisterFormOfInsertqTakesItsFieldFromTheSourcesHighHalf() =>
        InWorker(nameof(TheRegisterFormOfInsertqTakesItsFieldFromTheSourcesHighHalf), guest =>
        {
            const ulong destination = 0x1111_2222_3333_4444, source = 0xAAAA_BBBB_CCCC_DDDD;
            foreach (var (length, index) in new[] { (16, 8), (0, 0), (20, 50), (63, 1) })
            {
                var insert = guest.Emit(c =>
                {
                    c.movq(xmm1, rdi);
                    c.movq(xmm2, rsi);
                    c.mov(rax, 0x5A5A_0000_0000_C0C0UL | (uint)length | ((ulong)index << 8));
                    c.pinsrq(xmm2, rax, 1);
                    c.insertq(xmm1, xmm2);
                    c.movq(rax, xmm1);
                    c.ret();
                });
                Assert.Equal(Sse4aBitFieldEmulator.InsertBitField(destination, source, length, index), guest.Call(insert, destination, source));
            }
        });

    [Fact]
    public Task ProcessorIdAndHardwareSeedAreDelivered() =>
        InWorker(nameof(ProcessorIdAndHardwareSeedAreDelivered), guest =>
        {
            var processor = guest.Emit(c =>
            {
                c.mov(rax, -1L);
                c.rdpid(rax);
                c.ret();
            });
            Assert.InRange(guest.Call(processor, 0), 0UL, 15UL);

            // Returns the carry flag, which reports a delivered value; the 32-bit form clears the upper half.
            var seed = guest.Emit(c =>
            {
                c.xor(ecx, ecx);
                c.rdseed(rax);
                c.setc(cl);
                c.mov(__qword_ptr[rdi], rax);
                c.mov(rdx, -1L);
                c.rdseed(edx);
                c.mov(__qword_ptr[rdi + 8], rdx);
                c.mov(eax, ecx);
                c.ret();
            });
            var memory = guest.Map(0x4000);
            Assert.Equal(1UL, guest.Call(seed, memory));
            var first = guest.Read(memory);
            Assert.InRange(guest.Read(memory + 8), 0UL, uint.MaxValue);
            Assert.Equal(1UL, guest.Call(seed, memory));
            Assert.NotEqual(first, guest.Read(memory));
        });
}
