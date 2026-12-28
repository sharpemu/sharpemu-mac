// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using Iced.Intel;
using SharpEmu.HLE;
using SharpEmu.HLE.Host;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Cpu;

// Access faults of managed code on a thread that runs guest code: they are the runtime's, and the guest's stay ours.
public sealed partial class BlockedWindowExecutionTests
{
    private const ulong TrackedPage = HostPage.Bytes;

    [Fact]
    public Task ANullDereferenceInAnImportFailsThatCallLikeAnyOtherException() =>
        InWorker(nameof(ANullDereferenceInAnImportFailsThatCallLikeAnyOtherException), guest =>
        {
            GuestImageWriteTracker.Configure(enabled: true);
            var caller = EmitImportCaller(guest);
            var memory = guest.Map(0x8000);

            var log = new StringWriter();
            var console = Console.Error;
            Console.SetError(TextWriter.Synchronized(log));
            try
            {
                guest.ManagedImport = _ => throw new InvalidOperationException("thrown");
                var thrown = CallAndFault(guest, caller, memory);
                guest.ManagedImport = _ => Length(null!);
                for (var call = 0; call < 5; call++)
                {
                    Assert.Equal(thrown, CallAndFault(guest, caller, memory));
                }

                // Caught by the import itself: the guest sees what the import returns.
                guest.ManagedImport = context =>
                {
                    Assert.Throws<NullReferenceException>(() => Length(null!));
                    context[CpuRegister.Rax] = 0x77;
                    return 0x77;
                };
                Assert.Equal(0x77UL, CallAndFault(guest, caller, memory));
            }
            finally
            {
                Console.SetError(console);
            }

            Assert.Contains("HLE dispatch error for " + Guest.ManagedImportNid + ": InvalidOperationException", log.ToString());
            Assert.Equal(5, log.ToString().Split("HLE dispatch error for " + Guest.ManagedImportNid + ": NullReferenceException").Length - 1);
        });

    [Fact]
    public Task NullDereferencesInImportsOfSeveralThreadsStayApart() =>
        InWorker(nameof(NullDereferencesInImportsOfSeveralThreadsStayApart), guest =>
        {
            var calls = 0;
            guest.ManagedImport = _ => (Interlocked.Increment(ref calls) & 1) == 0 ? Length(null!) : 0;
            var import = guest.InstallImport(Guest.ManagedImportNid);
            var loop = guest.Emit(c =>
            {
                var again = c.CreateLabel();
                c.push(rbx);
                c.mov(ebx, 200);
                c.Label(ref again);
                c.mov(rax, import);
                c.call(rax);
                c.dec(ebx);
                c.jne(again);
                c.pop(rbx);
                c.xor(eax, eax);
                c.ret();
            });
            guest.RunThreads(4, loop, 0, 0);
            Assert.Equal(800, calls);
        });

    // f(memory, stack): stores what the import returns, then runs the two faults that need the thread's faults to be ours
    // again: a store to a tracked page that holds RSP, which the runtime calls a stack overflow, and an emulated
    // instruction with a local in the red zone.
    private static ulong EmitImportCaller(Guest guest)
    {
        var import = guest.InstallImport(Guest.ManagedImportNid);
        return guest.Emit(c =>
        {
            c.push(rbx);
            c.push(r12);
            c.sub(rsp, 8);
            c.mov(rbx, rdi);
            c.mov(r12, rsi);
            c.mov(rax, import);
            c.call(rax);
            c.mov(__qword_ptr[rbx], rax);
            c.mov(rcx, rsp);
            c.mov(rsp, r12);
            c.mov(__qword_ptr[rsp + 8], rbx);
            c.mov(rsp, rcx);
            c.mov(__qword_ptr[rsp - 8], rbx);
            c.movq(xmm1, rbx);
            c.extrq(xmm1, 16, 0);
            c.xor(eax, eax);
            c.cmp(__qword_ptr[rsp - 8], rbx);
            c.sete(al);
            c.add(rsp, 8);
            c.pop(r12);
            c.pop(rbx);
            c.ret();
        });
    }

    private static ulong CallAndFault(Guest guest, ulong caller, ulong memory)
    {
        var tracked = memory + 0x4000;
        GuestImageWriteTracker.Track(tracked, TrackedPage);
        Assert.Equal(1UL, guest.Call(caller, memory, tracked + 0x40));
        Assert.True(GuestImageWriteTracker.ConsumeDirty(tracked), "the store did not fault");
        Assert.Equal(memory, guest.Read(tracked + 0x48));
        return guest.Read(memory);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int Length(int[] values) => values.Length;
}
