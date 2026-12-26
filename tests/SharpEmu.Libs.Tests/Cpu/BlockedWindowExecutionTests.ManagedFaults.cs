// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Iced.Intel;
#if SHARPEMU_CPU_MACOS_X64
using SharpEmu.Cpu.DirectExecution.MacOS.X64;
#endif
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

#if SHARPEMU_CPU_MACOS_X64
    private const string MeasureVariable = "SHARPEMU_GUARD_FAULT_BENCH_OUTPUT";

    // Opt-in (SHARPEMU_GUARD_FAULT_BENCH_OUTPUT names the report): what a guest store to a guarded page costs with and
    // without the native step in the signal's entry, in alternating blocks of one process.
    [Fact]
    public async Task GuardFaultCost()
    {
        if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable(MeasureVariable)))
        {
            return;
        }

        await InWorker(nameof(GuardFaultCost), MeasureGuardFaults);
    }

    private static unsafe void MeasureGuardFaults(Guest guest)
    {
        const int pages = 64, blocks = 1200;
        GuestImageWriteTracker.Configure(enabled: true);
        var memory = guest.Map(pages * TrackedPage);
        var store = guest.Emit(c =>
        {
            var again = c.CreateLabel();
            c.Label(ref again);
            c.mov(__qword_ptr[rdi], rsi);
            c.add(rdi, (int)TrackedPage);
            c.dec(rsi);
            c.jne(again);
            c.xor(eax, eax);
            c.ret();
        });
        Span<nint> entries = [CurrentHandler(), PosixFaultBridge.CreateSignalTrampoline(emitNativeStep: null)];
        List<double>[] costs = [[], []];
        for (var block = 0; block < blocks + 4; block++)
        {
            // ABBA
            var arm = (block & 3) is 1 or 2 ? 1 : 0;
            SetHandler(entries[arm]);
            for (var page = 0; page < pages; page++)
            {
                GuestImageWriteTracker.Track(memory + (ulong)page * TrackedPage, TrackedPage);
            }

            var started = Stopwatch.GetTimestamp();
            guest.Call(store, memory, pages);
            var elapsed = Stopwatch.GetElapsedTime(started);
            for (var page = 0; page < pages; page++)
            {
                Assert.True(GuestImageWriteTracker.ConsumeDirty(memory + (ulong)page * TrackedPage));
            }

            if (block >= 4)
            {
                costs[arm].Add(elapsed.TotalNanoseconds / pages);
            }
        }

        SetHandler(entries[0]);
        // Each pair of neighbouring blocks has one of each kind, so the load of the machine drops out of the difference.
        var differences = costs[0].Zip(costs[1], (with, without) => with - without).Order().ToArray();
        File.AppendAllText(Environment.GetEnvironmentVariable(MeasureVariable)!, FormattableString.Invariant(
            $"native step alone {TimeNativeStep(guest):F1} ns; with - without per fault: quartiles {differences[differences.Length / 4]:F0} / {differences[differences.Length / 2]:F0} / {differences[differences.Length * 3 / 4]:F0} ns\n"));
        File.AppendAllLines(Environment.GetEnvironmentVariable(MeasureVariable)!, costs.Select((cost, arm) =>
        {
            cost.Sort();
            return FormattableString.Invariant(
                $"{(arm == 0 ? "with" : "without")} native step: {cost.Count * pages} faults, ns per fault: min {cost[0]:F0}, quartiles {cost[cost.Count / 4]:F0} / {cost[cost.Count / 2]:F0} / {cost[cost.Count * 3 / 4]:F0}");
        }));
    }

    // On a routed thread and out of native code, as after a guest's fault.
    private static unsafe double TimeNativeStep(Guest guest)
    {
        const int rounds = 20_000_000;
        MacOSGuestFaultRouting.RouteGuestFaultsToSignals();
        var loop = (delegate* unmanaged<int, int>)guest.Emit(c =>
        {
            var again = c.CreateLabel();
            c.push(rbx);
            c.mov(ebx, edi);
            c.Label(ref again);
            c.mov(edi, PosixSignalLayout.SigBus);
            MacOSGuestFaultRouting.EmitReturnToRuntime(c);
            c.test(eax, eax);
            c.dec(ebx);
            c.jne(again);
            c.pop(rbx);
            c.ret();
        });
        Assert.Equal(0, loop(rounds));
        var started = Stopwatch.GetTimestamp();
        Assert.Equal(0, loop(rounds));
        return Stopwatch.GetElapsedTime(started).TotalNanoseconds / rounds;
    }

    private static unsafe nint CurrentHandler()
    {
        byte* action = stackalloc byte[PosixSignalLayout.SigactionSize];
        Assert.Equal(0, PosixSignalLayout.Sigaction(PosixSignalLayout.SigBus, null, action));
        return *(nint*)action;
    }

    private static unsafe void SetHandler(nint handler)
    {
        byte* action = stackalloc byte[PosixSignalLayout.SigactionSize];
        foreach (var signal in new[] { PosixSignalLayout.SigBus, 11 })
        {
            Assert.Equal(0, PosixSignalLayout.Sigaction(signal, null, action));
            *(nint*)action = handler;
            Assert.Equal(0, PosixSignalLayout.Sigaction(signal, action, null));
        }
    }
#endif
}
