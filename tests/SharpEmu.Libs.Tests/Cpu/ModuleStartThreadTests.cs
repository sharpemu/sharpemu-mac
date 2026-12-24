// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Iced.Intel;
using SharpEmu.Core.Cpu;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Loader;
using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using Xunit;
using static Iced.Intel.AssemblerRegisters;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// Threads a module start creates belong to the process: nothing waits for them and nothing ends them before the
/// process does. Run natively in a worker process; plain arm64 `dotnet test` returns early (docs/macos/testing.md).
/// </summary>
public sealed class ModuleStartThreadTests
{
    private const string Completed = "[MODULE-START] completed";
    private const string CreateNid = "6UgtwV+0zb4";
    private const string JoinNid = "onNY9Byn-W8";
    private const string UsleepNid = "1jfXLRVzisc";
    private const ulong Code = 0x9_0000_0000;
    private const int CodeBytes = 0x4000;
    private const ulong WorkerResult = 0x77;

    // The data page the guest functions share.
    private const int Counter = 0, Stop = 8, Thread = 0x10, CreateResult = 0x18, SecondStart = 0x20, Entry = 0x28, JoinResult = 0x30, JoinValue = 0x38, Tries = 0x40;

    [Fact]
    public async Task AThreadOfAModuleStartRunsThroughTheNextStartAndTheEntry()
    {
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64 || !OperatingSystem.IsMacOS()) return;
        if (Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.WorkerEnvironmentVariable) == "1")
        {
            RunGuest();
            File.WriteAllText(Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.FaultWorkerReportVariable)!, Completed);
            return;
        }

        var report = Path.GetTempFileName();
        try
        {
            var result = await Gen5NativeReturnSmokeTests.RunIsolatedWorker(
                typeof(ModuleStartThreadTests), nameof(AThreadOfAModuleStartRunsThroughTheNextStartAndTheEntry), report);
            Assert.True(result.Completed, result.Output);
            Assert.True(result.ExitCode == 0, result.Output);
            Assert.True(File.ReadAllText(report) == Completed, result.Output);
        }
        finally
        {
            File.Delete(report);
        }
    }

    private static unsafe void RunGuest()
    {
        using var memory = new PhysicalVirtualMemory();
        var image = new SelfLoader().Load(Gen5NativeReturnSmokeTests.BuildSyntheticElf([0xC3]), memory);
        var modules = new ModuleManager();
        modules.RegisterExports(SharpEmu.Generated.SysAbiExportRegistry.CreateExports(Generation.Gen5));
        modules.Freeze();
        var dispatcher = new CpuDispatcher(memory, modules, new DirectExecutionBackend(modules));
        Assert.True(memory.TryAllocateAtOrAbove(0x1_0000_0000, 0x4000, false, 0x4000, out var data));
        var code = (byte*)HostMemory.Alloc((void*)Code, CodeBytes, HostMemory.MEM_RESERVE | HostMemory.MEM_COMMIT, HostMemory.PAGE_EXECUTE_READWRITE);
        Assert.Equal(Code, (ulong)code);

        var used = 0;
        ulong Place(byte[] bytes)
        {
            var address = Code + (ulong)used;
            bytes.CopyTo(new Span<byte>(code + used, bytes.Length));
            used += (bytes.Length + 15) & ~15;
            return address;
        }

        ulong Emit(Action<Assembler> body)
        {
            var assembler = new Assembler(64);
            body(assembler);
            using var stream = new MemoryStream();
            assembler.Assemble(new StreamCodeWriter(stream), Code + (ulong)used);
            return Place(stream.ToArray());
        }

        byte[] slot = [.. Enumerable.Repeat((byte)0x90, 16)];
        var (create, join, usleep) = (Place(slot), Place(slot), Place(slot));
        var stubs = new Dictionary<ulong, string>(image.ImportStubs) { [create] = CreateNid, [join] = JoinNid, [usleep] = UsleepNid };

        void Call(Assembler c, ulong stub)
        {
            c.mov(rax, stub);
            c.call(rax);
        }

        var worker = Emit(c =>
        {
            var loop = c.CreateLabel();
            c.push(rbx);
            c.mov(rbx, rdi);
            c.Label(ref loop);
            c.@lock.inc(__qword_ptr[rbx + Counter]);
            c.mov(edi, 1000);
            Call(c, usleep);
            c.cmp(__qword_ptr[rbx + Stop], 0);
            c.je(loop);
            c.mov(eax, (uint)WorkerResult);
            c.pop(rbx);
            c.ret();
        });
        var firstStart = Emit(c =>
        {
            c.push(rbx);
            c.mov(rbx, data);
            c.lea(rdi, __[rbx + Thread]);
            c.xor(esi, esi);
            c.mov(rdx, worker);
            c.mov(rcx, rbx);
            c.xor(r8d, r8d);
            Call(c, create);
            c.mov(__qword_ptr[rbx + CreateResult], rax);
            c.xor(eax, eax);
            c.pop(rbx);
            c.ret();
        });

        // Stores 1 once the worker has counted on twice, or gives up after about two seconds.
        void WatchTheWorker(Assembler c, int result)
        {
            var (loop, done) = (c.CreateLabel(), c.CreateLabel());
            c.mov(r12, __qword_ptr[rbx + Counter]);
            c.add(r12, 2);
            c.mov(__qword_ptr[rbx + Tries], 0);
            c.Label(ref loop);
            c.cmp(__qword_ptr[rbx + Tries], 2000);
            c.ja(done);
            c.inc(__qword_ptr[rbx + Tries]);
            c.mov(edi, 1000);
            Call(c, usleep);
            c.cmp(__qword_ptr[rbx + Counter], r12);
            c.jb(loop);
            c.mov(__qword_ptr[rbx + result], 1);
            c.Label(ref done);
            c.nop();
        }

        var secondStart = Emit(c =>
        {
            c.push(rbx);
            c.push(r12);
            c.sub(rsp, 8);
            c.mov(rbx, data);
            WatchTheWorker(c, SecondStart);
            c.xor(eax, eax);
            c.add(rsp, 8);
            c.pop(r12);
            c.pop(rbx);
            c.ret();
        });
        var entry = Emit(c =>
        {
            c.push(rbx);
            c.push(r12);
            c.sub(rsp, 8);
            c.mov(rbx, data);
            WatchTheWorker(c, Entry);
            c.mov(__qword_ptr[rbx + Stop], 1);
            c.mov(rdi, __qword_ptr[rbx + Thread]);
            c.lea(rsi, __[rbx + JoinValue]);
            Call(c, join);
            c.mov(__qword_ptr[rbx + JoinResult], rax);
            c.xor(eax, eax);
            c.add(rsp, 8);
            c.pop(r12);
            c.pop(rbx);
            c.ret();
        });

        ulong Read(int offset)
        {
            var bytes = new byte[sizeof(ulong)];
            Assert.True(memory.TryRead(data + (ulong)offset, bytes));
            return BitConverter.ToUInt64(bytes);
        }

        var options = new CpuExecutionOptions { CpuEngine = CpuExecutionEngine.NativeOnly, StrictDynlibResolution = true };
        // Ends the worker for a start that waits for it, so that the test fails instead of hanging.
        var stoppedByTheHost = false;
        using var watchdog = new Timer(_ =>
        {
            stoppedByTheHost = true;
            memory.TryWrite(data + Stop, BitConverter.GetBytes(1UL));
        }, null, TimeSpan.FromSeconds(20), System.Threading.Timeout.InfiniteTimeSpan);

        Assert.True(memory.TryWrite(data + JoinResult, BitConverter.GetBytes(ulong.MaxValue)));
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, dispatcher.DispatchModuleInitializer(
            firstStart, Generation.Gen5, stubs, image.RuntimeSymbols, "first.prx", options));
        Assert.False(stoppedByTheHost, "the module start waited for the thread it created");
        Assert.Equal(0UL, Read(CreateResult));
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, dispatcher.DispatchModuleInitializer(
            secondStart, Generation.Gen5, stubs, image.RuntimeSymbols, "second.prx", options));
        Assert.Equal(1UL, Read(SecondStart));
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, dispatcher.DispatchEntry(
            entry, Generation.Gen5, stubs, image.RuntimeSymbols, "eboot.bin", options));
        Assert.Equal(1UL, Read(Entry));
        Assert.Equal(0UL, Read(JoinResult));
        Assert.Equal(WorkerResult, Read(JoinValue));
        dispatcher.Dispose();
        Assert.Null(GuestThreadExecution.Scheduler);

        // A process that ends right after such a start takes its thread and its scheduler with it.
        Assert.True(memory.TryWrite(data + Stop, BitConverter.GetBytes(0UL)));
        dispatcher = new CpuDispatcher(memory, modules, new DirectExecutionBackend(modules));
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, dispatcher.DispatchModuleInitializer(
            firstStart, Generation.Gen5, stubs, image.RuntimeSymbols, "first.prx", options));
        Assert.NotNull(GuestThreadExecution.Scheduler);
        dispatcher.Dispose();
        Assert.False(dispatcher.NativeSessionLeaked);
        Assert.Null(GuestThreadExecution.Scheduler);
    }
}
