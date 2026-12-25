// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using SharpEmu.Core.Cpu;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Loader;
using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

// A guest SIGSEGV handler installed with sigaction runs on a fault in guest code that no host
// handler explains, sees the FreeBSD/PS5 siginfo and ucontext, and returning from it resumes the
// context it edited. Each case runs natively in its own worker process, because the installed host
// fault handler has to be the real one. Plain arm64 `dotnet test` returns early: run these with the
// x64 SDK (DOTNET_ROOT=$HOME/.dotnet-x64 $HOME/.dotnet-x64/dotnet test ... --filter GuestSignalDelivery).
public sealed class GuestSignalDeliveryNativeTests
{
    private const ulong FaultAddress = 0x1000;
    private const ulong ResumedRax = 0x5157_4E41_4C5F_4F4BUL;
    private const ulong SeededXmm0 = 0x0123_4567_89AB_CDEFUL;
    private const ulong HandlerXmm0 = 0x0A0B_0C0D_0E0F_1011UL;
    private const ulong HandlerUpperYmm0 = 0x7766_5544_3322_1100UL;
    private const ulong TrackedWriteValue = 0x7472_6163_6B65_6421UL;
    private const int Sigsegv = 11;
    private const int SaSiginfo = 0x40;

    // Results the guest code leaves in its data page (rdi of the faulting function).
    private const int ResultRax = 0;
    private const int ResultSignal = 8;
    private const int ResultCode = 16;
    private const int ResultAddress = 24;
    private const int ResultXmm0 = 32;
    private const int ResultMxcsrAfterResume = 40;
    private const int ResultUcontextMxcsr = 48;
    private const int ResultErrorCode = 56;
    private const int ResultHandlerRsp = 64;
    private const int ResultXstateBv = 72;
    private const int ResultUpperYmm0 = 80;
    private const int SigactionOffset = 0x1000;

    private static bool IsSupportedHost =>
        RuntimeInformation.ProcessArchitecture == Architecture.X64 && OperatingSystem.IsMacOS();

    private static bool IsWorker => string.Equals(
        Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.WorkerEnvironmentVariable), "1", StringComparison.Ordinal);

    // Delivery is a platform capability, not an OS check in shared direct execution: the macOS package declares it
    // (its fault bridge carries the FXSAVE image and upper YMM halves), and the shared engine refuses without it.
    [Fact]
    public void TheMacOSPlatformDeclaresGuestSignalDelivery()
    {
        if (!IsSupportedHost) return;
        Assert.NotEqual(
            SharpEmu.Core.Cpu.Native.Platform.DirectExecutionCapabilities.None,
            SharpEmu.Core.Cpu.Native.Platform.DirectExecutionPlatform.Current.Capabilities &
            SharpEmu.Core.Cpu.Native.Platform.DirectExecutionCapabilities.GuestSignalDelivery);
    }

    [Fact]
    public async Task HandlerFixesTheContextAndTheGuestResumes()
    {
        if (!IsSupportedHost) return;
        const string completed = "[GUEST-SIGNAL] handler ran, edited the context, guest resumed";
        if (!IsWorker)
        {
            await RunWorker(nameof(HandlerFixesTheContextAndTheGuestResumes), completed);
            return;
        }

        using var guest = SyntheticGuest.Start(FaultingFunctionAndHandler(out var handlerOffset));
        guest.InstallSigsegvHandler(guest.Entry + (ulong)handlerOffset, SaSiginfo);

        Assert.True(guest.Call(guest.Entry, guest.Data, FaultAddress, out var returned, out var error), error);

        Assert.Equal(ResumedRax, returned);
        Assert.Equal(ResumedRax, guest.Read(ResultRax));
        Assert.Equal((ulong)Sigsegv, guest.Read(ResultSignal));
        Assert.Equal(1UL, guest.Read(ResultCode) & 0xFFFF_FFFF); // SEGV_MAPERR
        Assert.Equal(FaultAddress, guest.Read(ResultAddress));
        Assert.Equal(4UL, guest.Read(ResultErrorCode)); // user-mode read of a page that is not present
        Assert.Equal(HandlerXmm0, guest.Read(ResultXmm0));
        Assert.Equal(guest.Read(ResultUcontextMxcsr) & 0xFFFF_FFFF, guest.Read(ResultMxcsrAfterResume) & 0xFFFF_FFFF);
        Assert.Equal((ulong)guest.Context.Mxcsr, guest.Read(ResultMxcsrAfterResume) & 0xFFFF_FFFF);
        var handlerRsp = guest.Read(ResultHandlerRsp);
        Assert.Equal(8UL, handlerRsp & 0xF); // a call frame: 16-byte aligned before the return address
        Assert.True(GuestMemoryLayout.IsInStackArea(handlerRsp, 8), $"0x{handlerRsp:X}");
        Assert.Equal(7UL, guest.Read(ResultXstateBv) & 7); // x87, SSE and AVX state present
        Assert.Equal(HandlerUpperYmm0, guest.Read(ResultUpperYmm0));
        Assert.Equal(1, guest.Backend.GuestSignalDeliveryCount);
        Assert.Equal(1, guest.Backend.GuestSignalReturnCount);
        Assert.Equal(0, guest.Backend.RefusedGuestSignalCount);
        guest.Report(completed);
    }

    [Fact]
    public async Task EmulatorOwnedFaultIsNeverDelivered()
    {
        if (!IsSupportedHost) return;
        const string completed = "[GUEST-SIGNAL] tracked write recovered by the host, handler not called";
        if (!IsWorker)
        {
            await RunWorker(nameof(EmulatorOwnedFaultIsNeverDelivered), completed);
            return;
        }

        var code = new List<byte>();
        code.AddRange([0x48, 0xB8]); // mov rax, TrackedWriteValue
        code.AddRange(BitConverter.GetBytes(TrackedWriteValue));
        code.AddRange([0x48, 0x89, 0x47, 0x10]); // mov [rdi+16], rax (a write-tracked page)
        code.Add(0xC3);
        var handlerOffset = code.Count;
        code.AddRange(Handler());
        using var guest = SyntheticGuest.Start(code.ToArray());
        guest.InstallSigsegvHandler(guest.Entry + (ulong)handlerOffset, SaSiginfo);

        var trackingWasEnabled = GuestImageWriteTracker.Enabled;
        GuestImageWriteTracker.Configure(true);
        GuestImageWriteTracker.Track(guest.Data, (ulong)Environment.SystemPageSize, source: "guest-signal-fixture");
        try
        {
            Assert.True(GuestImageWriteTracker.TryGetProtectionState(guest.Data, out var tracked, out var armed));
            Assert.True(tracked && armed);
            Assert.True(guest.Call(guest.Entry, guest.Data, 0, out _, out var error), error);
            Assert.True(GuestImageWriteTracker.ConsumeDirty(guest.Data), "the write did not reach the host's tracking");
        }
        finally
        {
            GuestImageWriteTracker.Untrack(guest.Data);
            GuestImageWriteTracker.Configure(trackingWasEnabled);
        }

        Assert.Equal(TrackedWriteValue, guest.Read(ResultCode));
        Assert.Equal(0UL, guest.Read(ResultSignal));
        Assert.Equal(0, guest.Backend.GuestSignalDeliveryCount);
        guest.Report(completed);
    }

    [Fact]
    public async Task WithoutAHandlerTheFaultStaysFatal()
    {
        if (!IsSupportedHost) return;
        if (!IsWorker)
        {
            var report = Path.GetTempFileName();
            try
            {
                var result = await Gen5NativeReturnSmokeTests.RunIsolatedWorker(
                    typeof(GuestSignalDeliveryNativeTests), nameof(WithoutAHandlerTheFaultStaysFatal), report);
                Assert.True(result.Completed, result.Output);
                // The worker writes "returned" only if the faulting call came back; an unexplained
                // guest fault with no guest handler ends the process with the fault report instead.
                var outcome = File.ReadAllText(report);
                Assert.True(result.ExitCode != 0 && outcome.Length == 0,
                    $"exit={result.ExitCode} outcome='{outcome}'\n{result.Output}");
                Assert.Contains("NATIVE EXCEPTION CAUGHT", result.Output, StringComparison.Ordinal);
                Assert.DoesNotContain("Delivered guest SIGSEGV", result.Output, StringComparison.Ordinal);
            }
            finally
            {
                File.Delete(report);
            }

            return;
        }

        using var guest = SyntheticGuest.Start(FaultingFunctionAndHandler(out _));
        KernelSystemInfoExports.ResetSignalActionsForTests();
        var ok = guest.Call(guest.Entry, guest.Data, FaultAddress, out _, out var error);
        guest.Report($"returned ok={ok} error={error}");
    }

    private static async Task RunWorker(string method, string completed)
    {
        var report = Path.GetTempFileName();
        try
        {
            var result = await Gen5NativeReturnSmokeTests.RunIsolatedWorker(typeof(GuestSignalDeliveryNativeTests), method, report);
            Assert.True(result.Completed, result.Output);
            Assert.True(result.ExitCode == 0, result.Output);
            Assert.True(File.ReadAllText(report) == completed, result.Output);
        }
        finally
        {
            File.Delete(report);
        }
    }

    // f(data = rdi, address = rsi): seeds xmm0 and the upper half of ymm0, loads from the
    // address (3 bytes, faults), then stores what it sees after the handler returned.
    private static byte[] FaultingFunctionAndHandler(out int handlerOffset)
    {
        var code = new List<byte>();
        code.AddRange([0x48, 0xB8]); // mov rax, SeededXmm0
        code.AddRange(BitConverter.GetBytes(SeededXmm0));
        code.AddRange([0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
        code.AddRange([0xC4, 0xE3, 0x7D, 0x38, 0xC0, 0x01]); // vinserti128 ymm0, ymm0, xmm0, 1
        code.AddRange([0x48, 0x8B, 0x06]); // mov rax, [rsi]   <- faults; the handler skips it
        code.AddRange([0x48, 0x89, 0x07]); // mov [rdi], rax
        code.AddRange([0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
        code.AddRange([0x48, 0x89, 0x47, ResultXmm0]); // mov [rdi+32], rax
        code.AddRange([0x0F, 0xAE, 0x5F, ResultMxcsrAfterResume]); // stmxcsr [rdi+40]
        code.AddRange([0xC4, 0xE3, 0x7D, 0x39, 0xC1, 0x01]); // vextracti128 xmm1, ymm0, 1
        code.AddRange([0x66, 0x48, 0x0F, 0x7E, 0xC8]); // movq rax, xmm1
        code.AddRange([0x48, 0x89, 0x47, ResultUpperYmm0]); // mov [rdi+80], rax
        code.AddRange([0x48, 0x8B, 0x07]); // mov rax, [rdi]
        code.Add(0xC3);
        handlerOffset = code.Count;
        code.AddRange(Handler());
        return code.ToArray();
    }

    // handler(signo = rdi, siginfo = rsi, ucontext = rdx). The PS5 ucontext holds the FreeBSD
    // mcontext at +0x40 (rdi +8, rax +56, err +152, rip +160), its FXSAVE image at mcontext +0x100
    // (MXCSR +24, XMM0 +160), XSTATE_BV at fpstate +512 and the upper YMM halves at fpstate +576.
    private static byte[] Handler()
    {
        var code = new List<byte>();
        code.AddRange([0x4C, 0x8B, 0x42, 0x48]); // mov r8, [rdx+0x48]      saved rdi = data page
        code.AddRange([0x49, 0x89, 0x78, ResultSignal]); // mov [r8+8], rdi
        code.AddRange([0x8B, 0x46, 0x08]); // mov eax, [rsi+8]        si_code
        code.AddRange([0x49, 0x89, 0x40, ResultCode]); // mov [r8+16], rax
        code.AddRange([0x48, 0x8B, 0x46, 0x18]); // mov rax, [rsi+24]       si_addr
        code.AddRange([0x49, 0x89, 0x40, ResultAddress]); // mov [r8+24], rax
        code.AddRange([0x8B, 0x82, 0x58, 0x01, 0x00, 0x00]); // mov eax, [rdx+0x158]  fpstate MXCSR
        code.AddRange([0x49, 0x89, 0x40, ResultUcontextMxcsr]); // mov [r8+48], rax
        code.AddRange([0x48, 0x8B, 0x82, 0xD8, 0x00, 0x00, 0x00]); // mov rax, [rdx+0xD8]  mc_err
        code.AddRange([0x49, 0x89, 0x40, ResultErrorCode]); // mov [r8+56], rax
        code.AddRange([0x49, 0x89, 0x60, ResultHandlerRsp]); // mov [r8+64], rsp
        code.AddRange([0x48, 0x8B, 0x82, 0x40, 0x03, 0x00, 0x00]); // mov rax, [rdx+0x340]  XSTATE_BV
        code.AddRange([0x49, 0x89, 0x40, ResultXstateBv]); // mov [r8+72], rax
        code.AddRange([0x48, 0xB8]); // mov rax, ResumedRax
        code.AddRange(BitConverter.GetBytes(ResumedRax));
        code.AddRange([0x48, 0x89, 0x42, 0x78]); // mov [rdx+0x78], rax       mc_rax
        code.AddRange([0x48, 0x83, 0x82, 0xE0, 0x00, 0x00, 0x00, 0x03]); // add qword [rdx+0xE0], 3  mc_rip
        code.AddRange([0x48, 0xB8]); // mov rax, HandlerXmm0
        code.AddRange(BitConverter.GetBytes(HandlerXmm0));
        code.AddRange([0x48, 0x89, 0x82, 0xE0, 0x01, 0x00, 0x00]); // mov [rdx+0x1E0], rax  XMM0 low
        code.AddRange([0x48, 0xB8]); // mov rax, HandlerUpperYmm0
        code.AddRange(BitConverter.GetBytes(HandlerUpperYmm0));
        code.AddRange([0x48, 0x89, 0x82, 0x80, 0x03, 0x00, 0x00]); // mov [rdx+0x380], rax  YMM0 upper low
        code.Add(0xC3);
        return code.ToArray();
    }

    internal sealed class SyntheticGuest : IDisposable
    {
        private readonly PhysicalVirtualMemory _memory;
        private readonly CpuDispatcher _dispatcher;

        private SyntheticGuest(PhysicalVirtualMemory memory, CpuDispatcher dispatcher, DirectExecutionBackend backend,
            ulong entry, ulong data)
        {
            _memory = memory;
            _dispatcher = dispatcher;
            Backend = backend;
            Entry = entry;
            Data = data;
            Context = new CpuContext(new TrackedCpuMemory(memory), Generation.Gen5);
        }

        public DirectExecutionBackend Backend { get; }
        public ulong Entry { get; }
        public ulong Data { get; }
        public CpuContext Context { get; }

        public static SyntheticGuest Start(byte[] functions)
        {
            var memory = new PhysicalVirtualMemory();
            var image = new SelfLoader().Load(Gen5NativeReturnSmokeTests.BuildSyntheticElf(functions), memory);
            var modules = new ModuleManager();
            modules.Freeze();
            var backend = new DirectExecutionBackend(modules);
            var dispatcher = new CpuDispatcher(memory, modules, backend);
            // The entry (xor eax, eax; ret) sets up the native session and installs the fault bridge.
            var result = dispatcher.DispatchEntry(image.EntryPoint, Generation.Gen5, image.ImportStubs, image.RuntimeSymbols,
                "guest-signal-fixture", new CpuExecutionOptions
                {
                    CpuEngine = CpuExecutionEngine.NativeOnly,
                    EnableDisasmDiagnostics = false,
                    StrictDynlibResolution = true,
                    ImportTraceLimit = 0,
                    DebugHook = null,
                });
            Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, result);
            Assert.True(memory.TryAllocateAtOrAbove(0x1_0000_0000, 0x4000, false, 0x4000, out var data));
            return new SyntheticGuest(memory, dispatcher, backend, image.EntryPoint + 3, data);
        }

        public void InstallSigsegvHandler(ulong handler, int flags)
        {
            KernelSystemInfoExports.ResetSignalActionsForTests();
            Span<byte> action = stackalloc byte[28];
            action.Clear();
            BinaryPrimitives.WriteUInt64LittleEndian(action, handler);
            BinaryPrimitives.WriteInt32LittleEndian(action[8..], flags);
            Assert.True(_memory.TryWrite(Data + SigactionOffset, action));
            Context[CpuRegister.Rdi] = Sigsegv;
            Context[CpuRegister.Rsi] = Data + SigactionOffset;
            Context[CpuRegister.Rdx] = 0;
            Assert.Equal(0, KernelSystemInfoExports.PosixSigaction(Context));
            Assert.Equal(handler, KernelSystemInfoExports.GetSignalHandler(Sigsegv));
        }

        public bool Call(ulong function, ulong arg0, ulong arg1, out ulong returned, out string? error) =>
            Backend.TryCallGuestFunction(Context, function, arg0, arg1, 0, 0, 0, "guest-signal-fixture",
                out returned, out error);

        public ulong Read(int offset)
        {
            Span<byte> value = stackalloc byte[8];
            Assert.True(_memory.TryRead(Data + (ulong)offset, value));
            return BinaryPrimitives.ReadUInt64LittleEndian(value);
        }

        public void Report(string outcome) =>
            File.WriteAllText(Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.FaultWorkerReportVariable)!, outcome);

        public void Dispose()
        {
            KernelSystemInfoExports.ResetSignalActionsForTests();
            _dispatcher.Dispose();
            _memory.Dispose();
        }
    }
}
