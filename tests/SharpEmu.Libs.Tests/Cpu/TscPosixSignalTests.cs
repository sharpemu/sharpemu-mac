// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#if SHARPEMU_CPU_MACOS_X64
using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Loader;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Tests.Loader;
using Xunit;
using Xunit.Abstractions;
using Bridge = SharpEmu.Cpu.DirectExecution.MacOS.X64.PosixFaultBridge;
using Layout = SharpEmu.Cpu.DirectExecution.MacOS.X64.PosixSignalLayout;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// The guest TSC rewrite and its UD2 trap path on macOS, run as real code. A synthetic image goes through the red-zone
/// patcher; the read it can relocate runs the rewritten expansion, the one it cannot becomes UD2 and arrives as a real
/// SIGILL, which a temporary handler hands to the POSIX fault bridge's <c>TryHandleFault</c> with the kernel's own
/// signal frame, so the bridge's register conversion and the shared recovery chain (TryRecoverTscTrap) do the work.
/// Each read must leave RDX:RAX (and RCX for RDTSCP) as the instruction defines and advance at the guest-visible rate:
/// the console rate with the multiplier on (BMI2 in CPUID; under Rosetta 2 run with ROSETTA_ADVERTISE_AVX=1), the host
/// rate with it off, where the patcher must leave every read alone.
/// </summary>
[Collection(GuestRedZonePatcherCollection.Name)]
public sealed unsafe class TscPosixSignalTests : IDisposable
{
    private const int SigIll = 4;
    private const int RipIndex = 16;
    private const ulong RcxMarker = 0xDEAD_BEEF_DEAD_BEEF;
    private const double Tolerance = 0.01;

    private static readonly FieldInfo FaultRecoveryBackend = typeof(DirectExecutionBackend).GetField(
        "_faultRecoveryBackend", BindingFlags.Static | BindingFlags.NonPublic)!;

    private static int _recovered;
    private static int _declined;

    private readonly ITestOutputHelper _output;
    private readonly DirectoryInfo _directory = Directory.CreateTempSubdirectory("sharpemu-tsc-signal-");
    private readonly object? _previousBackend = FaultRecoveryBackend.GetValue(null);
    private DirectExecutionBackend? _backend;

    public TscPosixSignalTests(ITestOutputHelper output)
    {
        _output = output;
        TscTrapRegistry.Clear();
    }

    public void Dispose()
    {
        _backend?.Dispose();
        FaultRecoveryBackend.SetValue(null, _previousBackend);
        TscTrapRegistry.Clear();
        try { _directory.Delete(true); }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    // A read followed by enough straight-line code for a five-byte jump: the patcher relocates it.
    private static byte[] Relocatable(bool rdtscp) => rdtscp
        ? [0x0F, 0x01, 0xF9, 0x49, 0x89, 0xC0, 0x49, 0x89, 0xD0, 0xC3] // rdtscp; mov r8, rax; mov r8, rdx; ret
        : [0x0F, 0x31, 0x49, 0x89, 0xC0, 0x49, 0x89, 0xD0, 0xC3];      // rdtsc;  mov r8, rax; mov r8, rdx; ret

    // rdtsc|rdtscp; ret: too short to relocate, so it becomes UD2 (+NOP).
    private static byte[] Unrelocatable(bool rdtscp) => rdtscp ? [0x0F, 0x01, 0xF9, 0xC3] : [0x0F, 0x31, 0xC3];

    [NativeX64Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void AGuestTscReadRunsAtTheGuestVisibleRateUnderTheSignalBridge(bool rdtscp, bool trapped)
    {
        if (rdtscp && !RdtscRewrite.HostHasRdtscp && !RdtscRewrite.IsRequired)
        {
            return; // the unpatched instruction itself would fault on this host
        }

        var code = trapped ? Unrelocatable(rdtscp) : Relocatable(rdtscp);
        using var image = new GuestRedZoneCacheTests.Image(code);
        var result = image.Patch(_directory.FullName, code);
        _output.WriteLine($"multiplier {RdtscRewrite.Multiplier}, TscFrequency {KernelRuntimeCompatExports.TscFrequency} Hz, " +
            $"rewrites {result.TscRewrites}, trapped {result.TscTrapped}, host RDTSCP {RdtscRewrite.HostHasRdtscp}");
        if (!RdtscRewrite.IsRequired)
        {
            // No BMI2 (or SHARPEMU_GUEST_TSC=0): the guest reads the host counter natively and the reported rate is
            // the host rate, never the console rate with an unscaled counter.
            Assert.Equal(0, result.TscRewrites);
            Assert.Equal(0, result.TscTrapped);
            Assert.Equal(code[1], image.ReadByte(1));
            Assert.Equal(KernelRuntimeCompatExports.HostTscFrequency, KernelRuntimeCompatExports.TscFrequency);
        }
        else
        {
            Assert.Equal(KernelRuntimeCompatExports.GuestTscFrequency, KernelRuntimeCompatExports.TscFrequency);
            Assert.Equal(trapped ? 0 : 1, result.TscRewrites);
            Assert.Equal(trapped ? 1 : 0, result.TscTrapped);
            Assert.Equal(trapped, TscTrapRegistry.IsTrapped(image.Base));
            if (trapped)
            {
                Assert.Equal(0x0F, image.ReadByte(0));
                Assert.Equal(0x0B, image.ReadByte(1));
            }
        }

        ArmBridge();
        // What the backend's fast-path block publish does on each guest thread: the guest CPU number for RDTSCP.
        RdtscRewrite.PublishThreadTscAux(static (key, value) => SharpEmu.Core.Cpu.Native.Platform.DirectExecutionPlatform.Current.SetTlsValue(key, value));
        var caller = BuildCaller(image.Base);
        var output = (ulong*)NativeMemory.AlignedAlloc(8 * 4, 64);
        byte* previous = stackalloc byte[Layout.SigactionSize];
        try
        {
            if (trapped && RdtscRewrite.IsRequired)
            {
                WarmUpWithAFabricatedFrame(image.Base, rdtscp);
            }

            InstallSigillHandler(previous);
            try
            {
                var recoveredBefore = Volatile.Read(ref _recovered);
                var (first, firstFrom, firstTo) = Read(caller, output, rdtscp);
                Thread.Sleep(200);
                var (second, secondFrom, secondTo) = Read(caller, output, rdtscp);
                Assert.Equal(0, Volatile.Read(ref _declined));
                Assert.Equal(trapped && RdtscRewrite.IsRequired ? 2 : 0, Volatile.Read(ref _recovered) - recoveredBefore);
                // Each read happened somewhere between the two Stopwatch readings around its call, and a trapped read
                // spends a signal's round trip there (3.5 ms of it on a CI runner read as a rate 1.7% low when the
                // reading before the call stood for the read). So the rate is known as a range: the ticks over the
                // longest and over the shortest time the two reads can be apart.
                var ticks = (second - first) * (double)Stopwatch.Frequency;
                var slowest = ticks / (secondTo - firstFrom);
                var fastest = ticks / (secondFrom - firstTo);
                _output.WriteLine($"guest read rate {slowest:F0} to {fastest:F0} Hz (TscFrequency {KernelRuntimeCompatExports.TscFrequency} Hz)");
                Assert.True(
                    slowest <= KernelRuntimeCompatExports.TscFrequency * (1 + Tolerance) &&
                    fastest >= KernelRuntimeCompatExports.TscFrequency * (1 - Tolerance),
                    $"The guest read rate, {slowest:F0} to {fastest:F0} Hz, is not within {Tolerance:P0} of {KernelRuntimeCompatExports.TscFrequency} Hz.");
            }
            finally
            {
                Assert.Equal(0, Layout.Sigaction(SigIll, previous, null));
            }

            if (trapped && RdtscRewrite.IsRequired)
            {
                Assert.True(TscTrapRegistry.HitsAt(image.Base) >= 2);
            }
        }
        finally
        {
            NativeMemory.AlignedFree(output);
            HostMemory.Free((void*)caller, 0, HostMemory.MEM_RELEASE);
        }
    }

    // One call of the guest function: RDX:RAX against the scaled host counter around it, RCX as RDTSCP (TSC_AUX,
    // upper half clear) or RDTSC (untouched) leaves it.
    private (ulong Value, long From, long To) Read(nint caller, ulong* output, bool rdtscp)
    {
        var multiplier = RdtscRewrite.Multiplier;
        Assert.True(KernelRuntimeCompatExports.TryReadHostTsc(out var before));
        var from = Stopwatch.GetTimestamp();
        ((delegate* unmanaged<ulong*, void>)caller)(output);
        var to = Stopwatch.GetTimestamp();
        Assert.True(KernelRuntimeCompatExports.TryReadHostTsc(out var after));
        Assert.Equal(0UL, output[0] >> 32);
        Assert.Equal(0UL, output[1] >> 32);
        var value = (output[1] << 32) | output[0];
        Assert.InRange(value, KernelRuntimeCompatExports.ScaleTsc(before, multiplier), KernelRuntimeCompatExports.ScaleTsc(after, multiplier));
        if (rdtscp)
        {
            Assert.NotEqual(RcxMarker, output[2]);
            Assert.Equal(0UL, output[2] >> 32);
            if (RdtscRewrite.IsRequired && RdtscRewrite.AuxSource != RdtscRewrite.TscAuxSource.HostRdtscp)
            {
                // Not Rosetta's constant: the guest CPU number, rewritten (TLS key) or trapped (managed) alike.
                Assert.Equal(RdtscRewrite.AuxSource == RdtscRewrite.TscAuxSource.Zero ? 0UL : RdtscRewrite.GuestTscAux(), output[2]);
            }
        }
        else
        {
            Assert.Equal(RcxMarker, output[2]);
        }

        return (value, from, to);
    }

    private void ArmBridge()
    {
        if (_backend is null)
        {
            var modules = new ModuleManager();
            modules.Freeze();
            _backend = new DirectExecutionBackend(modules, installFaultHandling: false);
        }

        Bridge.UseSharedRecoveryEntriesForTest(
            (nint)(delegate* managed<void*, int>)&DirectExecutionBackend.SharedRawFaultRecovery,
            (nint)(delegate* managed<void*, int>)&DirectExecutionBackend.SharedFaultRecovery);
        FaultRecoveryBackend.SetValue(null, _backend);
    }

    // Runs the handler once on a fabricated Darwin frame at the trapped site before a real signal can enter it: under
    // Rosetta 2 a signal cannot enter x86 code that was never translated (see PosixFaultBridge.WarmUpSignalPath).
    private static void WarmUpWithAFabricatedFrame(ulong site, bool rdtscp)
    {
        byte* user = stackalloc byte[512];
        byte* machine = stackalloc byte[1024];
        new Span<byte>(user, 512).Clear();
        new Span<byte>(machine, 1024).Clear();
        Layout.PrepareWarmUpContext(user, machine, 1024);
        var registers = Layout.GetRegisterBase((nint)user);
        *(ulong*)(registers + Layout.RegisterOffsets[RipIndex]) = site;
        var recovered = Volatile.Read(ref _recovered);
        ((delegate* unmanaged<int, nint, nint, void>)&OnSigill)(SigIll, 0, (nint)user);
        Assert.Equal(recovered + 1, Volatile.Read(ref _recovered));
        Assert.Equal(site + (rdtscp ? 3UL : 2UL), *(ulong*)(registers + Layout.RegisterOffsets[RipIndex]));
        Assert.NotEqual(0UL, *(ulong*)(registers + Layout.RegisterOffsets[0]) | *(ulong*)(registers + Layout.RegisterOffsets[2]));
    }

    private static void InstallSigillHandler(byte* previous)
    {
        byte* action = stackalloc byte[Layout.SigactionSize];
        new Span<byte>(action, Layout.SigactionSize).Clear();
        *(nint*)action = (nint)(delegate* unmanaged<int, nint, nint, void>)&OnSigill;
        *(int*)(action + Layout.SigactionFlagsOffset) = Layout.SaSigInfo | Layout.SaNoDefer;
        Assert.Equal(0, Layout.Sigaction(SigIll, action, previous));
    }

    [UnmanagedCallersOnly]
    private static void OnSigill(int signal, nint siginfo, nint ucontext)
    {
        if (Bridge.TryHandleFault(signal, siginfo, ucontext))
        {
            Interlocked.Increment(ref _recovered);
            return;
        }

        // Step over the UD2 so a declined recovery fails the test instead of faulting forever.
        Interlocked.Increment(ref _declined);
        var registers = Layout.GetRegisterBase(ucontext);
        if (registers != null)
        {
            *(ulong*)(registers + Layout.RegisterOffsets[RipIndex]) += 2;
        }
    }

    // mov r11, rdi; mov rcx, marker; mov r10, target; call r10; mov [r11], rax; mov [r11+8], rdx; mov [r11+16], rcx; ret
    private static nint BuildCaller(ulong target)
    {
        var block = (nint)HostMemory.Alloc(null, 0x1000, HostMemory.MEM_RESERVE | HostMemory.MEM_COMMIT,
            HostMemory.PAGE_EXECUTE_READWRITE);
        Assert.NotEqual(0, block);
        var bytes = new List<byte> { 0x49, 0x89, 0xFB };
        bytes.AddRange([0x48, 0xB9]); bytes.AddRange(BitConverter.GetBytes(RcxMarker));
        bytes.AddRange([0x49, 0xBA]); bytes.AddRange(BitConverter.GetBytes(target));
        bytes.AddRange([0x41, 0xFF, 0xD2]);
        bytes.AddRange([0x49, 0x89, 0x03, 0x49, 0x89, 0x53, 0x08, 0x49, 0x89, 0x4B, 0x10, 0xC3]);
        Marshal.Copy(bytes.ToArray(), 0, block, bytes.Count);
        return block;
    }
}
#endif
