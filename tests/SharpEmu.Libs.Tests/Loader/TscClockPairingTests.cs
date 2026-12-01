// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using SharpEmu.Core.Loader;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Libs.Tests.Loader;

/// <summary>
/// Two TSC clocks live side by side once the guest TSC can run at the console rate: the guest-visible counter
/// (sceKernelReadTsc, rewritten and trapped RDTSC/RDTSCP) at <see cref="KernelRuntimeCompatExports.TscFrequency"/>,
/// and the raw host counter (the spin-nap probes' own rdtsc, which nothing rewrites) at
/// <see cref="KernelRuntimeCompatExports.HostTscFrequency"/>. Each value must be converted with its own clock's rate.
/// The measured tests check that against the wall clock, so they hold with the multiplier on (run the suite with
/// ROSETTA_ADVERTISE_AVX=1 under Rosetta 2) and off.
/// </summary>
public sealed unsafe class TscClockPairingTests(ITestOutputHelper output)
{
    private const double Tolerance = 0.01;

    [Fact]
    public void TheSpinNapProbesConvertWithTheHostCounterRate()
    {
        Assert.Equal(KernelRuntimeCompatExports.HostTscFrequency, SpinNapRuntime.ProbeCounterFrequency);
        Assert.Equal(
            KernelRuntimeCompatExports.SelectGuestVisibleTscFrequency(
                KernelRuntimeCompatExports.HostTscFrequency, KernelRuntimeCompatExports.GuestTscMultiplier),
            KernelRuntimeCompatExports.TscFrequency);
    }

    // Before the console-rate TSC the probes were built with TscFrequency, which was the host rate. With the
    // multiplier on, TscFrequency becomes the console rate while the probe still counts host ticks, so a threshold
    // built from it would be off by guest/host (1.59x at Rosetta's 1 GHz, 66x at a 24 MHz counter).
    [Theory]
    [InlineData(1_000_000_000UL)]
    [InlineData(24_000_000UL)]
    [InlineData(3_000_000_000UL)]
    public void ANapThresholdKeepsItsLengthInTimeWhenTheGuestRateChanges(ulong hostFrequency)
    {
        const uint idleMicroseconds = 500;
        var beforeMerge = SpinNapRuntime.TicksFor(
            idleMicroseconds, KernelRuntimeCompatExports.SelectGuestVisibleTscFrequency(hostFrequency, 0));
        var multiplier = KernelRuntimeCompatExports.SelectGuestTscMultiplier(
            null, hostHasBmi2: true, hostFrequency, KernelRuntimeCompatExports.GuestTscFrequency);
        Assert.NotEqual(0UL, multiplier);
        Assert.Equal(KernelRuntimeCompatExports.GuestTscFrequency,
            KernelRuntimeCompatExports.SelectGuestVisibleTscFrequency(hostFrequency, multiplier));

        // The probe's ticks are host ticks: the guest-visible counter gets there only through the multiplier.
        var probeTicks = SpinNapRuntime.TicksFor(idleMicroseconds, hostFrequency);
        Assert.Equal(beforeMerge, probeTicks);
        Assert.InRange((double)probeTicks / hostFrequency * 1e6, idleMicroseconds * 0.999, idleMicroseconds * 1.001);
        var guestTicksOfTheSameWait = KernelRuntimeCompatExports.ScaleTsc((ulong)probeTicks, multiplier);
        Assert.InRange((double)guestTicksOfTheSameWait / KernelRuntimeCompatExports.GuestTscFrequency * 1e6,
            idleMicroseconds * 0.999, idleMicroseconds * 1.001);
    }

    [NativeX64Fact]
    public void TheRawHostCounterTicksAtTheProbeRate()
    {
        Assert.True(KernelRuntimeCompatExports.HostTscIsRdtsc);
        var rate = Measure(static () => KernelRuntimeCompatExports.TryReadHostTsc(out var counter) ? counter : 0);
        output.WriteLine($"raw host counter: measured {rate:F0} Hz, HostTscFrequency {KernelRuntimeCompatExports.HostTscFrequency} Hz");
        AssertRate(SpinNapRuntime.ProbeCounterFrequency, rate);

        // The nap threshold the loader builds, measured on the counter the probe reads.
        var thresholdTicks = SpinNapRuntime.TicksFor(SpinNapRuntime.DefaultIdleMicroseconds, SpinNapRuntime.ProbeCounterFrequency);
        Assert.InRange(thresholdTicks / rate * 1e6,
            SpinNapRuntime.DefaultIdleMicroseconds * (1 - Tolerance), SpinNapRuntime.DefaultIdleMicroseconds * (1 + Tolerance));
    }

    [NativeX64Fact]
    public void TheGuestVisibleCounterTicksAtTheReportedRate()
    {
        var rate = Measure(KernelRuntimeCompatExports.ReadTscCounter);
        output.WriteLine($"guest-visible counter: measured {rate:F0} Hz, TscFrequency {KernelRuntimeCompatExports.TscFrequency} Hz, multiplier {KernelRuntimeCompatExports.GuestTscMultiplier}");
        AssertRate(KernelRuntimeCompatExports.TscFrequency, rate);
    }

    /// <summary>
    /// What the guest TSC rewrite depends on, on this host: RDTSCP (CPUID 8000_0001h EDX[27]) and that it executes,
    /// BMI2 (CPUID 7 EBX[8]; RORX and MULX in the expansion) and the counter rate. Measured on an M4 under Rosetta 2:
    /// RDTSCP reported and executes with TSC_AUX 0xAAAAAAAB, BMI2 not reported unless ROSETTA_ADVERTISE_AVX=1 is set at
    /// process start (the instructions execute either way), RDTSC at about 1 GHz, no machdep.tsc.frequency.
    /// </summary>
    [NativeX64Fact]
    public void TheHostCounterFactsTheRewriteDependsOn()
    {
        var translated = IsTranslated();
        output.WriteLine($"translated (Rosetta 2): {translated}");
        output.WriteLine($"CPUID RDTSCP: {RdtscRewrite.HostHasRdtscp}; CPUID BMI2: {Bmi2.X64.IsSupported}; AVX2: {Avx2.IsSupported}");
        output.WriteLine($"rewrite instructions: {KernelRuntimeCompatExports.HostExecutesTscScaling} (BMI2: {KernelRuntimeCompatExports.TscScalingEvidence}); " +
            $"host TSC_AUX is a CPU number: {KernelRuntimeCompatExports.HostTscAuxIsCpuNumber}; RDTSCP TSC_AUX source: {RdtscRewrite.AuxSource}");
        if (translated)
        {
            // Rosetta 2 runs MULX/RORX whether or not it reports BMI2, so the guest TSC is on by default.
            Assert.True(KernelRuntimeCompatExports.HostExecutesTscScaling);
            Assert.False(KernelRuntimeCompatExports.HostTscAuxIsCpuNumber);
        }

        if (RdtscRewrite.HostHasRdtscp)
        {
            var (counter, aux, before, after) = ExecuteRdtscp();
            output.WriteLine($"RDTSCP executed: counter {counter}, TSC_AUX 0x{aux:X8}");
            Assert.InRange(counter, before, after);
        }

        var multiplierExpected = KernelRuntimeCompatExports.HostExecutesTscScaling && KernelRuntimeCompatExports.HostTscIsRdtsc &&
            !string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_GUEST_TSC"), "0", StringComparison.Ordinal);
        Assert.Equal(multiplierExpected, KernelRuntimeCompatExports.GuestTscMultiplier != 0);
        Assert.Equal(multiplierExpected, RdtscRewrite.IsRequired);
        Assert.Equal(multiplierExpected ? KernelRuntimeCompatExports.GuestTscFrequency : KernelRuntimeCompatExports.HostTscFrequency,
            KernelRuntimeCompatExports.TscFrequency);

        var rate = Measure(static () => KernelRuntimeCompatExports.TryReadHostTsc(out var counter) ? counter : 0);
        output.WriteLine($"RDTSC rate: {rate:F0} Hz against Stopwatch ({Stopwatch.Frequency} Hz); HostTscFrequency {KernelRuntimeCompatExports.HostTscFrequency} Hz");
        AssertRate(KernelRuntimeCompatExports.HostTscFrequency, rate);
    }

#if SHARPEMU_HOST_MACOS
    // The macOS probe runs exactly the bytes the rewrite emits after its read, and under Rosetta 2 they execute.
    [NativeX64Fact]
    public void TheMacOsProbeRunsTheRewritesOwnScalingSequence()
    {
        if (!OperatingSystem.IsMacOS()) return;
        const ulong multiplier = 6_846_154_924;
        var assembler = new Iced.Intel.Assembler(64);
        RdtscRewrite.EmitExpansion(assembler, Iced.Intel.Instruction.Create(Iced.Intel.Code.Rdtsc), multiplier);
        var writer = new ByteWriter();
        assembler.Assemble(writer, 0);
        Assert.Equal([0x0F, 0x31, .. SharpEmu.Host.MacOS.MacTscInstructionProbe.ScalingSequence(multiplier)], writer.Bytes);
        var (executed, detail) = SharpEmu.Host.MacOS.MacTscInstructionProbe.RunScalingSequence();
        output.WriteLine($"probe: executed {executed} ({detail}); translated {SharpEmu.Host.MacOS.MacTscInstructionProbe.IsTranslated()}");
        if (SharpEmu.Host.MacOS.MacTscInstructionProbe.IsTranslated())
        {
            Assert.True(executed, detail);
        }
    }

    private sealed class ByteWriter : Iced.Intel.CodeWriter
    {
        public List<byte> Bytes { get; } = new();

        public override void WriteByte(byte value) => Bytes.Add(value);
    }
#endif

    private static void AssertRate(ulong expected, double measured) =>
        Assert.InRange(measured, expected * (1 - Tolerance), expected * (1 + Tolerance));

    // Counter ticks per second over about 200 ms of Stopwatch time (mach_absolute_time on macOS).
    private static double Measure(Func<ulong> read)
    {
        var (startCounter, start) = Sample(read);
        Thread.Sleep(200);
        var (endCounter, end) = Sample(read);
        Assert.NotEqual(0UL, startCounter);
        Assert.True(endCounter > startCounter);
        return (endCounter - startCounter) * (double)Stopwatch.Frequency / (end - start);
    }

    // A counter value and the Stopwatch time it was read at: of a few reads, the one with the least Stopwatch time
    // around it, at the middle of that time. One read followed by one Stopwatch reading puts whatever delays the
    // thread between the two into the rate (2 ms of 200 is the whole tolerance).
    private static (ulong Counter, double At) Sample(Func<ulong> read)
    {
        ulong best = 0;
        long bestFrom = 0, bestTo = long.MaxValue;
        for (var attempt = 0; attempt < 16; attempt++)
        {
            var from = Stopwatch.GetTimestamp();
            var counter = read();
            var to = Stopwatch.GetTimestamp();
            if (to - from < bestTo - bestFrom)
            {
                (best, bestFrom, bestTo) = (counter, from, to);
            }
        }

        return (best, (bestFrom + bestTo) / 2.0);
    }

    // rdtscp; mov [rdi|rcx], ecx; shl rdx, 32; or rax, rdx; ret
    private static (ulong Counter, uint Aux, ulong Before, ulong After) ExecuteRdtscp()
    {
        var page = (byte*)HostMemory.Alloc(null, 0x1000, HostMemory.MEM_RESERVE | HostMemory.MEM_COMMIT, HostMemory.PAGE_EXECUTE_READWRITE);
        Assert.True(page != null);
        try
        {
            byte[] code =
            [
                0x49, 0x89, OperatingSystem.IsWindows() ? (byte)0xC8 : (byte)0xF8, // mov r8, rcx|rdi
                0x0F, 0x01, 0xF9,                                                  // rdtscp
                0x41, 0x89, 0x08,                                                  // mov [r8], ecx
                0x48, 0xC1, 0xE2, 0x20,                                            // shl rdx, 32
                0x48, 0x09, 0xD0,                                                  // or rax, rdx
                0xC3,
            ];
            Marshal.Copy(code, 0, (nint)page, code.Length);
            uint aux = 0xFFFF_FFFF;
            Assert.True(KernelRuntimeCompatExports.TryReadHostTsc(out var before));
            var counter = ((delegate* unmanaged<uint*, ulong>)page)(&aux);
            Assert.True(KernelRuntimeCompatExports.TryReadHostTsc(out var after));
            return (counter, aux, before, after);
        }
        finally
        {
            HostMemory.Free(page, 0, HostMemory.MEM_RELEASE);
        }
    }

    private static bool IsTranslated()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return false;
        }

        int value = 0;
        var size = (nuint)sizeof(int);
        return SysctlByName("sysctl.proc_translated", &value, &size, null, 0) == 0 && value == 1;
    }

    [DllImport("libc", EntryPoint = "sysctlbyname")]
    private static extern int SysctlByName(string name, void* oldValue, nuint* oldLength, void* newValue, nuint newLength);
}
