// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using System.Runtime.InteropServices;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using Xunit;
using SyntheticGuest = SharpEmu.Libs.Tests.Cpu.GuestSignalDeliveryNativeTests.SyntheticGuest;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>
/// Guest code that runs `int 0x41`, natively and with the real fault handler, each case in a worker process of its own.
/// Plain arm64 `dotnet test` returns early: run these with the x64 SDK (docs/macos/testing.md).
/// </summary>
public sealed class GuestBreakNativeTests
{
    private const int Sigsegv = 11;
    private const string Returned = "[GUEST-BREAK] the guest went on";

    private static bool IsSupportedHost =>
        RuntimeInformation.ProcessArchitecture == Architecture.X64 && OperatingSystem.IsMacOS();

    private static bool IsWorker => string.Equals(
        Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.WorkerEnvironmentVariable), "1", StringComparison.Ordinal);

    // f(_, count = rsi): calls an assert helper count times, then returns 0x1234. The helper is push rbp; mov rbp, rsp;
    // int N; pop rbp; ret, so the check is told by its return address, 9 bytes into the function.
    private static byte[] AssertLoop(byte vector) =>
    [
        0x55, 0x48, 0x89, 0xE5,
        0xE8, 0x0B, 0x00, 0x00, 0x00, // L: call helper
        0xFF, 0xCE, 0x75, 0xF7,       // dec esi; jnz L
        0xB8, 0x34, 0x12, 0x00, 0x00,
        0x5D, 0xC3,
        0x55, 0x48, 0x89, 0xE5, 0xCD, vector, 0x5D, 0xC3,
    ];

    [Fact]
    public async Task ABreakIsSkippedAndReportedOnceWithItsCallersAndTheFailedImports()
    {
        if (!IsSupportedHost) return;
        if (!IsWorker)
        {
            var (exitCode, outcome, output) = await RunWorker(nameof(ABreakIsSkippedAndReportedOnceWithItsCallersAndTheFailedImports));
            Assert.True(exitCode == 0 && outcome == Returned, output);
            Assert.Single(Matches(output, "The game stopped itself with int 0x41 at "));
            Assert.Single(Matches(output, " again, 64 times so far."));
            Assert.Empty(Matches(output, "NATIVE EXCEPTION CAUGHT"));
            Assert.Contains(" int=0x41 rsp=", output, StringComparison.Ordinal);
            Assert.Contains("sceSaveDataDeleteTransactionResource = 0x809F001B (x3, managed ", output, StringComparison.Ordinal);
            Assert.Contains("rdi=0x7 rsi=0x8 rdx=0x9 rcx=0xA r8=0xB r9=0xC to 0xABCDEF", output, StringComparison.Ordinal);
            return;
        }

        using var guest = SyntheticGuest.Start(AssertLoop(0x41));
        FailAnImport(guest, times: 3);
        Assert.True(guest.Call(guest.Entry, guest.Data, 100, out var returned, out var error), error);
        Assert.Equal(0x1234UL, returned);
        guest.Report(Returned);
    }

    [Fact]
    public async Task ABreakThatRepeatsWithoutEndEndsTheGameWithAReport()
    {
        if (!IsSupportedHost) return;
        if (!IsWorker)
        {
            var output = await DiesInWorker(nameof(ABreakThatRepeatsWithoutEndEndsTheGameWithAReport));
            Assert.Single(Matches(output, "[LOADER][FATAL] The game ran int 0x41 at "));
            Assert.Contains($" {GuestBreakSites.MaxTrapsPerWindow} times, ", output, StringComparison.Ordinal);
            Assert.Contains("Type: Software interrupt (int 0x41)", output, StringComparison.Ordinal);
            Assert.DoesNotContain("called an unmapped import", output, StringComparison.Ordinal);
            return;
        }

        CallInWorker(0x41, int.MaxValue);
    }

    [Fact]
    public async Task WithoutALimitTheGameGoesOn()
    {
        if (!IsSupportedHost) return;
        if (!IsWorker)
        {
            var (exitCode, outcome, output) = await RunWorker(nameof(WithoutALimitTheGameGoesOn));
            Assert.True(exitCode == 0 && outcome == $"{Returned}: ", output);
            Assert.Single(Matches(output, " again, 4096 times so far."));
            return;
        }

        Environment.SetEnvironmentVariable("SHARPEMU_IGNORE_INT41", "always");
        CallInWorker(0x41, GuestBreakSites.MaxTrapsPerWindow + 100);
    }

    [Fact]
    public async Task WithTheSkipOffTheFirstBreakEndsTheGame()
    {
        if (!IsSupportedHost) return;
        if (!IsWorker)
        {
            var output = await DiesInWorker(nameof(WithTheSkipOffTheFirstBreakEndsTheGame));
            Assert.Contains("Type: Software interrupt (int 0x41)", output, StringComparison.Ordinal);
            Assert.DoesNotContain("The game stopped itself with", output, StringComparison.Ordinal);
            return;
        }

        Environment.SetEnvironmentVariable("SHARPEMU_IGNORE_INT41", "0");
        CallInWorker(0x41, 1);
    }

    // `int 0x42` used to look like a jump to address 0, and a PS5 raises SIGBUS for it, not the SIGSEGV this handler takes.
    [Fact]
    public async Task AnotherSoftwareInterruptIsNamedAndNotDeliveredAsASegfault()
    {
        if (!IsSupportedHost) return;
        if (!IsWorker)
        {
            var output = await DiesInWorker(nameof(AnotherSoftwareInterruptIsNamedAndNotDeliveredAsASegfault));
            Assert.Contains("Type: Software interrupt (int 0x42)", output, StringComparison.Ordinal);
            Assert.DoesNotContain("Delivered guest SIGSEGV", output, StringComparison.Ordinal);
            return;
        }

        CallInWorker(0x42, 1, withSigsegvHandler: true);
    }

    private static void CallInWorker(byte vector, int count, bool withSigsegvHandler = false)
    {
        var code = AssertLoop(vector);
        // The handler is a plain return: a delivered signal would run the same instruction again, for ever.
        using var guest = SyntheticGuest.Start([.. code, 0xC3]);
        if (withSigsegvHandler)
        {
            guest.InstallSigsegvHandler(guest.Entry + (ulong)code.Length, 0x40);
            Assert.NotEqual(0UL, KernelSystemInfoExports.GetSignalHandler(Sigsegv));
        }

        _ = guest.Call(guest.Entry, guest.Data, (ulong)count, out _, out var error);
        guest.Report($"{Returned}: {error}");
    }

    // The import path itself, with an argument pack as the import stub builds it.
    private static void FailAnImport(SyntheticGuest guest, int times)
    {
        const BindingFlags instances = BindingFlags.Instance | BindingFlags.NonPublic;
        const BindingFlags statics = BindingFlags.Static | BindingFlags.NonPublic;
        const string nid = "lJUQuaKqoKY";
        var type = typeof(DirectExecutionBackend);
        var export = new ExportedFunction("libSceSaveData", nid, "sceSaveDataDeleteTransactionResource", Generation.Gen5, _ => unchecked((int)0x809F001B));
        var entryType = type.GetNestedType("ImportStubEntry", BindingFlags.NonPublic)!;
        var entries = Array.CreateInstance(entryType, 1);
        entries.SetValue(entryType.GetConstructors().Single().Invoke([0x200000UL, nid, export, false, false, false, false, 0UL]), 0);
        var entriesField = type.GetField("_importEntries", instances)!;
        var savedEntries = entriesField.GetValue(guest.Backend);
        var backendField = type.GetField("_activeExecutionBackend", statics)!;
        var contextField = type.GetField("_activeCpuContext", statics)!;
        var (savedBackend, savedContext) = (backendField.GetValue(null), contextField.GetValue(null));
        var allocation = Marshal.AllocHGlobal(512);
        try
        {
            var pack = allocation + 192;
            entriesField.SetValue(guest.Backend, entries);
            backendField.SetValue(null, guest.Backend);
            contextField.SetValue(null, guest.Context);
            for (var call = 0; call < times; call++)
            {
                Marshal.Copy(new byte[512], 0, allocation, 512);
                for (var argument = 0; argument < 6; argument++)
                {
                    Marshal.WriteInt64(pack, argument * 8, 7 + argument);
                }

                Marshal.WriteInt64(pack, 96, 0xABCDEF);
                type.GetMethod("DispatchImportCore", instances)!.Invoke(guest.Backend, [0, pack]);
            }
        }
        finally
        {
            entriesField.SetValue(guest.Backend, savedEntries);
            backendField.SetValue(null, savedBackend);
            contextField.SetValue(null, savedContext);
            Marshal.FreeHGlobal(allocation);
        }
    }

    private static string[] Matches(string output, string text) =>
        output.Split('\n').Where(line => line.Contains(text, StringComparison.Ordinal)).ToArray();

    private static async Task<string> DiesInWorker(string method)
    {
        var (exitCode, outcome, output) = await RunWorker(method);
        Assert.True(exitCode != 0 && outcome.Length == 0, $"exit={exitCode} outcome='{outcome}'\n{output}");
        Assert.Contains("NATIVE EXCEPTION CAUGHT", output, StringComparison.Ordinal);
        return output;
    }

    private static async Task<(int ExitCode, string Outcome, string Output)> RunWorker(string method)
    {
        var report = Path.GetTempFileName();
        try
        {
            var result = await Gen5NativeReturnSmokeTests.RunIsolatedWorker(typeof(GuestBreakNativeTests), method, report);
            Assert.True(result.Completed, result.Output);
            return (result.ExitCode, File.ReadAllText(report), result.Output);
        }
        finally
        {
            File.Delete(report);
        }
    }
}
