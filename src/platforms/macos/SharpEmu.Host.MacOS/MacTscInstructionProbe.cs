// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Host;

namespace SharpEmu.Host.MacOS;

/// <summary>
/// Establishes what the guest TSC rewrite may emit on this Mac. Under Rosetta 2 CPUID reports BMI2 only when the
/// process starts with ROSETTA_ADVERTISE_AVX=1, yet MULX and RORX execute either way; so the probe runs the rewrite's
/// own scaling sequence once, behind a temporary SIGILL handler that turns a fault into a "no", and checks the result.
/// Rosetta's RDTSCP reports a constant TSC_AUX (0xAAAAAAAB), not a CPU number. On an Intel Mac nothing is probed and
/// CPUID stays authoritative. What the guest sees in CPUID is not touched.
/// </summary>
internal static unsafe class MacTscInstructionProbe
{
    private const int PageSize = 4096;
    private const int HandlerOffset = 0x80;
    private const int SigIll = 4;
    private const int SaSigInfo = 0x40;
    private const int SigactionSize = 16;
    private const int SigactionFlagsOffset = 12;
    private const int UcontextMcontextOffset = 48;
    private const int McontextRipOffset = 144;
    private const uint CounterLow = 0x89AB_CDEF;
    private const uint CounterHigh = 0x0123_4567;
    private const ulong Multiplier = 6_846_154_924; // 1,594,023,850 Hz from a 1 GHz counter, 32.32 fixed point

    private static readonly Lazy<HostTscInstructionFacts> LazyFacts = new(Probe);

    internal static HostTscInstructionFacts Facts => LazyFacts.Value;

    /// <summary>
    /// The scaling half of the guest TSC expansion, as RdtscRewrite.EmitExpansion encodes it after the read:
    /// rorx rdx, rdx, 32; lea rax, [rax + rdx]; mov rdx, multiplier; mulx rdx, rax, rax; rorx rax, rax, 32;
    /// mov eax, eax; mov edx, edx.
    /// </summary>
    internal static byte[] ScalingSequence(ulong multiplier) =>
    [
        0xC4, 0xE3, 0xFB, 0xF0, 0xD2, 0x20,
        0x48, 0x8D, 0x04, 0x10,
        0x48, 0xBA, .. BitConverter.GetBytes(multiplier),
        0xC4, 0xE2, 0xFB, 0xF6, 0xD0,
        0xC4, 0xE3, 0xFB, 0xF0, 0xC0, 0x20,
        0x89, 0xC0,
        0x89, 0xD2,
    ];

    internal static bool IsTranslated()
    {
        int value = 0;
        var size = (nuint)sizeof(int);
        return SysctlByName("sysctl.proc_translated", &value, &size, null, 0) == 0 && value == 1;
    }

    private static HostTscInstructionFacts Probe()
    {
        if (!IsTranslated())
        {
            return new HostTscInstructionFacts(false, true, "native x86-64, CPUID is authoritative");
        }

        var (executed, detail) = RunScalingSequence();
        return new HostTscInstructionFacts(executed, false,
            (executed ? "MULX/RORX executed under Rosetta 2 and matched (probe)" : "MULX/RORX probe failed under Rosetta 2: " + detail) +
            "; Rosetta 2's TSC_AUX is a constant, not a CPU number");
    }

    /// <summary>Runs the scaling sequence on a known counter. Returns whether it ran and gave the expected value.</summary>
    internal static (bool Executed, string Detail) RunScalingSequence()
    {
        var page = (byte*)Mmap(null, PageSize, 7 /* PROT_READ | PROT_WRITE | PROT_EXEC */, 0x1002 /* MAP_PRIVATE | MAP_ANON */, -1, 0);
        if (page == (byte*)-1 || page == null)
        {
            return (false, "no executable page");
        }

        try
        {
            List<byte> code =
            [
                0xB8, .. BitConverter.GetBytes(CounterLow),  // mov eax, low
                0xBA, .. BitConverter.GetBytes(CounterHigh), // mov edx, high
            ];
            code.AddRange(ScalingSequence(Multiplier));
            code.AddRange([0x89, 0x07, 0x89, 0x57, 0x04, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]); // store eax, edx; mov eax, 1; ret
            var recovery = (ulong)(page + code.Count);
            code.AddRange([0x31, 0xC0, 0xC3]); // recovery: xor eax, eax; ret
            List<byte> handler =
            [
                0x48, 0x8B, 0x42, (byte)UcontextMcontextOffset,                  // mov rax, [rdx + uc_mcontext]
                0x48, 0xB9, .. BitConverter.GetBytes(recovery),             // mov rcx, recovery
                0x48, 0x89, 0x88, .. BitConverter.GetBytes(McontextRipOffset), // mov [rax + __rip], rcx
                0xC3,
            ];
            Marshal.Copy(code.ToArray(), 0, (nint)page, code.Count);
            Marshal.Copy(handler.ToArray(), 0, (nint)(page + HandlerOffset), handler.Count);
            var onSigill = (delegate* unmanaged<int, nint, nint, void>)(page + HandlerOffset);

            // Run the handler once on a fabricated frame: under Rosetta 2 a signal cannot enter x86 code that was
            // never translated.
            var machine = stackalloc byte[256];
            var user = stackalloc byte[64];
            *(byte**)(user + UcontextMcontextOffset) = machine;
            onSigill(SigIll, 0, (nint)user);
            if (*(ulong*)(machine + McontextRipOffset) != recovery)
            {
                return (false, "handler warm-up failed");
            }

            var action = stackalloc byte[SigactionSize];
            var previous = stackalloc byte[SigactionSize];
            new Span<byte>(action, SigactionSize).Clear();
            *(nint*)action = (nint)onSigill;
            *(int*)(action + SigactionFlagsOffset) = SaSigInfo;
            if (Sigaction(SigIll, action, previous) != 0)
            {
                return (false, "sigaction failed");
            }

            uint* output = stackalloc uint[2];
            int ran;
            try
            {
                ran = ((delegate* unmanaged<uint*, int>)page)(output);
            }
            finally
            {
                _ = Sigaction(SigIll, previous, null);
            }

            if (ran == 0)
            {
                return (false, "SIGILL");
            }

            var product = (UInt128)(((ulong)CounterHigh << 32) | CounterLow) * Multiplier;
            var expectedLow = (uint)(product >> 32);
            var expectedHigh = (uint)(product >> 64);
            return output[0] == expectedLow && output[1] == expectedHigh
                ? (true, "matched")
                : (false, $"wrong result 0x{output[1]:X8}{output[0]:X8}, expected 0x{expectedHigh:X8}{expectedLow:X8}");
        }
        finally
        {
            _ = Munmap(page, PageSize);
        }
    }

    [DllImport("libc", EntryPoint = "sysctlbyname")]
    private static extern int SysctlByName(string name, void* oldValue, nuint* oldLength, void* newValue, nuint newLength);

    [DllImport("libc", EntryPoint = "mmap")]
    private static extern void* Mmap(void* address, nuint length, int protection, int flags, int fd, nint offset);

    [DllImport("libc", EntryPoint = "munmap")]
    private static extern int Munmap(void* address, nuint length);

    [DllImport("libc", EntryPoint = "sigaction")]
    private static extern int Sigaction(int signal, void* action, void* previous);
}
