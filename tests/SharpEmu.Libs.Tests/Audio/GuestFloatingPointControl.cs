// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.Libs.Tests.Audio;

/// <summary>
/// Puts the calling thread under the floating-point control an HLE export runs with, until disposed. Guest code runs
/// with the console's MXCSR (0x9FC0: flush-to-zero and denormals-are-zero, every exception masked) and the import
/// path does not load the host's before it calls managed code, so an export's arithmetic sees no subnormals. On
/// arm64 the equivalent is FPCR.FZ, which flushes subnormal inputs and results alike.
/// </summary>
internal sealed class GuestFloatingPointControl : IDisposable
{
    private const uint GuestMxcsr = 0x9FC0;
    private const uint MxcsrRoundDown = 0x2000;
    private const ulong FpcrFlushToZero = 1UL << 24;
    private const ulong FpcrRoundingMask = 3UL << 22;
    private const ulong FpcrRoundDown = 2UL << 22;

    // fenv_t is 16 bytes on both macOS architectures: x86-64 holds the x87 control and status words, then MXCSR at
    // +4; arm64 holds FPSR, then FPCR at +8.
    private const int EnvironmentSize = 16;
    private const int MxcsrOffset = 4;
    private const int FpcrOffset = 8;

    private readonly byte[] _saved = new byte[EnvironmentSize];

    private GuestFloatingPointControl(bool roundDown)
    {
        Assert.Equal(0, fegetenv(_saved));
        Assert.False(SubnormalsReadAsZero(), "An earlier test left this thread under the guest's control.");
        var guest = (byte[])_saved.Clone();
        if (RuntimeInformation.ProcessArchitecture == Architecture.X64)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(
                guest.AsSpan(MxcsrOffset), GuestMxcsr | (roundDown ? MxcsrRoundDown : 0));
        }
        else
        {
            var fpcr = BinaryPrimitives.ReadUInt64LittleEndian(guest.AsSpan(FpcrOffset)) & ~FpcrRoundingMask;
            BinaryPrimitives.WriteUInt64LittleEndian(
                guest.AsSpan(FpcrOffset), fpcr | FpcrFlushToZero | (roundDown ? FpcrRoundDown : 0));
        }

        Assert.Equal(0, fesetenv(guest));
    }

    /// <summary>Whether this host can switch the control (macOS on x86-64 or arm64).</summary>
    public static bool IsSupported =>
        OperatingSystem.IsMacOS() &&
        RuntimeInformation.ProcessArchitecture is Architecture.X64 or Architecture.Arm64;

    /// <summary>Enters the guest's control on this thread; dispose on the same thread to leave it.</summary>
    public static GuestFloatingPointControl Enter(bool roundDown = false) => new(roundDown);

    /// <summary>
    /// True when a subnormal operand reads as zero, the effect the tests rely on. The bits go through an opaque integer:
    /// the JIT runs on the calling thread, and a subnormal constant it folds under the guest's control becomes zero for good.
    /// </summary>
    public static bool SubnormalsReadAsZero() =>
        BitConverter.UInt32BitsToSingle(Opaque(0x0000_2000)) * BitConverter.UInt32BitsToSingle(Opaque(0x7780_0000)) == 0f;

    public void Dispose() => Assert.Equal(0, fesetenv(_saved));

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static uint Opaque(uint value) => value;

    [DllImport("libSystem.dylib")]
    private static extern int fegetenv(byte[] environment);

    [DllImport("libSystem.dylib")]
    private static extern int fesetenv(byte[] environment);
}
