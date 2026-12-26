// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using System.Runtime.InteropServices;

namespace SharpEmu.Cpu.Translation;

/// <summary>Why translated code returned to its caller.</summary>
public enum GuestExit : uint
{
    /// <summary>The code at <see cref="GuestState.Rip"/> has no translation yet.</summary>
    NeedsTranslation,

    /// <summary>
    /// <see cref="GuestState.ExitRequested"/> was set. Execution can resume at Rip. A flag that the code
    /// there overwrites before reading may hold a stale value.
    /// </summary>
    Requested,

    /// <summary>Rip holds an instruction the translator does not implement. It has not run.</summary>
    Unsupported,

    /// <summary>Rip holds a 128-by-64-bit division, which the runner finishes in managed code.</summary>
    WideDivide,

    /// <summary>Rip holds a division that raises #DE.</summary>
    DivideError,

    /// <summary>Rip holds ud0, ud1, ud2 or bytes that do not decode.</summary>
    InvalidOpcode,

    /// <summary>Rip holds int3.</summary>
    Breakpoint,

    /// <summary>Rip holds a syscall instruction. The caller runs it and moves Rip behind it.</summary>
    Syscall,

    /// <summary>Rip holds an instruction that the runner carries out in managed code. Never reported.</summary>
    Managed,

    /// <summary>
    /// Rip holds an instruction whose answer is the console's rather than this Mac's: cpuid, xgetbv, rdtsc,
    /// rdtscp, rdpru, rdpid, rdrand or rdseed. The caller gives it and moves Rip behind it.
    /// </summary>
    System,

    /// <summary>Rip reached one of the runner's stop addresses.</summary>
    StopAddress,

    /// <summary>There is no readable code at Rip. Mapping some and running again is fine.</summary>
    UnmappedCode,

    /// <summary>
    /// The instruction at Rip accessed <see cref="GuestState.FaultAddress"/>, which was not possible, and
    /// <see cref="GuestRunner.FaultResolver"/> did not change that. The general registers are those from before
    /// it, or between two steps of a string instruction, so it can run again. So are the flags, but for those that
    /// the following code sets before it reads them.
    /// </summary>
    MemoryFault,

    /// <summary>
    /// Rip holds the host address of an entry whose translation <see cref="GuestCode.Invalidate"/> dropped. The
    /// runner goes on at the guest address. Never reported.
    /// </summary>
    Stale,

    /// <summary>
    /// The guest has waited in a loop with a pause instruction for longer than <see cref="GuestRunner.LimitSpinning"/>
    /// allows. Rip is behind that instruction. The caller may let the thread sleep before it goes on.
    /// </summary>
    Spinning,
}

/// <summary>In ticks of CNTVCT_EL0. The code reads and writes these by pairs.</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct SpinState
{
    /// <summary>A longer time between two pauses begins a new wait.</summary>
    public ulong Gap;

    /// <summary>A wait that has lasted for this long ends translated code.</summary>
    public ulong Limit;

    /// <summary>When the last pause was, and when the wait it belongs to began.</summary>
    public ulong Last;
    public ulong Since;
}

/// <summary>
/// One guest thread's registers while it is not inside translated code. Translated code reaches this
/// through x28, so the offsets are part of the generated code's contract.
/// </summary>
[StructLayout(LayoutKind.Explicit, Size = 1024)]
public unsafe struct GuestState
{
    internal const int RipOffset = 128;
    internal const int NzcvOffset = 136;
    internal const int ParityOffset = 144;
    internal const int AuxiliaryOffset = 152;
    internal const int FsBaseOffset = 160;
    internal const int GsBaseOffset = 168;
    internal const int ExitOffset = 176;
    internal const int ExitRequestedOffset = 180;
    internal const int DispatchTableOffset = 184;
    internal const int DispatchStubOffset = 192;
    internal const int ExitStubOffset = 200;
    internal const int DivisorOffset = 208;
    internal const int ControlOffset = 216;
    internal const int FpcrOffset = 224;
    internal const int FpsrOffset = 232;
    internal const int HostFpcrOffset = 240;
    internal const int FenceOffset = 248;
    internal const int UpperOffset = 256;
    internal const int LowerOffset = 512;
    internal const int ReturnStackOffset = 768;
    internal const int ReturnMissStubOffset = 776;
    internal const int DirectionOffset = 784;
    internal const int FaultAddressOffset = 792;
    internal const int FaultIsWriteOffset = 800;
    internal const int X87Offset = 808;
    internal const int MovedOffset = 944;
    internal const int SpinOffset = 976;

    /// <summary>The bit of <see cref="ExitRequested"/> for the caller of <see cref="GuestRunner.Run"/>, which clears it.</summary>
    public const uint Leave = 1;

    // The bits that the runner deals with itself.
    internal const uint LeaveRegion = 2;
    internal const uint Capture = 4;

    /// <summary>FPCR.AH and FPCR.NEP: NaNs, min, max and scalar results as on x86.</summary>
    internal const uint AlternateFloat = 0b110;

    /// <summary>rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8-r15: the x86 encoding order.</summary>
    [FieldOffset(0)] public fixed ulong Gpr[16];
    [FieldOffset(RipOffset)] public ulong Rip;
    [FieldOffset(NzcvOffset)] internal ulong Nzcv;
    [FieldOffset(ParityOffset)] internal ulong Parity;
    [FieldOffset(AuxiliaryOffset)] internal ulong Auxiliary;
    [FieldOffset(FsBaseOffset)] public ulong FsBase;
    [FieldOffset(GsBaseOffset)] public ulong GsBase;
    [FieldOffset(ExitOffset)] internal GuestExit Exit;

    /// <summary>
    /// Another thread sets <see cref="Leave"/> to bring the guest thread out of translated code. The caller does not hear of
    /// the other bits:
    /// <see cref="LeaveRegion"/> is the runner's own request to go on in a new translation, and <see cref="Capture"/> that
    /// of <see cref="GuestRunner.TryCapture"/>.
    /// </summary>
    [FieldOffset(ExitRequestedOffset)] public uint ExitRequested;
    [FieldOffset(DispatchTableOffset)] internal ulong DispatchTable;
    [FieldOffset(DispatchStubOffset)] internal ulong DispatchStub;
    [FieldOffset(ExitStubOffset)] internal ulong ExitStub;

    /// <summary>The divisor of a <see cref="GuestExit.WideDivide"/>, read once by the translated code.</summary>
    [FieldOffset(DivisorOffset)] internal ulong Divisor;

    /// <summary>
    /// MXCSR as it was loaded, without the sticky flags that live in <see cref="Fpsr"/>. Two are in both, because what
    /// FPSR collects of them since then is not what x86 does. ARM64 raises IDC for an operand that is flushed to zero,
    /// where x86 raises nothing with DAZ set. For a result that is flushed to zero, x86 raises UE and PE, and ARM64
    /// without the alternate mode only UFC.
    /// </summary>
    [FieldOffset(ControlOffset)] internal uint Control;
    [FieldOffset(FpcrOffset)] internal ulong Fpcr;
    [FieldOffset(FpsrOffset)] internal ulong Fpsr;
    [FieldOffset(HostFpcrOffset)] internal ulong HostFpcr;

    /// <summary>Only ever written, by a store that orders what is before it. The value means nothing.</summary>
    [FieldOffset(FenceOffset)] internal ulong Fence;

    /// <summary>Bits 128-255 of ymm0-ymm15, two words each.</summary>
    [FieldOffset(UpperOffset)] public fixed ulong Upper[32];

    /// <summary>xmm0-xmm15, two words each.</summary>
    [FieldOffset(LowerOffset)] public fixed ulong Lower[32];

    /// <summary>The newest entry of the return stack.</summary>
    [FieldOffset(ReturnStackOffset)] internal ulong ReturnStack;
    [FieldOffset(ReturnMissStubOffset)] internal ulong ReturnMissStub;

    /// <summary>The direction flag: 1 makes string instructions go down. Not part of <see cref="Flags"/>.</summary>
    [FieldOffset(DirectionOffset)] internal ulong Direction;

    /// <summary>For <see cref="GuestExit.MemoryFault"/>: the address, and whether the access was a write.</summary>
    [FieldOffset(FaultAddressOffset)] public ulong FaultAddress;
    [FieldOffset(FaultIsWriteOffset)] public uint FaultIsWrite;

    /// <summary>The x87 registers. Translated code does not touch them.</summary>
    [FieldOffset(X87Offset)] public X87State X87;

    /// <summary><see cref="GuestCode.Moved"/>, for the instructions that managed code carries out.</summary>
    [FieldOffset(MovedOffset)] internal MovedRange Moved;

    /// <summary>What <see cref="RegionTranslator"/>.Spin.cs keeps about the loops this thread waits in.</summary>
    [FieldOffset(SpinOffset)] internal SpinState Spin;

    private const ulong Negative = 1ul << 31;
    private const ulong Zero = 1ul << 30;
    private const ulong Carry = 1ul << 29;
    private const ulong Overflow = 1ul << 28;

    /// <summary>
    /// CF, PF, AF, ZF, SF and OF in their RFLAGS positions. Inside translated code they live in NZCV with
    /// the carry inverted (so x86 compares need no fix-up), in a byte whose parity is PF and in a word
    /// whose bit 4 is AF.
    /// </summary>
    public uint Flags
    {
        readonly get
        {
            var flags = (Nzcv & Carry) == 0 ? 0x001u : 0;
            flags |= (BitOperations.PopCount((byte)Parity) & 1) == 0 ? 0x004u : 0;
            flags |= (uint)Auxiliary & 0x010;
            flags |= (Nzcv & Zero) != 0 ? 0x040u : 0;
            flags |= (Nzcv & Negative) != 0 ? 0x080u : 0;
            flags |= (Nzcv & Overflow) != 0 ? 0x800u : 0;
            return flags;
        }

        set
        {
            Nzcv = ((value & 0x001) == 0 ? Carry : 0) | ((value & 0x040) != 0 ? Zero : 0) |
                   ((value & 0x080) != 0 ? Negative : 0) | ((value & 0x800) != 0 ? Overflow : 0);
            Parity = (value & 0x004) != 0 ? 0ul : 1;
            Auxiliary = value & 0x010;
        }
    }

    /// <summary>
    /// The SSE control and status register. Inside translated code it is FPCR and FPSR; the translation of
    /// ldmxcsr and stmxcsr does the same conversion.
    /// </summary>
    public uint Mxcsr
    {
        readonly get
        {
            var flags = (uint)Fpsr;
            var denormal = flags >> 7 & ~(Control >> 6) & 1;
            var inexact = (flags >> 4 | flags >> 3) & 1;
            return Control | (flags & 1) | (denormal << 1) | ((flags >> 1 & 7) << 2) | (inexact << 5);
        }

        set
        {
            Control = value & 0xFFD2;
            Fpsr = (value & 1) | ((value >> 2 & 3) << 1) | ((value >> 5 & 1) << 4);
            var alternate = Fpcr & AlternateFloat;
            var flushInputs = value >> 6 & 1;
            var flushResults = value >> 15 & 1;
            Fpcr = alternate | ((value >> 13 & 1) << 23) | ((value >> 14 & 1) << 22) |
                   (alternate != 0 ? flushInputs | (flushResults << 24) : (flushInputs | flushResults) << 24);
        }
    }
}
