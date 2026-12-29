// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// The 512-byte memory image of the x87 and SSE registers that fxsave64 writes. Signal frames and Windows CONTEXT
/// records hold the same image.
/// </summary>
public static unsafe class FxState
{
    public const int Bytes = 512;

    /// <summary>The CPU leaves the rest of the image alone.</summary>
    private const int WrittenBytes = 416;
    private const int StatusOffset = 2;
    private const int FullOffset = 4;
    private const int MxcsrOffset = 24;
    private const int MxcsrMaskOffset = 28;
    private const int MxcsrMaskShift = 7;
    private const int X87Offset = 32;
    private const int XmmOffset = 160;

    /// <summary>The MXCSR bits a Zen 2 has: the 16 usual ones and AMD's misaligned exception mask.</summary>
    private const uint MxcsrMask = 0x2FFFF;

    /// <summary>
    /// Writes the image. The addresses of the last x87 instruction and its operand are not kept, so they are 0, which
    /// is also what an AMD CPU stores unless an x87 exception is pending.
    /// </summary>
    public static void Save(GuestState* state, Span<byte> image)
    {
        image[..WrittenBytes].Clear();
        ref var x87 = ref state->X87;
        BinaryPrimitives.WriteUInt16LittleEndian(image, x87.Control);
        BinaryPrimitives.WriteUInt16LittleEndian(image[StatusOffset..], x87.Status);
        image[FullOffset] = (byte)x87.Full;
        BinaryPrimitives.WriteUInt32LittleEndian(image[MxcsrOffset..], state->Mxcsr);
        BinaryPrimitives.WriteUInt32LittleEndian(image[MxcsrMaskOffset..], MxcsrMask);
        for (var n = 0; n < 8; n++)
        {
            var register = RegisterAt(x87.Status, n);
            var slot = image[(X87Offset + (n * 16))..];
            BinaryPrimitives.WriteUInt64LittleEndian(slot, x87.Registers[register * 2]);
            BinaryPrimitives.WriteUInt16LittleEndian(slot[8..], (ushort)x87.Registers[(register * 2) + 1]);
        }

        new ReadOnlySpan<byte>(state->Lower, 256).CopyTo(image[XmmOffset..]);
    }

    /// <summary>Takes the registers from an image. Bits 128-255 of the ymm registers stay.</summary>
    public static void Load(GuestState* state, ReadOnlySpan<byte> image)
    {
        ref var x87 = ref state->X87;
        x87.Control = BinaryPrimitives.ReadUInt16LittleEndian(image);
        x87.Status = BinaryPrimitives.ReadUInt16LittleEndian(image[StatusOffset..]);
        x87.Full = image[FullOffset];
        state->Mxcsr = BinaryPrimitives.ReadUInt32LittleEndian(image[MxcsrOffset..]);
        for (var n = 0; n < 8; n++)
        {
            var register = RegisterAt(x87.Status, n);
            var slot = image[(X87Offset + (n * 16))..];
            x87.Registers[register * 2] = BinaryPrimitives.ReadUInt64LittleEndian(slot);
            x87.Registers[(register * 2) + 1] = BinaryPrimitives.ReadUInt16LittleEndian(slot[8..]);
        }

        image.Slice(XmmOffset, 256).CopyTo(new Span<byte>(state->Lower, 256));
    }

    internal static bool Supports(in Instruction i) => i.Mnemonic is Mnemonic.Fxsave64 or Mnemonic.Fxrstor64 or Mnemonic.Fxsave or Mnemonic.Fxrstor;

    internal static bool TryExecute(in Instruction i, GuestState* state, GuestFaults.Record* thread, out GuestExit failure)
    {
        failure = GuestExit.MemoryFault;
        Span<byte> image = stackalloc byte[Bytes];

        // Without the 64 only the addresses that are always 0 look different.
        if (i.Mnemonic is Mnemonic.Fxsave64 or Mnemonic.Fxsave)
        {
            Save(state, image);
            return ManagedCode.TryWrite(i, state, thread, image[..WrittenBytes]);
        }

        if (!ManagedCode.TryRead(i, state, thread, image))
        {
            return false;
        }

        const int maskedExceptions = 0x3F;
        var mxcsr = BinaryPrimitives.ReadUInt32LittleEndian(image[MxcsrOffset..]);
        if ((image[0] & maskedExceptions) != maskedExceptions || ((mxcsr >> MxcsrMaskShift) & maskedExceptions) != maskedExceptions)
        {
            // As for fldcw and ldmxcsr: nothing here can deliver a floating-point exception.
            failure = GuestExit.Unsupported;
            return false;
        }

        Load(state, image);
        return true;
    }

    /// <summary>The image holds the registers as ST(0) to ST(7).</summary>
    private static int RegisterAt(ushort status, int distanceFromTop) => ((status >> 11) + distanceFromTop) & 7;
}
