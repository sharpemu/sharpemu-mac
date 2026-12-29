// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// The instructions that end translated code and run here, one after the other: too long for a translation and too
/// rare for that to matter.
/// </summary>
internal static unsafe class ManagedCode
{
    public static bool Supports(in Instruction i) => X87Unit.Supports(i) || TextCompare.Supports(i) || FxState.Supports(i);

    /// <summary>
    /// Runs one instruction without moving Rip. False means that it has not happened, for the reason in
    /// <paramref name="failure"/>: the registers are then those from before it.
    /// </summary>
    public static bool TryExecute(in Instruction i, GuestState* state, GuestFaults.Record* thread, out GuestExit failure) =>
        X87Unit.Supports(i) ? X87Unit.TryExecute(i, state, thread, out failure) :
        TextCompare.Supports(i) ? TextCompare.TryExecute(i, state, thread, out failure) :
        FxState.TryExecute(i, state, thread, out failure);

    /// <summary>Reads the memory operand. False means that this faulted, and the state says where.</summary>
    public static bool TryRead(in Instruction i, GuestState* state, GuestFaults.Record* thread, Span<byte> bytes)
    {
        fixed (byte* to = bytes)
        {
            return Copy(state, thread, to, (void*)AddressOf(i, state), bytes.Length);
        }
    }

    /// <summary>Writes the memory operand. False means that this faulted, and the state says where.</summary>
    public static bool TryWrite(in Instruction i, GuestState* state, GuestFaults.Record* thread, ReadOnlySpan<byte> bytes)
    {
        fixed (byte* from = bytes)
        {
            return Copy(state, thread, (void*)AddressOf(i, state), from, bytes.Length);
        }
    }

    /// <summary>Copies to or from guest memory. False means that this faulted, and the state says where.</summary>
    public static bool Copy(GuestState* state, GuestFaults.Record* thread, void* to, void* from, int bytes)
    {
        if (GuestFaults.TryCopy(thread, to, from, bytes, out var fault))
        {
            return true;
        }

        state->FaultAddress = fault.Address;
        state->FaultIsWrite = fault.IsWrite;
        return false;
    }

    /// <summary>Where the bytes of the memory operand are.</summary>
    private static ulong AddressOf(in Instruction i, GuestState* state)
    {
        var address = i.MemoryBase switch
        {
            // Iced has already added the address of the instruction.
            Register.RIP or Register.EIP or Register.None => 0ul,
            _ => ValueOf(i.MemoryBase, state),
        };
        address += i.MemoryDisplacement64;
        if (i.MemoryIndex != Register.None)
        {
            address += ValueOf(i.MemoryIndex, state) * (ulong)i.MemoryIndexScale;
        }

        if (i.MemoryBase.GetSize() == 4 || i.MemoryIndex.GetSize() == 4)
        {
            address = (uint)address;
        }

        return state->Moved.ToHost(address + i.SegmentPrefix switch
        {
            Register.FS => state->FsBase,
            Register.GS => state->GsBase,
            _ => 0,
        });
    }

    private static ulong ValueOf(Register register, GuestState* state)
    {
        var value = state->Gpr[register.GetFullRegister() - Register.RAX];
        return register.GetSize() == 4 ? (uint)value : value;
    }
}
