// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// Repeated movs and stos where a chunk of the translated loop has met memory it cannot access. x86 moves one element
/// after the other, so the registers have to say which one it was.
/// </summary>
internal static unsafe class StringMove
{
    private const int GuestRax = 0;
    private const int GuestRcx = 1;
    private const int GuestRsi = 6;
    private const int GuestRdi = 7;

    public static bool Moves(in Instruction i) => i.HasRepPrefix && i.Mnemonic is
        Mnemonic.Movsb or Mnemonic.Movsw or Mnemonic.Movsd or Mnemonic.Movsq or
        Mnemonic.Stosb or Mnemonic.Stosw or Mnemonic.Stosd or Mnemonic.Stosq;

    /// <summary>
    /// Moves the elements of one chunk by themselves. False means that one of them faulted: the registers then name it,
    /// and the state says where.
    /// </summary>
    public static bool TryChunk(in Instruction i, GuestState* state, GuestFaults.Record* thread)
    {
        var size = i.MemorySize.GetSize();
        var loads = i.Mnemonic is Mnemonic.Movsb or Mnemonic.Movsw or Mnemonic.Movsd or Mnemonic.Movsq;
        var step = state->Direction == 0 ? (ulong)size : 0ul - (ulong)size;
        for (var moved = 0; moved < RegionTranslator.ChunkBytes && state->Gpr[GuestRcx] != 0; moved += size)
        {
            var element = state->Gpr[GuestRax];
            if (loads && !ManagedCode.Copy(state, thread, &element, (void*)state->Moved.ToHost(state->Gpr[GuestRsi]), size) ||
                !ManagedCode.Copy(state, thread, (void*)state->Moved.ToHost(state->Gpr[GuestRdi]), &element, size))
            {
                return false;
            }

            if (loads)
            {
                state->Gpr[GuestRsi] += step;
            }

            state->Gpr[GuestRdi] += step;
            state->Gpr[GuestRcx]--;
        }

        return true;
    }
}
