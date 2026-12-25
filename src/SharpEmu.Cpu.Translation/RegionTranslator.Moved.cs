// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;

namespace SharpEmu.Cpu.Translation;

/// <summary>The instructions that have met a <see cref="MovedRange"/>.</summary>
internal sealed partial class RegionTranslator
{
    /// <summary>Set while an instruction is emitted whose addresses may lie in the moved range.</summary>
    private bool _looks;

    /// <summary>
    /// The last step of every address: goes to where the bytes are, if this instruction has to look. Uses T0 and T6
    /// and leaves the flags alone.
    /// </summary>
    private void LookUp(int register)
    {
        if (_looks)
        {
            EmitLookUp(register, register);
        }
    }

    private void EmitLookUp(int rd, int rn)
    {
        // Both differences count from the start of the range; only between its ends is the second one negative and
        // the first one not.
        _code.LsrImmediate(true, T6, rn, moved.GranuleShift);
        _code.AddSubImmediate(true, true, T6, T6, moved.First);
        _code.AddSubImmediate(true, true, T0, T6, moved.Count);
        _code.Bic(true, T0, T0, T6);
        _code.LsrImmediate(true, T0, T0, 63);
        _code.Add(true, rd, rn, T0, Shift.Lsl, BitOperations.TrailingZeroCount(moved.Offset));
    }

    /// <summary>
    /// <paramref name="rd"/> = where the bytes of a chunk at the guest address in <paramref name="rn"/> are. Goes to
    /// <paramref name="split"/> when they are not in one piece.
    /// </summary>
    private void EmitLookUpChunk(int rd, int rn, int bytes, Label split)
    {
        EmitLookUp(rd, rn);
        _code.AddSubImmediate(true, false, T4, rn, (ulong)bytes - 1);
        EmitLookUp(T4, T4);
        _code.Sub(true, T4, T4, rd);
        _code.AddSubImmediate(true, true, T4, T4, (ulong)bytes - 1);
        _code.Cbnz(true, T4, split);
    }
}
