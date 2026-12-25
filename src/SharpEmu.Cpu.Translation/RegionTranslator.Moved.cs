// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>The instructions that may meet a <see cref="MovedRange"/>.</summary>
/// <remarks>
/// Most code never does, so nothing looks at first. Once an instruction has met the range, everything else in its
/// region looks as well: code that works on an object there does so in more than one place, and if each of them had to
/// fault first, a function would be translated as often as it has such places. And once many instructions have met it,
/// the program keeps its objects there: then all new code looks from the start, which saves a fault and a second
/// translation for almost every region.
/// </remarks>
internal sealed partial class RegionTranslator
{
    /// <summary>How many instructions have to meet the moved range before all new code looks for it.</summary>
    internal const int ManyLookUps = 512;

    /// <summary>Set while an instruction is emitted whose addresses may lie in the moved range.</summary>
    private bool _looks;

    /// <summary>Whether an instruction of this region has met the moved range, or is likely to.</summary>
    private bool _regionLooks;

    /// <summary>Whether this region makes rbp its frame pointer.</summary>
    private bool _hasFrame;

    private void FindMovedAccesses()
    {
        var known = notes.CountOf(SiteNeed.LookUp);
        _regionLooks = known >= ManyLookUps;
        _hasFrame = false;
        if (known == 0)
        {
            return;
        }

        foreach (var instruction in _instructions.Values)
        {
            _regionLooks |= notes.Has(instruction.IP, SiteNeed.LookUp);
            _hasFrame |= instruction.Code is Code.Mov_r64_rm64 or Code.Mov_rm64_r64 && instruction.Op0Register == Register.RBP &&
                instruction.Op1Register == Register.RSP;
        }
    }

    private bool HasToLook(in Instruction instruction) =>
        _regionLooks && (!IsLikelyElsewhere(instruction) || notes.Has(instruction.IP, SiteNeed.LookUp));

    /// <summary>
    /// The stack, the program's own data and thread-local storage. If one of them does lie in the range, the
    /// instructions that find out look from then on, each for itself.
    /// </summary>
    private bool IsLikelyElsewhere(in Instruction instruction) =>
        instruction.MemoryBase is Register.RSP or Register.RIP || _hasFrame && instruction.MemoryBase == Register.RBP ||
        instruction.SegmentPrefix is Register.FS or Register.GS;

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
