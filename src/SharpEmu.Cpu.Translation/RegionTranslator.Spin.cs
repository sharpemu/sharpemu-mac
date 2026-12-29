// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;

namespace SharpEmu.Cpu.Translation;

/// <summary>
/// Loops in which a guest thread waits for another. On the console such a thread has a core for itself. Here it takes
/// one from the emulator, so once it has waited for some time the caller hears of it and can let it sleep.
/// </summary>
internal sealed partial class RegionTranslator
{
    /// <summary>How far behind a pause the jump back may end for the two to be a loop that only waits.</summary>
    private const int MaxSpinLoopBytes = 96;

    private void EmitPause(in Instruction i)
    {
        EmitYield();
        if (!IsInShortLoop(i))
        {
            return;
        }

        var sameWait = NewLabel();
        _code.AddSubImmediate(true, false, T5, StateRegister, GuestState.SpinOffset);
        _code.MrsCounter(T0);
        _code.LoadPair(T1, T2, T5, 0);
        _code.LoadPair(T3, T4, T5, 16);

        // The flags stay as they are. The difference of two times fits 63 bits.
        _code.Sub(true, T3, T0, T3);
        _code.Sub(true, T3, T1, T3);
        _code.Tbz(T3, 63, sameWait);
        _code.Mov(true, T4, T0);
        _code.Bind(sameWait);
        _code.StorePair(T0, T4, T5, 16);
        _code.Sub(true, T4, T0, T4);
        _code.Sub(true, T4, T4, T2);

        // tbz would not reach over a large region.
        _code.Ubfx(true, T4, T4, 63, 1);
        _code.Cbz(true, T4, SideExit(i.NextIP, GuestExit.Spinning));
    }

    /// <summary>
    /// Whether a jump soon behind a pause goes back to it or to code before it, with no call and no return in between. A
    /// pause in a longer loop is there for something else than waiting.
    /// </summary>
    private bool IsInShortLoop(in Instruction pause)
    {
        for (var at = pause.NextIP; TryLookAhead(at, out var next) && next.NextIP - pause.NextIP <= MaxSpinLoopBytes;)
        {
            at = next.NextIP;
            if (next.FlowControl is FlowControl.ConditionalBranch or FlowControl.UnconditionalBranch)
            {
                if (next.NearBranchTarget <= pause.IP && (_instructions.ContainsKey(next.NearBranchTarget) || IsJoint(next.NearBranchTarget)))
                {
                    return true;
                }

                if (next.FlowControl == FlowControl.UnconditionalBranch)
                {
                    if (next.NearBranchTarget < at)
                    {
                        return false;
                    }

                    at = next.NearBranchTarget;
                }
            }
            else if (next.IsInvalid || next.FlowControl != FlowControl.Next)
            {
                return false;
            }
        }

        return false;
    }

    private bool TryLookAhead(ulong address, out Instruction instruction) =>
        _instructions.TryGetValue(address, out instruction) || !stops.Contains(address) && _region.TryRead(address, out instruction);
}
