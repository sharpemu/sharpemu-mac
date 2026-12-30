// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.HLE.Host;

/// <summary>
/// The short spin before a thread parks: <code>var spin = new PauseSpin(100); while (!done &amp;&amp; spin.Next()) { }</code>
/// <see cref="SpinWait"/> yields after its first ten rounds, and on macOS a yield is swtch_pri: the kernel takes the thread's
/// priority away until the scheduler's next tick, whatever its class. With every core busy, one yield of a user-interactive
/// thread took 142 us on average and 10 ms at worst, and a wait yielded up to ninety times before it parked. This spin only
/// pauses the core and ends after about the time those rounds take on an idle machine.
/// </summary>
/// <param name="rounds">The rounds of <see cref="SpinWait.SpinOnce(int)"/> the spin stands for, half a microsecond each.</param>
/// <param name="idle">
/// The thread has nothing to do and nobody waits for it yet, so it keeps yielding: with pauses the program resolvers of a frame
/// like Demon's Souls ran an eighth more instructions and the frame was no shorter. SHARPEMU_PAUSE_SPIN=2 pauses here too.
/// </param>
public struct PauseSpin(int rounds, bool idle = false)
{
    private readonly int _pausesFrom = idle ? 2 : 1;
    private readonly int _rounds = rounds;
    private long _deadline;
    private int _taken;
    private SpinWait _yielding;

    /// <summary>Waits a moment; false once the caller should park.</summary>
    public bool Next()
    {
        if (LiveSwitches.PauseSpin.Value < _pausesFrom)
        {
            if (_taken++ >= _rounds)
            {
                return false;
            }

            _yielding.SpinOnce(sleep1Threshold: -1);
            return true;
        }

        var now = Stopwatch.GetTimestamp();
        if (_deadline == 0)
        {
            _deadline = now + (_rounds * (Stopwatch.Frequency / 1_000_000) / 2);
        }
        else if (now >= _deadline)
        {
            return false;
        }

        Thread.SpinWait(1 << Math.Min(_taken++, 3));
        return true;
    }
}
