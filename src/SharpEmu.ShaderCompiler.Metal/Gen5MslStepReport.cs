// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

/// <summary>
/// A program's step-report word: how many of its lanes gave up, and above that count one bit for each kind of wait among
/// them that is the translation's own. Without a bit every one of them was a loop of the guest's that ran out of steps.
/// </summary>
public static class Gen5MslStepReport
{
    /// <summary>The other half of a 64-lane wave never came to a pair barrier.</summary>
    public const uint PairBarrier = 0x8000_0000;

    /// <summary>The other half of a 64-lane wave never gave its value of a numbered exchange, or was past it
    /// (Templates/wave_slot_prelude.msl).</summary>
    public const uint WaveExchange = 0x4000_0000;

    /// <summary>A lock of a 64-bit pair, or a global wave sync resource, was never free
    /// (Templates/pair_atomic_prelude.msl).</summary>
    public const uint Lock = 0x2000_0000;

    private const uint Kinds = PairBarrier | WaveExchange | Lock;

    public static uint Count(uint word) => word & ~Kinds;

    /// <summary>The waits of the translation's own that gave up, as " waits=pair-barrier,lock", or nothing.</summary>
    public static string DescribeWaits(uint word)
    {
        if ((word & Kinds) == 0)
        {
            return string.Empty;
        }

        var names = new List<string>(3);
        if ((word & PairBarrier) != 0) names.Add("pair-barrier");
        if ((word & WaveExchange) != 0) names.Add("wave-exchange");
        if ((word & Lock) != 0) names.Add("lock");
        return " waits=" + string.Join(',', names);
    }
}
