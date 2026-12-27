// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// A prewarm thread's compile that the game waits for, when it comes to the same source, instead of starting a second one.
/// That is worth it only while the compile runs. A background compile also waits for the game's others at the compiler
/// service (<see cref="MetalCompileGate"/>), and one the service went away on is tried again only once none of them runs: a
/// dispatch that waited for it then stood behind every compile of a loading screen, without a limit. So whoever waits is let
/// go as soon as the compile is held back, compiles the source as the game's, and the prewarm gives it up.
/// </summary>
internal sealed class MetalAwaitedCompile
{
    // Not disposed: a dispatch may still be waking from it.
    private readonly ManualResetEventSlim _over = new(false);
    private int _waiting;
    private volatile bool _givenUp;

    /// <summary>Whether there is nothing to wait for any more: it is done, or held back.</summary>
    public bool IsOver => _over.IsSet;

    /// <summary>Whether the game has taken the source over, so the prewarm's compile has made nothing.</summary>
    public bool GivenUp => _givenUp;

    /// <summary>Whether the game stands still for it.</summary>
    public bool IsWaitedFor => Volatile.Read(ref _waiting) != 0;

    /// <summary>Waits until it <see cref="IsOver"/>; false when that took longer. Game threads.</summary>
    public bool Wait(int milliseconds = Timeout.Infinite)
    {
        Interlocked.Increment(ref _waiting);
        try
        {
            return _over.Wait(milliseconds);
        }
        finally
        {
            Interlocked.Decrement(ref _waiting);
        }
    }

    /// <summary>The compile has ended.</summary>
    public void Finish() => _over.Set();

    /// <summary>
    /// The compile has to stand behind the game's now (<see cref="MetalCompilerService.Background"/>). True to give it up,
    /// because the game waits for it and makes it itself. With nobody waiting it goes on, and nobody waits for it later.
    /// </summary>
    public bool HeldBack()
    {
        var wanted = IsWaitedFor;
        _givenUp |= wanted;
        _over.Set();
        return wanted;
    }
}
