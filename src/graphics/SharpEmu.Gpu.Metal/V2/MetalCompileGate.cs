// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Which Metal compiles may be in the compiler service at once (<see cref="MetalCompilerService"/>): any number beside one
/// another, or one alone, which waits until the others are done and lets none start before it.
///
/// A compile the game waits for goes first. It never waits for a background compile's turn alone, and starts beside one that
/// is under way; a background compile neither starts nor takes its turn alone from when a compile of the game's asks for a
/// turn (<see cref="AskAlone"/>, before the pause that comes ahead of it) until it has had it.
/// </summary>
internal sealed class MetalCompileGate
{
    private readonly object _sync = new();
    private int _running;
    private int _gameAsking;
    private int _gameWaitingAlone;
    private int _backgroundWaitingAlone;
    private bool _gameAlone;
    private bool _backgroundAlone;
    private bool _backgroundJoined;

    internal void EnterBeside(bool background)
    {
        lock (_sync)
        {
            while (HasToWait(background))
            {
                Monitor.Wait(_sync);
            }

            StartBeside();
        }
    }

    /// <summary>As <see cref="EnterBeside"/> when that need not wait; false, without having entered, when it does.</summary>
    internal bool TryEnterBeside(bool background)
    {
        lock (_sync)
        {
            if (HasToWait(background))
            {
                return false;
            }

            StartBeside();
            return true;
        }
    }

    private bool HasToWait(bool background) =>
        _gameAlone || _gameWaitingAlone != 0 ||
        (background && (_gameAsking != 0 || _backgroundAlone || _backgroundWaitingAlone != 0));

    private void StartBeside()
    {
        _running++;
        _backgroundJoined |= _backgroundAlone;
    }

    /// <summary>A turn alone will be wanted: <see cref="EnterAlone"/> must follow.</summary>
    internal void AskAlone(bool background)
    {
        if (background)
        {
            return;
        }

        lock (_sync)
        {
            _gameAsking++;
        }
    }

    internal void EnterAlone(bool background)
    {
        lock (_sync)
        {
            ref var waiting = ref background ? ref _backgroundWaitingAlone : ref _gameWaitingAlone;
            waiting++;
            while (_running != 0 || (background && _gameAsking != 0))
            {
                Monitor.Wait(_sync);
            }

            waiting--;
            _running++;
            (background ? ref _backgroundAlone : ref _gameAlone) = true;
            _backgroundJoined &= !background;
        }
    }

    /// <summary>True when this was a background compile's turn alone and a compile of the game's started during it.</summary>
    internal bool Exit(bool alone, bool background)
    {
        lock (_sync)
        {
            _running--;
            if (alone)
            {
                (background ? ref _backgroundAlone : ref _gameAlone) = false;
                _gameAsking -= background ? 0 : 1;
            }

            Monitor.PulseAll(_sync);
            return alone && background && _backgroundJoined;
        }
    }
}
