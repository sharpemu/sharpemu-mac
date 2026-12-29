// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Cpu.Translation;

// The guest's registers are in host registers while translated code runs, in an order only the translation knows. So the
// thread itself writes them down: it leaves translated code at the next jump back, answers here and goes on.
public sealed unsafe partial class GuestRunner
{
    // A thread that takes a turn in the caller's code, for an import or a clock, is back sooner than two looks at it.
    private const int LookMilliseconds = 2;
    private const int LooksAtAnAbsentThread = 2;

    private readonly object _captureGate = new();
    private GuestState* _captured;
    private int _capturedThread;
    private ulong _answers;
    private volatile bool _isRunning;

    /// <summary>
    /// Copies the registers of the guest while another thread runs it. They are those at a jump or a call that goes
    /// backwards, or at an exit; a flag that the code there overwrites before it reads it may hold a stale value.
    /// </summary>
    /// <param name="copy">Gets the state.</param>
    /// <param name="patience">
    /// How long to wait for the thread. One that stays out of <see cref="Run"/>, as in an import, is not waited for.
    /// </param>
    /// <param name="managedThreadId">Which thread answered. A runner serves one after another.</param>
    /// <returns>False when nobody answered. The next request may get an answer all the same.</returns>
    public bool TryCapture(out GuestState copy, TimeSpan patience, out int managedThreadId)
    {
        copy = default;
        managedThreadId = 0;
        var deadline = Environment.TickCount64 + (long)patience.TotalMilliseconds;
        lock (_captureGate)
        {
            if (_disposed)
            {
                return false;
            }

            if (_captured == null)
            {
                _captured = (GuestState*)NativeMemory.AlignedAlloc((nuint)sizeof(GuestState), 64);
            }

            var before = _answers;
            Interlocked.Or(ref _state->ExitRequested, GuestState.Capture);
            var absent = 0;
            while (_answers == before)
            {
                if (Environment.TickCount64 >= deadline || absent == LooksAtAnAbsentThread)
                {
                    return false;
                }

                Monitor.Wait(_captureGate, LookMilliseconds);
                absent = _isRunning ? 0 : absent + 1;
            }

            // The session can have ended since the answer.
            if (_disposed)
            {
                return false;
            }

            copy = *_captured;
            managedThreadId = _capturedThread;
            return true;
        }
    }

    /// <summary>False when someone else wants the thread out of translated code.</summary>
    private bool TakeOwnRequests()
    {
        const uint own = GuestState.LeaveRegion | GuestState.Capture;
        var requests = Interlocked.And(ref _state->ExitRequested, ~own);
        if ((requests & GuestState.Capture) != 0)
        {
            lock (_captureGate)
            {
                *_captured = *_state;
                _capturedThread = Environment.CurrentManagedThreadId;
                _answers++;
                Monitor.PulseAll(_captureGate);
            }
        }

        return (requests & ~own) == 0;
    }
}
