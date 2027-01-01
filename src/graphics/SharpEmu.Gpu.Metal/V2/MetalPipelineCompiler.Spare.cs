// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

// A pipeline build whose library another thread still compiles sleeps through that compile (MetalRenderHost.RequireModule).
// Several draws of one new program ask for a pipeline each, and all but one of the threads that took them slept while other
// pipelines stood in line: in an open-world title's first walk 21 of 45 long builds were such groups, and entering its world
// put 143 pipelines in line. So a spare thread builds in the place of each one asleep. How many build at once stays what it
// was, but for a sleeper that wakes while its spare finishes; there are twice as many threads at most, made when first needed.
internal sealed partial class MetalPipelineCompiler
{
    [ThreadStatic]
    private static MetalPipelineCompiler? t_builds;

    private readonly object _spareGate = new();
    private readonly MetalCompileThread?[] _spareThreads;
    // Under the gate: the builds asleep, the spare threads at work, and those made.
    private int _asleep;
    private int _sparesAtWork;
    private int _spareCount;
    private bool _sparesStopped;

    /// <summary>
    /// Waits for <paramref name="done"/>, which another thread brings about. On a thread that builds pipelines another
    /// takes the next one meanwhile.
    /// </summary>
    internal static void Await(WaitHandle done)
    {
        if (t_builds is not { } compiler)
        {
            done.WaitOne();
            return;
        }

        lock (compiler._spareGate)
        {
            compiler._asleep++;
            compiler.CallSpare();
        }

        try
        {
            done.WaitOne();
        }
        finally
        {
            lock (compiler._spareGate)
            {
                compiler._asleep--;
            }
        }
    }

    // Queues a build; the threads that are free take it, or a spare one when they sleep.
    private void Enqueue(Pending pending)
    {
        _queue.Add(pending);
        if (Volatile.Read(ref _asleep) > 0)
        {
            lock (_spareGate)
            {
                CallSpare();
            }
        }
    }

    // Under the gate.
    private bool WantsSpare => !_sparesStopped && _sparesAtWork < _asleep && _queue.Count != 0;

    // Under the gate.
    private void CallSpare()
    {
        if (!WantsSpare)
        {
            return;
        }

        if (_sparesAtWork == _spareCount && _spareCount < _spareThreads.Length)
        {
            _spareThreads[_spareCount] = MetalCompileThread.Start(
                $"SharpEmu Metal v2 pipeline compile spare {_spareCount}", SharpEmu.HLE.Host.HostThreadQos.UserInitiated, RunSpare);
            _spareCount++;
        }

        Monitor.Pulse(_spareGate);
    }

    private void RunSpare()
    {
        while (true)
        {
            lock (_spareGate)
            {
                while (!_sparesStopped && !WantsSpare)
                {
                    Monitor.Wait(_spareGate);
                }

                if (_sparesStopped)
                {
                    return;
                }

                _sparesAtWork++;
            }

            try
            {
                if (_queue.TryTake(out var pending))
                {
                    Gate?.Wait();
                    BuildUnlessTaken(pending);
                }
            }
            catch (ObjectDisposedException)
            {
                // Stopped without this thread (a compile the driver never returned).
                return;
            }
            finally
            {
                lock (_spareGate)
                {
                    _sparesAtWork--;
                }
            }
        }
    }

    private void StopSpares()
    {
        lock (_spareGate)
        {
            _sparesStopped = true;
            Monitor.PulseAll(_spareGate);
        }
    }
}
