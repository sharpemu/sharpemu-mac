// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Threads that share one thread's work over blocks of memory, some microseconds each (a heap compare, a meshlet build). The
/// caller takes blocks as they do, and waits for none that has not begun one: with every helper asleep or busy it does all of
/// them itself.
/// </summary>
internal sealed class MetalCompareCrew : IDisposable
{
    internal const int MaxHelpers = 4;
    private const int StackBytes = 512 * 1024;

    private sealed class Job(int count, Action<int> look)
    {
        private int _next;
        private int _left = count;

        public void Work()
        {
            for (int block; (block = Interlocked.Increment(ref _next) - 1) < count;)
            {
                try
                {
                    look(block);
                }
                finally
                {
                    Interlocked.Decrement(ref _left);
                }
            }
        }

        public void WaitForOthers()
        {
            var spin = new SpinWait();
            while (Volatile.Read(ref _left) > 0)
            {
                spin.SpinOnce(sleep1Threshold: -1);
            }
        }
    }

    private sealed class Helper
    {
        public readonly HostWakeSignal Wake = new();
        // 1 once it is about to wait: a helper that is still awake finds the next job by itself.
        public int Asleep;
        public HostHelperThread? Thread;
    }

    private readonly List<Helper> _helpers = [];
    private readonly string _name;
    private volatile Job? _job;
    private volatile bool _stopped;

    public MetalCompareCrew(string name) => _name = name;

    /// <summary>Looks at blocks 0 to count - 1, each once, on this thread and up to this many others; returns when all are done.
    /// <paramref name="look"/> must not throw.</summary>
    public void Run(int count, int helpers, Action<int> look)
    {
        helpers = Math.Min(Math.Min(helpers, MaxHelpers), count - 1);
        if (helpers <= 0 || _stopped)
        {
            for (var block = 0; block < count; block++)
            {
                look(block);
            }

            return;
        }

        while (_helpers.Count < helpers)
        {
            var helper = new Helper();
            helper.Thread = HostHelperThread.Start($"{_name} {_helpers.Count}", StackBytes, () => Help(helper));
            _helpers.Add(helper);
        }

        var job = new Job(count, look);
        _job = job;
        Interlocked.MemoryBarrier();
        for (var index = 0; index < helpers; index++)
        {
            if (Interlocked.Exchange(ref _helpers[index].Asleep, 0) != 0)
            {
                _helpers[index].Wake.Release();
            }
        }

        job.Work();
        var traced = SharpEmu.HLE.Diagnostics.FrameTrace.Begin();
        job.WaitForOthers();
        SharpEmu.HLE.Diagnostics.FrameTrace.Wait(SharpEmu.HLE.Diagnostics.FrameTraceWait.CompareCrew, traced);
        _job = null;
    }

    private void Help(Helper helper)
    {
        Job? done = null;
        while (!_stopped)
        {
            if (_job is { } job && job != done)
            {
                job.Work();
                done = job;
                continue;
            }

            done = null;
            Interlocked.Exchange(ref helper.Asleep, 1);
            if (_job is null && !_stopped)
            {
                helper.Wake.Wait();
            }

            // Released, or up by itself with a release still to come, which only makes a later wait pass.
            Interlocked.Exchange(ref helper.Asleep, 0);
        }
    }

    public void Dispose()
    {
        _stopped = true;
        foreach (var helper in _helpers)
        {
            helper.Wake.Release();
        }

        foreach (var helper in _helpers)
        {
            helper.Thread!.JoinOrReport(TimeSpan.FromSeconds(5));
        }
    }
}
