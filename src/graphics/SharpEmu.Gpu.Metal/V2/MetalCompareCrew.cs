// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Threads that share one thread's work over blocks of memory, some microseconds each (a heap compare, a meshlet build). The
/// caller takes blocks as they do, and waits for none that has not begun one: with every helper asleep or busy it does all of
/// them itself. A job has a place for each helper it asked for, so no more take part, whoever is awake; and a helper that
/// finds no block left sleeps soon, however long the blocks that others are at still take.
/// </summary>
internal sealed class MetalCompareCrew : IDisposable
{
    internal const int MaxHelpers = 4;
    private const int StackBytes = 512 * 1024;

    // How long a helper without a block looks out for the next job while this one still runs, and so needs no waking for it:
    // about one block of a heap compare, whose helpers thereby stay up until the job ends. A meshlet chunk takes some 40 us.
    private static readonly long LookoutTicks = 5 * System.Diagnostics.Stopwatch.Frequency / 1_000_000;

    private sealed class Job(int count, int helpers, Action<int> look)
    {
        private int _places = helpers;
        private int _next;
        private int _left = count;

        /// <summary>Takes one of the places for helpers; false when all are taken. Asked once by each helper.</summary>
        public bool TryJoin() => Interlocked.Decrement(ref _places) >= 0;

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
            var spin = new PauseSpin(rounds: 100);
            while (Volatile.Read(ref _left) > 0 && spin.Next())
            {
            }

            // A helper that lost its core has to get one back: only now is a yield worth its price.
            var yielding = new SpinWait();
            while (Volatile.Read(ref _left) > 0)
            {
                yielding.SpinOnce(sleep1Threshold: -1);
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

        var job = new Job(count, helpers, look);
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
        // The last job this helper saw: it has nothing more to do for it, whether or not it had a place there.
        Job? seen = null;
        long lookoutEnds = 0;
        while (!_stopped)
        {
            var job = _job;
            if (job is not null && job != seen)
            {
                seen = job;
                if (job.TryJoin())
                {
                    job.Work();
                    lookoutEnds = System.Diagnostics.Stopwatch.GetTimestamp() + LookoutTicks;
                }

                continue;
            }

            if (job is not null && System.Diagnostics.Stopwatch.GetTimestamp() < lookoutEnds)
            {
                Thread.SpinWait(4);
                continue;
            }

            Interlocked.Exchange(ref helper.Asleep, 1);
            job = _job;
            if ((job is null || job == seen) && !_stopped)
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
