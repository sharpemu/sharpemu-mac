// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.ShaderCache;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The units <see cref="MetalStaticPrecompile"/>'s workers take: the compute programs the game has created this session, the
/// largest first, then the graphics programs it has created, then the plan in its order.
/// <para>
/// Compute programs never wait: they are few, and one that is compiled at its first dispatch stops a frame for seconds, the
/// longer the larger it is. The others wait like the plan. Created does not mean drawn soon: an open-world title that creates
/// 3,500 pixel programs before play begins had drawn 17 % of them after a day of sessions, and nothing told which come
/// next. Of its first 1,000 undrawn ones in any of ten orders (size, creation, neighbours and partners of drawn ones among
/// them) 18 to 46 were drawn later, where chance finds 33. So each program gets its most likely state before any gets its
/// second, programs no draw has used go before those whose real states are recorded already, and larger ones first among equals.
/// Which state is the most likely one changes while a session learns them (<see cref="StaticShaderPlanner.LearnDrawn"/>): a unit
/// added again with a better rank moves up, and one whose rank or program changed since goes back (<see cref="PutBack"/>).
/// </para>
/// </summary>
internal sealed class StaticUnitQueue
{
    internal enum Taken
    {
        /// <summary>A unit to compile.</summary>
        Unit,

        /// <summary>Nothing now; the plan is not made yet.</summary>
        Nothing,

        /// <summary>The plan is worked off; only programs created from now on can follow.</summary>
        PlanDone,

        /// <summary>There are units left, and they were told to wait.</summary>
        Waits,
    }

    // Under itself; by code size, then in the order of creation.
    private readonly PriorityQueue<StaticShaderJob, (long Size, long Order)> _computes = new();
    private readonly PriorityQueue<StaticShaderJob, (bool Drawn, int Rank, long Size, long Order)> _graphics = new();
    // What was ever added: a game creates its programs again whenever it loads an area again.
    private readonly HashSet<ulong> _createdIds = [];
    // The graphics units still to take, with their rank. One that moved up is in the queue twice.
    private readonly Dictionary<ulong, int> _waiting = new();
    private readonly object _created = new();
    private List<StaticShaderJob> _plan = [];
    private int _last = -1;
    private int _createdCount;
    private volatile bool _planned;

    public bool Planned => _planned;

    public int CreatedCount => Volatile.Read(ref _createdCount);

    /// <summary>All units so far, taken or not.</summary>
    public int Count => Volatile.Read(ref _plan).Count + CreatedCount;

    public int PlanLeft => Math.Max(0, Volatile.Read(ref _plan).Count - (Volatile.Read(ref _last) + 1));

    /// <summary>Created units not taken yet.</summary>
    public int CreatedLeft
    {
        get
        {
            lock (_created)
            {
                return _computes.Count + _waiting.Count;
            }
        }
    }

    public void AddCreated(in StaticShaderJob job)
    {
        lock (_created)
        {
            if (!_createdIds.Add(job.Id))
            {
                if (_waiting.TryGetValue(job.Id, out var rank) && job.Rank < rank)
                {
                    EnqueueGraphics(job);
                }

                return;
            }

            if (job.Kind == StaticShaderKind.Compute)
            {
                _computes.Enqueue(job, (-(long)job.CodeSize, _createdCount));
            }
            else
            {
                EnqueueGraphics(job);
            }

            Interlocked.Increment(ref _createdCount);
        }
    }

    /// <summary>Puts a created graphics unit back that was taken with a rank or a program state it no longer has.</summary>
    public void PutBack(in StaticShaderJob job)
    {
        lock (_created)
        {
            EnqueueGraphics(job);
        }
    }

    private void EnqueueGraphics(in StaticShaderJob job)
    {
        _waiting[job.Id] = job.Rank;
        _graphics.Enqueue(job, (job.Drawn, job.Rank, -(long)job.CodeSize, _createdCount));
    }

    public void SetPlan(List<StaticShaderJob> plan)
    {
        Volatile.Write(ref _plan, plan);
        _planned = true;
    }

    /// <summary>
    /// The next unit. <paramref name="createdWaits"/> is asked only when a created graphics program is next, and
    /// <paramref name="planWaits"/> only when the plan is and has units left.
    /// </summary>
    public Taken Take(Func<bool> createdWaits, Func<bool> planWaits, out StaticShaderJob job)
    {
        while (true)
        {
            bool graphics;
            lock (_created)
            {
                if (_computes.TryDequeue(out job, out _))
                {
                    return Taken.Unit;
                }

                graphics = _waiting.Count != 0;
            }

            if (graphics)
            {
                if (createdWaits())
                {
                    return Taken.Waits;
                }

                lock (_created)
                {
                    while (_graphics.TryDequeue(out job, out _))
                    {
                        if (_waiting.Remove(job.Id))
                        {
                            return Taken.Unit;
                        }
                    }
                }
            }

            // Read before the plan: "planned" with the empty list from before would end a worker with the plan untouched.
            var planned = _planned;
            var plan = Volatile.Read(ref _plan);
            var index = Volatile.Read(ref _last) + 1;
            if (index >= plan.Count)
            {
                return planned ? Taken.PlanDone : Taken.Nothing;
            }

            if (planWaits())
            {
                return Taken.Waits;
            }

            if (Interlocked.CompareExchange(ref _last, index, index - 1) == index - 1)
            {
                job = plan[index];
                return Taken.Unit;
            }
        }
    }
}
