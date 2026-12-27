// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.ShaderCache;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The units <see cref="MetalStaticPrecompile"/>'s workers take: the programs the game has created this session, the largest
/// first, then the plan in its order. A game creates the programs of an area while it loads it, more of them than can be
/// compiled in that time, and what a program costs at its first use grows with its size: the ones that would freeze a frame
/// for seconds go first. Only the plan can be told to wait: a program just created is likely to be used soon.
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

        /// <summary>The plan has units left and was told to wait.</summary>
        PlanWaits,
    }

    // Under itself; by code size, then in the order of creation.
    private readonly PriorityQueue<StaticShaderJob, (long Size, long Order)> _created = new();
    // What was ever added: a game creates its programs again whenever it loads an area again.
    private readonly HashSet<ulong> _createdIds = [];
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
                return _created.Count;
            }
        }
    }

    public void AddCreated(in StaticShaderJob job)
    {
        lock (_created)
        {
            if (_createdIds.Add(job.Id))
            {
                _created.Enqueue(job, (-(long)job.CodeSize, _createdCount));
                Interlocked.Increment(ref _createdCount);
            }
        }
    }

    private bool TryTakeCreated(out StaticShaderJob job)
    {
        lock (_created)
        {
            return _created.TryDequeue(out job, out _);
        }
    }

    public void SetPlan(List<StaticShaderJob> plan)
    {
        Volatile.Write(ref _plan, plan);
        _planned = true;
    }

    /// <summary>The next unit. <paramref name="planWaits"/> is asked only when the plan is next and has units left.</summary>
    public Taken Take(Func<bool> planWaits, out StaticShaderJob job)
    {
        while (true)
        {
            if (TryTakeCreated(out job))
            {
                return Taken.Unit;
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
                return Taken.PlanWaits;
            }

            if (Interlocked.CompareExchange(ref _last, index, index - 1) == index - 1)
            {
                job = plan[index];
                return Taken.Unit;
            }
        }
    }
}
