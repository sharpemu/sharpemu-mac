// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Libs.Gpu.ShaderCache;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The units <see cref="MetalStaticPrecompile"/>'s workers take: the programs the game has created this session, the largest
/// first, then the plan in its order. A game creates the programs of an area while it loads it, more of them than can be
/// compiled in that time, and what a program costs at its first use grows with its size: the ones that would freeze a frame
/// for seconds go first.
///
/// <para>
/// The plan can be told to wait, and so can a program created more than <see cref="FreshSeconds"/> ago: one just created is
/// likely to be used soon, but an open-world title creates 2,000 of them while it loads, compiles a few of the largest and
/// uses hardly any of the rest. As long as none of them waited, one compile followed the other through the whole session, on
/// a core and with power its frames were short of.
/// </para>
/// </summary>
internal sealed class StaticUnitQueue
{
    internal const double FreshSeconds = 30;

    private sealed class Created(StaticShaderJob job, long order)
    {
        public readonly StaticShaderJob Job = job;
        public readonly long Order = order;
        public double At;
    }

    internal enum Taken
    {
        /// <summary>A unit to compile.</summary>
        Unit,

        /// <summary>Nothing now; the plan is not made yet.</summary>
        Nothing,

        /// <summary>The plan is worked off; only programs created from now on can follow.</summary>
        PlanDone,

        /// <summary>What is left, of the plan or of the programs created a while ago, was told to wait.</summary>
        PlanWaits,
    }

    // Under itself. A few thousand at most, and looked through once for each compile: seconds apart.
    private readonly List<Created> _created = [];
    // What was ever added, null once taken: a game creates its programs again whenever it loads an area again.
    private readonly Dictionary<ulong, Created?> _createdIds = [];
    private List<StaticShaderJob> _plan = [];
    private int _last = -1;
    private int _createdCount;
    private volatile bool _planned;

    /// <summary>Seconds, monotonic (tests replace it).</summary>
    internal Func<double> Clock { get; set; } = static () => Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;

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
            if (!_createdIds.TryGetValue(job.Id, out var created))
            {
                created = new Created(job, _createdCount);
                _createdIds.Add(job.Id, created);
                _created.Add(created);
                Interlocked.Increment(ref _createdCount);
            }

            if (created is not null)
            {
                created.At = Clock();
            }
        }
    }

    // The largest one, of the fresh ones only when the others wait; the older of two of one size. left: whether others wait.
    private bool TryTakeCreated(Func<bool>? othersWait, out StaticShaderJob job, out bool left)
    {
        lock (_created)
        {
            left = false;
            job = default;
            if (_created.Count == 0)
            {
                return false;
            }

            var from = othersWait?.Invoke() == true ? Clock() - FreshSeconds : double.NegativeInfinity;
            var best = -1;
            for (var index = 0; index < _created.Count; index++)
            {
                var created = _created[index];
                if (created.At >= from && (best < 0 || created.Job.CodeSize > _created[best].Job.CodeSize ||
                    (created.Job.CodeSize == _created[best].Job.CodeSize && created.Order < _created[best].Order)))
                {
                    best = index;
                }
            }

            if (best < 0)
            {
                left = true;
                return false;
            }

            job = _created[best].Job;
            _createdIds[job.Id] = null;
            _created[best] = _created[^1];
            _created.RemoveAt(_created.Count - 1);
            return true;
        }
    }

    public void SetPlan(List<StaticShaderJob> plan)
    {
        Volatile.Write(ref _plan, plan);
        _planned = true;
    }

    /// <summary>
    /// The next unit. <paramref name="planWaits"/> is asked only when the plan is next and has units left,
    /// <paramref name="createdWait"/> (null: never) only when a created program is left: those that are not fresh then wait.
    /// </summary>
    public Taken Take(Func<bool> planWaits, Func<bool>? createdWait, out StaticShaderJob job)
    {
        while (true)
        {
            if (TryTakeCreated(createdWait, out job, out var createdLeft))
            {
                return Taken.Unit;
            }

            if (createdLeft)
            {
                // Before the plan in any case, so nothing of it is next.
                return Taken.PlanWaits;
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
