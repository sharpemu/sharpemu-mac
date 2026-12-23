// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.Libs.Gpu.ShaderCache;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The units <see cref="MetalStaticPrecompile"/>'s workers take: the programs the game has just created, then the plan in
/// its order. Only the plan can be told to wait: a program just created is likely to be drawn soon.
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

    private readonly ConcurrentQueue<StaticShaderJob> _created = new();
    private List<StaticShaderJob> _plan = [];
    private int _last = -1;
    private int _createdCount;
    private volatile bool _planned;

    public bool Planned => _planned;

    public int CreatedCount => Volatile.Read(ref _createdCount);

    /// <summary>All units so far, taken or not.</summary>
    public int Count => Volatile.Read(ref _plan).Count + CreatedCount;

    public int PlanLeft => Math.Max(0, Volatile.Read(ref _plan).Count - (Volatile.Read(ref _last) + 1));

    public void AddCreated(in StaticShaderJob job)
    {
        _created.Enqueue(job);
        Interlocked.Increment(ref _createdCount);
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
            if (_created.TryDequeue(out job))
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
