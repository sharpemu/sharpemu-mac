// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.ShaderCache;
using Xunit;
using Taken = SharpEmu.Gpu.Metal.V2.StaticUnitQueue.Taken;

namespace SharpEmu.Gpu.Metal.Tests;

// The order in which the background shader precompile takes its units, and what a waiting plan holds back.
public sealed class StaticUnitQueueTests
{
    private readonly StaticUnitQueue _units = new();
    private bool _planWaits;

    private static StaticShaderJob Job(ulong id) => new(id, StaticShaderKind.Graphics, id, 0, 0, 1, false);

    private (Taken Taken, ulong Id) Take()
    {
        var taken = _units.Take(() => _planWaits, out var job);
        return (taken, taken == Taken.Unit ? job.Id : 0);
    }

    [Fact]
    public void AProgramTheGameJustCreatedDoesNotWaitWithThePlan()
    {
        _units.SetPlan([Job(1), Job(2)]);
        _planWaits = true;
        Assert.Equal((Taken.PlanWaits, 0UL), Take());

        _units.AddCreated(Job(9));
        Assert.Equal((Taken.Unit, 9UL), Take());
        Assert.Equal((Taken.PlanWaits, 0UL), Take());
        Assert.Equal(2, _units.PlanLeft);

        // Waiting skipped nothing: the plan goes on where it was.
        _planWaits = false;
        Assert.Equal((Taken.Unit, 1UL), Take());
        Assert.Equal((Taken.Unit, 2UL), Take());
        Assert.Equal((Taken.PlanDone, 0UL), Take());
        Assert.Equal((0, 3, 1), (_units.PlanLeft, _units.Count, _units.CreatedCount));
    }

    [Fact]
    public void CreatedProgramsGoBeforeThePlanAndAfterItsEnd()
    {
        _units.SetPlan([Job(1)]);
        _units.AddCreated(Job(8));
        _units.AddCreated(Job(9));
        Assert.Equal([8UL, 9UL, 1UL], Enumerable.Range(0, 3).Select(_ => Take().Id));
        Assert.Equal(Taken.PlanDone, Take().Taken);
        _units.AddCreated(Job(10));
        Assert.Equal((Taken.Unit, 10UL), Take());
    }

    [Fact]
    public void AnUnmadePlanIsNotAFinishedOne()
    {
        // A held start ends its workers at PlanDone: before the plan is made they have to stay.
        Assert.Equal((Taken.Nothing, 0UL), Take());
        _units.SetPlan([]);
        Assert.Equal((Taken.PlanDone, 0UL), Take());
    }

    [Fact]
    public void AnEmptyOrFinishedPlanIsNotAskedToWait()
    {
        _planWaits = true;
        Assert.Equal(Taken.Nothing, Take().Taken);
        _units.SetPlan([]);
        Assert.Equal(Taken.PlanDone, Take().Taken);
    }

    [Fact]
    public void SeveralWorkersTakeEveryUnitOnce()
    {
        const int Units = 20_000;
        _units.SetPlan([.. Enumerable.Range(1, Units).Select(id => Job((ulong)id))]);
        var seen = new ConcurrentQueue<ulong>();
        var workers = Enumerable.Range(0, 4).Select(_ => new Thread(() =>
        {
            while (_units.Take(static () => false, out var job) == Taken.Unit)
            {
                seen.Enqueue(job.Id);
            }
        })).ToList();
        workers.ForEach(static worker => worker.Start());
        workers.ForEach(static worker => worker.Join());
        Assert.Equal(Enumerable.Range(1, Units).Select(static id => (ulong)id), seen.Order());
    }
}
