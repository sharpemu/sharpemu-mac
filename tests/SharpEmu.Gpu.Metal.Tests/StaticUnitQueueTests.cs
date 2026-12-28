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
    private double _now = 1000;

    public StaticUnitQueueTests() => _units.Clock = () => _now;

    private static StaticShaderJob Job(ulong id) => new(id, StaticShaderKind.Graphics, id, 0, 0, 1, false);

    private (Taken Taken, ulong Id) Take()
    {
        var taken = _units.Take(() => _planWaits, () => _planWaits, out var job);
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

    // An open-world title creates 2,000 programs while it loads and uses few of them: past the first half minute they are
    // guesses like the plan's, and compiling them must not take the machine from its frames all session.
    [Fact]
    public void AProgramCreatedAWhileAgoWaitsAsThePlanDoes()
    {
        _units.SetPlan([Job(1)]);
        _units.AddCreated(Job(8) with { CodeSize = 9000 });
        _units.AddCreated(Job(9) with { CodeSize = 8000 });
        _planWaits = true;
        _now += StaticUnitQueue.FreshSeconds;
        Assert.Equal((Taken.Unit, 8UL), Take());

        _now += 1;
        Assert.Equal((Taken.PlanWaits, 0UL), Take());
        Assert.Equal(1, _units.CreatedLeft);

        // A smaller one just created goes ahead of it, and one the game creates again is fresh again.
        _units.AddCreated(Job(10) with { CodeSize = 100 });
        Assert.Equal((Taken.Unit, 10UL), Take());
        Assert.Equal((Taken.PlanWaits, 0UL), Take());
        _units.AddCreated(Job(9) with { CodeSize = 8000 });
        Assert.Equal((Taken.Unit, 9UL), Take());

        // There is room again: nothing was lost.
        _units.AddCreated(Job(11));
        _now += StaticUnitQueue.FreshSeconds * 2;
        Assert.Equal((Taken.PlanWaits, 0UL), Take());
        _planWaits = false;
        Assert.Equal([11UL, 1UL], Enumerable.Range(0, 2).Select(_ => Take().Id));
        Assert.Equal(Taken.PlanDone, Take().Taken);
    }

    // The extra workers of a loading screen, which run only while nothing is rendered, take the old ones too.
    [Fact]
    public void AWorkerOfALoadingScreenTakesProgramsOfAnyAge()
    {
        _units.AddCreated(Job(8));
        _now += StaticUnitQueue.FreshSeconds * 10;
        Assert.Equal(Taken.Unit, _units.Take(static () => true, null, out var job));
        Assert.Equal(8UL, job.Id);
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

    // A game creates more programs for an area than fit into its loading; what a program costs at its first use grows with
    // its size.
    [Fact]
    public void TheLargestCreatedProgramGoesFirstAndEqualOnesInOrder()
    {
        foreach (var (id, size) in new (ulong, uint)[] { (1, 100), (2, 5000), (3, 100), (4, 90_000) })
        {
            _units.AddCreated(Job(id) with { CodeSize = size });
        }

        Assert.Equal(4UL, Take().Id);
        _units.AddCreated(Job(5) with { CodeSize = 6000 });
        Assert.Equal([5UL, 2UL, 1UL, 3UL], Enumerable.Range(0, 4).Select(_ => Take().Id));
        Assert.Equal(0, _units.CreatedLeft);
    }

    // It creates them again whenever it loads the area again.
    [Fact]
    public void AProgramCreatedAgainIsOneUnit()
    {
        _units.AddCreated(Job(1));
        _units.AddCreated(Job(1));
        Assert.Equal((Taken.Unit, 1UL), Take());
        _units.AddCreated(Job(1));
        Assert.Equal(Taken.Nothing, Take().Taken);
        Assert.Equal((1, 0), (_units.CreatedCount, _units.CreatedLeft));
    }

    // Unset, only what the game creates: its files hold far more programs than a session dispatches.
    [Theory]
    [InlineData(null, "Created")]
    [InlineData("", "Created")]
    [InlineData("0", "None")]
    [InlineData("off", "None")]
    [InlineData("1", "All")]
    [InlineData(" ALL ", "All")]
    public void TheSwitchSaysWhichComputesAreTaken(string? value, string expected) =>
        Assert.Equal(expected, MetalStaticPrecompile.ComputesOf(value).ToString());

    // By default the ones whose compile would stop a frame for seconds; the others are not worth a guess.
    [Theory]
    [InlineData("Created", 64 * 1024, true)]
    [InlineData("Created", 64 * 1024 - 4, false)]
    [InlineData("All", 4, true)]
    [InlineData("None", 1 << 20, false)]
    public void OnlyLargeCreatedComputesAreTakenByDefault(string computes, int codeSize, bool taken) =>
        Assert.Equal(taken, MetalStaticPrecompile.TakesCreated(Enum.Parse<MetalStaticPrecompile.ComputePrograms>(computes), (uint)codeSize));

    // A later session takes a unit again that says nothing about itself: the compiler service went away, and need not have
    // because of it. One that crashes it is remembered like a finished one.
    [Theory]
    [InlineData(false, false, false, false, true)]
    [InlineData(false, true, false, false, false)]
    [InlineData(false, true, true, false, true)]
    [InlineData(true, true, false, false, true)]
    [InlineData(false, false, false, true, false)]
    [InlineData(false, true, false, true, false)]
    [InlineData(true, false, false, true, false)]
    [InlineData(false, false, true, true, false)]
    public void AUnitTheCompilerServiceDidNotAnswerForIsTakenAgain(bool hold, bool compute, bool crashes, bool unanswered, bool remembered) =>
        Assert.Equal(remembered, MetalStaticPrecompile.Remembers(hold, compute, crashes, unanswered));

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
            while (_units.Take(static () => false, null, out var job) == Taken.Unit)
            {
                seen.Enqueue(job.Id);
            }
        })).ToList();
        workers.ForEach(static worker => worker.Start());
        workers.ForEach(static worker => worker.Join());
        Assert.Equal(Enumerable.Range(1, Units).Select(static id => (ulong)id), seen.Order());
    }
}
