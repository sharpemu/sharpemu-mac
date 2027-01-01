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
    private bool _createdWaits;

    private static StaticShaderJob Job(ulong id) => new(id, StaticShaderKind.Graphics, id, 0, 0, 1, false);

    private static StaticShaderJob Compute(ulong id) => Job(id) with { Kind = StaticShaderKind.Compute };

    private (Taken Taken, ulong Id) Take()
    {
        var taken = _units.Take(() => _createdWaits, () => _planWaits, out var job);
        return (taken, taken == Taken.Unit ? job.Id : 0);
    }

    [Fact]
    public void WhileTheGameNeedsTheMachineOnlyAComputeItCreatedIsTaken()
    {
        _units.SetPlan([Job(1), Job(2)]);
        _planWaits = _createdWaits = true;
        Assert.Equal((Taken.Waits, 0UL), Take());

        _units.AddCreated(Job(9));
        _units.AddCreated(Compute(7));
        Assert.Equal((Taken.Unit, 7UL), Take());
        Assert.Equal((Taken.Waits, 0UL), Take());
        Assert.Equal((1, 2), (_units.CreatedLeft, _units.PlanLeft));

        // A worker of the loading screens takes what the game created, and leaves the plan.
        _createdWaits = false;
        Assert.Equal((Taken.Unit, 9UL), Take());
        Assert.Equal((Taken.Waits, 0UL), Take());

        // Waiting skipped nothing: the plan goes on where it was.
        _planWaits = false;
        Assert.Equal((Taken.Unit, 1UL), Take());
        Assert.Equal((Taken.Unit, 2UL), Take());
        Assert.Equal((Taken.PlanDone, 0UL), Take());
        Assert.Equal((0, 4, 2), (_units.PlanLeft, _units.Count, _units.CreatedCount));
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

    // Which of them it draws nothing tells, so each gets its most likely state before any gets its second. A program whose real
    // states are recorded needs a guess least.
    [Fact]
    public void EveryProgramGetsItsFirstStateBeforeAnyGetsItsSecond()
    {
        _units.AddCreated(Job(1) with { State = 0, CodeSize = 9000, Drawn = true });
        _units.AddCreated(Job(2) with { State = 0, CodeSize = 100 });
        _units.AddCreated(Job(3) with { State = 1, Rank = 1, CodeSize = 100 });
        _units.AddCreated(Job(4) with { State = 1, Rank = 1, CodeSize = 5000 });
        _units.AddCreated(Job(5) with { State = 0, CodeSize = 5000 });
        Assert.Equal([5UL, 2UL, 4UL, 3UL, 1UL], Enumerable.Range(0, 5).Select(_ => Take().Id));
    }

    // The game drew it itself while it waited here, so a guess helps it only for another draw state.
    [Fact]
    public void AProgramTheGameDrewMeanwhileGoesBehindTheOthers()
    {
        _units.AddCreated(Job(1) with { CodeSize = 9000 });
        _units.AddCreated(Job(2) with { CodeSize = 100, Rank = 1 });
        _units.AddCreated(Job(3) with { CodeSize = 100, Drawn = true });
        Assert.Equal(Taken.Unit, _units.Take(static () => false, static () => false, out var drawn));
        Assert.Equal((1UL, false), (drawn.Id, drawn.Drawn));
        _units.PutBack(drawn with { Drawn = true });
        Assert.Equal(3, _units.CreatedLeft);
        Assert.Equal([2UL, 1UL, 3UL], Enumerable.Range(0, 3).Select(_ => Take().Id));
        Assert.Equal((3, 0), (_units.CreatedCount, _units.CreatedLeft));
    }

    // A session learns which draw states are likely while the units of the first ones it saw wait.
    [Fact]
    public void AUnitWhoseStateBecameLikelierMovesUpAndIsTakenOnce()
    {
        _units.AddCreated(Job(1) with { CodeSize = 100 });
        _units.AddCreated(Job(2) with { CodeSize = 9000, Rank = 2 });
        _units.AddCreated(Job(3) with { CodeSize = 5000, Rank = 1 });
        _units.AddCreated(Job(2) with { CodeSize = 9000, Rank = 0 });
        // A worse one changes nothing here: its worker finds out when it takes the unit.
        _units.AddCreated(Job(3) with { CodeSize = 5000, Rank = 5 });
        Assert.Equal((3, 3), (_units.CreatedCount, _units.CreatedLeft));
        Assert.Equal([2UL, 1UL, 3UL], Enumerable.Range(0, 3).Select(_ => Take().Id));
        Assert.Equal(Taken.Nothing, Take().Taken);

        _units.AddCreated(Job(2) with { CodeSize = 9000, Rank = 0 });
        Assert.Equal(Taken.Nothing, Take().Taken);
    }

    // What a title draws of what it creates is what a guess is worth.
    [Theory]
    [InlineData(1, 3000)]
    [InlineData(0.17, 510)]
    [InlineData(0.001, 3)]
    [InlineData(0, 0)]
    [InlineData(1.5, 3000)]
    public void AStartStoresGuessesInTheShareTheTitleDraws(double share, int budget) =>
        Assert.Equal(budget, MetalStaticPrecompile.GuessBudget(share));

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
            while (_units.Take(static () => false, static () => false, out var job) == Taken.Unit)
            {
                seen.Enqueue(job.Id);
            }
        })).ToList();
        workers.ForEach(static worker => worker.Start());
        workers.ForEach(static worker => worker.Join());
        Assert.Equal(Enumerable.Range(1, Units).Select(static id => (ulong)id), seen.Order());
    }
}
