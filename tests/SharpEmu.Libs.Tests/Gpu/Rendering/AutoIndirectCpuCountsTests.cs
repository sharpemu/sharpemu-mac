// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

/// <summary>
/// A non-indexed indirect draw the host sizes from its counts: it resolves its programs once although it is entered twice
/// (SHARPEMU_CARRY_AUTO_DRAW_PROGRAMS, RenderExecutor.ProgramCarry), and not at all when its counts are final and zero
/// (SHARPEMU_SKIP_EMPTY_DRAWS, RenderExecutor.EmptyDraws). Everything else the host sees stays the same.
/// </summary>
[Collection(SchedulingStateCollection.Name)]
public sealed class AutoIndirectCpuCountsTests : IDisposable
{
    private const ulong Records = RecordingRenderHost.MemoryBase + 0x60_0000;
    private RecordingRenderHost _host = null!;
    private FakePipelineProvider _pipelines = null!;
    private RenderExecutor _executor = null!;
    private readonly FatalScope _fatal = new();
    private readonly int _carry = LiveSwitches.CarryAutoDrawPrograms.Value;
    private readonly int _skip = LiveSwitches.SkipEmptyDraws.Value;
    private ConcurrentHost _concurrent = null!;

    public AutoIndirectCpuCountsTests()
    {
        Renew(carry: 1, skip: 1);
        _ = RenderExecutor.TakeEmptyDrawCounters();
        _ = RenderExecutor.TakeProgramCarryCounters();
        _ = RenderExecutor.TakeProgramCarryVerifyCounters();
    }

    public void Dispose()
    {
        Set(_carry, _skip);
        _fatal.Dispose();
    }

    private static void Set(int carry, int skip)
    {
        LiveSwitches.CarryAutoDrawPrograms.SetNow(carry);
        LiveSwitches.SkipEmptyDraws.SetNow(skip);
    }

    // A host and an executor that have seen nothing: two runs are compared from the same start (the host numbers what it
    // prepares, the executor remembers programs).
    private void Renew(int carry, int skip)
    {
        Set(carry, skip);
        _host = new RecordingRenderHost { IndirectDrawArgumentsTaken = false };
        _pipelines = new FakePipelineProvider { Graphics = Programs() };
        _executor = new RenderExecutor(_host, _pipelines);
        _concurrent = new ConcurrentHost(_host);
    }

    private sealed class ConcurrentHost(RecordingRenderHost host) : IConcurrentResolveHost
    {
        public int Resolutions;
        public bool PrefetchedDrawsCrossDispatches => true;
        public void BeginConcurrentResolve() => Resolutions++;
        public object EndConcurrentResolve() => this;
        public bool IsStillCurrent(object assumptions) => true;
        public bool TryReadFinalDrawCounts(ulong address, Span<byte> record) => host.TryReadFinalDrawCounts(address, record);
    }

    private static ulong Record(int index) => Records + ((ulong)index * 16);

    private void Write(int index, uint vertices, uint instances)
    {
        var bytes = new byte[16];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, vertices);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(4), instances);
        _host.WriteGuest(Record(index), bytes);
    }

    private static DrawAutoArguments Indirect(int index) =>
        Auto(uint.MaxValue, source: DrawOffsetSource.IndirectArguments) with { IndirectArgumentsAddress = Record(index) };

    private int Resolutions() => _pipelines.Calls.Count(c => c.StartsWith("get_graphics_programs", StringComparison.Ordinal));

    private static bool Drew(IEnumerable<string> calls) => calls.Any(c => c.StartsWith("draw ", StringComparison.Ordinal));

    // The host calls of the draws of `records` under `banks`, without the questions about a record's owner, which may be
    // asked more or fewer times, and the resolutions they made.
    private (string[] Calls, int Resolutions) Run(RegisterBanks banks, params int[] records)
    {
        _host.Calls.Clear();
        _pipelines.Calls.Clear();
        foreach (var record in records)
        {
            _executor.DrawAuto(7, banks, Indirect(record));
        }

        return ([.. _host.Calls.Where(c => !c.StartsWith("takes_indirect", StringComparison.Ordinal) && !c.StartsWith("indirect_cpu", StringComparison.Ordinal))],
            Resolutions());
    }

    [Fact]
    public void ADrawReadOnTheCpuResolvesItsProgramsOnceAndDrawsTheSame()
    {
        Renew(carry: 0, skip: 0);
        Write(0, 6, 2);
        var banks = Banks();
        var before = Run(banks, 0);
        Assert.Equal(2, before.Resolutions);
        Assert.Equal((0L, 0L), RenderExecutor.TakeProgramCarryCounters());

        Renew(carry: 1, skip: 0);
        Write(0, 6, 2);
        var after = Run(banks, 0);
        Assert.Equal(1, after.Resolutions);
        Assert.True(Drew(after.Calls));
        Assert.Equal(before.Calls, after.Calls);
        Assert.Equal((1L, 0L), RenderExecutor.TakeProgramCarryCounters());
    }

    // The carry is the re-entry's alone: the next draw under the same banks resolves its own programs, also after a
    // re-entry that found nothing to draw and so consumed nothing.
    [Theory]
    [InlineData(6u)]
    [InlineData(0u)]
    public void TheCarryDoesNotReachTheNextDraw(uint vertices)
    {
        Set(carry: 1, skip: 0);
        Write(0, vertices, 1);
        var banks = Banks();
        Run(banks, 0);
        _executor.DrawAuto(8, banks, Auto(3));
        Assert.Equal(2, Resolutions());
    }

    [Fact]
    public void AProgramStateThatMovedResolvesAgain()
    {
        Set(carry: 1, skip: 0);
        Write(0, 6, 1);
        _pipelines.BeforeGraphicsResolve = _ => _pipelines.ProgramState = _pipelines.ProgramState with
        {
            ContentEpoch = _pipelines.ProgramState.ContentEpoch + 1,
        };
        Assert.Equal(2, Run(Banks(), 0).Resolutions);
        Assert.Equal((0L, 1L), RenderExecutor.TakeProgramCarryCounters());
    }

    [Fact]
    public void VerifyResolvesTheCarriedProgramsAgainAndCompares()
    {
        Set(carry: 2, skip: 0);
        Write(0, 6, 1);
        Assert.Equal(2, Run(Banks(), 0).Resolutions);
        Assert.Equal((1L, 0L), RenderExecutor.TakeProgramCarryVerifyCounters());

        // The second resolution of this draw gives another program.
        var resolved = 0;
        _pipelines.BeforeGraphicsResolve = _ =>
        {
            if (++resolved == 2) _pipelines.Graphics = Programs(vertexBuffers: [new VertexInputBuffer(VertexBase, 16, 4)]);
        };
        Run(Banks(), 0);
        Assert.Equal((0L, 1L), RenderExecutor.TakeProgramCarryVerifyCounters());
    }

    // {vertex count, instance count}. The first empty draw of a program resolves it as before; the ones after it resolve
    // nothing, and the host sees the same calls either way.
    [Theory]
    [InlineData(0u, 1u)]
    [InlineData(6u, 0u)]
    [InlineData(0u, 0u)]
    public void AnEmptyDrawOfAProgramSeenBeforeResolvesNothingAndLeavesTheSameCalls(uint vertices, uint instances)
    {
        var banks = Banks();
        Renew(carry: 1, skip: 0);
        Write(0, vertices, instances);
        Write(1, 6, 2);
        var before = Run(banks, 0, 0, 1, 0);
        Assert.Equal(4, before.Resolutions);

        Renew(carry: 1, skip: 1);
        Write(0, vertices, instances);
        Write(1, 6, 2);
        var after = Run(banks, 0, 0, 1, 0);
        // The program is new to this executor: the first draw resolves, the drawn one too, the other two do not.
        Assert.Equal(2, after.Resolutions);
        Assert.Equal(before.Calls, after.Calls);
        Assert.Equal((2L, 0L, 0L, 0L), RenderExecutor.TakeEmptyDrawCounters());
    }

    // GPU work may still write the record: a zero in memory now says nothing about the draw.
    [Fact]
    public void ARecordTheGpuMayStillWriteIsNotTakenForEmpty()
    {
        Write(0, 6, 1);
        Write(1, 0, 1);
        var banks = Banks();
        Run(banks, 0);
        _host.DrawCountsAreFinal = false;
        _host.IndirectDrawArgumentsTaken = true;
        var pending = Run(banks, 1);
        Assert.Equal(1, pending.Resolutions);
        Assert.Contains(pending.Calls, c => c.StartsWith("draw_indirect", StringComparison.Ordinal));
        Assert.Equal((0L, 0L, 0L, 0L), RenderExecutor.TakeEmptyDrawCounters());
    }

    // A draw whose counts stay with the GPU teaches nothing, so an empty one of its program is drawn as before.
    [Fact]
    public void AProgramWhoseCountsTheGpuReadsIsNotSkipped()
    {
        _host.IndirectDrawArgumentsTaken = true;
        Write(0, 6, 1);
        Write(1, 0, 1);
        var banks = Banks();
        var calls = Run(banks, 0, 1);
        Assert.Equal(2, calls.Resolutions);
        Assert.Equal(2, calls.Calls.Count(c => c.StartsWith("draw_indirect", StringComparison.Ordinal)));
    }

    // Another program (another address, or a header registered since) is not the one learned.
    [Fact]
    public void WhatWasLearnedHoldsForThoseProgramsAndRegistrationsOnly()
    {
        Write(0, 0, 1);
        var banks = Banks();
        Run(banks, 0);
        Assert.True(_executor.ReadsCountsOnCpu(banks));
        var other = Banks();
        other.Shader.Vertex.ExportAddress += 0x100;
        Assert.False(_executor.ReadsCountsOnCpu(other));
        _pipelines.ProgramState = _pipelines.ProgramState with { Registrations = _pipelines.ProgramState.Registrations + 1 };
        Assert.False(_executor.ReadsCountsOnCpu(banks));
        Assert.Equal(1, Run(banks, 0).Resolutions);
        Assert.Equal(0, Run(banks, 0).Resolutions);
    }

    [Fact]
    public void VerifyRunsTheFullPathAndCountsWhatItFound()
    {
        Set(carry: 1, skip: 2);
        Write(0, 0, 1);
        var banks = Banks();
        Run(banks, 0);
        Assert.Equal((0L, 0L, 0L, 0L), RenderExecutor.TakeEmptyDrawCounters());
        Assert.Equal(1, Run(banks, 0).Resolutions);
        Assert.Equal((0L, 1L, 0L, 0L), RenderExecutor.TakeEmptyDrawCounters());

        // The counts change between the question and the full path's read of them.
        _host.BeforeGuestRead = _ => Write(0, 6, 1);
        Assert.True(Drew(Run(banks, 0).Calls));
        _host.BeforeGuestRead = null;
        Assert.Equal((0L, 0L, 1L, 0L), RenderExecutor.TakeEmptyDrawCounters());

        // The full path leaves the counts to the GPU: seen as the next draw begins.
        Write(0, 0, 1);
        _host.IndirectDrawArgumentsTaken = true;
        Run(banks, 0);
        _executor.DrawAuto(8, banks, Auto(3));
        Assert.Equal((0L, 0L, 0L, 1L), RenderExecutor.TakeEmptyDrawCounters());
    }

    // The resolving thread.
    private ParallelProgramPrefetch Prefetch()
    {
        var prefetch = new ParallelProgramPrefetch(_executor, _host, _concurrent, allowCallerResolution: false);
        _executor.Prefetch = prefetch;
        return prefetch;
    }

    [Fact]
    public void AnEmptyDrawsJobResolvesNothingAndItsDrawAsksForNothing()
    {
        Write(0, 6, 1);
        Write(1, 0, 1);
        var banks = Banks();
        Run(banks, 0);
        using var prefetch = Prefetch();
        var snapshot = banks.Snapshot();
        var job = prefetch.SubmitDrawAhead(snapshot, 0, 0, countsAddress: Record(1));
        prefetch.WaitIdle();
        Assert.Equal((3, 0), (job.State, _concurrent.Resolutions));
        prefetch.Current = job;
        Assert.Equal(0, Run(snapshot, 1).Resolutions);
        Assert.Null(prefetch.Current);
        Assert.Equal((1L, 0L), prefetch.TakeEmptyJobCounters());
    }

    // The record was written between the resolving thread's look and the draw: the draw resolves its own programs.
    [Fact]
    public void ADrawWhoseCountsCameAfterItsJobResolvesItself()
    {
        Write(0, 6, 1);
        Write(1, 0, 1);
        var banks = Banks();
        Run(banks, 0);
        using var prefetch = Prefetch();
        var snapshot = banks.Snapshot();
        var job = prefetch.SubmitDrawAhead(snapshot, 0, 0, countsAddress: Record(1));
        prefetch.WaitIdle();
        Write(1, 6, 1);
        prefetch.Current = job;
        var ran = Run(snapshot, 1);
        Assert.Equal(1, ran.Resolutions);
        Assert.True(Drew(ran.Calls));
        Assert.Equal((1L, 1L), prefetch.TakeEmptyJobCounters());
    }

    // A draw that draws nothing between two that draw. Its job resolves nothing; marked a delta of the first, it leaves the
    // first's programs as the base of the third, which is resolved as their delta (SHARPEMU_RESOLVE_DELTA_RECORDS). With the
    // switch off it ends the chain, and the third is resolved as any other draw. One record, rewritten between the jobs, so
    // that the three are marked alike under both values.
    [Theory]
    [InlineData(1)]
    [InlineData(0)]
    public void AnEmptyDrawsJobLeavesItsBaseToTheDrawAfterIt(int records)
    {
        var (mode, before) = (ResolveDelta.Mode, LiveSwitches.ResolveDeltaRecords.Value);
        ResolveDelta.Mode = ResolveDelta.DeltaMode.On;
        LiveSwitches.ResolveDeltaRecords.SetNow(records);
        _ = ResolveDelta.TakeReport();
        try
        {
            Write(0, 6, 1);
            Write(1, 6, 1);
            var banks = Banks();
            Run(banks, 0);
            var delta = Programs();
            _pipelines.Delta = (_, last) =>
            {
                Assert.Same(_pipelines.Graphics, last.Programs);
                return delta;
            };
            using var prefetch = Prefetch();
            var source = new DrawJobSource(new object(), 7);
            ParallelProgramPrefetch.Job Draw()
            {
                banks.MarkWritten(1u << (int)RegisterStamp.PixelUserData);
                // Not the parameterless form, which may hand out the last snapshot again, stamps and all.
                var job = prefetch.SubmitDrawAhead(banks.Snapshot(null), 0, 0, countsAddress: Record(1), source: source);
                prefetch.WaitIdle();
                return job;
            }

            var first = Draw();
            Write(1, 0, 1);
            var empty = Draw();
            Write(1, 6, 1);
            var third = Draw();

            Assert.Equal((1, 3, 1), (first.State, empty.State, third.State));
            Assert.Equal((first.Index, empty.Index), (empty.DeltaOf, third.DeltaOf));
            Assert.Same(_pipelines.Graphics, first.Programs);
            var report = ResolveDelta.TakeReport();
            if (records == 1)
            {
                // Asked once, with the first draw's programs under the empty draw's index.
                Assert.Same(delta, third.Programs);
                Assert.Equal([empty.Index], _pipelines.DeltasAsked);
                Assert.Contains("marked=2,taken=1,unchanged=0,empty_kept=1,", report);
                Assert.Contains("unresolved=0,", report);
            }
            else
            {
                Assert.Same(_pipelines.Graphics, third.Programs);
                Assert.Empty(_pipelines.DeltasAsked);
                Assert.Contains("marked=2,taken=0,unchanged=0,empty_kept=0,", report);
                Assert.Contains("unresolved=1,", report);
            }
        }
        finally
        {
            ResolveDelta.Mode = mode;
            LiveSwitches.ResolveDeltaRecords.SetNow(before);
        }
    }

    // An empty draw that is no delta of the base (another register bank moved) leaves none: the draw after it, a delta of
    // the empty one, has nothing to be resolved from.
    [Fact]
    public void AnEmptyDrawThatIsNoDeltaOfTheBaseLeavesNone()
    {
        var mode = ResolveDelta.Mode;
        ResolveDelta.Mode = ResolveDelta.DeltaMode.On;
        _ = ResolveDelta.TakeReport();
        try
        {
            Write(0, 6, 1);
            Write(1, 6, 1);
            var banks = Banks();
            Run(banks, 0);
            _pipelines.Delta = (_, _) => throw new InvalidOperationException("no base to ask a delta of");
            using var prefetch = Prefetch();
            var source = new DrawJobSource(new object(), 7);
            ParallelProgramPrefetch.Job Draw(RegisterStamp moved)
            {
                banks.MarkWritten(1u << (int)moved);
                // Not the parameterless form, which may hand out the last snapshot again, stamps and all.
                var job = prefetch.SubmitDrawAhead(banks.Snapshot(null), 0, 0, countsAddress: Record(1), source: source);
                prefetch.WaitIdle();
                return job;
            }

            var first = Draw(RegisterStamp.PixelUserData);
            Write(1, 0, 1);
            var empty = Draw(RegisterStamp.ContextDynamic);
            Write(1, 6, 1);
            var third = Draw(RegisterStamp.PixelUserData);

            Assert.Equal((-1L, empty.Index), (empty.DeltaOf, third.DeltaOf));
            Assert.Equal((1, 3, 1), (first.State, empty.State, third.State));
            Assert.Same(_pipelines.Graphics, third.Programs);
            var report = ResolveDelta.TakeReport();
            Assert.Contains("empty_kept=0,", report);
            Assert.Contains("unresolved=1,", report);
        }
        finally
        {
            ResolveDelta.Mode = mode;
        }
    }

    // With two resolving threads the draw before an empty one may have been resolved by the other: the programs this thread
    // holds are an older draw's and stand for nothing, so the draw after the empty one is resolved as any other.
    [Fact]
    public void AnEmptyDrawWhoseBaseAnotherShardResolvedLeavesNone()
    {
        var (mode, before) = (ResolveDelta.Mode, LiveSwitches.ResolveDeltaRecords.Value);
        ResolveDelta.Mode = ResolveDelta.DeltaMode.On;
        LiveSwitches.ResolveDeltaRecords.SetNow(1);
        _ = ResolveDelta.TakeReport();
        try
        {
            Write(0, 6, 1);
            Write(1, 6, 1);
            var banks = Banks();
            Run(banks, 0);
            _pipelines.ResolveShardCount = 2;
            var shard = 1;
            _pipelines.ShardOf = (_, _) => Volatile.Read(ref shard);
            _pipelines.Delta = (_, _) => throw new InvalidOperationException("no base to ask a delta of");
            using var prefetch = Prefetch();
            var source = new DrawJobSource(new object(), 7);
            ParallelProgramPrefetch.Job Draw(int on)
            {
                Volatile.Write(ref shard, on);
                banks.MarkWritten(1u << (int)RegisterStamp.PixelUserData);
                // Not the parameterless form, which may hand out the last snapshot again, stamps and all.
                var job = prefetch.SubmitDrawAhead(banks.Snapshot(null), 0, 0, countsAddress: Record(1), source: source);
                prefetch.WaitIdle();
                return job;
            }

            var older = Draw(1);
            // The other thread's: it has no base of its own and resolves in full.
            var first = Draw(0);
            Write(1, 0, 1);
            var empty = Draw(1);
            Write(1, 6, 1);
            var third = Draw(1);

            Assert.Equal((older.Index, first.Index, empty.Index), (first.DeltaOf, empty.DeltaOf, third.DeltaOf));
            Assert.Equal((1, 1, 3, 1), (older.State, first.State, empty.State, third.State));
            Assert.Same(_pipelines.Graphics, third.Programs);
            Assert.Empty(_pipelines.DeltasAsked);
            var report = ResolveDelta.TakeReport();
            Assert.Contains("marked=3,taken=0,unchanged=0,empty_kept=0,", report);
            Assert.Contains("refused_by=(base=1,unresolved=1,", report);
        }
        finally
        {
            ResolveDelta.Mode = mode;
            LiveSwitches.ResolveDeltaRecords.SetNow(before);
        }
    }

    // {the job, whether it is left without programs}: not while a dispatch ahead of the draw has yet to run, not while the
    // GPU may still write the record, not for a program never seen, not with the switch off or on verify, and not for counts
    // that are not zero.
    [Theory]
    [InlineData("plain", true)]
    [InlineData("ahead of a dispatch", false)]
    [InlineData("pending", false)]
    [InlineData("new program", false)]
    [InlineData("off", false)]
    [InlineData("verify", false)]
    [InlineData("counts", false)]
    [InlineData("no record", false)]
    public void AJobIsLeftWithoutProgramsOnlyWhenItsDrawWillFindTheSame(string what, bool left)
    {
        Write(0, 6, 1);
        Write(1, what == "counts" ? 6u : 0u, 1);
        var banks = Banks();
        if (what != "new program") Run(banks, 0);
        _host.DrawCountsAreFinal = what != "pending";
        Set(1, what switch { "off" => 0, "verify" => 2, _ => 1 });
        using var prefetch = Prefetch();
        var job = prefetch.SubmitDrawAhead(banks.Snapshot(), 0, what == "ahead of a dispatch" ? 1 : 0,
            countsAddress: what == "no record" ? 0 : Record(1));
        prefetch.WaitIdle();
        Assert.Equal(left ? 3 : 1, job.State);
        Assert.Equal(left ? 0 : 1, _concurrent.Resolutions);
    }
}
