// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Scheduling;
using WorkerScratch = SharpEmu.ShaderCompiler.WorkerScratch;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>Where a draw's job comes from: the queue's state and the submission. None (default) is never a delta or its base.</summary>
public readonly record struct DrawJobSource(object? Queue, ulong SubmitId);

public sealed partial class ParallelProgramPrefetch
{
    // The draw job submitted last, for the next one (SHARPEMU_RESOLVE_DELTA). The command thread's alone, and by value: jobs
    // and snapshots are used again (StreamObjects). A draw that is expected to repeat submits no job and leaves it as it is.
    private struct SubmittedDraw
    {
        // Job.Index, or -1.
        internal long Index;
        internal DrawDelta.SnapshotCopy Registers;
        internal DrawJobSource Source;
        internal bool Indexed;
        internal int StartInstanceUserData;
        internal ulong CountsAddress;
    }

    private SubmittedDraw _lastDraw = new() { Index = -1 };

    // The index of the job this one is a delta of, or -1 with the reason counted (resolve_delta=(..,unmarked_by=(..))).
    private long DeltaOf(Job job, in DrawJobSource source)
    {
        if (ResolveDelta.Mode == ResolveDelta.DeltaMode.Off)
        {
            return -1;
        }

        var unmarked = WhyNoDeltaOf(job, in source);
        if (unmarked != ResolveDeltaUnmarked.Count)
        {
            ResolveDelta.NoteUnmarked(unmarked);
            return -1;
        }

        ResolveDelta.NoteMarked();
        return _lastDraw.Index;
    }

    private ResolveDeltaUnmarked WhyNoDeltaOf(Job job, in DrawJobSource source) =>
        _lastDraw.Index < 0 ? ResolveDeltaUnmarked.First
        : source.Queue is null ? ResolveDeltaUnmarked.NoSource
        : !ReferenceEquals(source.Queue, _lastDraw.Source.Queue) ? ResolveDeltaUnmarked.Queue
        : source.SubmitId != _lastDraw.Source.SubmitId ? ResolveDeltaUnmarked.Submit
        : job.Indexed != _lastDraw.Indexed ? ResolveDeltaUnmarked.Indexed
        : job.StartInstanceUserData != _lastDraw.StartInstanceUserData ? ResolveDeltaUnmarked.StartInstance
        : CountsRecordsApart(job.CountsAddress, _lastDraw.CountsAddress) ? ResolveDeltaUnmarked.CountsAddress
        : !DrawDelta.OnlyUserDataMoved(_lastDraw.Registers.MovedIn(job.Banks)) ? ResolveDeltaUnmarked.Banks
        : ResolveDeltaUnmarked.Count;

    // The record of a non-indexed indirect draw (Job.CountsAddress) is read for its counts alone, by DrawsNothing and by the
    // draw: no program, input or binding is resolved from it. So two such draws are a delta whatever their records; a draw
    // with a record and one without are kept apart, as two kinds of draw (SHARPEMU_RESOLVE_DELTA_RECORDS; 0: another record
    // is no delta).
    private static bool CountsRecordsApart(ulong address, ulong last) =>
        LiveSwitches.ResolveDeltaRecords.Value == 1 ? (address != 0) != (last != 0) : address != last;

    // The job of a draw that draws nothing resolves no programs. Marked a delta of the shard's base, its registers are the
    // base's but for the user data, and so are those of a draw marked a delta of it: the base stands for it, and that draw
    // is resolved from the base. Otherwise the base is none.
    private void KeepBaseOverEmptyDraw(Job job)
    {
        var last = _shards[job.Shard].Last;
        if (LiveSwitches.ResolveDeltaRecords.Value == 1 && ResolveDelta.Mode != ResolveDelta.DeltaMode.Off && job.DeltaOf >= 0 &&
            last.Index == job.DeltaOf && last.Programs is not null)
        {
            last.StandFor(job.Index);
            ResolveDelta.NoteEmptyKept();
            return;
        }

        last.KeepNone(job.Index);
    }

    private void RememberDraw(Job job, in DrawJobSource source)
    {
        if (source.Queue is null || ResolveDelta.Mode == ResolveDelta.DeltaMode.Off)
        {
            _lastDraw = new() { Index = -1 };
            return;
        }

        _lastDraw.Index = job.Index;
        _lastDraw.Registers = new DrawDelta.SnapshotCopy(job.Banks);
        _lastDraw.Source = source;
        _lastDraw.Indexed = job.Indexed;
        _lastDraw.StartInstanceUserData = job.StartInstanceUserData;
        _lastDraw.CountsAddress = job.CountsAddress;
    }

    // The job's programs from those of the job it is a delta of, which this shard resolved last; else false with the reason
    // counted, and the job is resolved as any other. Sets the job's inputs and programs. job.ProgramState is already read.
    private bool TryResolveDelta(Job job, ResolveDeltaBase last)
    {
        var refusal = last.Index != job.DeltaOf ? ResolveDeltaRefusal.Base
            : last.Programs is null ? ResolveDeltaRefusal.Unresolved
            : last.State != job.ProgramState ? ResolveDeltaRefusal.ProgramState
            : ResolveDeltaRefusal.Count;
        if (refusal != ResolveDeltaRefusal.Count)
        {
            ResolveDelta.NoteRefused(refusal);
            return false;
        }

        GraphicsPrograms? programs;
        try
        {
            programs = _executor.TryResolveGraphicsDelta(job.Banks, last, out refusal);
        }
        catch (Exception exception) when (exception is GpuFatal.AbandonedWorkException or SerialResolveRequiredException)
        {
            // The usual resolution makes the read again, and is abandoned for it or finds another way.
            programs = null;
            refusal = ResolveDeltaRefusal.Abandoned;
        }

        if (programs is null)
        {
            ResolveDelta.NoteRefused(refusal);
            return false;
        }

        ResolveDelta.NoteTaken(unchanged: ReferenceEquals(programs, last.Programs));
        // What ProgramInputsOf derives is read from the context and user config registers, the pixel program's address and
        // whether the job is indexed, all of which the mark holds equal. It reads no user data word.
        job.Inputs = last.Inputs;
        if (ResolveDelta.Mode == ResolveDelta.DeltaMode.Verify)
        {
            job.Inputs = InputsOf(job);
            if (!job.Inputs.Equals(last.Inputs))
            {
                throw GpuFatal.VerifyFailed($"[GPU][RESOLVE_DELTA] verify mismatch field=inputs job={job.Index} base={last.Name}.");
            }

            programs = _executor.VerifyGraphicsDelta(job.Banks, last, programs, in job.Inputs);
        }

        ShaderPipelineCache.t_resolvePath = ShaderPipelineCache.ResolvePath.DrawDelta;
        job.Programs = programs;
        return true;
    }

    private GraphicsProgramInputs InputsOf(Job job) =>
        RenderExecutor.ProgramInputsOf(job.Banks, _host.FormatSupport, WorkerScratch.Enabled ? _fatal : _host.Fatal, job.Indexed,
            job.StartInstanceUserData, _host.SupportsShaderStencilExport, _host.TakesSampleLocationsPerDraw);
}
