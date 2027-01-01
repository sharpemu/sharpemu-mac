// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.Libs.Gpu.Rendering;

// A buffer a metadata clear candidate writes or reads, as the resolver decoded it.
internal readonly record struct MetadataClearProbe(ulong Address, ulong Bytes, uint Records, uint Stride, bool Written, bool Read);

// A bounded fill a host may take in place of the kernel: DCC metadata when every pattern word is
// the value, otherwise a whole image cleared to the pattern (an RGBA16F colour is two words).
internal struct KernelFillCandidate
{
    [System.Runtime.CompilerServices.InlineArray(8)]
    public struct PatternWords
    {
        private uint _element0;
    }

    public ulong Address;
    public ulong Size;
    public uint Value;
    public bool Uniform;
    public int PatternLength;
    public PatternWords Pattern;
}

// A dispatch that stores one value at every texel of a region that starts at the first: the threads it runs along each
// axis (an axis the image does not have runs the same texels again) and the four components as the shader holds them.
public readonly record struct ImageFillCandidate(
    uint Width, uint Height, uint Layers, uint Component0, uint Component1, uint Component2, uint Component3);

// The dispatches suspended on their pipeline, by submission: a submission runs its packets in
// order, so the next dispatch it reaches is the one that suspended. The address and the indirect
// arguments make sure of it; the retry itself checks everything else it read. Used only by a
// dispatch recorded at once, on the thread that resolved it.
internal sealed class ComputeDispatchSuspensions
{
    private readonly Dictionary<ulong, (ulong Address, ulong IndirectArguments, ComputeProgramRetry Retry)> _suspended = [];
    private ComputeProgramRetry? _spare;

    // The retry of this dispatch, or an empty one that logs what the preparation reads. The
    // empty one is reused by every dispatch that does not suspend; one that does keeps it.
    public ComputeProgramRetry Take(ulong submitId, ulong address, ulong indirectArguments)
    {
        if (_suspended.Remove(submitId, out var suspended) &&
            suspended.Address == address && suspended.IndirectArguments == indirectArguments)
        {
            return suspended.Retry;
        }

        var retry = _spare ??= new ComputeProgramRetry();
        retry.Reset();
        return retry;
    }

    public void Keep(ulong submitId, ulong address, ulong indirectArguments, ComputeProgramRetry? retry)
    {
        if (retry is null)
        {
            return;
        }

        if (_suspended.Count >= 64)
        {
            // Submissions that never came back (a queue torn down mid-wait) are not kept for ever.
            _suspended.Clear();
        }

        _suspended[submitId] = (address, indirectArguments, retry);
        if (ReferenceEquals(retry, _spare))
        {
            _spare = null;
        }
    }
}

internal sealed partial class RenderRecorder
{
    private ComputeProgram? _keptComputeProgram;
    private PipelineHandle _keptComputePipeline;
    private DispatchChain? _dispatchChain;

    // Each program and surface it was taken to clear, reported once.
    private readonly HashSet<(ulong Hash, ulong Address)> _loggedMetadataClears = new();

    // Each program and HTILE surface NoteHtileStores reported, once.
    private readonly HashSet<(ulong Hash, ulong Address)> _loggedHtileStores = new();

    // Told when a dispatch is consumed by a host fill or copy, and which (ParallelProgramPrefetch.NoteDispatchEffect).
    public Action<DispatchEffectKind>? DispatchEffect { get; set; }

    public void Record(ResolvedDispatch record)
    {
        try
        {
            RecordDispatch(record);
        }
        finally
        {
            _pendingWrites?.Release(record.Sequence);
            if (_returnsRecords)
            {
                _pool.Return(record);
            }
        }
    }

    // The stream ordered a dispatch after the ones before it (no mark), and none has been recorded since: a dispatch that
    // runs nothing (no groups, no program) or that the host consumes leaves its order to the next one recorded, whatever
    // the mark of that one says.
    private bool _dispatchOrderOwed;

    // The mark the dispatch is recorded with.
    private bool TakeOverlapMark(ResolvedDispatch record)
    {
        var mayOverlap = record.MayOverlap && !_dispatchOrderOwed;
        _dispatchOrderOwed = false;
        return mayOverlap;
    }

    private void RecordDispatch(ResolvedDispatch record)
    {
        _dispatchOrderOwed |= !record.MayOverlap;
        if (!record.HostPrepared)
        {
            if (!_host.IsRecording)
            {
                throw _host.Fatal("A dispatch has no recording command buffer.");
            }

            _host.RunPendingOperations();
            SetDebugInformation(in record.Debug);
        }

        if (record.Skipped)
        {
            return;
        }

        var computeProgram = record.Program;
        if (computeProgram.ImageCopy is { } copy)
        {
            if (_host.TryCopyImage(copy.Source, copy.Destination))
            {
                _host.ResetBindings();
                return;
            }

            computeProgram = copy.Fallback();
            record.Program = computeProgram;
            if (!computeProgram.Available || computeProgram.Consumed)
            {
                return;
            }
        }

        var input = computeProgram.Input;
        var program = input.StageRef.Program!;
        var shader = record.ShaderAddress;
        if (DiagnosticComputeSkip.Matches(program.Hash, input.StageRef.ShaderBase))
        {
            _host.ResetBindings();
            return;
        }

        // A program whose LDS is in device memory binds slots for its groups and runs them in chunks of that many: a
        // dispatch that needs more chunks than one records runs nothing, decided before it reserves slots or anything of it
        // is consumed or runs (the executor rejects such a dispatch before it decodes it; RenderExecutor.NeedsTooManySpillChunks).
        var spill = default(((uint X, uint Y, uint Z) Groups, uint Slots));
        if (program.SpillsLocalDataShare &&
            LocalDataShareSpillGroups(record, input) is var spillGroups and (not 0, not 0, not 0))
        {
            var groupCount = ShaderCompiler.LocalDataShareSpill.GroupCount(spillGroups.X, spillGroups.Y, spillGroups.Z);
            var slots = ShaderCompiler.LocalDataShareSpill.Slots(groupCount, _host.LocalDataShareSpillCapacity);
            if (ShaderCompiler.LocalDataShareSpill.ChunkCount(spillGroups.X, spillGroups.Y, spillGroups.Z, slots) is var chunks &&
                chunks > ShaderCompiler.LocalDataShareSpill.MaxChunks)
            {
                WarnLocalDataShareSpill($"groups {spillGroups.X}x{spillGroups.Y}x{spillGroups.Z} need {chunks} chunks of {slots} slots, " +
                    $"past {ShaderCompiler.LocalDataShareSpill.MaxChunks}, and run nothing: shader=0x{record.ShaderAddress:X16}");
                _host.ResetBindings();
                return;
            }

            spill = (spillGroups, _host.ReserveLocalDataShareSpill(groupCount));
        }

        if (record.IndirectArgumentsAddress == 0 && !record.Retried)
        {
            // A dispatch that writes its fetched indirect arguments back is never consumed: the host stand-ins write
            // nothing there. A large linear copy is offered only to a host that takes those (TakesLargeWordCopies).
            // Nor is one resolved with constants the host has yet to check: only a dispatch can be checked.
            var offered = !record.WritesFetchedArguments && !_host.ReadsConstantsAhead && (!record.DeviceCopy || _host.TakesLargeWordCopies);
            if (_host.OwesStoresBeforePreparation && offered)
            {
                LandOwedStoresBeforeConsume(record);
            }

            bool consumed;
            DispatchEffectKind effect;
            using (RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DispatchConsume))
            {
                string? disposition = null;
                effect = DispatchEffectKind.Unknown;
                consumed = offered && TryConsume(record, program, out disposition, out effect);
                if (consumed)
                {
                    RenderExecutor.TraceFrameDispatch(_host, disposition!, shader, program.Hash, record.GroupsX, record.GroupsY, record.GroupsZ, 0);
                }
            }

            if (RenderPhaseProfile.Enabled)
            {
                var kinds = (record.MetadataClearCount != 0 ? 1 : 0) | (record.ConstantFill is not null ? 2 : 0) | (record.BoundedFill is not null ? 4 : 0) |
                    (record.BoundedCopy is not null ? 8 : 0) | (record.ImageClear is not null ? 16 : 0) | (record.ImageFill is not null ? 32 : 0);
                if (kinds != 0)
                {
                    Diagnostics.DispatchRunTally.NoteConsume(program.Hash, kinds, consumed);
                }
            }

            if (consumed)
            {
                // A host fill or copy in its place: a dispatch resolved ahead of it does not stand (ParallelProgramPrefetch).
                DispatchEffect?.Invoke(effect);
                _host.ResetBindings();
                return;
            }
        }

        NoteHtileStores(input);
        NoteHtileFills(record);

        if (record.IndirectArgumentsAddress == 0 && (record.GroupsX == 0 || record.GroupsY == 0 || record.GroupsZ == 0))
        {
            if (RenderTrace.Enabled && RenderTrace.ZeroDispatch())
            {
                RenderTrace.Write($"Skipping a zero-sized dispatch: groups={record.GroupsX}x{record.GroupsY}x{record.GroupsZ} shader=0x{shader:X16}");
            }

            _host.ResetBindings();
            return;
        }

        // A suspended dispatch would run again without the constants the host has to check with it.
        var suspendable = record.Suspensions is not null && _host.SupportsPipelineSuspend && !_host.ReadsConstantsAhead;
        if (!suspendable)
        {
            // The dispatch will wait for its pipeline below; its program's compile is waited
            // for here instead, before the preparation opens.
            _host.AwaitProgramsBeforePreparation(computeProgram.Program, default);
        }

        // A suspended dispatch reaches these again when it runs: the host calls must take a repeat.
        NoteWholeWrites(record);
        var mirrors = record.DeviceCopy && record.BoundedCopy is { } mirrored &&
            _host.MirrorsDeviceCopy(mirrored.Destination, mirrored.Source, mirrored.Words * sizeof(uint));
        ReleaseFragmentWrites();
        _host.EndRendering("dispatch");
        if (record.MaskedHtileClear is { } pendingHtile)
            _host.PrepareMaskedHtileDepthClear(pendingHtile.Address, pendingHtile.Size);
        if (program.UsesDeviceAddresses)
        {
            _host.BeforeDeviceAddressPreparation([input.StageRef]);
        }

        if (_host.OwesStoresBeforePreparation)
        {
            // The indirect arguments, 3 dwords as the host reads them, and the stage's resources.
            ReadOnlySpan<(ulong, ulong)> arguments = record.IndirectArgumentsAddress != 0
                ? [(record.IndirectArgumentsAddress, 3 * sizeof(uint))]
                : [];
            _host.LandOwedStoresBeforePreparation([input.StageRef], arguments);
        }

        using (_host.BeginPreparation())
        {
            // The host may compile this program off the command-stream thread and report that
            // the pipeline is not ready yet. The dispatch waits for it rather than being
            // dropped: a guest that does not replay a one-shot dispatch deadlocks, because
            // the dispatch can feed a label a later packet waits on. Asking again keeps the
            // wait outside the pipeline cache's lock, so other queues can create their own
            // pipelines while this program compiles.
            PipelineHandle pipeline;
            if (ReferenceEquals(computeProgram, _keptComputeProgram))
            {
                pipeline = _keptComputePipeline;
            }
            else
            {
                using (RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DispatchPipeline))
                {
                    if (suspendable)
                    {
                        // The packet suspends and runs again when the compile finishes, so the
                        // command stream can serve its other queues in the meantime. Nothing
                        // before this point has touched the host's recording, so leaving now is clean.
                        if (!_pipelines.TryCreateComputePipeline(input, computeProgram.Program, out pipeline))
                        {
                            record.Suspensions!.Keep(record.SubmitId, shader, record.PacketIndirectArgumentsAddress, record.Retry);
                            _host.NotePipelineNotReady();
                            RenderExecutor.TraceFrameDispatch(_host, "suspended", shader, program.Hash, record.GroupsX, record.GroupsY, record.GroupsZ,
                                record.IndirectArgumentsAddress);
                            return;
                        }
                    }
                    else
                    {
                        if (!_pipelines.TryCreateComputePipeline(input, computeProgram.Program, out pipeline))
                        {
                            using var waitScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.ComputePipelineWait);
                            // The stream waits for a pipeline build: the guest clock stands still (GuestClockHold), and
                            // the draw waits for a host compile (HostCompileStall). One wait, however often it polls.
                            using var clockHold = SharpEmu.HLE.GuestClockHold.Scope.Begin();
                            using var stall = HostCompileStall.Shared.Begin();
                            do
                            {
                                var completion = _pipelines.GetComputePipelineCompletion(computeProgram.Program);
                                if (completion is null)
                                {
                                    Thread.Sleep(1);
                                }
                                else
                                {
                                    _host.WaitForComputePipeline(computeProgram.Program, completion);
                                    completion.GetAwaiter().GetResult();
                                }
                            }
                            while (!_pipelines.TryCreateComputePipeline(input, computeProgram.Program, out pipeline));
                        }
                    }
                }

                _keptComputeProgram = computeProgram;
                _keptComputePipeline = pipeline;
            }

            if (DispatchCensusOn)
            {
                NoteDispatchCensus(record, input.StageRef);
            }

            if (!TryReplayDispatch(record, computeProgram, input, in pipeline))
            {
                RecordPreparedDispatch(record, computeProgram, input, program, in pipeline, spill.Groups, spill.Slots);
            }
        }

        if (record.BoundedCopy is { } wordCopy)
        {
            _host.NoteGpuWordCopy(wordCopy.Destination, wordCopy.Words * sizeof(uint));
            if (mirrors) _host.MirrorDeviceCopy(wordCopy.Destination, wordCopy.Source, wordCopy.Words * sizeof(uint));
        }

        // AGC clears a depth surface's HTile with a masked fill that zeroes every tile's ZMask in place (Ghost of Yotei's
        // shadow maps, cs 0xB25B01FF1361E795; RenderExecutor.DecodeHtileDepthClear). The kernel ran, and the host records
        // the clear for the next bind of the depth target when the buffer covers a registered HTile. After the dispatch:
        // its own store is what NoteHtileStores reports, and that ends a clear recorded before it.
        if (record.HtileDepthClear is { } rewritten)
        {
            _ = _host.ClearRewrittenHtile(rewritten.Address, rewritten.Size);
        }

        if (record.MaskedHtileClear is { } htile)
            _host.NoteMaskedHtileDepthClear(htile.Address, htile.Size, htile.Depth, htile.Stencil);

        _host.ResetBindings();
    }

    private void RecordPreparedDispatch(ResolvedDispatch record, ComputeProgram computeProgram, ComputeInputInfo input, ShaderProgramInfo program,
        in PipelineHandle pipeline, (uint X, uint Y, uint Z) spillGroups, uint spillSlots)
    {
        _dispatchReplayValid = false;
        _host.TraceComputeInputs(input.StageRef, record.IndirectArgumentsAddress, record.GroupsX, record.GroupsY, record.GroupsZ);
        {
            // The indirect arguments are registered before the resources bind, so acquiring them merges no owner the
            // dispatch already bound.
            using var arguments = record.FetchedArguments is { } fetched ? _host.PrepareFetchedDispatchArguments(fetched)
                : record.IndirectArgumentsAddress != 0 ? _host.PrepareIndirectDispatchArguments(record.IndirectArgumentsAddress) : null;
            var bindings = PrepareBindings(input.StageRef);
            if (program.UsesDeviceAddresses)
            {
                _host.PrepareDeviceAddresses();
            }

            _host.BindResources(bindings);
            var owners = _host.BufferOwnerGeneration;
            // Diagnostic readbacks may finish a submission. Complete them before final native bindings.
            var imageSnapshot = _host.BeginComputeImageSnapshot(bindings);
            arguments?.Rebind();
            for (var attempt = 0; _host.BufferOwnerGeneration != owners; attempt++)
            {
                if (attempt == 8)
                {
                    throw _host.Fatal("Compute buffer owners did not stabilize.");
                }

                owners = _host.BufferOwnerGeneration;
                _host.RebindBuffers(bindings);
                arguments?.Rebind();
            }

            // The groups and thread limits come from the GPU-written counts; the pass binds its own pipeline, so it is
            // recorded before this dispatch's bindings and outside its checked window.
            Span<int> threadAxisOrder = stackalloc int[3];
            if (record.GpuThreadCounts)
            {
                GroupAxisOrder(input, threadAxisOrder);
            }

            using var threadDispatch = record.GpuThreadCounts
                ? _host.PrepareThreadDispatch(arguments ?? throw _host.Fatal("GPU thread counts have no prepared arguments."),
                    bindings, [input.ThreadsX, input.ThreadsY, input.ThreadsZ], threadAxisOrder)
                : null;
            var chain = _dispatchChain ??= new DispatchChain { HeapTextures = _host.HeapTextures, ReadLanded = _host.TryReadGuestIfLanded };
            // Only the GPU knows the group counts of any other indirect dispatch, and the record's own are zero or stale: it
            // runs from the host's guarded copy or not at all.
            var guardedDispatch = default(BufferBinding);
            if (threadDispatch is null && !record.ThreadsOnGpu && record.IndirectArgumentsAddress != 0)
            {
                Span<int> groupAxisOrder = stackalloc int[3];
                GroupAxisOrder(input, groupAxisOrder);
                _host.NoteGuardedArguments(chain);
                guardedDispatch = _host.GuardIndirectDispatch(arguments, record.IndirectArgumentsAddress, groupAxisOrder, chain);
                if (guardedDispatch.Handle == 0)
                {
                    throw _host.Fatal(
                        $"The host gave no guarded arguments for an indirect dispatch: arguments=0x{record.IndirectArgumentsAddress:X16} shader=0x{record.ShaderAddress:X16}.");
                }
            }

            Span<IPreparedBindings> stages = [bindings];
            _host.CommitBindings(GpuBindPoint.Compute, in pipeline, stages);
            ref readonly var stage = ref input.StageRef;
            // Every earlier read of the written resources completes before this dispatch writes,
            // unless the host deferred the last dispatches' barriers and none of them touched them.
            // A host that does not guard hands the guest's own arguments back, and the dispatch reads those.
            var threadsGuarded = record.ThreadsOnGpu && LiveSwitches.OverlapThreadDispatch.Value != 0 &&
                _host.GuardsThreadArguments(record.IndirectArgumentsAddress);
            var argumentsGuarded = threadsGuarded || (guardedDispatch.Handle != 0 && _host.GuardsIndirectArguments);
            if (chain.NeedsHazardBarrier(record, in stage, _host.DeferredBarrierPromotions, argumentsGuarded))
            {
                _host.ShaderWriteHazardBarrier();
            }

            var shader = record.ShaderAddress;
            RenderExecutor.TraceFrameDispatch(_host, record.HasStorageWrites ? "dispatched-writes" : "dispatched", shader, program.Hash,
                record.GroupsX, record.GroupsY, record.GroupsZ, record.IndirectArgumentsAddress);
            FrameAccessTrace.Dispatch(_host, in stage, record.MayOverlap);
            TraceRangeWriters(input.StageRef, program.Hash, record.GroupsX, record.GroupsY, record.GroupsZ);
            _host.BeginCheckedDispatch();
            _host.BindPipeline(GpuBindPoint.Compute, in pipeline);
            var dispatched = false;
            if (RenderExecutor.SkipsComputeProgram(program.Hash))
            {
                // SHARPEMU_SKIP_CS: what the program contributes, by its absence.
            }
            else if (threadDispatch is not null)
            {
                // Its pass is ordered by the host, not by the mark: it joins the group, so a later marked dispatch
                // is checked against it as well.
                _dispatchOrderOwed = false;
                chain.JoinOverlapGroup();
                threadDispatch.Dispatch();
                dispatched = true;
            }
            else if (record.ThreadsOnGpu)
            {
                if (threadsGuarded)
                {
                    _host.NoteGuardedArguments(chain);
                    _host.NextDispatchMayOverlap = chain.KeepsOverlap(TakeOverlapMark(record));
                }
                else
                {
                    _dispatchOrderOwed = false;
                    chain.JoinOverlapGroup();
                }

                if (!TryDispatchThreadsIndirect(input, record.IndirectArgumentsAddress, threadsGuarded))
                {
                    throw _host.Fatal(
                        $"A thread-unit indirect dispatch could not read its counts on the GPU: arguments=0x{record.IndirectArgumentsAddress:X16} shader=0x{shader:X16}.");
                }

                dispatched = true;
            }
            else if (spillSlots != 0)
            {
                // Its slots are the ones the dispatch before it used: it is ordered whatever the stream's mark says.
                _dispatchOrderOwed = false;
                _host.NextDispatchMayOverlap = chain.KeepsOverlap(false);
                DispatchLocalDataShareSpill(spillGroups, spillSlots);
                dispatched = true;
            }
            else if (guardedDispatch.Handle != 0)
            {
                _host.NextDispatchMayOverlap = chain.KeepsOverlap(TakeOverlapMark(record));
                _host.DispatchIndirect(guardedDispatch);
                dispatched = true;
            }
            else
            {
                var (groupsX, groupsY, groupsZ) = DeviceGroups(input, record);
                _host.NextDispatchMayOverlap = chain.KeepsOverlap(TakeOverlapMark(record));
                _host.Dispatch(groupsX, groupsY, groupsZ);
                dispatched = true;
            }

            _host.EndCheckedDispatch();
            chain.Commit(_host.TryDeferShaderAccessBarrier(), _host.DeferredBarrierPromotions);
            _host.EndComputeImageSnapshot(imageSnapshot, bindings);
            if (dispatched && record.IndirectArgumentsAddress == 0 && computeProgram.KnownWrite is { } known)
            {
                _host.NoteKnownGpuContents(known.Address, known.Words);
            }

            if (DispatchReplayEnabled && record.IndirectArgumentsAddress == 0 && !record.GpuThreadCounts && threadDispatch is null && imageSnapshot == 0 &&
                _host.CurrentItemSequence is var sequence and not 0 && IsDispatchReplayable(program))
            {
                _dispatchReplayStage = stage;
                _dispatchReplayPipeline = pipeline;
                _dispatchReplaySequence = sequence;
                _dispatchReplayValid = true;
                _host.SealDispatchReplay();
                if (DispatchCensusOn)
                {
                    NoteDispatchSeal(0);
                }
            }
            else if (DispatchCensusOn)
            {
                NoteDispatchSeal(!DispatchReplayEnabled ? 1
                    : record.IndirectArgumentsAddress != 0 ? 2
                    : record.GpuThreadCounts ? 3
                    : threadDispatch is not null ? 4
                    : imageSnapshot != 0 ? 5
                    : _host.CurrentItemSequence == 0 ? 6
                    : 7);
            }
        }
    }

    private static readonly bool DispatchReplayEnabled = Environment.GetEnvironmentVariable("SHARPEMU_DISPATCH_REPLAY") != "0";
    private bool _dispatchReplayValid;
    private long _dispatchReplaySequence;
    private ShaderStageResources _dispatchReplayStage;
    private PipelineHandle _dispatchReplayPipeline;
    private static readonly ThreadCounter _dispatchReplays = new();
    private static readonly string[] DispatchMissNames =
        ["sequence", "pipeline", "program", "images", "samplers", "buffers", "table", "extras", "ranges", "heaps", "mips", "host"];
    private static readonly ThreadCounter[] _dispatchMisses = Array.ConvertAll(DispatchMissNames, _ => new ThreadCounter());

    private static bool DispatchMiss(int reason)
    {
        _dispatchMisses[reason].Increment();
        return false;
    }

    internal static string TakeDispatchReplayReport()
    {
        var parts = new List<string>();
        for (var index = 0; index < DispatchMissNames.Length; index++)
        {
            var count = _dispatchMisses[index].Take();
            if (count != 0)
            {
                parts.Add(FormattableString.Invariant($"{DispatchMissNames[index]}:{count}"));
            }
        }

        return FormattableString.Invariant($"dispatch_replays={_dispatchReplays.Take()} dispatch_replay_miss=") +
            (parts.Count == 0 ? "none" : string.Join(",", parts)) + TakeDispatchCensusReport();
    }

    private bool TryReplayDispatch(ResolvedDispatch record, ComputeProgram computeProgram, ComputeInputInfo input, in PipelineHandle pipeline)
    {
        if (!_dispatchReplayValid)
        {
            return false;
        }

        _dispatchReplayValid = false;
        if (!DispatchReplayEnabled || record.IndirectArgumentsAddress != 0 || record.GpuThreadCounts || record.ThreadsOnGpu || MeshDrawTrace.Active ||
            RenderExecutor.SkipsComputeProgram(input.StageRef.Program!.Hash))
        {
            return false;
        }

        var sequence = _host.CurrentItemSequence;
        if (sequence == 0 || sequence != _dispatchReplaySequence + 1)
        {
            return DispatchMiss(0);
        }

        if (pipeline.Pipeline != _dispatchReplayPipeline.Pipeline || pipeline.Layout != _dispatchReplayPipeline.Layout)
        {
            return DispatchMiss(1);
        }

        ref readonly var stage = ref input.StageRef;
        if (stage.GpuThreadLimits || _dispatchReplayStage.GpuThreadLimits)
        {
            return DispatchMiss(7);
        }

        var replaceTable = false;
        if (StageInputMismatch(in stage, in _dispatchReplayStage, compareThreadLimits: false) is var mismatch and >= 0)
        {
            // Only the flattened table may differ: the host uploads it again and pushes its descriptor alone.
            if (mismatch != 4)
            {
                return DispatchMiss(2 + mismatch);
            }

            if (StageInputMismatchAfterTable(in stage, in _dispatchReplayStage) is var after and >= 0)
            {
                return DispatchMiss(2 + after);
            }

            replaceTable = true;
        }

        if (!_host.TryReplayDispatch(in pipeline, in stage, replaceTable))
        {
            return DispatchMiss(11);
        }

        var chain = _dispatchChain ??= new DispatchChain { HeapTextures = _host.HeapTextures, ReadLanded = _host.TryReadGuestIfLanded };
        if (chain.NeedsHazardBarrier(record, in stage, _host.DeferredBarrierPromotions))
        {
            _host.ShaderWriteHazardBarrier();
        }

        var (groupsX, groupsY, groupsZ) = DeviceGroups(input, record);
        RenderExecutor.TraceFrameDispatch(_host, record.HasStorageWrites ? "dispatched-writes" : "dispatched", record.ShaderAddress, stage.Program!.Hash,
            record.GroupsX, record.GroupsY, record.GroupsZ, record.IndirectArgumentsAddress);
        FrameAccessTrace.Dispatch(_host, in stage, record.MayOverlap);
        _host.BeginCheckedDispatch();
        _host.BindPipeline(GpuBindPoint.Compute, in pipeline);
        _host.NextDispatchMayOverlap = chain.KeepsOverlap(TakeOverlapMark(record));
        _host.Dispatch(groupsX, groupsY, groupsZ);
        _host.EndCheckedDispatch();
        chain.Commit(_host.TryDeferShaderAccessBarrier(), _host.DeferredBarrierPromotions);
        if (computeProgram.KnownWrite is { } known)
        {
            _host.NoteKnownGpuContents(known.Address, known.Words);
        }

        _dispatchReplayStage = stage;
        _dispatchReplaySequence = sequence;
        _dispatchReplayValid = true;
        _host.SealDispatchReplay();
        _dispatchReplays.Increment();
        return true;
    }

    // A compute fill or copy the host did not take runs as a dispatch that writes every dword of its range. The images inside the
    // range take the written bytes, those with GPU writes of their own too, which a raw binding alone leaves them.
    private void NoteWholeWrites(ResolvedDispatch record)
    {
        if (record.BoundedFill is { } fill)
        {
            _host.NoteWholeWrite(fill.Address, fill.Size);
        }

        if (record.BoundedCopy is { } copy)
        {
            _host.NoteWholeWrite(copy.Destination, copy.Words * sizeof(uint));
        }
    }

    // The host consumers, in the order the dispatch is offered to them. disposition names the one
    // that took it, for the frame trace.
    // A host stand-in below reads or writes these ranges in the dispatch's place, before the dispatch's own pass over its
    // resources (LandOwedStoresBeforePreparation further down), and the dispatch is then gone. So a store the host still
    // owes into them lands first, as for any reader recorded after it: a copy's source (the host copies the texture, or
    // compares or reads the words on the CPU), and every destination, whose host-made result the store would otherwise
    // overwrite when it lands (the copy, fill or clear came after it). The ranges are the candidates' own, which a
    // pointer-sourced copy can take from outside the stage's buffers.
    private void LandOwedStoresBeforeConsume(ResolvedDispatch record)
    {
        var ranges = new List<(ulong Address, ulong Size)>(4);
        foreach (ref readonly var probe in record.MetadataClear)
        {
            ranges.Add((probe.Address, probe.Bytes));
        }

        if (record.ConstantFill is { } fill)
        {
            ranges.Add((fill.Address, fill.Size));
        }

        if (record.BoundedFill is { } bounded)
        {
            ranges.Add((bounded.Address, bounded.Size));
        }

        if (record.BoundedCopy is { } copy && copy.Words <= ulong.MaxValue / sizeof(uint))
        {
            ranges.Add((copy.Destination, copy.Words * sizeof(uint)));
            ranges.Add((copy.Source, Math.Min(copy.Modulus, copy.Words) * sizeof(uint)));
        }

        if (record.ImageClear is { } clear)
        {
            ranges.Add((clear.Descriptor.Address, clear.Size));
        }

        if (ranges.Count != 0)
        {
            _host.LandOwedStoresBeforePreparation([], System.Runtime.InteropServices.CollectionsMarshal.AsSpan(ranges));
        }
    }

    private bool TryConsume(ResolvedDispatch record, ShaderProgramInfo program, out string? disposition, out DispatchEffectKind effect)
    {
        disposition = null;
        effect = DispatchEffectKind.Unknown;
        if (record.MetadataClearCount != 0 &&
            TryClearMetadata(record, program, program.Frontend is not null && program.StoresUniformValues,
                program.ConstantStoreValue ?? record.ImageClear?.PackedClear ??
                (record.BoundedFill is { Uniform: true } uniform ? uniform.Value : null)))
        {
            disposition = "metadata-clear";
            effect = DispatchEffectKind.MetadataClear;
            return true;
        }

        if (record.ConstantFill is { } fill)
        {
            var consumed = _host.TryClearImageFromBuffer(fill.Address, fill.Size, fill.Value) ||
                           _host.TryAbsorbDccFill(fill.Address, fill.Size, fill.Value);
            if (RenderTrace.Enabled && RenderTrace.MetadataClear())
            {
                RenderTrace.Write($"Constant fill: shader=0x{program.Hash:X16} address=0x{fill.Address:X16} size=0x{fill.Size:X} value=0x{fill.Value:X8} consumed={consumed}");
            }

            if (consumed)
            {
                disposition = "constant-fill";
                effect = DispatchEffectKind.ConstantFill;
                return true;
            }
        }

        if (record.BoundedFill is { } bounded)
        {
            ReadOnlySpan<uint> pattern = bounded.Pattern;
            // Which of the two took it: a DCC metadata fill and a kernel fill change different host state.
            var dcc = bounded.Uniform && _host.TryFillDccMetadata(bounded.Address, bounded.Size, bounded.Value);
            var consumed = dcc || _host.TryClearImageFromKernelFill(bounded.Address, bounded.Size, pattern[..bounded.PatternLength]);
            if (RenderTrace.Enabled && RenderTrace.MetadataClear())
            {
                RenderTrace.Write($"Bounded fill: shader=0x{program.Hash:X16} address=0x{bounded.Address:X16} size=0x{bounded.Size:X} value=0x{bounded.Value:X8} consumed={consumed}");
            }

            if (consumed)
            {
                disposition = "bounded-fill";
                effect = dcc ? DispatchEffectKind.DccFill : DispatchEffectKind.KernelFill;
                return true;
            }
        }

        if (record.BoundedCopy is { } copy)
        {
            var consumed = _host.TryCopyWordsOnHost(copy.Destination, copy.Source, copy.Modulus, copy.Words);
            if (RenderTrace.Enabled)
            {
                RenderTrace.Write(
                    $"Bounded copy: shader=0x{program.Hash:X16} src=0x{copy.Source:X16} dst=0x{copy.Destination:X16} words={copy.Words} period={copy.Modulus} consumed={consumed}");
            }

            if (consumed)
            {
                disposition = "bounded-copy";
                effect = DispatchEffectKind.KernelCopy;
                return true;
            }

            Diagnostics.DccWriterTrace.Refuse(program.Hash, $"copy refused by the host dst=0x{copy.Destination:X} words={copy.Words} modulus={copy.Modulus}");
        }

        if (record.ImageClear is { } clear)
        {
            var address = clear.Descriptor.Address;
            if (!_host.TryClearImageFromBuffer(address, clear.Size, clear.PackedClear))
            {
                // A metadata fill may run before its target is bound; the store keeps it pending. The fill
                // itself then runs on the host when the range is known DCC metadata: run as a dispatch it
                // leaves the metadata GPU-written, and every later bind of the surface waits for the GPU to
                // read it back (Astro Bot fills several surfaces this way each frame).
                var registered = _host.TryAbsorbDccFill(address, clear.Size, clear.PackedClear);
                var filledOnHost = !registered && _host.TryFillDccMetadata(address, clear.Size, clear.PackedClear);
                if (RenderTrace.Enabled && RenderTrace.MetadataClear())
                {
                    RenderTrace.Write(
                        $"{(registered ? "Tracked" : filledOnHost ? "Filled on the host" : "Deferred")} a metadata clear: shader=0x{program.Hash:X16} address=0x{address:X16} size=0x{clear.Size:X16} value=0x{clear.PackedClear:X8}");
                }

                if (registered || filledOnHost)
                {
                    disposition = "image-clear";
                    effect = DispatchEffectKind.ImageClear;
                    return true;
                }

                return false;
            }

            if (RenderTrace.Enabled && RenderTrace.ImageClear())
            {
                RenderTrace.Write($"Consumed a compute image clear: shader=0x{program.Hash:X16} address=0x{address:X16} size=0x{clear.Size:X16} value=0x{clear.PackedClear:X8}");
            }

            disposition = "image-clear";
            effect = DispatchEffectKind.ImageClear;
            return true;
        }

        if (record.ImageFill is { } imageFill && _host.TryClearImageFromImageFill(record.Program.Input.StageRef, in imageFill))
        {
            disposition = "image-fill";
            effect = DispatchEffectKind.KernelFill;
            return true;
        }

        return false;
    }

    // A full overwrite of registered metadata by a compute shader becomes a tracked clear.
    // Metadata that is also read is not a proven overwrite (unless the program's reads only guard
    // its uniform stores), and every buffer it writes has to be a whole metadata surface: a store
    // anywhere else is not a clear, and neither is a small buffer that only starts where a
    // surface's metadata was registered.
    private bool TryClearMetadata(ResolvedDispatch record, ShaderProgramInfo program, bool readsOnlyGuardStores, uint? value)
    {
        ReadOnlySpan<MetadataClearProbe> probes = record.MetadataClear;
        foreach (ref readonly var probe in probes)
        {
            if (_host.IsMetadata(probe.Address) && (!probe.Written || (probe.Read && !readsOnlyGuardStores)))
            {
                return false;
            }
        }

        foreach (ref readonly var probe in probes)
        {
            if (probe.Written && !_host.CoversMetadata(probe.Address, probe.Bytes))
            {
                return false;
            }
        }

        // The dispatch does not run once one surface took the clear, so each one it would have cleared takes it here.
        var cleared = false;
        foreach (ref readonly var probe in probes)
        {
            if (!probe.Written || !_host.ClearMetadata(probe.Address, value, FillAt(record, probe.Address)?.Size ?? probe.Bytes))
            {
                continue;
            }

            cleared = true;
            if (_loggedMetadataClears.Add((program.Hash, probe.Address)) || RenderExecutor.TraceHtile)
            {
                Console.Error.WriteLine(
                    $"[GPU][INFO] A compute dispatch is taken as a metadata clear: hash=0x{program.Hash:X16} " +
                    $"metadata=0x{probe.Address:X16} records={probe.Records} stride={probe.Stride} " +
                    $"value={(value is { } fill ? $"0x{fill:X8}" : "unknown")}.");
            }
        }

        if (!cleared)
        {
            return false;
        }

        foreach (ref readonly var probe in probes)
        {
            if (probe.Written)
            {
                _host.NoteConsumedWrites(probe.Address, probe.Bytes);
            }
        }

        return true;
    }

    // The physical groups of a dispatch whose program keeps its LDS in device memory. The executor gives such a dispatch
    // its group counts on the CPU (RenderExecutor.Dispatch reads GPU-written ones), so the host can bind a slot for each
    // group it runs at once.
    private (uint X, uint Y, uint Z) LocalDataShareSpillGroups(ResolvedDispatch record, ComputeInputInfo input)
    {
        if (record.IndirectArgumentsAddress != 0 || record.GpuThreadCounts)
        {
            throw _host.Fatal($"A dispatch whose LDS is in device memory has GPU-counted groups: shader=0x{record.ShaderAddress:X16}.");
        }

        return DeviceGroups(input, record);
    }

    // The physical groups a direct dispatch records. Group counts past the device's never get here (the executor runs
    // nothing for them, RenderExecutor.ExceedsDeviceGroups); groups converted from thread counts are clamped to the
    // device's group count on each axis, as the GPU thread count conversion clamps them (LocalDataShareSpill.ClampGroups,
    // SpirvDispatchThreads).
    private (uint X, uint Y, uint Z) DeviceGroups(ComputeInputInfo input, ResolvedDispatch record)
    {
        var (groupsX, groupsY, groupsZ) = PhysicalGroups(input, record);
        var groups = ShaderCompiler.LocalDataShareSpill.ClampGroups(groupsX, groupsY, groupsZ, _host.MaxComputeWorkGroupCount);
        if (groups != (groupsX, groupsY, groupsZ))
        {
            RenderExecutor.WarnDispatchLimit(
                $"Thread groups {groupsX}x{groupsY}x{groupsZ} are clamped to the device's group count, {groups.X}x{groups.Y}x{groups.Z}: shader=0x{record.ShaderAddress:X16}");
        }

        return groups;
    }

    // At most `slots` groups at once (LocalDataShareSpill.Chunks), every chunk of the dispatch (RecordDispatch checked their
    // count): the chunks after the first wait for the one before.
    private void DispatchLocalDataShareSpill((uint X, uint Y, uint Z) groups, uint slots)
    {
        var afterPrevious = false;
        foreach (var chunk in ShaderCompiler.LocalDataShareSpill.Chunks(groups.X, groups.Y, groups.Z, slots))
        {
            if (!afterPrevious && chunk == new ShaderCompiler.LocalDataShareSpill.Chunk(0, 0, 0, groups.X, groups.Y, groups.Z))
            {
                _host.Dispatch(groups.X, groups.Y, groups.Z);
                return;
            }

            _host.DispatchLocalDataShareSpillChunk(chunk, afterPrevious);
            afterPrevious = true;
        }
    }

    private static int _localDataShareSpillWarnings;

    internal static void WarnLocalDataShareSpill(string message)
    {
        if (Interlocked.Increment(ref _localDataShareSpillWarnings) <= 8)
        {
            Console.Error.WriteLine($"[GPU][WARN][LDS_SPILL] A dispatch whose LDS is in device memory: {message}.");
        }
    }

    // The fill the dispatch makes of the buffer at the address, where its decode knows the bytes and the word.
    private static (ulong Size, uint Word)? FillAt(ResolvedDispatch record, ulong address)
    {
        if (record.ConstantFill is { } constant && constant.Address == address) return (constant.Size, constant.Value);
        if (record.BoundedFill is { Uniform: true } bounded && bounded.Address == address) return (bounded.Size, bounded.Value);
        if (record.ImageClear is { } clear && clear.Descriptor.Address == address) return (clear.Size, clear.PackedClear);
        return null;
    }

    // A fill that was not taken as a clear of a whole surface runs, and still clears (or ends the clear of) the depth layers
    // whose HTile it covers: a layer filled through its own address, or the first layers of an array.
    private void NoteHtileFills(ResolvedDispatch record)
    {
        var address = record.ConstantFill?.Address ??
            (record.BoundedFill is { Uniform: true } bounded ? bounded.Address : record.ImageClear?.Descriptor.Address);
        if (address is { } filled && FillAt(record, filled) is { } fill)
        {
            _host.NoteHtileFill(filled, fill.Size, fill.Word);
        }
    }

    // A dispatch that runs and stores into registered HTILE leaves it holding what it wrote,
    // so a cleared mark from before (a memset taken for a clear, or a surface's first
    // registration) no longer stands: UE5's Nanite depth export writes the material depth and
    // the HTILE that describes it, and the mark loaded that depth as zero, so every Nanite
    // material draw failed its depth-equal test (Black Myth: Wukong's tree trunks).
    private void NoteHtileStores(ComputeInputInfo input)
    {
        var program = input.StageRef.Program!;
        var resources = input.StageRef.Resources;
        if (resources.Buffers.Length != program.Buffers.Length)
        {
            return;
        }

        // A fill of one constant whose ZMask (bits 0-3) is zero stores clear codes, not data:
        // the memset before UE5's export, when it covers only part of the surface or the
        // surface is not registered yet. It unmakes no tracked clear, and a surface registered
        // over it later starts cleared whatever was stored there before.
        var clearCodes = program.ConstantStoreValue is { } fill && (fill & 0xF) == 0;
        for (var i = 0; i < program.Buffers.Length; i++)
        {
            if (!program.Buffers[i].Written)
            {
                continue;
            }

            var words = resources.Buffers[i];
            if (words.Length < 4)
            {
                throw _host.Fatal($"A buffer descriptor is too short: index={i} words={words.Length}.");
            }

            var descriptor = BufferDescriptorWords.From(words);
            if (clearCodes)
            {
                _host.NoteHtileCleared(descriptor.Address);
                continue;
            }

            var bytes = descriptor.Stride == 0 ? descriptor.RecordCount : (ulong)descriptor.RecordCount * descriptor.Stride;
            var dropped = _host.NoteHtileWritten(descriptor.Address, bytes);
            if (RenderExecutor.TraceHtile && dropped)
            {
                Console.Error.WriteLine($"[GPU][HTILE] store hash=0x{program.Hash:X16} buffer=0x{descriptor.Address:X16} dropped_clear={dropped}");
            }

            if (dropped && _loggedHtileStores.Add((program.Hash, descriptor.Address)))
            {
                Console.Error.WriteLine(
                    $"[GPU][INFO] A compute dispatch stores into HTILE, so its depth surface no longer loads as a clear: " +
                    $"hash=0x{program.Hash:X16} htile=0x{descriptor.Address:X16} images={program.Images.Length}.");
            }
        }
    }

    // Writer tracing, shared by draws (RenderRecorder draws call TraceTargetWriters and
    // TraceBlendState) and dispatches.
    // SHARPEMU_TRACE_WRITERS=<lo>-<hi> (hex): every dispatch with a written buffer binding over the
    // range, and every dispatch that stores through device addresses (whose targets are not
    // known here), so the shader that writes a value can be named.
    private static readonly (ulong Low, ulong High) TracedWriterRange = ParseTracedWriterRange(
        Environment.GetEnvironmentVariable("SHARPEMU_TRACE_WRITERS"));

    private static (ulong, ulong) ParseTracedWriterRange(string? text)
    {
        var parts = (text ?? string.Empty).Split('-');
        return parts.Length == 2 &&
            ulong.TryParse(parts[0].Replace("0x", string.Empty), System.Globalization.NumberStyles.HexNumber, null, out var low) &&
            ulong.TryParse(parts[1].Replace("0x", string.Empty), System.Globalization.NumberStyles.HexNumber, null, out var high)
            ? (low, high)
            : (0, 0);
    }

    private int _tracedWriters;

    // SHARPEMU_TRACE_WRITERS_LIMIT=<n>: how many lines the trace writes (default 4000).
    private static readonly int TracedWriterLimit =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_TRACE_WRITERS_LIMIT"), out var limit) && limit > 0 ? limit : 4000;
    private readonly HashSet<ulong> _tracedDeviceWriters = [];

    // The draws whose colour or depth targets start inside the traced range (SHARPEMU_TRACE_WRITERS).
    private void TraceTargetWriters(ref DrawState state, ulong pixelHash, in ShaderStageResources vertexStage)
    {
        TraceStencilState(ref state, pixelHash);
        if (TracedWriterRange.High == 0 || _tracedWriters > TracedWriterLimit)
            return;

        var hits = new System.Text.StringBuilder();
        foreach (ref readonly var color in DrawState.BoundColors(ref state))
        {
            var address = color.Resolution.BaseAddress;
            if (address < TracedWriterRange.High && TracedWriterRange.Low <= address)
                hits.Append($" color{color.Slot}=0x{address:X}");
        }

        if (state.Depth.HasTarget)
        {
            var address = state.Depth.Target.Target.Request.Description.Data.Address;
            if (address < TracedWriterRange.High && TracedWriterRange.Low <= address)
                hits.Append($" depth=0x{address:X}");
        }

        // The buffers its vertex program reads from inside the range: a list a dispatch built.
        AppendTracedBuffers(hits, vertexStage, written: false, prefix: "vsbuf");
        if (hits.Length == 0)
            return;

        _tracedWriters++;
        Console.Error.WriteLine($"[GPU][WRITERS] draw vs=0x{vertexStage.Program?.Hash ?? 0:X16} ps=0x{pixelHash:X16}{hits}");
    }

    // SHARPEMU_TRACE_STENCIL=1: each distinct depth/stencil state a pixel program draws with, once, with its depth target.
    private static readonly bool TraceStencil = Environment.GetEnvironmentVariable("SHARPEMU_TRACE_STENCIL") == "1";
    private readonly HashSet<(ulong, DepthStencilState)> _tracedStencil = [];

    private void TraceStencilState(ref DrawState state, ulong pixelHash)
    {
        if (!TraceStencil || !state.Depth.HasTarget || _tracedStencil.Count > 2000)
            return;
        var depth = state.Depth.Target.State;
        if (!_tracedStencil.Add((pixelHash, depth)))
            return;
        Console.Error.WriteLine(
            $"[GPU][STENCIL] ps=0x{pixelHash:X16} depth=0x{state.Depth.Target.Target.Request.Description.Data.Address:X} " +
            $"test={depth.DepthTestEnabled} write={depth.DepthWriteEnabled} cmp={depth.DepthCompare} stencil={depth.StencilTestEnabled} " +
            $"clear={depth.StencilClearEnabled}:{depth.StencilClearValue} front={depth.FrontOperations} {depth.FrontMasks} back={depth.BackOperations} {depth.BackMasks}");
    }

    // Under SHARPEMU_TRACE_STENCIL, each distinct colour blend state a pixel program draws with, once.
    private readonly HashSet<(ulong, string)> _tracedBlend = [];

    private void TraceBlendState(ref DrawState state, ContextRegisters context, ulong pixelHash)
    {
        if (!TraceStencil || _tracedBlend.Count > 2000)
            return;
        var text = new System.Text.StringBuilder();
        foreach (ref readonly var color in DrawState.BoundColors(ref state))
        {
            var blend = context.BlendControls[color.Slot];
            text.Append($" slot{color.Slot}@0x{color.Resolution.BaseAddress:X}:mask=0x{context.ColorWriteMaskForSlot(color.Slot):X}" +
                (blend.Enable ? $",blend={blend.ColorSourceFactor}/{blend.ColorFunction}/{blend.ColorDestinationFactor}" +
                    (blend.SeparateAlpha ? $"|{blend.AlphaSourceFactor}/{blend.AlphaFunction}/{blend.AlphaDestinationFactor}" : string.Empty)
                    : ",noblend"));
        }

        var line = text.ToString();
        if (_tracedBlend.Add((pixelHash, line)))
            Console.Error.WriteLine($"[GPU][BLEND] ps=0x{pixelHash:X16}{line}");
    }

    private void TraceRangeWriters(ShaderStageResources stage, ulong hash, uint groupsX, uint groupsY, uint groupsZ)
    {
        if (TracedWriterRange.High == 0 || stage.Program is not { } program || _tracedWriters > TracedWriterLimit)
            return;

        var hits = new System.Text.StringBuilder();
        AppendTracedBuffers(hits, stage, written: true, prefix: "buf");
        // And the ones it only reads, which name the consumers of what an earlier dispatch wrote.
        AppendTracedBuffers(hits, stage, written: false, prefix: "rbuf");

        // Storage images it writes, by the base their T# names (bits 39:8 in dword 0, 47:40 in dword 1).
        var images = stage.Resources.Images;
        for (var i = 0; i < program.Images.Length && i < images.Length; i++)
        {
            if (!program.Images[i].Written || images[i].Length < 2)
                continue;
            var address = (((ulong)(images[i][1] & 0xFFu) << 32) | images[i][0]) << 8;
            if (address != 0 && address < TracedWriterRange.High && TracedWriterRange.Low <= address)
                hits.Append($" img{i}=0x{address:X}");
        }

        // A dispatch that only stores through device addresses is named once, not every time.
        if (hits.Length == 0 && (!program.WritesDeviceAddresses || !_tracedDeviceWriters.Add(hash)))
            return;

        _tracedWriters++;
        Console.Error.WriteLine(
            $"[GPU][WRITERS] hash=0x{hash:X16} groups={groupsX}x{groupsY}x{groupsZ} device_stores={program.WritesDeviceAddresses}{hits}");
    }

    // The stage's buffers over the traced range that it writes (or only reads).
    private static void AppendTracedBuffers(System.Text.StringBuilder hits, ShaderStageResources stage, bool written, string prefix)
    {
        if (stage.Program is not { } program)
            return;
        var descriptors = stage.Resources.Buffers;
        for (var i = 0; i < program.Buffers.Length && i < descriptors.Length; i++)
        {
            if (program.Buffers[i].Written != written || descriptors[i].Length < 4)
                continue;
            var descriptor = BufferDescriptorWords.From(descriptors[i]);
            if (descriptor.Footprint() is not { } footprint || descriptor.Address == 0)
                continue;
            if (descriptor.Address < TracedWriterRange.High && TracedWriterRange.Low < descriptor.Address + footprint)
                hits.Append($" {prefix}{i}=0x{descriptor.Address:X}+0x{footprint:X}");
        }
    }

    // Thread counts the GPU converts to group counts with the shader's local size, in the same axis order.
    private bool TryDispatchThreadsIndirect(ComputeInputInfo input, ulong argumentsAddress, bool guarded)
    {
        Span<int> axisOrder = stackalloc int[3];
        GroupAxisOrder(input, axisOrder);
        return _host.TryDispatchThreadsIndirect(argumentsAddress, input.ThreadsX, input.ThreadsY, input.ThreadsZ, axisOrder, guarded);
    }

    // The shader's local workgroup axes may have been remapped at compile time (see
    // Gen5WorkgroupAxisOrder.Compute) so the largest NUM_THREAD axis lands on a physical axis the
    // host allows it on, and a host whose programs run a Y-only one-dimensional program's groups
    // on X (IRenderHost.RunsYOnlyGroupsOnX) swaps those two. Group counts follow the same order.
    private void GroupAxisOrder(ComputeInputInfo input, Span<int> axisOrder) =>
        GroupAxisOrder(input, _host.RunsYOnlyGroupsOnX, axisOrder);

    private static void GroupAxisOrder(ComputeInputInfo input, bool runsYOnlyGroupsOnX, Span<int> axisOrder) =>
        GroupAxisOrder(input.ThreadsX, input.ThreadsY, input.ThreadsZ, input.GroupIdX, input.GroupIdY, input.GroupIdZ, runsYOnlyGroupsOnX, axisOrder);

    internal static void GroupAxisOrder(uint threadsX, uint threadsY, uint threadsZ, bool groupIdX, bool groupIdY, bool groupIdZ,
        bool runsYOnlyGroupsOnX, Span<int> axisOrder)
    {
        if (runsYOnlyGroupsOnX)
        {
            Gen5WorkgroupAxisOrder.ComputeGroupsInto(threadsX, threadsY, threadsZ, groupIdX, groupIdY, groupIdZ, axisOrder);
        }
        else
        {
            Gen5WorkgroupAxisOrder.ComputeInto(threadsX, threadsY, threadsZ, axisOrder);
        }
    }

    private (uint X, uint Y, uint Z) PhysicalGroups(ComputeInputInfo input, ResolvedDispatch record) =>
        PhysicalGroups(input, record.GroupsX, record.GroupsY, record.GroupsZ, _host.RunsYOnlyGroupsOnX);

    internal static (uint X, uint Y, uint Z) PhysicalGroups(ComputeInputInfo input, uint groupsX, uint groupsY, uint groupsZ, bool runsYOnlyGroupsOnX)
    {
        Span<int> axisOrder = stackalloc int[3];
        GroupAxisOrder(input, runsYOnlyGroupsOnX, axisOrder);
        Span<uint> logical = [groupsX, groupsY, groupsZ];
        Span<uint> physical = stackalloc uint[3];
        for (var axis = 0; axis < 3; axis++)
        {
            physical[axisOrder[axis]] = logical[axis];
        }

        return (physical[0], physical[1], physical[2]);
    }
}
