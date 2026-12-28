// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler;
using PortableBufferWord = SharpEmu.ShaderCompiler.Resources.PortableBufferWord;
using ResourceSnapshot = SharpEmu.ShaderCompiler.Resources.ResourceSnapshot;

namespace SharpEmu.Libs.Gpu.Rendering;

public readonly record struct ComputeImageClear(BufferDescriptorWords Descriptor, uint PackedClear, ulong Size);

// The resolving half of a dispatch: what it runs and which host consumers may take it in place
// of running it. RenderRecorder.Compute records it through the host.
public sealed partial class RenderExecutor
{
    private const uint DispatchInitiatorUseThreadDimensions = 1u << 5;
    private const uint DispatchInitiatorBaseBits = 0x41;
    private const uint DispatchInitiatorModifierBits = 0xA038;
    private const uint DispatchInitiatorKnownMask = DispatchInitiatorBaseBits | DispatchInitiatorModifierBits;
    private const uint ImageClearDispatchInitiator = 0x61;
    private const uint ImageClearWaveSize = 64;
    private const uint Format32UInt = 20;
    private const uint ImageClearStride = 16;
    private const uint ImageClearUserDataCount = 8;

    // The pipeline of a dispatch the stream has not reached, asked for while an earlier dispatch
    // waits on its own compile (GpuCommandInterpreter.PrefetchPipelinesAhead): the program is
    // prepared as the dispatch will prepare it, and a pipeline the cache does not hold starts
    // compiling beside the one waited for. Nothing is recorded. Pipelines take from the counted
    // ones the dispatch's own request would.
    public void PrefetchDispatchPipeline(RegisterBanks banks, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator)
    {
        var compute = banks.Shader.Compute;
        if (!_host.SupportsPipelineSuspend || compute.Address == 0 || groupsX == 0 || groupsY == 0 || groupsZ == 0)
        {
            return;
        }

        var computeProgram = _pipelines.PrepareComputeProgramAhead(compute, dispatchInitiator, groupsX, groupsY, groupsZ);
        if (!computeProgram.Available || computeProgram.Consumed || !computeProgram.Program.IsValid ||
            computeProgram.Input.Stage.Program is null)
        {
            return;
        }

        _ = _pipelines.TryCreateComputePipeline(computeProgram.Input, computeProgram.Program, out _);
    }

    // True when this executor records its own commands at once (no deferring sink between them):
    // the host is then prepared here, before the program resolves, as it was before the split.
    private bool RecordsDirectly => _recorder is RenderRecorder;

    // Set by the command stream on a dispatch that may run beside the one before it
    // (GpuCommands.DispatchOverlap); bit 31 of DISPATCH_INITIATOR is unused by the hardware.
    public const uint DispatchMayOverlapBit = 1u << 31;

    // Thread counts a shader wrote stay on the GPU, which converts them to groups (IRenderHost.PrepareThreadDispatch).
    internal bool GpuThreadCountsFor(uint dispatchInitiator, ulong indirectArgumentsAddress) =>
        (dispatchInitiator & DispatchInitiatorUseThreadDimensions) != 0 && indirectArgumentsAddress != 0 &&
        _host.ResolvesIndirectThreadDispatchOnGpu;

    // The stream passed a wait on memory or released a completion. Each dispatch carries the count at its place in the
    // stream, so the dispatch chain sees one between two dispatches whichever thread resolves and records them.
    internal long GuestSyncs { get; private set; }

    public void NoteGuestSync() => GuestSyncs++;

    // The indirect dispatch operand the command processor kept for this packet, if it kept one: from the window the packet saw
    // when the dispatch was deferred whole, from the interpreter's own window when it runs in place.
    private byte[]? DispatchOperand => DeferredArguments is { } deferred ? deferred.Operand : IndirectArguments?.DispatchOperand;

    public void Dispatch(ulong submitId, RegisterBanks banks, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator, ulong indirectArgumentsAddress = 0)
    {
        if (!_recorder.RecordsAtOnce)
        {
            // Recorded later: the host is not asked to keep anything between the resolution and the recording.
            ResolveAndRecordDispatch(submitId, banks, groupsX, groupsY, groupsZ, dispatchInitiator, indirectArgumentsAddress);
            return;
        }

        _host.BeginDispatchResolution();
        try
        {
            ResolveAndRecordDispatch(submitId, banks, groupsX, groupsY, groupsZ, dispatchInitiator, indirectArgumentsAddress);
        }
        finally
        {
            _host.EndDispatchResolution();
        }
    }

    private void ResolveAndRecordDispatch(ulong submitId, RegisterBanks banks, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator,
        ulong indirectArgumentsAddress)
    {
        if (SharpEmu.HLE.Diagnostics.DiagDelay.WorkerDispatch)
        {
            SharpEmu.HLE.Diagnostics.DiagDelay.Hit(SharpEmu.HLE.Diagnostics.DelaySite.WorkerDispatch);
        }

        var mayOverlap = (dispatchInitiator & DispatchMayOverlapBit) != 0;
        dispatchInitiator &= ~DispatchMayOverlapBit;
        var compute = banks.Shader.Compute;
        var record = _pool.RentDispatch();
        record.MayOverlap = mayOverlap;
        record.GuestSyncs = GuestSyncs;
        record.Debug = new DebugInformation(RecordedOperation.DispatchDirect, submitId, groupsX, groupsY, groupsZ, dispatchInitiator, compute.Address);
        record.Skipped = true;
        record.SubmitId = submitId;
        record.ShaderAddress = compute.Address;
        record.PacketIndirectArgumentsAddress = indirectArgumentsAddress;
        var direct = RecordsDirectly;
        if (direct)
        {
            // Pending host operations run, and the debug label is set, before the program resolves.
            if (!_host.IsRecording)
            {
                _pool.Return(record);
                throw _host.Fatal("A dispatch has no recording command buffer.");
            }

            _host.RunPendingOperations();
            _host.SetDebugInformation(RecordedOperation.DispatchDirect, submitId, groupsX, groupsY, groupsZ, dispatchInitiator, compute.Address);
            record.HostPrepared = true;
        }

        if (compute.Address == 0)
        {
            if (RenderTrace.Enabled && RenderTrace.NullComputeShader())
            {
                RenderTrace.Write($"Ignoring a dispatch with no compute shader: groups={groupsX}x{groupsY}x{groupsZ} initiator=0x{dispatchInitiator:X8}");
            }

            Record(record);
            return;
        }

        var unknownBits = dispatchInitiator & ~DispatchInitiatorKnownMask;
        if (unknownBits != 0 && RenderTrace.Enabled && RenderTrace.UnknownInitiator())
        {
            RenderTrace.Write(
                $"The dispatch initiator has unknown bits: initiator=0x{dispatchInitiator:X8} unknown=0x{unknownBits:X8} shader=0x{compute.Address:X16} groups={groupsX}x{groupsY}x{groupsZ}");
        }

        var useThreadDimensions = (dispatchInitiator & DispatchInitiatorUseThreadDimensions) != 0;
        // Thread counts left in guest memory (GpuCommandInterpreter.DispatchIndirectAt): the
        // GPU converts them, so the dispatch comes with no counts at all. Counts the CPU read
        // are converted here, and a zero axis among them skips the dispatch. Two host forms:
        // threadsOnGpu (IRenderHost.TryDispatchThreadsIndirect, the Metal host's) and
        // gpuThreadCounts (IRenderHost.PrepareThreadDispatch, the Vulkan host's).
        var threadsOnGpu = useThreadDimensions && indirectArgumentsAddress != 0 &&
            groupsX == 0 && groupsY == 0 && groupsZ == 0 && _host.DispatchesThreadsIndirectOnGpu;
        // The command processor kept this packet's operand (IndirectArgumentWindow: its own shader overwrites the record):
        // the GPU must not read the record, and the thread counts are known here, so they are converted below as counts
        // the CPU read are (a zero axis skips the dispatch).
        var keptThreads = false;
        if (threadsOnGpu && DispatchOperand is { Length: >= 12 } kept)
        {
            threadsOnGpu = false;
            keptThreads = true;
            groupsX = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(kept);
            groupsY = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(kept.AsSpan(4));
            groupsZ = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(kept.AsSpan(8));
            Interlocked.Increment(ref KeptThreadOperandConversions);
        }
        var gpuThreadCounts = !threadsOnGpu && !keptThreads && GpuThreadCountsFor(dispatchInitiator, indirectArgumentsAddress);
        if ((indirectArgumentsAddress == 0 || useThreadDimensions) && !threadsOnGpu && !gpuThreadCounts &&
            IsEmptyDispatch(compute, useThreadDimensions, groupsX, groupsY, groupsZ))
        {
            if (RenderTrace.Enabled && RenderTrace.ZeroDispatch())
            {
                RenderTrace.Write($"Skipping a zero-sized dispatch: groups={groupsX}x{groupsY}x{groupsZ} initiator=0x{dispatchInitiator:X8} shader=0x{compute.Address:X16}");
            }

            Interlocked.Increment(ref ZeroGroupSkips);
            TraceFrameDispatch(_host, "zero-sized", compute.Address, 0, groupsX, groupsY, groupsZ, indirectArgumentsAddress);
            Record(record);
            return;
        }

        // Thread counts read from an indirect record are capped as its group counts are; a direct dispatch's are not.
        if (useThreadDimensions
            ? indirectArgumentsAddress != 0 && !threadsOnGpu && !gpuThreadCounts &&
                ExceedsIndirectGroups(compute, groupsX, groupsY, groupsZ, threads: true)
            : ExceedsDeviceGroups(compute, groupsX, groupsY, groupsZ, indirectArgumentsAddress))
        {
            TraceFrameDispatch(_host, "past-device-limit", compute.Address, 0, groupsX, groupsY, groupsZ, indirectArgumentsAddress);
            Record(record);
            return;
        }

        // A dispatch that suspended on its pipeline runs again from its packet; what it prepared
        // then is taken back while it still holds (ComputeProgramRetry), so the retry neither
        // prepares the program again nor re-runs the consumers, which declined it then. Only a
        // dispatch recorded at once can suspend: the recorder must answer before the next packet.
        var suspendable = direct && _host.SupportsPipelineSuspend && !gpuThreadCounts;
        var retry = suspendable
            ? _suspensions.Take(submitId, compute.Address, indirectArgumentsAddress)
            : null;
        ComputeProgram computeProgram;
        using (RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawProgramResolution))
        {
            // A program resolved ahead of the dispatch (ParallelProgramPrefetch.SubmitCompute) when it still stands.
            // One whose thread counts the GPU writes (gpuThreadCounts) is resolved for that here, never ahead, and never suspends.
            if (gpuThreadCounts)
            {
                computeProgram = _pipelines.GetComputeProgram(banks, dispatchInitiator, groupsX, groupsY, groupsZ, indirectArgumentsAddress != 0,
                    gpuThreadCounts: true);
            }
            else if (retry is not null || Prefetch is not { } prefetch ||
                !prefetch.TryTakeCompute(banks, dispatchInitiator, groupsX, groupsY, groupsZ, indirectArgumentsAddress != 0, out computeProgram))
            {
                computeProgram = _pipelines.GetComputeProgram(banks, dispatchInitiator, groupsX, groupsY, groupsZ, indirectArgumentsAddress != 0, retry);
            }
        }

        Prefetch?.NoteDispatchProgram(computeProgram);
        if (computeProgram.Consumed || computeProgram.ImageCopy is not null || computeProgram.KnownWrite is not null)
        {
            // What this dispatch does may not show in the ownership answers of a dispatch resolved ahead of it.
            Prefetch?.NoteDispatchEffect(computeProgram.Consumed ? DispatchEffectKind.Consumed
                : computeProgram.ImageCopy is not null ? DispatchEffectKind.ImageCopy
                : DispatchEffectKind.KnownWrite);
        }

        var retried = retry?.Reused == true;
        if (retried)
        {
            _computeRetriesReused++;
        }

        if (suspendable)
        {
            record.Retry = retry;
            record.Suspensions = _suspensions;
        }

        if (computeProgram.ImageCopy is not null)
        {
            record.Program = computeProgram;
            record.Skipped = false;
            record.GroupsX = groupsX;
            record.GroupsY = groupsY;
            record.GroupsZ = groupsZ;
            record.IndirectArgumentsAddress = indirectArgumentsAddress;
            Record(record);
            return;
        }

        if (computeProgram.Consumed)
        {
            TraceFrameDispatch(_host, "consumed", compute.Address, 0, groupsX, groupsY, groupsZ, indirectArgumentsAddress);
            Record(record);
            return;
        }

        if (!computeProgram.Available)
        {
            if (RenderTrace.Enabled)
            {
                RenderTrace.Write($"Skipping a dispatch without a program: shader=0x{compute.Address:X16} groups={groupsX}x{groupsY}x{groupsZ}");
            }

            TraceFrameDispatch(_host, "no-program", compute.Address, 0, groupsX, groupsY, groupsZ, indirectArgumentsAddress);
            Record(record);
            return;
        }

        var input = computeProgram.Input;
        var program = input.Stage.Program ?? throw _host.Fatal($"The compute program is missing: shader=0x{compute.Address:X16}.");
        if (indirectArgumentsAddress != 0 && program.Bindings?.Find(ShaderCompiler.Resources.DescriptorBindingKind.LocalDataShareSpill) is not null)
        {
            // A program whose LDS is in device memory binds a slot for each group it runs at once, so its host needs the
            // group counts: GPU-written ones are read here (waiting for the GPU, as SHARPEMU_CPU_INDIRECT_DISPATCH does),
            // and the dispatch is recorded as a direct one of those counts.
            Span<byte> words = stackalloc byte[3 * sizeof(uint)];
            if (DispatchOperand is { Length: >= 3 * sizeof(uint) } fetched)
            {
                fetched.AsSpan(0, words.Length).CopyTo(words);
            }
            else if (!_host.TryReadGuest(indirectArgumentsAddress, words))
            {
                throw _host.Fatal($"The indirect dispatch arguments cannot be read: address=0x{indirectArgumentsAddress:X16} shader=0x{compute.Address:X16}.");
            }

            var (readX, readY, readZ) = (BitConverter.ToUInt32(words), BitConverter.ToUInt32(words[4..]), BitConverter.ToUInt32(words[8..]));
            if (ExceedsIndirectGroups(compute, readX, readY, readZ, useThreadDimensions))
            {
                TraceFrameDispatch(_host, "past-device-limit", compute.Address, program.Hash, readX, readY, readZ, indirectArgumentsAddress);
                Record(record);
                return;
            }

            _pool.Return(record);
            Dispatch(submitId, banks, readX, readY, readZ,
                dispatchInitiator | (mayOverlap ? DispatchMayOverlapBit : 0));
            return;
        }

        if (indirectArgumentsAddress == 0 && NeedsTooManySpillChunks(input, program, compute, groupsX, groupsY, groupsZ, dispatchInitiator))
        {
            Record(record);
            return;
        }

        if (Diagnostics.DccWriterTrace.Enabled)
        {
            Diagnostics.DccWriterTrace.CurrentProgram = program.Hash;
            Diagnostics.DccWriterTrace.CurrentKind = "compute";
        }

        if (RenderTrace.Enabled)
        {
            RenderTrace.Write(
                $"Dispatch seq={RenderTrace.NextSequence()} submit={submitId} shader=0x{compute.Address:X16} hash=0x{program.Hash:X16} " +
                $"groups={groupsX}x{groupsY}x{groupsZ} local={input.ThreadsX}x{input.ThreadsY}x{input.ThreadsZ} wave={input.WaveSize} " +
                $"localDataShareDwords={input.LocalDataShareDwords} barriers={input.NeedsLocalDataShareBarriers} initiator=0x{dispatchInitiator:X8} " +
                $"buffers={program.Buffers.Length} images={program.Images.Length} samplers={program.SamplerCount}");
        }

        // The host consumers the recorder offers the dispatch to before running it, in this order:
        // a metadata clear, a constant fill, a bounded fill, a bounded copy, an image clear and an image fill.
        // A retried dispatch was declined by all of them when it suspended.
        record.Retried = retried;
        if (!retried && indirectArgumentsAddress == 0)
        {
            if ((ulong)groupsX * groupsY * groupsZ >= MetadataClearMinimumGroups)
            {
                DecodeMetadataClear(input, record);
            }

            record.ConstantFill = DecodeConstantFill(input, groupsX, groupsY, groupsZ);
            record.BoundedFill = DecodeBoundedFill(input, groupsX, groupsY, groupsZ, dispatchInitiator);
            record.BoundedCopy = DecodeBoundedCopy(input, groupsX, groupsY, groupsZ, dispatchInitiator);
            record.ImageClear = TryDecodeImageClear(input, groupsX, groupsY, groupsZ, dispatchInitiator);
            record.ImageFill = DecodeImageFill(input, groupsX, groupsY, groupsZ, dispatchInitiator);
            record.DeviceCopy = PostedWordCopyEnabled && record.BoundedCopy is { LargeLinearCopy: true };
            if (!record.DeviceCopy && record.BoundedCopy is { } wordCopy && PostedWordCopyEnabled &&
                _host.TryPostWordCopy(wordCopy.Destination, wordCopy.Source, wordCopy.Modulus, wordCopy.Words))
            {
                // A store at the stream position in its place: a dispatch resolved ahead of it does not stand.
                Prefetch?.NoteDispatchEffect(DispatchEffectKind.KernelCopy);
                record.MetadataClearCount = 0;
                record.ConstantFill = null;
                record.BoundedFill = null;
                record.BoundedCopy = null;
                record.ImageClear = null;
                record.ImageFill = null;
                Record(record);
                return;
            }
        }

        // Not consumers: what the recorder notes about the depth image once this dispatch has run, so one that suspended on
        // its pipeline is decoded again for its retry.
        if (indirectArgumentsAddress == 0)
        {
            record.MaskedHtileClear = DecodeMaskedHtileClear(input, groupsX, groupsY, groupsZ, dispatchInitiator);
            record.HtileDepthClear = DecodeHtileDepthClear(input, groupsX, groupsY, groupsZ, dispatchInitiator);
        }

        if (useThreadDimensions && !threadsOnGpu && !gpuThreadCounts)
        {
            // The indirect buffer carries thread counts in this mode, while Vulkan indirect
            // dispatch consumes workgroup counts. Use the CPU-resolved counts after conversion.
            indirectArgumentsAddress = 0;
            var threadsX = groupsX;
            var threadsY = groupsY;
            var threadsZ = groupsZ;
            groupsX = GroupsFromThreads(threadsX, compute.ThreadsX);
            groupsY = GroupsFromThreads(threadsY, compute.ThreadsY);
            groupsZ = GroupsFromThreads(threadsZ, compute.ThreadsZ);
            if (RenderTrace.Enabled && RenderTrace.ThreadDimensionConversion())
            {
                RenderTrace.Write(
                    $"Converted thread dimensions to groups: threads={threadsX}x{threadsY}x{threadsZ} " +
                    $"local={Math.Max(compute.ThreadsX, 1)}x{Math.Max(compute.ThreadsY, 1)}x{Math.Max(compute.ThreadsZ, 1)} groups={groupsX}x{groupsY}x{groupsZ}");
            }
        }

        if (SkipWhileLinkedModuleCompiles(input, computeProgram.Program, program))
        {
            TraceFrameDispatch(_host, "linked-compile", compute.Address, program.Hash, groupsX, groupsY, groupsZ, indirectArgumentsAddress);
            Record(record);
            return;
        }

        var hasStorageWrites = HasBufferWrites(input.Stage);
        foreach (var image in program.Images)
        {
            hasStorageWrites |= image.Written && image.Class == ImageResourceClass.Storage;
        }

        record.Skipped = false;
        record.Program = computeProgram;
        record.GroupsX = groupsX;
        record.GroupsY = groupsY;
        record.GroupsZ = groupsZ;
        record.IndirectArgumentsAddress = indirectArgumentsAddress;
        record.ThreadsOnGpu = threadsOnGpu;
        record.GpuThreadCounts = gpuThreadCounts;
        record.HasStorageWrites = hasStorageWrites;
        if (RenderPhaseProfile.Enabled)
        {
            var resources = input.Stage.Resources;
            Diagnostics.DispatchRunTally.NoteResolved(computeProgram.Program.Id, resources.Images, resources.Samplers, program.Bindings?.UsesTableBlock == true,
                program.Bindings?.Find(ShaderCompiler.Resources.DescriptorBindingKind.GlobalDataShare) is not null,
                record.MetadataClearCount != 0 || record.ConstantFill is not null || record.BoundedFill is not null || record.BoundedCopy is not null ||
                record.ImageClear is not null || record.ImageFill is not null,
                computeProgram.KnownWrite is not null);
        }

        Record(record);
    }

    // Group counts the CPU knows (a direct dispatch's, or the fetched record an indirect one reads) past the device's
    // maxComputeWorkGroupCount on any physical axis run nothing, as the indirect argument guard runs nothing for the
    // counts only the GPU knows: decided before the program is resolved, so nothing of the dispatch is evaluated,
    // decoded, consumed, bound or recorded. Thread counts are not group counts: their groups are clamped instead
    // (RenderRecorder.DeviceGroups), as the GPU thread count conversion clamps them.
    private bool ExceedsDeviceGroups(ComputeStageRegisters compute, uint groupsX, uint groupsY, uint groupsZ, ulong indirectArgumentsAddress)
    {
        if (indirectArgumentsAddress != 0)
        {
            if (DispatchOperand is not { Length: >= 3 * sizeof(uint) } fetched)
            {
                return false;
            }

            (groupsX, groupsY, groupsZ) = (BitConverter.ToUInt32(fetched, 0), BitConverter.ToUInt32(fetched, 4), BitConverter.ToUInt32(fetched, 8));
            if (ExceedsIndirectGroups(compute, groupsX, groupsY, groupsZ, threads: false))
            {
                return true;
            }
        }

        var physical = PhysicalGroups(compute, groupsX, groupsY, groupsZ, _host.RunsYOnlyGroupsOnX);
        var max = _host.MaxComputeWorkGroupCount;
        if (!ShaderCompiler.LocalDataShareSpill.ExceedsDevice(physical.X, physical.Y, physical.Z, max))
        {
            return false;
        }

        WarnDispatchLimit(
            $"Groups {physical.X}x{physical.Y}x{physical.Z} past the device's group count {max.X}x{max.Y}x{max.Z} run nothing: shader=0x{compute.Address:X16}");
        return true;
    }

    // Whether the counts of an indirect record the CPU read are past what any such record may ask for
    // (IRenderHost.MaxIndirectWorkGroups), as the host's guard decides it for a record only the GPU reads.
    private bool ExceedsIndirectGroups(ComputeStageRegisters compute, uint x, uint y, uint z, bool threads)
    {
        if (threads)
        {
            (x, y, z) = (GroupsFromThreads(x, compute.ThreadsX), GroupsFromThreads(y, compute.ThreadsY), GroupsFromThreads(z, compute.ThreadsZ));
        }

        var max = _host.MaxIndirectWorkGroups;
        if (ShaderCompiler.LocalDataShareSpill.GroupCount(x, y, z) <= max)
        {
            return false;
        }

        WarnDispatchLimit($"Groups {x}x{y}x{z} of an indirect record are past the {max} one may ask for and run nothing: shader=0x{compute.Address:X16}");
        return true;
    }

    // The physical axes of a dispatch's groups from its registers, as RenderRecorder.PhysicalGroups takes them from the
    // resolved program's input (ComputeStageInputResolver: the thread sizes' low 16 bits and the group ID enables).
    // runsYOnlyGroupsOnX: IRenderHost.RunsYOnlyGroupsOnX.
    internal static (uint X, uint Y, uint Z) PhysicalGroups(ComputeStageRegisters compute, uint groupsX, uint groupsY, uint groupsZ,
        bool runsYOnlyGroupsOnX)
    {
        Span<int> axisOrder = stackalloc int[3];
        RenderRecorder.GroupAxisOrder(compute.ThreadsX & 0xFFFFu, compute.ThreadsY & 0xFFFFu, compute.ThreadsZ & 0xFFFFu,
            compute.ThreadGroupIdXEnable, compute.ThreadGroupIdYEnable, compute.ThreadGroupIdZEnable, runsYOnlyGroupsOnX, axisOrder);
        Span<uint> logical = [groupsX, groupsY, groupsZ];
        Span<uint> physical = stackalloc uint[3];
        for (var axis = 0; axis < 3; axis++)
        {
            physical[axisOrder[axis]] = logical[axis];
        }

        return (physical[0], physical[1], physical[2]);
    }

    // Whether a direct dispatch's group counts are past the device's (the deferred runs leave such a dispatch to Dispatch).
    // Only a host with a resolve pool defers dispatch runs, and its programs run a Y-only program's groups on X.
    internal static bool ExceedsDeviceGroups(ComputeStageRegisters compute, uint dispatchInitiator, uint groupsX, uint groupsY, uint groupsZ,
        (uint X, uint Y, uint Z) max, bool runsYOnlyGroupsOnX = true)
    {
        if ((dispatchInitiator & DispatchInitiatorUseThreadDimensions) != 0)
        {
            return false;
        }

        var physical = PhysicalGroups(compute, groupsX, groupsY, groupsZ, runsYOnlyGroupsOnX);
        return ShaderCompiler.LocalDataShareSpill.ExceedsDevice(physical.X, physical.Y, physical.Z, max);
    }

    // A direct dispatch of a program whose LDS is in device memory runs its groups in chunks of the slots it binds; one
    // that needs more chunks than a dispatch records (LocalDataShareSpill.MaxChunks) runs nothing, decided before anything
    // of it is decoded, posted, consumed, reserved or recorded (RenderRecorder checks the same count before it reserves).
    private bool NeedsTooManySpillChunks(ComputeInputInfo input, ShaderProgramInfo program, ComputeStageRegisters compute,
        uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator)
    {
        if (program.Bindings?.Find(ShaderCompiler.Resources.DescriptorBindingKind.LocalDataShareSpill) is null)
        {
            return false;
        }

        if ((dispatchInitiator & DispatchInitiatorUseThreadDimensions) != 0)
        {
            groupsX = GroupsFromThreads(groupsX, compute.ThreadsX);
            groupsY = GroupsFromThreads(groupsY, compute.ThreadsY);
            groupsZ = GroupsFromThreads(groupsZ, compute.ThreadsZ);
        }

        var physical = RenderRecorder.PhysicalGroups(input, groupsX, groupsY, groupsZ, _host.RunsYOnlyGroupsOnX);
        var groups = ShaderCompiler.LocalDataShareSpill.ClampGroups(physical.X, physical.Y, physical.Z, _host.MaxComputeWorkGroupCount);
        var slots = ShaderCompiler.LocalDataShareSpill.Slots(ShaderCompiler.LocalDataShareSpill.GroupCount(groups.X, groups.Y, groups.Z),
            _host.LocalDataShareSpillCapacity);
        var chunks = ShaderCompiler.LocalDataShareSpill.ChunkCount(groups.X, groups.Y, groups.Z, slots);
        if (chunks <= ShaderCompiler.LocalDataShareSpill.MaxChunks)
        {
            return false;
        }

        RenderRecorder.WarnLocalDataShareSpill($"groups {groups.X}x{groups.Y}x{groups.Z} need {chunks} chunks of {slots} slots, " +
            $"past {ShaderCompiler.LocalDataShareSpill.MaxChunks}, and run nothing: shader=0x{compute.Address:X16}");
        return true;
    }

    private static long _dispatchLimitWarnings;

    // Rate-limited: the first dispatch past a device limit and each one that doubles their count are reported.
    internal static void WarnDispatchLimit(string message)
    {
        var count = Interlocked.Increment(ref _dispatchLimitWarnings);
        if ((count & (count - 1)) == 0)
        {
            Console.Error.WriteLine($"[GPU][WARN][DISPATCH_LIMIT] {message}: dispatches={count}.");
        }
    }

    // A dispatch's program resolved ahead of it on a resolving thread (ParallelProgramPrefetch): its pipeline's compile
    // starts there, while the dispatches queued before it run. Resolved at the take, it started only when the worker
    // reached the dispatch, so a scene's new compute programs compiled one after another with the worker waiting on each
    // (one title in-game: 4-30 s compiles, one in flight). Not for a program the take would not run as a pipeline (consumed,
    // an image copy, CPU-predicted writes, a linked program) or an empty direct dispatch. A decoded fill, copy or clear
    // the take may still stand in its place is not known here: its compile may go unused. True when a compile started.
    internal bool StartComputePipelineAhead(ComputeProgram computeProgram, uint groupsX, uint groupsY, uint groupsZ, bool indirect)
    {
        if (!computeProgram.Available || computeProgram.Consumed || computeProgram.ImageCopy is not null ||
            computeProgram.KnownWrite is not null || !computeProgram.Program.IsValid ||
            computeProgram.Input.Stage.Program is not { } program || program.Bindings is { CallTargetCount: not 0 } ||
            (!indirect && (groupsX == 0 || groupsY == 0 || groupsZ == 0)))
        {
            return false;
        }

        return _pipelines.TryStartComputePipelineAhead(computeProgram.Input, computeProgram.Program);
    }

    internal (long Used, long Unused, int Pending) TakeAheadCompileCounters() => _pipelines.TakeAheadCompileCounters();

    // Whether a direct dispatch runs no group (Dispatch records it skipped).
    internal static bool IsEmptyDirectDispatch(ComputeStageRegisters compute, uint dispatchInitiator, uint groupsX, uint groupsY, uint groupsZ) =>
        IsEmptyDispatch(compute, (dispatchInitiator & DispatchInitiatorUseThreadDimensions) != 0, groupsX, groupsY, groupsZ);

    // The record of a deferred direct dispatch from its rebound program, built as Dispatch builds it after the program
    // lookup. On a worker (serialOnly false), a program that is not plain, a decoded fill, copy or clear, or a linked program
    // returns null: the member rolls back to the command thread. On the render thread (serialOnly true) every case is
    // recorded as Dispatch records it, but a decoded word copy stays in the record instead of being posted.
    internal ResolvedDispatch? ResolveDeferredDispatch(ulong submitId, ComputeStageRegisters compute, uint groupsX, uint groupsY, uint groupsZ,
        uint dispatchInitiator, ComputeProgram computeProgram, bool serialOnly)
    {
        var record = _pool.RentDispatch();
        record.Debug = new DebugInformation(RecordedOperation.DispatchDirect, submitId, groupsX, groupsY, groupsZ, dispatchInitiator, compute.Address);
        record.Skipped = true;
        record.SubmitId = submitId;
        record.ShaderAddress = compute.Address;
        if ((dispatchInitiator & DispatchInitiatorUseThreadDimensions) == 0 && ExceedsDeviceGroups(compute, groupsX, groupsY, groupsZ, 0))
        {
            return record;
        }

        if (computeProgram.ImageCopy is not null || computeProgram.Consumed || !computeProgram.Available || computeProgram.KnownWrite is not null)
        {
            if (!serialOnly)
            {
                _pool.Return(record);
                return null;
            }

            if (computeProgram.ImageCopy is not null)
            {
                record.Program = computeProgram;
                record.Skipped = false;
                record.GroupsX = groupsX;
                record.GroupsY = groupsY;
                record.GroupsZ = groupsZ;
                record.IndirectArgumentsAddress = 0;
                return record;
            }

            if (computeProgram.Consumed || !computeProgram.Available)
            {
                return record;
            }
        }

        var input = computeProgram.Input;
        var program = input.Stage.Program ?? throw _host.Fatal($"The compute program is missing: shader=0x{compute.Address:X16}.");
        if (program.Bindings is { CallTargetCount: not 0 })
        {
            if (!serialOnly)
            {
                _pool.Return(record);
                return null;
            }

            if (SkipWhileLinkedModuleCompiles(input, computeProgram.Program, program))
            {
                return record;
            }
        }

        if (NeedsTooManySpillChunks(input, program, compute, groupsX, groupsY, groupsZ, dispatchInitiator))
        {
            return record;
        }

        // As Dispatch decodes it (a program with an exclusive or is never a metadata clear here).
        if ((ulong)groupsX * groupsY * groupsZ >= MetadataClearMinimumGroups)
        {
            DecodeMetadataClear(input, record);
        }

        record.ConstantFill = DecodeConstantFill(input, groupsX, groupsY, groupsZ);
        record.BoundedFill = DecodeBoundedFill(input, groupsX, groupsY, groupsZ, dispatchInitiator);
        record.MaskedHtileClear = DecodeMaskedHtileClear(input, groupsX, groupsY, groupsZ, dispatchInitiator);
        record.BoundedCopy = DecodeBoundedCopy(input, groupsX, groupsY, groupsZ, dispatchInitiator);
        record.ImageClear = TryDecodeImageClear(input, groupsX, groupsY, groupsZ, dispatchInitiator);
        record.ImageFill = DecodeImageFill(input, groupsX, groupsY, groupsZ, dispatchInitiator);
        record.HtileDepthClear = DecodeHtileDepthClear(input, groupsX, groupsY, groupsZ, dispatchInitiator);
        if (!serialOnly && (record.ConstantFill is not null || record.BoundedFill is not null || record.BoundedCopy is not null ||
                            record.ImageClear is not null || record.ImageFill is not null || record.MaskedHtileClear is not null))
        {
            _pool.Return(record);
            return null;
        }

        if ((dispatchInitiator & DispatchInitiatorUseThreadDimensions) != 0)
        {
            groupsX = GroupsFromThreads(groupsX, compute.ThreadsX);
            groupsY = GroupsFromThreads(groupsY, compute.ThreadsY);
            groupsZ = GroupsFromThreads(groupsZ, compute.ThreadsZ);
        }

        var hasStorageWrites = HasBufferWrites(input.Stage);
        foreach (var image in program.Images)
        {
            hasStorageWrites |= image.Written && image.Class == ImageResourceClass.Storage;
        }

        record.Skipped = false;
        record.Program = computeProgram;
        record.GroupsX = groupsX;
        record.GroupsY = groupsY;
        record.GroupsZ = groupsZ;
        record.IndirectArgumentsAddress = 0;
        record.GpuThreadCounts = false;
        record.HasStorageWrites = hasStorageWrites;
        if (!serialOnly)
        {
            StartComputePipeline(record);
        }

        return record;
    }

    // A dispatch queued for the render thread, which records dispatches in order and waits for each pipeline it needs,
    // starts its pipeline's compile when it resolves. The compiles of the dispatches queued behind one that waits for its
    // module then run on the free compiler slots meanwhile, instead of one at a time as the render thread reaches each.
    // A dispatch decoded as a fill, copy or clear, which the recorder may consume without its pipeline, or that runs no
    // group starts nothing. An image fill starts its own: only a host that holds a depth image over its bytes consumes it.
    // (Every direct dispatch carries metadata probes, which match only when the recorder checks them.)
    internal void StartComputePipeline(ResolvedDispatch record)
    {
        if (!record.Skipped && record.Program is { Available: true, Consumed: false, ImageCopy: null } computeProgram &&
            record.ConstantFill is null && record.BoundedFill is null && record.BoundedCopy is null && record.ImageClear is null &&
            (record.IndirectArgumentsAddress != 0 || record.GpuThreadCounts ||
             (record.GroupsX != 0 && record.GroupsY != 0 && record.GroupsZ != 0)))
        {
            // Only a provider that compiles asynchronously starts anything: a synchronous compile here would run before the
            // dispatch is queued.
            _pipelines.StartComputePipeline(computeProgram.Input, computeProgram.Program);
        }
    }

    // A program linked with the callees of its hit-group tables can take the driver minutes to compile, and the game
    // adds callees as it streams. Such programs are ray-traced passes that run every frame, so their dispatches are left
    // out while the module compiles instead of holding every queue behind it: the pass's output is stale for those
    // frames.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, long> LinkedCompileSkips = new();

    // Not every linked program is such a pass. A skipped dispatch that set up later work is lost for good (a
    // shader-call path whose first dispatches are skipped during its compile can leave an object out for the rest of
    // the session), so a dispatch first waits for its module, as an unlinked dispatch does, for at most
    // SHARPEMU_LINKED_COMPILE_WAIT_MS (default 5000, 0 = skip at once, at most 600000). A program whose compile
    // outlasts the bound is skipped while it compiles and never waited for again.
    internal static readonly long LinkedCompileWaitTicks =
        (long.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_LINKED_COMPILE_WAIT_MS"), out var waitMs) ? Math.Clamp(waitMs, 0, 600_000) : 5000) *
        System.Diagnostics.Stopwatch.Frequency / 1000;
    // This executor's bound (tests change it) and the programs whose compile outlasted it.
    internal long LinkedCompileWait = LinkedCompileWaitTicks;
    private readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, byte> _linkedCompileSlow = new();

    // A program whose module a session saw compile for minutes waits at most this long for it (default 250 ms,
    // SHARPEMU_LINKED_KNOWN_SLOW_WAIT_MS, never longer than LinkedCompileWait). That is time enough for a module
    // created from stored data, while a fresh compile would outlast LinkedCompileWait anyway and hold the stream for
    // nothing.
    internal static readonly long KnownSlowLinkedCompileWaitTicks =
        (long.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_LINKED_KNOWN_SLOW_WAIT_MS"), out var knownSlowMs) ? Math.Clamp(knownSlowMs, 0, 600_000) : 250) *
        System.Diagnostics.Stopwatch.Frequency / 1000;
    internal long KnownSlowLinkedCompileWait = KnownSlowLinkedCompileWaitTicks;
    // A module still compiling this long after its program's first dispatch waited is recorded as slow.
    internal long SlowLinkedCompileRecordTicks = 60 * System.Diagnostics.Stopwatch.Frequency;
    // When this session's first dispatch of each linked program began waiting for its module, and whether the program
    // was known slow then; removed once the module is ready.
    private readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, (long Started, bool KnownSlow)> _linkedCompileWaits = new();
    private readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, byte> _linkedCompileRecorded = new();

    // Polls until ready() holds, sleeping on the compile's completion when there is one, for at most boundTicks.
    internal static bool WaitForLinkedModule(Func<bool> ready, Func<Task?> completion, long boundTicks)
    {
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        while (true)
        {
            var left = boundTicks - (System.Diagnostics.Stopwatch.GetTimestamp() - started);
            if (left <= 0) return ready();
            // A completed compile whose pipeline is not ready yet polls with sleeps, as no compile does: the wait never spins.
            if (completion() is { IsCompleted: false } task)
            {
                // A failed compile surfaces where the pipeline is taken, as for an unlinked dispatch.
                VideoOut.HostWindowPump.Wait(task, TimeSpan.FromSeconds((double)left / System.Diagnostics.Stopwatch.Frequency));
            }
            else
            {
                Thread.Sleep(1);
            }

            if (ready()) return true;
        }
    }

    // Apart from its caller: the lambdas over its parameters would be made for every dispatch of a linked program.
    private bool WaitForLinkedModule(ComputeInputInfo input, ShaderProgram handle, long bound) =>
        WaitForLinkedModule(() => _pipelines.TryCreateComputePipeline(input, handle, out _),
            () => _pipelines.GetComputePipelineCompletion(handle), bound);

    private bool SkipWhileLinkedModuleCompiles(ComputeInputInfo input, ShaderProgram handle, ShaderProgramInfo program)
    {
        if (program.Bindings is not { CallTargetCount: not 0 }) return false;
        var ready = _pipelines.TryCreateComputePipeline(input, handle, out _);
        if (!ready && LinkedCompileWait > 0 && !_linkedCompileSlow.ContainsKey(program.Hash))
        {
            var waiting = System.Diagnostics.Stopwatch.GetTimestamp();
            var knownSlow = _pipelines.IsSlowLinkedCompile(program.Hash);
            _linkedCompileWaits.TryAdd(program.Hash, (waiting, knownSlow));
            var bound = knownSlow ? Math.Min(LinkedCompileWait, KnownSlowLinkedCompileWait) : LinkedCompileWait;
            using (VideoOut.RenderPhaseProfile.MeasureDetail(VideoOut.RenderPhaseProfile.Phase.ComputePipelineWait))
            using (SharpEmu.HLE.GuestClockHold.Scope.Begin())
            using (HostCompileStall.Shared.Begin())
            {
                ready = WaitForLinkedModule(input, handle, bound);
            }

            var waitedMs = (System.Diagnostics.Stopwatch.GetTimestamp() - waiting) * 1000 / System.Diagnostics.Stopwatch.Frequency;
            if (!ready) _linkedCompileSlow.TryAdd(program.Hash, 0);
            Console.Error.WriteLine(ready
                ? $"[GPU][INFO][LINKED_COMPILE] A dispatch waited {waitedMs} ms for its linked module: hash=0x{program.Hash:X16}."
                : knownSlow
                    ? $"[GPU][INFO][LINKED_COMPILE] A linked module a session saw compile for minutes still compiles after {waitedMs} ms; its dispatches are skipped until it is ready: hash=0x{program.Hash:X16}."
                    : $"[GPU][WARN][LINKED_COMPILE] A linked module still compiles after {waitedMs} ms; its dispatches are skipped until it is ready: hash=0x{program.Hash:X16}.");
        }

        if (_linkedCompileWaits.TryGetValue(program.Hash, out var wait))
        {
            NoteLinkedCompileWait(program.Hash, wait, ready);
        }

        if (ready) return false;
        var skipped = LinkedCompileSkips.AddOrUpdate(program.Hash, 1, static (_, count) => count + 1);
        if ((skipped & (skipped - 1)) == 0)
            Console.Error.WriteLine($"[GPU][WARN][LINKED_COMPILE] Dispatches of a linked program are skipped while its module compiles: hash=0x{program.Hash:X16} skipped={skipped}.");
        return true;
    }

    // The dispatches suspended on their pipeline (RenderRecorder.RecordDispatch keeps them).
    private readonly ComputeDispatchSuspensions _suspensions = new();
    private long _computeRetriesReused;

    /// <summary>Suspended dispatches that ran again on the program they prepared before, for tests.</summary>
    internal long ComputeRetriesReused => _computeRetriesReused;

    // What later sessions learn from a module this session waited for. Still compiling SlowLinkedCompileRecordTicks
    // after the first wait: slow (unless already known). Ready within LinkedCompileWait once the short bound of a known
    // slow program had run out: not slow. A module ready within the short bound was created from stored data and says
    // nothing about a fresh compile.
    private void NoteLinkedCompileWait(ulong hash, (long Started, bool KnownSlow) wait, bool ready)
    {
        var elapsed = System.Diagnostics.Stopwatch.GetTimestamp() - wait.Started;
        var milliseconds = elapsed * 1000 / System.Diagnostics.Stopwatch.Frequency;
        if (!ready)
        {
            if (!wait.KnownSlow && elapsed >= SlowLinkedCompileRecordTicks && _linkedCompileRecorded.TryAdd(hash, 0))
            {
                _pipelines.RecordLinkedCompile(hash, slow: true, milliseconds);
                Console.Error.WriteLine($"[GPU][INFO][LINKED_COMPILE] Recorded a linked module that compiles for minutes: hash=0x{hash:X16} compiling_ms={milliseconds}.");
            }

            return;
        }

        _linkedCompileWaits.TryRemove(hash, out _);
        if (wait.KnownSlow && _linkedCompileSlow.ContainsKey(hash) && elapsed < LinkedCompileWait)
        {
            _pipelines.RecordLinkedCompile(hash, slow: false, milliseconds);
            Console.Error.WriteLine($"[GPU][INFO][LINKED_COMPILE] Recorded a linked module that no longer compiles for minutes: hash=0x{hash:X16} ready_ms={milliseconds}.");
        }
    }

    // Thread-unit indirect dispatches whose kept operand (IndirectArgumentWindow) was converted to groups on the CPU.
    public static long KeptThreadOperandConversions;

    // The dispatch counts threads; the host counts groups of the shader's thread size.
    public static long ZeroGroupSkips;

    private static bool IsEmptyDispatch(ComputeStageRegisters compute, bool useThreadDimensions, uint groupsX, uint groupsY, uint groupsZ)
    {
        if (useThreadDimensions)
        {
            groupsX = GroupsFromThreads(groupsX, compute.ThreadsX);
            groupsY = GroupsFromThreads(groupsY, compute.ThreadsY);
            groupsZ = GroupsFromThreads(groupsZ, compute.ThreadsZ);
        }

        return groupsX == 0 || groupsY == 0 || groupsZ == 0;
    }

    public static uint GroupsFromThreads(uint threads, uint groupSize)
    {
        if (threads == 0)
        {
            return 0;
        }

        // (threads - 1) / size + 1 rounds up without overflow, as the GPU conversion does (SpirvDispatchThreads).
        var size = Math.Max(groupSize, 1u);
        return (threads - 1) / size + 1;
    }

    // SHARPEMU_SKIP_CS and the live skip list: what the program contributes, by its absence.
    internal static bool SkipsComputeProgram(ulong hash) =>
        SkippedComputePrograms.Contains(hash) || LiveSkips.Contains(hash);

    // Under a dump-triggered frame, what became of each dispatch: a pass that never ran leaves
    // no snapshot behind, so the list of dispositions is the only record of it.
    internal static void TraceFrameDispatch(IRenderHost host, string disposition, ulong shader, ulong hash, uint groupsX, uint groupsY, uint groupsZ, ulong indirect)
    {
        if (host.TraceFrameActive)
        {
            Console.Error.WriteLine(
                $"[FRAME-DISPATCH] {disposition} hash=0x{hash:X16} shader=0x{shader:X} groups={groupsX}x{groupsY}x{groupsZ} indirect=0x{indirect:X}");
        }
    }

    private BufferDescriptorWords DecodeBufferDescriptor(ResourceSnapshot resources, int index)
    {
        var words = resources.Buffers[index];
        if (words.Length < 4)
        {
            throw _host.Fatal($"A buffer descriptor is too short: index={index} words={words.Length}.");
        }

        return BufferDescriptorWords.From(words);
    }

    // A full overwrite of registered metadata by a compute shader becomes a tracked clear.
    // A clear of a metadata surface is a spread of workgroups over it; a one-group kernel
    // is a counter reset or an argument write whose buffer only happens to start where a
    // transient surface's HTILE was registered, and taken for a clear it never ran.
    private const ulong MetadataClearMinimumGroups = 2;

    // SHARPEMU_TRACE_HTILE=1 reports every metadata clear and HTILE store, not the first of each.
    public static readonly bool TraceHtile = Environment.GetEnvironmentVariable("SHARPEMU_TRACE_HTILE") == "1";

    // The buffers a metadata clear would overwrite, for the recorder to check against the host's
    // registered metadata (RenderRecorder.TryClearMetadata). A metadata clear is buffer stores and
    // nothing else: a dispatch that also reads or stores images, or writes through device
    // addresses, does real work beside the metadata - UE5's Nanite depth export writes the depth
    // surface and the HTILE that describes it in one dispatch - and dropping it loses that work and
    // leaves the surface marked cleared, so the next pass clears it again (Black Myth: Wukong's
    // characters and army failed every depth-equal base pass draw).
    private void DecodeMetadataClear(ComputeInputInfo input, ResolvedDispatch record)
    {
        var program = input.Stage.Program!;
        var resources = input.Stage.Resources;
        if (resources.Buffers.Length != program.Buffers.Length)
        {
            throw _host.Fatal($"The compute buffer count does not match the program: descriptors={resources.Buffers.Length} program={program.Buffers.Length}.");
        }

        if (program.HasBitwiseExclusiveOr || program.Images.Length != 0 || program.SamplerCount != 0 ||
            program.WritesDeviceAddresses || program.Buffers.Length == 0)
        {
            return;
        }

        var probes = record.MetadataClearBuffer;
        if (probes.Length < program.Buffers.Length)
        {
            probes = record.MetadataClearBuffer = new MetadataClearProbe[Math.Max(program.Buffers.Length, 4)];
        }

        var anyWritten = false;
        for (var i = 0; i < program.Buffers.Length; i++)
        {
            var resource = program.Buffers[i];
            var descriptor = DecodeBufferDescriptor(resources, i);
            var bytes = descriptor.Stride == 0 ? descriptor.RecordCount : (ulong)descriptor.RecordCount * descriptor.Stride;
            probes[i] = new MetadataClearProbe(descriptor.Address, bytes, descriptor.RecordCount, descriptor.Stride, resource.Written, resource.Read);
            anyWritten |= resource.Written;
        }

        record.MetadataClearCount = anyWritten ? program.Buffers.Length : 0;
    }

    // AGC's masked fill (HtileMaskedFill) is a depth clear when it zeroes the ZMask (bits 3:0) of every HTile dword it
    // stores, so every tile reads the clear value (DB_DEPTH_CLEAR), and it stores every record of its buffer: keep and
    // set have no ZMask bit, the buffer's records are four raw dwords (32_32_32_32_UINT, identity selects, no swizzle),
    // and the threads that run reach the last record (groups of 64 threads, or the thread count of a dispatch that counts
    // threads). The host takes it only over a whole registered HTile. Any other fill (one that keeps the ZMask, keeps the
    // depth, or reaches part of the buffer) is not a clear. Only a direct dispatch is decoded: the same kernel dispatched
    // with GPU-read counts runs unrecognized, and its HTile stays as the kernel wrote it.
    private (ulong Address, ulong Size)? DecodeHtileDepthClear(ComputeInputInfo input, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator)
    {
        const uint ZMask = 0xF;
        const uint IdentitySelects = 4 | (5 << 3) | (6 << 6) | (7 << 9);
        var program = input.Stage.Program!;
        var userData = input.Stage.Resources.UserData;
        if (program.HtileMaskedFill is not { } fill || program.UserDataBase != 0 ||
            fill.GroupScalarRegister != (uint)input.WorkgroupRegister || !input.GroupIdX || input.GroupIdY || input.GroupIdZ ||
            input.ThreadsX != ImageClearWaveSize || input.ThreadsY != 1 || input.ThreadsZ != 1 || groupsY != 1 || groupsZ != 1 ||
            Math.Max(fill.ResourceScalarRegister, Math.Max(fill.KeepScalarRegister, fill.SetScalarRegister)) + 4 > userData.Length)
        {
            return null;
        }

        var descriptor = BufferDescriptorWords.From(userData.AsSpan((int)fill.ResourceScalarRegister, 4));
        if (descriptor.Stride != 4 * sizeof(uint) || descriptor.Format != BufferDescriptorWords.Format32x4UInt ||
            descriptor.DestinationSelectXYZW != IdentitySelects || descriptor.SwizzleEnabled || descriptor.AddThreadId ||
            descriptor.RecordCount == 0 || (ulong)groupsX * ((dispatchInitiator & DispatchInitiatorUseThreadDimensions) != 0 ? 1 : ImageClearWaveSize) <
                descriptor.RecordCount)
        {
            return null;
        }

        for (var word = 0; word < 4; word++)
        {
            if ((userData[(int)fill.KeepScalarRegister + word] & ZMask) != 0 || (userData[(int)fill.SetScalarRegister + word] & ZMask) != 0)
            {
                return null;
            }
        }

        return (descriptor.Address, (ulong)descriptor.RecordCount * descriptor.Stride);
    }

    // Recognizes a dispatch that fills one formatted buffer with a single value over every record.
    public ComputeImageClear? TryDecodeImageClear(ComputeInputInfo input, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator) =>
        TryDecodeUserDataFill(input, groupsX, groupsY, groupsZ, dispatchInitiator) ??
        TryDecodeLoadedValueFill(input, groupsX, groupsY, groupsZ) ??
        TryDecodeConstantFill(input, groupsX, groupsY, groupsZ);

    // AGC's constant fill kernel: one formatted dword buffer written at every thread index with a
    // value the program moves from a constant (a DCC or CMask clear code).
    private ComputeImageClear? TryDecodeConstantFill(ComputeInputInfo input, uint groupsX, uint groupsY, uint groupsZ)
    {
        var program = input.Stage.Program ?? throw _host.Fatal("The compute stage has no program.");
        var resources = input.Stage.Resources;
        if (program.ConstantStoreValue is not { } value ||
            program.Buffers.Length != 1 || resources.Buffers.Length != 1 || resources.Buffers[0].Length != 4 ||
            program.Images.Length != 0 || program.SamplerCount != 0 || program.UsesDeviceAddresses)
        {
            return null;
        }

        var info = program.Buffers[0];
        var descriptor = BufferDescriptorWords.From(resources.Buffers[0]);
        var threads = (ulong)groupsX * input.ThreadsX;
        if (!info.Formatted || !info.Written || info.Read || info.Atomic || info.Scalar || info.MaxByteExtent != sizeof(uint) ||
            descriptor.Stride != sizeof(uint) || descriptor.Format != BufferDescriptorWords.Format32UInt || descriptor.SwizzleEnabled ||
            descriptor.IndexStride != 0 || descriptor.AddThreadId || descriptor.RecordCount == 0 ||
            input.ThreadsX != ImageClearWaveSize || input.ThreadsY != 1 || input.ThreadsZ != 1 || input.WaveSize != ImageClearWaveSize ||
            groupsX == 0 || groupsY != 1 || groupsZ != 1 || threads != descriptor.RecordCount ||
            !input.GroupIdX || input.GroupIdY || input.GroupIdZ || input.ThreadIdCount != 1 ||
            (input.DispatchThreadDimensions && input.DispatchThreadsX != threads))
        {
            return null;
        }

        var size = descriptor.Footprint() ?? throw _host.Fatal($"The compute buffer footprint overflows: stride={descriptor.Stride} records={descriptor.RecordCount}.");
        return new ComputeImageClear(descriptor, value, size);
    }

    // The buffer a loaded-value fill reads its value from and the one it fills, of a program with two buffers.
    private static bool FindLoadedValueFillBuffers(ShaderProgramInfo program, out int source, out int target)
    {
        source = -1;
        target = -1;
        for (var index = 0; index < 2; index++)
        {
            var info = program.Buffers[index];
            if (info.Scalar && info.Read && !info.Written && !info.Atomic && info.MaxByteExtent == sizeof(uint))
            {
                source = index;
            }
            else if (info.Formatted && info.Written && !info.Read && !info.Atomic && !info.Scalar && info.MaxByteExtent == sizeof(uint))
            {
                target = index;
            }
        }

        return source >= 0 && target >= 0;
    }

    // The fill shader AGC titles use for DCC and CMask clears: each thread stores one dword it loaded
    // with s_buffer_load_dword from a one-record constant buffer, at its global thread index.
    private ComputeImageClear? TryDecodeLoadedValueFill(ComputeInputInfo input, uint groupsX, uint groupsY, uint groupsZ)
    {
        var program = input.Stage.Program ?? throw _host.Fatal("The compute stage has no program.");
        var resources = input.Stage.Resources;
        if (program.Buffers.Length != 2 || resources.Buffers.Length != 2 || program.Images.Length != 0 || program.SamplerCount != 0 ||
            program.UsesDeviceAddresses || resources.Images.Length != 0 || resources.Samplers.Length != 0 ||
            resources.Buffers[0].Length != 4 || resources.Buffers[1].Length != 4)
        {
            return null;
        }

        if (!FindLoadedValueFillBuffers(program, out var source, out var target))
        {
            return null;
        }

        var descriptor = BufferDescriptorWords.From(resources.Buffers[target]);
        var valueDescriptor = BufferDescriptorWords.From(resources.Buffers[source]);
        var threads = (ulong)groupsX * input.ThreadsX;
        if (descriptor.Stride != sizeof(uint) || descriptor.Format != BufferDescriptorWords.Format32UInt || descriptor.SwizzleEnabled ||
            descriptor.IndexStride != 0 || descriptor.AddThreadId || descriptor.RecordCount == 0 ||
            input.ThreadsX != ImageClearWaveSize || input.ThreadsY != 1 || input.ThreadsZ != 1 || input.WaveSize != ImageClearWaveSize ||
            groupsX == 0 || groupsY != 1 || groupsZ != 1 || threads != descriptor.RecordCount ||
            !input.GroupIdX || input.GroupIdY || input.GroupIdZ || input.ThreadIdCount != 1 ||
            (input.DispatchThreadDimensions && input.DispatchThreadsX != threads) ||
            valueDescriptor.Address == 0)
        {
            return null;
        }

        Span<byte> value = stackalloc byte[sizeof(uint)];
        if (!_host.TryReadGuest(valueDescriptor.Address, value))
        {
            return null;
        }

        var size = descriptor.Footprint() ?? throw _host.Fatal($"The compute buffer footprint overflows: stride={descriptor.Stride} records={descriptor.RecordCount}.");
        return new ComputeImageClear(descriptor, System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(value), size);
    }

    // A portable program (PortableBufferWord) keeps only the stride's flags; it reads the stride. A program compiled
    // with its strides in shader data (PackedStride 0, the SPIR-V translator) was specialized for no stride at all, and one
    // that reads the flags too for any.
    private static bool SameStride(uint specialized, uint descriptor) =>
        specialized is 0 or PortableBufferWord.RuntimeFlags ||
        specialized == (PortableBufferWord.Enabled ? descriptor & ~PortableBufferWord.StrideMask : descriptor);

    private ComputeImageClear? TryDecodeUserDataFill(ComputeInputInfo input, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator)
    {
        var program = input.Stage.Program ?? throw _host.Fatal("The compute stage has no program.");
        var resources = input.Stage.Resources;
        if (program.Buffers.Length != 1 || resources.Buffers.Length != 1 || program.Images.Length != 0 || program.SamplerCount != 0 ||
            program.UsesDeviceAddresses || resources.Images.Length != 0 || resources.Samplers.Length != 0)
        {
            return null;
        }

        var resource = program.Buffers[0];
        var words = resources.Buffers[0];
        if (words.Length != 4)
        {
            return null;
        }

        var descriptor = BufferDescriptorWords.From(words);
        if (!resource.Formatted || !resource.Written || resource.Read || resource.Atomic || resource.Scalar || resource.MaxByteExtent != ImageClearStride ||
            descriptor.Stride != ImageClearStride || descriptor.Format != BufferDescriptorWords.Format32x4UInt || descriptor.SwizzleEnabled ||
            descriptor.IndexStride != 0 || descriptor.AddThreadId || !SameStride(resource.PackedStride, descriptor.PackedStride) ||
            program.UserDataBase != 0 || resources.UserData.Length != ImageClearUserDataCount)
        {
            return null;
        }

        for (var i = 0; i < words.Length; i++)
        {
            if (words[i] != resources.UserData[i])
            {
                return null;
            }
        }

        var clear = resources.UserData[4];
        if (resources.UserData[5] != clear || resources.UserData[6] != clear || resources.UserData[7] != clear)
        {
            return null;
        }

        var fullDispatch =
            input.DispatchThreadDimensions && input.ThreadsX == ImageClearWaveSize && input.ThreadsY == 1 && input.ThreadsZ == 1 &&
            groupsX != 0 && groupsY == 1 && groupsZ == 1 &&
            input.DispatchThreadsX == groupsX && input.DispatchThreadsY == 1 && input.DispatchThreadsZ == 1 &&
            input.GroupIdX && !input.GroupIdY && !input.GroupIdZ &&
            input.ThreadIdCount == 1 && input.WaveSize == ImageClearWaveSize && !input.ThreadGroupSizeEnabled &&
            dispatchInitiator == ImageClearDispatchInitiator && groupsX % input.ThreadsX == 0 && descriptor.RecordCount == groupsX;
        var size = descriptor.Footprint() ?? throw _host.Fatal($"The compute buffer footprint overflows: stride={descriptor.Stride} records={descriptor.RecordCount}.");
        if (!fullDispatch || size == 0)
        {
            return null;
        }

        return new ComputeImageClear(descriptor, clear, size);
    }


    // A constant fill that covers a whole image or DCC metadata becomes a clear (RenderRecorder.TryConsume).
    // Anything else, including a fill of plain buffer memory, runs as the guest wrote it.
    private ConstantFillCandidate? DecodeConstantFill(ComputeInputInfo input, uint groupsX, uint groupsY, uint groupsZ)
    {
        var program = input.Stage.Program!;
        if (program.ConstantFill is not { } fill || program.UserDataBase != 0)
        {
            return null;
        }

        var userData = input.Stage.Resources.UserData;
        if (fill.GroupScalarRegister != (uint)input.WorkgroupRegister || !input.GroupIdX || input.GroupIdY || input.GroupIdZ ||
            input.ThreadsX != ImageClearWaveSize || input.ThreadsY != 1 || input.ThreadsZ != 1 || groupsY != 1 || groupsZ != 1 ||
            fill.DestinationScalarResource + 4 > userData.Length || fill.SourceScalarResource + 4 > userData.Length)
        {
            return null;
        }

        var destination = BufferDescriptorWords.From(userData.AsSpan((int)fill.DestinationScalarResource, 4));
        var source = BufferDescriptorWords.From(userData.AsSpan((int)fill.SourceScalarResource, 4));
        Span<byte> valueBytes = stackalloc byte[sizeof(uint)];
        if (destination.Format != Format32UInt || destination.Stride != sizeof(uint) || destination.SwizzleEnabled || destination.AddThreadId ||
            (ulong)groupsX * input.ThreadsX != destination.RecordCount || source.RecordCount == 0 ||
            !_host.TryReadGuest(source.Address, valueBytes))
        {
            return null;
        }

        var value = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(valueBytes);
        return new ConstantFillCandidate(destination.Address, (ulong)destination.RecordCount * sizeof(uint), value);
    }

    private const uint Format32SInt = 21;
    private const uint Format32Float = 22;
    private const ulong DescriptorAddressMask = 0x0000_FFFF_FFFF_FFFFul;

    internal static HtileDepthClear? DecodeMaskedHtileClear(ComputeInputInfo input, uint groupsX, uint groupsY, uint groupsZ, uint initiator)
    {
        if (input.Stage.Program is not { UserDataBase: 0, HtileMaskShader: { } shader } program ||
            shader.GroupRegister != input.WorkgroupRegister || !input.GroupIdX || input.GroupIdY || input.GroupIdZ || input.ThreadIdCount < 1 ||
            input.ThreadsX != 64 || input.ThreadsY != 1 || input.ThreadsZ != 1 || groupsY != 1 || groupsZ != 1)
        {
            return null;
        }

        var userData = input.Stage.Resources.UserData;
        var userCount = Math.Min(program.UserDataCount, (uint)userData.Length);
        if (shader.AddressRegister + 1 >= userCount || shader.KeepRegister >= userCount || shader.ValueRegister >= userCount)
        {
            return null;
        }

        var address = userData[(int)shader.AddressRegister] | ((ulong)userData[(int)shader.AddressRegister + 1] << 32);
        var value = userData[(int)shader.ValueRegister];
        var keep = userData[(int)shader.KeepRegister];
        var threads = (initiator & DispatchInitiatorUseThreadDimensions) != 0 ? groupsX : (ulong)groupsX * input.ThreadsX;
        var size = threads * (4 * sizeof(uint));
        // HTILE packs the depth range above bits 4..11. A depth-only clear preserves all of those
        // stencil/VRS bits; a combined fast clear writes the stencil clear code and preserves bits 10..11.
        // Both encodings below have ZMASK = 0 and an endpoint Z range.
        const ulong blockSize = 0x8000;
        var depthWord = (keep, value) switch
        {
            (0x00000ff0, 0x00000000 or 0xfffc0000) => value,
            (0x00000c00, 0x000000f0 or 0xfffc00f0) => value & ~0x000000f0u,
            _ => uint.MaxValue,
        };
        if (depthWord == uint.MaxValue || address == 0 || size == 0 ||
            size > 1UL << 32 || (address | size) % blockSize != 0 || address > DescriptorAddressMask || size - 1 > DescriptorAddressMask - address)
        {
            return null;
        }

        return new HtileDepthClear(address, size, depthWord == 0xfffc0000 ? 1f : 0f);
    }

    private KernelFillCandidate? DecodeBoundedFill(ComputeInputInfo input, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator)
    {
        var program = input.Stage.Program!;
        if (program.BoundedFill is not { } fill)
        {
            return null;
        }

        if (program.UserDataBase != 0 || fill.GroupScalarRegister != (uint)input.WorkgroupRegister || !input.GroupIdX || input.GroupIdY || input.GroupIdZ ||
            input.ThreadIdCount < 1 || input.ThreadsX != ImageClearWaveSize || input.ThreadsY != 1 || input.ThreadsZ != 1 ||
            groupsX == 0 || groupsY != 1 || groupsZ != 1)
        {
            return Refuse<KernelFillCandidate>(program,
                $"shape group=s{fill.GroupScalarRegister}/s{input.WorkgroupRegister} ids={input.GroupIdX}{input.GroupIdY}{input.GroupIdZ} tid={input.ThreadIdCount} " +
                $"local={input.ThreadsX}x{input.ThreadsY}x{input.ThreadsZ} dispatch={groupsX}x{groupsY}x{groupsZ} base={program.UserDataBase}");
        }

        var userData = input.Stage.Resources.UserData;
        Span<uint> destinationWords = stackalloc uint[4];
        for (var word = 0; word < destinationWords.Length; word++)
        {
            if (!TryResolveFillWord(fill.Destination[word], userData, out destinationWords[word]))
            {
                return Refuse<KernelFillCandidate>(program, $"destination word {word} unreadable");
            }
        }

        var destination = BufferDescriptorWords.From(destinationWords);
        uint start = 0;
        uint value;
        if (!TryResolveFillWord(fill.Count, userData, out var count) ||
            (fill.Start is { } startWord && !TryResolveFillWord(startWord, userData, out start)))
        {
            return Refuse<KernelFillCandidate>(program, "range unreadable");
        }

        if (fill.ConstantValue is { } constant)
        {
            value = constant;
        }
        else if (fill.Value is not { } valueWord || !TryResolveFillWord(valueWord, userData, out value))
        {
            return Refuse<KernelFillCandidate>(program, "value unreadable");
        }

        // A pattern of differing words (an RGBA16F clear colour is two) can only be an image
        // clear; DCC metadata takes one repeated word.
        var candidate = new KernelFillCandidate { Value = value, PatternLength = 1, Uniform = true };
        Span<uint> patternWords = candidate.Pattern;
        patternWords[0] = value;
        if (fill.Pattern is { } pattern)
        {
            var length = (uint)pattern.Length;
            if (length > patternWords.Length || (fill.PatternLength is { } lengthWord &&
                (!TryResolveFillWord(lengthWord, userData, out length) || length == 0 || length > pattern.Length)))
            {
                return Refuse<KernelFillCandidate>(program, "pattern length");
            }

            for (var word = 1; word < length; word++)
            {
                if (!TryResolveFillWord(pattern[word], userData, out patternWords[word]))
                {
                    return Refuse<KernelFillCandidate>(program, $"pattern word {word} unreadable");
                }

                candidate.Uniform &= patternWords[word] == value;
            }

            candidate.PatternLength = (int)length;
        }

        if (destination.Stride != sizeof(uint) || destination.SwizzleEnabled || destination.AddThreadId || destination.OutOfBounds != 0 ||
            destination.Type != 0 || (destination.Address & 3) != 0 ||
            (fill.Formatted && destination.Format is not (Format32UInt or Format32SInt or Format32Float)))
        {
            return Refuse<KernelFillCandidate>(program,
                $"descriptor stride={destination.Stride} swizzle={destination.SwizzleEnabled} tid={destination.AddThreadId} oob={destination.OutOfBounds} " +
                $"type={destination.Type} format={destination.Format} address=0x{destination.Address:X}");
        }

        var threads = (dispatchInitiator & DispatchInitiatorUseThreadDimensions) != 0 ? groupsX : (ulong)groupsX * input.ThreadsX;
        var written = Math.Min(count, threads);
        if (threads > uint.MaxValue || (ulong)start + written > uint.MaxValue)
        {
            return Refuse<KernelFillCandidate>(program, $"overflow threads={threads} start={start} count={count}");
        }

        var end = Math.Min((ulong)start + written, destination.RecordCount);
        if (end <= start)
        {
            return null;
        }

        // A fill that is not DCC metadata may be a whole image the host can clear instead. The
        // pattern repeats from the thread index, so it starts at the first byte only from zero.
        if (!candidate.Uniform && start != 0)
        {
            return Refuse<KernelFillCandidate>(program, $"pattern length={candidate.PatternLength} varies from start={start}");
        }

        candidate.Address = destination.Address + (ulong)start * sizeof(uint);
        candidate.Size = (end - start) * sizeof(uint);
        return candidate;
    }

    private BoundedCopyCandidate? DecodeBoundedCopy(ComputeInputInfo input, uint groupsX, uint groupsY, uint groupsZ, uint dispatchInitiator)
    {
        var program = input.Stage.Program!;
        if (program.BoundedCopy is not { } copy || !BoundedCopyEnabled)
        {
            return null;
        }

        if (program.UserDataBase != 0 || copy.GroupScalarRegister != (uint)input.WorkgroupRegister || !input.GroupIdX || input.GroupIdY || input.GroupIdZ ||
            input.ThreadIdCount < 1 || input.ThreadsX != ImageClearWaveSize || input.ThreadsY != 1 || input.ThreadsZ != 1 ||
            groupsX == 0 || groupsY != 1 || groupsZ != 1)
        {
            _host.NoteKernelFillFallback("copy-shape");
            return Refuse<BoundedCopyCandidate>(program, $"copy shape dispatch={groupsX}x{groupsY}x{groupsZ} local={input.ThreadsX}x{input.ThreadsY}x{input.ThreadsZ}");
        }

        var userData = input.Stage.Resources.UserData;
        Span<uint> sourceWords = stackalloc uint[4];
        Span<uint> destinationWords = stackalloc uint[4];
        for (var word = 0; word < 4; word++)
        {
            if (!TryResolveFillWord(copy.Source[word], userData, out sourceWords[word]) ||
                !TryResolveFillWord(copy.Destination[word], userData, out destinationWords[word]))
            {
                _host.NoteKernelFillFallback("copy-unreadable");
                return Refuse<BoundedCopyCandidate>(program, $"copy descriptor word {word} unreadable");
            }
        }

        if (!TryResolveFillWord(copy.Count, userData, out var count) || !TryResolveFillWord(copy.Modulus, userData, out var modulus))
        {
            _host.NoteKernelFillFallback("copy-unreadable");
            return Refuse<BoundedCopyCandidate>(program, "copy range unreadable");
        }

        // A masked index repeats with the period mask + 1 only when the mask is a run of low bits.
        var period = !copy.MaskIndex ? modulus
            : (modulus & (modulus + 1)) == 0 ? (ulong)modulus + 1
            : 0;
        if (period == 0)
        {
            _host.NoteKernelFillFallback(copy.MaskIndex ? "copy-mask" : "copy-descriptor");
            return Refuse<BoundedCopyCandidate>(program, $"copy index {(copy.MaskIndex ? "mask" : "modulus")}=0x{modulus:X}");
        }

        var source = BufferDescriptorWords.From(sourceWords);
        var destination = BufferDescriptorWords.From(destinationWords);
        var threads = (dispatchInitiator & DispatchInitiatorUseThreadDimensions) != 0 ? groupsX : (ulong)groupsX * input.ThreadsX;
        var words = Math.Min(Math.Min((ulong)count, threads), destination.RecordCount);
        // A modulus is the source length as the title gave it; a masked index reads no
        // further than the threads that run.
        var sourceLength = copy.MaskIndex ? Math.Min(period, Math.Max(words, 1)) : period;
        if (!IsPlainWordBuffer(source) || !IsPlainWordBuffer(destination) || source.Format != destination.Format ||
            sourceLength > source.RecordCount)
        {
            _host.NoteKernelFillFallback("copy-descriptor");
            return Refuse<BoundedCopyCandidate>(program,
                $"copy src=0x{source.Address:X}/{source.Format}/{source.Stride}/{source.OutOfBounds} dst=0x{destination.Address:X}/{destination.Format}/{destination.Stride}/{destination.OutOfBounds} " +
                $"period={period} records={source.RecordCount}");
        }

        if (words == 0)
        {
            return null;
        }

        // The modulus the host repeats the source by is its length in words.
        return new BoundedCopyCandidate(destination.Address, source.Address, sourceLength, words);
    }

    private static readonly bool BoundedCopyEnabled = Environment.GetEnvironmentVariable("SHARPEMU_HOST_BOUNDED_COPY") != "0";

    private static readonly bool PostedWordCopyEnabled = Environment.GetEnvironmentVariable("SHARPEMU_POSTED_WORD_COPY") != "0";

    private static bool IsPlainWordBuffer(BufferDescriptorWords descriptor) =>
        descriptor.Stride == sizeof(uint) && !descriptor.SwizzleEnabled && !descriptor.AddThreadId && descriptor.OutOfBounds == 0 &&
        descriptor.Type == 0 && (descriptor.Address & 3) == 0 && descriptor.Format is Format32UInt or Format32SInt or Format32Float;

    private static T? Refuse<T>(ShaderProgramInfo program, string reason)
        where T : struct
    {
        Diagnostics.DccWriterTrace.Refuse(program.Hash, reason);
        return null;
    }

    // landedOnly: false as well for a word the GPU has yet to write, instead of a wait for it.
    private bool TryResolveFillWord(Pipelines.FillWord word, ReadOnlySpan<uint> userData, out uint value, bool landedOnly = false)
    {
        value = 0;
        switch (word.Source)
        {
            case Pipelines.FillWordSource.UserData:
                if (word.Register >= userData.Length)
                {
                    return false;
                }

                value = userData[(int)word.Register];
                return true;
            case Pipelines.FillWordSource.BufferResource:
            {
                if (word.Register + 4 > userData.Length)
                {
                    return false;
                }

                var resource = BufferDescriptorWords.From(userData.Slice((int)word.Register, 4));
                var size = resource.Stride == 0 ? resource.RecordCount : (ulong)resource.Stride * resource.RecordCount;
                var offset = (ulong)word.Offset & ~3ul;
                if (offset > size || size - offset < sizeof(uint))
                {
                    return true;
                }

                return TryReadFillWord((resource.Address & ~3ul) + offset, landedOnly, out value);
            }
            case Pipelines.FillWordSource.Pointer:
                return TryReadPointer(word.Register, userData, out var pointer) && TryReadFillWord(pointer + (ulong)word.Offset, landedOnly, out value);
            case Pipelines.FillWordSource.IndirectPointer:
            {
                if (!TryReadPointer(word.Register, userData, out var outer) ||
                    !TryReadFillWord(outer + (ulong)word.PointerOffset, landedOnly, out var low) ||
                    !TryReadFillWord(outer + (ulong)word.PointerOffset + sizeof(uint), landedOnly, out var high))
                {
                    return false;
                }

                var inner = ((low | ((ulong)high << 32)) & DescriptorAddressMask) & ~3ul;
                return TryReadFillWord(inner + (ulong)word.Offset, landedOnly, out value);
            }
            default:
                return false;
        }
    }

    private static bool TryReadPointer(uint register, ReadOnlySpan<uint> userData, out ulong pointer)
    {
        pointer = 0;
        if (register + 2 > userData.Length)
        {
            return false;
        }

        pointer = ((userData[(int)register] | ((ulong)userData[(int)register + 1] << 32)) & DescriptorAddressMask) & ~3ul;
        return pointer != 0;
    }

    private bool TryReadFillWord(ulong address, bool landedOnly, out uint value)
    {
        value = 0;
        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        if (address == 0 || !(landedOnly ? _host.TryReadGuestIfLanded(address, bytes) : _host.TryReadGuest(address, bytes)))
        {
            return false;
        }

        value = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(bytes);
        return true;
    }
}
