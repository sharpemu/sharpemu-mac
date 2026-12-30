// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Rendering;

public sealed partial class RenderExecutor
{
    public PendingGpuWrites PendingWrites { get; }

    internal GpuCommands.IndirectArgumentWindow? IndirectArguments { get; set; }
    private readonly List<PendingMark> _argumentWriteRanges = new();

    // The indirect-argument window of a draw or dispatch this executor records behind the thread that interprets its stream
    // (a host that defers whole draws and dispatches: CommandStreamTranslation.RunDeferred, DrainPendingDraws), as its
    // packet saw it: the window of the packet's queue (IndirectArguments belongs to the interpreting thread, which moves it
    // to another queue at each submission) and its generation, the record the packet fetched for itself while the window
    // held it (Keeper: the work's own writes over it keep its operand) and the operand the packet fetched (Operand).
    internal readonly record struct DeferredArgumentWindow(GpuCommands.IndirectArgumentWindow? Window, long Generation,
        GpuCommands.IndirectArgumentWindow.Read? Keeper, byte[]? Operand);

    // Set around the recording of deferred work; null while records are made on the interpreting thread.
    internal DeferredArgumentWindow? DeferredArguments { get; set; }

    // The window's thread-safe counterpart of PreserveIndirectReads for deferred work.
    private long NoteDeferredWrites(in DeferredArgumentWindow deferred, out bool overlaps)
    {
        overlaps = false;
        if (deferred.Window is { } window)
            foreach (var mark in _argumentWriteRanges)
                overlaps |= window.BeforeDeferredWrite(mark.Address, mark.Size, deferred.Keeper, deferred.Generation);

        var sequence = _recorder.NextSequence();
        if (sequence != 0)
            foreach (var mark in _argumentWriteRanges)
                PendingWrites.Mark(mark.Address, mark.Size, sequence, mark.Kind);
        return sequence;
    }

    // An operand read can post work to the render thread. Take the writer's sequence only
    // after the read, and publish all its marks together.
    private long PreserveIndirectReads(out bool overlaps)
    {
        overlaps = false;
        foreach (var mark in _argumentWriteRanges)
            overlaps |= IndirectArguments!.BeforeShaderWrite(mark.Address, mark.Size);
        var sequence = _recorder.NextSequence();
        if (sequence != 0)
            foreach (var mark in _argumentWriteRanges)
                PendingWrites.Mark(mark.Address, mark.Size, sequence, mark.Kind);
        return sequence;
    }

    private void Record(ResolvedDraw record)
    {
        if (DeferredArguments is { } deferred)
        {
            _argumentWriteRanges.Clear();
            MarkPendingWrites(record, _argumentWriteRanges);
            record.Sequence = NoteDeferredWrites(deferred, out _);
        }
        else if (IndirectArguments is not null)
        {
            // A previous record can fail during collection, preservation or sequence allocation.
            _argumentWriteRanges.Clear();
            MarkPendingWrites(record, _argumentWriteRanges);
            record.Sequence = PreserveIndirectReads(out _);
        }
        else
        {
            record.Sequence = _recorder.NextSequence();
            if (record.Sequence != 0) MarkPendingWrites(record);
        }
        _recorder.Record(record);
    }

    private void Record(ResolvedDispatch record)
    {
        if (!record.Skipped && DeferredArguments is { } deferred)
        {
            // The packet's fetch settled every earlier writer of a held record first (IndirectArgumentWindow.Fetch).
            if (record.IndirectArgumentsAddress != 0)
                record.FetchedArguments = deferred.Operand;
            _argumentWriteRanges.Clear();
            CollectDispatchWrites(record, _argumentWriteRanges);
            record.Sequence = NoteDeferredWrites(deferred, out record.WritesFetchedArguments);
        }
        else if (!record.Skipped && IndirectArguments is { } window)
        {
            if (record.IndirectArgumentsAddress != 0)
                record.FetchedArguments = window.DispatchOperand;
            _argumentWriteRanges.Clear();
            CollectDispatchWrites(record, _argumentWriteRanges);
            record.Sequence = PreserveIndirectReads(out record.WritesFetchedArguments);
        }
        else
        {
            record.Sequence = _recorder.NextSequence();
            if (record.Sequence != 0) MarkPendingWrites(record);
        }
        _recorder.Record(record);
    }

    private void MarkPendingWrites(ResolvedDraw record, List<PendingMark>? into = null)
    {
        var sequence = record.Sequence;
        switch (record.Kind)
        {
            case ResolvedDrawKind.Draw:
            case ResolvedDrawKind.Tessellation:
                MarkTargets(record, sequence, into);
                MarkStageWrites(record.State.Programs.VertexInput.StageRef, sequence, into);
                if (record.State.Programs.Tessellation is { } tessellation)
                {
                    MarkStageWrites(tessellation.Hull.Input.StageRef, sequence, into);
                    if (tessellation.Hull.Input.StageRef.Program?.Frontend?.TessellationLocalDataRing is { } ring)
                        MarkRange(ring.Address, ring.Bytes, sequence, PendingWriteKind.Buffer, into);
                }
                if (record.State.PixelActive)
                {
                    MarkStageWrites(record.State.Programs.PixelInput.StageRef, sequence, into);
                }

                break;
            case ResolvedDrawKind.ClearColorTargets:
            case ResolvedDrawKind.ColorFastClearElimination:
                MarkTargets(record, sequence, into);
                break;
            case ResolvedDrawKind.MultisampleResolve:
                Mark(record.ResolveDestination.Resolution.Request.Description.Data, sequence, PendingWriteKind.Target, into);
                break;
            case ResolvedDrawKind.DepthStencilCopy:
                Mark(record.CopyWrite.Description.Data, sequence, PendingWriteKind.Target, into);
                break;
        }
    }

    private void MarkPendingWrites(ResolvedDispatch record) => MarkDispatchWrites(record, record.Sequence, null);

    internal void CollectDrawTargets(ResolvedDraw record, List<PendingMark> into) => MarkTargets(record, 0, into);

    internal void CollectDrawStageWrites(ResolvedDraw record, List<PendingMark> into)
    {
        if (record.Kind != ResolvedDrawKind.Draw || record.State.Programs is not { } programs) return;
        MarkStageWrites(programs.VertexInput.StageRef, 0, into);
        if (record.State.PixelActive) MarkStageWrites(programs.PixelInput.StageRef, 0, into);
    }

    // The marks a dispatch record would make, collected for a deferred dispatch's finalization.
    internal void CollectDispatchWrites(ResolvedDispatch record, List<PendingMark> into) => MarkDispatchWrites(record, 0, into);

    private void MarkDispatchWrites(ResolvedDispatch record, long sequence, List<PendingMark>? into)
    {
        if (record.Skipped)
        {
            return;
        }

        if (record.Program.ImageCopy is { } imageCopy)
        {
            MarkRange(imageCopy.Destination.Description.Data.Address, imageCopy.Destination.Description.Data.Size, sequence, PendingWriteKind.Target, into);
            return;
        }
        MarkStageWrites(record.Program.Input.StageRef, sequence, into);
        if (record.ConstantFill is { } fill)
        {
            MarkRange(fill.Address, fill.Size, sequence, PendingWriteKind.Fill, into);
        }

        if (record.BoundedFill is { } bounded)
        {
            MarkRange(bounded.Address, bounded.Size, sequence, PendingWriteKind.Fill, into);
        }

        if (record.BoundedCopy is { } copy)
        {
            MarkRange(copy.Destination, copy.Words * sizeof(uint), sequence, PendingWriteKind.Copy, into);
        }

        if (record.ImageClear is { } clear)
        {
            MarkRange(clear.Descriptor.Address, clear.Size, sequence, PendingWriteKind.Fill, into);
        }
    }

    private void MarkRange(ulong address, ulong size, long sequence, PendingWriteKind kind, List<PendingMark>? into)
    {
        if (into is null)
        {
            PendingWrites.Mark(address, size, sequence, kind);
        }
        else if (size != 0)
        {
            into.Add(new PendingMark(address, size, kind));
        }
    }

    private PendingGpuWrites.PairTargets? _drawTargets;

    private void MarkTargets(ResolvedDraw record, long sequence, List<PendingMark>? into)
    {
        // Collect-only callers must keep their own order relative to indirect argument reads.
        PendingGpuWrites.PairTargets? batch = null;
        if (into is null)
        {
            batch = _drawTargets ??= new(PendingWrites);
            into = batch.Marks;
            into.Clear();
        }

        ref var state = ref record.State;
        for (var index = 0; index < state.ColorCount; index++)
        {
            Mark(state.Colors[index].Resolution.Request.Description.Data, sequence, PendingWriteKind.Target, into);
        }

        if (state.Depth.HasTarget)
        {
            // A read-only depth bind can still consume an HTile load clear.
            Mark(state.Depth.Target.Target.Request.Description.Data, sequence, PendingWriteKind.Target, into);
            if (state.WritesStencil)
                Mark(state.Depth.Target.Target.Request.Description.Stencil, sequence, PendingWriteKind.Target, into);
        }

        if (batch is { Marks.Count: > 0 }) batch.Publish(sequence);
    }

    private void Mark(in GuestSpan data, long sequence, PendingWriteKind kind, List<PendingMark>? into) => MarkRange(data.Address, data.Size, sequence, kind, into);

    private void MarkStageWrites(in ShaderStageResources stage, long sequence, List<PendingMark>? into = null)
    {
        if (stage.Program is not { } program)
        {
            return;
        }

        var resources = stage.Resources;
        var buffers = resources.Buffers;
        for (var index = 0; index < program.Buffers.Length && index < buffers.Length; index++)
        {
            if (!program.Buffers[index].Written || buffers[index].Length < 4)
            {
                continue;
            }

            var descriptor = BufferDescriptorWords.From(buffers[index]);
            if (descriptor.Address != 0 && descriptor.Footprint() is { } footprint)
            {
                MarkRange(descriptor.Address, footprint, sequence, PendingWriteKind.Buffer, into);
            }
        }

        var images = resources.Images;
        var shapes = program.Resources?.Info.Images;
        for (var index = 0; index < program.Images.Length && index < images.Length; index++)
        {
            var image = program.Images[index];
            if (!image.Written || image.Class != ImageResourceClass.Storage || images[index].Length < 4)
            {
                continue;
            }

            if (shapes is not null && index < shapes.Count && TryGetImageData(program, shapes[index], images[index], index, out var data))
            {
                MarkRange(data.Address, data.Size, sequence, PendingWriteKind.Image, into);
            }
        }

        foreach (var range in resources.DeviceAddressRanges)
        {
            if (range.Written)
            {
                MarkRange(range.Base, range.Size, sequence, PendingWriteKind.Range, into);
            }
        }

        // The buffers the stage's call records name for their callees (ShaderStageResources.CallRecordRanges).
        foreach (var range in stage.CallRecordRanges ?? [])
        {
            if (range.Written)
            {
                MarkRange(range.Base, range.Size, sequence, PendingWriteKind.Range, into);
            }
        }
    }

    // The guest bytes a bound image descriptor covers; false when it covers none. A descriptor the texture builder
    // rejects covers none: the host binds it as null and reports it (MetalRenderHost.ResolveDirectTexture), so
    // resolving it again here must not stop the GPU. Games leave such words in slots for many draws, so a rejection
    // is remembered by its words and shape instead of being thrown again on every draw.
    internal static bool TryGetImageData(ShaderProgramInfo program, ImageResource image, uint[] words, int imageIndex, out GuestSpan data)
    {
        data = default;
        if (new TextureDescriptorWords(words).BaseAddress == 0)
        {
            return false;
        }

        var shape = ImageRequestBuilders.ShapeOf(image);
        var domain = program.Frontend?.CacheDomain ?? 0;
        if (Volatile.Read(ref _rejectedTextureCount) != 0 && RejectedTextures.ContainsKey(RejectedTexture.Of(words, shape, domain)))
        {
            return false;
        }

        TextureRequestResolution resolution;
        try
        {
            using (ImageRequestBuilders.RejectInvalidDescriptors())
            {
                resolution = program.Frontend is { } frontend
                    ? frontend.ResolveTexture(words, shape, program.Hash, imageIndex)
                    : ImageRequestBuilders.Texture(words, shape, program.Hash, imageIndex);
            }
        }
        catch (TextureDescriptorRejectedException)
        {
            if (Volatile.Read(ref _rejectedTextureCount) >= MaxRejectedTextures)
            {
                RejectedTextures.Clear();
                Volatile.Write(ref _rejectedTextureCount, 0);
            }

            if (RejectedTextures.TryAdd(RejectedTexture.Of(words, shape, domain), 0))
            {
                Interlocked.Increment(ref _rejectedTextureCount);
            }

            return false;
        }

        data = resolution.Request.Description.Data;
        return data.Size != 0;
    }

    private const int MaxRejectedTextures = 4096;
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<RejectedTexture, byte> RejectedTextures = new();
    private static int _rejectedTextureCount;

    // A descriptor the texture builder rejected: up to eight words, their count, the shader's view of the image and
    // the frontend that resolved it.
    private readonly record struct RejectedTexture(UInt128 Low, UInt128 High, int Length, ShaderImageShape Shape, ulong Domain)
    {
        public static RejectedTexture Of(uint[] words, in ShaderImageShape shape, ulong domain)
        {
            Span<uint> padded = stackalloc uint[8];
            words.AsSpan(0, Math.Min(words.Length, 8)).CopyTo(padded);
            return new RejectedTexture(
                System.Runtime.InteropServices.MemoryMarshal.Read<UInt128>(System.Runtime.InteropServices.MemoryMarshal.AsBytes(padded[..4])),
                System.Runtime.InteropServices.MemoryMarshal.Read<UInt128>(System.Runtime.InteropServices.MemoryMarshal.AsBytes(padded[4..])),
                words.Length, shape, domain);
        }
    }
}

// One write mark a deferred dispatch publishes when it is finalized.
public readonly record struct PendingMark(ulong Address, ulong Size, PendingWriteKind Kind);
