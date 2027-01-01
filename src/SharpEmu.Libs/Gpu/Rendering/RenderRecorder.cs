// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>The recorder's counters for a host's periodic report.</summary>
public static class RenderRecorderStatistics
{
    /// <summary>Draws given the previous draw's attachments, and draws refused that, since the last call.</summary>
    public static string TakeInPlaceReport() => RenderRecorder.TakeInPlaceReport();
}

internal sealed partial class RenderRecorder : IResolvedCommandSink
{
    public bool RecordsAtOnce => true;

    private const uint TransientIndexAlignment = 16;

    private readonly IRenderHost _host;
    private readonly IShaderPipelineProvider _pipelines;
    private readonly bool _strictDrawResources;
    private readonly RecordPool _pool;
    private readonly PendingGpuWrites? _pendingWrites;
    private readonly bool _returnsRecords;
    private readonly HashSet<(ulong ShaderHash, GpuImageType ImageType, GpuImageViewType ViewType)> _reportedDrawImageTypeMismatches = [];
    private readonly BufferBinding[] _vertexBindings = new BufferBinding[VertexInputInfo.MaxBuffers];
    private readonly VertexBufferRange[] _vertexRanges = new VertexBufferRange[VertexInputInfo.MaxBuffers];
    private readonly KeptPipeline _pipeline = new();
    private readonly PipelineMemo _pipelineMemo = new();
    private readonly InPlaceDraw _inPlace = new();
    private DrawState _scratchState = DrawState.Create();
    private long _sequence;
    private static int _meshDrawsOverLimits;
    private static readonly ThreadCounter _inPlaceDraws = new();
    private static readonly ThreadCounter _inPlaceRefused = new();
    private static readonly ThreadCounter _pipelineKept = new();
    private static readonly ThreadCounter _pipelineMissed = new();
    private static readonly ThreadCounter _pipelineSame = new();
    private static readonly ThreadCounter _skippedKept = new();
    private static readonly ThreadCounter _skippedFound = new();

    public static string TakeInPlaceReport() =>
        FormattableString.Invariant($"in_place={_inPlaceDraws.Take()} in_place_refused={_inPlaceRefused.Take()} ") +
        FormattableString.Invariant($"skipped_targets=(kept={_skippedKept.Take()},found={_skippedFound.Take()}) ") +
        TakeInPlaceMissReport() + TakeTargetReuseReport() + RenderExecutor.TakeTargetValueReport() +
        FormattableString.Invariant($"pipe_kept={_pipelineKept.Take()} ") +
        FormattableString.Invariant($"pipe_missed={_pipelineMissed.Take()} pipe_same={_pipelineSame.Take()} ") + PipelineMemo.TakeReport() +
        FormattableString.Invariant($"draw_replays={_drawReplays.Take()} draw_replays_table={_drawTableReplays.Take()} draw_replay_misses={_drawReplayMisses.Take()} ") +
        "replay_seal_refused=" + TakeSealRefusals() + " replay_miss=" + TakeReplayMisses() + " unreplayable_programs=" + DescribeUnreplayablePrograms() +
        " draw_recipes=[" + DrawRecipes.TakeReport() + "] " + TakePointerReadReport() +
        " " + TakeDispatchReplayReport() + FormattableString.Invariant($" store_read_releases={TakeImageReadReleases()} own_pixel_reads={TakeOwnPixelReads()}") + TakeHeldReleaseReport() +
        (DrawReplayClassifier.Enabled ? " " + DrawReplayClassifier.TakeReport() : "");

    // Why a draw did not get the previous draw's targets (RepeatsPreviousTargets): the previous draw left none
    // kept (dropped_by, what dropped them), no pass open or refreshes owed now (inactive), another pass (scope),
    // the image cache's binding epoch or image set moved (binding, image_set), other target registers
    // (target_version), or the same registers with another shape (pixel stage, counts) or programs.
    private enum InPlaceMiss { Dropped, Inactive, Scope, Binding, ImageSet, TargetVersion, Shape, Programs, Trace, Count }

    private enum InPlaceDrop { None, Kind, Refound, Compiling, Stores, FragmentStores, Tessellation, Clear, NoPass, Empty, Count }

    private static readonly string[] InPlaceMissNames = ["dropped", "inactive", "scope", "binding", "image_set", "target_version", "shape", "programs", "trace"];
    private static readonly string[] InPlaceDropNames = ["none", "kind", "refound", "compiling", "stores", "fragment_stores", "tessellation", "clear", "no_pass", "empty"];
    private static readonly ThreadCounter[] _inPlaceMisses = Enumerable.Range(0, (int)InPlaceMiss.Count).Select(static _ => new ThreadCounter()).ToArray();
    private static readonly ThreadCounter[] _inPlaceDrops = Enumerable.Range(0, (int)InPlaceDrop.Count).Select(static _ => new ThreadCounter()).ToArray();

    private static string TakeInPlaceMissReport()
    {
        var builder = new System.Text.StringBuilder("in_place_miss_by=(");
        for (var index = 0; index < (int)InPlaceMiss.Count; index++)
        {
            builder.Append(index == 0 ? "" : ",").Append(InPlaceMissNames[index]).Append('=').Append(_inPlaceMisses[index].Take());
        }

        builder.Append(") in_place_dropped_by=(");
        for (var index = 0; index < (int)InPlaceDrop.Count; index++)
        {
            builder.Append(index == 0 ? "" : ",").Append(InPlaceDropNames[index]).Append('=').Append(_inPlaceDrops[index].Take());
        }

        return builder.Append(") ").ToString();
    }

    private bool NoteInPlaceMiss(InPlaceMiss miss)
    {
        _inPlaceMisses[(int)miss].Increment();
        if (miss == InPlaceMiss.Dropped)
        {
            _inPlaceDrops[(int)_inPlace.DroppedBy].Increment();
        }

        return false;
    }

    private void DropInPlace(InPlaceDrop reason)
    {
        _inPlace.Valid = false;
        _inPlace.DroppedBy = reason;
    }

    private static readonly ThreadCounter _drawReplays = new();
    private static readonly ThreadCounter _drawReplayMisses = new();
    private static readonly ThreadCounter _drawTableReplays = new();
    private static readonly bool DrawReplayEnabled = Environment.GetEnvironmentVariable("SHARPEMU_DRAW_REPLAY") != "0";
    private readonly Dictionary<ShaderProgramInfo, bool> _replayablePrograms = new(ReferenceEqualityComparer.Instance);
    private readonly Dictionary<ShaderProgramInfo, bool> _tableReplayablePrograms = new(ReferenceEqualityComparer.Instance);
    private bool _replayValid;
    private readonly DrawReplayClassifier? _replayClassifier = DrawReplayClassifier.Enabled ? new() : null;
    private long _replaySequence;
    private ShaderStageResources _replayVertex;
    private ShaderStageResources _replayPixel;
    private VertexInputBuffer[] _replayVertexBuffers = [];
    private VertexAttributeResource[] _replayVertexAttributes = [];
    private bool _replayPixelActive;
    // The sealed draw's program handles: a draw with the same ones resolved a pipeline from them, so their compiles are
    // done (see IsReplayCandidate).
    private ShaderProgram _replayVertexProgram;
    private ShaderProgram _replayPixelProgram;
    private bool _replayCanShareRun;

    // The device-address ranges of a stage count as such an input where the host binds them again (RenderRecorder.PointerReads).
    private bool OnlyTableInputsDiffer(int mismatch, in ShaderStageResources current, in ShaderStageResources kept)
    {
        var rangesRebound = ReplaysPointerReads;
        return (mismatch is 3 or 4 || (mismatch == 6 && rangesRebound)) && _host.RebindsReplayedStages(current.Program) &&
            StageInputMismatchAfterTable(in current, in kept, rangesRebound) < 0;
    }

    private static readonly string[] ReplayMissNames =
        ["sequence", "pixel_active", "vertex_program", "vertex_images", "vertex_samplers", "vertex_buffers", "vertex_table", "vertex_extras",
         "vertex_ranges", "vertex_heaps", "vertex_mips",
         "pixel_program", "pixel_images", "pixel_samplers", "pixel_buffers", "pixel_table", "pixel_extras", "pixel_ranges", "pixel_heaps", "pixel_mips",
         "vertex_input", "targets", "host", "program_handles", "guard"];
    private static readonly ThreadCounter[] _replayMisses = Array.ConvertAll(ReplayMissNames, _ => new ThreadCounter());

    private static bool ReplayMiss(int reason)
    {
        _replayMisses[reason].Increment();
        _drawReplayMisses.Increment();
        return false;
    }

    private static string TakeReplayMisses()
    {
        var parts = new List<string>();
        for (var index = 0; index < ReplayMissNames.Length; index++)
        {
            var count = _replayMisses[index].Take();
            if (count != 0)
            {
                parts.Add(FormattableString.Invariant($"{ReplayMissNames[index]}:{count}"));
            }
        }

        return parts.Count == 0 ? "none" : string.Join(",", parts);
    }

    private static readonly string[] SealRefusalNames = ["kind", "writes", "trace", "tessellation", "targets", "vertex", "pixel", "sequence"];
    private static readonly ThreadCounter[] _sealRefusals = Array.ConvertAll(SealRefusalNames, _ => new ThreadCounter());
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, int> _unreplayablePrograms = new();

    private static string TakeSealRefusals()
    {
        var parts = new List<string>();
        for (var index = 0; index < SealRefusalNames.Length; index++)
        {
            var count = _sealRefusals[index].Take();
            if (count != 0)
            {
                parts.Add(FormattableString.Invariant($"{SealRefusalNames[index]}:{count}"));
            }
        }

        return parts.Count == 0 ? "none" : string.Join(",", parts);
    }

    private static string DescribeUnreplayablePrograms() =>
        _unreplayablePrograms.IsEmpty ? "none" : string.Join(",", _unreplayablePrograms.Select(pair => FormattableString.Invariant($"{pair.Key}:{pair.Value}")));

    private const uint DepthTargetBit = 1u << RenderingState.ColorAttachmentCapacity;

    private sealed class InPlaceDraw
    {
        public bool Valid;
        public InPlaceDrop DroppedBy;
        public DrawScopeToken Token;
        public ulong ContextStamp;
        public ulong DynamicStamp;
        public uint TargetVersion;
        public uint AttachmentVersion;
        // What the depth attachment was acquired for, and the proofs that carried the targets since (RenderRecorder.TargetReuse.cs).
        public DepthAttachmentUse DepthUse;
        public ReuseProof Proofs;
        public ulong VertexProgram;
        public ulong PixelProgram;
        public bool PixelActive;
        public uint FoundCount;
        public TargetLayoutStamp FoundLayout;
        public uint AdjustedTargets;
        public bool DepthResolved;
        public readonly ResourceSlotIdentifier[] Found = new ResourceSlotIdentifier[RenderingState.ColorAttachmentCapacity];
        public ResourceSlotIdentifier FoundDepth;
        public readonly ColorTargetResolution[] RequestedColors = new ColorTargetResolution[RenderingState.ColorAttachmentCapacity];
        public readonly ColorTargetResolution[] FoundResolutions = new ColorTargetResolution[RenderingState.ColorAttachmentCapacity];
        public readonly uint[] FoundSlots = new uint[RenderingState.ColorAttachmentCapacity];
        public bool FoundDepthTarget;
        public DepthTargetState RequestedDepth;
        public DepthTargetState FoundDepthState;
        public uint AcquiredCount;
        public readonly GpuImageHandle[] Views = new GpuImageHandle[RenderingState.ColorAttachmentCapacity];
        public readonly uint[] Slots = new uint[RenderingState.ColorAttachmentCapacity];
        public GpuImageHandle DepthView;
        public RenderingState Rendering;
    }

    private static readonly bool InPlaceByTargets = Environment.GetEnvironmentVariable("SHARPEMU_INPLACE_BY_TARGETS") != "0";

    // The draw renders into what the previous one did. The target version covers every register the
    // targets and their acquisition read (RenderExecutor.ResolveTargetLayout); with the wide reuse the
    // rest of the context and the programs may differ, since what the pixel program drops is checked
    // again after it is dropped (TryRestoreAttachments).
    private bool RepeatsPreviousTargets(ResolvedDraw record, in DrawState state, DrawScopeToken token, out uint restoreMask) =>
        RepeatsKeptTargets(record, in state, token, out restoreMask, countMiss: true);

    // countMiss: false asks without counting a miss (a skipped record, SkippedDrawRepeatsTargets).
    private bool RepeatsKeptTargets(ResolvedDraw record, in DrawState state, DrawScopeToken token, out uint restoreMask, bool countMiss)
    {
        restoreMask = uint.MaxValue;
        var kept = _inPlace;
        if (state.ColorCount == 0 && !state.DepthResolved && (state.CountsSamples || (kept.Valid && kept.Rendering.RasterizesWithoutAttachments)))
        {
            // Nothing to keep, and a pass that rasterizes without an attachment takes its area and its sample count from its
            // draw: the previous draw's scissor may be smaller than this one's.
            return countMiss && NoteInPlaceMiss(InPlaceMiss.Shape);
        }

        if (!kept.Valid || !token.IsActive || token != kept.Token || ImageClearTrace.Enabled ||
            state.ColorCount != kept.FoundCount || state.DepthResolved != kept.DepthResolved)
        {
            return countMiss && NoteInPlaceMiss(
                !kept.Valid ? InPlaceMiss.Dropped :
                !token.IsActive ? InPlaceMiss.Inactive :
                token.Scope != kept.Token.Scope ? InPlaceMiss.Scope :
                token.Lookups != kept.Token.Lookups ? InPlaceMiss.Binding :
                token.Metadata != kept.Token.Metadata ? InPlaceMiss.ImageSet :
                ImageClearTrace.Enabled ? InPlaceMiss.Trace : InPlaceMiss.Shape);
        }

        // A host that reuses targets across programs (ReusesTargetsAcrossPrograms, Metal) keys reuse on the target
        // registers' values alone (the target version). Another version with the same attachments repeats them when only
        // the depth and stencil state moved (RepeatsAcrossDepthState); any other acquires again. With SHARPEMU_INPLACE_BY_TARGETS=0
        // the draw repeats the previous targets only when its context, dynamic state, targets and programs are the
        // previous draw's.
        var wideReuse = RenderExecutor.WideTargetReuse && _host.ReusesTargetsAcrossPrograms;
        if (wideReuse && record.TargetVersion != kept.TargetVersion && RepeatsAcrossDepthState(record, kept, countMiss))
        {
            restoreMask = RestoreMaskOf(record, kept);
            return true;
        }

        if (wideReuse && record.TargetVersion == kept.TargetVersion)
        {
            restoreMask = RestoreMaskOf(record, kept);
        }

        if (wideReuse || !InPlaceByTargets)
        {
            return (record.TargetVersion == kept.TargetVersion &&
                    (wideReuse ||
                     (state.PixelActive == kept.PixelActive &&
                      record.ContextStamp == kept.ContextStamp && record.DynamicStamp == kept.DynamicStamp &&
                      state.Programs?.Vertex.Id == kept.VertexProgram && state.Programs?.Pixel.Id == kept.PixelProgram))) ||
                (countMiss && NoteInPlaceMiss(record.TargetVersion != kept.TargetVersion ? InPlaceMiss.TargetVersion : InPlaceMiss.Programs));
        }

        // Otherwise the draw repeats the previous targets when they resolve to the same attachments, whatever the
        // other registers and programs.
        return SameResolvedTargets(in state, kept, ref restoreMask) ||
            (countMiss && NoteInPlaceMiss(record.TargetVersion != kept.TargetVersion ? InPlaceMiss.TargetVersion : InPlaceMiss.Programs));
    }

    // An unchanged target layout restores only the targets the found resolution adjusted (restoreMask).
    private static bool SameResolvedTargets(in DrawState state, InPlaceDraw kept, ref uint restoreMask)
    {
        var sameLayout = state.Targets.Matches(kept.FoundLayout);
        for (var index = 0; index < state.ColorCount; index++)
        {
            if (state.Colors[index].Slot != kept.FoundSlots[index] ||
                (!sameLayout && !SameColorTarget(in state.Colors[index].Resolution, in kept.RequestedColors[index])))
            {
                return false;
            }
        }

        if (sameLayout)
        {
            restoreMask = kept.AdjustedTargets;
            return true;
        }

        return state.Depth.HasTarget == kept.FoundDepthTarget && (!state.Depth.HasTarget || SameDepthAttachment(in state.Depth.Target, in kept.RequestedDepth));
    }

    private static bool SameColorTarget(in ColorTargetResolution current, in ColorTargetResolution kept) =>
        current.BaseAddress == kept.BaseAddress && current.BackingSize == kept.BackingSize &&
        current.Extent.Width == kept.Extent.Width && current.Extent.Height == kept.Extent.Height &&
        current.BaseMipLevel == kept.BaseMipLevel && current.BaseArrayLayer == kept.BaseArrayLayer && current.Samples == kept.Samples &&
        current.ExportMapping.Packed == kept.ExportMapping.Packed && current.MetadataClearSupported == kept.MetadataClearSupported &&
        current.MetadataFixedClearSupported == kept.MetadataFixedClearSupported &&
        current.ColorClearValue.Uint32_0 == kept.ColorClearValue.Uint32_0 && current.ColorClearValue.Uint32_1 == kept.ColorClearValue.Uint32_1 &&
        current.ColorClearValue.Uint32_2 == kept.ColorClearValue.Uint32_2 && current.ColorClearValue.Uint32_3 == kept.ColorClearValue.Uint32_3 &&
        RenderExecutor.SameAttachmentRequest(current.Request, kept.Request);

    private static bool SameDepthTarget(in DepthTargetResolution current, in DepthTargetResolution kept) =>
        current.Format == kept.Format && current.Width == kept.Width && current.Height == kept.Height && current.Samples == kept.Samples &&
        current.HasStencil == kept.HasStencil && current.HasHtile == kept.HasHtile && current.DepthAddress == kept.DepthAddress &&
        current.DepthSize == kept.DepthSize && current.StencilAddress == kept.StencilAddress && current.StencilSize == kept.StencilSize &&
        current.HtileAddress == kept.HtileAddress && current.HtileSize == kept.HtileSize && current.DepthClearEnabled == kept.DepthClearEnabled &&
        current.StencilClearEnabled == kept.StencilClearEnabled && current.DepthWriteDisabled == kept.DepthWriteDisabled &&
        current.StencilWriteDisabled == kept.StencilWriteDisabled && RenderExecutor.SameAttachmentRequest(current.Request, kept.Request);

    // What the acquisition of the attachment read from the depth-stencil state: the aspects it writes and its clears
    // (upstream). The rest of the state (bounds, stencil masks and tests) is the current draw's and stays its own: the
    // restore takes only the found target (RestoreAdjustedTargets), not the found state. The previous sync compared the
    // whole state because its restore put the found state back; the clear value is still compared by its bits, so a -0
    // clear acquires again.
    private static bool SameDepthAttachment(in DepthTargetState current, in DepthTargetState kept)
    {
        var format = current.Target.Format;
        return SameDepthTarget(current.Target, kept.Target) &&
            current.State.AttachmentWriteAspects(format) == kept.State.AttachmentWriteAspects(format) &&
            // A pending stencil clear is loaded by a bind that uses the stencil.
            current.State.StencilTestEnabled == kept.State.StencilTestEnabled &&
            current.State.DepthClearEnabled == kept.State.DepthClearEnabled &&
            SameBits(current.State.DepthClearValue, kept.State.DepthClearValue) &&
            current.State.StencilClearEnabled == kept.State.StencilClearEnabled &&
            current.State.StencilClearValue == kept.State.StencilClearValue;
    }

    private static bool SameBits(float left, float right) =>
        BitConverter.SingleToUInt32Bits(left) == BitConverter.SingleToUInt32Bits(right);

    private void BindFoundTarget(ref ResourceSlotIdentifier image, ResourceSlotIdentifier found)
    {
        image = found;
        _host.BindRenderTarget(found);
    }

    private void RestoreFoundTargets(ref DrawState state, uint restoreMask)
    {
        if (restoreMask != 0)
        {
            RestoreAdjustedTargets(ref state, restoreMask);
            return;
        }

        var kept = _inPlace;
        for (var index = 0; index < state.ColorCount; index++)
            BindFoundTarget(ref state.Colors[index].Image, kept.Found[index]);
        if (state.DepthResolved) BindFoundTarget(ref state.Depth.Image, kept.FoundDepth);
    }

    // Keep large resolution temporaries off the bind-only path.
    private void RestoreAdjustedTargets(ref DrawState state, uint restoreMask)
    {
        var kept = _inPlace;
        for (var index = 0; index < state.ColorCount; index++)
        {
            if ((restoreMask & (1u << index)) != 0)
                state.Colors[index].Resolution = kept.FoundResolutions[index];
            BindFoundTarget(ref state.Colors[index].Image, kept.Found[index]);
        }

        if (state.DepthResolved)
        {
            if ((restoreMask & DepthTargetBit) != 0)
                state.Depth.Target = state.Depth.Target with { Target = kept.FoundDepthState.Target };
            BindFoundTarget(ref state.Depth.Image, kept.FoundDepth);
        }
    }

    private bool TryRestoreAttachments(ResolvedDraw record, ref DrawState state)
    {
        var kept = _inPlace;
        if (state.ColorCount != kept.AcquiredCount || _host.DrawScope != kept.Token)
        {
            return false;
        }

        // Without attachments the rendering area is the draw's own scissor, which no target version covers.
        if (state.ColorCount == 0 && !state.Depth.HasTarget)
        {
            return false;
        }

        for (var index = 0; index < state.ColorCount; index++)
        {
            if (state.Colors[index].Slot != kept.Slots[index])
            {
                return false;
            }
        }

        // The previous draw into the same targets was rasterized at one sample over deeper depth; this one may not be.
        if (state.ColorCount != 0 && state.Depth.HasTarget && kept.Rendering.Samples < state.Depth.Target.Target.Samples &&
            !RenderExecutor.DropMixedSampleDepth && !StandsInForDepth(record.Context, in state))
        {
            return false;
        }

        // It was drawn through temporaries, of which other samples count for this one.
        if (kept.Rendering.SubstitutedColorSamples != 0 &&
            kept.Rendering.CoverageSamples != MixedSampleRules.CoverageSamples(record.Context, kept.Rendering.Samples))
        {
            return false;
        }

        if (kept.Proofs != ReuseProof.None && VerifiesKeptTargets)
        {
            if (!VerifyAcquiredTargets(record, in state))
            {
                return false;
            }
        }

        for (var index = 0; index < state.ColorCount; index++)
        {
            state.Colors[index].View = kept.Views[index];
        }

        _host.KeepAttachments();
        if (state.Depth.HasTarget)
        {
            state.Depth.View = kept.DepthView;
            state.Depth.MetadataClear = state.Depth.StencilMetadataClear = false;
            _host.KeepDepthAttachment(in state.Depth);
        }

        state.Rendering = kept.Rendering;
        _renderingIsKept = KeptRenderingInPlace;
        return true;
    }

    // SHARPEMU_KEPT_RENDERING_IN_PLACE=0 copies a draw's rendering state back into the kept one after every kept draw.
    internal static bool KeptRenderingInPlace { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_KEPT_RENDERING_IN_PLACE") != "0";

    // The draw's rendering state is the kept one, copied by TryRestoreAttachments and not changed since: KeepTargets then
    // has nothing to copy back (a RenderingState is ~0.7 KB with references, a write-barrier copy per kept draw). Set only
    // by TryRestoreAttachments; cleared at every draw's start and by anything that writes the draw's rendering state after
    // the restore (BeginDrawRendering's strip).
    private bool _renderingIsKept;

    private void NoteFoundTargets(in DrawState requested, ref DrawState state)
    {
        var kept = _inPlace;
        kept.FoundCount = state.ColorCount;
        kept.FoundLayout = requested.Targets;
        kept.AdjustedTargets = 0;
        for (var index = 0; index < state.ColorCount; index++)
        {
            kept.Found[index] = state.Colors[index].Image;
            kept.RequestedColors[index] = requested.Colors[index].Resolution;
            kept.FoundResolutions[index] = state.Colors[index].Resolution;
            kept.FoundSlots[index] = state.Colors[index].Slot;
            ref readonly var original = ref kept.RequestedColors[index];
            ref readonly var found = ref kept.FoundResolutions[index];
            // View equality uses floating-point == and rejects a NaN even against itself.
            if (float.IsNaN(original.Request.View.MinLod)) kept.FoundLayout = default;
            if (original.Extent.Width != found.Extent.Width || original.Extent.Height != found.Extent.Height ||
                original.BaseMipLevel != found.BaseMipLevel || original.BaseArrayLayer != found.BaseArrayLayer ||
                !IdenticalAttachmentRequest(original.Request, found.Request))
                kept.AdjustedTargets |= 1u << index;
        }

        kept.FoundDepthTarget = state.Depth.HasTarget;
        kept.RequestedDepth = requested.Depth.Target;
        kept.FoundDepthState = state.Depth.Target;
        if (requested.Depth.HasTarget && float.IsNaN(kept.RequestedDepth.Target.Request.View.MinLod)) kept.FoundLayout = default;
        if (state.DepthResolved && (kept.RequestedDepth.Target.Width != kept.FoundDepthState.Target.Width ||
            kept.RequestedDepth.Target.Height != kept.FoundDepthState.Target.Height ||
            !IdenticalAttachmentRequest(kept.RequestedDepth.Target.Request, kept.FoundDepthState.Target.Request)))
            kept.AdjustedTargets |= DepthTargetBit;

        kept.DepthResolved = state.DepthResolved;
        kept.FoundDepth = state.DepthResolved ? state.Depth.Image : default;
    }

    // FindAttachment takes a request by reference. Any difference, including padding or an equal but
    // distinct trace string, conservatively keeps the complete restore for this slot.
    private static bool IdenticalAttachmentRequest(in ImageRequest left, in ImageRequest right) =>
        left.Role == right.Role && ReferenceEquals(left.TraceTextureDescriptor, right.TraceTextureDescriptor) &&
        left.TraceTextureMetadataAddress == right.TraceTextureMetadataAddress &&
        left.TraceMetadataCompress == right.TraceMetadataCompress && left.TraceWriteCompress == right.TraceWriteCompress &&
        left.PlacedLevel == right.PlacedLevel && left.PlacedLayer == right.PlacedLayer &&
        IdenticalBytes(left.View, right.View) && IdenticalDescription(in left.Description, in right.Description);

    // The fork keeps an ImageDescription's mip table out of line (MipLevelLayouts holds an array), so the description is not
    // unmanaged and cannot be compared as bytes: every value field is, and the table is compared by MipLevelLayouts.SameAs.
    private static bool IdenticalDescription(in ImageDescription left, in ImageDescription right) =>
        IdenticalBytes(left.Data, right.Data) && IdenticalBytes(left.Stencil, right.Stencil) &&
        IdenticalBytes(left.Metadata, right.Metadata) && left.HtileClearMask == right.HtileClearMask &&
        left.PixelFormat == right.PixelFormat && left.GuestFormat == right.GuestFormat && left.Type == right.Type &&
        IdenticalBytes(left.Extent, right.Extent) && left.Resources == right.Resources && left.Pitch == right.Pitch &&
        left.BytesPerBlock == right.BytesPerBlock && left.Samples == right.Samples && left.TileMode == right.TileMode &&
        left.PipeBankXor == right.PipeBankXor && left.Bgra16 == right.Bgra16 && left.FirstLevel == right.FirstLevel &&
        left.MipLayout.SameAs(in right.MipLayout);

    private static bool IdenticalBytes<T>(in T left, in T right) where T : unmanaged =>
        MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in left)).SequenceEqual(MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in right)));

    private void KeepTargets(ResolvedDraw record, ref DrawState state)
    {
        var kept = _inPlace;
        // Images found for another scope stand in this one only while they are still the ones the cache holds: a lookup of
        // the draw's own bindings can have replaced a target since (HoldsImage).
        var token = _host.DrawScope;
        kept.Valid = token.IsActive && (token == kept.Token || HoldsFoundTargets());
        if (token != kept.Token)
        {
            // What moved the scope since the acquisition may have read or taken what an earlier draw wrote, so only what this
            // draw asks for still stands.
            kept.DepthUse &= record.DepthUse;
        }

        kept.Token = token;
        kept.DroppedBy = kept.Valid ? InPlaceDrop.None : InPlaceDrop.NoPass;
        kept.ContextStamp = record.ContextStamp;
        kept.DynamicStamp = record.DynamicStamp;
        kept.TargetVersion = record.TargetVersion;
        kept.AttachmentVersion = record.AttachmentVersion;
        kept.VertexProgram = state.Programs.Vertex.Id;
        kept.PixelProgram = state.Programs.Pixel.Id;
        kept.PixelActive = state.PixelActive;
        kept.AcquiredCount = state.ColorCount;
        for (var index = 0; index < state.ColorCount; index++)
        {
            kept.Views[index] = state.Colors[index].View;
            kept.Slots[index] = state.Colors[index].Slot;
        }

        kept.DepthView = state.Depth.View;
        // A clear this draw's attachments carried was this pass's load action: the next draw on the same targets
        // finds it consumed. Handing that draw the clear again restarted the pass with it (Metal: GTA V's render
        // passes doubled), so the kept attachments carry only the depth and stencil clears the draw registers ask for.
        // A draw whose rendering state is still the kept one (_renderingIsKept) strips the kept one in place: the
        // same result as copying it back first.
        if (!_renderingIsKept)
        {
            kept.Rendering = state.Rendering;
        }

        _renderingIsKept = false;
        if (CarriesClear(in kept.Rendering))
        {
            StripConsumedClears(ref kept.Rendering, state.Depth.Target.State);
        }
    }

    private static void StripConsumedClears(ref RenderingState rendering, DepthStencilState registers)
    {
        for (var index = 0; index < rendering.ColorAttachmentCount; index++)
        {
            ref var color = ref rendering.ColorAttachments[index];
            color = color with { IsClear = false };
        }

        ref var depth = ref rendering.DepthStencilAttachment;
        depth = depth with { DepthClear = registers.DepthClearEnabled, StencilClear = registers.StencilClearEnabled };
    }

    private static bool CarriesClear(in RenderingState rendering)
    {
        if (rendering.DepthStencilAttachment.DepthClear || rendering.DepthStencilAttachment.StencilClear)
        {
            return true;
        }

        for (var index = 0; index < rendering.ColorAttachmentCount; index++)
        {
            if (rendering.ColorAttachments[index].IsClear)
            {
                return true;
            }
        }

        return false;
    }

    private bool HoldsFoundTargets()
    {
        var kept = _inPlace;
        for (var index = 0; index < kept.FoundCount; index++)
        {
            if (!_host.HoldsImage(kept.Found[index])) return false;
        }

        return !kept.DepthResolved || _host.HoldsImage(kept.FoundDepth);
    }

    private void BeginDrawRendering(ref DrawState state, bool reusedAttachments)
    {
        // Binding resources can end the scope after attachment reuse. Its metadata load clears
        // already ran, so reopening the scope must preserve the pixels drawn since then.
        if (reusedAttachments && _host.DrawScope.Scope != _inPlace.Token.Scope)
        {
            StripConsumedClears(ref state.Rendering, state.Depth.Target.State);
            _renderingIsKept = false;
        }

        _host.BeginRendering(in state.Rendering);
    }

    private struct VertexBufferRange
    {
        public ulong BaseAddress;
        public ulong RequestedEnd;
        public ulong AcquiredEnd;
        public BufferBinding Binding;

        public readonly ulong RequestedSize => RequestedEnd - BaseAddress;
    }

    private readonly record struct PreparedIndexBuffer(BufferBinding Binding, ulong Size, GpuIndexType Type);

    public RenderRecorder(IRenderHost host, IShaderPipelineProvider pipelines, bool strictDrawResources, PendingGpuWrites? pendingWrites = null, RecordPool? pool = null,
        bool returnsRecords = true)
    {
        _host = host;
        _returnsRecords = returnsRecords;
        _pipelines = pipelines;
        _strictDrawResources = strictDrawResources;
        _pendingWrites = pendingWrites;
        _pool = pool ?? new RecordPool();
        WatchRecipeSwitch();
    }

    public long NextSequence() => ++_sequence;

    public void Record(ResolvedDraw record)
    {
        try
        {
            RecordDraw(record);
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

    private void RecordDraw(ResolvedDraw record)
    {
        var offsets = record.IndirectOffsets;
        RecordDraw(record, out var issuedRun);
        if (issuedRun || offsets is null) return;

        var first = record.Emission;
        try
        {
            record.IndirectOffsets = null;
            foreach (var offset in offsets.AsSpan(1))
            {
                record.Emission = first with { IndirectArgumentsAddress = first.IndirectArgumentsAddress + offset };
                RecordDraw(record, out _);
            }
        }
        finally
        {
            record.IndirectOffsets = offsets;
            record.Emission = first;
        }
    }

    private void RecordDraw(ResolvedDraw record, out bool issuedRun)
    {
        issuedRun = false;
        _renderingIsKept = false;
        if (record.Announce)
        {
            if (!_host.IsRecording)
            {
                throw _host.Fatal(record.Debug.Operation == RecordedOperation.DrawIndex
                    ? "An indexed draw has no recording command buffer."
                    : "An automatic draw has no recording command buffer.");
            }

            _host.RunPendingOperations();
            SetDebugInformation(in record.Debug);
        }

        // A tessellated draw whose executor handed it over to be recorded later: its hull kernel first, where
        // the direct recorder would have run it (RenderExecutor.DrawTessellatedInstances).
        if (record.TessellationHull is { } hull && !RunTessellationHull(hull))
        {
            record.Kind = ResolvedDrawKind.Skipped;
            record.ResetBindings = true;
        }

        // By reference: DrawState holds arrays of references, and a copy per draw was ~2.5% of GTA V's GPU
        // worker. Nothing reads the record's state after it is recorded; the pool's next use begins it again.
        ref var state = ref record.State;
        if (!RenderExecutor.WideTargetReuse || !_host.ReusesTargetsAcrossPrograms)
        {
            // This host compares the next draw's targets with the ones this draw asked for (SameResolvedTargets), and the
            // acquisition below changes the state in place: it works on a copy, so NoteFoundTargets still finds them in the record.
            state = ref _scratchState;
            DrawState.CopyBound(ref state, in record.State);
        }

        var skippedInPlace = SkippedDrawRepeatsTargets(record, in state);
        if (record.Kind != ResolvedDrawKind.Draw && !skippedInPlace && !SkipsWithoutTargets(record))
        {
            DropInPlace(InPlaceDrop.Kind);
        }

        switch (record.Kind)
        {
            case ResolvedDrawKind.Skipped:
                if (record.TargetsResolved && !skippedInPlace)
                {
                    _skippedFound.Increment();
                    FindTargets(ref state);
                }

                break;
            case ResolvedDrawKind.MultisampleResolve:
                ResolveMultisample(record);
                break;
            case ResolvedDrawKind.DepthStencilCopy:
                CopyDepthStencil(record);
                break;
            case ResolvedDrawKind.ColorFastClearElimination:
                // Acquiring a color target applies its pending native fast clear.
                FindTargets(ref state);
                break;
            case ResolvedDrawKind.Tessellation:
                FindTargets(ref state);
                RecordTessellation(record, ref state);
                DropInPlace(InPlaceDrop.Tessellation);
                break;
            case ResolvedDrawKind.ClearColorTargets:
                FindTargets(ref state);
                _host.ClearColorTargets(DrawState.BoundColors(ref state), record.Clear);
                break;
            case ResolvedDrawKind.Draw:
            {
                _verifyAcquisitionScope = null;
                var inPlace = RepeatsPreviousTargets(record, in state, _host.DrawScope, out var restoreMask);
                if (inPlace && _inPlace.Proofs != ReuseProof.None && VerifiesKeptTargets)
                {
                    DrawState.CopyBound(ref _verifyAcquired, in state);
                    RestoreFoundTargets(ref _verifyAcquired, restoreMask);
                    inPlace = VerifyFoundTargets(record, in state, in _verifyAcquired);
                }

                if (inPlace)
                {
                    RestoreFoundTargets(ref state, restoreMask);
                }
                else
                {
                    DropInPlace(InPlaceDrop.Refound);
                    var adjusted = FindTargets(ref state);
                    NoteFoundTargets(record.State, ref state);
                    _inPlace.AdjustedTargets |= adjusted;
                }

                RecordDrawCommands(record, ref state, inPlace, out issuedRun);
                break;
            }
        }

        if (record.ResetBindings)
        {
            _host.ResetBindings();
        }
    }

    // SHARPEMU_SKIPPED_DRAW_KEEPS_TARGETS=0 acquires a skipped draw's resolved targets every time and drops the kept ones.
    internal static bool SkippedDrawKeepsTargets { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_SKIPPED_DRAW_KEEPS_TARGETS") != "0";

    // A draw recorded as skipped after its targets were resolved acquires them for what the acquisition does (a pending
    // fast clear applied, the image made), and dropped the targets the previous draw kept. An indirect draw whose counts
    // the host reads on the CPU (a mesh pipeline, a rectangle list as patches, a retained targetless draw) is recorded
    // this way and then once more, as the draw itself, for the same packet: so each such draw acquired its targets
    // twice, and found nothing kept the second time (in Demon's Souls ~1,300 draws a frame, every mesh-pipeline draw).
    // When the targets repeat what the previous draw acquired under the same draw scope (RepeatsPreviousTargets: the
    // same pass still open, the image cache's binding epoch and image set unchanged, the same target registers), the
    // acquisition would find the same attachments and change nothing, as for a draw: the skipped record then acquires
    // nothing and keeps them. Not for a record that resets the bindings (the host forgets its attachments; a skipped
    // tessellation hull resets them too), nor for any other kind. A skipped record whose targets never resolved has
    // nothing to repeat with; SkipsWithoutTargets says what it does to the kept ones.
    private bool SkippedDrawRepeatsTargets(ResolvedDraw record, in DrawState state)
    {
        if (!SkippedDrawKeepsTargets || record.Kind != ResolvedDrawKind.Skipped || record.ResetBindings || !record.TargetsResolved ||
            !RepeatsKeptTargets(record, in state, _host.DrawScope, out _, countMiss: false))
        {
            return false;
        }

        _skippedKept.Increment();
        return true;
    }

    // A skipped record without resolved targets does nothing on the host but reset the draw's bindings, which every drawn
    // record does too: the targets the previous draw kept are as good after it as before, and the next draw checks them
    // against the draw scope, the image set and the target registers itself. An indirect draw whose record holds a zero
    // count ends with such a record. An open-world title issues about 1,000 of them a frame in runs; each dropped the
    // kept targets, so the next one of the run and the draw behind it acquired the same targets again.
    private static bool SkipsWithoutTargets(ResolvedDraw record) =>
        SkippedDrawKeepsTargets && record.Kind == ResolvedDrawKind.Skipped && !record.TargetsResolved && record.TessellationHull is null;

    private void SetDebugInformation(in DebugInformation debug) =>
        _host.SetDebugInformation(debug.Operation, debug.SubmitId, debug.Argument0, debug.Argument1, debug.Argument2, debug.Argument3, debug.Argument4);

    // Returns the targets the find left other than they were asked for (InPlaceDraw.AdjustedTargets). Compared here, where both
    // are at hand: the state is the record's own on a host that reuses targets across programs, so nobody has them later.
    private uint FindTargets(ref DrawState state)
    {
        var adjusted = 0u;
        for (var index = 0; index < state.ColorCount; index++)
        {
            if (FindColorTarget(ref state.Colors[index], exactFormat: false))
            {
                adjusted |= 1u << index;
            }
        }

        if (state.DepthResolved)
        {
            ref var depth = ref state.Depth;
            var target = depth.Target.Target;
            var request = target.Request;
            var extent = new GpuExtent2D(target.Width, target.Height);
            depth.Image = _host.FindAttachment(ref request, ref extent, exactFormat: false);
            if (extent.Width != target.Width || extent.Height != target.Height || !IdenticalAttachmentRequest(target.Request, request))
            {
                adjusted |= DepthTargetBit;
            }

            depth.Target = depth.Target with { Target = target with { Request = request, Width = extent.Width, Height = extent.Height } };
            _host.BindRenderTarget(depth.Image);
        }

        return adjusted;
    }

    // True when the request that found the image is not the one that was asked.
    private bool FindColorTarget(ref ColorTargetState target, bool exactFormat)
    {
        var request = target.Resolution.Request;
        var extent = target.Resolution.Extent;
        target.Image = _host.FindAttachment(ref request, ref extent, exactFormat);
        ref readonly var asked = ref target.Resolution;
        var adjusted = asked.Extent.Width != extent.Width || asked.Extent.Height != extent.Height ||
            asked.BaseMipLevel != request.View.BaseLevel || asked.BaseArrayLayer != request.View.BaseLayer ||
            !IdenticalAttachmentRequest(asked.Request, request);
        target.Resolution = target.Resolution with
        {
            Request = request, Extent = extent, BaseMipLevel = request.View.BaseLevel, BaseArrayLayer = request.View.BaseLayer,
        };
        _host.BindRenderTarget(target.Image);
        return adjusted;
    }

    private void ResolveMultisample(ResolvedDraw record)
    {
        var from = record.ResolveSource;
        var to = record.ResolveDestination;
        FindColorTarget(ref from, exactFormat: true);
        FindColorTarget(ref to, exactFormat: true);
        if (!from.Image.IsValid || !to.Image.IsValid)
        {
            return;
        }

        if (from.Resolution.BaseAddress == to.Resolution.BaseAddress &&
            from.Resolution.BaseMipLevel == to.Resolution.BaseMipLevel &&
            from.Resolution.BaseArrayLayer == to.Resolution.BaseArrayLayer)
        {
            return;
        }

        _host.MarkGpuWritten(to.Image);
        _host.ResolveImage(from.Image, from.Resolution.BaseMipLevel, from.Resolution.BaseArrayLayer, to.Image, to.Resolution.BaseMipLevel, to.Resolution.BaseArrayLayer);
    }

    private void CopyDepthStencil(ResolvedDraw record)
    {
        var readRequest = record.CopyRead;
        var writeRequest = record.CopyWrite;
        var source = _host.FindImage(ref readRequest, exactFormat: true);
        var destination = _host.FindImage(ref writeRequest, exactFormat: true);
        _host.BindRenderTarget(source);
        _host.BindRenderTarget(destination);
        if (source == destination || record.CopyReadFormat != record.CopyWriteFormat)
        {
            throw _host.Fatal(
                $"A depth/stencil copy must use distinct images with the same format: source={source.Index} destination={destination.Index} readFormat={(int)record.CopyReadFormat} writeFormat={(int)record.CopyWriteFormat}.");
        }

        var range = new SubresourceRange(
            readRequest.View.BaseLevel,
            readRequest.View.LevelCount,
            readRequest.View.BaseLayer,
            readRequest.View.LayerCount);
        _host.MarkGpuWritten(destination);
        _host.CopyDepthStencilImage(source, destination, in range, in record.CopyExtent, record.CopyAspects);
    }

    private void SetDrawDebugPhase(ulong submitId, in DrawCall draw, uint phase) =>
        _host.SetDebugInformation(draw.Operation, submitId, phase, draw.Count, 0, draw.InstanceCount, draw.FirstInstance);

    private static readonly ShaderStageResources NoStage;

    // The pixel stage of a draw that has one, otherwise the empty stage. Where it is, not a copy (PixelInputInfo.StageRef).
    private static ref readonly ShaderStageResources PixelStageOf(bool active, PixelInputInfo pixelInput)
    {
        if (active)
        {
            return ref pixelInput.StageRef;
        }

        return ref NoStage;
    }

    private IPreparedBindings PrepareBindings(in ShaderStageResources stage)
    {
        var bindings = _host.PrepareBindings(in stage);
        NoteSampledTextures(stage);
        return bindings;
    }

    private static void NoteSampledTextures(in ShaderStageResources stage)
    {
        if (stage.Program is not { } program)
        {
            return;
        }

        var descriptors = stage.Resources.Images;
        var statistics = stage.Resources.MipStatistics;
        for (var index = 0; index < program.Images.Length && index < descriptors.Length; index++)
        {
            if (program.Images[index].Class == ImageResourceClass.Sampled)
            {
                var sampled = statistics is not null && index < statistics.Length ? statistics[index] : ShaderCompiler.Resources.ResourceSnapshot.NoMipStatistics;
                // A binding without a statistics counter notes nothing (MipStatistics.NoteSampled): its descriptor
                // is not copied. The counter bit is the snapshot's, or the descriptor's word 5 bit 25 without one.
                var words = descriptors[index];
                if (sampled == ShaderCompiler.Resources.ResourceSnapshot.NoMipStatistics
                        ? words.Length <= 5 || (words[5] & ShaderCompiler.Resources.ResourceSnapshot.MipStatisticsEnableWordMask) == 0
                        : (sampled & ShaderCompiler.Resources.ResourceSnapshot.MipStatisticsEnabled) == 0)
                {
                    continue;
                }

                MipStatistics.Shared.NoteSampled(new TextureDescriptorWords(words), sampled);
            }
        }
    }

    // Per-draw multisample diagnostics build strings on every draw: opt-in only.
    private static readonly bool TraceMultisampleDraws =
        Environment.GetEnvironmentVariable("SHARPEMU_TRACE_MULTISAMPLE_DRAWS") == "1";
    private static int _mixedSampleFallbackLogged;

    private static void NoteMixedSampleFallback(uint colorSamples, uint rasterSamples)
    {
        if (Interlocked.Exchange(ref _mixedSampleFallbackLogged, 1) == 0)
        {
            Console.Error.WriteLine(
                "[GPU][INFO] Mixed color and depth sample counts without VK_NV_framebuffer_mixed_samples or VK_AMD_mixed_attachment_samples: " +
                $"such draws use the temporary-multisample fallback (color={colorSamples} raster={rasterSamples}): the color attachments are " +
                "drawn through host temporaries of the depth sample count and resolved back when the rendering scope ends.");
        }
    }

    private static int _mixedColorSamplesLogged;

    private static void NoteMixedColorSamples(ContextRegisters context, ref DrawState state)
    {
        if (Volatile.Read(ref _mixedColorSamplesLogged) == 0 && Interlocked.Exchange(ref _mixedColorSamplesLogged, 1) == 0)
        {
            Console.Error.WriteLine($"[GPU][INFO] A draw binds color targets of different sample counts: {DescribeColorSamples(context, ref state)}.");
        }
    }

    // The registers that give each bound color target its sample count and say what writes it.
    private static string DescribeColorSamples(ContextRegisters context, ref DrawState state)
    {
        var objectIdSlot = Pipelines.ObjectIdOutput.SlotFor(context);
        var text = new System.Text.StringBuilder(
            $"depthSamples={(state.Depth.HasTarget ? state.Depth.Target.Target.Samples : 0)} aaConfigLog2={context.AntialiasingConfig.SampleCountLog2} " +
            $"targetMask=0x{context.RenderTargetMask:X8} shaderMask=0x{context.ShaderInterface.ColorShaderMask:X8} " +
            $"drawPayload=0x{context.ShaderInterface.DrawPayloadControl:X} objPrimId=0x{context.ShaderInterface.ObjectPrimitiveIdControl:X} " +
            $"objectIdSlot={objectIdSlot}");
        foreach (ref readonly var color in DrawState.BoundColors(ref state))
        {
            ref readonly var words = ref context.ColorTargets[color.Slot];
            text.Append($" slot{color.Slot}=[address=0x{color.Resolution.BaseAddress:X} format={color.Resolution.AttachmentFormat} " +
                $"extent={color.Resolution.Extent.Width}x{color.Resolution.Extent.Height} attrib=0x{words.Attrib:X8} " +
                $"samplesLog2={words.SamplesLog2} fragmentsLog2={words.FragmentsLog2}]");
        }

        return text.ToString();
    }
    private static readonly HashSet<string> _multisampleDrawsLogged = new();

    private void RecordDrawCommands(ResolvedDraw record, ref DrawState state, bool inPlace, out bool issuedRun)
    {
        issuedRun = false;
        _recipeToLearn = null;
        _recipeExpected = false;
        _replayExpected = false;
        using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawResourcePreparation);
        var submitId = record.SubmitId;
        var draw = record.Draw;
        var context = record.Context;
        var vertexInput = state.Programs.VertexInput;
        var pixelInput = state.Programs.PixelInput;
        var meshInput = state.Programs.MeshInput;
        var topology = record.Topology;
        var emission = record.Emission;
        ref readonly var indexSource = ref record.Index;
        if (emission.IndirectArgumentsAddress != 0 &&
            FragmentWritesMayCover(
                emission.IndirectArgumentsAddress,
                record.IndirectOffsets is not null ? record.IndirectBytes :
                emission.Indexed ? RenderExecutor.IndexedIndirectArgumentsSize : RenderExecutor.AutoIndirectArgumentsSize))
        {
            // The GPU reads the arguments, which a deferred fragment store may have written.
            // Only then: ending the pass stores and reloads every attachment, and a run of
            // GPU-driven draws whose fragment stages store (a material or tile pass) would
            // otherwise end one pass per draw.
            if (StoresPendInOpenPass)
            {
                _argumentReleases.Increment();
            }

            ReleaseFragmentWrites();
        }

        if (emission.IndirectArgumentsAddress != 0 && emission.Indexed && meshInput is null)
        {
            TakeFinalRecord(record, ref draw, ref emission);
        }

        // The draw samples or loads an image a deferred fragment store of the open pass wrote.
        ReleaseFragmentWritesForImageReads(vertexInput.StageRef, PixelStageOf(state.PixelActive, pixelInput));
        CheckDrawAgainstHeldStores(record, ref state);

        TraceTargetWriters(ref state, pixelInput.StageRef.Program?.Hash ?? 0, vertexInput.StageRef);
        TraceBlendState(ref state, context, pixelInput.StageRef.Program?.Hash ?? 0);
        if (state.PixelActive && (RenderExecutor.SkippedPixelPrograms.Count != 0 || RenderExecutor.LiveSkips.Enabled) &&
            (RenderExecutor.SkippedPixelPrograms.Contains(pixelInput.StageRef.Program?.Hash ?? 0) ||
             RenderExecutor.LiveSkips.Contains(pixelInput.StageRef.Program?.Hash ?? 0)))
        {
            IndexedDrawTrace.Write(record.IndexedTrace, "skipped-by-request", submitId, record.PacketAddress);
            return;
        }

        // A draw that repeats the sealed one in everything the replay compares (IsReplayCandidate) needs neither the
        // leave-out decision nor the early program wait below: its programs are the sealed draw's, whose compiles are
        // done, so the wait would find nothing compiling, and whether it may be left out is asked again by
        // ResolvePipeline on either path. Everything else before the preparation stays: owed stores land into what
        // the replay reads too, and the host's replay restores into the open preparation.
        var vertexTable = false;
        var pixelTable = false;
        var replayCandidate = meshInput is null && IsReplayCandidate(record, in state, inPlace, vertexInput, pixelInput, in emission,
            out vertexTable, out pixelTable);
        // SHARPEMU_DRAW_REPLAY_POINTER_READS=verify, or a draw checked as a repeat or a delta: it takes the full path, which is
        // compared with its replay.
        var readsPointers = ReplaysPointerReads && ReadsPointers(in vertexInput.StageRef, in PixelStageOf(state.PixelActive, pixelInput));
        var verifiesPointers = readsPointers && VerifiesPointerReads;
        var verifiesReplay = replayCandidate && verifiesPointers;
        if (_comparesReplay)
        {
            _replayComparison = new ReplayComparison(_host.CurrentItemSequence, replayCandidate, vertexTable, pixelTable);
            verifiesReplay = replayCandidate;
        }

        replayCandidate &= !verifiesReplay;
        // One that repeats an earlier draw instead of the last (DrawRecipes) is drawn the same way, for the same reasons.
        var recipe = replayCandidate || verifiesReplay || meshInput is not null ? null : FindRecipe(record, in state, inPlace, vertexInput, pixelInput);
        var expectedRecipe = DrawRecipes.Mode == DrawRecipes.RecipeMode.Verify || verifiesPointers ? recipe : null;
        if (expectedRecipe is not null)
        {
            recipe = null;
        }

        replayCandidate |= recipe is not null;
        var preludeScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawReplayPrelude);
        if (!replayCandidate &&
            !MayLeaveOutBeforeAcquiring(record, ref state, vertexInput.StageRef, PixelStageOf(state.PixelActive, pixelInput),
                meshInput is not null && emission.IndirectArgumentsAddress != 0))
        {
            // The draw will wait for its pipeline: its programs' compiles are waited for here,
            // before anything of it is prepared, where the host may still serve what waits for
            // a packet boundary.
            _host.AwaitProgramsBeforePreparation(state.Programs.Vertex, state.PixelActive ? state.Programs.Pixel : default);
        }

        if (state.PixelActive && (pixelInput.StageRef.Program?.UsesDeviceAddresses ?? false))
        {
            _host.BeforeDeviceAddressPreparation([vertexInput.StageRef, pixelInput.StageRef]);
        }
        else if (vertexInput.StageRef.Program?.UsesDeviceAddresses ?? false)
        {
            _host.BeforeDeviceAddressPreparation([vertexInput.StageRef]);
        }

        if (_host.OwesStoresBeforePreparation)
        {
            LandOwedStoresBeforeDraw(record, ref state, vertexInput, pixelInput.StageRef, in indexSource, in emission);
        }

        preludeScope.Dispose();
        using var preparation = _host.BeginPreparation();
        using var indirectMesh = meshInput is not null && emission.IndirectArgumentsAddress != 0
            ? _host.PrepareIndirectMeshDraw((emission.Indexed
                ? new IndirectMeshDrawRequest(emission.IndirectArgumentsAddress,
                    indexSource.Address, draw.Count, indexSource.Type == GpuIndexType.Uint16 ? 2u : 4u,
                    topology == GpuPrimitiveTopology.PointList, meshInput.Geometry.InputPrimitiveCountPerWorkgroup, meshInput.Execution)
                : IndirectMeshDrawRequest.ForAutomaticDraw(emission.IndirectArgumentsAddress,
                    topology == GpuPrimitiveTopology.PointList, meshInput.Geometry.InputPrimitiveCountPerWorkgroup, meshInput.Execution)) with
                {
                    TaskLaunched = meshInput.Geometry.TaskLaunched,
                    PackInstances = MeshInstancePacking.Enabled && topology is GpuPrimitiveTopology.PointList or GpuPrimitiveTopology.TriangleList,
                })
            : null;
        // Only an indirect draw resolves a task-launched program; anything else is a broken join.
        if (meshInput is { Geometry.TaskLaunched: true } &&
            (emission.IndirectArgumentsAddress == 0 || emission.Indexed != meshInput.Geometry.TaskIndexed))
        {
            throw _host.Fatal("A task-launched mesh program reached a draw of another kind.");
        }

        _replayClassifier?.Classify(
            new DrawReplayClassifier.Snapshot
            {
                Vertex = vertexInput.StageRef,
                Pixel = PixelStageOf(state.PixelActive, pixelInput),
                PixelActive = state.PixelActive,
                VertexBuffers = vertexInput.Buffers,
                VertexAttributes = vertexInput.Attributes,
                IndexAddress = indexSource.Enabled ? indexSource.Address : 0,
                IndexSize = indexSource.Enabled ? indexSource.Size : 0,
                IndexType = indexSource.Enabled ? (int)indexSource.Type + 1 : 0,
                TargetVersion = record.TargetVersion,
                PassSerial = _host.RenderPassSerial,
                Sequence = _host.CurrentItemSequence,
            },
            meshInput is not null || indirectMesh is not null ? "mesh"
            : record.Kind != ResolvedDrawKind.Draw ? "kind"
            : StoresMemory(record) ? "writes"
            : record.WriteStages != GpuPipelineStage.None ? "stores"
            : record.IndirectOffsets is not null ? "indirect_offsets"
            : record.IndexedTrace is not null ? "trace"
            : vertexInput.Tessellation is not null ? "tessellation"
            : null,
            static program => UnreplayableReason(program, ignoreFlattenedTable: true, ignorePointerReads: LiveSwitches.DrawReplayPointerReads.Value != 0));

        if (replayCandidate && TryReplayDraw(record, ref state, vertexInput, pixelInput, in indexSource, in emission, in draw, vertexTable, pixelTable, recipe))
        {
            issuedRun = record.IndirectOffsets is not null;
            if (readsPointers)
            {
                _pointerReplays.Increment();
            }

            return;
        }

        if (expectedRecipe is not null)
        {
            ExpectRecipe(expectedRecipe, in state, vertexInput, pixelInput);
        }

        if (verifiesReplay)
        {
            ExpectReplay(in state, vertexInput, pixelInput, vertexTable, pixelTable);
        }

        _replayValid = false;
        var meshVertexCount = draw.Count;
        var sharedGroupCount = 0u;
        if (MeshDrawTrace.Active)
            MeshDrawTrace.Write("programs", $"mesh={meshInput is not null} vertexHash=0x{vertexInput.StageRef.Program?.Hash:X16} pixelHash=0x{pixelInput.StageRef.Program?.Hash:X16} pixelActive={state.PixelActive}");
        if (meshInput is not null)
        {
            if (topology is not (GpuPrimitiveTopology.PointList or GpuPrimitiveTopology.LineList or GpuPrimitiveTopology.TriangleList or GpuPrimitiveTopology.TriangleStrip))
            {
                throw _host.Fatal("The mesh draw input topology is not supported.");
            }

            ulong indexAddress = 0;
            MeshIndexGroupTable indexGroups = default;
            var indexElementSize = emission.Indexed ? 4u : 0u;
            var firstVertex = emission.Indexed ? 0 : emission.FirstVertex;
            if (emission.Indexed && indirectMesh is null)
            {
                var byteCount = checked((int)indexSource.Size);
                var elementSize = indexSource.Type == GpuIndexType.Uint16 ? 2u : 4u;
                var triangleStrip = topology == GpuPrimitiveTopology.TriangleStrip;
                var lineList = topology == GpuPrimitiveTopology.LineList;
                var pointList = lineList || topology == GpuPrimitiveTopology.PointList;
                var capacity = pointList ? byteCount / (int)elementSize
                    : MeshIndexAssembly.GetMaximumCount(byteCount, elementSize, triangleStrip);
                if (capacity == 0)
                {
                    IndexedDrawTrace.Write(record.IndexedTrace, "no-primitives", submitId, record.PacketAddress);
                    return;
                }

                if (DirectMeshIndices && !triangleStrip && !record.PrimitiveRestart && indexSource.HostData is null &&
                    indexSource.Address % elementSize == 0 &&
                    _host.TryGetMeshIndexAddress(indexSource.Address, indexSource.Size, out indexAddress))
                {
                    indexElementSize = elementSize;
                    firstVertex = unchecked((uint)emission.VertexOffset);
                    meshVertexCount = (uint)(lineList ? capacity & ~1 : capacity);
                    if (TryGetIndexGroups(in indexSource, meshInput.Geometry, topology, meshVertexCount, elementSize, out indexGroups))
                    {
                        indexElementSize = ShaderCompiler.MeshShaderConfiguration.IndexGroupTag;
                        indexAddress = indexGroups.Address;
                        sharedGroupCount = indexGroups.GroupCount;
                    }
                }
                else
                {
                    indexAddress = ExpandMeshIndices(record, in indexSource, in emission, elementSize, byteCount, capacity, pointList, lineList, triangleStrip,
                        out meshVertexCount);
                }

                if (meshVertexCount == 0)
                {
                    IndexedDrawTrace.Write(record.IndexedTrace, "no-primitives", submitId, record.PacketAddress);
                    return;
                }
            }

            // The programs may be kept for other draws: the mesh parameters of this draw go on a copy.
            var localDataPool = vertexInput.StageRef.Program is { Bindings.UsesMeshLocalDataPool: true } ? _host.GetMeshLocalDataPool() : 0;
            var meshStage = vertexInput.StageRef with
            {
                MeshDraw = (indirectMesh is null
                    ? new MeshDrawParameters(indexGroups.GroupCount != 0 ? meshInput.Geometry.SharedVertexCapacity | (meshInput.Geometry.SharedPrimitiveCapacity << 16) : meshVertexCount,
                        firstVertex, emission.FirstInstance, indexElementSize, indexAddress,
                        MeshInstancePacking.InstancesPerGroup(meshInput.Geometry, meshVertexCount, draw.InstanceCount) > 1 ? draw.InstanceCount : 0)
                    : new MeshDrawParameters(0, 0, 0, uint.MaxValue, indirectMesh.ParametersAddress)) with { LocalDataPool = localDataPool },
            };
            vertexInput = vertexInput.WithoutStage();
            vertexInput.Stage = meshStage;
        }

        // The kept programs serve other draws: this draw's object id and quad coverage go on a copy of the stage.
        if (state.PixelActive && pixelInput.StageRef.Program?.Bindings is { UsesObjectId: true } or { UsesQuadCoverage: true })
        {
            var drawStage = pixelInput.StageRef with { ObjectId = record.ObjectId, QuadCoverage = record.QuadCoverage };
            pixelInput = pixelInput.WithoutStage();
            pixelInput.Stage = drawStage;
        }

        IPreparedBindings vertexBindings;
        IPreparedBindings? pixelBindings;
        try
        {
            vertexBindings = PrepareBindings(vertexInput.StageRef);
            pixelBindings = state.PixelActive ? PrepareBindings(pixelInput.StageRef) : null;
        }
        catch (DrawImageTypeMismatchException rejection)
        {
            if (MeshDrawTrace.Active) MeshDrawTrace.Write("resource-rejected", rejection.Message);
            IndexedDrawTrace.Write(record.IndexedTrace, "resource-rejected", submitId, record.PacketAddress);
            if (_strictDrawResources)
            {
                throw _host.Fatal(rejection.Message);
            }

            if (_reportedDrawImageTypeMismatches.Add(rejection.WarningKey))
            {
                Console.Error.WriteLine($"[GPU][WARN][DRAW_SKIPPED] {rejection.Message} " +
                    "The draw was not executed. Images and FPS can be incorrect. Set SHARPEMU_STRICT_COMPUTE=1 to stop on this failure.");
            }

            return;
        }

        var vertexProgram = vertexInput.StageRef.Program ?? throw _host.Fatal("The vertex stage has no program.");
        var pixelProgram = pixelBindings is null ? null : pixelInput.StageRef.Program ?? throw _host.Fatal("The pixel stage has no program.");
        if (vertexProgram.UsesDeviceAddresses || (pixelProgram?.UsesDeviceAddresses ?? false))
        {
            _host.PrepareDeviceAddresses();
        }

        var owners = _host.BufferOwnerGeneration;
        _host.BindResources(vertexBindings);
        if (pixelBindings is not null)
        {
            _host.BindResources(pixelBindings);
        }

        ReadOnlySpan<BufferBinding> vertexBuffers;
        PreparedIndexBuffer indexBuffer;
        BufferBinding indirectArguments;
        var indirectBytes = record.IndirectOffsets is not null ? record.IndirectBytes :
            emission.Indexed ? RenderExecutor.IndexedIndirectArgumentsSize : RenderExecutor.AutoIndirectArgumentsSize;
        using (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Tag(SharpEmu.HLE.GpuMemory.OverlapTag.Vertex))
        {
            vertexBuffers = meshInput is null ? AcquireVertexBuffers(vertexInput) : default;
        }

        using (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Tag(SharpEmu.HLE.GpuMemory.OverlapTag.Index))
        {
            indexBuffer = meshInput is null ? AcquireIndexBuffer(in indexSource) : default;
        }

        using (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Tag(SharpEmu.HLE.GpuMemory.OverlapTag.Indirect))
        {
            indirectArguments = meshInput is null && emission.IndirectArgumentsAddress != 0
                ? _host.ObtainBuffer(emission.IndirectArgumentsAddress, indirectBytes, isWritten: false)
                : default;
        }
        RenderExecutor.DropUnwrittenColorTargets(context, ref state, pixelProgram);
        var reusedAttachments = inPlace && TryRestoreAttachments(record, ref state);
        if (reusedAttachments)
        {
            _inPlaceDraws.Increment();
        }
        else
        {
            if (inPlace)
            {
                _inPlaceRefused.Increment();
            }

            _renderingIsKept = false;
            if (!TakeVerifiedAcquisition(ref state))
            {
                AcquireAttachments(context, ref state);
            }

            NoteAcquiredTargets(record);
        }

        // An owner bound above can be merged by a later stage or acquisition; bind and acquire the buffers again
        // until none changes, so the draw records no retired owner.
        for (var attempt = 0; _host.BufferOwnerGeneration != owners; attempt++)
        {
            if (attempt == 8)
            {
                throw _host.Fatal("Buffer owners kept changing while a draw was prepared.");
            }

            owners = _host.BufferOwnerGeneration;
            _host.RebindBuffers(vertexBindings);
            if (pixelBindings is not null)
            {
                _host.RebindBuffers(pixelBindings);
            }

            if (meshInput is null)
            {
                vertexBuffers = AcquireVertexBuffers(vertexInput);
                indexBuffer = AcquireIndexBuffer(in indexSource);
                if (emission.IndirectArgumentsAddress != 0)
                {
                    indirectArguments = _host.ObtainBuffer(emission.IndirectArgumentsAddress,
                        indirectBytes, isWritten: false);
                }
            }
        }

        // Diagnostic: every distinct multisampled draw setup, with the registers that decide per-sample shading and
        // where the samples lie (DB_EQAA.PS_ITER_SAMPLES, PA_SC_AA_CONFIG, PA_SC_AA_SAMPLE_LOCS).
        if (TraceMultisampleDraws && (state.Rendering.Samples > 1 || context.AntialiasingConfig.SampleCountLog2 != 0))
        {
            var eqaa = context.EnhancedQualityAntialiasing;
            var aa = context.AntialiasingConfig;
            var setup =
                $"raster={state.Rendering.Samples} color={(state.Rendering.ColorSamples != 0 ? state.Rendering.ColorSamples : state.Rendering.SubstitutedColorSamples != 0 ? state.Rendering.SubstitutedColorSamples : state.Rendering.Samples)} " +
                $"colors={state.ColorCount} depth={state.Depth.HasTarget} extent={state.Rendering.Width}x{state.Rendering.Height} " +
                $"ps=0x{(state.PixelActive ? pixelInput.StageRef.Program?.Hash ?? 0 : 0):X16} " +
                $"ps.sampleInputs={(state.PixelActive && pixelInput.SampleShading)} " +
                $"eqaa.psIterLog2={eqaa.PixelShaderIterationSamples} eqaa.maxAnchorLog2={eqaa.MaxAnchorSamples} eqaa.maskExportLog2={eqaa.MaskExportSamples} eqaa.overRasterizeLog2={eqaa.OverRasterizationSamples} " +
                $"aa.samplesLog2={aa.SampleCountLog2} aa.exposedLog2={aa.ExposedSamplesLog2} " +
                $"scModeCntl1=0x{context.ScanModeControl1:X8} psIterSample={(context.ScanModeControl1 >> 16) & 1} " +
                $"spiPsInputEna=0x{context.ShaderInterface.PixelInputEnable:X8} spiBarycCntl=0x{context.ShaderInterface.BarycentricControl:X8} " +
                $"sampleLocs={string.Join(",", context.SampleLocations.Locations.Select(word => word.ToString("X8")))}";
            lock (_multisampleDrawsLogged)
            {
                if (_multisampleDrawsLogged.Add(setup))
                    Console.Error.WriteLine($"[GPU][INFO] multisample draw setup: {setup}");
            }
        }

        if (SharpEmu.HLE.BranchPathCounters.Enabled)
        {
            if (state.Rendering.ColorSamples != 0)
                SharpEmu.HLE.BranchPathCounters.Add(SharpEmu.HLE.BranchPathCounters.Path.MixedSampleDraws);
            if (state.Rendering.SubstitutedColorSamples != 0)
                SharpEmu.HLE.BranchPathCounters.Add(SharpEmu.HLE.BranchPathCounters.Path.MixedSampleFallbackDraws);
        }

        if (TraceMultisampleDraws && (state.Rendering.ColorSamples != 0 || state.Rendering.SubstitutedColorSamples != 0))
        {
            var mixedDraw =
                $"mixed-sample draw: color={Math.Max(state.Rendering.ColorSamples, state.Rendering.SubstitutedColorSamples)} raster={state.Rendering.Samples} " +
                $"vs=0x{vertexInput.StageRef.Program?.Hash ?? 0:X16} ps=0x{(state.PixelActive ? pixelInput.StageRef.Program?.Hash ?? 0 : 0):X16} " +
                $"colors={state.ColorCount} extent={state.Rendering.Width}x{state.Rendering.Height} " +
                $"topology={record.Topology} indexed={emission.Indexed} " +
                $"depthTest={state.Depth.HasTarget} " +
                (state.PixelActive
                    ? $"ps.sampleShading={pixelInput.SampleShading} ps.kill={pixelInput.KillEnable} ps.depthExport={pixelInput.DepthExportEnable} " +
                      $"ps.sampleMaskExport={pixelInput.SampleMaskExportEnable} ps.stencilExport={pixelInput.StencilRefExportEnable} " +
                      $"ps.earlyDepth={pixelInput.EarlyDepth} ps.inputs={pixelInput.InputCount} ps.scratch={pixelInput.ScratchDwords}"
                    : "ps=inactive") +
                $" eqaa.psIterSamplesLog2={context.EnhancedQualityAntialiasing.PixelShaderIterationSamples}" +
                $" eqaa.maxAnchorLog2={context.EnhancedQualityAntialiasing.MaxAnchorSamples}" +
                $" eqaa.staticAnchor={context.EnhancedQualityAntialiasing.StaticAnchorAssociations}" +
                $" eqaa.overRasterizeLog2={context.EnhancedQualityAntialiasing.OverRasterizationSamples}" +
                $" aa.samplesLog2={context.AntialiasingConfig.SampleCountLog2} aa.exposedLog2={context.AntialiasingConfig.ExposedSamplesLog2}" +
                $" aa.maxDistance={context.AntialiasingConfig.MaxSampleDistance}" +
                $" sampleLocs={string.Join(",", context.SampleLocations.Locations.Select(word => word.ToString("X8")))}" +
                $" centroid=0x{context.SampleLocations.CentroidPriority:X16}";
            lock (_multisampleDrawsLogged)
            {
                if (_multisampleDrawsLogged.Add(mixedDraw))
                    Console.Error.WriteLine($"[GPU][INFO] {mixedDraw}");
            }
        }

        // Nothing after the pipeline touches guest memory. A draw that may be left out while its
        // pipeline compiles is left out here, before anything of it is recorded: what came before
        // only bound state the record's ResetBindings drops, and uploaded what it reads.
        if (!ResolvePipeline(record, ref state, vertexInput, state.PixelActive ? pixelInput : null,
                PixelStageOf(pixelBindings is not null, pixelInput), indirectMesh is not null, out var pipeline))
        {
            DropInPlace(InPlaceDrop.Compiling);
            IndexedDrawTrace.Write(record.IndexedTrace, "pipeline-compiling", submitId, record.PacketAddress);
            return;
        }

        if (OpensPassForNothing(record, in state, in draw, in emission, reusedAttachments))
        {
            DropInPlace(InPlaceDrop.Empty);
            IndexedDrawTrace.Write(record.IndexedTrace, "empty-record", submitId, record.PacketAddress);
            return;
        }

        // Guard GPU-read indirect draw arguments before binding Graphics state or opening dynamic rendering,
        // because the clamp pass executes a compute dispatch with its own push constants outside rendering.
        // The guard covers every record of a run (IndirectOffsets, one slot each). Whether the run is drawn whole is
        // decided once, where it is drawn: the guard ends the rendering scope, which publishes a packed or mixed-sample
        // attachment, so CanShareIndexedBindings can answer differently here than there.
        var guarded = false;
        var drawIndirectArguments = indirectArguments;
        if (meshInput is null && emission.IndirectArgumentsAddress != 0 && _host.GuardsIndirectArguments)
        {
            guarded = true;
            if (!_host.TryGuardKnownIndirectDraw(emission.IndirectArgumentsAddress, emission.Indexed, draw.Count,
                    emission.Indexed ? record.IndirectOffsets : null, out drawIndirectArguments))
            {
                drawIndirectArguments = emission.Indexed
                    ? _host.GuardIndirectIndexedDraw(indirectArguments, draw.Count, record.IndirectOffsets)
                    : _host.GuardIndirectDraw(indirectArguments);
            }
        }

        if (record.SetBindDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x100);
        }

        if (record.SetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x200);
        }

        if (meshInput is null)
        {
            _host.BindVertexBuffers(vertexBuffers, vertexInput);
        }

        if (pixelBindings is not null && record.SetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x300);
        }

        Span<IPreparedBindings> stages = pixelBindings is null ? [vertexBindings] : [vertexBindings, pixelBindings];
        _host.CommitBindings(GpuBindPoint.Graphics, in pipeline, stages);
        VerifyRecipe(in state);
        VerifyReplay(in state);
        if (indexBuffer.Size != 0)
        {
            _host.BindIndexBuffer(indexBuffer.Binding, indexBuffer.Type);
            _host.NoteIndexSource(indexSource.HostData is null ? indexSource.Address : 0, indexSource.Size);
        }

        _host.SetDynamicState(in record.Dynamic);
        if (record.SetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x400);
        }

        if (record.WritesMemory)
        {
            _host.PrepareMemoryWritingDraw();
        }

        var imageSnapshot = _host.BeginImageSnapshot(pixelBindings);
        indirectMesh?.Prepare();
        if (meshInput is null && emission.IndirectArgumentsAddress != 0)
        {
            _host.PrepareIndirectDraw(
                in pipeline, emission.IndirectArgumentsAddress, drawIndirectArguments, emission.Indexed, emission.IndirectIndexLimit);
        }

        _host.NoteUpcomingDraw(in pipeline, UpcomingVertices(record.PrimitiveType, vertexInput, in draw, in emission, in indexSource));
        BeginDrawRendering(ref state, reusedAttachments);
        if (MeshDrawTrace.Active) MeshDrawTrace.Write("rendering", $"width={state.Rendering.Width} height={state.Rendering.Height} layers={state.Rendering.Layers} colors={state.ColorCount}");
        _host.BindPipeline(GpuBindPoint.Graphics, in pipeline);
        if (record.SetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x500);
        }

        if (record.IndexedTrace is { } trace)
        {
            _host.InsertDrawTraceMarker(IndexedDrawTrace.CreateLabel(trace, submitId, record.PacketAddress));
        }

        if (indirectMesh is not null)
        {
            indirectMesh.Draw();
            if (MeshDrawTrace.Active) MeshDrawTrace.Recorded();
        }
        else if (meshInput is { } mesh)
        {
            DrawMeshTasks(record, mesh, meshVertexCount, sharedGroupCount);
        }
        else if (emission.IndirectArgumentsAddress != 0 && emission.Indexed)
        {
            var targets = DrawState.BoundColors(ref state);
            issuedRun = imageSnapshot == 0 && record.IndirectOffsets is not null && _host.CanShareIndexedBindings(vertexBindings, targets, in state.Depth) &&
                (pixelBindings is null || _host.CanShareIndexedBindings(pixelBindings, targets, in state.Depth));
            if (issuedRun)
            {
                // A guarded run draws the guard's slots; only a host without the guard draws the guest's records.
                for (var index = 0; index < record.IndirectOffsets!.Length; index++)
                {
                    _host.DrawIndexedIndirect(guarded
                        ? drawIndirectArguments with { Offset = drawIndirectArguments.Offset + (ulong)index * IndirectArgumentGuard.SlotBytes }
                        : indirectArguments with { Offset = indirectArguments.Offset + record.IndirectOffsets[index] });
                }
            }
            else
            {
                // The first record (offset 0), from its guarded slot; RecordDraw records the others one at a time.
                _host.DrawIndexedIndirect(drawIndirectArguments);
            }
        }
        else if (emission.IndirectArgumentsAddress != 0)
        {
            _host.DrawIndirect(drawIndirectArguments);
        }
        else if (record.Kind == ResolvedDrawKind.Tessellation)
        {
            _host.Draw(draw.Count, 1, 0, 0);
        }
        else
        {
            EmitDraw(record.PrimitiveType, vertexInput, in draw, in emission);
        }

        _host.EndImageSnapshot(imageSnapshot, DrawState.BoundColors(ref state));
        IndexedDrawTrace.Write(record.IndexedTrace, "emitted", submitId, record.PacketAddress);
        if (record.SetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x600);
        }

        var writeStages = record.WriteStages;
        if ((writeStages & (GpuPipelineStage.VertexShaderBit | GpuPipelineStage.MeshShaderBitExt | GpuPipelineStage.TessellationEvaluationShaderBit)) == 0 &&
            (vertexProgram.WritesDeviceAddresses || RenderExecutor.WritesStorageImage(vertexProgram)))
        {
            // Vertex stores no barrier after the draw orders (RenderExecutor.HasUnorderedStoresInOpenPass).
            _vertexStoresUnordered = true;
            _vertexStoresPass = _host.RenderPassSerial;
        }

        if ((writeStages & GpuPipelineStage.FragmentShaderBit) != 0 && _host.DefersFragmentWritePassEnd &&
            ((writeStages & GpuPipelineStage.VertexShaderBit) == 0 || _host.OrdersVertexWritesInsidePass))
        {
            // Fragment stores cannot be made visible mid-pass on a tile-based GPU, but nothing
            // in this pass reads them before the guest says so; the pass end and the barrier
            // wait for the first consumer (ReleaseFragmentWrites).
            writeStages &= ~GpuPipelineStage.FragmentShaderBit;
            var firstStores = !StoresPendInOpenPass;
            NoteFragmentWrites(pixelInput.StageRef);
            _fragmentWritesPending = true;
            _fragmentWritesPass = _host.RenderPassSerial;
            if (firstStores)
            {
                NoteFirstStoresForHold(record, ref state);
            }
        }

        if (writeStages != GpuPipelineStage.None)
        {
            if (MeshDrawTrace.Active) MeshDrawTrace.Write("write-barrier", $"sourceStages={writeStages}");
            DropInPlace(InPlaceDrop.Stores);
            // Vertex-stage stores can be ordered inside the pass by a host that supports it;
            // ending the pass would store and reload every attachment for each such draw.
            if ((writeStages & GpuPipelineStage.FragmentShaderBit) != 0 || !_host.OrdersVertexWritesInsidePass)
            {
                _host.EndRendering(ScopeBreak.StoringDraw);
            }

            _host.ShaderWriteBarrier(writeStages);
        }
        else if (record.WriteStages != GpuPipelineStage.None)
        {
            // Only deferred fragment stores: the pass stays open.
            KeepTargetsBehindStores(record, ref state);
        }
        else
        {
            KeepTargets(record, ref state);
            if (meshInput is null && indirectMesh is null && imageSnapshot == 0)
            {
                var canShareRun = issuedRun || (record.IndirectOffsets is null && _host.IsRecordingWorker &&
                    _host.CanShareIndexedBindings(vertexBindings, DrawState.BoundColors(ref state), in state.Depth) &&
                    (pixelBindings is null || _host.CanShareIndexedBindings(pixelBindings, DrawState.BoundColors(ref state), in state.Depth)));
                SealReplay(record, in state, vertexInput, pixelInput, canShareRun);
                ArmRepeat(record, in state, vertexInput, pixelInput, in draw, in emission);
            }
        }

        if (record.SetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x700);
        }
    }

    private bool IsReplayable(ShaderProgramInfo? program)
    {
        if (program is null)
        {
            return false;
        }

        if (_replayablePrograms.TryGetValue(program, out var known))
        {
            return known;
        }

        var reason = UnreplayableReason(program);
        var replayable = reason is null;
        if (!replayable)
        {
            _unreplayablePrograms.AddOrUpdate(reason!, 1, static (_, count) => count + 1);
        }

        _replayablePrograms[program] = replayable;
        return replayable;
    }

    // A compute program whose one replay refusal is its flattened table seals a replay basis too: a dispatch whose table
    // alone differs replays with the table uploaded again and only that descriptor pushed.
    private bool IsDispatchReplayable(ShaderProgramInfo? program) => IsReplayable(program) || IsTableReplayable(program);

    // A graphics program whose one replay refusal is its flattened table seals a replay basis when the host keeps the
    // table rule (IRenderHost.ReplaysTableDraws; the Metal host's SHARPEMU_DRAW_TABLE_REPLAY=0 turns it off): a draw
    // replays it when everything StageInputMismatch compares is equal, the table's snapshot words included, so the sealed
    // draw's upload is what the full path would upload, or when the host binds what differs again (OnlyTableInputsDiffer). Off, such draws are refused at seal as before (replay_seal_refused vertex/pixel).
    // One that reads through device addresses does when the host binds its ranges again (RenderRecorder.PointerReads).
    private bool IsDrawReplayable(ShaderProgramInfo? program) =>
        program is { UsesDeviceAddresses: true } && ReplaysPointerReads
            ? PointerReplayRefusal(program) < 0
            : IsReplayable(program) || (_host.ReplaysTableDraws && IsTableReplayable(program));

    private static bool ReadsFlattenedTable(ShaderProgramInfo? program) =>
        program?.Bindings?.Find(ShaderCompiler.Resources.DescriptorBindingKind.FlattenedResourceTable) is not null;

    private bool IsTableReplayable(ShaderProgramInfo? program)
    {
        if (program is null)
        {
            return false;
        }

        if (_tableReplayablePrograms.TryGetValue(program, out var known))
        {
            return known;
        }

        var replayable = ReadsFlattenedTable(program) && UnreplayableReason(program, ignoreFlattenedTable: true) is null;
        _tableReplayablePrograms[program] = replayable;
        return replayable;
    }

    // Why a program cannot seal a replay basis, or null.
    // ignorePointerReads: a program that only reads through device addresses is asked about the rest.
    private static string? UnreplayableReason(ShaderProgramInfo program, bool ignoreFlattenedTable = false, bool ignorePointerReads = false)
    {
        var layout = program.Bindings;
        return layout is null ? "no_layout"
            : layout.UsesBindlessHeap ? "bindless"
            : program.UsesDeviceAddresses && !(ignorePointerReads && !program.WritesDeviceAddresses) ? "device_addresses"
            : program.CallRecordCallees.Count != 0 || layout.CallTargetCount != 0 || layout.CallArgumentCount != 0 ? "calls"
            : layout.UsesTessellationData ? "tessellation"
            : layout.UsesObjectId ? "object_id"
            : layout.UsesQuadCoverage ? "quad_coverage"
            : program.Frontend is { RequiresOrderedImagePreparation: true } ? "frontend"
            : layout.Find(ShaderCompiler.Resources.DescriptorBindingKind.ShaderData) is not null ? "shader_data"
            : !ignoreFlattenedTable && layout.Find(ShaderCompiler.Resources.DescriptorBindingKind.FlattenedResourceTable) is not null ? "flattened_table"
            : layout.Find(ShaderCompiler.Resources.DescriptorBindingKind.CallRecords) is not null ||
              layout.Find(ShaderCompiler.Resources.DescriptorBindingKind.CallMarks) is not null ? "call_records"
            : layout.Find(ShaderCompiler.Resources.DescriptorBindingKind.GlobalDataShare) is not null ? "gds"
            : layout.Find(ShaderCompiler.Resources.DescriptorBindingKind.LocalDataShareSpill) is not null ? "lds_spill"
            : layout.Find(ShaderCompiler.Resources.DescriptorBindingKind.DeviceAddressFallback) is not null ? "device_address_fallback"
            : null;
    }

    // StageInputMismatch's checks after the flattened table, for a stage whose table differs.
    // rangesRebound: the host binds the stage's device-address ranges again.
    private static int StageInputMismatchAfterTable(in ShaderStageResources current, in ShaderStageResources kept, bool rangesRebound = false)
    {
        var resources = current.Resources;
        var keptResources = kept.Resources;
        if (!rangesRebound && !ReferenceEquals(resources.DeviceAddressRanges, keptResources.DeviceAddressRanges) &&
            !resources.DeviceAddressRanges.AsSpan().SequenceEqual(keptResources.DeviceAddressRanges))
        {
            return 6;
        }

        if (resources.Heaps.Length != 0 || keptResources.Heaps.Length != 0)
        {
            return 7;
        }

        return ReferenceEquals(resources.MipStatistics, keptResources.MipStatistics) ||
            (resources.MipStatistics ?? []).AsSpan().SequenceEqual(keptResources.MipStatistics ?? [])
            ? -1
            : 8;
    }

    private static bool SameWordSets(uint[][] current, uint[][] kept)
    {
        if (ReferenceEquals(current, kept))
        {
            return true;
        }

        if (current.Length != kept.Length)
        {
            return false;
        }

        for (var index = 0; index < current.Length; index++)
        {
            if (!ReferenceEquals(current[index], kept[index]) && !current[index].AsSpan().SequenceEqual(kept[index]))
            {
                return false;
            }
        }

        return true;
    }

    private static int StageInputMismatch(in ShaderStageResources current, in ShaderStageResources kept, bool compareThreadLimits = true)
    {
        if (!ReferenceEquals(current.Program, kept.Program) || current.ShaderBase != kept.ShaderBase)
        {
            return 0;
        }

        if ((compareThreadLimits && current.ThreadLimits != kept.ThreadLimits) || current.MeshDraw != kept.MeshDraw || current.ObjectId != kept.ObjectId ||
            current.QuadCoverage != kept.QuadCoverage || current.TessellationData is { Length: > 0 } ||
            kept.TessellationData is { Length: > 0 } ||
            !(current.CallArguments ?? []).AsSpan().SequenceEqual(kept.CallArguments ?? []))
        {
            return 5;
        }

        var resources = current.Resources;
        var keptResources = kept.Resources;
        if (ReferenceEquals(resources, keptResources))
        {
            return -1;
        }

        if (!SameWordSets(resources.Images, keptResources.Images))
        {
            return 1;
        }

        if (!SameWordSets(resources.Samplers, keptResources.Samplers))
        {
            return 2;
        }

        if (!SameWordSets(resources.Buffers, keptResources.Buffers))
        {
            return 3;
        }

        if (!resources.FlattenedResourceTable.AsSpan().SequenceEqual(keptResources.FlattenedResourceTable))
        {
            return 4;
        }

        if (!ReferenceEquals(resources.DeviceAddressRanges, keptResources.DeviceAddressRanges) &&
            !resources.DeviceAddressRanges.AsSpan().SequenceEqual(keptResources.DeviceAddressRanges))
        {
            return 6;
        }

        if (resources.Heaps.Length != 0 || keptResources.Heaps.Length != 0)
        {
            return 7;
        }

        return ReferenceEquals(resources.MipStatistics, keptResources.MipStatistics) ||
            (resources.MipStatistics ?? []).AsSpan().SequenceEqual(keptResources.MipStatistics ?? [])
            ? -1
            : 8;
    }

    private bool SameVertexInput(VertexInputInfo vertexInput) =>
        vertexInput.Tessellation is null &&
        (ReferenceEquals(vertexInput.Buffers, _replayVertexBuffers) || vertexInput.Buffers.AsSpan().SequenceEqual(_replayVertexBuffers)) &&
        (ReferenceEquals(vertexInput.Attributes, _replayVertexAttributes) || vertexInput.Attributes.AsSpan().SequenceEqual(_replayVertexAttributes));

    private void SealReplay(ResolvedDraw record, in DrawState state, VertexInputInfo vertexInput, PixelInputInfo pixelInput, bool canShareRun = false)
    {
        _replayValid = false;
        _replayCanShareRun = false;
        if (!DrawReplayEnabled)
        {
            return;
        }

        // A host without item sequences (CurrentItemSequence 0, the Metal host) never replays: refused before the
        // per-program checks, which would cost every draw a lookup.
        var sequence = _host.CurrentItemSequence;
        var refusal = sequence == 0 ? 7
            : record.Kind != ResolvedDrawKind.Draw ? 0
            : StoresMemory(record) ? 1
            : record.IndexedTrace is not null ? 2
            : vertexInput.Tessellation is not null ? 3
            : !_inPlace.Valid ? 4
            : !IsDrawReplayable(vertexInput.StageRef.Program) ? 5
            : state.PixelActive && !IsDrawReplayable(pixelInput.StageRef.Program) ? 6
            : -1;

        if (refusal >= 0)
        {
            _sealRefusals[refusal].Increment();
            if (refusal is 5 or 6)
            {
                NotePointerSealRefusal(vertexInput.StageRef.Program);
                NotePointerSealRefusal(PixelStageOf(state.PixelActive, pixelInput).Program);
            }

            return;
        }

        _replayVertex = vertexInput.StageRef;
        _replayPixel = PixelStageOf(state.PixelActive, pixelInput);
        _replayVertexBuffers = vertexInput.Buffers;
        _replayVertexAttributes = vertexInput.Attributes;
        _replayPixelActive = state.PixelActive;
        _replayVertexProgram = state.Programs.Vertex;
        _replayPixelProgram = state.PixelActive ? state.Programs.Pixel : default;
        _replaySequence = sequence;
        _replayCanShareRun = canShareRun;
        _replayValid = true;
        _host.SealDrawReplay();
        LearnRecipe();
    }

    // The replay's comparisons of the draw with the sealed one: what the record and the resolved programs say, nothing
    // the preparation produces, so they run before it (RecordDrawCommands). The item sequence is asked again once the
    // preparation is open (TryReplayDraw): landing owed stores may run work between the two.
    // vertexTable, pixelTable: the stage differs from the sealed one only in its buffers or flattened table, which the host
    // binds again for the replay (IRenderHost.RebindsReplayedStages, TryReplayDrawTables).
    private bool IsReplayCandidate(ResolvedDraw record, in DrawState state, bool inPlace, VertexInputInfo vertexInput, PixelInputInfo pixelInput,
        in DrawEmission emission, out bool vertexTable, out bool pixelTable)
    {
        using var phaseScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawReplay);
        vertexTable = false;
        pixelTable = false;
        var offsets = record.IndirectOffsets;
        if ((offsets is not null && !_host.IsRecordingWorker) || !DrawReplayEnabled || !_replayValid || !inPlace || record.Kind != ResolvedDrawKind.Draw || StoresMemory(record) ||
            record.WriteStages != GpuPipelineStage.None || record.IndexedTrace is not null || MeshDrawTrace.Active)
        {
            return false;
        }

        if (offsets is not null && (!_replayCanShareRun || emission.IndirectArgumentsAddress == 0 || !emission.Indexed))
        {
            return false;
        }

        var sequence = _host.CurrentItemSequence;
        if (sequence == 0 || sequence != _replaySequence + 1)
        {
            return ReplayMiss(0);
        }

        if (state.PixelActive != _replayPixelActive)
        {
            return ReplayMiss(1);
        }

        // The same program descriptions with other handles (a module built again, another permutation): their compiles
        // are not known to be done, so the draw takes the full path and its early program wait.
        if (state.Programs.Vertex != _replayVertexProgram || (state.PixelActive && state.Programs.Pixel != _replayPixelProgram))
        {
            return ReplayMiss(23);
        }

        if (StageInputMismatch(vertexInput.StageRef, _replayVertex) is var vertexMismatch and >= 0)
        {
            if (!OnlyTableInputsDiffer(vertexMismatch, vertexInput.StageRef, _replayVertex))
                return ReplayMiss(2 + vertexMismatch);
            vertexTable = true;
        }

        if (state.PixelActive && StageInputMismatch(pixelInput.StageRef, _replayPixel) is var pixelMismatch and >= 0)
        {
            if (!OnlyTableInputsDiffer(pixelMismatch, pixelInput.StageRef, _replayPixel))
            {
                return ReplayMiss(11 + pixelMismatch);
            }

            pixelTable = true;
        }

        if (!SameVertexInput(vertexInput))
        {
            return ReplayMiss(20);
        }

        return true;
    }

    // The rest of the replay, inside the open preparation, for a draw IsReplayCandidate passed.
    private bool TryReplayDraw(ResolvedDraw record, ref DrawState state, VertexInputInfo vertexInput, PixelInputInfo pixelInput,
        in IndexSource indexSource, in DrawEmission emission, in DrawCall draw, bool vertexTable, bool pixelTable, DrawRecipe? recipe)
    {
        using var phaseScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawReplay);
        var offsets = record.IndirectOffsets;
        var sequence = _host.CurrentItemSequence;
        if (recipe is null && sequence != _replaySequence + 1)
        {
            return ReplayMiss(0);
        }

        RenderExecutor.DropUnwrittenColorTargets(record.Context, ref state, state.PixelActive ? pixelInput.StageRef.Program : null);
        if (!TryRestoreAttachments(record, ref state))
        {
            return recipe is null ? ReplayMiss(21) : RefuseRecipe(recipe, DrawRecipes.Refusal.Targets);
        }

        // In the full path's order: the images, then the vertex, index and argument buffers. What those move, the replay finds.
        ReadOnlySpan<BufferBinding> vertexBuffers = default;
        if (recipe is not null)
        {
            _replayValid = false;
            var refusal = _host.LoadDrawRecipe(recipe.Kept!);
            if (refusal != DrawRecipes.Refusal.Count)
            {
                return RefuseRecipe(recipe, refusal);
            }

            vertexTable = true;
            pixelTable = state.PixelActive;
            vertexBuffers = AcquireVertexBuffers(vertexInput);
        }

        var indexBuffer = AcquireIndexBuffer(in indexSource);
        var indirectArguments = emission.IndirectArgumentsAddress != 0
            ? _host.ObtainBuffer(emission.IndirectArgumentsAddress,
                offsets is not null ? record.IndirectBytes :
                emission.Indexed ? RenderExecutor.IndexedIndirectArgumentsSize : RenderExecutor.AutoIndirectArgumentsSize, isWritten: false)
            : default;
        if (!ResolvePipeline(record, ref state, vertexInput, state.PixelActive ? pixelInput : null,
                PixelStageOf(state.PixelActive, pixelInput), indirectMesh: false, out var pipeline))
        {
            // Left out while its pipeline compiles, as the full path leaves it out.
            DropInPlace(InPlaceDrop.Compiling);
            IndexedDrawTrace.Write(record.IndexedTrace, "pipeline-compiling", record.SubmitId, record.PacketAddress);
            _replayValid = false;
            return true;
        }

        var guarded = emission.IndirectArgumentsAddress != 0 && _host.GuardsIndirectArguments;
        if (!TryGuardInScope(in emission, draw.Count, offsets, ref indirectArguments))
        {
            return recipe is null ? ReplayMiss(24) : RefuseRecipe(recipe, DrawRecipes.Refusal.Guard);
        }

        var replayed = vertexTable || pixelTable
            ? _host.TryReplayDrawTables(in pipeline, vertexInput.StageRef, PixelStageOf(state.PixelActive, pixelInput),
                state.PixelActive, vertexTable, pixelTable)
            : _host.TryReplayDraw(in pipeline, vertexInput.StageRef, PixelStageOf(state.PixelActive, pixelInput), state.PixelActive);
        if (!replayed)
        {
            return recipe is null ? ReplayMiss(22) : RefuseRecipe(recipe, DrawRecipes.Refusal.Rebind);
        }

        if (recipe is not null)
        {
            _host.BindVertexBuffers(vertexBuffers, vertexInput);
        }

        NoteSampledTextures(vertexInput.StageRef);
        if (state.PixelActive)
        {
            NoteSampledTextures(pixelInput.StageRef);
        }

        var submitId = record.SubmitId;
        if (record.SetBindDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x100);
        }

        if (record.SetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x400);
        }

        if (indexBuffer.Size != 0)
        {
            _host.BindIndexBuffer(indexBuffer.Binding, indexBuffer.Type);
            _host.NoteIndexSource(indexSource.HostData is null ? indexSource.Address : 0, indexSource.Size);
        }

        _host.SetDynamicState(in record.Dynamic);
        if (emission.IndirectArgumentsAddress != 0)
        {
            _host.PrepareIndirectDraw(
                in pipeline, emission.IndirectArgumentsAddress, indirectArguments, emission.Indexed, emission.IndirectIndexLimit);
        }

        _host.NoteUpcomingDraw(in pipeline, UpcomingVertices(record.PrimitiveType, vertexInput, in draw, in emission, in indexSource));
        BeginDrawRendering(ref state, reusedAttachments: true);
        _host.BindPipeline(GpuBindPoint.Graphics, in pipeline);
        if (record.SetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x500);
        }

        if (offsets is not null)
        {
            for (var index = 0; index < offsets.Length; index++)
                _host.DrawIndexedIndirect(indirectArguments with { Offset = indirectArguments.Offset + (guarded ? (ulong)index * IndirectArgumentGuard.SlotBytes : offsets[index]) });
        }
        else if (emission.IndirectArgumentsAddress != 0 && emission.Indexed)
        {
            _host.DrawIndexedIndirect(indirectArguments);
        }
        else if (emission.IndirectArgumentsAddress != 0)
        {
            _host.DrawIndirect(indirectArguments);
        }
        else
        {
            EmitDraw(record.PrimitiveType, vertexInput, in draw, in emission);
        }

        if (record.SetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x600);
        }

        KeepTargets(record, ref state);
        if (record.SetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x700);
        }

        if (recipe is not null)
        {
            recipe.Failures = 0;
            DrawRecipes.NotePlay();
            SealRecipe(in state, vertexInput, pixelInput);
        }
        else if ((vertexTable || pixelTable) && _host.KeepsReboundDraw)
        {
            _replayVertex = vertexInput.StageRef;
            _replayPixel = PixelStageOf(state.PixelActive, pixelInput);
        }

        _replaySequence = sequence;
        _host.SealDrawReplay();
        if (recipe is null)
        {
            _drawReplays.Increment();
        }

        if (recipe is null && (ReadsFlattenedTable(vertexInput.StageRef.Program) || (state.PixelActive && ReadsFlattenedTable(pixelInput.StageRef.Program))))
        {
            _drawTableReplays.Increment();
        }

        ArmRepeat(record, in state, vertexInput, pixelInput, in draw, in emission);
        return true;
    }

    // The guard of the records the GPU reads, for a draw that binds through the replay: a guard pass of its own would end the scope
    // whose bindings the replay keeps.
    private bool TryGuardInScope(in DrawEmission emission, uint count, uint[]? offsets, ref BufferBinding arguments)
    {
        if (emission.IndirectArgumentsAddress == 0 || !_host.GuardsIndirectArguments)
        {
            return true;
        }

        if (_host.TryGuardKnownIndirectDraw(emission.IndirectArgumentsAddress, emission.Indexed, count, offsets, out var known))
        {
            arguments = known;
            return true;
        }

        return _host.TryGuardIndirectDrawInScope(arguments, emission.Indexed, count, offsets, out arguments);
    }

    private static readonly bool DirectMeshIndices = Environment.GetEnvironmentVariable("SHARPEMU_DIRECT_MESH_INDICES") != "0";

    private ulong ExpandMeshIndices(ResolvedDraw record, in IndexSource indexSource, in DrawEmission emission, uint elementSize, int byteCount,
        int capacity, bool pointList, bool lineList, bool triangleStrip, out uint vertexCount)
    {
        byte[]? rentedBytes = null;
        uint[]? rentedIndices = null;
        try
        {
            var bytes = indexSource.HostData is { } hostData ? hostData.AsSpan(0, byteCount)
                : (rentedBytes = System.Buffers.ArrayPool<byte>.Shared.Rent(byteCount)).AsSpan(0, byteCount);
            if (indexSource.HostData is null && !_host.TryReadGuest(indexSource.Address, bytes))
                throw _host.Fatal("The mesh index buffer cannot be read.");
            rentedIndices = System.Buffers.ArrayPool<uint>.Shared.Rent(capacity);
            var restartIndex = elementSize == 2 ? ushort.MaxValue : uint.MaxValue;
            var written = pointList
                ? MeshIndexAssembly.ExpandPoints(bytes, rentedIndices.AsSpan(0, capacity), elementSize,
                    emission.VertexOffset, record.PrimitiveRestart, restartIndex)
                : MeshIndexAssembly.ExpandTriangles(bytes, rentedIndices.AsSpan(0, capacity), elementSize, emission.VertexOffset,
                    triangleStrip, record.PrimitiveRestart, restartIndex, record.Context.RasterMode.ProvokingVertexLast);
            if (lineList) written &= ~1;
            vertexCount = checked((uint)written);
            return written == 0 ? 0 : _host.UploadMeshVertexIndices(rentedIndices.AsSpan(0, written));
        }
        finally
        {
            if (rentedIndices is not null) System.Buffers.ArrayPool<uint>.Shared.Return(rentedIndices);
            if (rentedBytes is not null) System.Buffers.ArrayPool<byte>.Shared.Return(rentedBytes);
        }
    }

    private bool TryGetIndexGroups(in IndexSource source, in GuestGeometryConfiguration geometry, GpuPrimitiveTopology topology, uint indexCount,
        uint elementSize, out MeshIndexGroupTable groups)
    {
        groups = default;
        if (topology != GpuPrimitiveTopology.TriangleList || geometry.SharedPrimitiveCapacity == 0 || geometry.TaskLaunched ||
            indexCount / 3 <= geometry.InputPrimitiveCountPerWorkgroup)
        {
            return false;
        }

        return _host.TryGetMeshIndexGroups(new MeshIndexGroupRequest(source.Address, indexCount, elementSize,
            geometry.SharedVertexCapacity, geometry.SharedPrimitiveCapacity), out groups);
    }

    private void DrawMeshTasks(ResolvedDraw record, MeshDrawConfiguration mesh, uint meshVertexCount, uint sharedGroupCount)
    {
        ref readonly var draw = ref record.Draw;
        ref readonly var emission = ref record.Emission;
        var primitiveCount = MeshInstancePacking.PrimitiveCount(mesh.Geometry, meshVertexCount);
        var instancesPerGroup = MeshInstancePacking.InstancesPerGroup(mesh.Geometry, meshVertexCount, draw.InstanceCount);
        var instanceGroupCount = (uint)(((ulong)draw.InstanceCount + instancesPerGroup - 1) / instancesPerGroup);
        var groupCount = sharedGroupCount != 0 ? sharedGroupCount
            : (uint)(((ulong)primitiveCount + mesh.Geometry.InputPrimitiveCountPerWorkgroup - 1) / mesh.Geometry.InputPrimitiveCountPerWorkgroup);
        var totalGroupCount = (ulong)groupCount * instanceGroupCount;
        if (groupCount > mesh.Execution.MaxGroupCountX || instanceGroupCount > mesh.Execution.MaxGroupCountY ||
            totalGroupCount > mesh.Execution.MaxGroupTotalCount)
        {
            // Left out, as the GPU preparation leaves out an indirect draw over the limits.
            var left = Interlocked.Increment(ref _meshDrawsOverLimits);
            if ((left & (left - 1)) == 0)
            {
                Console.Error.WriteLine($"[GPU][WARN] A mesh draw over the device group limits was left out ({left} so far): " +
                    $"groups={groupCount}/{mesh.Execution.MaxGroupCountX} instances={draw.InstanceCount} instance_groups={instanceGroupCount}/{mesh.Execution.MaxGroupCountY} " +
                    $"total={totalGroupCount}/{mesh.Execution.MaxGroupTotalCount} vertices={draw.Count} " +
                    $"hash=0x{(record.State.Programs.VertexInput.StageRef.Program?.Hash ?? 0ul):X16}.");
            }

            return;
        }

        if (RenderTrace.Enabled)
        {
            RenderTrace.Write($"MeshDraw vertices={draw.Count} instances={draw.InstanceCount} groups={groupCount} " +
                $"threads={mesh.Geometry.ThreadsPerGroup} ldsDwords={mesh.Geometry.LocalDataShareDwords}");
        }

        _host.DrawMeshTasks(groupCount, instanceGroupCount, 1);
        if (MeshDrawTrace.Active)
        {
            MeshDrawTrace.Write("command-recorded", $"groups={groupCount}/{instanceGroupCount}/1 threads={mesh.Geometry.ThreadsPerGroup} wave={mesh.Geometry.WaveSize} lds={mesh.Geometry.LocalDataShareDwords} firstVertex={emission.FirstVertex} firstInstance={emission.FirstInstance}");
            MeshDrawTrace.Recorded();
        }
    }

    // The guest ranges a draw reads besides its stages' resources, for IRenderHost.LandOwedStoresBeforePreparation:
    // its vertex buffers (as AcquireVertexBuffers sizes them), index and indirect-argument buffers, and colour and
    // depth targets. Only while the host owes a store, so a draw pays nothing for the walk otherwise.
    private void LandOwedStoresBeforeDraw(ResolvedDraw record, ref DrawState state, VertexInputInfo vertexInput,
        in ShaderStageResources pixelStage, in IndexSource indexSource, in DrawEmission emission)
    {
        var ranges = new List<(ulong Address, ulong Size)>(VertexInputInfo.MaxBuffers + 8);
        var buffers = vertexInput.Buffers;
        for (var slot = 0; slot < buffers.Length; slot++)
        {
            var size = buffers[slot].Size;
            foreach (var attribute in vertexInput.Attributes)
            {
                if (attribute.BufferIndex == slot && buffers[slot].Stride == 0 && attribute.Descriptor.RecordCount != 0 &&
                    attribute.Descriptor.OutOfBounds == 2)
                {
                    size = Math.Max(size, (ulong)attribute.OffsetBytes + ConstantAttributeByteSize(attribute.Descriptor));
                }
            }

            ranges.Add((buffers[slot].Address, size));
        }

        if (indexSource.Enabled && indexSource.HostData is null)
        {
            ranges.Add((indexSource.Address, indexSource.Size));
        }

        if (emission.IndirectArgumentsAddress != 0)
        {
            ranges.Add((emission.IndirectArgumentsAddress, record.IndirectOffsets is not null ? record.IndirectBytes :
                emission.Indexed ? RenderExecutor.IndexedIndirectArgumentsSize : RenderExecutor.AutoIndirectArgumentsSize));
        }

        for (var index = 0; index < state.ColorCount; index++)
        {
            var data = state.Colors[index].Resolution.Request.Description.Data;
            ranges.Add((data.Address, data.Size));
        }

        if (state.Depth.HasTarget)
        {
            var depth = state.Depth.Target.Target;
            ranges.Add((depth.DepthAddress, depth.DepthSize));
            ranges.Add((depth.StencilAddress, depth.StencilSize));
            ranges.Add((depth.HtileAddress, depth.HtileSize));
        }

        ReadOnlySpan<ShaderStageResources> stages = state.PixelActive ? [vertexInput.StageRef, pixelStage] : [vertexInput.StageRef];
        _host.LandOwedStoresBeforePreparation(stages, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(ranges));
    }

    private ReadOnlySpan<BufferBinding> AcquireVertexBuffers(VertexInputInfo vertexInput)
    {
        using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawVertexBufferAcquisition);
        var buffers = vertexInput.Buffers;
        if (buffers.Length > VertexInputInfo.MaxBuffers)
        {
            throw _host.Fatal($"The vertex input has too many buffers: count={buffers.Length} max={VertexInputInfo.MaxBuffers}.");
        }

        Span<VertexBufferRange> ranges = stackalloc VertexBufferRange[VertexInputInfo.MaxBuffers];
        Span<ulong> sizes = stackalloc ulong[buffers.Length];
        for (var slot = 0; slot < buffers.Length; slot++)
        {
            sizes[slot] = buffers[slot].Size;
        }

        foreach (var attribute in vertexInput.Attributes)
        {
            var slot = attribute.BufferIndex;
            var descriptor = attribute.Descriptor;
            if (buffers[slot].Stride != 0 || descriptor.RecordCount == 0 || descriptor.OutOfBounds != 2)
            {
                continue;
            }

            // This bounds mode tests only whether the record count is nonzero.
            // Constant attributes still need the full format extent.
            sizes[slot] = Math.Max(sizes[slot], (ulong)attribute.OffsetBytes + ConstantAttributeByteSize(descriptor));
        }

        var rangeCount = 0;
        for (var slot = 0; slot < buffers.Length; slot++)
        {
            ref readonly var vertex = ref buffers[slot];
            var size = sizes[slot];
            if (size == 0)
            {
                continue;
            }

            if (vertex.Address == 0 || size > ulong.MaxValue - vertex.Address)
            {
                throw _host.Fatal($"The vertex buffer range is invalid: address=0x{vertex.Address:X16} size=0x{size:X16}.");
            }

            ranges[rangeCount++] = new VertexBufferRange { BaseAddress = vertex.Address, RequestedEnd = vertex.Address + size };
        }

        ranges[..rangeCount].Sort(static (left, right) => left.BaseAddress.CompareTo(right.BaseAddress));
        Span<VertexBufferRange> merged = _vertexRanges;
        var mergedCount = 0;
        for (var i = 0; i < rangeCount; i++)
        {
            ref readonly var range = ref ranges[i];
            if (mergedCount != 0 && merged[mergedCount - 1].RequestedEnd >= range.BaseAddress)
            {
                merged[mergedCount - 1].RequestedEnd = Math.Max(merged[mergedCount - 1].RequestedEnd, range.RequestedEnd);
                continue;
            }

            merged[mergedCount++] = new VertexBufferRange { BaseAddress = range.BaseAddress, RequestedEnd = range.RequestedEnd };
        }

        for (var i = 0; i < mergedCount; i++)
        {
            ref var range = ref merged[i];
            var size = _host.ClampMappedSize(range.BaseAddress, range.RequestedSize);
            range.AcquiredEnd = range.BaseAddress + size;
            range.Binding = _host.ObtainBuffer(range.BaseAddress, size, isWritten: false);
        }

        var prepared = _vertexBindings.AsSpan(0, buffers.Length);
        BufferBinding? nullBuffer = null;
        Span<ulong> acquiredBytes = stackalloc ulong[buffers.Length];
        acquiredBytes.Clear();
        for (var slot = 0; slot < buffers.Length; slot++)
        {
            ref readonly var vertex = ref buffers[slot];
            if (sizes[slot] == 0)
            {
                nullBuffer ??= _host.NullBuffer;
                prepared[slot] = nullBuffer.Value;
                continue;
            }

            var found = -1;
            for (var i = 0; i < mergedCount; i++)
            {
                if (vertex.Address >= merged[i].BaseAddress && vertex.Address < merged[i].AcquiredEnd)
                {
                    found = i;
                    break;
                }
            }

            if (found < 0)
            {
                throw _host.Fatal($"The vertex buffer address is outside the acquired range: address=0x{vertex.Address:X16}.");
            }

            ref readonly var owner = ref merged[found];
            prepared[slot] = new BufferBinding(owner.Binding.Handle, owner.Binding.Offset + vertex.Address - owner.BaseAddress);
            acquiredBytes[slot] = owner.AcquiredEnd - vertex.Address;
        }

        foreach (var attribute in vertexInput.Attributes)
        {
            var slot = attribute.BufferIndex;
            _host.TraceVertexBuffer(vertexInput.StageRef.Program?.Hash ?? 0, attribute, buffers[slot],
                prepared[slot], sizes[slot], acquiredBytes[slot]);
        }

        return prepared;
    }

    private PreparedIndexBuffer AcquireIndexBuffer(in IndexSource source)
    {
        using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawIndexBufferAcquisition);
        if (!source.Enabled)
        {
            return default;
        }

        if (source.Size == 0)
        {
            throw _host.Fatal($"The index buffer is empty: address=0x{source.Address:X16} type={(int)source.Type}.");
        }

        var binding = source.HostData is { } hostData
            ? _host.UploadTransient(hostData.AsSpan(0, checked((int)source.Size)), TransientIndexAlignment)
            : _host.ObtainBuffer(source.Address, source.Size, isWritten: false);
        return new PreparedIndexBuffer(binding, source.Size, source.Type);
    }

    private static bool IsSupportedSampleCount(uint samples) => samples is 1 or 2 or 4 or 8;

    private static int _mixedSampleDepthWarned;

    // Asked once a draw: the answer may depend on the pass that is open, which acquiring the targets can end.
    private bool StandsInForDepth(ContextRegisters context, in DrawState state) =>
        state.Depth.HasTarget && state.Depth.Target.Target.Samples > 1 &&
        _host.SupportsMixedDepthSamples(state.Depth.Target.Target.Samples, MixedSampleRules.SameAtOneSample(context, in state));

    // Makes state.Rendering in place.
    private void AcquireAttachments(ContextRegisters context, ref DrawState state)
    {
        using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawAttachmentPreparation);
        ref var rendering = ref state.Rendering;
        rendering = default;
        rendering.Width = uint.MaxValue;
        rendering.Height = uint.MaxValue;
        rendering.Layers = uint.MaxValue;
        rendering.ColorAttachmentCount = state.ColorCount;
        var (fewestSamples, attachmentSamples) = MixedSampleRules.ColorSampleRange(DrawState.BoundColors(ref state));
        var mixedColors = fewestSamples != attachmentSamples;
        if (mixedColors)
        {
            if (!_host.SupportsMixedColorSamples)
            {
                throw _host.Fatal($"Mixed color attachment sample counts are not supported: {DescribeColorSamples(context, ref state)}.");
            }

            NoteMixedColorSamples(context, ref state);
        }

        // What the draw rasterizes at, for a draw through temporaries: an attachment that holds as many needs none.
        var rasterSamples = state.Depth.HasTarget && !RenderExecutor.DropMixedSampleDepth
            ? Math.Max(attachmentSamples, state.Depth.Target.Target.Samples)
            : attachmentSamples;
        // A host with SupportsMixedDepthSamples (Metal) draws at the color's count and stands in for the depth target
        // itself, and drop-depth draws without the depth: neither goes through multisample temporaries, unless the color
        // attachments differ among themselves.
        var standsInForDepth = StandsInForDepth(context, in state);
        var substitute = mixedColors || (state.ColorCount != 0 && state.Depth.HasTarget &&
            !RenderExecutor.DropMixedSampleDepth && !standsInForDepth &&
            MixedSampleRules.NeedsSubstitution(_host.SupportsMixedAttachmentSamples, fewestSamples, rasterSamples));
        if (substitute)
        {
            _host.PrepareMixedSampleFallback();
            NoteMixedSampleFallback(fewestSamples, rasterSamples);
        }

        for (var i = 0; i < state.ColorCount; i++)
        {
            ref var target = ref state.Colors[i];
            if (!target.Image.IsValid)
            {
                throw _host.Fatal($"A color target has no image: slot={target.Slot} address=0x{target.Resolution.BaseAddress:X16}.");
            }

            var acquired = _host.AcquireColorAttachment(in target);
            target.Image = acquired.Image;
            target.View = acquired.View;
            var samples = target.Resolution.Samples;
            if (acquired.Samples != samples || acquired.View.Handle == 0)
            {
                throw _host.Fatal($"The color attachment does not match its target: slot={target.Slot} imageSamples={acquired.Samples} targetSamples={samples} view=0x{acquired.View.Handle:X}.");
            }

            var throughTemporary = substitute && samples < rasterSamples;
            if (throughTemporary && acquired.Packed is not null)
            {
                throw _host.Fatal($"A packed color target cannot be drawn through a multisample temporary: slot={target.Slot} " +
                    $"address=0x{target.Resolution.BaseAddress:X16} colorSamples={samples} rasterSamples={rasterSamples}.");
            }

            var view = target.Resolution.Request.View;
            rendering.Width = Math.Min(rendering.Width, target.Resolution.Extent.Width);
            rendering.Height = Math.Min(rendering.Height, target.Resolution.Extent.Height);
            rendering.Layers = Math.Min(rendering.Layers, view.LayerCount);
            var clear = acquired.MetadataClear ? acquired.MetadataClearValue : target.Resolution.ColorClearValue;
            if (acquired.Packed is { } packed) clear = packed.Encoding.ConvertClear(clear);
            rendering.ColorAttachments[i] = new RenderingAttachment(
                acquired.View,
                target.Resolution.AttachmentFormat,
                clear.Uint32_0,
                clear.Uint32_1,
                clear.Uint32_2,
                clear.Uint32_3,
                acquired.MetadataClear,
                HasDepth: false,
                DepthClear: false,
                HasStencil: false,
                StencilClear: false) {
                    Packed = acquired.Packed,
                    Backing = throughTemporary ? acquired.Backing : null,
                    BackingRange = new SubresourceRange(view.BaseLevel, 1, view.BaseLayer, view.LayerCount),
                };
        }

        if (state.Depth.HasTarget)
        {
            ref var depth = ref state.Depth;
            var target = depth.Target.Target;
            // The pass renders the layers all its targets have, so its depth view has no others: the depth and the pending
            // clear of a layer the colour targets lack stay as they are.
            if (rendering.Layers < target.Request.View.LayerCount)
            {
                var narrowed = target.Request;
                narrowed.View = narrowed.View with
                {
                    LayerCount = rendering.Layers,
                    Type = rendering.Layers == 1 ? GpuImageViewType.Type2D : narrowed.View.Type,
                };
                target = target with { Request = narrowed };
                depth.Target = depth.Target with { Target = target };
            }

            var acquired = _host.AcquireDepthAttachment(in depth);
            depth.View = acquired.View;
            depth.MetadataClear = acquired.MetadataClear;
            depth.StencilMetadataClear = acquired.StencilMetadataClear;
            if (acquired.View.Handle == 0 || acquired.Samples != target.Samples)
            {
                throw _host.Fatal($"The depth attachment does not match its target: imageSamples={acquired.Samples} targetSamples={target.Samples} view=0x{acquired.View.Handle:X}.");
            }

            // SHARPEMU_MIXED_SAMPLES=drop-depth (experimental): a pass that tests color against depth of another
            // sample count (Ghost of Tsushima's checkerboard) is drawn without its depth attachment, depth and
            // stencil tests off, instead of stopping the GPU.
            if (RenderExecutor.DropMixedSampleDepth && attachmentSamples != 0 && attachmentSamples != target.Samples)
            {
                if (Interlocked.Exchange(ref _mixedSampleDepthWarned, 1) == 0)
                {
                    Console.Error.WriteLine(
                        $"[GPU][WARN] A pass mixing color and depth sample counts is drawn without its depth: color={attachmentSamples} depth={target.Samples}.");
                }

                state.Depth = default;
                goto DepthDone;
            }

            var loadState = depth.LoadState;
            _host.TransitionDepthAttachment(in depth, loadState.AttachmentWriteAspects(target.Format));
            var view = target.Request.View;
            rendering.Width = Math.Min(rendering.Width, target.Width);
            rendering.Height = Math.Min(rendering.Height, target.Height);
            rendering.Layers = Math.Min(rendering.Layers, view.LayerCount);
            var aspects = ViewFormatRules.DepthAspects(target.Format);
            rendering.DepthStencilAttachment = new RenderingAttachment(
                acquired.View,
                view.Format,
                BitConverter.SingleToUInt32Bits(depth.Target.State.DepthClearValue),
                depth.Target.State.StencilClearValue,
                0,
                0,
                IsClear: false,
                HasDepth: (aspects & GpuImageAspect.DepthBit) != 0,
                DepthClear: depth.LoadClear,
                HasStencil: (aspects & GpuImageAspect.StencilBit) != 0,
                StencilClear: depth.LoadStencilClear);
        }

    DepthDone:
        var depthSamples = state.Depth.HasTarget ? state.Depth.Target.Target.Samples : 0;
        if (MixedSampleRules.ScopeSamples(fewestSamples, attachmentSamples, depthSamples, _host.SupportsMixedAttachmentSamples,
                standsInForDepth) is not { } counts)
        {
            throw _host.Fatal($"Mixed color and depth sample counts are not supported: color={attachmentSamples} depth={depthSamples}.");
        }

        rendering.Samples = counts.Samples;
        rendering.ColorSamples = counts.ColorSamples;
        rendering.SubstitutedColorSamples = counts.SubstitutedColorSamples;
        rendering.CoverageSamples = counts.SubstitutedColorSamples != 0 ? MixedSampleRules.CoverageSamples(context, counts.Samples) : 0;
        if (state.ColorCount == 0 && !state.Depth.HasTarget)
        {
            rendering.Width = _host.Limits.MaxFramebufferWidth;
            rendering.Height = _host.Limits.MaxFramebufferHeight;
            // No attachment gives the sample count: the pass takes the one the draw's pipeline is made with
            // (ShaderPipelineCache.FillGraphicsState), which is also what an occlusion query counts by.
            rendering.Samples = attachmentSamples = 1u << context.AntialiasingConfig.SampleCountLog2;
            if (state.PixelActive || state.CountsSamples)
            {
                // Rasterization with no attachment: the scissor bounds the pixels the program runs on, or the query counts.
                var scissor = context.Clip.RasterizationKill
                    ? default
                    : RenderExecutor.ResolveScissor(context.ScreenViewport, context.ScanMode, rendering.Width, rendering.Height);
                rendering.Width = (uint)Math.Max(1, scissor.Left + Math.Max(0, scissor.Right - scissor.Left));
                rendering.Height = (uint)Math.Max(1, scissor.Top + Math.Max(0, scissor.Bottom - scissor.Top));
                rendering.RasterizesWithoutAttachments = true;
            }
        }
        else if (!IsSupportedSampleCount(rendering.Samples))
        {
            throw _host.Fatal($"The render state has no valid attachments: samples={rendering.Samples} colors={state.ColorCount} depth={state.Depth.HasTarget}.");
        }

        if (rendering.Layers == uint.MaxValue)
        {
            rendering.Layers = 1;
        }

        if (rendering.Width == 0 || rendering.Height == 0 || rendering.Layers == 0 || rendering.Width == uint.MaxValue || rendering.Height == uint.MaxValue)
        {
            throw _host.Fatal($"The rendering area is invalid: width={rendering.Width} height={rendering.Height} layers={rendering.Layers}.");
        }

    }

    // The draw's pipeline, kept from the previous draw when nothing it is made from changed. False
    // when the host is still compiling it and the draw may be left out meanwhile
    // (MayLeaveOutWhileCompiling, asked only then: a ready pipeline makes the answer moot).
    private bool ResolvePipeline(ResolvedDraw record, ref DrawState state, VertexInputInfo vertexInput, PixelInputInfo? pixelInput,
        in ShaderStageResources pixelStage, bool indirectMesh, out PipelineHandle pipeline)
    {
        var boundSlots = 0u;
        for (var index = 0; index < state.ColorCount; index++)
        {
            boundSlots |= 1u << (int)state.Colors[index].Slot;
        }

        var key = new PipelineKey(
            record.ContextStamp,
            record.DynamicStamp,
            record.TargetVersion,
            state.ColorCount,
            boundSlots,
            state.Depth.HasTarget,
            vertexInput.Attributes,
            vertexInput.Buffers,
            pixelInput?.InterpolatorSettings,
            state.Programs.Vertex.Id,
            state.Programs.Pixel.Id,
            (int)record.Topology,
            record.PrimitiveRestart,
            state.Programs.DisableBlending);
        var kept = _pipeline;
        if (kept.Valid && (PipelineKey.ByContent
                ? kept.Key.SamePipelineAs(in key) && PipelineKey.SamePipelineRendering(in kept.Rendering, in state.Rendering, state.ColorCount)
                : kept.Key == key && kept.Rendering.Equals(state.Rendering)))
        {
            _pipelineKept.Increment();
            pipeline = kept.Handle;
            return true;
        }

        _pipelineMissed.Increment();
        var memo = LiveSwitches.PipelineMemo.Value;
        var memoKey = default(PipelineMemoKey);
        var memoHash = 0;
        var remembered = default(PipelineHandle);
        if (memo != 0 && PipelineMemo.Takes(vertexInput))
        {
            memoKey = PipelineMemoKey.Of(DrawState.BoundColors(ref state), in state.Depth, pixelInput, record.Context, in state.Rendering,
                record.Topology, record.PrimitiveRestart, state.Programs.DisableBlending, state.Programs.Vertex.Id, state.Programs.Pixel.Id);
            memoHash = memoKey.Hash();
            if (_pipelineMemo.TryFind(in memoKey, memoHash, vertexInput, out remembered))
            {
                if (memo == 1)
                {
                    pipeline = remembered;
                    KeepPipeline(kept, in key, in state, pipeline);
                    return true;
                }
            }
            else
            {
                memo = 1;
            }
        }
        else
        {
            memo = 0;
        }

        // From here on memo is 2 only for a draw the memo answered (verify).
        if (_pipelines.TryFindGraphicsPipeline(
                DrawState.BoundColors(ref state),
                in state.Depth,
                vertexInput,
                pixelInput,
                record.Context,
                in state.Rendering,
                record.Topology,
                record.PrimitiveRestart,
                state.Programs.DisableBlending,
                state.Programs.Vertex,
                state.Programs.Pixel,
                out pipeline))
        {
            // Built already: whether the draw could have been left out does not matter.
        }
        else if (MayLeaveOutWhileCompiling(record, ref state, in vertexInput.StageRef, in pixelStage, indirectMesh))
        {
            if (!_pipelines.TryCreateGraphicsPipeline(
                    DrawState.BoundColors(ref state),
                    in state.Depth,
                    vertexInput,
                    pixelInput,
                    record.Context,
                    in state.Rendering,
                    record.Topology,
                    record.PrimitiveRestart,
                    state.Programs.DisableBlending,
                    state.Programs.Vertex,
                    state.Programs.Pixel,
                    out pipeline))
            {
                // Nothing is kept: a later draw asks again and finds the compile done.
                return false;
            }
        }
        else
        {
            pipeline = _pipelines.CreateGraphicsPipeline(
                DrawState.BoundColors(ref state),
                in state.Depth,
                vertexInput,
                pixelInput,
                record.Context,
                in state.Rendering,
                record.Topology,
                record.PrimitiveRestart,
                state.Programs.DisableBlending,
                state.Programs.Vertex,
                state.Programs.Pixel);
        }

        if (memo == 2)
        {
            // The key holds the one input the lookup reads that another thread sets (MipStatistics.TitleUsesCounters). A
            // difference with other words than the memo was asked with is that, and the lookup's answer is the draw's.
            if (!remembered.Equals(pipeline) && !PipelineMemoKey.Of(DrawState.BoundColors(ref state), in state.Depth, pixelInput, record.Context,
                    in state.Rendering, record.Topology, record.PrimitiveRestart, state.Programs.DisableBlending, state.Programs.Vertex.Id,
                    state.Programs.Pixel.Id).Same(in memoKey))
            {
                PipelineMemo.NoteRaced();
                KeepPipeline(kept, in key, in state, pipeline);
                return true;
            }

            if (!remembered.Equals(pipeline))
            {
                throw _host.Fatal(
                    $"SHARPEMU_PIPELINE_MEMO=verify: the pipeline lookup of a draw differs from the pipeline it remembered: submit={record.SubmitId} " +
                    $"packet=0x{record.PacketAddress:X16} vertex=0x{vertexInput.StageRef.Program?.Hash ?? 0:X16} pixel=0x{pixelStage.Program?.Hash ?? 0:X16} " +
                    $"topology={record.Topology} colors={state.ColorCount} depth={state.Depth.HasTarget}.");
            }

            PipelineMemo.NoteVerified();
        }
        else if (memo == 1)
        {
            _pipelineMemo.Keep(in memoKey, memoHash, vertexInput, pipeline);
        }

        KeepPipeline(kept, in key, in state, pipeline);
        return true;
    }

    // The draw's pipeline for the next draw. The rendering state is compared by what a pipeline takes from it alone
    // (SamePipelineRendering), so one that is the same there is not copied over the kept one.
    private static void KeepPipeline(KeptPipeline kept, in PipelineKey key, in DrawState state, PipelineHandle pipeline)
    {
        if (kept.Valid && kept.Handle.Equals(pipeline))
        {
            _pipelineSame.Increment();
        }

        if (!kept.Valid || !PipelineKey.ByContent || !PipelineKey.SamePipelineRendering(in kept.Rendering, in state.Rendering, state.ColorCount))
        {
            kept.Rendering = state.Rendering;
        }

        kept.Key = key;
        kept.Handle = pipeline;
        kept.Valid = true;
    }
}
