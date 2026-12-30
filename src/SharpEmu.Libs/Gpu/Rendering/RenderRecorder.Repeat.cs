// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Rendering;

// Draw repeat (DrawRepeat): the recorder's half. A draw recorded as one plain native draw call (a direct one, or an indirect
// one drawn from its final record, TakeFinalRecord, or from the counts the executor read, DrawAutoWithCpuArguments), with no stores and nothing left to land, arms a template
// where the replay is sealed; the next draw of its kind under the same register snapshot (CommandStreamTranslation checks
// that) is encoded from it with its own index range and counts.
internal sealed partial class RenderRecorder
{
    // A draw as the template encodes it: the template's, with this draw's own index range, counts and offsets.
    internal readonly record struct RepeatedDraw(DrawCall Draw, DrawEmission Emission, IndexSource Index)
    {
        // An indirect record can say nothing, and then nothing is encoded (as EmitDraw and DrawAutoWithCpuArguments). What one
        // says that the GPU reads is not known.
        public bool DrawsNothing => !CountsOnGpu && (Draw.Count == 0 || Draw.InstanceCount == 0);

        public bool CountsOnGpu => Emission.IndirectArgumentsAddress != 0;
    }

    private bool _repeatArmed;
    private bool _repeatIndexed;
    private bool _repeatIndirect;
    private bool _repeatReadsPointers;
    // Its offsets are what a repeat without an index buffer adds to its own first vertex and first instance.
    private VertexInputInfo _repeatVertexInput = new();
    private ShaderProgram _repeatVertexProgram;
    private ShaderStageResources _repeatVertexStage;
    private ShaderStageResources _repeatPixelStage;
    private bool _repeatNotesSampled;
    private GuestPrimitiveType _repeatPrimitiveType;
    private DrawCall _repeatDraw;
    private DrawEmission _repeatEmission;
    private IndexSource _repeatIndex;
    private bool _repeatSetBindDebug;
    private bool _repeatSetAutoDebug;
    // The pipeline the draw was drawn with and the interpolator words it was found by, for a delta (DrawDelta).
    private PipelineHandle _repeatPipeline;
    private uint[] _repeatInterpolators = [];

    // Templates armed so far (CommandStreamTranslation: the draw it ran armed one).
    internal long RepeatArms { get; private set; }

    internal bool RepeatArmed => _repeatArmed;

    // The armed template was recorded as an indirect draw: an indexed one repeats as indirect draws only, a direct one as direct
    // draws. One without an index buffer whose counts the executor read is recorded as a direct one.
    internal bool RepeatIndirect => _repeatIndirect;

    // The armed template reads through device addresses, whose ranges a repeat does not bind again: only a delta draws it.
    internal bool RepeatReadsPointers => _repeatReadsPointers;

    // The template the last arm captured, for SHARPEMU_DRAW_REPEAT=verify.
    internal (RepeatedDraw Repeated, GuestPrimitiveType PrimitiveType) RepeatTemplate =>
        (new RepeatedDraw(_repeatDraw, _repeatEmission, _repeatIndex), _repeatPrimitiveType);

    /// <summary>
    /// A draw without an index buffer whose record the GPU reads, with the words of that record in place of its address: what the
    /// GPU draws (verify). False when they cannot be read, as while GPU work may still write them.
    /// </summary>
    internal bool TryReadCounts(in RepeatedDraw onGpu, out RepeatedDraw counted)
    {
        counted = onGpu;
        Span<uint> words = stackalloc uint[(int)(RenderExecutor.AutoIndirectArgumentsSize / sizeof(uint))];
        if (!_host.TryReadFinalDrawCounts(onGpu.Emission.IndirectArgumentsAddress, MemoryMarshal.AsBytes(words)))
        {
            return false;
        }

        counted = onGpu with
        {
            Draw = onGpu.Draw with { Count = words[0], InstanceCount = words[1], FirstInstance = words[3] },
            Emission = onGpu.Emission with { FirstVertex = words[2], FirstInstance = words[3], IndirectArgumentsAddress = 0 },
        };
        return true;
    }

    internal void DisarmRepeat() => _repeatArmed = false;

    // Where the replay is sealed: the draw kept its targets and stores nothing. draw and emission are what the recorder
    // drew (an indirect record's words once they are read). Only a draw through the plain host draw call arms, an indexed one from
    // guest index memory.
    private void ArmRepeat(ResolvedDraw record, in DrawState state, VertexInputInfo vertexInput, PixelInputInfo pixelInput,
        in DrawCall draw, in DrawEmission emission)
    {
        _repeatArmed = false;
        if (DrawRepeat.Mode == DrawRepeat.RepeatMode.Off)
        {
            return;
        }

        var readsPointers = ReadsPointers(in vertexInput.StageRef, in PixelStageOf(state.PixelActive, pixelInput));
        // A template that reads through device addresses is drawn as a delta alone, which binds through the sealed replay.
        if (RefuseArm(record, in state, vertexInput, pixelInput, in draw, in emission, readsPointers && ReplaysPointerReads && _replayValid) is { } refusal)
        {
            DrawRepeat.RefuseArm(refusal);
            NoteArmRefusalDetail(refusal, record, in emission);
            return;
        }

        if (!_host.ArmDrawRepeat(emission.Indexed))
        {
            DrawRepeat.RefuseArm(DrawRepeat.ArmRefusal.Host);
            return;
        }

        _repeatReadsPointers = readsPointers;
        _repeatIndexed = emission.Indexed;
        _repeatIndirect = record.Emission.IndirectArgumentsAddress != 0;
        _repeatVertexInput = vertexInput;
        _repeatVertexProgram = state.Programs.Vertex;
        ref readonly var pixelStage = ref PixelStageOf(state.PixelActive, pixelInput);
        _repeatNotesSampled = CountsSampledMips(in vertexInput.StageRef) || CountsSampledMips(in pixelStage);
        KeepRepeatStages(in vertexInput.StageRef, in pixelStage);
        _repeatPrimitiveType = record.PrimitiveType;
        _repeatDraw = draw;
        _repeatEmission = emission;
        _repeatIndex = record.Index;
        _repeatSetBindDebug = record.SetBindDebug;
        _repeatSetAutoDebug = record.SetAutoDebug;
        _repeatPipeline = _pipeline.Handle;
        _repeatInterpolators = state.PixelActive ? pixelInput.InterpolatorSettings : [];
        _repeatArmed = true;
        RepeatArms++;
    }

    // A repeat looks at its stages only to note the textures they count (_repeatNotesSampled).
    private void KeepRepeatStages(in ShaderStageResources vertex, in ShaderStageResources pixel)
    {
        if (_repeatNotesSampled)
        {
            _repeatVertexStage = vertex;
            _repeatPixelStage = pixel;
        }
        else if (_repeatVertexStage.Program is not null)
        {
            _repeatVertexStage = default;
            _repeatPixelStage = default;
        }
    }

    // What the two largest refusals of a title that stores from most of its draws are made of (arm_stores_by, arm_emission_by).
    private static void NoteArmRefusalDetail(DrawRepeat.ArmRefusal refusal, ResolvedDraw record, in DrawEmission emission)
    {
        if (refusal == DrawRepeat.ArmRefusal.Stores)
        {
            DrawRepeat.NoteArmStores(ArmStoresOf(record));
        }
        else if (refusal == DrawRepeat.ArmRefusal.Emission)
        {
            DrawRepeat.NoteArmEmission(ArmEmissionOf(in emission));
        }
    }

    internal static DrawRepeat.ArmStores ArmStoresOf(ResolvedDraw record) =>
        (record.WriteStages & GpuPipelineStage.FragmentShaderBit) != 0 ? DrawRepeat.ArmStores.FragmentStage
        : record.WriteStages != GpuPipelineStage.None ? DrawRepeat.ArmStores.VertexStage
        : record.WritesGuestMemory ? DrawRepeat.ArmStores.GuestStore
        : DrawRepeat.ArmStores.MemoryUse;

    internal static DrawRepeat.ArmEmission ArmEmissionOf(in DrawEmission emission) =>
        emission.IndirectArgumentsAddress != 0 ? DrawRepeat.ArmEmission.Indirect
        : !emission.Indexed ? DrawRepeat.ArmEmission.Automatic
        : emission.TriangleListIndices != 0 ? DrawRepeat.ArmEmission.Fan
        : DrawRepeat.ArmEmission.Patches;

    internal static DrawRepeat.ArmRefusal? RefuseArm(ResolvedDraw record, in DrawState state, VertexInputInfo vertexInput,
        PixelInputInfo pixelInput, in DrawCall draw, in DrawEmission emission, bool pointersRebound = false)
    {
        ref readonly var index = ref record.Index;
        if (record.Kind != ResolvedDrawKind.Draw || record.TessellationHull is not null || vertexInput.Tessellation is not null)
        {
            return DrawRepeat.ArmRefusal.Kind;
        }

        // WritesMemory alone is a device-address read.
        if ((record.WritesMemory && !pointersRebound) || record.WritesGuestMemory || record.WriteStages != GpuPipelineStage.None)
        {
            return DrawRepeat.ArmRefusal.Stores;
        }

        // The full path drops a metadata clear quad, which it knows by its count and positions: each draw takes it.
        if (record.MayBeMetadataClear)
        {
            return DrawRepeat.ArmRefusal.MetadataClear;
        }

        if (record.IndirectOffsets is not null)
        {
            return DrawRepeat.ArmRefusal.Run;
        }

        if (record.IndexedTrace is not null)
        {
            return DrawRepeat.ArmRefusal.Traced;
        }

        // An indexed indirect draw left on the GPU (its record not final) keeps its argument buffer. One without an index buffer is
        // drawn as a delta from its own.
        if ((!emission.Indexed && !DrawDelta.TakesNonIndexed) || (emission.Indexed && emission.IndirectArgumentsAddress != 0) || emission.TriangleListIndices != 0 || emission.PatchControlPoints != 0)
        {
            return DrawRepeat.ArmRefusal.Emission;
        }

        // Nothing was encoded: the encoder may not hold the draw's state.
        if (emission.IndirectArgumentsAddress == 0 && (draw.Count == 0 || draw.InstanceCount == 0))
        {
            return DrawRepeat.ArmRefusal.ZeroCount;
        }

        if (emission.Indexed &&
            (!index.Enabled || index.HostData is not null || index.Type is not (GpuIndexType.Uint16 or GpuIndexType.Uint32)))
        {
            return DrawRepeat.ArmRefusal.Index;
        }

        if (state.Programs.MeshInput is not null)
        {
            return DrawRepeat.ArmRefusal.Mesh;
        }

        if (record.PrimitiveType is not (GuestPrimitiveType.PointList or GuestPrimitiveType.LineList or GuestPrimitiveType.LineStrip or
            GuestPrimitiveType.TriangleList or GuestPrimitiveType.TriangleFan or GuestPrimitiveType.TriangleStrip or GuestPrimitiveType.Polygon or
            GuestPrimitiveType.RectangleList or GuestPrimitiveType.RectangleListLegacy))
        {
            return DrawRepeat.ArmRefusal.Topology;
        }

        // A program that reads device addresses names memory no binding does. pointersRebound: whoever draws the template binds
        // its ranges again.
        if (!pointersRebound && (vertexInput.StageRef.Program is not { UsesDeviceAddresses: false } ||
            (state.PixelActive && pixelInput.StageRef.Program is not { UsesDeviceAddresses: false })))
        {
            return DrawRepeat.ArmRefusal.DeviceAddresses;
        }

        return null;
    }

    // Whether NoteSampledTextures counts anything for the stage.
    private static bool CountsSampledMips(in ShaderStageResources stage)
    {
        if (stage.Program is not { } program)
        {
            return false;
        }

        var statistics = stage.Resources.MipStatistics;
        var images = Math.Min(program.Images.Length, stage.Resources.Images.Length);
        for (var index = 0; index < images; index++)
        {
            if (program.Images[index].Class != ImageResourceClass.Sampled)
            {
                continue;
            }

            if (statistics is null || index >= statistics.Length ||
                statistics[index] == ShaderCompiler.Resources.ResourceSnapshot.NoMipStatistics ||
                (statistics[index] & ShaderCompiler.Resources.ResourceSnapshot.MipStatisticsEnabled) != 0)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Whether the armed template may be drawn again now with another index range: the conditions of this recorder and
    /// of the host, in that order. Changes nothing but the host's token (disarmed on a host refusal).
    /// </summary>
    internal DrawRepeat.Refusal CheckRepeat()
    {
        if (!_repeatArmed)
        {
            return DrawRepeat.Refusal.NoTemplate;
        }

        if (RenderTrace.Enabled || MeshDrawTrace.Active || IndexedDrawTrace.Enabled ||
            RenderExecutor.SkippedPixelPrograms.Count != 0 || RenderExecutor.LiveSkips.Enabled)
        {
            return DrawRepeat.Refusal.Trace;
        }

        // A deferred fragment store of the open pass: the full path checks the draw's image reads against it
        // (ReleaseFragmentWritesForImageReads) and may end the pass.
        if (StoresPendInOpenPass)
        {
            return DrawRepeat.Refusal.PendingStores;
        }

        var host = _host.CheckDrawRepeat();
        if (host != DrawRepeat.Refusal.Count)
        {
            _repeatArmed = false;
        }

        return host;
    }

    /// <summary>
    /// The template's draw with this draw's index range and counts. A direct draw's are its arguments, as DrawIndexedCore
    /// derives them (the index limit is its count); an indirect draw's are its record's words, as TakeFinalRecord takes
    /// them. False when GPU work may still write the record.
    /// </summary>
    internal bool TryDescribeRepeat(in DrawIndexedArguments arguments, out RepeatedDraw repeated)
    {
        var elementSize = _repeatIndex.Type == GpuIndexType.Uint16 ? 2ul : 4ul;
        var index = _repeatIndex with { Address = arguments.IndexAddress, Size = elementSize * arguments.IndexCount };
        if (arguments.IndirectArgumentsAddress == 0)
        {
            repeated = new(_repeatDraw with { Count = arguments.IndexCount },
                _repeatEmission with { IndirectIndexLimit = arguments.IndexCount }, index);
            return true;
        }

        Span<uint> words = stackalloc uint[(int)(RenderExecutor.IndexedIndirectArgumentsSize / sizeof(uint))];
        if (!_host.TryReadFinalIndirectRecord(arguments.IndirectArgumentsAddress, MemoryMarshal.AsBytes(words)))
        {
            repeated = default;
            return false;
        }

        var indexLimit = arguments.UnboundedIndexBuffer ? uint.MaxValue : arguments.IndexCount;
        var guarded = IndirectArgumentGuard.ClampDrawIndexed(words, indexLimit);
        repeated = new(_repeatDraw with { Count = guarded.IndexCount, InstanceCount = guarded.InstanceCount, FirstInstance = words[4] },
            _repeatEmission with
            {
                FirstIndex = guarded.FirstIndex,
                VertexOffset = unchecked((int)words[3]),
                FirstInstance = words[4],
                IndirectIndexLimit = indexLimit,
            }, index);
        return true;
    }

    /// <summary>
    /// The same for a draw without an index buffer, whose counts and offsets are its packet's or its record's (resolved), as
    /// DrawAutoWithCpuArguments and DrawAutoCore derive them. leavesRecord: its full path leaves the record to the GPU when the host
    /// takes it so. False when it is to be read here and GPU work may still write it.
    /// </summary>
    internal bool TryDescribeRepeat(in DrawAutoArguments arguments, uint indexOffset, bool leavesRecord, out DrawAutoArguments resolved,
        out RepeatedDraw repeated)
    {
        resolved = arguments;
        if (arguments.IndirectArgumentsAddress != 0 && !(leavesRecord && _host.DrawsDeltasIndirect &&
            LeavesRecord(arguments.IndirectArgumentsAddress)))
        {
            Span<uint> words = stackalloc uint[(int)(RenderExecutor.AutoIndirectArgumentsSize / sizeof(uint))];
            if (!_host.TryReadFinalDrawCounts(arguments.IndirectArgumentsAddress, MemoryMarshal.AsBytes(words)))
            {
                repeated = default;
                return false;
            }

            resolved = RenderExecutor.WithRecord(in arguments, words);
        }

        repeated = DescribeDelta(new RepeatedDraw(_repeatDraw, _repeatEmission, _repeatIndex), indexOffset, in resolved, _repeatVertexInput);
        return true;
    }

    // Of the record alone, what RenderExecutor.CanDrawAutoIndirectOnGpu and the host ask before they leave it to the GPU.
    private bool LeavesRecord(ulong address) =>
        (address & 3) == 0 && address <= ulong.MaxValue - RenderExecutor.AutoIndirectArgumentsSize &&
        _host.ClampMappedSize(address, RenderExecutor.AutoIndirectArgumentsSize) == RenderExecutor.AutoIndirectArgumentsSize &&
        _host.TakesIndirectDrawArguments(_repeatVertexProgram, address, RenderExecutor.AutoIndirectArgumentsSize);

    /// <summary>
    /// Leaves the sealed draw to the next item in place of one that draws nothing (CheckRepeat passed just before).
    /// </summary>
    internal void PassSealedDraw()
    {
        _host.SealDrawRepeat();
        KeepReplayAcrossRepeat();
    }

    /// <summary>
    /// Whether the repeated draw's index range is mapped whole. The full path stops a range at its mapped part
    /// (RenderExecutor); the armed template's own range went through it.
    /// </summary>
    internal bool RepeatIndexMapped(in RepeatedDraw repeated) =>
        repeated.DrawsNothing || repeated.Index == _repeatIndex ||
        _host.ClampMappedIndexSize(repeated.Index.Address, repeated.Index.Size) == repeated.Index.Size;

    /// <summary>
    /// Whether no fill the open pass holds can be under the draw's indices: the template's own full path checked its range by
    /// backing (BeginRendering), so another range is drawn from only while the pass holds none.
    /// </summary>
    internal bool RepeatIndexClearOfHeldFills(in RepeatedDraw repeated) =>
        repeated.DrawsNothing || repeated.Index == _repeatIndex || !_host.HoldsPassFills;

    /// <summary>
    /// Encodes the armed template again as <paramref name="repeated"/> (CheckRepeat passed just before). False, with
    /// nothing drawn and the template disarmed, when obtaining the index range moved the host's state (then the full
    /// path runs and obtains the same range again).
    /// </summary>
    internal bool TryRepeat(ulong submitId, in RepeatedDraw repeated)
    {
        var (draw, emission, index) = repeated;
        if (repeated.DrawsNothing)
        {
            PassSealedDraw();
            return true;
        }

        BufferBinding binding;
        if (index == _repeatIndex)
        {
            // The range the last draw was encoded with, which nothing moved since (CheckRepeat).
            binding = _host.BoundIndexBuffer;
        }
        else
        {
            using (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Tag(SharpEmu.HLE.GpuMemory.OverlapTag.Index))
            {
                binding = _host.ObtainBuffer(index.Address, index.Size, isWritten: false);
            }

            if (_host.CheckDrawRepeat() != DrawRepeat.Refusal.Count)
            {
                _repeatArmed = false;
                DrawRepeat.Refuse(DrawRepeat.Refusal.IndexMoved);
                return false;
            }
        }

        SetSealedDrawDebugInformation(submitId, in repeated);
        if (_repeatNotesSampled)
        {
            NoteSampledTextures(_repeatVertexStage);
            NoteSampledTextures(_repeatPixelStage);
        }

        if (_repeatSetBindDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x100);
        }

        if (_repeatIndexed)
        {
            _host.RepeatDrawIndexed(binding, index.Type, draw.Count, draw.InstanceCount, emission.FirstIndex, emission.VertexOffset,
                emission.FirstInstance);
        }
        else
        {
            _host.DrawSealedNonIndexed(draw.Count, draw.InstanceCount, emission.FirstVertex, emission.FirstInstance, rebound: false);
        }

        if (_repeatSetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x600);
        }

        _repeatIndex = index;
        _repeatDraw = draw;
        _repeatEmission = emission;
        KeepReplayAcrossRepeat();
        return true;
    }

    // As the executor describes the draw's record.
    private void SetSealedDrawDebugInformation(ulong submitId, in RepeatedDraw repeated)
    {
        var (draw, emission, index) = repeated;
        if (_repeatIndexed)
        {
            _host.SetDebugInformation(RecordedOperation.DrawIndex, submitId, draw.Count, 0, 1, draw.InstanceCount, index.Address);
        }
        else
        {
            _host.SetDebugInformation(RecordedOperation.DrawIndexAuto, submitId, draw.Count, 0, emission.FirstVertex, draw.InstanceCount, draw.FirstInstance);
        }
    }

    // A repeat changes nothing of what the adjacent-draw replay sealed (it commits no binding): a draw after it may still
    // replay the draw the replay was sealed by, as it could right after that one.
    private void KeepReplayAcrossRepeat()
    {
        var sequence = _host.CurrentItemSequence;
        if (_replayValid && sequence != 0 && sequence == _replaySequence + 1)
        {
            _replaySequence = sequence;
        }
    }
}
