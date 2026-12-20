// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Rendering;

// Draw repeat (DrawRepeat): the recorder's half. A direct indexed draw recorded as one plain native draw call, with no
// stores and nothing left to land, arms a template where the replay is sealed; the next draw under the same register
// snapshot (CommandStreamTranslation checks that) is encoded from it with its own index range and count.
internal sealed partial class RenderRecorder
{
    private bool _repeatArmed;
    private ShaderStageResources _repeatVertexStage;
    private ShaderStageResources _repeatPixelStage;
    private bool _repeatPixelActive;
    private VertexInputInfo _repeatVertexInput = null!;
    private GuestPrimitiveType _repeatPrimitiveType;
    private DrawCall _repeatDraw;
    private DrawEmission _repeatEmission;
    private IndexSource _repeatIndex;
    private bool _repeatSetBindDebug;
    private bool _repeatSetAutoDebug;

    // Templates armed so far (CommandStreamTranslation: the draw it ran armed one).
    internal long RepeatArms { get; private set; }

    internal bool RepeatArmed => _repeatArmed;

    // The template the last arm captured, for SHARPEMU_DRAW_REPEAT=verify.
    internal (DrawCall Draw, DrawEmission Emission, IndexSource Index, GuestPrimitiveType PrimitiveType) RepeatTemplate =>
        (_repeatDraw, _repeatEmission, _repeatIndex, _repeatPrimitiveType);

    internal void DisarmRepeat() => _repeatArmed = false;

    // Where the replay is sealed: the draw kept its targets and stores nothing. Only a direct indexed draw drawn from
    // guest index memory through the plain host draw call arms; its programs read no device addresses (memory no
    // binding names).
    private void ArmRepeat(ResolvedDraw record, in DrawState state, VertexInputInfo vertexInput, PixelInputInfo pixelInput)
    {
        _repeatArmed = false;
        if (DrawRepeat.Mode == DrawRepeat.RepeatMode.Off)
        {
            return;
        }

        ref readonly var emission = ref record.Emission;
        ref readonly var index = ref record.Index;
        if (record.Kind != ResolvedDrawKind.Draw || record.WritesMemory || record.WriteStages != GpuPipelineStage.None ||
            record.IndirectOffsets is not null || record.IndexedTrace is not null || record.TessellationHull is not null ||
            !emission.Indexed || emission.IndirectArgumentsAddress != 0 || emission.TriangleListIndices != 0 || emission.PatchControlPoints != 0 ||
            !index.Enabled || index.HostData is not null || index.Type is not (GpuIndexType.Uint16 or GpuIndexType.Uint32) ||
            vertexInput.Tessellation is not null || state.Programs.MeshInput is not null ||
            record.PrimitiveType is not (GuestPrimitiveType.PointList or GuestPrimitiveType.LineList or GuestPrimitiveType.LineStrip or
                GuestPrimitiveType.TriangleList or GuestPrimitiveType.TriangleFan or GuestPrimitiveType.TriangleStrip or GuestPrimitiveType.Polygon or
                GuestPrimitiveType.RectangleList or GuestPrimitiveType.RectangleListLegacy) ||
            vertexInput.Stage.Program is not { UsesDeviceAddresses: false } ||
            (state.PixelActive && pixelInput.Stage.Program is not { UsesDeviceAddresses: false }) ||
            !_host.ArmDrawRepeat())
        {
            return;
        }

        _repeatVertexStage = vertexInput.Stage;
        _repeatPixelStage = state.PixelActive ? pixelInput.Stage : default;
        _repeatPixelActive = state.PixelActive;
        _repeatVertexInput = vertexInput;
        _repeatPrimitiveType = record.PrimitiveType;
        _repeatDraw = record.Draw;
        _repeatEmission = emission;
        _repeatIndex = index;
        _repeatSetBindDebug = record.SetBindDebug;
        _repeatSetAutoDebug = record.SetAutoDebug;
        _repeatArmed = true;
        RepeatArms++;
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
        if (_fragmentWritesPending)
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

    // The template's draw with this draw's count and index range: what DrawIndexedCore derives from a direct draw's
    // arguments (the index limit is its count, as for any direct draw).
    internal (DrawCall Draw, DrawEmission Emission, IndexSource Index) RepeatedDraw(ulong indexAddress, uint indexCount)
    {
        var elementSize = _repeatIndex.Type == GpuIndexType.Uint16 ? 2ul : 4ul;
        return (_repeatDraw with { Count = indexCount }, _repeatEmission with { IndirectIndexLimit = indexCount },
            _repeatIndex with { Address = indexAddress, Size = elementSize * indexCount });
    }

    /// <summary>
    /// Encodes the armed template again with this index range and count (CheckRepeat passed just before). False, with
    /// nothing drawn and the template disarmed, when obtaining the index range moved the host's state (then the full
    /// path runs and obtains the same range again).
    /// </summary>
    internal bool TryRepeat(ulong submitId, ulong indexAddress, uint indexCount)
    {
        var (draw, emission, index) = RepeatedDraw(indexAddress, indexCount);
        BufferBinding binding;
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

        _host.SetDebugInformation(RecordedOperation.DrawIndex, submitId, indexCount, 0, 1, draw.InstanceCount, indexAddress);
        _host.RestoreDrawRepeat();
        _host.BindIndexBuffer(binding, index.Type);
        _host.NoteIndexSource(index.Address, index.Size);
        NoteSampledTextures(_repeatVertexStage);
        if (_repeatPixelActive)
        {
            NoteSampledTextures(_repeatPixelStage);
        }

        if (_repeatSetBindDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x100);
        }

        EmitDraw(_repeatPrimitiveType, _repeatVertexInput, in draw, in emission);
        if (_repeatSetAutoDebug)
        {
            SetDrawDebugPhase(submitId, in draw, 0x600);
        }

        // The draw is the template's again (the caller seals it once the item ends); its record would reset the bindings
        // after it, as the full path's does.
        _repeatArmed = _host.ArmDrawRepeat();
        _repeatIndex = index;
        _repeatDraw = draw;
        _repeatEmission = emission;
        _host.ResetBindings();
        return true;
    }
}
