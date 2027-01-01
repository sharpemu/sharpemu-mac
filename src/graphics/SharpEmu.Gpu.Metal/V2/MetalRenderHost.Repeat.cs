// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Draw repeat on the Metal host (DrawRepeat, RenderRecorder.Repeat.cs). A draw recorded through the plain
/// drawIndexedPrimitives branch arms, and one without an index buffer through the drawPrimitives branch or as a mesh pipeline's
/// launch (DrawMesh and DrawMeshIndirect, which send what the counts size for each draw). Once its item has ended the engine seals it: what the state it left on the encoder
/// stands on (item count, command buffer, encoder, pass, image cache epochs, acquisitions). The next draw may be one more
/// such call on that encoder, with no other state sent, only while all of it stands: no other item and no
/// relay command ran on the worker since, the same command buffer, encoder and pass, the binding epoch and image set
/// unchanged with no refresh waiting, no completion stores owed, the same pipeline on the encoder, and no acquisition or
/// binding reset since the seal.
/// </summary>
internal sealed partial class MetalRenderHost
{
    private bool _repeatArmed;
    private bool _repeatSealed;
    private bool _repeatIndexed;
    private long _repeatItem;
    private ulong _repeatSerial;
    private MetalCommandBuffer _repeatCommandBuffer;
    private MetalEncoder _repeatEncoder;
    private long _repeatPassSerial;
    private long _repeatBindingEpoch;
    private long _repeatImageSet;
    private long _repeatAcquisition;
    private MetalPipelineEntry? _repeatEntry;
    private MetalPipelineEntry? _repeatRequested;
    private IReadOnlyList<(string Name, object? Value)> _repeatState = [];
    private BufferBinding _repeatIndexBinding;

    /// <summary>Tests: runs at each check of the sealed draw, before anything is compared, as work between two items would.</summary>
    internal Action? DrawRepeatProbe { get; set; }

    long IRenderHost.DrawRepeatItem => DrawRepeatItem;

    // Items the command thread handed over that ended, plus relay commands the worker ran (as CurrentItemSequence, but
    // not gated on the replay switches); 0 without a command thread, whose host calls are not counted as items.
    private long DrawRepeatItem =>
        UsesCommandThread && _commandThread is not null ? 1 + _replayItemSequence + _relay.CommandsRun : 0;

    bool IRenderHost.ArmDrawRepeat(bool indexed)
    {
        _repeatArmed = _repeatSealed = false;
        var entry = _boundGraphicsPipeline;
        // The plain branch of IRenderHost.DrawIndexed, or that or the mesh branch of Draw and DrawIndirect, drawn once (no face passes, no
        // pass-profile repeats).
        if (DrawRepeatItem == 0 || _commandBuffer.IsNull || _renderEncoder.IsNull || !_renderingActive || entry is null ||
            !ReferenceEquals(_pendingGraphicsPipeline, entry) || entry.RectangleList || FacePassCount(entry) != 1 || _tinyPass ||
            (entry.Mesh is null ? RewritesDraw(entry) : indexed) || (indexed && _indexBuffer == 0))
        {
            return false;
        }

        _repeatEntry = entry;
        _repeatRequested = _requestedGraphicsPipeline;
        _repeatIndexed = indexed;
        _repeatIndexBinding = indexed ? new BufferBinding((ulong)_indexBuffer, _indexOffset) : default;
        if (VerifiesTemplates)
        {
            _repeatState = DescribeEncodedState();
        }

        _repeatArmed = true;
        return true;
    }

    // The next draw may be compared with this one's state.
    private bool VerifiesTemplates =>
        DrawRepeat.Mode == DrawRepeat.RepeatMode.Verify || DrawDelta.Mode == DrawDelta.DeltaMode.Verify ||
        (!_repeatIndexed && DrawDelta.VerifiesNonIndexed);

    void IRenderHost.SealDrawRepeat() => SealDrawRepeat();

    private void SealDrawRepeat()
    {
        _repeatSealed = false;
        if (!_repeatArmed)
        {
            return;
        }

        _repeatItem = DrawRepeatItem;
        _repeatSerial = _submissionSerial;
        _repeatCommandBuffer = _commandBuffer;
        _repeatEncoder = _renderEncoder;
        _repeatPassSerial = _renderPassSerial;
        _repeatBindingEpoch = _imageCache.Epochs.Binding;
        _repeatImageSet = _imageCache.ImageSetVersion;
        _repeatAcquisition = _acquisitionSequence;
        _repeatSealed = true;
    }

    DrawRepeat.Refusal IRenderHost.CheckDrawRepeat()
    {
        DrawRepeatProbe?.Invoke();
        var refusal = DrawRepeatStands();
        if (refusal != DrawRepeat.Refusal.Count)
        {
            _repeatArmed = _repeatSealed = false;
        }

        return refusal;
    }

    private DrawRepeat.Refusal DrawRepeatStands()
    {
        if (!_repeatArmed || !_repeatSealed)
        {
            return DrawRepeat.Refusal.HostOff;
        }

        // The item right after the sealed one (the check runs before the item ends), with nothing another thread
        // posted run between them or waiting to run first (RunPendingOperations would run it at the draw).
        if (DrawRepeatItem != _repeatItem + 1)
        {
            return DrawRepeat.Refusal.HostSequence;
        }

        if (_relay.HasPendingCommands)
        {
            return DrawRepeat.Refusal.HostRelay;
        }

        if (_commandBuffer != _repeatCommandBuffer || _submissionSerial != _repeatSerial)
        {
            return DrawRepeat.Refusal.HostSerial;
        }

        if (_renderEncoder != _repeatEncoder || _renderPassSerial != _repeatPassSerial || !_renderingActive)
        {
            return DrawRepeat.Refusal.HostPass;
        }

        if (_imageCache.Epochs.Binding != _repeatBindingEpoch || _imageCache.ImageSetVersion != _repeatImageSet ||
            _imageCache.HasDeferredRefreshes)
        {
            return DrawRepeat.Refusal.HostImages;
        }

        // The record's binding reset left the pending pipeline empty; the encoder still has the sealed one.
        if (!ReferenceEquals(_boundGraphicsPipeline, _repeatEntry) ||
            (_pendingGraphicsPipeline is { } pending && !ReferenceEquals(pending, _repeatEntry)))
        {
            return DrawRepeat.Refusal.HostPipeline;
        }

        if (_acquisitionSequence != _repeatAcquisition)
        {
            return DrawRepeat.Refusal.HostBindings;
        }

        if (Volatile.Read(ref _imageCache.PendingCompletionStores) != 0)
        {
            return DrawRepeat.Refusal.HostOwedStores;
        }

        return DrawRepeat.Refusal.Count;
    }

    // The plain branch of IRenderHost.DrawIndexed without ApplyGraphicsState: the encoder has the sealed draw's state.
    void IRenderHost.RepeatDrawIndexed(BufferBinding index, GpuIndexType type, uint indexCount, uint instanceCount,
        uint firstIndex, int vertexOffset, uint firstInstance)
    {
        EncodeSealedDraw(index, type, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance, rebound: false);
        SealDrawRepeat();
    }

    // rebound: a delta (MetalRenderHost.DrawDelta.cs), whose bindings go to the encoder first.
    private void EncodeSealedDraw(BufferBinding index, GpuIndexType type, uint indexCount, uint instanceCount,
        uint firstIndex, int vertexOffset, uint firstInstance, bool rebound)
    {
        if (!_repeatArmed || !_repeatSealed || !_repeatIndexed || index.Handle == 0)
        {
            throw Fatal("A draw repeat has no sealed draw or no index buffer.");
        }

        using var overlapOp = SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Op(dispatch: false);
        _overlapProbe?.NoteDraw();
        _drawsInBuffer++;
        var started = DrawTimingStart();
        var entry = _repeatEntry!;
        if (rebound)
        {
            ApplyDeltaBindings(entry);
        }

        OcclusionAuditPrepareDraw();
        var indexType = MetalV2Formats.IndexType(type);
        _renderEncoder.DrawIndexed(
            entry.PrimitiveType,
            indexCount,
            indexType,
            (nint)index.Handle,
            (nuint)(index.Offset + (firstIndex * (indexType == Mtl.IndexTypeUInt32 ? 4UL : 2UL))),
            Math.Max(instanceCount, 1),
            vertexOffset,
            firstInstance);
        CountDraw(started);
        ProfileWork(entry, "draw-indexed", WorkShape.Indices(indexCount, instanceCount));
        _repeatIndexBinding = index;
    }

    // The plain and the mesh branch of Draw without ApplyGraphicsState.
    void IRenderHost.DrawSealedNonIndexed(uint vertexCount, uint instanceCount, uint firstVertex, uint firstInstance, bool rebound)
    {
        if (!_repeatArmed || !_repeatSealed || _repeatIndexed)
        {
            throw Fatal("A draw repeat has no sealed draw without an index buffer.");
        }

        using (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Op(dispatch: false))
        {
            _overlapProbe?.NoteDraw();
            _drawsInBuffer++;
            var started = DrawTimingStart();
            var entry = _repeatEntry!;
            if (rebound)
            {
                ApplyDeltaBindings(entry);
            }

            OcclusionAuditPrepareDraw();
            if (entry.Mesh is { } mesh)
            {
                DrawMesh(mesh, vertexCount, instanceCount, indexed: false, firstIndexOrVertex: firstVertex, baseVertex: 0,
                    firstInstance: firstInstance);
            }
            else
            {
                _renderEncoder.DrawInstanced(entry.PrimitiveType, firstVertex, vertexCount, Math.Max(instanceCount, 1), firstInstance);
            }

            CountDraw(started);
            ProfileWork(entry, entry.Mesh is null ? "draw" : "draw-mesh", WorkShape.Vertices(vertexCount, instanceCount));
        }

        if (!rebound)
        {
            SealDrawRepeat();
        }
        else if (VerifiesTemplates)
        {
            _repeatState = DescribeEncodedState();
        }
    }

    // A launch is written in the pass, or the pass would have to end for it (BeginRendering).
    bool IRenderHost.DrawsDeltasIndirect => LaunchesInPass;

    // DrawIndirect whole: the guard and the launch may put a pipeline of their own on the encoder, after which ApplyGraphicsState
    // sends the sealed draw's again; what else it compares is what the encoder has.
    void IRenderHost.DrawDeltaIndirect(BufferBinding arguments)
    {
        if (!_repeatArmed || !_repeatSealed || _repeatIndexed)
        {
            throw Fatal("A draw delta has no sealed draw without an index buffer.");
        }

        _requestedGraphicsPipeline = _repeatRequested;
        _pendingGraphicsPipeline = _repeatEntry;
        ((IRenderHost)this).DrawIndirect(arguments);
        if (VerifiesTemplates)
        {
            _repeatState = DescribeEncodedState();
        }
    }

    BufferBinding IRenderHost.BoundIndexBuffer => _repeatIndexBinding;

    bool IRenderHost.SameBufferBytes(BufferBinding left, BufferBinding right, ulong size)
    {
        if (left == right)
        {
            return true;
        }

        var first = _guestMemory.RingSpan(new MetalGuestRange((nint)left.Handle, left.Offset, size, 0));
        var second = _guestMemory.RingSpan(new MetalGuestRange((nint)right.Handle, right.Offset, size, 0));
        return !first.IsEmpty && !second.IsEmpty && first.SequenceEqual(second);
    }

    IReadOnlyList<(string Name, object? Value)> IRenderHost.DescribeDrawRepeatState() => _repeatState;

    // What the armed draw was encoded with besides its index buffer and arguments: the pending state ApplyGraphicsState
    // sent and what the encoder holds after it (SHARPEMU_DRAW_REPEAT=verify).
    private List<(string Name, object? Value)> DescribeEncodedState()
    {
        var state = new List<(string Name, object? Value)>
        {
            (DrawRepeat.PlacePrefix + "command_buffer", _commandBuffer),
            (DrawRepeat.SubmissionEntry, _submissionSerial),
            (DrawRepeat.PlacePrefix + "encoder", _renderEncoder),
            (DrawRepeat.PlacePrefix + "pass", _renderPassSerial),
            ("rendering", _renderingActive),
            ("pipeline", _requestedGraphicsPipeline?.Id),
            ("pipeline_applied", ReferenceEquals(_boundGraphicsPipeline, _pendingGraphicsPipeline)),
            // A draw joined to an open pass draws with its pipeline's variant for that pass; a commit in the full path leaves
            // the draw a pass of its own, and its own pipeline.
            (DrawRepeat.PlacePrefix + "bound_pipeline", _boundGraphicsPipeline?.Id),
            // Which of the pipeline's equal states is on the encoder is timing: the variant made for the draw's buffer words
            // replaces the generic one once its background compile is done (GraphicsStateOf).
            (DrawRepeat.PlacePrefix + "render_state",
                _boundGraphicsPipeline?.BufferWordVariants is null ? _boundRenderState : "a state of the pipeline"),
            ("depth_stencil", _boundDepthStencilState),
            ("dynamic", _dynamicState),
            ("viewport", _boundViewport),
            ("scissor", _boundScissor),
            ("stencil", (_boundStencilFront, _boundStencilBack)),
            ("blend", (_boundBlendRed, _boundBlendGreen, _boundBlendBlue, _boundBlendAlpha)),
            ("sample_locations", _boundSampleLocations),
            ("index_type", _indexType),
            ("buffer_word_stages", (_bufferWordVertexStage?.Program.Hash, _bufferWordPixelStage?.Program.Hash)),
            ("vertex_buffers", _vertexBufferCount),
            ("prepared_stages", _preparedStageMask),
            (PushEntry, DescribePush()),
        };
        for (var index = 0; index < _vertexBufferCount; index++)
        {
            state.Add(($"vertex[{index}]", (_vertexBuffers[index], _vertexOffsets[index])));
        }

        DescribeArguments(state, StageVertex, _bufferWordVertexStage);
        DescribeArguments(state, StageFragment, _bufferWordPixelStage);
        return state;
    }

    // A stage's argument buffer field by field: the ring range it sits in is timing. A pointer to words uploaded for the
    // stage (its flattened table, shader data, call records) is compared by those words, and one to a staged copy of guest
    // memory by the copy's bytes: every full path stages its own.
    private void DescribeArguments(List<(string Name, object? Value)> state, int stageIndex, MetalStageBindings? stage)
    {
        state.Add(($"arguments[{stageIndex}]", _stageArgumentValid[stageIndex]));
        if (!_stageArgumentValid[stageIndex] || stage?.Program.Bindings is not { } layout)
        {
            return;
        }

        var plan = ArgumentPlanOf(layout);
        var bytes = _guestMemory.RingSpan(new MetalGuestRange(
            _stageArgumentBuffers[stageIndex], _stageArgumentOffsets[stageIndex], Math.Max(plan.Layout.ByteSize, 16u), 0));
        foreach (var field in plan.Fields)
        {
            ReadOnlySpan<byte> value = (field.FieldKind, field.Kind) switch
            {
                (MslArgumentFieldKind.Pointer, DescriptorBindingKind.FlattenedResourceTable) =>
                    System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(stage.StageResources.Resources.FlattenedResourceTable),
                (MslArgumentFieldKind.Pointer, DescriptorBindingKind.ShaderData) =>
                    System.Runtime.InteropServices.MemoryMarshal.AsBytes(stage.ShaderData.AsSpan(0, (int)layout.ShaderDataDwordCount)),
                (MslArgumentFieldKind.Pointer, DescriptorBindingKind.CallRecords) =>
                    System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(stage.CallRecordWords),
                _ => bytes.Slice((int)field.ByteOffset, (int)field.ByteSize),
            };
            state.Add((ArgumentEntryName(stageIndex, field),
                field.FieldKind == MslArgumentFieldKind.BufferPointers
                    ? DescribePointers(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ulong>(value), stage.BufferLengths) : Convert.ToHexString(value)));
        }
    }

    private static string ArgumentEntryName(int stageIndex, MslArgumentField field) =>
        $"arguments[{stageIndex}].{field.Name}({field.FieldKind},{field.Kind})";

    private string DescribePointers(ReadOnlySpan<ulong> addresses, ReadOnlySpan<uint> lengths)
    {
        var text = new System.Text.StringBuilder();
        for (var index = 0; index < addresses.Length; index++)
        {
            var length = index < lengths.Length ? lengths[index] : 0;
            var staged = length == 0 || addresses[index] == 0 ? default : _guestMemory.RingSpanAt(addresses[index], length);
            text.Append(index == 0 ? "" : " ").Append(staged.IsEmpty
                ? addresses[index].ToString("X", System.Globalization.CultureInfo.InvariantCulture)
                : $"staged:{length:X}:{Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(staged), 0, 8)}");
        }

        return text.ToString();
    }

    private const string PushEntry = "push";

    private string DescribePush() =>
        _hasPushData
            ? Convert.ToHexString(_guestMemory.RingSpan(new MetalGuestRange(_pushBuffer, _pushOffset, PushData.ByteSize, 0)))
            : "none";
}
