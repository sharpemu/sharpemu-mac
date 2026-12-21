// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Draw repeat on the Metal host (DrawRepeat, RenderRecorder.Repeat.cs). A direct indexed draw recorded through the
/// plain drawIndexedPrimitives branch arms: the host keeps the bindings the draw was encoded with, which the record's
/// binding reset clears after it (pending pipeline, vertex buffers, buffer-word stages). Once its item has ended the
/// engine seals it: what those bindings stand on (item count, command buffer, encoder, pass, image cache epochs,
/// acquisitions). The next draw may be one more drawIndexedPrimitives with these bindings put back and another index
/// range only while all of it stands: no other item and no relay command ran on the worker since, the same command
/// buffer, encoder and pass, the binding epoch and image set unchanged with no refresh waiting, no completion stores
/// owed, the same pipeline on the encoder, and no acquisition or binding reset since the seal.
/// </summary>
internal sealed partial class MetalRenderHost
{
    private bool _repeatArmed;
    private bool _repeatSealed;
    private long _repeatItem;
    private ulong _repeatSerial;
    private nint _repeatCommandBuffer;
    private nint _repeatEncoder;
    private long _repeatPassSerial;
    private long _repeatBindingEpoch;
    private long _repeatImageSet;
    private long _repeatAcquisition;
    private MetalPipelineEntry? _repeatEntry;
    private readonly nint[] _repeatVertexBuffers = new nint[MaxVertexBufferSlots];
    private readonly ulong[] _repeatVertexOffsets = new ulong[MaxVertexBufferSlots];
    private int _repeatVertexBufferCount;
    private MetalStageBindings? _repeatBufferWordVertex;
    private MetalStageBindings? _repeatBufferWordPixel;
    private IReadOnlyList<(string Name, object? Value)> _repeatState = [];
    private BufferBinding _repeatIndexBinding;

    /// <summary>Tests: runs at each check of the sealed draw, before anything is compared, as work between two items would.</summary>
    internal Action? DrawRepeatProbe { get; set; }

    long IRenderHost.DrawRepeatItem => DrawRepeatItem;

    // Items the command thread handed over that ended, plus relay commands the worker ran (as CurrentItemSequence, but
    // not gated on the replay switches); 0 without a command thread, whose host calls are not counted as items.
    private long DrawRepeatItem =>
        UsesCommandThread && _commandThread is not null ? 1 + _replayItemSequence + _relay.CommandsRun : 0;

    bool IRenderHost.ArmDrawRepeat()
    {
        _repeatArmed = _repeatSealed = false;
        var entry = _boundGraphicsPipeline;
        // The plain branch of IRenderHost.DrawIndexed, drawn once (no face passes, no pass-profile repeats).
        if (DrawRepeatItem == 0 || _commandBuffer == 0 || _renderEncoder == 0 || !_renderingActive || entry is null ||
            !ReferenceEquals(_pendingGraphicsPipeline, entry) || entry.Mesh is not null || entry.RectangleStates is not null ||
            RewritesDraw(entry) || FacePassCount(entry) != 1 || _tinyPass || _indexBuffer == 0)
        {
            return false;
        }

        _repeatEntry = entry;
        _repeatIndexBinding = new BufferBinding((ulong)_indexBuffer, _indexOffset);
        _vertexBuffers.AsSpan(0, _vertexBufferCount).CopyTo(_repeatVertexBuffers);
        _vertexOffsets.AsSpan(0, _vertexBufferCount).CopyTo(_repeatVertexOffsets);
        _repeatVertexBufferCount = _vertexBufferCount;
        _repeatBufferWordVertex = _bufferWordVertexStage;
        _repeatBufferWordPixel = _bufferWordPixelStage;
        if (DrawRepeat.Mode == DrawRepeat.RepeatMode.Verify)
        {
            _repeatState = DescribeEncodedState();
        }

        _repeatArmed = true;
        return true;
    }

    void IRenderHost.SealDrawRepeat()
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

    // Puts back what the armed draw's binding reset cleared, as its full path bound it; the caller binds the index range.
    void IRenderHost.RestoreDrawRepeat()
    {
        if (!_repeatArmed || !_repeatSealed)
        {
            throw Fatal("A draw repeat restored bindings no draw armed.");
        }

        _pendingGraphicsPipeline = _repeatEntry;
        _repeatVertexBuffers.AsSpan(0, _repeatVertexBufferCount).CopyTo(_vertexBuffers);
        _repeatVertexOffsets.AsSpan(0, _repeatVertexBufferCount).CopyTo(_vertexOffsets);
        _vertexBufferCount = _repeatVertexBufferCount;
        NoteBufferWordStages(_repeatBufferWordVertex, _repeatBufferWordPixel);
    }

    BufferBinding IRenderHost.BoundIndexBuffer => _repeatIndexBinding;

    IReadOnlyList<(string Name, object? Value)> IRenderHost.DescribeDrawRepeatState() => _repeatState;

    // What the armed draw was encoded with besides its index buffer and arguments: the pending state ApplyGraphicsState
    // sent and what the encoder holds after it (SHARPEMU_DRAW_REPEAT=verify).
    private List<(string Name, object? Value)> DescribeEncodedState()
    {
        var state = new List<(string Name, object? Value)>
        {
            ("command_buffer", _commandBuffer),
            ("serial", _submissionSerial),
            ("encoder", _renderEncoder),
            ("pass", _renderPassSerial),
            ("rendering", _renderingActive),
            ("pending_pipeline", _pendingGraphicsPipeline?.Id),
            ("bound_pipeline", _boundGraphicsPipeline?.Id),
            ("render_state", _boundRenderState),
            ("depth_stencil", _boundDepthStencilState),
            ("dynamic", _dynamicState),
            ("viewport", _boundViewport),
            ("scissor", _boundScissor),
            ("stencil", (_boundStencilFront, _boundStencilBack)),
            ("blend", (_boundBlendRed, _boundBlendGreen, _boundBlendBlue, _boundBlendAlpha)),
            ("index_type", _indexType),
            ("buffer_word_stages", (_bufferWordVertexStage?.Program.Hash, _bufferWordPixelStage?.Program.Hash)),
            ("vertex_buffers", _vertexBufferCount),
            ("prepared_stages", _preparedStageMask),
            ("push", (_hasPushData, _pushBuffer, _pushOffset)),
        };
        for (var index = 0; index < _vertexBufferCount; index++)
        {
            state.Add(($"vertex[{index}]", (_vertexBuffers[index], _vertexOffsets[index])));
        }

        for (var index = 0; index < StageCount; index++)
        {
            state.Add(($"arguments[{index}]", (_stageArgumentValid[index], _stageArgumentBuffers[index], _stageArgumentOffsets[index])));
        }

        return state;
    }
}
