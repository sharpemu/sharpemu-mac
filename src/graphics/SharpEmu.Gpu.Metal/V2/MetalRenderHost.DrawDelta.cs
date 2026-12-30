// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Draw delta on the Metal host (DrawDelta, RenderRecorder.DrawDelta.cs): the sealed draw encoded again as a repeat is
/// (MetalRenderHost.Repeat.cs) after the replay (MetalRenderHost.Replay.cs) bound the stages that differ.
///
/// Of what BeginPreparation does, a delta keeps the renewal of textures over replaced windows, which has to come before anything
/// is bound (CheckDrawDelta), and the state a preparation starts from (OpenPreparation): the replay restores into it, and a
/// commit inside it is noted. The rest is left out:
/// <list type="bullet">
/// <item>The commits. The command and upload budgets are asked, and a draw that meets one takes the full path, which commits.
/// Both others only save latency: the coalesced flush waits for the end of a pass anyway, and CommitIfGpuDry (hand over the
/// open buffer when the GPU has nothing to run) is asked again by the next full draw or dispatch.</item>
/// <item>A new command buffer and room for an occlusion batch: the sealed draw's submission and pass are open, and no pass begins.</item>
/// <item>The movie pump: a stage that samples a movie's planes is never captured; the next full preparation pumps.</item>
/// <item>BeginRendering, which the full path calls for a replayed draw too. In the open pass it finds nothing to do (the same targets
/// continue it, and with an unchanged image set no clear or refresh waits) but for one thing: a fill the pass holds
/// (MetalRenderHost.DeferredFills.cs) lands first when the draw may read its bytes, compared by backing and not by guest address
/// alone. So a delta is refused while the pass holds any fill.</item>
/// <item>A new acquisition: no attachment is acquired, and the repeat's seal counts them.</item>
/// </list>
/// Stores a completion owes never get here (DrawRepeatStands). The ranges of a stage that reads through device addresses are
/// bound again by the replay (MetalRenderHost.PointerReplay.cs), and the windows they reach are named with the bindings.
/// </summary>
internal sealed partial class MetalRenderHost
{
    /// <summary>Tests: runs once a delta passed the host's check, as another thread may between it and the draw.</summary>
    internal Action? DrawDeltaProbe { get; set; }

    DrawDelta.Refusal IRenderHost.CheckDrawDelta()
    {
        if (_recordedCommands >= MaximumRecordedCommands || RecordingTransientBytes >= TransientCommitBytes)
        {
            return DrawDelta.Refusal.CommitDue;
        }

        if (_deferredFills.Count != 0)
        {
            return DrawDelta.Refusal.HeldFills;
        }

        RenewReplacedWindowViews();
        if (DrawRepeatStands() != DrawRepeat.Refusal.Count)
        {
            return DrawDelta.Refusal.HostMoved;
        }

        DrawDeltaProbe?.Invoke();
        return DrawDelta.Refusal.Count;
    }

    IResourcePreparation IRenderHost.BeginDrawDelta()
    {
        if (_preparation is not null)
        {
            throw Fatal("A Metal resource preparation is already open.");
        }

        OpenPreparation();
        return _preparation!;
    }

    void IRenderHost.DrawDeltaIndexed(BufferBinding index, GpuIndexType type, uint indexCount, uint instanceCount,
        uint firstIndex, int vertexOffset, uint firstInstance)
    {
        EncodeSealedDraw(index, type, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance, rebound: true);
        if (VerifiesTemplates)
        {
            _repeatState = DescribeEncodedState();
        }
    }

    // The part of ApplyGraphicsState a delta can change: the stages' buffers, and the pipeline's state when the words of
    // the draw's buffers choose another variant. The vertex buffers are the ranges the encoder has (ReplayDraw confirmed each).
    private void ApplyDeltaBindings(MetalPipelineEntry entry)
    {
        _requestedGraphicsPipeline = _repeatRequested;
        _pendingGraphicsPipeline = entry;
        var renderState = GraphicsStateOf(entry);
        if (entry.BufferWordVariants is not null && _boundRenderState != renderState)
        {
            _renderEncoder.SetRenderPipelineState(renderState);
            _boundRenderState = renderState;
        }

        ApplyStageBindings(graphics: true);
    }

    IReadOnlyList<(string Name, object? Value)> IRenderHost.DescribeDrawDeltaState(in ShaderStageResources vertex, in ShaderStageResources pixel,
        bool pixelActive, bool vertexTable, bool pixelTable)
    {
        var state = new List<(string Name, object? Value)>(_repeatState);
        SetEntry(state, PushEntry, DescribeDeltaPush(in vertex, in pixel, pixelActive));
        if (vertexTable)
        {
            DescribeReboundArguments(state, StageVertex, in vertex);
        }

        if (pixelTable)
        {
            DescribeReboundArguments(state, StageFragment, in pixel);
        }

        ForeseePointerTable(state, StageVertex, in vertex);
        if (pixelActive)
        {
            ForeseePointerTable(state, StageFragment, in pixel);
        }

        return state;
    }

    private static void SetEntry(List<(string Name, object? Value)> state, string name, object? value)
    {
        for (var index = 0; index < state.Count; index++)
        {
            if (state[index].Name == name)
            {
                state[index] = (name, value);
                return;
            }
        }

        // The sealed draw had no such entry: the full path has one more, which StateDifferences reports.
    }

    // The push block of these stages alone, from nothing the replay kept.
    private string DescribeDeltaPush(in ShaderStageResources vertex, in ShaderStageResources pixel, bool pixelActive)
    {
        var block = new uint[PushData.DwordCount];
        var any = AddStagePush(block, in vertex);
        any |= pixelActive && AddStagePush(block, in pixel);
        return any ? Convert.ToHexString(System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(block)) : "none";
    }

    private bool AddStagePush(uint[] block, in ShaderStageResources stage)
    {
        if (stage.Program is not { Bindings: { UsesPushData: true } layout } program)
        {
            return false;
        }

        var words = new uint[layout.ShaderDataDwordCount];
        WriteStageWords(words, program, layout, in stage);
        words.CopyTo(block.AsSpan((int)layout.PushDataStartDword));
        return true;
    }

    // The entries of a stage bound again: its table is its own, its buffers' addresses and sizes are foreseen when the
    // read-binding memo has them all, and everything else (textures, samplers) stays the sealed draw's.
    private void DescribeReboundArguments(List<(string Name, object? Value)> state, int stageIndex, in ShaderStageResources stage)
    {
        var buffers = ForeseeBuffers(in stage);
        var stamp = _guestMemory.InPlaceStamp;
        object Foreseen(string value) => new DrawRepeat.Foreseen(value, () => _guestMemory.InPlaceStamp == stamp);
        foreach (var field in ArgumentPlanOf(stage.Program!.Bindings!).Fields)
        {
            var bound = buffers is { } known ? Math.Min(known.Addresses.Length, (int)Math.Min(field.Count, int.MaxValue)) : 0;
            object? value = (field.FieldKind, field.Kind) switch
            {
                (MslArgumentFieldKind.Pointer, DescriptorBindingKind.FlattenedResourceTable) =>
                    Convert.ToHexString(System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(stage.Resources.FlattenedResourceTable)),
                (MslArgumentFieldKind.BufferPointers, _) => buffers is { } foreseen
                    ? Foreseen(DescribePointers(Field(foreseen.Addresses, bound, (int)field.ByteSize / sizeof(ulong)), foreseen.Lengths))
                    : DrawRepeat.Rebound,
                (MslArgumentFieldKind.BufferByteCounts, _) => buffers is { } foreseen
                    ? Foreseen(Convert.ToHexString(System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(
                        Field(foreseen.Lengths, bound, (int)field.ByteSize / sizeof(uint)))))
                    : DrawRepeat.Rebound,
                _ => null,
            };
            if (value is not null)
            {
                SetEntry(state, ArgumentEntryName(stageIndex, field), value);
            }
        }
    }

    // A field of an argument buffer: the bound buffers' values, then zeros.
    private static T[] Field<T>(T[] values, int bound, int length)
    {
        var field = new T[length];
        values.AsSpan(0, Math.Min(bound, length)).CopyTo(field);
        return field;
    }

    // What the stage's read-only buffers bind to, by the memo a bind asks first; null when it lacks one, or one is written.
    private (ulong[] Addresses, uint[] Lengths)? ForeseeBuffers(in ShaderStageResources stage)
    {
        var info = stage.Program!.Resources!.Info;
        var descriptors = stage.Resources.Buffers;
        var addresses = new ulong[info.Buffers.Count];
        var lengths = new uint[addresses.Length];
        for (var index = 0; index < addresses.Length; index++)
        {
            var descriptor = BufferDescriptorWords.From(descriptors[index]);
            if (descriptor.Footprint() is not { } requested || info.Buffers[index].Written)
            {
                return null;
            }

            if (descriptor.Address == 0 || requested == 0)
            {
                continue;
            }

            if (!TryReadBindingMemo(descriptor.Address, requested, computeStage: false, out var range))
            {
                return null;
            }

            addresses[index] = range.GpuAddress;
            lengths[index] = BoundBufferBytes(requested, range);
        }

        return (addresses, lengths);
    }
}
