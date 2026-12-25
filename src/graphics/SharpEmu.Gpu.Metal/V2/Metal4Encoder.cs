// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The Metal 4 side of <see cref="MetalEncoder"/>. What an encoder binds goes into argument tables as addresses and
/// resource IDs, what it names is kept resident by the recording, and it orders itself: nothing in it starts before
/// everything the queue was given earlier has finished, which the classic API sees to per resource (or, for the untracked
/// guest windows, through fences).
/// </summary>
/// <remarks>One object per recording, used again by each encoder of it: a command buffer has one encoder open at a time.</remarks>
internal sealed unsafe class Metal4Encoder(Metal4Recording recording)
{
    private const nuint ComputeStages = Metal4Native.StageDispatch | Metal4Native.StageBlit;

    private nint _encoder;
    private nint _commands;
    private bool _render;
    private bool _serial;
    private bool _unordered;
    private int _tables;
    private MetalTimestamps _times;

    /// <summary>The Objective-C object, or zero with no encoder open.</summary>
    public nint Handle => _encoder;

    /// <summary>Takes over an encoder just opened on a native command buffer.</summary>
    public void Begin(nint commands, nint encoder, bool render, bool serial, MetalTimestamps times)
    {
        if (encoder == 0 || _encoder != 0)
        {
            throw GpuFatal.Fatal(encoder == 0
                ? "A Metal 4 encoder could not be opened."
                : "A Metal 4 encoder was opened while another of the same command buffer was.");
        }

        MetalNative.SendVoid(encoder, Sel.Retain);
        _encoder = encoder;
        _commands = commands;
        _render = render;
        _serial = serial;
        _unordered = false;
        _tables = 0;
        Metal4Native.SendBarrier(
            encoder, Sel.QueueBarrier, Metal4Native.StageAll, Metal4Native.StageAll, Metal4Native.VisibilityDevice);
        _times = times;
        if (!times.IsNone)
        {
            WriteTimes(0);
        }
    }

    public void EndEncoding()
    {
        if (!_times.IsNone && _render)
        {
            WriteTimes(1);
        }

        MetalNative.SendVoid(_encoder, Sel.EndEncoding);
        MetalNative.SendVoid(_encoder, Sel.Release);
        _encoder = 0;
        if (!_times.IsNone && !_render)
        {
            // One written inside the encoder waits for its dispatches, but not for its copies.
            Metal4Native.SendWriteTimestamp(_commands, Sel.WriteCommandsTimestamp, _times.Buffer, (nuint)(_times.First + 1));
        }
    }

    private void WriteTimes(int edge)
    {
        const nint Relaxed = 0;
        if (_render)
        {
            Metal4Native.SendWriteTimestamp(
                _encoder, Sel.WriteStageTimestamp, Relaxed, Mtl.RenderStageVertex, _times.Buffer, (nuint)(_times.First + edge));
            Metal4Native.SendWriteTimestamp(
                _encoder, Sel.WriteStageTimestamp, Relaxed, Mtl.RenderStageFragment, _times.Buffer,
                (nuint)(_times.First + 2 + edge));
            return;
        }

        Metal4Native.SendWriteTimestamp(_encoder, Sel.WriteTimestamp, Relaxed, _times.Buffer, (nuint)(_times.First + edge));
    }

    /// <summary>Ends the encoder of a command buffer that will not be committed, if one is open.</summary>
    public void Abandon()
    {
        if (_encoder != 0)
        {
            EndEncoding();
        }
    }

    // Bindings.

    private nint Table(MetalStage stage)
    {
        var table = recording.Table(stage);
        if ((_tables & (1 << (int)stage)) == 0)
        {
            _tables |= 1 << (int)stage;
            if (stage == MetalStage.Compute)
            {
                MetalNative.SendVoid(_encoder, Sel.SetComputeTable, table);
            }
            else
            {
                Metal4Native.SendSetTable(_encoder, Sel.SetRenderTable, table, stage switch
                {
                    MetalStage.Vertex => Mtl.RenderStageVertex,
                    MetalStage.Fragment => Mtl.RenderStageFragment,
                    MetalStage.Object => Mtl.RenderStageObject,
                    _ => Mtl.RenderStageMesh,
                });
            }
        }

        return table;
    }

    public void SetBuffer(MetalStage stage, nint buffer, nuint offset, nuint index) =>
        Metal4Native.SendSetValue(Table(stage), Sel.SetAddress, recording.BufferAddress(buffer, offset), index);

    public void SetBytes(MetalStage stage, nint bytes, nuint length, nuint index) =>
        Metal4Native.SendSetValue(Table(stage), Sel.SetAddress, recording.Constants(bytes, length), index);

    public void SetTexture(MetalStage stage, nint texture, nuint index) =>
        Metal4Native.SendSetValue(Table(stage), Sel.SetTexture, recording.ResourceId(texture, Metal4ResourceKind.Texture), index);

    public void SetSamplerState(MetalStage stage, nint sampler, nuint index) =>
        Metal4Native.SendSetValue(Table(stage), Sel.SetSampler, recording.ResourceId(sampler, Metal4ResourceKind.Sampler), index);

    /// <summary>Keeps a state object alive that the encoder was just given.</summary>
    public void NameState(nint state)
    {
        if (state != 0)
        {
            recording.Name(state, Metal4ResourceKind.State);
        }
    }

    public void NameResource(nint resource)
    {
        if (resource != 0)
        {
            recording.Name(resource, Metal4ResourceKind.Resident);
        }
    }

    public void NameResources(nint* resources, nuint count)
    {
        for (nuint index = 0; index < count; index++)
        {
            NameResource(resources[index]);
        }
    }

    // Draws.

    public void DrawIndirect(nuint primitive, nint arguments, nuint argumentsOffset) =>
        Metal4Native.SendDrawIndirect(_encoder, Sel.DrawIndirect, primitive, recording.BufferAddress(arguments, argumentsOffset));

    public void DrawIndexed(
        nuint primitive, nuint count, nuint indexType, nint indices, nuint indicesOffset, nuint instances, nint baseVertex,
        nuint baseInstance)
    {
        var address = recording.BufferAddress(indices, indicesOffset, out var length);
        Metal4Native.SendDrawIndexed(
            _encoder, Sel.DrawIndexed, primitive, count, indexType, address, length, instances, baseVertex, baseInstance);
    }

    public void DrawIndexedIndirect(
        nuint primitive, nuint indexType, nint indices, nuint indicesOffset, nint arguments, nuint argumentsOffset)
    {
        var address = recording.BufferAddress(indices, indicesOffset, out var length);
        Metal4Native.SendDrawIndexedIndirect(
            _encoder, Sel.DrawIndexedIndirect, primitive, indexType, address, length,
            recording.BufferAddress(arguments, argumentsOffset));
    }

    public void DrawMeshIndirect(nint arguments, nuint argumentsOffset, MtlSize objectThreads, MtlSize meshThreads) =>
        Metal4Native.SendDrawMeshIndirect(
            _encoder, Sel.DrawMeshIndirect, recording.BufferAddress(arguments, argumentsOffset), objectThreads, meshThreads);

    // Dispatches and copies.

    /// <summary>
    /// Before each dispatch and copy: in a serial encoder it waits for the ones before it, which Metal 4 would run beside it.
    /// </summary>
    public void BeforeWork()
    {
        if (_serial && _unordered)
        {
            Barrier(ComputeStages, ComputeStages);
        }

        _unordered = true;
    }

    public void DispatchIndirect(nint arguments, nuint argumentsOffset, MtlSize threads)
    {
        BeforeWork();
        Metal4Native.SendDispatchIndirect(
            _encoder, Sel.DispatchIndirect, recording.BufferAddress(arguments, argumentsOffset), threads);
    }

    /// <summary>
    /// Before a copy: <see cref="BeforeWork"/>, and both ends named, as what they are: a buffer can be a whole guest window,
    /// which only <see cref="Metal4ResourceKind.Buffer"/> tells the queue's set.
    /// </summary>
    public void BeforeCopy(nint source, Metal4ResourceKind from, nint destination, Metal4ResourceKind to)
    {
        recording.Name(source, from);
        recording.Name(destination, to);
        BeforeWork();
    }

    public void BeforeFill(nint buffer)
    {
        recording.Name(buffer, Metal4ResourceKind.Buffer);
        BeforeWork();
    }

    // Order.

    private void Barrier(nuint after, nuint before)
    {
        Metal4Native.SendBarrier(_encoder, Sel.EncoderBarrier, after, before, Metal4Native.VisibilityDevice);
        _unordered = false;
    }

    /// <summary>Orders everything in the encoder so far before everything after it. Only a compute encoder can.</summary>
    public void MemoryBarrier()
    {
        if (_render)
        {
            throw GpuFatal.Fatal("A Metal 4 render encoder was given a barrier without stages.");
        }

        if (_unordered)
        {
            Barrier(ComputeStages, ComputeStages);
        }
    }

    /// <summary>For what encodes into the command buffer by itself and waits on a fence: a MetalFX scaler.</summary>
    public void UpdateFence(nint fence)
    {
        recording.Name(fence, Metal4ResourceKind.State);
        Metal4Native.SendFence(_encoder, Sel.UpdateFence, fence, ComputeStages);
    }

    public void MemoryBarrier(nuint afterStages, nuint beforeStages) => Barrier(afterStages, beforeStages);

    /// <summary>An operation the Metal 4 encoders do not have. Its callers use a classic part of the command buffer.</summary>
    public static Exception HasNo(string operation) =>
        GpuFatal.Fatal($"A Metal 4 encoder was asked for {operation}, which only the classic encoders have.");

    private static class Sel
    {
        public static readonly nint Retain = MetalNative.Selector("retain");
        public static readonly nint Release = MetalNative.Selector("release");
        public static readonly nint EndEncoding = MetalNative.Selector("endEncoding");
        public static readonly nint UpdateFence = MetalNative.Selector("updateFence:afterEncoderStages:");
        public static readonly nint WriteTimestamp = MetalNative.Selector("writeTimestampWithGranularity:intoHeap:atIndex:");
        public static readonly nint WriteCommandsTimestamp = MetalNative.Selector("writeTimestampIntoHeap:atIndex:");
        public static readonly nint WriteStageTimestamp =
            MetalNative.Selector("writeTimestampWithGranularity:afterStage:intoHeap:atIndex:");
        public static readonly nint QueueBarrier =
            MetalNative.Selector("barrierAfterQueueStages:beforeStages:visibilityOptions:");
        public static readonly nint EncoderBarrier =
            MetalNative.Selector("barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:");
        public static readonly nint SetComputeTable = MetalNative.Selector("setArgumentTable:");
        public static readonly nint SetRenderTable = MetalNative.Selector("setArgumentTable:atStages:");
        public static readonly nint SetAddress = MetalNative.Selector("setAddress:atIndex:");
        public static readonly nint SetTexture = MetalNative.Selector("setTexture:atIndex:");
        public static readonly nint SetSampler = MetalNative.Selector("setSamplerState:atIndex:");
        public static readonly nint DrawIndirect = MetalNative.Selector("drawPrimitives:indirectBuffer:");
        public static readonly nint DrawIndexed = MetalNative.Selector(
            "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferLength:instanceCount:baseVertex:baseInstance:");
        public static readonly nint DrawIndexedIndirect =
            MetalNative.Selector("drawIndexedPrimitives:indexType:indexBuffer:indexBufferLength:indirectBuffer:");
        public static readonly nint DrawMeshIndirect = MetalNative.Selector(
            "drawMeshThreadgroupsWithIndirectBuffer:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:");
        public static readonly nint DispatchIndirect =
            MetalNative.Selector("dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:");
    }
}
