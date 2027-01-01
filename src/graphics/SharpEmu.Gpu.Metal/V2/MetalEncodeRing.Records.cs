// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The records of a <see cref="MetalEncodeRing"/>: a header (the operation, a slot, a stage, the record's bytes), the
/// arguments, and for some a run of data behind them. An operation is the method of the same name of
/// <see cref="MetalEncoder"/> or <see cref="MetalCommandBuffer"/>.
/// </summary>
internal enum MetalRingOp : byte
{
    // The ring's own.
    Skip,
    Buffer,
    Drop,
    Release,
    Program,
    ChangeResidencySet,
    AddToResidencySet,

    // Command buffers.
    BlitEncoder,
    ComputeEncoder,
    ComputeEncoderWithDispatchType,
    RenderEncoder,
    ClassicRenderEncoder,
    UpdateTextureMappings,
    SignalEvent,
    WaitForEvent,
    UseResidencySet,
    SignalCompletion,
    CommandBufferLabel,
    Commit,

    // Encoders.
    SetBuffer,
    SetBytes,
    SetTexture,
    SetSamplerState,
    SetComputePipelineState,
    SetRenderPipelineState,
    SetDepthStencilState,
    SetViewport,
    SetViewports,
    SetScissorRect,
    SetScissorRects,
    SetCullMode,
    SetFrontFacingWinding,
    SetDepthClipMode,
    SetTriangleFillMode,
    SetDepthBias,
    SetDepthTestBounds,
    SetBlendColor,
    SetStencilReference,
    SetStencilReferences,
    SetVisibilityResultMode,
    SetColorStoreAction,
    SetDepthStoreAction,
    SetStencilStoreAction,
    SetTessellationFactorBuffer,
    Draw,
    DrawInstanced,
    DrawInstancedFrom,
    DrawIndirect,
    DrawIndexed,
    DrawIndexedIndirect,
    DrawMesh,
    DrawMeshIndirect,
    DrawPatches,
    DispatchThreadgroups,
    DispatchThreads,
    DispatchTiles,
    DispatchIndirect,
    CopyBuffer,
    CopyBufferToTexture,
    CopyTextureToBufferWithOptions,
    CopyTextureToBuffer,
    CopyTextureRegion,
    CopyTexture,
    FillBuffer,
    UseResource,
    UseResourceInStages,
    UseResources,
    UseResourcesInStages,
    MemoryBarrier,
    MemoryBarrierBetweenStages,
    WaitForFence,
    WaitForFenceBeforeStages,
    UpdateFence,
    UpdateFenceAfterStages,
    UpdateScalerFence,
    SetLabel,
    InsertDebugSignpost,
    EndEncoding,
}

internal readonly record struct RingNone;

internal readonly record struct RingBuffer(nint Handle, nint Modern);

internal readonly record struct RingOpen(nint Argument, nint TimesBuffer, int TimesFirst, int Buffer)
{
    public MetalTimestamps Times => new(TimesBuffer, TimesFirst);
}

internal readonly record struct RingMappings(nint Texture, nint Heap, nint Count);

internal readonly record struct RingObject(nint Handle);

internal readonly record struct RingSetChange(nint Set, nint Selector);

internal readonly record struct RingSetAdd(nint Set, nint Selector, nint Count);

internal readonly record struct RingValue(nuint Value);

internal readonly record struct RingObjectValue(nint Handle, nuint Value);

internal readonly record struct RingValues(nuint First, nuint Second);

internal readonly record struct RingFloats(float First, float Second, float Third, float Fourth);

internal readonly record struct RingBinding(nint Buffer, nuint Offset, nuint Index);

internal readonly record struct RingDraw(nuint Primitive, nuint Start, nuint Count, nuint Instances, nuint BaseInstance);

internal readonly record struct RingDrawIndexed(
    nuint Primitive, nuint Count, nuint IndexType, nint Indices, nuint IndicesOffset, nuint Instances, nint BaseVertex, nuint BaseInstance);

internal readonly record struct RingDrawIndirect(
    nuint Primitive, nuint IndexType, nint Indices, nuint IndicesOffset, nint Arguments, nuint ArgumentsOffset);

internal readonly record struct RingGrid(MtlSize First, MtlSize Second, MtlSize Third);

internal readonly record struct RingGridIndirect(nint Arguments, nuint ArgumentsOffset, MtlSize First, MtlSize Second);

internal readonly record struct RingPatches(
    nuint ControlPoints, nuint Start, nuint Count, nint PatchIndices, nuint PatchIndicesOffset, nuint Instances, nuint BaseInstance);

internal readonly record struct RingCopyBuffer(nint Source, nuint SourceOffset, nint Destination, nuint DestinationOffset, nuint Size);

internal readonly record struct RingCopyImage(
    nint Buffer, nuint BufferOffset, nuint BytesPerRow, nuint BytesPerImage, MtlSize Size, nint Texture, nuint Slice, nuint Level,
    MtlOrigin Origin, nuint Options);

internal readonly record struct RingCopyTexture(
    nint Source, nuint SourceSlice, nuint SourceLevel, MtlOrigin SourceOrigin, MtlSize Size, nint Destination, nuint DestinationSlice,
    nuint DestinationLevel, MtlOrigin DestinationOrigin);

internal readonly record struct RingFill(nint Buffer, NsRange Range, byte Value);

internal readonly record struct RingUse(nint Resource, nuint Usage, nuint Stages);

internal readonly record struct RingUseResources(nuint Count, nuint Usage, nuint Stages);

internal readonly record struct RingBarrier(nuint Scope, nuint After, nuint Before);

internal sealed unsafe partial class MetalEncodeRing
{
    private static nint DataOf<T>(byte* arguments) where T : unmanaged => (nint)(arguments + Aligned(sizeof(T)));

    private static ref readonly T As<T>(byte* arguments) where T : unmanaged => ref Unsafe.AsRef<T>(arguments);

    private void PlayRecord(byte* arguments, ulong header)
    {
        var op = (MetalRingOp)(byte)header;
        var slot = (int)(byte)(header >> 8);
        (_playingOp, _playingSlot) = (op, slot);
        if (op < MetalRingOp.SetBuffer)
        {
            PlayOnBuffer(op, slot, arguments);
            return;
        }

        ref readonly var encoder = ref _encoders[slot];
        var stage = (MetalStage)(byte)(header >> 16);
        switch (op)
        {
            case MetalRingOp.SetBuffer:
            {
                ref readonly var a = ref As<RingBinding>(arguments);
                encoder.SetBuffer(stage, a.Buffer, a.Offset, a.Index);
                break;
            }

            case MetalRingOp.SetBytes:
            {
                ref readonly var a = ref As<RingValues>(arguments);
                encoder.SetBytes(stage, DataOf<RingValues>(arguments), a.First, a.Second);
                break;
            }

            case MetalRingOp.SetTexture:
            {
                ref readonly var a = ref As<RingObjectValue>(arguments);
                encoder.SetTexture(stage, a.Handle, a.Value);
                break;
            }

            case MetalRingOp.SetSamplerState:
            {
                ref readonly var a = ref As<RingObjectValue>(arguments);
                encoder.SetSamplerState(stage, a.Handle, a.Value);
                break;
            }

            case MetalRingOp.SetComputePipelineState:
                encoder.SetComputePipelineState(As<RingObject>(arguments).Handle);
                break;
            case MetalRingOp.SetRenderPipelineState:
                encoder.SetRenderPipelineState(As<RingObject>(arguments).Handle);
                break;
            case MetalRingOp.SetDepthStencilState:
                encoder.SetDepthStencilState(As<RingObject>(arguments).Handle);
                break;
            case MetalRingOp.SetViewport:
                encoder.SetViewport(As<MtlViewport>(arguments));
                break;
            case MetalRingOp.SetViewports:
                encoder.SetViewports(DataOf<RingValue>(arguments), As<RingValue>(arguments).Value);
                break;
            case MetalRingOp.SetScissorRect:
                encoder.SetScissorRect(As<MtlScissorRect>(arguments));
                break;
            case MetalRingOp.SetScissorRects:
                encoder.SetScissorRects(DataOf<RingValue>(arguments), As<RingValue>(arguments).Value);
                break;
            case MetalRingOp.SetCullMode:
                encoder.SetCullMode(As<RingValue>(arguments).Value);
                break;
            case MetalRingOp.SetFrontFacingWinding:
                encoder.SetFrontFacingWinding(As<RingValue>(arguments).Value);
                break;
            case MetalRingOp.SetDepthClipMode:
                encoder.SetDepthClipMode(As<RingValue>(arguments).Value);
                break;
            case MetalRingOp.SetTriangleFillMode:
                encoder.SetTriangleFillMode(As<RingValue>(arguments).Value);
                break;
            case MetalRingOp.SetDepthBias:
            {
                ref readonly var a = ref As<RingFloats>(arguments);
                encoder.SetDepthBias(a.First, a.Second, a.Third);
                break;
            }

            case MetalRingOp.SetDepthTestBounds:
            {
                ref readonly var a = ref As<RingFloats>(arguments);
                encoder.SetDepthTestBounds(a.First, a.Second);
                break;
            }

            case MetalRingOp.SetBlendColor:
            {
                ref readonly var a = ref As<RingFloats>(arguments);
                encoder.SetBlendColor(a.First, a.Second, a.Third, a.Fourth);
                break;
            }

            case MetalRingOp.SetStencilReference:
                encoder.SetStencilReference((uint)As<RingValue>(arguments).Value);
                break;
            case MetalRingOp.SetStencilReferences:
            {
                ref readonly var a = ref As<RingValues>(arguments);
                encoder.SetStencilReferences((uint)a.First, (uint)a.Second);
                break;
            }

            case MetalRingOp.SetVisibilityResultMode:
            {
                ref readonly var a = ref As<RingValues>(arguments);
                encoder.SetVisibilityResultMode(a.First, a.Second);
                break;
            }

            case MetalRingOp.SetColorStoreAction:
            {
                ref readonly var a = ref As<RingValues>(arguments);
                encoder.SetColorStoreAction(a.First, a.Second);
                break;
            }

            case MetalRingOp.SetDepthStoreAction:
                encoder.SetDepthStoreAction(As<RingValue>(arguments).Value);
                break;
            case MetalRingOp.SetStencilStoreAction:
                encoder.SetStencilStoreAction(As<RingValue>(arguments).Value);
                break;
            case MetalRingOp.SetTessellationFactorBuffer:
            {
                ref readonly var a = ref As<RingBinding>(arguments);
                encoder.SetTessellationFactorBuffer(a.Buffer, a.Offset, a.Index);
                break;
            }

            case MetalRingOp.Draw:
            {
                ref readonly var a = ref As<RingDraw>(arguments);
                encoder.Draw(a.Primitive, a.Start, a.Count);
                break;
            }

            case MetalRingOp.DrawInstanced:
            {
                ref readonly var a = ref As<RingDraw>(arguments);
                encoder.DrawInstanced(a.Primitive, a.Start, a.Count, a.Instances);
                break;
            }

            case MetalRingOp.DrawInstancedFrom:
            {
                ref readonly var a = ref As<RingDraw>(arguments);
                encoder.DrawInstanced(a.Primitive, a.Start, a.Count, a.Instances, a.BaseInstance);
                break;
            }

            case MetalRingOp.DrawIndirect:
            {
                ref readonly var a = ref As<RingBinding>(arguments);
                encoder.DrawIndirect(a.Index, a.Buffer, a.Offset);
                break;
            }

            case MetalRingOp.DrawIndexed:
            {
                ref readonly var a = ref As<RingDrawIndexed>(arguments);
                encoder.DrawIndexed(a.Primitive, a.Count, a.IndexType, a.Indices, a.IndicesOffset, a.Instances, a.BaseVertex, a.BaseInstance);
                break;
            }

            case MetalRingOp.DrawIndexedIndirect:
            {
                ref readonly var a = ref As<RingDrawIndirect>(arguments);
                encoder.DrawIndexedIndirect(a.Primitive, a.IndexType, a.Indices, a.IndicesOffset, a.Arguments, a.ArgumentsOffset);
                break;
            }

            case MetalRingOp.DrawMesh:
            {
                ref readonly var a = ref As<RingGrid>(arguments);
                encoder.DrawMesh(a.First, a.Second, a.Third);
                break;
            }

            case MetalRingOp.DrawMeshIndirect:
            {
                ref readonly var a = ref As<RingGridIndirect>(arguments);
                encoder.DrawMeshIndirect(a.Arguments, a.ArgumentsOffset, a.First, a.Second);
                break;
            }

            case MetalRingOp.DrawPatches:
            {
                ref readonly var a = ref As<RingPatches>(arguments);
                encoder.DrawPatches(a.ControlPoints, a.Start, a.Count, a.PatchIndices, a.PatchIndicesOffset, a.Instances, a.BaseInstance);
                break;
            }

            case MetalRingOp.DispatchThreadgroups:
            {
                ref readonly var a = ref As<RingGrid>(arguments);
                encoder.DispatchThreadgroups(a.First, a.Second);
                break;
            }

            case MetalRingOp.DispatchTiles:
                encoder.DispatchTiles();
                break;
            case MetalRingOp.DispatchThreads:
            {
                ref readonly var a = ref As<RingGrid>(arguments);
                encoder.DispatchThreads(a.First, a.Second);
                break;
            }

            case MetalRingOp.DispatchIndirect:
            {
                ref readonly var a = ref As<RingGridIndirect>(arguments);
                encoder.DispatchIndirect(a.Arguments, a.ArgumentsOffset, a.First);
                break;
            }

            case MetalRingOp.CopyBuffer:
            {
                ref readonly var a = ref As<RingCopyBuffer>(arguments);
                encoder.CopyBuffer(a.Source, a.SourceOffset, a.Destination, a.DestinationOffset, a.Size);
                break;
            }

            case MetalRingOp.CopyBufferToTexture:
            {
                ref readonly var a = ref As<RingCopyImage>(arguments);
                encoder.CopyBufferToTexture(
                    a.Buffer, a.BufferOffset, a.BytesPerRow, a.BytesPerImage, a.Size, a.Texture, a.Slice, a.Level, a.Origin, a.Options);
                break;
            }

            case MetalRingOp.CopyTextureToBufferWithOptions:
            {
                ref readonly var a = ref As<RingCopyImage>(arguments);
                encoder.CopyTextureToBuffer(
                    a.Texture, a.Slice, a.Level, a.Origin, a.Size, a.Buffer, a.BufferOffset, a.BytesPerRow, a.BytesPerImage, a.Options);
                break;
            }

            case MetalRingOp.CopyTextureToBuffer:
            {
                ref readonly var a = ref As<RingCopyImage>(arguments);
                encoder.CopyTextureToBuffer(
                    a.Texture, a.Slice, a.Level, a.Origin, a.Size, a.Buffer, a.BufferOffset, a.BytesPerRow, a.BytesPerImage);
                break;
            }

            case MetalRingOp.CopyTextureRegion:
            {
                ref readonly var a = ref As<RingCopyTexture>(arguments);
                encoder.CopyTexture(
                    a.Source, a.SourceSlice, a.SourceLevel, a.SourceOrigin, a.Size, a.Destination, a.DestinationSlice, a.DestinationLevel,
                    a.DestinationOrigin);
                break;
            }

            case MetalRingOp.CopyTexture:
            {
                ref readonly var a = ref As<RingObjectValue>(arguments);
                encoder.CopyTexture(a.Handle, (nint)a.Value);
                break;
            }

            case MetalRingOp.FillBuffer:
            {
                ref readonly var a = ref As<RingFill>(arguments);
                encoder.FillBuffer(a.Buffer, a.Range, a.Value);
                break;
            }

            case MetalRingOp.UseResource:
            {
                ref readonly var a = ref As<RingObjectValue>(arguments);
                encoder.UseResource(a.Handle, a.Value);
                break;
            }

            case MetalRingOp.UseResourceInStages:
            {
                ref readonly var a = ref As<RingUse>(arguments);
                encoder.UseResource(a.Resource, a.Usage, a.Stages);
                break;
            }

            case MetalRingOp.UseResources:
            {
                ref readonly var a = ref As<RingUseResources>(arguments);
                encoder.UseResources((nint*)DataOf<RingUseResources>(arguments), a.Count, a.Usage);
                break;
            }

            case MetalRingOp.UseResourcesInStages:
            {
                ref readonly var a = ref As<RingUseResources>(arguments);
                encoder.UseResources((nint*)DataOf<RingUseResources>(arguments), a.Count, a.Usage, a.Stages);
                break;
            }

            case MetalRingOp.MemoryBarrier:
                encoder.MemoryBarrier(As<RingValue>(arguments).Value);
                break;
            case MetalRingOp.MemoryBarrierBetweenStages:
            {
                ref readonly var a = ref As<RingBarrier>(arguments);
                encoder.MemoryBarrier(a.Scope, a.After, a.Before);
                break;
            }

            case MetalRingOp.WaitForFence:
                encoder.WaitForFence(As<RingObject>(arguments).Handle);
                break;
            case MetalRingOp.WaitForFenceBeforeStages:
            {
                ref readonly var a = ref As<RingObjectValue>(arguments);
                encoder.WaitForFence(a.Handle, a.Value);
                break;
            }

            case MetalRingOp.UpdateFence:
                encoder.UpdateFence(As<RingObject>(arguments).Handle);
                break;
            case MetalRingOp.UpdateFenceAfterStages:
            {
                ref readonly var a = ref As<RingObjectValue>(arguments);
                encoder.UpdateFence(a.Handle, a.Value);
                break;
            }

            case MetalRingOp.UpdateScalerFence:
                encoder.UpdateScalerFence(As<RingObject>(arguments).Handle);
                break;
            case MetalRingOp.SetLabel:
                encoder.SetLabel(As<RingObject>(arguments).Handle);
                MetalNative.ReleaseNow(As<RingObject>(arguments).Handle);
                break;
            case MetalRingOp.InsertDebugSignpost:
                encoder.InsertDebugSignpost(As<RingObject>(arguments).Handle);
                MetalNative.ReleaseNow(As<RingObject>(arguments).Handle);
                break;
            case MetalRingOp.EndEncoding:
                encoder.EndEncoding();
                encoder.Release();
                _encoders[slot] = default;
                break;
            default:
                throw GpuFatal.Fatal($"The encoder ring holds a record it does not know ({(byte)op}).");
        }
    }

    private void PlayOnBuffer(MetalRingOp op, int slot, byte* arguments)
    {
        switch (op)
        {
            case MetalRingOp.Skip:
                break;
            case MetalRingOp.Buffer:
            {
                ref readonly var a = ref As<RingBuffer>(arguments);
                if (a.Modern == 0)
                {
                    _buffers[slot] = new MetalCommandBuffer(a.Handle);
                    break;
                }

                var handle = GCHandle.FromIntPtr(a.Modern);
                _buffers[slot] = new MetalCommandBuffer((Metal4CommandBuffer)handle.Target!);
                handle.Free();
                break;
            }

            case MetalRingOp.Drop:
                _buffers[slot].Release();
                _buffers[slot] = default;
                break;
            case MetalRingOp.Release:
                ReleaseBehind(As<RingObject>(arguments).Handle);
                break;
            case MetalRingOp.Program:
                _programs[slot] = As<RingValue>(arguments).Value;
                break;
            case MetalRingOp.ChangeResidencySet:
            {
                ref readonly var a = ref As<RingSetChange>(arguments);
                MetalResidencySets.Change(a.Set, a.Selector);
                break;
            }

            case MetalRingOp.AddToResidencySet:
            {
                ref readonly var a = ref As<RingSetAdd>(arguments);
                MetalResidencySets.Change(a.Set, a.Selector, DataOf<RingSetAdd>(arguments), a.Count);
                break;
            }

            case MetalRingOp.BlitEncoder:
            case MetalRingOp.ComputeEncoder:
            case MetalRingOp.ComputeEncoderWithDispatchType:
            case MetalRingOp.RenderEncoder:
            case MetalRingOp.ClassicRenderEncoder:
                PlayOpen(op, slot, in As<RingOpen>(arguments));
                break;
            case MetalRingOp.UpdateTextureMappings:
            {
                ref readonly var a = ref As<RingMappings>(arguments);
                _buffers[slot].UpdateTextureMappings(
                    a.Texture, a.Heap, new ReadOnlySpan<MetalSparseMapping>((void*)DataOf<RingMappings>(arguments), (int)a.Count));
                break;
            }

            case MetalRingOp.SignalEvent:
            {
                ref readonly var a = ref As<RingObjectValue>(arguments);
                _buffers[slot].SignalEvent(a.Handle, a.Value);
                break;
            }

            case MetalRingOp.WaitForEvent:
            {
                ref readonly var a = ref As<RingObjectValue>(arguments);
                _buffers[slot].WaitForEvent(a.Handle, a.Value);
                break;
            }

            case MetalRingOp.UseResidencySet:
                _buffers[slot].UseResidencySet(As<RingObject>(arguments).Handle);
                break;
            case MetalRingOp.SignalCompletion:
                _buffers[slot].SignalCompletion();
                break;
            case MetalRingOp.CommandBufferLabel:
                _buffers[slot].SetLabel(As<RingObject>(arguments).Handle);
                MetalNative.ReleaseNow(As<RingObject>(arguments).Handle);
                break;
            case MetalRingOp.Commit:
                _buffers[slot].Commit();
                _buffers[slot].Release();
                _buffers[slot] = default;
                break;
            default:
                throw GpuFatal.Fatal($"The encoder ring holds a record it does not know ({(byte)op}).");
        }
    }

    private void PlayOpen(MetalRingOp op, int slot, in RingOpen open)
    {
        ref readonly var buffer = ref _buffers[open.Buffer];
        var encoder = op switch
        {
            MetalRingOp.BlitEncoder => buffer.BlitEncoder(open.Times),
            MetalRingOp.ComputeEncoder => buffer.ComputeEncoder(),
            MetalRingOp.ComputeEncoderWithDispatchType => buffer.ComputeEncoderWithDispatchType(open.Argument, open.Times),
            MetalRingOp.RenderEncoder => buffer.RenderEncoder(open.Argument, open.Times),
            _ => buffer.ClassicRenderEncoder(open.Argument),
        };
        if (encoder.IsNull)
        {
            throw GpuFatal.Fatal($"A Metal encoder could not be created ({op}).");
        }

        // It came autoreleased, and stays open across playbacks.
        _encoders[slot] = encoder.Retain();
        _programs[slot] = 0;
    }
}
