// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>The shader stage a binding belongs to.</summary>
internal enum MetalStage
{
    Compute,
    Vertex,
    Fragment,
    Object,
    Mesh,
    // A tile kernel inside a render pass.
    Tile,
}

/// <summary>
/// A command encoder of any kind (render, compute, blit, resource state): one method per
/// operation this backend encodes, so that no call site names a selector or knows which Metal
/// API records the work.
/// </summary>
/// <remarks>
/// A value, not an object: it carries the encoder's identity, compares by it, and its default is
/// "no encoder". Which operations are valid is Metal's rule for the kind of encoder it is. One of
/// a Metal 4 command buffer also carries <see cref="Metal4Encoder"/>, which does what that API
/// does differently: bindings, residency, order, and whatever takes a buffer by its address. One of a recorded command
/// buffer (<see cref="MetalEncodeRing"/>) is a name for the encoder a playback opens: each operation is written down.
/// </remarks>
internal readonly unsafe struct MetalEncoder : IEquatable<MetalEncoder>
{
    private readonly nint _handle;
    private readonly Metal4Encoder? _modern;
    private readonly MetalEncodeRing? _ring;

    public MetalEncoder(nint handle) => _handle = handle;

    /// <summary>An encoder whose operations <paramref name="ring"/> records under <paramref name="token"/>.</summary>
    public MetalEncoder(MetalEncodeRing ring, nint token)
    {
        _ring = ring;
        _handle = token;
    }

    public MetalEncoder(Metal4Encoder modern)
    {
        _modern = modern;
        _handle = modern.Handle;
    }

    /// <summary>The Objective-C object, for what only Metal's own API can take (a scaler, a test).</summary>
    /// <remarks>Of a recorded encoder it is Metal's own, once everything recorded has been played.</remarks>
    public nint Handle => _ring is null ? _handle : _ring.Settled(_handle);

    public bool IsNull => _handle == 0;

    /// <summary>Whether it is an encoder of the Metal 4 API (one of a Metal 4 command buffer's classic part is not).</summary>
    public bool IsMetal4 => _ring is null ? _modern is not null : MetalEncodeRing.IsModern(_handle);

    public bool Equals(MetalEncoder other) => _handle == other._handle;

    public override bool Equals(object? obj) => obj is MetalEncoder other && Equals(other);

    public override int GetHashCode() => _handle.GetHashCode();

    public static bool operator ==(MetalEncoder left, MetalEncoder right) => left.Equals(right);

    public static bool operator !=(MetalEncoder left, MetalEncoder right) => !left.Equals(right);

    /// <summary>Takes a reference, for an encoder held past the autorelease pool it came from. A Metal 4 one has its own.</summary>
    public MetalEncoder Retain()
    {
        if (_handle != 0 && _modern is null && _ring is null)
        {
            MetalNative.SendVoid(_handle, Sel.Retain);
        }

        return this;
    }

    public void Release()
    {
        if (_handle != 0 && _modern is null && _ring is null)
        {
            MetalNative.SendVoid(_handle, Sel.Release);
        }
    }

    private void ThrowIfModern(string operation)
    {
        if (_modern is not null)
        {
            throw Metal4Encoder.HasNo(operation);
        }
    }

    // Whether the operation went into a ring instead.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private bool Recorded<T>(MetalRingOp op, in T arguments, MetalStage stage = default) where T : unmanaged
    {
        if (_ring is null)
        {
            return false;
        }

        _ring.OnEncoder(_handle, op, (int)stage, in arguments);
        return true;
    }

    // A string its caller's autorelease pool may take before it is played: the playback gives this reference back.
    private bool RecordedText(MetalRingOp op, nint text)
    {
        if (_ring is null)
        {
            return false;
        }

        MetalNative.SendVoid(text, Sel.Retain);
        return Recorded(op, new RingObject(text));
    }

    /// <summary>Tells a recorded encoder which program its next work is of, for a report of what failed.</summary>
    public void NameProgram(ulong hash) => _ring?.NameProgram(_handle, hash);

    // Bindings.

    public void SetBuffer(MetalStage stage, nint buffer, nuint offset, nuint index)
    {
        if (Recorded(MetalRingOp.SetBuffer, new RingBinding(buffer, offset, index), stage))
        {
            return;
        }

        if (_modern is not null)
        {
            if (MetalBufferLiveness.Enabled && buffer != 0)
            {
                MetalBufferLiveness.CheckBound(buffer, Sel.SetBuffer[(int)stage], index);
            }

            _modern.SetBuffer(stage, buffer, offset, index);
        }
        else
        {
            MetalNative.SendSetBuffer(_handle, Sel.SetBuffer[(int)stage], buffer, offset, index);
        }
    }

    /// <summary>Binds a copy of the bytes, taken now.</summary>
    public void SetBytes(MetalStage stage, nint bytes, nuint length, nuint index)
    {
        if (_ring is not null)
        {
            _ring.OnEncoder(
                _handle, MetalRingOp.SetBytes, (int)stage, new RingValues(length, index), new ReadOnlySpan<byte>((void*)bytes, (int)length));
            return;
        }

        if (_modern is not null)
        {
            _modern.SetBytes(stage, bytes, length, index);
        }
        else
        {
            MetalNative.SendSetBytes(_handle, Sel.SetBytes[(int)stage], bytes, length, index);
        }
    }

    public void SetTexture(MetalStage stage, nint texture, nuint index)
    {
        if (Recorded(MetalRingOp.SetTexture, new RingObjectValue(texture, index), stage))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.SetTexture(stage, texture, index);
        }
        else
        {
            MetalNative.SendSetAtIndex(_handle, Sel.SetTexture[(int)stage], texture, index);
        }
    }

    public void SetSamplerState(MetalStage stage, nint sampler, nuint index)
    {
        if (Recorded(MetalRingOp.SetSamplerState, new RingObjectValue(sampler, index), stage))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.SetSamplerState(stage, sampler, index);
        }
        else
        {
            MetalNative.SendSetAtIndex(_handle, Sel.SetSamplerState[(int)stage], sampler, index);
        }
    }

    // State.

    public void SetComputePipelineState(nint pipeline)
    {
        if (Recorded(MetalRingOp.SetComputePipelineState, new RingObject(pipeline)))
        {
            return;
        }

        _modern?.NameState(pipeline);
        MetalNative.SendVoid(_handle, Sel.SetComputePipelineState, pipeline);
    }

    public void SetRenderPipelineState(nint pipeline)
    {
        if (Recorded(MetalRingOp.SetRenderPipelineState, new RingObject(pipeline)))
        {
            return;
        }

        _modern?.NameState(pipeline);
        MetalNative.SendVoid(_handle, Sel.SetRenderPipelineState, pipeline);
    }

    public void SetDepthStencilState(nint state)
    {
        if (Recorded(MetalRingOp.SetDepthStencilState, new RingObject(state)))
        {
            return;
        }

        _modern?.NameState(state);
        MetalNative.SendVoid(_handle, Sel.SetDepthStencilState, state);
    }

    public void SetViewport(MtlViewport viewport)
    {
        if (Recorded(MetalRingOp.SetViewport, in viewport))
        {
            return;
        }

        MetalNative.SendVoidViewport(_handle, Sel.SetViewport, viewport);
    }

    public void SetViewports(nint viewports, nuint count)
    {
        if (_ring is not null)
        {
            _ring.OnEncoder(
                _handle, MetalRingOp.SetViewports, 0, new RingValue(count), new ReadOnlySpan<byte>((void*)viewports, (int)count * sizeof(MtlViewport)));
            return;
        }

        MetalV2Native.SendVoidArray(_handle, Sel.SetViewports, viewports, count);
    }

    public void SetScissorRect(MtlScissorRect rect)
    {
        if (Recorded(MetalRingOp.SetScissorRect, in rect))
        {
            return;
        }

        MetalNative.SendVoidScissor(_handle, Sel.SetScissorRect, rect);
    }

    public void SetScissorRects(nint rects, nuint count)
    {
        if (_ring is not null)
        {
            _ring.OnEncoder(
                _handle, MetalRingOp.SetScissorRects, 0, new RingValue(count), new ReadOnlySpan<byte>((void*)rects, (int)count * sizeof(MtlScissorRect)));
            return;
        }

        MetalV2Native.SendVoidArray(_handle, Sel.SetScissorRects, rects, count);
    }

    public void SetCullMode(nuint mode)
    {
        if (Recorded(MetalRingOp.SetCullMode, new RingValue(mode)))
        {
            return;
        }

        MetalV2Native.SendVoidValue(_handle, Sel.SetCullMode, mode);
    }

    public void SetFrontFacingWinding(nuint winding)
    {
        if (Recorded(MetalRingOp.SetFrontFacingWinding, new RingValue(winding)))
        {
            return;
        }

        MetalV2Native.SendVoidValue(_handle, Sel.SetFrontFacingWinding, winding);
    }

    public void SetDepthClipMode(nuint mode)
    {
        if (Recorded(MetalRingOp.SetDepthClipMode, new RingValue(mode)))
        {
            return;
        }

        MetalV2Native.SendVoidValue(_handle, Sel.SetDepthClipMode, mode);
    }

    public void SetTriangleFillMode(nuint mode)
    {
        if (Recorded(MetalRingOp.SetTriangleFillMode, new RingValue(mode)))
        {
            return;
        }

        MetalV2Native.SendVoidValue(_handle, Sel.SetTriangleFillMode, mode);
    }

    public void SetDepthBias(float bias, float slopeScale, float clamp)
    {
        if (Recorded(MetalRingOp.SetDepthBias, new RingFloats(bias, slopeScale, clamp, 0)))
        {
            return;
        }

        MetalV2Native.SendDepthBias(_handle, Sel.SetDepthBias, bias, slopeScale, clamp);
    }

    public void SetDepthTestBounds(float minimum, float maximum)
    {
        if (Recorded(MetalRingOp.SetDepthTestBounds, new RingFloats(minimum, maximum, 0, 0)))
        {
            return;
        }

        MetalV2Native.SendDepthTestBounds(_handle, Sel.SetDepthTestBounds, minimum, maximum);
    }

    public void SetBlendColor(float red, float green, float blue, float alpha)
    {
        if (Recorded(MetalRingOp.SetBlendColor, new RingFloats(red, green, blue, alpha)))
        {
            return;
        }

        MetalNative.SendVoidBlendColor(_handle, Sel.SetBlendColor, red, green, blue, alpha);
    }

    public void SetStencilReference(uint value)
    {
        if (Recorded(MetalRingOp.SetStencilReference, new RingValue(value)))
        {
            return;
        }

        MetalV2Native.SendVoidUInt(_handle, Sel.SetStencilReference, value);
    }

    public void SetStencilReferences(uint front, uint back)
    {
        if (Recorded(MetalRingOp.SetStencilReferences, new RingValues(front, back)))
        {
            return;
        }

        MetalV2Native.SendStencilReferences(_handle, Sel.SetStencilReferences, front, back);
    }

    public void SetVisibilityResultMode(nuint mode, nuint offset)
    {
        if (Recorded(MetalRingOp.SetVisibilityResultMode, new RingValues(mode, offset)))
        {
            return;
        }

        MetalV2Native.SendVisibilityResultMode(_handle, Sel.SetVisibilityResultMode, mode, offset);
    }

    public void SetColorStoreAction(nuint action, nuint index)
    {
        if (Recorded(MetalRingOp.SetColorStoreAction, new RingValues(action, index)))
        {
            return;
        }

        MetalV2Native.SendSetStoreActionAtIndex(_handle, Sel.SetColorStoreAction, action, index);
    }

    public void SetDepthStoreAction(nuint action)
    {
        if (Recorded(MetalRingOp.SetDepthStoreAction, new RingValue(action)))
        {
            return;
        }

        MetalV2Native.SendVoidValue(_handle, Sel.SetDepthStoreAction, action);
    }

    public void SetStencilStoreAction(nuint action)
    {
        if (Recorded(MetalRingOp.SetStencilStoreAction, new RingValue(action)))
        {
            return;
        }

        MetalV2Native.SendVoidValue(_handle, Sel.SetStencilStoreAction, action);
    }

    public void SetTessellationFactorBuffer(nint buffer, nuint offset, nuint instanceStride)
    {
        if (Recorded(MetalRingOp.SetTessellationFactorBuffer, new RingBinding(buffer, offset, instanceStride)))
        {
            return;
        }

        ThrowIfModern("tessellation factors");
        MetalNative.SendSetBuffer(_handle, Sel.SetTessellationFactorBuffer, buffer, offset, instanceStride);
    }

    // Draws and dispatches.

    public void Draw(nuint primitive, nuint start, nuint count)
    {
        if (Recorded(MetalRingOp.Draw, new RingDraw(primitive, start, count, 0, 0)))
        {
            return;
        }

        MetalNative.SendDrawPrimitives(_handle, Sel.Draw, primitive, start, count);
    }

    public void DrawInstanced(nuint primitive, nuint start, nuint count, nuint instances)
    {
        if (Recorded(MetalRingOp.DrawInstanced, new RingDraw(primitive, start, count, instances, 0)))
        {
            return;
        }

        MetalNative.SendDrawPrimitivesInstanced(_handle, Sel.DrawInstanced, primitive, start, count, instances);
    }

    public void DrawInstanced(nuint primitive, nuint start, nuint count, nuint instances, nuint baseInstance)
    {
        if (Recorded(MetalRingOp.DrawInstancedFrom, new RingDraw(primitive, start, count, instances, baseInstance)))
        {
            return;
        }

        MetalV2Native.SendDrawPrimitivesBaseInstance(
            _handle, Sel.DrawInstanced2, primitive, start, count, instances, baseInstance);
    }

    public void DrawIndirect(nuint primitive, nint arguments, nuint argumentsOffset)
    {
        if (Recorded(MetalRingOp.DrawIndirect, new RingBinding(arguments, argumentsOffset, primitive)))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.DrawIndirect(primitive, arguments, argumentsOffset);
        }
        else
        {
            MetalV2Native.SendDrawIndirect(_handle, Sel.DrawIndirect, primitive, arguments, argumentsOffset);
        }
    }

    public void DrawIndexed(
        nuint primitive, nuint count, nuint indexType, nint indices, nuint indicesOffset, nuint instances, nint baseVertex, nuint baseInstance)
    {
        if (Recorded(MetalRingOp.DrawIndexed, new RingDrawIndexed(
            primitive, count, indexType, indices, indicesOffset, instances, baseVertex, baseInstance)))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.DrawIndexed(primitive, count, indexType, indices, indicesOffset, instances, baseVertex, baseInstance);
        }
        else
        {
            MetalV2Native.SendDrawIndexedBaseVertex(
                _handle, Sel.DrawIndexed, primitive, count, indexType, indices, indicesOffset, instances, baseVertex, baseInstance);
        }
    }

    public void DrawIndexedIndirect(
        nuint primitive, nuint indexType, nint indices, nuint indicesOffset, nint arguments, nuint argumentsOffset)
    {
        if (Recorded(MetalRingOp.DrawIndexedIndirect, new RingDrawIndirect(
            primitive, indexType, indices, indicesOffset, arguments, argumentsOffset)))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.DrawIndexedIndirect(primitive, indexType, indices, indicesOffset, arguments, argumentsOffset);
        }
        else
        {
            MetalV2Native.SendDrawIndexedIndirect(
                _handle, Sel.DrawIndexedIndirect, primitive, indexType, indices, indicesOffset, arguments, argumentsOffset);
        }
    }

    public void DrawMesh(MtlSize groups, MtlSize objectThreads, MtlSize meshThreads)
    {
        if (Recorded(MetalRingOp.DrawMesh, new RingGrid(groups, objectThreads, meshThreads)))
        {
            return;
        }

        MetalNative.SendDrawMesh(_handle, Sel.DrawMesh, groups, objectThreads, meshThreads);
    }

    public void DrawMeshIndirect(nint arguments, nuint argumentsOffset, MtlSize objectThreads, MtlSize meshThreads)
    {
        if (Recorded(MetalRingOp.DrawMeshIndirect, new RingGridIndirect(arguments, argumentsOffset, objectThreads, meshThreads)))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.DrawMeshIndirect(arguments, argumentsOffset, objectThreads, meshThreads);
        }
        else
        {
            MetalV2Native.SendDrawMeshIndirect(
                _handle, Sel.DrawMeshIndirect, arguments, argumentsOffset, objectThreads, meshThreads);
        }
    }

    public void DrawPatches(
        nuint controlPoints, nuint start, nuint count, nint patchIndices, nuint patchIndicesOffset, nuint instances, nuint baseInstance)
    {
        if (Recorded(MetalRingOp.DrawPatches, new RingPatches(
            controlPoints, start, count, patchIndices, patchIndicesOffset, instances, baseInstance)))
        {
            return;
        }

        ThrowIfModern("tessellated patches");
        MetalV2Native.SendDrawPatches(
            _handle, Sel.DrawPatches, controlPoints, start, count, patchIndices, patchIndicesOffset, instances, baseInstance);
    }

    public void DispatchThreadgroups(MtlSize groups, MtlSize threads)
    {
        if (Recorded(MetalRingOp.DispatchThreadgroups, new RingGrid(groups, threads, default)))
        {
            return;
        }

        _modern?.BeforeWork();
        MetalNative.SendDispatch(_handle, Sel.DispatchThreadgroups, groups, threads);
    }

    public void DispatchThreads(MtlSize grid, MtlSize threads)
    {
        if (Recorded(MetalRingOp.DispatchThreads, new RingGrid(grid, threads, default)))
        {
            return;
        }

        _modern?.BeforeWork();
        MetalNative.SendDispatch(_handle, Sel.DispatchThreads, grid, threads);
    }

    /// <summary>Runs the tile kernel of a render encoder's pipeline once for every pixel of every tile.</summary>
    public void DispatchTiles()
    {
        if (Recorded(MetalRingOp.DispatchTiles, new RingValue(0)))
        {
            return;
        }

        MetalV2Native.SendDispatchThreadsPerTile(_handle, Sel.DispatchThreadsPerTile, new MtlSize
        {
            Width = MetalV2Native.SendValue(_handle, Sel.TileWidth),
            Height = MetalV2Native.SendValue(_handle, Sel.TileHeight),
            Depth = 1,
        });
    }

    public void DispatchIndirect(nint arguments, nuint argumentsOffset, MtlSize threads)
    {
        if (Recorded(MetalRingOp.DispatchIndirect, new RingGridIndirect(arguments, argumentsOffset, threads, default)))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.DispatchIndirect(arguments, argumentsOffset, threads);
        }
        else
        {
            MetalV2Native.SendDispatchIndirect(_handle, Sel.DispatchIndirect, arguments, argumentsOffset, threads);
        }
    }

    // Copies.

    public void CopyBuffer(nint source, nuint sourceOffset, nint destination, nuint destinationOffset, nuint size)
    {
        if (Recorded(MetalRingOp.CopyBuffer, new RingCopyBuffer(source, sourceOffset, destination, destinationOffset, size)))
        {
            return;
        }

        _modern?.BeforeCopy(source, Metal4ResourceKind.Buffer, destination, Metal4ResourceKind.Buffer);
        MetalNative.SendCopyBuffer(_handle, Sel.CopyBuffer, source, sourceOffset, destination, destinationOffset, size);
    }

    public void CopyBufferToTexture(
        nint source, nuint sourceOffset, nuint bytesPerRow, nuint bytesPerImage, MtlSize size, nint destination, nuint slice, nuint level, MtlOrigin origin, nuint options)
    {
        if (Recorded(MetalRingOp.CopyBufferToTexture, new RingCopyImage(
            source, sourceOffset, bytesPerRow, bytesPerImage, size, destination, slice, level, origin, options)))
        {
            return;
        }

        _modern?.BeforeCopy(source, Metal4ResourceKind.Buffer, destination, Metal4ResourceKind.Texture);
        MetalV2Native.SendCopyBufferToTextureOptions(
            _handle, Sel.CopyBufferToTexture, source, sourceOffset, bytesPerRow, bytesPerImage, size, destination, slice, level, origin, options);
    }

    public void CopyTextureToBuffer(
        nint source, nuint slice, nuint level, MtlOrigin origin, MtlSize size, nint destination, nuint destinationOffset, nuint bytesPerRow, nuint bytesPerImage, nuint options)
    {
        if (Recorded(MetalRingOp.CopyTextureToBufferWithOptions, new RingCopyImage(
            destination, destinationOffset, bytesPerRow, bytesPerImage, size, source, slice, level, origin, options)))
        {
            return;
        }

        _modern?.BeforeCopy(source, Metal4ResourceKind.Texture, destination, Metal4ResourceKind.Buffer);
        MetalV2Native.SendCopyTextureToBufferOptions(
            _handle, Sel.CopyTextureToBuffer, source, slice, level, origin, size, destination, destinationOffset, bytesPerRow, bytesPerImage, options);
    }

    public void CopyTextureToBuffer(
        nint source, nuint slice, nuint level, MtlOrigin origin, MtlSize size, nint destination, nuint destinationOffset, nuint bytesPerRow, nuint bytesPerImage)
    {
        if (Recorded(MetalRingOp.CopyTextureToBuffer, new RingCopyImage(
            destination, destinationOffset, bytesPerRow, bytesPerImage, size, source, slice, level, origin, 0)))
        {
            return;
        }

        _modern?.BeforeCopy(source, Metal4ResourceKind.Texture, destination, Metal4ResourceKind.Buffer);
        MetalNative.SendCopyTextureToBuffer(
            _handle, Sel.CopyTextureToBuffer2, source, slice, level, origin, size, destination, destinationOffset, bytesPerRow, bytesPerImage);
    }

    public void CopyTexture(
        nint source, nuint sourceSlice, nuint sourceLevel, MtlOrigin sourceOrigin, MtlSize size, nint destination, nuint destinationSlice, nuint destinationLevel, MtlOrigin destinationOrigin)
    {
        if (Recorded(MetalRingOp.CopyTextureRegion, new RingCopyTexture(
            source, sourceSlice, sourceLevel, sourceOrigin, size, destination, destinationSlice, destinationLevel, destinationOrigin)))
        {
            return;
        }

        _modern?.BeforeCopy(source, Metal4ResourceKind.Texture, destination, Metal4ResourceKind.Texture);
        MetalNative.SendCopyTextureSlice(
            _handle, Sel.CopyTexture, source, sourceSlice, sourceLevel, sourceOrigin, size, destination, destinationSlice, destinationLevel, destinationOrigin);
    }

    public void CopyTexture(nint source, nint destination)
    {
        if (Recorded(MetalRingOp.CopyTexture, new RingObjectValue(source, (nuint)destination)))
        {
            return;
        }

        _modern?.BeforeCopy(source, Metal4ResourceKind.Texture, destination, Metal4ResourceKind.Texture);
        MetalNative.SendVoid(_handle, Sel.CopyTexture2, source, destination);
    }

    public void FillBuffer(nint buffer, NsRange range, byte value)
    {
        if (Recorded(MetalRingOp.FillBuffer, new RingFill(buffer, range, value)))
        {
            return;
        }

        _modern?.BeforeFill(buffer);
        MetalNative.SendFillBuffer(_handle, Sel.FillBuffer, buffer, range, value);
    }

    // Residency, ordering and lifetime.

    public void UseResource(nint resource, nuint usage)
    {
        if (Recorded(MetalRingOp.UseResource, new RingObjectValue(resource, usage)))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.NameResource(resource);
        }
        else
        {
            MetalNative.SendUseResourceUsage(_handle, Sel.UseResource, resource, usage);
        }
    }

    public void UseResource(nint resource, nuint usage, nuint stages)
    {
        if (Recorded(MetalRingOp.UseResourceInStages, new RingUse(resource, usage, stages)))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.NameResource(resource);
        }
        else
        {
            MetalNative.SendUseResource(_handle, Sel.UseResource2, resource, usage, stages);
        }
    }

    public void UseResources(nint* resources, nuint count, nuint usage)
    {
        if (_ring is not null)
        {
            _ring.UseResources(_handle, MetalRingOp.UseResources, resources, count, usage);
            return;
        }

        if (_modern is not null)
        {
            _modern.NameResources(resources, count);
        }
        else
        {
            MetalNative.SendUseResources(_handle, Sel.UseResources, resources, count, usage);
        }
    }

    public void UseResources(nint* resources, nuint count, nuint usage, nuint stages)
    {
        if (_ring is not null)
        {
            _ring.UseResources(_handle, MetalRingOp.UseResourcesInStages, resources, count, usage, stages);
            return;
        }

        if (_modern is not null)
        {
            _modern.NameResources(resources, count);
        }
        else
        {
            MetalNative.SendUseResourcesStages(_handle, Sel.UseResources2, resources, count, usage, stages);
        }
    }

    public void MemoryBarrier(nuint scope)
    {
        if (Recorded(MetalRingOp.MemoryBarrier, new RingValue(scope)))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.MemoryBarrier();
        }
        else
        {
            MetalV2Native.SendMemoryBarrierScope(_handle, Sel.MemoryBarrier, scope);
        }
    }

    public void MemoryBarrier(nuint scope, nuint afterStages, nuint beforeStages)
    {
        if (Recorded(MetalRingOp.MemoryBarrierBetweenStages, new RingBarrier(scope, afterStages, beforeStages)))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.MemoryBarrier(afterStages, beforeStages);
        }
        else
        {
            MetalV2Native.SendMemoryBarrierStages(_handle, Sel.MemoryBarrier2, scope, afterStages, beforeStages);
        }
    }

    // Fences order encoders. A Metal 4 one waits for all of them (Metal4Encoder.Begin).

    public void WaitForFence(nint fence)
    {
        if (!IsMetal4 && !Recorded(MetalRingOp.WaitForFence, new RingObject(fence)))
        {
            MetalNative.SendVoid(_handle, Sel.WaitForFence, fence);
        }
    }

    public void WaitForFence(nint fence, nuint beforeStages)
    {
        if (!IsMetal4 && !Recorded(MetalRingOp.WaitForFenceBeforeStages, new RingObjectValue(fence, beforeStages)))
        {
            MetalV2Native.SendWaitForFence(_handle, Sel.WaitForFence2, fence, beforeStages);
        }
    }

    public void UpdateFence(nint fence)
    {
        if (!IsMetal4 && !Recorded(MetalRingOp.UpdateFence, new RingObject(fence)))
        {
            MetalNative.SendVoid(_handle, Sel.UpdateFence, fence);
        }
    }

    public void UpdateFence(nint fence, nuint afterStages)
    {
        if (!IsMetal4 && !Recorded(MetalRingOp.UpdateFenceAfterStages, new RingObjectValue(fence, afterStages)))
        {
            MetalV2Native.SendWaitForFence(_handle, Sel.UpdateFence2, fence, afterStages);
        }
    }

    /// <summary>Has a Metal 4 MetalFX scaler that waits on the fence run after this compute encoder.</summary>
    public void UpdateScalerFence(nint fence)
    {
        if (!Recorded(MetalRingOp.UpdateScalerFence, new RingObject(fence)))
        {
            (_modern ?? throw GpuFatal.Fatal("A classic encoder was asked to update the fence of a Metal 4 scaler.")).UpdateFence(fence);
        }
    }

    public void SetLabel(nint label)
    {
        if (RecordedText(MetalRingOp.SetLabel, label))
        {
            return;
        }

        MetalNative.SendVoid(_handle, Sel.SetLabel, label);
    }

    public void InsertDebugSignpost(nint text)
    {
        if (RecordedText(MetalRingOp.InsertDebugSignpost, text))
        {
            return;
        }

        MetalNative.SendVoid(_handle, Sel.InsertDebugSignpost, text);
    }

    public void EndEncoding()
    {
        if (_ring is not null)
        {
            _ring.End(_handle);
            return;
        }

        if (_modern is not null)
        {
            _modern.EndEncoding();
        }
        else
        {
            MetalNative.SendVoid(_handle, Sel.EndEncoding);
        }
    }

    private static class Sel
    {
        public static readonly nint Retain = MetalNative.Selector("retain");
        public static readonly nint Release = MetalNative.Selector("release");

        // By MetalStage.
        public static readonly nint[] SetBuffer =
        [
            MetalNative.Selector("setBuffer:offset:atIndex:"),
            MetalNative.Selector("setVertexBuffer:offset:atIndex:"),
            MetalNative.Selector("setFragmentBuffer:offset:atIndex:"),
            MetalNative.Selector("setObjectBuffer:offset:atIndex:"),
            MetalNative.Selector("setMeshBuffer:offset:atIndex:"),
            MetalNative.Selector("setTileBuffer:offset:atIndex:"),
        ];

        public static readonly nint[] SetBytes =
        [
            MetalNative.Selector("setBytes:length:atIndex:"),
            MetalNative.Selector("setVertexBytes:length:atIndex:"),
            MetalNative.Selector("setFragmentBytes:length:atIndex:"),
            MetalNative.Selector("setObjectBytes:length:atIndex:"),
            MetalNative.Selector("setMeshBytes:length:atIndex:"),
            MetalNative.Selector("setTileBytes:length:atIndex:"),
        ];

        public static readonly nint[] SetTexture =
        [
            MetalNative.Selector("setTexture:atIndex:"),
            MetalNative.Selector("setVertexTexture:atIndex:"),
            MetalNative.Selector("setFragmentTexture:atIndex:"),
            MetalNative.Selector("setObjectTexture:atIndex:"),
            MetalNative.Selector("setMeshTexture:atIndex:"),
            MetalNative.Selector("setTileTexture:atIndex:"),
        ];

        public static readonly nint[] SetSamplerState =
        [
            MetalNative.Selector("setSamplerState:atIndex:"),
            MetalNative.Selector("setVertexSamplerState:atIndex:"),
            MetalNative.Selector("setFragmentSamplerState:atIndex:"),
            MetalNative.Selector("setObjectSamplerState:atIndex:"),
            MetalNative.Selector("setMeshSamplerState:atIndex:"),
            MetalNative.Selector("setTileSamplerState:atIndex:"),
        ];

        public static readonly nint SetComputePipelineState = MetalNative.Selector("setComputePipelineState:");
        public static readonly nint SetRenderPipelineState = MetalNative.Selector("setRenderPipelineState:");
        public static readonly nint SetDepthStencilState = MetalNative.Selector("setDepthStencilState:");
        public static readonly nint SetViewport = MetalNative.Selector("setViewport:");
        public static readonly nint SetViewports = MetalNative.Selector("setViewports:count:");
        public static readonly nint SetScissorRect = MetalNative.Selector("setScissorRect:");
        public static readonly nint SetScissorRects = MetalNative.Selector("setScissorRects:count:");
        public static readonly nint SetCullMode = MetalNative.Selector("setCullMode:");
        public static readonly nint SetFrontFacingWinding = MetalNative.Selector("setFrontFacingWinding:");
        public static readonly nint SetDepthClipMode = MetalNative.Selector("setDepthClipMode:");
        public static readonly nint SetTriangleFillMode = MetalNative.Selector("setTriangleFillMode:");
        public static readonly nint SetDepthBias = MetalNative.Selector("setDepthBias:slopeScale:clamp:");
        public static readonly nint SetDepthTestBounds = MetalNative.Selector("setDepthTestMinBound:maxBound:");
        public static readonly nint SetBlendColor = MetalNative.Selector("setBlendColorRed:green:blue:alpha:");
        public static readonly nint SetStencilReference = MetalNative.Selector("setStencilReferenceValue:");
        public static readonly nint SetStencilReferences =
            MetalNative.Selector("setStencilFrontReferenceValue:backReferenceValue:");
        public static readonly nint SetVisibilityResultMode = MetalNative.Selector("setVisibilityResultMode:offset:");
        public static readonly nint SetColorStoreAction = MetalNative.Selector("setColorStoreAction:atIndex:");
        public static readonly nint SetDepthStoreAction = MetalNative.Selector("setDepthStoreAction:");
        public static readonly nint SetStencilStoreAction = MetalNative.Selector("setStencilStoreAction:");
        public static readonly nint SetTessellationFactorBuffer =
            MetalNative.Selector("setTessellationFactorBuffer:offset:instanceStride:");
        public static readonly nint Draw = MetalNative.Selector("drawPrimitives:vertexStart:vertexCount:");
        public static readonly nint DrawInstanced =
            MetalNative.Selector("drawPrimitives:vertexStart:vertexCount:instanceCount:");
        public static readonly nint DrawInstanced2 =
            MetalNative.Selector("drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:");
        public static readonly nint DrawIndirect =
            MetalNative.Selector("drawPrimitives:indirectBuffer:indirectBufferOffset:");
        public static readonly nint DrawIndexed = MetalNative.Selector(
            "drawIndexedPrimitives:indexCount:indexType:indexBuffer:" +
            "indexBufferOffset:instanceCount:baseVertex:baseInstance:");
        public static readonly nint DrawIndexedIndirect = MetalNative.Selector(
            "drawIndexedPrimitives:indexType:indexBuffer:" +
            "indexBufferOffset:indirectBuffer:indirectBufferOffset:");
        public static readonly nint DrawMesh =
            MetalNative.Selector("drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:");
        public static readonly nint DrawMeshIndirect = MetalNative.Selector(
            "drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:" +
            "threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:");
        public static readonly nint DrawPatches = MetalNative.Selector(
            "drawPatches:patchStart:patchCount:patchIndexBuffer:" +
            "patchIndexBufferOffset:instanceCount:baseInstance:");
        public static readonly nint DispatchThreadgroups =
            MetalNative.Selector("dispatchThreadgroups:threadsPerThreadgroup:");
        public static readonly nint DispatchThreads = MetalNative.Selector("dispatchThreads:threadsPerThreadgroup:");
        public static readonly nint DispatchThreadsPerTile = MetalNative.Selector("dispatchThreadsPerTile:");
        public static readonly nint TileWidth = MetalNative.Selector("tileWidth");
        public static readonly nint TileHeight = MetalNative.Selector("tileHeight");
        public static readonly nint DispatchIndirect =
            MetalNative.Selector("dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:");
        public static readonly nint CopyBuffer =
            MetalNative.Selector("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:");
        public static readonly nint CopyBufferToTexture = MetalNative.Selector(
            "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:" +
            "toTexture:destinationSlice:destinationLevel:destinationOrigin:options:");
        public static readonly nint CopyTextureToBuffer = MetalNative.Selector(
            "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:" +
            "toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:");
        public static readonly nint CopyTextureToBuffer2 = MetalNative.Selector(
            "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:" +
            "toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:");
        public static readonly nint CopyTexture = MetalNative.Selector(
            "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:" +
            "toTexture:destinationSlice:destinationLevel:destinationOrigin:");
        public static readonly nint CopyTexture2 = MetalNative.Selector("copyFromTexture:toTexture:");
        public static readonly nint FillBuffer = MetalNative.Selector("fillBuffer:range:value:");
        public static readonly nint UseResource = MetalNative.Selector("useResource:usage:");
        public static readonly nint UseResource2 = MetalNative.Selector("useResource:usage:stages:");
        public static readonly nint UseResources = MetalNative.Selector("useResources:count:usage:");
        public static readonly nint UseResources2 = MetalNative.Selector("useResources:count:usage:stages:");
        public static readonly nint MemoryBarrier = MetalNative.Selector("memoryBarrierWithScope:");
        public static readonly nint MemoryBarrier2 =
            MetalNative.Selector("memoryBarrierWithScope:afterStages:beforeStages:");
        public static readonly nint WaitForFence = MetalNative.Selector("waitForFence:");
        public static readonly nint WaitForFence2 = MetalNative.Selector("waitForFence:beforeStages:");
        public static readonly nint UpdateFence = MetalNative.Selector("updateFence:");
        public static readonly nint UpdateFence2 = MetalNative.Selector("updateFence:afterStages:");
        public static readonly nint SetLabel = MetalNative.Selector("setLabel:");
        public static readonly nint InsertDebugSignpost = MetalNative.Selector("insertDebugSignpost:");
        public static readonly nint EndEncoding = MetalNative.Selector("endEncoding");
    }
}
