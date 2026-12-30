// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// One submission being recorded, or committed and finishing: the encoders it opens, the events it
/// signals and waits on between them, and what became of it.
/// </summary>
/// <remarks>
/// A value, as <see cref="MetalEncoder"/> is: it carries the buffer's identity, compares by it, and
/// its default is "no command buffer". One of a Metal 4 queue is a <see cref="Metal4CommandBuffer"/>.
/// </remarks>
internal readonly struct MetalCommandBuffer : IEquatable<MetalCommandBuffer>
{
    /// <summary>MTLCommandBufferStatusCompleted: the GPU ran the buffer.</summary>
    public const nuint StatusCompleted = 4;

    /// <summary>MTLCommandBufferStatusError: the GPU gave the buffer up; <see cref="Error"/> says why.</summary>
    public const nuint StatusError = 5;

    private readonly nint _handle;
    private readonly Metal4CommandBuffer? _modern;

    // Set for one whose calls go into an encoder ring. The identity, and what became of it, are the real one's.
    private readonly MetalRecordedBuffer? _recorded;

    public MetalCommandBuffer(nint handle) => _handle = handle;

    public MetalCommandBuffer(Metal4CommandBuffer modern) => _modern = modern;

    public MetalCommandBuffer(MetalCommandBuffer real, MetalRecordedBuffer recorded)
    {
        (_handle, _modern) = (real._handle, real._modern);
        _recorded = recorded;
    }

    /// <summary>The MTLCommandBuffer of the classic API, or zero (the encoder ring).</summary>
    internal nint NativeHandle => _handle;

    /// <summary>The Metal 4 one, or null (the encoder ring).</summary>
    internal Metal4CommandBuffer? Modern => _modern;

    // This one with everything recorded so far played into it, for what is not recorded.
    private MetalCommandBuffer Settled()
    {
        _recorded?.Ring.Settle();
        return _modern is null ? new(_handle) : new(_modern);
    }

    public bool IsNull => _handle == 0 && _modern is null;

    /// <summary>Whether it is recorded with the Metal 4 API.</summary>
    public bool IsMetal4 => _modern is not null;

    /// <summary>
    /// The MTLCommandBuffer that work only the classic API takes is encoded into: this one's own, or a part of a Metal 4
    /// one that runs in its order. No encoder may be open. Asked for again after any other work.
    /// </summary>
    public nint ClassicHandle => _recorded is not null ? Settled().ClassicHandle : _modern is null ? _handle : _modern.ClassicPart()._handle;

    public bool Equals(MetalCommandBuffer other) => _handle == other._handle && ReferenceEquals(_modern, other._modern);

    public override bool Equals(object? obj) => obj is MetalCommandBuffer other && Equals(other);

    public override int GetHashCode() => _modern?.GetHashCode() ?? _handle.GetHashCode();

    public static bool operator ==(MetalCommandBuffer left, MetalCommandBuffer right) => left.Equals(right);

    public static bool operator !=(MetalCommandBuffer left, MetalCommandBuffer right) => !left.Equals(right);

    /// <summary>Takes a reference, for a buffer held past the autorelease pool it came from.</summary>
    public MetalCommandBuffer Retain()
    {
        _recorded?.Retained();
        if (_handle != 0)
        {
            MetalNative.SendVoid(_handle, Sel.Retain);
        }

        return this;
    }

    public void Release()
    {
        _recorded?.Released();
        if (_handle != 0)
        {
            MetalNative.SendVoid(_handle, Sel.Release);
        }
    }

    // The encoders. One is open at a time.

    public MetalEncoder BlitEncoder() =>
        _recorded is not null ? Open(MetalRingOp.BlitEncoder) :
        _modern?.ComputeEncoder(serial: true) ?? new(MetalNative.Send(_handle, Sel.BlitEncoder));

    /// <summary>A blit encoder that has the GPU write when it starts and ends.</summary>
    public MetalEncoder BlitEncoder(MetalTimestamps times)
    {
        if (times.IsNone)
        {
            return BlitEncoder();
        }

        if (_recorded is not null)
        {
            return Open(MetalRingOp.BlitEncoder, 0, times);
        }

        if (_modern is not null)
        {
            return _modern.ComputeEncoder(serial: true, times);
        }

        var descriptor = MetalNative.Send(Sel.BlitPass, Sel.NewBlitPass);
        MetalTimestampBuffer.Attach(descriptor, render: false, times);
        return new(MetalNative.Send(_handle, Sel.BlitEncoderWithDescriptor, descriptor));
    }

    /// <summary>A compute encoder whose dispatches run one after the other.</summary>
    public MetalEncoder ComputeEncoder() =>
        _recorded is not null ? Open(MetalRingOp.ComputeEncoder) :
        _modern?.ComputeEncoder(serial: true) ?? new(MetalNative.Send(_handle, Sel.ComputeEncoder));

    /// <summary>A compute encoder of an MTLDispatchType: a concurrent one orders only what its barriers order.</summary>
    public MetalEncoder ComputeEncoderWithDispatchType(nint dispatchType) =>
        _recorded is not null ? Open(MetalRingOp.ComputeEncoderWithDispatchType, dispatchType) :
        _modern?.ComputeEncoder(serial: dispatchType == 0) ?? new(MetalNative.Send(_handle, Sel.ComputeEncoderWithDispatchType, dispatchType));

    /// <summary>The same, and the GPU writes when it starts and ends.</summary>
    public MetalEncoder ComputeEncoderWithDispatchType(nint dispatchType, MetalTimestamps times)
    {
        if (times.IsNone)
        {
            return ComputeEncoderWithDispatchType(dispatchType);
        }

        if (_recorded is not null)
        {
            return Open(MetalRingOp.ComputeEncoderWithDispatchType, dispatchType, times);
        }

        if (_modern is not null)
        {
            return _modern.ComputeEncoder(serial: dispatchType == 0, times);
        }

        var descriptor = MetalNative.Send(Sel.ComputePass, Sel.NewComputePass);
        MetalV2Native.SendVoidValue(descriptor, Sel.SetDispatchType, (nuint)dispatchType);
        MetalTimestampBuffer.Attach(descriptor, render: false, times);
        return new(MetalNative.Send(_handle, Sel.ComputeEncoderWithDescriptor, descriptor));
    }

    /// <summary>
    /// A render encoder of <see cref="MetalQueue.NewRenderPass"/>, or of any MTLRenderPassDescriptor. With
    /// <paramref name="times"/> the GPU writes when its stages start and end.
    /// </summary>
    /// <remarks>
    /// A recorded one reads the descriptor when it is played: it is filled in before the call, not changed after it, and
    /// released like anything else.
    /// </remarks>
    public MetalEncoder RenderEncoder(nint descriptor, MetalTimestamps times = default)
    {
        if (_recorded is not null)
        {
            return Open(MetalRingOp.RenderEncoder, descriptor, times);
        }

        if (_modern is not null)
        {
            return _modern.RenderEncoder(descriptor, times);
        }

        if (!times.IsNone)
        {
            MetalTimestampBuffer.Attach(descriptor, render: true, times);
        }

        return new(MetalNative.Send(_handle, Sel.RenderEncoder, descriptor));
    }

    /// <summary>A render encoder of the classic API, whichever this buffer is of (<see cref="ClassicHandle"/>).</summary>
    public MetalEncoder ClassicRenderEncoder(nint descriptor) => _recorded is not null
        ? _recorded.Ring.Open(MetalRingOp.ClassicRenderEncoder, _recorded.Slot, modern: false, descriptor)
        : new MetalCommandBuffer(ClassicHandle).RenderEncoder(descriptor);

    private MetalEncoder Open(MetalRingOp op, nint argument = 0, MetalTimestamps times = default) =>
        _recorded!.Ring.Open(op, _recorded.Slot, IsMetal4, argument, times);

    // Whether the operation went into a ring instead.
    private bool Recorded<T>(MetalRingOp op, in T arguments) where T : unmanaged
    {
        if (_recorded is null)
        {
            return false;
        }

        _recorded.Ring.OnBuffer(_recorded.Slot, op, in arguments);
        return true;
    }

    // Between encoders.

    /// <summary>
    /// Gives tiles of a sparse texture's heap to it, or takes them back, after everything recorded before and ahead of
    /// everything recorded later.
    /// </summary>
    public void UpdateTextureMappings(nint texture, nint heap, ReadOnlySpan<MetalSparseMapping> operations)
    {
        if (_recorded is not null)
        {
            _recorded.Ring.UpdateTextureMappings(_recorded.Slot, texture, heap, operations);
            return;
        }

        if (_modern is not null)
        {
            _modern.UpdateTextureMappings(texture, heap, operations);
            return;
        }

        var encoder = MetalNative.Send(_handle, Sel.ResourceStateEncoder);
        if (encoder == 0)
        {
            throw GpuFatal.Fatal("A Metal resource state encoder could not be created for a sparse texture.");
        }

        foreach (ref readonly var operation in operations)
        {
            MetalV2Native.SendUpdateTextureMapping(
                encoder, Sel.UpdateTextureMapping, texture, operation.Mode, operation.Region, operation.Level, operation.Slice);
        }

        MetalNative.SendVoid(encoder, Sel.EndEncoding);
    }

    /// <summary>Has a Metal 4 MetalFX scaler encode itself (<see cref="MetalFxScaler"/>).</summary>
    /// <remarks>Never recorded: the scaler reads the properties it has now.</remarks>
    public void EncodeMetal4Scaler(nint scaler, nint fence, ReadOnlySpan<nint> textures) => (Settled()._modern ?? throw GpuFatal.Fatal(
        "A classic command buffer was given a Metal 4 scaler.")).EncodeScaler(scaler, fence, textures);

    public void SignalEvent(nint @event, ulong value)
    {
        if (Recorded(MetalRingOp.SignalEvent, new RingObjectValue(@event, (nuint)value)))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.SignalEvent(@event, value);
        }
        else
        {
            MetalV2Native.SendEventValue(_handle, Sel.SignalEvent, @event, value);
        }
    }

    public void WaitForEvent(nint @event, ulong value)
    {
        if (Recorded(MetalRingOp.WaitForEvent, new RingObjectValue(@event, (nuint)value)))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.WaitForEvent(@event, value);
        }
        else
        {
            MetalV2Native.SendEventValue(_handle, Sel.WaitForEvent, @event, value);
        }
    }

    public void PresentDrawable(nint drawable)
    {
        _recorded?.Ring.Settle();
        if (_modern is not null)
        {
            _modern.PresentDrawable(drawable);
        }
        else
        {
            MetalNative.SendVoid(_handle, Sel.PresentDrawable, drawable);
        }
    }

    public void UseResidencySet(nint set)
    {
        if (Recorded(MetalRingOp.UseResidencySet, new RingObject(set)))
        {
            return;
        }

        lock (MetalResidencySets.Gate)
        {
            if (_modern is not null)
            {
                _modern.UseResidencySet(set);
            }
            else
            {
                MetalNative.SendVoid(_handle, Sel.UseResidencySet, set);
            }
        }
    }

    // Submission and its outcome.

    /// <summary>Has <see cref="MetalCompletionSignal"/>'s handler told of this buffer once the GPU is done with it.</summary>
    public void SignalCompletion()
    {
        if (Recorded(MetalRingOp.SignalCompletion, default(RingNone)))
        {
            return;
        }

        if (_modern is not null)
        {
            _modern.SignalCompletion();
        }
        else
        {
            MetalNative.SendVoid(_handle, Sel.AddCompletedHandler, MetalCompletionSignal.Block);
        }
    }

    public void Commit()
    {
        if (_recorded is not null)
        {
            _recorded.Commit();
            return;
        }

        lock (MetalResidencySets.Gate)
        {
            if (_modern is not null)
            {
                _modern.Commit();
            }
            else
            {
                MetalNative.SendVoid(_handle, Sel.Commit);
            }
        }
    }

    /// <summary>Has the driver take the buffer now. A Metal 4 queue takes each at its commit.</summary>
    public void WaitUntilScheduled()
    {
        _recorded?.Ring.PlayAll(MetalDrainCause.Wait);
        if (_modern is null)
        {
            MetalNative.SendVoid(_handle, Sel.WaitUntilScheduled);
        }
    }

    public void WaitUntilCompleted()
    {
        _recorded?.Ring.PlayAll(MetalDrainCause.Wait);
        if (_modern is not null)
        {
            _modern.WaitUntilCompleted();
        }
        else
        {
            MetalNative.SendVoid(_handle, Sel.WaitUntilCompleted);
        }
    }

    /// <summary>MTLCommandBufferStatus.</summary>
    public nuint Status() => _modern?.Status() ?? MetalV2Native.SendValue(_handle, Sel.Status);

    /// <summary>The NSError of a failed buffer, or zero.</summary>
    public nint Error() => _modern?.Error() ?? MetalNative.Send(_handle, Sel.Error);

    /// <summary>The MTLCommandBufferError code of a failed buffer, or zero.</summary>
    public long ErrorCode()
    {
        if (_modern is not null)
        {
            return _modern.ErrorCode();
        }

        var error = Error();
        return error == 0 ? 0 : MetalNative.Send(error, Sel.Code);
    }

    public double GpuStartTime() => _modern?.GpuStartTime() ?? MetalNative.SendDouble(_handle, Sel.GpuStartTime);

    public double GpuEndTime() => _modern?.GpuEndTime() ?? MetalNative.SendDouble(_handle, Sel.GpuEndTime);

    // Metal 4 does not tell when the driver worked on a commit.

    public double KernelStartTime() => _modern?.GpuStartTime() ?? MetalNative.SendDouble(_handle, Sel.KernelStartTime);

    public double KernelEndTime() => _modern?.GpuStartTime() ?? MetalNative.SendDouble(_handle, Sel.KernelEndTime);

    public void SetLabel(nint label)
    {
        if (_recorded is not null)
        {
            // A string its caller's autorelease pool may take before it is played.
            MetalNative.SendVoid(label, Sel.Retain);
            _ = Recorded(MetalRingOp.CommandBufferLabel, new RingObject(label));
            return;
        }

        if (_modern is not null)
        {
            _modern.SetLabel(label);
        }
        else
        {
            MetalNative.SendVoid(_handle, Sel.SetLabel, label);
        }
    }

    private static class Sel
    {
        public static readonly nint Retain = MetalNative.Selector("retain");
        public static readonly nint Release = MetalNative.Selector("release");
        public static readonly nint BlitPass = MetalNative.Class("MTLBlitPassDescriptor");
        public static readonly nint NewBlitPass = MetalNative.Selector("blitPassDescriptor");
        public static readonly nint ComputePass = MetalNative.Class("MTLComputePassDescriptor");
        public static readonly nint NewComputePass = MetalNative.Selector("computePassDescriptor");
        public static readonly nint SetDispatchType = MetalNative.Selector("setDispatchType:");
        public static readonly nint BlitEncoder = MetalNative.Selector("blitCommandEncoder");
        public static readonly nint BlitEncoderWithDescriptor = MetalNative.Selector("blitCommandEncoderWithDescriptor:");
        public static readonly nint ComputeEncoder = MetalNative.Selector("computeCommandEncoder");
        public static readonly nint ComputeEncoderWithDescriptor = MetalNative.Selector("computeCommandEncoderWithDescriptor:");
        public static readonly nint ComputeEncoderWithDispatchType =
            MetalNative.Selector("computeCommandEncoderWithDispatchType:");
        public static readonly nint RenderEncoder = MetalNative.Selector("renderCommandEncoderWithDescriptor:");
        public static readonly nint ResourceStateEncoder = MetalNative.Selector("resourceStateCommandEncoder");
        public static readonly nint UpdateTextureMapping = MetalNative.Selector("updateTextureMapping:mode:region:mipLevel:slice:");
        public static readonly nint EndEncoding = MetalNative.Selector("endEncoding");
        public static readonly nint SignalEvent = MetalNative.Selector("encodeSignalEvent:value:");
        public static readonly nint WaitForEvent = MetalNative.Selector("encodeWaitForEvent:value:");
        public static readonly nint PresentDrawable = MetalNative.Selector("presentDrawable:");
        public static readonly nint UseResidencySet = MetalNative.Selector("useResidencySet:");
        public static readonly nint AddCompletedHandler = MetalNative.Selector("addCompletedHandler:");
        public static readonly nint Commit = MetalNative.Selector("commit");
        public static readonly nint WaitUntilScheduled = MetalNative.Selector("waitUntilScheduled");
        public static readonly nint WaitUntilCompleted = MetalNative.Selector("waitUntilCompleted");
        public static readonly nint Status = MetalNative.Selector("status");
        public static readonly nint Error = MetalNative.Selector("error");
        public static readonly nint Code = MetalNative.Selector("code");
        public static readonly nint GpuStartTime = MetalNative.Selector("GPUStartTime");
        public static readonly nint GpuEndTime = MetalNative.Selector("GPUEndTime");
        public static readonly nint KernelStartTime = MetalNative.Selector("kernelStartTime");
        public static readonly nint KernelEndTime = MetalNative.Selector("kernelEndTime");
        public static readonly nint SetLabel = MetalNative.Selector("setLabel:");
    }
}
