// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>A command queue: where <see cref="MetalCommandBuffer"/>s come from, in commit order.</summary>
internal readonly struct MetalQueue : IEquatable<MetalQueue>
{
    private readonly nint _handle;
    private readonly Metal4Queue? _modern;

    public MetalQueue(nint handle) => _handle = handle;

    private MetalQueue(Metal4Queue modern) => _modern = modern;

    // SHARPEMU_METAL4=0 records with the classic API also where the device and this macOS have Metal 4.
    private static readonly Lazy<bool> Metal4 = new(static () =>
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_METAL4") == "0")
        {
            return false;
        }

        if (MetalRenderHost.EncoderStatusEnabled)
        {
            Console.Error.WriteLine(
                "[METAL-V2] SHARPEMU_METAL_V2_ENCODER_STATUS=1: only the classic Metal API reports the state of encoders, " +
                "so Metal 4 is not used in this run.");
            return false;
        }

        return true;
    });

    /// <summary>
    /// A queue of <paramref name="device"/>, owned by the caller; null when Metal made none. Of the Metal 4 API when the
    /// device has it and it is not turned off, or as <paramref name="metal4"/> says (tests).
    /// </summary>
    /// <param name="maxCommandBuffers">
    /// The unfinished command buffers a classic queue takes before asking it for another one waits; zero for Metal's own
    /// limit. A Metal 4 queue has none.
    /// </param>
    public static MetalQueue Create(nint device, int maxCommandBuffers = 0, bool? metal4 = null)
    {
        if ((metal4 ?? Metal4.Value) && Metal4Native.IsSupportedBy(device))
        {
            return Metal4Queue.TryCreate(device) is { } modern ? new MetalQueue(modern) : default;
        }

        return new MetalQueue(maxCommandBuffers == 0
            ? MetalNative.Send(device, Sel.NewCommandQueue)
            : MetalNative.Send(device, Sel.NewCommandQueueWithLimit, maxCommandBuffers));
    }

    public bool IsNull => _handle == 0 && _modern is null;

    /// <summary>Whether its command buffers are recorded with the Metal 4 API.</summary>
    public bool IsMetal4 => _modern is not null;

    /// <summary>The Metal 4 queue behind it, if it is one (tests).</summary>
    internal Metal4Queue? Modern => _modern;

    public bool Equals(MetalQueue other) => _handle == other._handle && ReferenceEquals(_modern, other._modern);

    public override bool Equals(object? obj) => obj is MetalQueue other && Equals(other);

    public override int GetHashCode() => _modern?.GetHashCode() ?? _handle.GetHashCode();

    public static bool operator ==(MetalQueue left, MetalQueue right) => left.Equals(right);

    public static bool operator !=(MetalQueue left, MetalQueue right) => !left.Equals(right);

    public void Release()
    {
        _modern?.Release();
        if (_handle != 0)
        {
            MetalNative.SendVoid(_handle, Sel.Release);
        }
    }

    /// <summary>A command buffer to record; it lives as long as the current autorelease pool unless retained.</summary>
    public MetalCommandBuffer NewCommandBuffer() => _modern is null
        ? new(MetalNative.Send(_handle, Sel.CommandBuffer))
        : new(_modern.NewCommandBuffer());

    /// <summary>A command buffer of an MTLCommandBufferDescriptor (the encoder status diagnostics).</summary>
    public MetalCommandBuffer NewCommandBuffer(nint descriptor) => _modern is not null
        ? throw GpuFatal.Fatal("A Metal 4 queue was asked for a command buffer of a classic descriptor.")
        : new(MetalNative.Send(_handle, Sel.CommandBufferWithDescriptor, descriptor));

    /// <summary>
    /// An empty render pass descriptor for this queue's command buffers, or, with <paramref name="classic"/>, for their
    /// <see cref="MetalCommandBuffer.ClassicHandle"/>. The caller owns it.
    /// </summary>
    public nint NewRenderPass(bool classic = false) =>
        MetalNative.Send(IsMetal4 && !classic ? Sel.ModernRenderPass : Sel.RenderPass, Sel.New);

    /// <summary>
    /// Has everything in the set resident for all of the queue's work. False when this macOS (before 15) has no sets.
    /// </summary>
    public bool TryAddResidencySet(nint set)
    {
        if (_modern is not null)
        {
            _modern.AddResidencySet(set);
            return true;
        }

        if (!MetalNative.SendBool(_handle, Sel.RespondsTo, Sel.AddResidencySet))
        {
            return false;
        }

        MetalNative.SendVoid(_handle, Sel.AddResidencySet, set);
        return true;
    }

    /// <summary>
    /// Frees what the queue keeps although nothing uses it. The classic API's queue frees that by itself.
    /// </summary>
    public void ReleaseUnused() => _modern?.ReleaseUnused();

    private static class Sel
    {
        public static readonly nint RenderPass = MetalNative.Class("MTLRenderPassDescriptor");
        public static readonly nint ModernRenderPass = MetalNative.Class("MTL4RenderPassDescriptor");
        public static readonly nint New = MetalNative.Selector("new");
        public static readonly nint NewCommandQueue = MetalNative.Selector("newCommandQueue");
        public static readonly nint NewCommandQueueWithLimit = MetalNative.Selector("newCommandQueueWithMaxCommandBufferCount:");
        public static readonly nint RespondsTo = MetalNative.Selector("respondsToSelector:");
        public static readonly nint AddResidencySet = MetalNative.Selector("addResidencySet:");
        public static readonly nint Release = MetalNative.Selector("release");
        public static readonly nint CommandBuffer = MetalNative.Selector("commandBuffer");
        public static readonly nint CommandBufferWithDescriptor = MetalNative.Selector("commandBufferWithDescriptor:");
    }
}
