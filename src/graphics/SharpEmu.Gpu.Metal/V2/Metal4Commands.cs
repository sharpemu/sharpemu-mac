// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// An MTL4CommandBuffer and the memory its commands go to, lent by <see cref="Metal4Queue"/> until the GPU is done with it.
/// </summary>
/// <remarks>
/// Each native command buffer takes memory of its own from its allocator (0.5 MiB, or 2.3 MiB with a render pass in it,
/// measured on an M4), and an allocator never gives any back. An allocator per submission would therefore grow to the
/// largest number of parts any submission it ever served had; one per part stays at what a part takes.
/// </remarks>
internal sealed class Metal4Commands
{
    // What a part may keep for the next one. Beyond it is a loading screen's worth, which is given back. Giving back what
    // the next part needs costs milliseconds of kernel calls per frame.
    private const ulong KeptBytes = 32 << 20;

    private readonly nint _allocator;

    public Metal4Commands(nint device)
    {
        _allocator = MetalNative.Send(device, Sel.NewAllocator);
        Handle = MetalNative.Send(device, Sel.NewCommandBuffer);
        if (_allocator == 0 || Handle == 0)
        {
            throw GpuFatal.Fatal("A Metal 4 command buffer or its memory could not be made.");
        }
    }

    /// <summary>The MTL4CommandBuffer.</summary>
    public nint Handle { get; }

    /// <summary>What the queue had completed when this was last used.</summary>
    public long IdleSince { get; set; }

    public void Begin() => MetalNative.SendVoid(Handle, Sel.Begin, _allocator);

    /// <summary>The GPU is done with it. False when it took so much memory that it had better go.</summary>
    public bool Reset()
    {
        var bytes = MetalV2Native.SendValue64(_allocator, Sel.AllocatedSize);
        MetalNative.SendVoid(_allocator, Sel.Reset);
        return bytes <= KeptBytes;
    }

    public void Dispose()
    {
        MetalNative.SendVoid(Handle, Sel.Release);
        MetalNative.SendVoid(_allocator, Sel.Release);
    }

    private static class Sel
    {
        public static readonly nint Release = MetalNative.Selector("release");
        public static readonly nint NewAllocator = MetalNative.Selector("newCommandAllocator");
        public static readonly nint NewCommandBuffer = MetalNative.Selector("newCommandBuffer");
        public static readonly nint Begin = MetalNative.Selector("beginCommandBufferWithAllocator:");
        public static readonly nint AllocatedSize = MetalNative.Selector("allocatedSize");
        public static readonly nint Reset = MetalNative.Selector("reset");
    }
}
