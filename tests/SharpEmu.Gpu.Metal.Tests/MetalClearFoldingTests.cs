// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A guest clear waits to become the load action of the pass that next renders into
/// its texture. Only work that reads or writes that texture - a transfer naming it, a
/// dispatch binding it, a CPU read of its guest bytes - makes it land first; anything
/// else leaves it waiting. Device work is behind the exclusive device gate.
/// </summary>
public sealed unsafe partial class MetalClearFoldingTests(ITestOutputHelper output)
{
    private const ulong GuestBase = 0x2_0000_0000;
    private const ulong TargetAddress = GuestBase + 0x4000;
    private const ulong OtherAddress = GuestBase + 0x8000;
    // Wide enough that a linear row is the pitch the guest's linear layout aligns to.
    private const uint Width = 64;
    private const uint Height = 2;
    private const ulong ImageBytes = Width * Height * 4;
    private const byte GuestPattern = 0x11;
    private const nint PixelFormatRgba8Unorm = 70;
    private static readonly byte[] ClearedPixel = [0xFF, 0x00, 0x00, 0xFF];

    [Fact]
    public void AClearOutlivesATransferOfAnotherTextureAndBecomesTheNextPassLoadAction()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        _ = host.TakeClearFolding();
        using (host.BeginPreparation())
        {
            var target = rig.Target(TargetAddress);
            var attachment = ((IRenderHost)host).AcquireColorAttachment(in target);
            var other = rig.TextureOf(OtherAddress);
            rig.Clear((nint)attachment.View.Handle);
            Assert.Equal(1, host.PendingClearCount);

            ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.Upload, other);
            Assert.Equal(1, host.PendingClearCount);

            host.BeginRendering(Rig.PassOver(attachment.View));
            Assert.Equal(0, host.PendingClearCount);
            host.EndRendering();
        }

        Assert.Equal((1L, 0L), host.TakeClearFolding());
        AssertCleared(rig.Read(TargetAddress));
    }

    // The newer clear covers both layers, which no pass over the first can perform: it is encoded before the pass. The
    // older one of the first layer alone must not become that pass's load action, over it.
    [Theory]
    [InlineData(0u, 2u, 0L, 2L)]
    // A newer clear of other pixels says nothing about the older one.
    [InlineData(1u, 1u, 1L, 1L)]
    public void AnOlderClearIsNotFoldedOverANewerOneOfTheSamePixels(uint newerLayer, uint newerLayers, long folded, long encoded)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        _ = host.TakeClearFolding();
        using (host.BeginPreparation())
        {
            var target = rig.Target(TargetAddress, layers: 2);
            var attachment = ((IRenderHost)host).AcquireColorAttachment(in target);
            var texture = rig.TextureOf(TargetAddress, layers: 2);
            rig.Clear(texture, new SubresourceRange(0, 1, 0, 1), blue: false);
            rig.Clear(texture, new SubresourceRange(0, 1, newerLayer, newerLayers), blue: true);
            host.BeginRendering(Rig.PassOver(attachment.View));
            Assert.Equal(0, host.PendingClearCount);
            host.EndRendering();
        }

        Assert.Equal((folded, encoded), host.TakeClearFolding());
        byte[] expected = newerLayer == 0 ? [0x00, 0x00, 0xFF, 0xFF] : ClearedPixel;
        Assert.Equal(expected, rig.Read(TargetAddress)[..4]);
    }

    // A draw whose pipeline is still being built may be left out only if no clear waits for its pass. A clear of a depth
    // texture it is not attached to waits for another pass either way.
    [Fact]
    public void AWaitingDepthClearOfAnotherTextureDoesNotKeepADrawFromBeingLeftOut()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.AsynchronousGraphics = true;
        var depth = NewDepthTexture(Device.Value);
        try
        {
            using (host.BeginPreparation())
            {
                var target = rig.Target(TargetAddress);
                var attachment = ((IRenderHost)host).AcquireColorAttachment(in target);
                var state = Rig.PassOver(attachment.View);
                _ = host.TakeLeaveOutCounters();
                ((IMetalImageCacheOwner)host).ClearTextureDepthStencil(
                    depth, Depth32Float, new SubresourceRange(0, 1, 0, 1), Width, Height, 1f, 0, clearDepth: true, clearStencil: false);
                Assert.Equal(1, host.PendingClearCount);
                _ = host.MayLeaveOutWhileCompiling(in state);
                Assert.Equal(0, host.TakeLeaveOutCounters().Clears);

                rig.Clear((nint)attachment.View.Handle);
                Assert.False(host.MayLeaveOutWhileCompiling(in state));
                Assert.Equal(1, host.TakeLeaveOutCounters().Clears);

                host.BeginRendering(in state);
                Assert.Equal(0, host.PendingClearCount);
                host.EndRendering();
            }
        }
        finally
        {
            MetalNative.SendVoid(depth, MetalNative.Selector("release"));
        }

        AssertCleared(rig.Read(TargetAddress));
    }

    private const ulong Depth32Float = 252;

    private static nint NewDepthTexture(nint device)
    {
        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLTextureDescriptor"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setPixelFormat:"), (nuint)Depth32Float);
        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setWidth:"), Width);
        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setHeight:"), Height);
        // MTLStorageModePrivate, MTLTextureUsageRenderTarget.
        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setStorageMode:"), 2);
        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setUsage:"), 4);
        var texture = MetalNative.Send(device, MetalNative.Selector("newTextureWithDescriptor:"), descriptor);
        MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
        Assert.NotEqual(0, texture);
        return texture;
    }

    [Fact]
    public void ATransferOfTheClearedTextureEncodesTheClearFirst()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        _ = host.TakeClearFolding();
        using (host.BeginPreparation())
        {
            var target = rig.Target(TargetAddress);
            var attachment = ((IRenderHost)host).AcquireColorAttachment(in target);
            rig.Clear((nint)attachment.View.Handle);

            // Named by the texture that owns the pixels, not the view the clear was given.
            ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.Writeback, rig.TextureOf(TargetAddress));
            Assert.Equal(0, host.PendingClearCount);
        }

        Assert.Equal((0L, 1L), host.TakeClearFolding());
    }

    [Fact]
    public void ADispatchThatBindsTheClearedTextureEncodesTheClearBeforeItsEncoder()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        _ = host.TakeClearFolding();
        nint view = 0;
        try
        {
            using (host.BeginPreparation())
            {
                var target = rig.Target(TargetAddress);
                var attachment = ((IRenderHost)host).AcquireColorAttachment(in target);
                rig.Clear((nint)attachment.View.Handle);

                // A dispatch that binds only another texture leaves the clear waiting.
                host.NoteUsedResource(rig.TextureOf(OtherAddress), 1);
                Assert.False(host.EnsureComputeEncoder().IsNull);
                Assert.Equal(1, host.PendingClearCount);
            }

            using (host.BeginPreparation())
            {
                // One that samples the cleared pixels through a view of its own sees them
                // cleared: the clear is encoded before the compute encoder opens.
                view = MetalNative.Send(
                    rig.TextureOf(TargetAddress),
                    MetalNative.Selector("newTextureViewWithPixelFormat:"),
                    PixelFormatRgba8Unorm);
                Assert.NotEqual(0, view);
                host.NoteUsedResource(view, 1);
                Assert.False(host.EnsureComputeEncoder().IsNull);
                Assert.Equal(0, host.PendingClearCount);
            }
        }
        finally
        {
            if (view != 0)
            {
                MetalNative.SendVoid(view, MetalNative.Selector("release"));
            }
        }

        Assert.Equal((0L, 1L), host.TakeClearFolding());
        AssertCleared(rig.Read(TargetAddress));
    }

    [Fact]
    public void ACpuReadOfTheClearedBytesSeesTheClear()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        using (host.BeginPreparation())
        {
            var target = rig.Target(TargetAddress);
            var attachment = ((IRenderHost)host).AcquireColorAttachment(in target);
            ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.Upload, rig.TextureOf(OtherAddress));
            rig.Clear((nint)attachment.View.Handle);
            ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.Upload, rig.TextureOf(OtherAddress));
            Assert.Equal(1, host.PendingClearCount);
        }

        AssertCleared(rig.Read(TargetAddress));
        Assert.Equal(0, host.PendingClearCount);
    }

    private static void AssertCleared(byte[] bytes)
    {
        for (var offset = 0; offset < bytes.Length; offset += 4)
        {
            Assert.Equal(ClearedPixel, bytes[offset..(offset + 4)]);
        }
    }

    private sealed class AddressSpace : IGuestAddressSpace
    {
        public ulong ProtectionPageSize => TrackerLayout.PageBytes;
        public bool TryProtect(ulong address, ulong size, GuestPageProtection protection) => true;
        public ulong AllocateAt(ulong desiredAddress, ulong size, bool executable = true, bool allowAlternative = true) => throw new NotSupportedException();
        public bool TryBackFixedRange(ulong address, ulong size, bool executable) => throw new NotSupportedException();
        public bool TryAllocateAtOrAbove(ulong desiredAddress, ulong size, bool executable, ulong alignment, out ulong actualAddress) => throw new NotSupportedException();
        public bool TryEnsureRangeCommitted(ulong address, ulong size) => throw new NotSupportedException();
        public bool TryAllocateGuestMemory(ulong size, ulong alignment, out ulong address) => throw new NotSupportedException();
        public bool TryFreeGuestMemory(ulong address) => throw new NotSupportedException();
    }

    // One page-aligned native block seen as guest memory at GuestBase, read by the CPU
    // and by the GPU through the same bytes.
    private sealed class Backing : IGuestBackedSpace, ICpuMemory, IDisposable
    {
        public const ulong Size = 4 * 1024 * 1024;
        private readonly void* _block = NativeMemory.AlignedAlloc((nuint)Size, 16384);

        public Backing() => NativeMemory.Fill(_block, (nuint)Size, GuestPattern);

        public void Dispose() => NativeMemory.AlignedFree(_block);

        private bool Contains(ulong address, ulong length) => address >= GuestBase && address - GuestBase + length <= Size;

        public bool TryHoldRange(ulong address, ulong size) => false;
        public bool TryHoldRangeAtOrAbove(ulong searchStart, ulong size, ulong alignment, out ulong address) { address = 0; return false; }
        public bool TryMapBacked(ulong address, ulong size, ulong backingOffset, GuestPageProtection protection, out HostViewFailure failure) { failure = HostViewFailure.None; return false; }
        public bool TryUnmapBacked(ulong address, ulong size) => false;
        public bool TryClearBacking(ulong offset, ulong size) => false;
        public bool IsBackedView(ulong address) => Contains(address, 1);
        public bool IsBackedRange(ulong address, ulong size) => Contains(address, size);
        public (ulong Base, ulong Size) BackingAliasRange => ((ulong)_block, Size);

        // Off unless a test turns it on: whether the backing admits an access through its alias, and
        // an address at which one view ends and the next begins, so no alias spans it.
        public bool AliasAccess { get; set; }
        public ulong ViewBoundary { get; set; }

        public bool TryEnterBackingAliasAccess() => AliasAccess;

        // Off unless a test sets it: guest [Start, End) moved to backing bytes Delta further on, as a remap would.
        public (ulong Start, ulong End, ulong Delta) Remap { get; set; }

        // Off unless a test sets it: guest [Start, End) not mapped at all.
        public (ulong Start, ulong End) Unmapped { get; set; }

        // What the views are published as, none unless a test sets it: a test that changes the mapping publishes another.
        public object? Snapshot { get; set; }
        public object? BackingAliasSnapshot => Snapshot;
        public long Resolved { get; private set; }
        public long Asked { get; private set; }

        private bool IsUnmapped(ulong address, ulong size) => address < Unmapped.End && address + size > Unmapped.Start;

        public bool TryResolveBackingAlias(ulong address, ulong size, out ulong alias)
        {
            Resolved++;
            if (IsUnmapped(address, size))
            {
                alias = 0;
                return false;
            }

            var crossesView = ViewBoundary != 0 && address < ViewBoundary && address + size > ViewBoundary;
            alias = Contains(address, size) && !crossesView ? (ulong)_block + (address - GuestBase) : 0;
            if (alias != 0 && address >= Remap.Start && address + size <= Remap.End)
            {
                alias += Remap.Delta;
            }

            return alias != 0;
        }

        public bool TryWriteBacking(ulong address, ReadOnlySpan<byte> data) => TryWrite(address, data);

        public bool TryReadBacking(ulong address, Span<byte> data) => TryRead(address, data);

        public bool TryRead(ulong virtualAddress, Span<byte> destination)
        {
            if (!Contains(virtualAddress, (ulong)destination.Length)) return false;
            new ReadOnlySpan<byte>((byte*)_block + (virtualAddress - GuestBase), destination.Length).CopyTo(destination);
            return true;
        }

        public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source)
        {
            if (!Contains(virtualAddress, (ulong)source.Length)) return false;
            source.CopyTo(new Span<byte>((byte*)_block + (virtualAddress - GuestBase), source.Length));
            return true;
        }

        public bool CanRead(ulong address, ulong size)
        {
            Asked++;
            return Contains(address, size) && !IsUnmapped(address, size);
        }
    }

    private sealed class Rig : IDisposable
    {
        private readonly MetalQueue _queue;
        private readonly AddressSpace _space = new();
        private readonly PageGuard _pages;
        private readonly Backing _backing = new();
        private readonly MetalGpuWorkerRelay _relay = new(static () => { });

        // granuleMegabytes: windows of that many MiB (SHARPEMU_METAL_V2_GRANULE_MB) instead of one over the whole
        // backing, so a range can cross a window edge; tests in this assembly do not run in parallel.
        public Rig(nint device, int granuleMegabytes = 0)
        {
            _queue = MetalQueue.Create(device);
            _pages = new PageGuard(_space);
            const string granule = "SHARPEMU_METAL_V2_GRANULE_MB";
            var configured = Environment.GetEnvironmentVariable(granule);
            if (granuleMegabytes != 0)
            {
                Environment.SetEnvironmentVariable(granule, granuleMegabytes.ToString());
            }

            try
            {
                Host = new MetalRenderHost(device, _queue, _backing, _backing, _pages, _relay);
            }
            finally
            {
                Environment.SetEnvironmentVariable(granule, configured);
            }
        }

        public MetalRenderHost Host { get; }

        public bool AliasAccess { set => _backing.AliasAccess = value; }

        public ulong ViewBoundary { set => _backing.ViewBoundary = value; }

        public (ulong Start, ulong End, ulong Delta) Remap { set => _backing.Remap = value; }

        public (ulong Start, ulong End) Unmapped { set => _backing.Unmapped = value; }

        public object? Snapshot { set => _backing.Snapshot = value; }

        public (long Resolved, long Asked) MappingQueries => (_backing.Resolved, _backing.Asked);

        // The calling thread records from here on, as the GPU worker does.
        public void BindWorker() => _relay.BindCurrentThread();

        public static ImageRequest Request(ulong address, ImageRole role, uint layers = 1)
        {
            var description = ImageDescription.Create();
            description.Data = new GuestSpan(address, ImageBytes * layers);
            description.PixelFormat = GpuFormat.R8G8B8A8Unorm;
            description.GuestFormat = GuestPixelFormat.Bits8_8_8_8UNorm;
            description.Type = GuestImageType.Color2D;
            description.Extent = new GpuExtent3D(Width, Height, 1);
            description.Resources = new SubresourceCount(1, layers);
            description.Pitch = Width;
            description.BytesPerBlock = 4;
            description.Samples = 1;
            description.TileMode = GuestTileMode.Linear;
            description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = ImageBytes * layers, Pitch = Width, Height = Height };
            var view = ImageViewDescription.Default with
            {
                Format = GpuFormat.R8G8B8A8Unorm,
                Type = GpuImageViewType.Type2D,
                Aspect = GpuImageAspect.ColorBit,
                LayerCount = 1,
                Usage = role == ImageRole.ColorTarget ? GpuImageUsage.ColorAttachmentBit : GpuImageUsage.SampledBit,
            };
            return new ImageRequest(description, view, role);
        }

        public ColorTargetState Target(ulong address, uint layers = 1)
        {
            var request = Request(address, ImageRole.ColorTarget, layers);
            var image = Host.ImageCache.FindImage(ref request);
            var resolution = new ColorTargetResolution(
                request, address, ImageBytes, new GpuExtent2D(Width, Height), 0, 0, 1, default, false, false, default);
            return new ColorTargetState(in resolution, 0, image);
        }

        public nint TextureOf(ulong address, uint layers = 1)
        {
            var request = Request(address, ImageRole.Texture, layers);
            var texture = Host.ImageCache.GetImage(Host.ImageCache.FindImage(ref request)).Texture;
            Assert.NotEqual(0, texture);
            return texture;
        }

        public void Clear(nint texture) => Clear(texture, new SubresourceRange(0, 1, 0, 1), blue: false);

        public void Clear(nint texture, SubresourceRange range, bool blue)
        {
            var color = default(GpuClearColor);
            color.Float32_0 = blue ? 0f : 1f;
            color.Float32_2 = blue ? 1f : 0f;
            color.Float32_3 = 1f;
            ((IMetalImageCacheOwner)Host).ClearTextureColor(texture, (ulong)PixelFormatRgba8Unorm, in range, Width, Height, in color);
        }

        public static RenderingState PassOver(GpuImageHandle view)
        {
            var state = new RenderingState { Width = Width, Height = Height, Layers = 1, ColorAttachmentCount = 1, Samples = 1 };
            state.ColorAttachments[0] = new RenderingAttachment(
                view, GpuFormat.R8G8B8A8Unorm,
                0, 0, 0, 0, false, false, false, false, false);
            return state;
        }

        public uint ReadBacking32(ulong address)
        {
            Span<byte> bytes = stackalloc byte[sizeof(uint)];
            Assert.True(_backing.TryReadBacking(address, bytes));
            return System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(bytes);
        }

        public void WriteBacking32(ulong address, uint value)
        {
            Span<byte> bytes = stackalloc byte[sizeof(uint)];
            System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(bytes, value);
            Assert.True(_backing.TryWriteBacking(address, bytes));
        }

        public byte[] Read(ulong address)
        {
            var bytes = new byte[ImageBytes];
            Assert.True(Host.TryReadGuest(address, bytes));
            return bytes;
        }

        public void Dispose()
        {
            Host.ImageCache.StopWatching();
            Host.Dispose();
            _pages.Dispose();
            _backing.Dispose();
            _queue.Release();
        }
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Clear folding is encoded on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
}
