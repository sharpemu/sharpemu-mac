// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A range no window covers whose last GPU write completes while the CPU stages it (MetalRenderHost.PendingBeforeStaging), and
/// what a compute stage may still write once a shader has run away (MetalRenderHost.CapGuardBytes).
/// </summary>
public sealed unsafe partial class MetalGuestViewTests
{
    // Through the ring and through the staged cache, for a shader that stores there and one that only reads. The switch off,
    // the pass works on the bytes from before the write.
    [Theory]
    [InlineData(128 * 1024, true, "First")]
    [InlineData(128 * 1024, false, "First")]
    [InlineData(512 * 1024, true, "First")]
    [InlineData(128 * 1024, true, "Count")]
    [InlineData(128 * 1024, true, "After")]
    [InlineData(128 * 1024, false, "After")]
    [InlineData(512 * 1024, true, "After")]
    public void AStagedRangeHasAWriteThatCompletesWhileTheCpuReadsIt(int size, bool written, string mode)
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x9E3779B1u);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.StagePending = Enum.Parse<MetalRenderHost.StagePendingMode>(mode);
        var address = backing.Base + (30 * piece) + (piece / 2);
        var target = backing.Base + (31 * piece);
        var source = backing.Base + (90 * piece);
        var expected = new byte[size];
        Assert.True(backing.TryRead(address, expected));
        if (mode == "First")
        {
            Assert.True(backing.TryRead(source, expected.AsSpan((int)(target - address), (int)piece)));
        }

        CompleteAWriteWhileTheCpuReads(host, backing, target, source, address, size);
        var stage = BindStorage(host, (address, (ulong)size, written));

        Assert.Null(backing.AfterRead);
        Assert.False(host.GuestMemory.IsInPlace(stage.Buffers[0]));
        Assert.Equal(mode == "After" ? 0L : 1L, host.StagesOvertaken);
        var staged = stage.Buffers[0];
        host.FlushAndWaitForGpu();
        var bytes = new ReadOnlySpan<byte>(
            (byte*)MetalNative.Send(staged.Buffer, MetalNative.Selector("contents")) + staged.Offset, size).ToArray();
        AssertEqualBytes(expected, bytes);
    }

    // The staged source of an image upload is gathered again too.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnUploadHasAWriteThatCompletesWhileTheCpuReadsItsSource(bool pendingFirst)
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        const uint width = 64;
        const uint height = 64;
        const int size = (int)(width * height * 4);
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x3C6EF35Fu);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.StagePending = pendingFirst ? MetalRenderHost.StagePendingMode.First : MetalRenderHost.StagePendingMode.After;
        var address = backing.Base + (50 * piece) - (ulong)(size / 2);
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(address, size);
        description.PixelFormat = GpuFormat.R8G8B8A8Unorm;
        description.GuestFormat = GuestPixelFormat.Bits8_8_8_8UNorm;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(width, height, 1);
        description.Resources = new SubresourceCount(1, 1);
        description.Pitch = width;
        description.BytesPerBlock = 4;
        description.Samples = 1;
        description.TileMode = GuestTileMode.Linear;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = size, Pitch = width, Height = height };
        var view = ImageViewDescription.Default with
        {
            Format = GpuFormat.R8G8B8A8Unorm,
            Type = GpuImageViewType.Type2D,
            Aspect = GpuImageAspect.ColorBit,
            LayerCount = 1,
            Usage = GpuImageUsage.SampledBit,
        };
        var request = new ImageRequest(description, view, ImageRole.Texture);
        _ = host.ImageCache.TakeUploadGathers();

        CompleteAWriteWhileTheCpuReads(host, backing, address, backing.Base + (90 * piece), address, size);
        using (host.BeginPreparation())
        {
            var image = host.ImageCache.FindImage(ref request);
            _ = host.ImageCache.AcquireTextureView(image, in request);
        }

        Assert.Null(backing.AfterRead);
        Assert.Equal(pendingFirst ? 1L : 0L, host.StagesOvertaken);
        Assert.Equal(pendingFirst ? 1L : 0L, host.ImageCache.TakeUploadGathers());
        host.FlushAndWaitForGpu();
    }

    // Once a compute shader has hit the step cap, whether that was reported at a flush or not yet, a compute stage's large
    // written buffer is null; its other buffers, and all of them before, are bound.
    [Theory]
    [InlineData(true, 1UL)]
    [InlineData(false, 1UL)]
    [InlineData(true, 0UL)]
    public void ALargeWrittenBufferIsNullAfterAStepCap(bool reported, ulong guardMib)
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.CapGuardBytes = guardMib * Mib;
        (ulong, ulong, bool)[] buffers = [(backing.Base, 2 * Mib, true), (backing.Base + (100 * piece), 2 * Mib, false), (backing.Base + (200 * piece), piece, true)];

        Assert.All(BindStorage(host, buffers).Buffers, static range => Assert.True(range.IsValid));
        host.FlushAndWaitForGpu();
        host.CapComputeForTest(0x0B62);
        if (reported)
        {
            _ = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
            host.FlushAndWaitForGpu();
        }

        var stage = BindStorage(host, buffers);
        Assert.Equal(guardMib == 0, stage.Buffers[0].IsValid);
        Assert.Equal(guardMib == 0 ? (uint)(2 * Mib) : 0u, stage.BufferLengths[0]);
        Assert.True(stage.Buffers[1].IsValid);
        Assert.True(stage.Buffers[2].IsValid);
        Assert.Equal(guardMib == 0 ? 0L : 1L, host.CapGuardBinds);
        host.FlushAndWaitForGpu();
    }

    // A cap is captured where the host waits for the GPU anyway, before the next work is recorded: the dispatches and writes
    // before it in order, and the capped program's buffers with what lies ahead of the first.
    [Fact]
    public void ACapIsCapturedBehindTheNextWaitOfTheHost()
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x9E3779B1u);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        var directory = Path.Combine(Path.GetTempPath(), $"cap-capture-{Environment.ProcessId}-{Guid.NewGuid():N}");
        host.CapCaptureHash = 0x5AFE;
        host.CapCaptureDirectory = directory;
        try
        {
            var links = backing.Base + (10 * piece) + 0x8000;
            _ = BindStorage(host, (links, 0x1000, false), (links + 0x2000, 0x100, true));
            host.NoteCapCaptureDispatch(0x1234, 'B');
            // The same buffers again: their bytes are written once.
            _ = BindStorage(host, (links, 0x1000, false), (links + 0x2000, 0x100, true));
            host.NoteCapCaptureDispatch(0x1234, '-');
            host.CopyGuestMemory(backing.Base + (40 * piece), backing.Base + (50 * piece), 4096, allowHost: false);
            host.CapComputeForTest(0x5AFE);
            Assert.False(Directory.Exists(directory));

            ((SharpEmu.Libs.Gpu.GpuCommands.ICommandStreamHost)host).SettleGuestBytes(backing.Base + (40 * piece), 4);

            var text = File.ReadAllLines(Path.Combine(directory, "cap-0.txt"));
            Assert.StartsWith("hash=0000000000005AFE invocations=1", text[0], StringComparison.Ordinal);
            Assert.Contains(text, line => line.Contains(" e1234 B ", StringComparison.Ordinal) && line.Contains($" 1w:{links + 0x2000:X}+100/", StringComparison.Ordinal));
            Assert.Equal(2, text.Count(line => line.StartsWith("dump ", StringComparison.Ordinal) && line.Contains(" b0=", StringComparison.Ordinal)));
            Assert.Contains(text, line => line.Contains($" Copy {backing.Base + (40 * piece):X}+1000", StringComparison.Ordinal));
            var expected = new byte[(4 * 0x1000) + 1024];
            Assert.True(backing.TryRead(links + 0x1000 - (ulong)expected.Length, expected));
            AssertEqualBytes(expected, File.ReadAllBytes(Assert.Single(Directory.GetFiles(directory, "*-b0.bin"))));
            Assert.Equal(0x100, new FileInfo(Assert.Single(Directory.GetFiles(directory, "*-b1.bin"))).Length);
        }
        finally
        {
            if (Directory.Exists(directory))
            {
                Directory.Delete(directory, recursive: true);
            }
        }
    }

    // Commits a copy of a page to target that waits for a gate, and opens the gate once the CPU has read [address,
    // address + size): the copy completes before that read returns.
    private static void CompleteAWriteWhileTheCpuReads(
        MetalRenderHost host, ShmScatteredBacking backing, ulong target, ulong source, ulong address, int size)
    {
        var gate = MetalNative.Send(Device.Value, MetalNative.Selector("newSharedEvent"));
        var context = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
        MetalV2Native.SendEventValue(context.CommandBuffer, MetalNative.Selector("encodeWaitForEvent:value:"), gate, 1);
        host.CopyGuestMemory(target, source, Math.Min(ShmScatteredBacking.Piece, (ulong)size), allowHost: false);
        var serial = host.SubmissionSerial;
        host.FlushCommandBuffer();
        Assert.True(host.CompletedSerial < serial);

        backing.AfterRead = (at, length) =>
        {
            if (at != address || length != size)
            {
                return;
            }

            backing.AfterRead = null;
            MetalNative.SendVoid(gate, MetalNative.Selector("setSignaledValue:"), 1);
            Assert.True(SpinWait.SpinUntil(() => host.CompletedSerial >= serial, 10_000), "the committed copy did not complete");
            MetalNative.SendVoid(gate, SelRelease);
        };
    }
}
