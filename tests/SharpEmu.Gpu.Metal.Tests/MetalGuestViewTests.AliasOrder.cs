// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Command buffers that reach the same guest bytes at different GPU addresses (MetalRenderHost.AliasOrder.cs).
/// </summary>
public sealed unsafe partial class MetalGuestViewTests
{
    // Guest pages 1000 to 1127 lie in one run of the backing: 1 MiB up to the first window cut, 7 MiB behind it.
    private const int RunPiece = 1000;
    private const int RunPieces = 128;
    private const ulong Granule = 32 * Mib;

    private const string BumpWords = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void bump(device uint* words [[buffer(0)]], uint id [[thread_position_in_grid]])
        {
            words[id] = words[id] + 1u;
        }
        """;

    // A sort's passes over keys whose window is another buffer in every command buffer: a range that crosses the window's
    // edge is asked for behind each pass, so the edge moves as the next command buffer begins. No pass may miss a store.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PassesSeeEachOtherAcrossAMovedWindow(bool ordered)
    {
        if (!RequireDevice())
        {
            return;
        }

        const int passes = 160;
        const ulong half = ShmScatteredBacking.Piece / 2;
        using var backing = RunBacking();
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.AliasOrder = ordered;
        var pipeline = Kernel(BumpWords, "bump");
        var keys = RunAddress(0) + 0x1CF60;
        var words = new uint[33 * 1024 / 4];
        Assert.True(backing.TryWrite(keys, MemoryMarshal.AsBytes<uint>(words)));
        var addresses = new HashSet<ulong>();

        for (var pass = 0; pass < passes; pass++)
        {
            // Bindings are made with the command buffer open, as BeginPreparation has it: what they use is pinned in it.
            Assert.True(host.IsRecording);
            var stage = BindStorage(host, (keys, (ulong)words.Length * 4, true));
            Assert.True(host.GuestMemory.IsInPlace(stage.Buffers[0]), $"pass {pass}");
            addresses.Add(stage.Buffers[0].GpuAddress);
            DispatchBump(host, pipeline, stage.Buffers[0], words.Length);
            var edge = RunAddress(16) + ((ulong)pass * half);
            Assert.False(host.GuestMemory.IsInPlace(host.ResolveStorageBuffer(edge - half, 2 * half, written: false)));
            host.FlushCommandBuffer();
        }

        host.FlushAndWaitForGpu();
        MetalNative.SendVoid(pipeline, SelRelease);
        Assert.True(backing.TryRead(keys, MemoryMarshal.AsBytes(words.AsSpan())));
        var wrong = words.Count(static word => word != passes);
        output.WriteLine($"ordered={ordered}: {addresses.Count} addresses, {wrong} of {words.Length} words wrong, orders={host.AliasOrderCounts}");
        Assert.True(addresses.Count > passes / 2);
        if (ordered)
        {
            Assert.Equal(0, wrong);
        }
        else
        {
            Assert.Equal((0L, 0L, 0L), host.AliasOrderCounts);
        }
    }

    // A window an earlier command buffer still uses is not replaced inside this one: the range that would move its edge is staged
    // here, and lies in one window from the next command buffer on, which waits for the earlier one. Once nothing uses the
    // window its edge moves at once, and nothing waits.
    [Fact]
    public void AWindowInUseIsReplacedWhenTheNextCommandBufferBegins()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = RunBacking();
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.AliasOrder = true;
        var memory = host.GuestMemory;
        var across = RunAddress(15);
        const ulong size = 2 * ShmScatteredBacking.Piece;

        var gate = CommitBehindAGate(host, () => _ = BindStorage(host, (RunAddress(2), 4096, true)));
        _ = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
        Assert.False(memory.IsInPlace(host.ResolveStorageBuffer(across, size, written: false)));
        Assert.Equal(1, memory.WindowMovesHeld);
        Assert.Equal((0L, 0L, 0L), host.AliasOrderCounts);
        host.FlushCommandBuffer();

        _ = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
        Assert.True(memory.IsInPlace(host.ResolveStorageBuffer(across, size, written: false)));
        Assert.Equal((1L, 0L, 0L), host.AliasOrderCounts);
        Assert.Equal(1, memory.WindowsReplacedInFlight);
        OpenGate(gate);
        host.FlushAndWaitForGpu();

        _ = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
        Assert.True(memory.IsInPlace(host.ResolveStorageBuffer(RunAddress(16), size, written: false)));
        Assert.Equal((1L, 0L, 0L), host.AliasOrderCounts);
        Assert.Equal(1, memory.WindowMovesHeld);
        host.FlushAndWaitForGpu();
    }

    // A texture over a window keeps the window's buffer: when that one is replaced the image gets a texture over the new one, and
    // the next bind of it finds the new texture. The switch off, it keeps the old. The window is replaced as a command buffer
    // opens: by itself, or for the writeback of another image, which opens one with the image cache's lock held.
    [Theory]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    public void ATextureOverAWindowFollowsIt(bool ordered, bool insideAWriteback)
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = RunBacking();
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.AliasOrder = ordered;
        var sampled = LinearImage(RunAddress(4), ImageRole.Texture);
        nint Bind()
        {
            using var preparation = host.BeginPreparation();
            var image = host.ImageCache.FindImage(ref sampled);
            _ = host.ImageCache.AcquireTextureView(image, in sampled);
            Assert.True(host.ImageCache.GetImage(image).IsWindowLinearView);
            return host.ImageCache.GetImage(image).Texture;
        }

        var before = Bind();
        Assert.Equal(before, Bind());
        if (insideAWriteback)
        {
            // A storage image elsewhere, written by the GPU as far as the cache knows.
            var storage = LinearImage(backing.Base + (300 * ShmScatteredBacking.Piece), ImageRole.StorageImage);
            using var preparation = host.BeginPreparation();
            _ = host.ImageCache.AcquireTextureView(host.ImageCache.FindImage(ref storage), in storage);
        }

        Assert.False(host.GuestMemory.IsInPlace(host.ResolveStorageBuffer(RunAddress(15), 2 * ShmScatteredBacking.Piece, written: false)));
        host.FlushCommandBuffer();
        var (epoch, replaced) = (host.ImageCache.Epochs.Binding, host.GuestMemory.WindowsReplaced);
        if (insideAWriteback)
        {
            Assert.True(host.ImageCache.FlushGpuWrites(backing.Base + (300 * ShmScatteredBacking.Piece), 64, MetalWritebackCause.HostRead));
        }
        else
        {
            Assert.True(host.IsRecording);
        }

        // The new command buffer replaced the window; the texture waits for the next draw or dispatch.
        Assert.True(host.GuestMemory.WindowsReplaced > replaced);
        Assert.Equal(0L, host.ImageCache.WindowViewsRenewed);
        host.BeginPreparation().Dispose();
        Assert.Equal(ordered ? 1L : 0L, host.ImageCache.WindowViewsRenewed);
        if (ordered)
        {
            Assert.True(host.ImageCache.Epochs.Binding > epoch, "memos and tables of the old texture still stand");
        }

        var after = Bind();
        Assert.Equal(ordered, after != before);
        Assert.Equal(after, Bind());
        Assert.Equal(ordered ? 1L : 0L, host.ImageCache.WindowViewsRenewed);
        host.FlushAndWaitForGpu();
    }

    private static ImageRequest LinearImage(ulong address, ImageRole role)
    {
        const uint side = 64;
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(address, side * side * 4);
        description.PixelFormat = GpuFormat.R8G8B8A8Unorm;
        description.GuestFormat = GuestPixelFormat.Bits8_8_8_8UNorm;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(side, side, 1);
        description.Resources = new SubresourceCount(1, 1);
        description.Pitch = side;
        description.BytesPerBlock = 4;
        description.Samples = 1;
        description.TileMode = GuestTileMode.Linear;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = side * side * 4, Pitch = side, Height = side };
        return new ImageRequest(description, ImageViewDescription.Default with
        {
            Format = GpuFormat.R8G8B8A8Unorm,
            Type = GpuImageViewType.Type2D,
            Aspect = GpuImageAspect.ColorBit,
            LayerCount = 1,
            Usage = role == ImageRole.StorageImage ? GpuImageUsage.StorageBit : GpuImageUsage.SampledBit,
        }, role);
    }

    // A view of bytes an earlier command buffer still writes through a window is bound behind it, once per command buffer.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AViewIsBoundBehindTheCommandBufferThatWritesItsBytes(bool ordered)
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.AliasOrder = ordered;
        var gate = CommitBehindAGate(host, () => host.CopyGuestMemory(backing.Base + (32 * piece), backing.Base + (90 * piece), piece, allowHost: false));

        for (var bind = 0; bind < 2; bind++)
        {
            var stage = BindStorage(host, (backing.Base + (30 * piece), 8 * piece, false));
            Assert.True(host.GuestMemory.IsGuestView(stage.Buffers[0].Buffer));
            var counts = host.AliasOrderCounts;
            Assert.Equal(ordered ? 1L : 0L, counts.AtStart + counts.Inside);
        }

        OpenGate(gate);
        host.FlushAndWaitForGpu();
    }

    // The command buffer behind one that stored through a view waits for it.
    [Fact]
    public void TheNextCommandBufferWaitsForStoresThroughAView()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.AliasOrder = true;
        var gate = NewGate(host);
        _ = StoreThroughAViewAndAStagedCopy(host, backing);
        host.CommitAfterWrittenGuestViews();
        var before = host.AliasOrderCounts.AtStart;

        _ = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);

        Assert.Equal(before + 1, host.AliasOrderCounts.AtStart);
        OpenGate(gate);
        host.FlushAndWaitForGpu();
    }

    // Thousands of ordered command buffers, a window replaced for every other one and a view dispatch in between: each label is
    // seen by the CPU and each submission's completion work runs. A label or a wake that is lost is a guest that waits for good.
    [Fact]
    public void LabelsAndCompletionsOfOrderedCommandBuffersAllArrive()
    {
        if (!RequireDevice())
        {
            return;
        }

        const int rounds = 3000;
        const ulong half = ShmScatteredBacking.Piece / 2;
        using var backing = RunBacking();
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.AliasOrder = true;
        var pipeline = Kernel(BumpWords, "bump");
        var label = backing.Base + 0x100;
        var completed = 0;
        for (var round = 1; round <= rounds; round++)
        {
            Assert.True(host.IsRecording);
            var stage = BindStorage(host, (RunAddress(0) + 0x1CF60, 16 * 1024, true));
            DispatchBump(host, pipeline, stage.Buffers[0], (round & 7) == 0 ? 4096 : 64);
            if ((round & 1) == 0)
            {
                // The edge goes to and fro over the last pages before it and the first behind.
                var edge = RunAddress(16) + ((ulong)((round / 2) % 100) * half);
                _ = host.ResolveStorageBuffer(edge - half, 2 * half, written: false);
            }

            if (round % 5 == 0)
            {
                stage = BindStorage(host, (backing.Base + (200 * ShmScatteredBacking.Piece), 5 * Mib, true));
                DispatchBump(host, pipeline, stage.Buffers[0], 64);
                host.CommitAfterWrittenGuestViews();
                Assert.True(host.IsRecording);
            }

            host.Completions.Enqueue(host.SubmissionSerial, () => Interlocked.Increment(ref completed));
            host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write64, 1, label, (ulong)round));
            host.FlushCommandBuffer();
            if (round % 16 == 0 || round == rounds)
            {
                var want = (ulong)round;
                Assert.True(
                    SpinWait.SpinUntil(() => BackingWord(backing, label) >= want && Volatile.Read(ref completed) >= (int)want, 5_000),
                    $"round {round}: label={BackingWord(backing, label)} completions={Volatile.Read(ref completed)} " +
                    $"serial={host.CompletedSerial} orders={host.AliasOrderCounts}");
            }
        }

        host.FlushAndWaitForGpu();
        MetalNative.SendVoid(pipeline, SelRelease);
        output.WriteLine($"{rounds} rounds, orders={host.AliasOrderCounts}, windows replaced={host.GuestMemory.WindowsReplaced}, " +
            $"in flight={host.GuestMemory.WindowsReplacedInFlight}, held={host.GuestMemory.WindowMovesHeld}");
    }

    private static ulong BackingWord(ShmScatteredBacking backing, ulong address)
    {
        Span<byte> bytes = stackalloc byte[8];
        Assert.True(backing.TryRead(address, bytes));
        return BitConverter.ToUInt64(bytes);
    }

    // A large range waits for the submission that still uses the windows it would replace. It may be asked for with the image
    // cache's lock held, and the submission's completion work may be waiting for that lock: the wait is for the GPU alone. A wait
    // for the completion work as well (signalOnly off, as it was) never ends.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AWaitForAWindowDoesNotWaitForWorkThatNeedsTheCacheLock(bool signalOnly)
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = RunBacking();
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.AliasOrder = true;
        if (!signalOnly)
        {
            host.GuestMemory.WaitForSubmission = (serial, _, _) =>
            {
                _ = host.Completions.WaitFor(serial);
                return true;
            };
        }

        var gate = CommitBehindAGate(host, () => _ = BindStorage(host, (RunAddress(2), 4096, true)));
        var ran = false;
        host.Completions.Enqueue(host.SubmissionSerial - 1, () =>
        {
            using var held = host.ImageCache.HoldForReacquire();
            Volatile.Write(ref ran, true);
        });
        Assert.True(host.IsRecording);

        var resolve = Task.Run(() =>
        {
            using var held = host.ImageCache.HoldForReacquire();
            return host.GuestMemory.TryResolveInPlace(RunAddress(15), 5 * Mib, out _);
        });
        Assert.False(resolve.Wait(200), "it did not wait for the submission that uses the window");
        OpenGate(gate);

        if (!signalOnly)
        {
            Assert.False(resolve.Wait(1_000), "the wait for completion work that needs the held lock ended");
            Assert.False(Volatile.Read(ref ran));
            host.Completions.CancelWaits();
            Assert.True(resolve.Wait(5_000));
            host.Completions.ResumeWaits();
            return;
        }

        Assert.True(resolve.Wait(5_000), "the wait for the GPU never ended");
        Assert.True(resolve.Result);
        Assert.Equal((1L, 0L), (host.AliasOrderCounts.OnHost, host.AliasHostWaitsGivenUp));
        Assert.True(SpinWait.SpinUntil(() => Volatile.Read(ref ran), 5_000), "the completion work did not run");
        host.FlushAndWaitForGpu();
    }

    // A GPU that does not get there in time: the range is staged for this command buffer, as a small one is, and a line says so.
    [Fact]
    public void AWaitForAWindowGivesUp()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = RunBacking();
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.AliasOrder = true;
        host.AliasHostWaitMilliseconds = 50;
        var gate = CommitBehindAGate(host, () => _ = BindStorage(host, (RunAddress(2), 4096, true)));
        Assert.True(host.IsRecording);

        Assert.False(host.GuestMemory.TryResolveInPlace(RunAddress(15), 5 * Mib, out _));

        Assert.Equal((1L, 1L), (host.AliasOrderCounts.OnHost, host.AliasHostWaitsGivenUp));
        Assert.Equal(1L, host.GuestMemory.WindowMovesHeld);
        _ = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
        host.FlushCommandBuffer();
        Assert.True(host.IsRecording);
        Assert.True(host.GuestMemory.TryResolveInPlace(RunAddress(15), 5 * Mib, out _));
        OpenGate(gate);
        host.FlushAndWaitForGpu();
    }

    // A command buffer the GPU threw away signals nothing: the one that waits for it runs all the same.
    [Fact]
    public void ACommandBufferBehindAFailedOneStillRuns()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = RunBacking();
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.AliasOrder = true;
        Assert.True(host.IsRecording);
        _ = BindStorage(host, (RunAddress(2), 4096, true));
        Assert.False(host.GuestMemory.IsInPlace(host.ResolveStorageBuffer(RunAddress(15), 2 * ShmScatteredBacking.Piece, written: false)));
        var failed = host.SubmissionSerial;
        host.SubmissionFailureInjection = serial => serial == failed ? MetalCompletionQueue.OutOfMemoryErrorCode : 0;
        host.FlushCommandBuffer();
        _ = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
        var serial = host.SubmissionSerial;
        Assert.Equal((1L, 0L, 0L), host.AliasOrderCounts);
        host.FlushCommandBuffer();
        Assert.False(SpinWait.SpinUntil(() => host.CompletedSerial >= serial, 100), "it did not wait for the failed one");

        // The handler, which the test stands in for, says the first one failed.
        host.Completions.RecordFinished(failed, MetalCompletionQueue.OutOfMemoryErrorCode, "injected");

        Assert.True(SpinWait.SpinUntil(() => host.CompletedSerial >= serial, 10_000), "the command buffer behind the failed one did not complete");
    }

    private static ulong s_runBase;

    private static ulong RunAddress(int piece) => s_runBase + ((ulong)piece * ShmScatteredBacking.Piece);

    private static ShmScatteredBacking RunBacking()
    {
        var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        for (var piece = 0; piece < RunPieces; piece++)
        {
            backing.Remap(RunPiece + piece, Granule - (16 * ShmScatteredBacking.Piece) + ((ulong)piece * ShmScatteredBacking.Piece));
        }

        s_runBase = backing.Base + (RunPiece * ShmScatteredBacking.Piece);
        return backing;
    }

    // The command buffer being recorded waits for a gate before anything it runs.
    private static nint NewGate(MetalRenderHost host)
    {
        var gate = MetalNative.Send(Device.Value, MetalNative.Selector("newSharedEvent"));
        var context = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
        MetalV2Native.SendEventValue(context.CommandBuffer, MetalNative.Selector("encodeWaitForEvent:value:"), gate, 1);
        return gate;
    }

    private static nint CommitBehindAGate(MetalRenderHost host, Action record)
    {
        var gate = NewGate(host);
        record();
        host.FlushCommandBuffer();
        return gate;
    }

    private static void OpenGate(nint gate)
    {
        MetalNative.SendVoid(gate, MetalNative.Selector("setSignaledValue:"), 1);
        MetalNative.SendVoid(gate, SelRelease);
    }

    private static void DispatchBump(MetalRenderHost host, nint pipeline, in MetalGuestRange words, int count)
    {
        var encoder = host.EnsureComputeEncoder();
        MetalNative.SendVoid(encoder, MetalNative.Selector("setComputePipelineState:"), pipeline);
        MetalNative.SendSetBuffer(encoder, MetalNative.Selector("setBuffer:offset:atIndex:"), words.Buffer, (nuint)words.Offset, 0);
        MetalNative.SendDispatch(encoder, MetalNative.Selector("dispatchThreads:threadsPerThreadgroup:"),
            new MtlSize { Width = (nuint)count, Height = 1, Depth = 1 }, new MtlSize { Width = 64, Height = 1, Depth = 1 });
    }
}
