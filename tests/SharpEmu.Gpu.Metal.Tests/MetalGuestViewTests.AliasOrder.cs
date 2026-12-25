// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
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
