// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The storage bindings of one stage whose ranges overlap in memory no window covers (MetalRenderHost.SharedStaging.cs).
/// </summary>
public sealed unsafe partial class MetalGuestViewTests
{
    private const ulong NodeBytes = 64;
    private const uint FinishedChild = 0x1E;

    // One title's BVH refit (0xFB51A489D861EB4A): a node's word 3 holds its parent link over the count of
    // children not done yet. One buffer, 12 bytes into the nodes, counts it down; the last child stores the node's
    // children over it through the nodes' own buffer.
    private const string FinishNodes = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void finish(device atomic_uint* nodes [[buffer(0)]], device atomic_uint* counts [[buffer(1)]],
            constant uint& count [[buffer(2)]], uint id [[thread_position_in_grid]])
        {
            if (id >= count)
            {
                return;
            }

            uint word = id * 16u;
            if ((atomic_fetch_sub_explicit(counts + word, 4u, memory_order_relaxed) & 7u) == 4u)
            {
                uint child = (id & 1u) != 0u ? 0x1Eu : (((0x5C4u + id) << 3) | 5u);
                atomic_store_explicit(nodes + word + 3u, child, memory_order_relaxed);
            }
        }
        """;

    // In the ring, in the staged cache and in a written guest view. With a copy for each range (the switch off) the count's
    // byte goes back over the finished link's: the low byte of the parent link stays under the new child, as the BVHs the
    // game's rays walked out of had it.
    [Theory]
    [InlineData(128 * 1024UL, true)]
    [InlineData(128 * 1024UL, false)]
    [InlineData(512 * 1024UL, true)]
    [InlineData(512 * 1024UL, false)]
    [InlineData(5 * Mib, true)]
    public void AStoreOverACountKeptThroughAnotherBufferLands(ulong size, bool shared)
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.SharedStaging = shared;
        var address = backing.Base + (5 * ShmScatteredBacking.Piece) + (ShmScatteredBacking.Piece / 2);
        var count = (uint)(size / NodeBytes);
        var nodes = new uint[size / 4];
        for (var node = 0u; node < count; node++)
        {
            nodes[(node * 16) + 3] = Link(node) | 4;
        }

        Assert.True(backing.TryWrite(address, MemoryMarshal.AsBytes<uint>(nodes)));

        // The counter's last record ends 12 bytes past the nodes, as the guest's V#s have it.
        var stage = BindStorage(host, (address, size, true), (address + 12, size, true));

        Assert.Equal(shared ? 1L : 0L, host.SharedStagingCounts.Spans);
        Assert.Equal(shared, stage.Buffers[0].Buffer == stage.Buffers[1].Buffer && stage.Buffers[1].Offset == stage.Buffers[0].Offset + 12);
        Assert.Equal(size, stage.Buffers[1].Size);
        DispatchFinish(host, stage.Buffers[0], stage.Buffers[1], count);
        host.ArmStagedStoresForTest();
        host.FlushAndWaitForGpu();

        Assert.True(backing.TryRead(address, MemoryMarshal.AsBytes(nodes.AsSpan())));
        for (var node = 0u; node < count; node++)
        {
            var child = (node & 1) != 0 ? FinishedChild : ((0x5C4u + node) << 3) | 5;
            var expected = shared ? child : (child & ~0xFFu) | (Link(node) & 0xFF);
            Assert.True(expected == nodes[(node * 16) + 3], $"node {node}: 0x{nodes[(node * 16) + 3]:X8}, expected 0x{expected:X8}");
        }
    }

    // A read-only range among the written ones is a part of the same copy; one elsewhere keeps its own binding, and the next
    // stage plans its own spans.
    [Fact]
    public void AReadOnlyRangeInsideWhatTheStageWritesIsAPartOfItsCopy()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x9E3779B1u);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.SharedStaging = true;
        const ulong piece = ShmScatteredBacking.Piece;
        var address = backing.Base + (9 * piece);

        // The first range the stage binds is only read and lies whole in one window; the written one crosses out of it.
        var stage = BindStorage(host,
            (address + 256, 1024, false), (address, 3 * piece, true), (address + (3 * piece) - 64, piece, false), (address + (20 * piece), 64, false));

        Assert.Equal((1L, 3L, 0L), host.SharedStagingCounts);
        var written = stage.Buffers[1];
        Assert.False(host.GuestMemory.IsInPlace(written));
        Assert.Equal(written with { Offset = written.Offset + 256, Size = 1024, GpuAddress = written.GpuAddress + 256 }, stage.Buffers[0]);
        Assert.Equal(written.Buffer, stage.Buffers[2].Buffer);
        Assert.Equal(written.Offset + (3 * piece) - 64, stage.Buffers[2].Offset);
        Assert.True(host.GuestMemory.IsInPlace(stage.Buffers[3]));
        Assert.Equal(1024u, stage.BufferLengths[0]);

        stage = BindStorage(host, (address + (30 * piece), 1024, true), (address + 256, 1024, false));
        Assert.Equal(1L, host.SharedStagingCounts.Spans);
        Assert.True(host.GuestMemory.IsInPlace(stage.Buffers[0]));
        Assert.True(host.GuestMemory.IsInPlace(stage.Buffers[1]));
        host.FlushAndWaitForGpu();
    }

    // Where a window covers what the stage writes nothing is staged for it, also when a range it only reads runs out of the
    // window.
    [Fact]
    public void OverlappingRangesWithWindowsStayInPlace()
    {
        if (!RequireDevice())
        {
            return;
        }

        const ulong piece = ShmScatteredBacking.Piece;
        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        for (var page = 0; page < 4; page++)
        {
            backing.Remap(100 + page, (BackingBytes / 2) + ((ulong)page * piece));
        }

        backing.FillAliasPattern(0x2545F491u);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.SharedStaging = true;
        var address = backing.Base + (100 * piece);

        var stage = BindStorage(host, (address, 4 * piece, true), (address + 12, 4 * piece - 12, true));
        Assert.All(stage.Buffers, range => Assert.True(host.GuestMemory.IsInPlace(range)));
        Assert.Equal(stage.Buffers[0].GpuAddress + 12, stage.Buffers[1].GpuAddress);

        stage = BindStorage(host, (address + (3 * piece), 1024, true), (address + (3 * piece), 2 * piece, false));
        Assert.True(host.GuestMemory.IsInPlace(stage.Buffers[0]));
        Assert.False(host.GuestMemory.IsInPlace(stage.Buffers[1]));
        Assert.Equal((0L, 0L, 0L), host.SharedStagingCounts);
        host.FlushAndWaitForGpu();
    }

    // A dispatch that stores through a written guest view and into a staged copy too: the commit behind it carries both. Left
    // to the next command buffer (the switch off), the copy's stores are not in guest memory when that commit completes.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void StoresStagedBesideAWrittenViewLandWithItsCommandBuffer(bool withView)
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.ViewCommitStores = withView;
        var (counts, count) = StoreThroughAViewAndAStagedCopy(host, backing);
        var serial = host.SubmissionSerial;

        host.CommitAfterWrittenGuestViews();
        host.ArmStagedStoresForTest();

        Assert.True(SpinWait.SpinUntil(() => host.CompletedSerial >= serial, 10_000), "the committed dispatch did not complete");
        Assert.Equal(withView ? 0u : 4u, CountOf(backing, counts, 5) & 7);
        Assert.Equal(withView ? 1L : 0L, host.ViewCommitStoreCount);
        // Nothing is recorded behind the commit, so a wait for the GPU does not bring them either; the next work does.
        host.FlushAndWaitForGpu();
        Assert.Equal(withView ? 0u : 4u, CountOf(backing, counts, 5) & 7);
        _ = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
        host.FlushAndWaitForGpu();
        for (var node = 0u; node < count; node++)
        {
            Assert.Equal(Link(node), CountOf(backing, counts, node));
        }
    }

    // The writeback the next command buffer makes still waits on the GPU when the one that filled the ring copy is done: the
    // ring is not handed out again under it, or guest memory gets whatever was put there.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARingCopyIsKeptUntilItsWritebackHasRun(bool withView)
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.ViewCommitStores = withView;
        var (counts, count) = StoreThroughAViewAndAStagedCopy(host, backing);
        var first = host.SubmissionSerial;
        host.CommitAfterWrittenGuestViews();
        Assert.True(SpinWait.SpinUntil(() => host.CompletedSerial >= first, 10_000), "the committed dispatch did not complete");

        // The next command buffer waits for a gate ahead of everything it runs.
        var gate = MetalNative.Send(Device.Value, MetalNative.Selector("newSharedEvent"));
        var context = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
        MetalV2Native.SendEventValue(context.CommandBuffer, MetalNative.Selector("encodeWaitForEvent:value:"), gate, 1);
        host.ArmStagedStoresForTest();
        host.FlushCommandBuffer();

        // The one after it takes ring memory and fills it, as staging a draw's buffers does.
        _ = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
        host.GuestMemory.FillRingsForTest();
        for (var index = 0; index < 4; index++)
        {
            _ = host.GuestMemory.Allocate(2 * Mib, 256, out var bytes);
            var random = new Random(index);
            random.NextBytes(bytes);
        }

        MetalNative.SendVoid(gate, MetalNative.Selector("setSignaledValue:"), 1);
        host.FlushAndWaitForGpu();
        MetalNative.SendVoid(gate, SelRelease);
        for (var node = 0u; node < count; node++)
        {
            Assert.True(Link(node) == CountOf(backing, counts, node), $"count {node}: 0x{CountOf(backing, counts, node):X8}");
        }
    }

    // The guest unmaps memory a copy the GPU has not run yet writes: the copy lands before the views go. Left alone (the
    // switch off) it is still owed, and would land in whatever the backing bytes hold by then. Memory beside it waits for nothing.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnUnmapWaitsForWritesStillOwedToItsBytes(bool waits)
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x9E3779B1u);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.UnmapWait = waits;
        const ulong piece = ShmScatteredBacking.Piece;
        var address = backing.Base + (20 * piece);
        var before = host.UnmapCounts;
        host.CopyGuestMemory(address + 256, backing.Base + (70 * piece), 4096, allowHost: false);
        var serial = host.SubmissionSerial;
        var owner = (IMetalImageCacheOwner)host;

        owner.BeforeGuestUnmap(address + (4 * piece), piece);
        Assert.Equal((before.Seen + 1, before.Owed, before.Waited), host.UnmapCounts);
        Assert.Equal(serial, host.SubmissionSerial);

        owner.BeforeGuestUnmap(address, piece);
        Assert.Equal((before.Seen + 2, before.Owed + 1, before.Waited + (waits ? 1 : 0)), host.UnmapCounts);
        Assert.Equal(waits, host.CompletedSerial >= serial);
        host.FlushAndWaitForGpu();
    }

    // The write the unmap is owed belongs to a submission already committed: it waits for that one and leaves the work
    // recorded since open, as a guest that unmaps right after it saw its fence expects.
    [Fact]
    public void AnUnmapOwedACommittedWriteLeavesTheOpenSubmissionAlone()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x9E3779B1u);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        host.UnmapWait = true;
        const ulong piece = ShmScatteredBacking.Piece;
        var address = backing.Base + (20 * piece);
        var gate = MetalNative.Send(Device.Value, MetalNative.Selector("newSharedEvent"));
        try
        {
            var context = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
            MetalV2Native.SendEventValue(context.CommandBuffer, MetalNative.Selector("encodeWaitForEvent:value:"), gate, 1);
            host.CopyGuestMemory(address, backing.Base + (70 * piece), 4096, allowHost: false);
            var written = host.SubmissionSerial;
            host.FlushCommandBuffer();
            host.CopyGuestMemory(backing.Base + (30 * piece), backing.Base + (72 * piece), 4096, allowHost: false);
            var open = host.SubmissionSerial;
            Assert.NotEqual(written, open);
            var before = host.UnmapCounts;
            var release = new Thread(() =>
            {
                Thread.Sleep(50);
                MetalNative.SendVoid(gate, MetalNative.Selector("setSignaledValue:"), 1);
            });
            release.Start();

            ((IMetalImageCacheOwner)host).BeforeGuestUnmap(address, piece);
            release.Join();
            Assert.Equal((before.Seen + 1, before.Owed + 1, before.Waited + 1), host.UnmapCounts);
            Assert.True(host.CompletedSerial >= written);
            Assert.Equal(open, host.SubmissionSerial);
            host.FlushAndWaitForGpu();
        }
        finally
        {
            MetalNative.SendVoid(gate, SelRelease);
        }
    }

    // name: bindings (start, size, w or r) -> the spans.
    [Theory]
    [InlineData("the same bytes 12 further on", "0:100:w c:100:w", "0-10c")]
    [InlineData("apart", "0:100:w 100:100:w", "")]
    [InlineData("a read inside", "0:100:w 40:10:r", "0-100")]
    [InlineData("a read across the end", "0:100:w c0:100:r", "0-1c0")]
    [InlineData("a read before both", "100:100:w 180:100:w 40:100:r", "40-280")]
    [InlineData("a small read joins two", "0:100:w 200:100:w 80:200:r", "0-300")]
    [InlineData("a large read stays out", "0:100:w c0:100000:r", "")]
    [InlineData("a large read inside", "0:300000:w 1000:200000:r", "0-300000")]
    [InlineData("a large read stays out of two", "0:100:w c:100:w c0:100000:r", "0-10c")]
    [InlineData("reads alone", "0:100:r 40:100:r", "")]
    [InlineData("a third written range joins two", "0:100:w 200:100:w 80:200:w", "0-300")]
    [InlineData("two spans", "0:100:w 80:100:w 1000:10:w 1008:10:r", "0-180 1000-1018")]
    [InlineData("one range twice", "0:100:w 0:100:r", "0-100")]
    public void TheSpansOfAStage(string name, string bindings, string expected)
    {
        var list = bindings.Split(' ').Select(static text => text.Split(':')).Select(static part => new MetalRenderHost.StorageSpanBinding(
            GuestAddress(part[0]), Convert.ToUInt64(part[1], 16), part[2] == "w")).ToList();
        var spans = new List<MetalRenderHost.StorageSpan> { new() { Start = 1, End = 2 } };

        MetalRenderHost.PlanStorageSpans(list, spans);

        Assert.True(expected == string.Join(' ', spans.OrderBy(static span => span.Start)
            .Select(static span => $"{span.Start - 0x10000:x}-{span.End - 0x10000:x}")), name);
    }

    // A dispatch over 5 MiB of nodes no window covers, through a written view, and their counters, 128 KiB that cross pieces of
    // the backing elsewhere, through a ring copy: it counts each node's 4 down to 0.
    private static (ulong Counts, uint Count) StoreThroughAViewAndAStagedCopy(MetalRenderHost host, ShmScatteredBacking backing)
    {
        const ulong nodeBytes = 5 * Mib;
        const ulong countBytes = 128 * 1024;
        var nodes = backing.Base + (200 * ShmScatteredBacking.Piece);
        var counts = backing.Base + (5 * ShmScatteredBacking.Piece) + (ShmScatteredBacking.Piece / 2);
        var words = new uint[countBytes / 4];
        for (var node = 0u; node < words.Length / 16; node++)
        {
            words[node * 16] = Link(node) | 4;
        }

        Assert.True(backing.TryWrite(counts, MemoryMarshal.AsBytes<uint>(words)));
        var stage = BindStorage(host, (nodes, nodeBytes, true), (counts, countBytes, true));
        Assert.True(host.GuestMemory.IsGuestView(stage.Buffers[0].Buffer));
        Assert.False(host.GuestMemory.IsGuestView(stage.Buffers[1].Buffer));
        Assert.False(host.GuestMemory.IsInPlace(stage.Buffers[1]));
        DispatchFinish(host, stage.Buffers[0], stage.Buffers[1], (uint)words.Length / 16);
        return (counts, (uint)words.Length / 16);
    }

    private static uint CountOf(ShmScatteredBacking backing, ulong counts, uint node)
    {
        Span<byte> bytes = stackalloc byte[4];
        Assert.True(backing.TryRead(counts + (node * NodeBytes), bytes));
        return BitConverter.ToUInt32(bytes);
    }

    private static ulong GuestAddress(string offset) => 0x10000 + Convert.ToUInt64(offset, 16);

    private static uint Link(uint node) => ((node & 3) << 30) | ((4 + node) << 3);

    // A compute stage of these storage buffers, bound as the host binds a dispatch's.
    private static MetalRenderHost.MetalStageBindings BindStorage(
        MetalRenderHost host, params (ulong Address, ulong Size, bool Written)[] buffers)
    {
        var info = new ShaderResourceInfo
        {
            Buffers = buffers.Select(static buffer => new BufferResource { Read = true, Written = buffer.Written }).ToList(),
        };
        var snapshot = new ResourceSnapshot
        {
            Buffers = buffers.Select(static buffer => new[] { (uint)buffer.Address, (uint)(buffer.Address >> 32), (uint)buffer.Size, 0u }).ToArray(),
        };
        var program = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute, Hash = 0x5AFE, Bindings = new BindingLayout(), Resources = new SpecializedResourceInfo { Info = info },
        };
        var stage = new MetalRenderHost.MetalStageBindings
        {
            Program = program,
            Plan = host.PlanOf(program),
            StageResources = new ShaderStageResources(program, snapshot),
            Buffers = new MetalGuestRange[buffers.Length],
            BufferLengths = new uint[buffers.Length],
            BufferCount = buffers.Length,
        };
        host.BindStorageBuffers(stage, info, snapshot);
        return stage;
    }

    private static void DispatchFinish(MetalRenderHost host, in MetalGuestRange nodes, in MetalGuestRange counts, uint count)
    {
        var pipeline = Kernel(FinishNodes, "finish");
        var encoder = host.EnsureComputeEncoder();
        MetalNative.SendVoid(encoder, MetalNative.Selector("setComputePipelineState:"), pipeline);
        var setBuffer = MetalNative.Selector("setBuffer:offset:atIndex:");
        MetalNative.SendSetBuffer(encoder, setBuffer, nodes.Buffer, (nuint)nodes.Offset, 0);
        MetalNative.SendSetBuffer(encoder, setBuffer, counts.Buffer, (nuint)counts.Offset, 1);
        MetalNative.SendSetBytes(encoder, MetalNative.Selector("setBytes:length:atIndex:"), (nint)(&count), sizeof(uint), 2);
        MetalNative.SendDispatch(encoder, MetalNative.Selector("dispatchThreadgroups:threadsPerThreadgroup:"),
            new MtlSize { Width = (count + 63) / 64, Height = 1, Depth = 1 }, new MtlSize { Width = 64, Height = 1, Depth = 1 });
        MetalNative.SendVoid(pipeline, SelRelease);
    }

    private static nint Kernel(string source, string function)
    {
        var options = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLCompileOptions"), MetalNative.Selector("alloc")), MetalNative.Selector("init"));
        MetalNative.ApplyMslCompileOptions(options);
        nint error = 0;
        var library = MetalNative.Send(Device.Value, MetalNative.Selector("newLibraryWithSource:options:error:"),
            MetalNative.NsString(source), options, ref error);
        MetalNative.SendVoid(options, SelRelease);
        Assert.True(library != 0, MetalNative.DescribeError(error));
        var entry = MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString(function));
        error = 0;
        var pipeline = MetalNative.Send(Device.Value, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), entry, ref error);
        Assert.True(pipeline != 0, MetalNative.DescribeError(error));
        MetalNative.SendVoid(entry, SelRelease);
        MetalNative.SendVoid(library, SelRelease);
        return pipeline;
    }
}
