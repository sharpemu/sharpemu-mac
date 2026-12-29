// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.Tests.Scenes;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Guest memory mapped a 64 KiB page at a time from scattered backing offsets, the way
/// Demon's Souls BatchMaps it: a range is contiguous to the guest and the host but not in
/// the backing, so no window holds it. A read binds a guest view, a no-copy buffer over the
/// guest mapping, whole and without a copy; a write is staged whole, however far past the
/// ring's 64 MiB cap, and its stores reach guest memory; a read behind a write recorded in
/// the same command buffer is staged with that write gathered in, since a view is another
/// GPU address for the bytes and would not see it. The backing here is a real shared-memory
/// object mapped twice, once whole (the canonical alias) and once scattered (the guest).
/// </summary>
public sealed unsafe partial class MetalGuestViewTests(ITestOutputHelper output)
{
    private const ulong Mib = 1024 * 1024;
    private const ulong BackingBytes = 160 * Mib;
    private const ulong ViewBytes = 96 * Mib;
    private const ulong GranuleBytes = 4 * Mib;
    private const ulong MaxWindowBytes = 128 * Mib;

    private static readonly nint SelNewFence = MetalNative.Selector("newFence");
    private static readonly nint SelRelease = MetalNative.Selector("release");

    // A read of the whole scattered range is one guest view: the bytes the GPU reads are the
    // guest's, page for page, nothing goes through the ring, and only the submission that
    // bound the view names it.
    [Fact]
    public void AScatteredRangePastTheRingCapIsReadWholeThroughAGuestView()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x9E3779B1u);
        using var harness = new MetalTransferHarness(Device.Value);
        using var memory = Memory(backing);

        harness.Begin();
        memory.BeginSubmission(1, 0);
        Assert.False(memory.TryResolveInPlace(backing.Base, ViewBytes, out _));
        Assert.True(memory.MayUseGuestView(ViewBytes));
        Assert.True(memory.TryResolveGuestView(backing.Base, ViewBytes, out var view), $"Guest-view counters: {memory.GuestViewCounts}");
        Assert.Equal(ViewBytes, view.Size);
        // A view is named per submission (the list the encoders or the command buffer's set name) unless every
        // window and view joins the queue set (SHARPEMU_METAL_V2_RESIDENCY_SET=1).
        if (memory.Residency != MetalGuestMemory.ResidencyMode.WholeSet)
        {
            Assert.Contains(view.Buffer, memory.ResidentBuffers.ToArray());
        }

        // Under the split the queue set holds the host's own buffers only: a view in it would be wired for every
        // command buffer, which is what the split exists to avoid.
        if (memory.Residency == MetalGuestMemory.ResidencyMode.Split)
        {
            Assert.False(MetalNative.SendBool(memory.ResidencySet, MetalNative.Selector("containsAllocation:"), view.Buffer),
                "the view joined the queue set under the split");
        }

        var copy = harness.Buffer(ViewBytes);
        var blit = harness.CommandBuffer.BlitEncoder();
        blit.CopyBuffer(view.Buffer, (nuint)view.Offset, copy, 0, (nuint)ViewBytes);
        blit.EndEncoding();
        harness.Submit();

        AssertGuestBytes(backing, backing.Base, harness.Read(copy, 0, ViewBytes));
        Assert.Equal(0UL, memory.RingFallbacks);
        Assert.Equal(0UL, memory.OversizedStaged);

        // A smaller binding inside it reuses the view; the next submission names it only if it binds it.
        memory.BeginSubmission(2, 1);
        Assert.DoesNotContain(view.Buffer, memory.ResidentBuffers.ToArray());
        Assert.True(memory.TryResolveGuestView(backing.Base + 3 * ShmScatteredBacking.Piece, 8 * Mib, out var inner), $"Guest-view counters: {memory.GuestViewCounts}");
        Assert.Equal(view.Buffer, inner.Buffer);
        Assert.Equal(3 * ShmScatteredBacking.Piece, inner.Offset);
        Assert.Equal(1L, memory.GuestViewCounts.Created);
    }

    // A written binding of the same range is staged whole - not its first 64 MiB - and what
    // the GPU stores into the copy lands in every scattered page of guest memory.
    [Fact]
    public void AScatteredRangePastTheRingCapIsStagedWholeAndItsStoresReachGuestMemory()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x9E3779B1u);
        using var harness = new MetalTransferHarness(Device.Value);
        using var memory = Memory(backing);
        var staged = new MetalStagedStorage(memory);

        harness.Begin();
        memory.BeginSubmission(1, 0);
        var copy = memory.Stage(backing.Base, ViewBytes);
        Assert.True(copy.IsValid);
        Assert.Equal(ViewBytes, copy.Size);
        Assert.False(memory.IsInPlace(copy));
        Assert.Equal(1UL, memory.OversizedStaged);
        Assert.Equal((uint)ViewBytes, MetalRenderHost.BoundBufferBytes(ViewBytes, copy));
        staged.Add(backing.Base, ViewBytes, copy, memory.Duplicate(copy), written: true);

        // The shader's stores: a pattern over every byte of the copy.
        var stores = MetalTileOracle.Pattern((int)ViewBytes, 0xC0FFEE);
        var source = harness.Buffer(stores);
        var fence = MetalNative.Send(Device.Value, SelNewFence);
        var store = harness.CommandBuffer.BlitEncoder();
        store.CopyBuffer(source, 0, copy.Buffer, (nuint)copy.Offset, (nuint)ViewBytes);
        store.UpdateFence(fence);
        store.EndEncoding();
        staged.Arm();
        var wait = harness.CommandBuffer.BlitEncoder();
        wait.WaitForFence(fence);
        wait.EndEncoding();
        Assert.Equal([(backing.Base, ViewBytes)], staged.EncodeWritebacks(harness.CommandBuffer));
        staged.MarkWrittenBack();
        harness.Submit();
        MetalNative.SendVoid(fence, SelRelease);

        var bytes = new byte[ViewBytes];
        Assert.True(backing.TryRead(backing.Base, bytes));
        AssertEqualBytes(stores, bytes);
    }

    // A large written range is staged by the GPU alone: the copy and its pristine twin are both
    // filled from the windows over the range's scattered runs, the CPU copies none of it, and
    // what the shader stores into the copy still reaches every scattered page. A range with a
    // page no window covers is left to the CPU.
    [Fact]
    public void AWrittenScatteredRangeIsStagedOnTheGpuAndItsStoresReachGuestMemory()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x2468ACE1u);
        using var harness = new MetalTransferHarness(Device.Value);
        using var memory = Memory(backing);
        var staged = new MetalStagedStorage(memory);

        harness.Begin();
        memory.BeginSubmission(1, 0);
        var copy = memory.ReserveWholeStaging(backing.Base, ViewBytes);
        var pristine = memory.Allocate(ViewBytes, 256, out _);
        Assert.True(copy.IsValid);
        Assert.Equal(ViewBytes, copy.Size);
        Assert.Equal(1UL, memory.OversizedStaged);
        Assert.True(staged.TryEncodeWholeGather(harness.CommandBuffer, backing.Base, copy, pristine));
        var tail = memory.Allocate(2 * ShmScatteredBacking.Piece, 256, out _);
        Assert.False(staged.TryEncodeWholeGather(
            harness.CommandBuffer, backing.Base + ViewBytes - ShmScatteredBacking.Piece, tail, tail));
        harness.Submit();
        AssertGuestBytes(backing, backing.Base, harness.Read(copy.Buffer, copy.Offset, ViewBytes));
        AssertGuestBytes(backing, backing.Base, harness.Read(pristine.Buffer, pristine.Offset, ViewBytes));

        harness.Begin();
        staged.Add(backing.Base, ViewBytes, copy, pristine, written: true);
        var stores = MetalTileOracle.Pattern((int)ViewBytes, 0xBEEF);
        var source = harness.Buffer(stores);
        var fence = MetalNative.Send(Device.Value, SelNewFence);
        var store = harness.CommandBuffer.BlitEncoder();
        store.CopyBuffer(source, 0, copy.Buffer, (nuint)copy.Offset, (nuint)ViewBytes);
        store.UpdateFence(fence);
        store.EndEncoding();
        staged.Arm();
        var wait = harness.CommandBuffer.BlitEncoder();
        wait.WaitForFence(fence);
        wait.EndEncoding();
        Assert.Equal([(backing.Base, ViewBytes)], staged.EncodeWritebacks(harness.CommandBuffer));
        staged.MarkWrittenBack();
        harness.Submit();
        MetalNative.SendVoid(fence, SelRelease);

        var bytes = new byte[ViewBytes];
        Assert.True(backing.TryRead(backing.Base, bytes));
        AssertEqualBytes(stores, bytes);
    }

    // Inside one command buffer a guest view would not see a write made through a window,
    // so a read of bytes this command buffer already wrote is staged with the write gathered
    // in, and sees it. The next command buffer reads the same bytes through a view.
    [Fact]
    public void AReadBehindAWriteInTheSameCommandBufferIsStagedAndSeesIt()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x9E3779B1u);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        const ulong piece = ShmScatteredBacking.Piece;
        var address = backing.Base + (piece / 2);
        const ulong size = 1 * Mib;

        // One page of the range is written on the GPU, from a page outside it.
        var source = backing.Base + ViewBytes - piece;
        backing.TryWrite(source, Enumerable.Repeat((byte)0xAB, (int)piece).ToArray());
        var expected = new byte[size];
        Assert.True(backing.TryRead(address, expected));
        Array.Fill(expected, (byte)0xAB, (int)(piece / 2), (int)piece);
        var serial = host.SubmissionSerial;
        host.CopyGuestMemory(backing.Base + piece, source, piece, allowHost: false);

        // The GPU reads the binding in the same command buffer, after the write.
        using var harness = new MetalTransferHarness(Device.Value);
        var behind = host.ObtainBuffer(address, size, isWritten: false);
        Assert.False(host.GuestMemory.IsGuestView((nint)behind.Handle));
        var read = CopyOnHost(host, harness, behind, size);
        Assert.Equal(serial, host.SubmissionSerial);
        host.FlushAndWaitForGpu();
        AssertEqualBytes(expected, harness.Read(read, 0, size));

        var after = host.ObtainBuffer(address, size, isWritten: false);
        Assert.True(host.GuestMemory.IsGuestView((nint)after.Handle));
        read = CopyOnHost(host, harness, after, size);
        host.FlushAndWaitForGpu();
        AssertEqualBytes(expected, harness.Read(read, 0, size));
    }

    // A written scattered range bound with no encoder open has its pristine twin copied by the
    // GPU from the staged copy, cached or in the ring, and the twin holds the staged bytes.
    [Fact]
    public void AWrittenScatteredRangeBoundBetweenPassesHasItsPristineTwinCopiedOnTheGpu()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x2545F491u);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        var before = host.GpuPristines;
        var expectedSnapshots = MetalRenderHost.GpuPristine ? 1 : 0;

        const ulong cachedSize = 1 * Mib;
        var cachedAddress = backing.Base + (ShmScatteredBacking.Piece / 2);
        var cached = host.ResolveStorageBuffer(cachedAddress, cachedSize, written: true);
        Assert.True(cached.IsValid);
        Assert.Equal(before + expectedSnapshots, host.GpuPristines);

        const ulong ringSize = 128 * 1024;
        var ringAddress = backing.Base + (8 * Mib) + (ShmScatteredBacking.Piece / 2);
        var ring = host.ResolveStorageBuffer(ringAddress, ringSize, written: true);
        Assert.True(ring.IsValid);
        Assert.Equal(before + (2 * expectedSnapshots), host.GpuPristines);
        host.FlushAndWaitForGpu();

        var expected = new byte[cachedSize];
        Assert.True(backing.TryRead(cachedAddress, expected));
        var cache = host.ImageCache.StagedRanges!;
        Assert.True(cache.Acquire(cachedAddress, cachedSize, written: true, host.SubmissionSerial,
            host.SubmissionSerial - 1, out var entry));
        AssertEqualBytes(expected, new ReadOnlySpan<byte>((void*)entry!.StagingBuffer!.Contents, (int)cachedSize).ToArray());
        AssertEqualBytes(expected, new ReadOnlySpan<byte>((void*)entry.PristineBuffer!.Contents, (int)cachedSize).ToArray());
    }

    // A blit from a binding into a new shared buffer, recorded in the host's command buffer
    // the way its own transfers are.
    private static nint CopyOnHost(MetalRenderHost host, MetalTransferHarness harness, BufferBinding binding, ulong size)
    {
        var destination = harness.Buffer(size);
        var context = ((IMetalImageCacheOwner)host).BeginTransfer(MetalTransferCause.GuestCopy);
        var blit = context.CommandBuffer.BlitEncoder();
        blit.CopyBuffer((nint)binding.Handle, (nuint)binding.Offset, destination, 0, (nuint)size);
        blit.EndEncoding();
        return destination;
    }

    // Scattered reads cost no staging: each binds a view, and neither the staged-range cache
    // nor the ring holds a byte of them.
    [Fact]
    public void ScatteredReadsLeaveTheStagedCacheAndTheRingEmpty()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x12345678u);
        using var rig = new HostRig(Device.Value, backing);
        var host = rig.Host;
        var stagedBefore = host.ImageCache.StagedRanges?.CacheBytes ?? 0;
        var ringBefore = host.GuestMemory.RingFallbackBytes;

        const ulong size = 4 * Mib;
        for (var offset = 0UL; offset + size <= ViewBytes; offset += size)
        {
            var binding = host.ObtainBuffer(backing.Base + offset + 4096, size - 8192, isWritten: false);
            Assert.True(host.GuestMemory.IsGuestView((nint)binding.Handle));
        }

        host.FlushAndWaitForGpu();
        Assert.Equal(stagedBefore, host.ImageCache.StagedRanges?.CacheBytes ?? 0);
        Assert.Equal(ringBefore, host.GuestMemory.RingFallbackBytes);
        Assert.True(host.GuestMemory.GuestViewCounts.Bytes <= ViewBytes);
    }

    // A view keeps the pages it was made over, so an unmap drops it, and a bind after the
    // guest maps other backing there reads the new pages through a new view.
    [Fact]
    public void AnUnmapDropsTheViewAndTheNextBindReadsTheNewMapping()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x9E3779B1u);
        using var harness = new MetalTransferHarness(Device.Value);
        using var memory = Memory(backing);
        const ulong size = 2 * Mib;

        memory.BeginSubmission(1, 0);
        Assert.True(memory.TryResolveGuestView(backing.Base, size, out var first), $"Guest-view counters: {memory.GuestViewCounts}");

        memory.OnGuestUnmap(backing.Base + ShmScatteredBacking.Piece, ShmScatteredBacking.Piece);
        backing.Remap(1, BackingBytes - ShmScatteredBacking.Piece);
        Assert.Equal(1L, memory.GuestViewCounts.Invalidated);

        Assert.True(memory.TryResolveGuestView(backing.Base, size, out var second), $"Guest-view counters: {memory.GuestViewCounts}");
        Assert.NotEqual(first.Buffer, second.Buffer);
        Assert.Equal(2L, memory.GuestViewCounts.Created);
        var expected = new byte[size];
        Assert.True(backing.TryRead(backing.Base, expected));
        Assert.Equal(expected, CopyOut(harness, second.Buffer, second.Offset, size));

        // The dropped view's buffer goes once the submission that bound it has completed.
        memory.NoteCompleted(1);
        Assert.Equal(1L, memory.GuestViewCounts.Released);
    }

    // A guest page is read-only while a CPU store to it is watched, and a page the guest may not touch is not even that. A
    // no-copy buffer takes the protection of the pages it is made over, one page for all of them and for as long as it
    // lives, so a view over the guest's own mapping dropped every store of the GPU without an error.
    // Both kinds of view: pages put together from many runs of the backing, and one run used in the alias itself.
    [Theory]
    [InlineData(ShmScatteredBacking.ProtRead, 5, false)]
    [InlineData(ShmScatteredBacking.ProtNone, 5, false)]
    [InlineData(ShmScatteredBacking.ProtRead, 0, false)]
    [InlineData(ShmScatteredBacking.ProtRead, 5, true)]
    [InlineData(ShmScatteredBacking.ProtNone, 0, true)]
    public void StoresThroughAViewMadeWhileAGuestPageWasProtectedReachGuestMemory(int protection, int piece, bool oneRun)
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x9E3779B1u);
        using var harness = new MetalTransferHarness(Device.Value);
        using var memory = Memory(backing);
        const ulong size = 4 * Mib;
        var stores = MetalTileOracle.Pattern((int)size, 0xC0FFEE);
        var source = harness.Buffer(stores);

        if (oneRun)
        {
            for (var next = 0; next < (int)(size / ShmScatteredBacking.Piece); next++)
            {
                backing.Remap(next, (ulong)next * ShmScatteredBacking.Piece);
            }
        }

        harness.Begin();
        memory.BeginSubmission(1, 0);
        backing.Protect(piece, protection);
        Assert.True(memory.TryResolveGuestView(backing.Base, size, out var view), $"Guest-view counters: {memory.GuestViewCounts}");
        Assert.Equal(oneRun ? 1L : (long)(size / ShmScatteredBacking.Piece), memory.GuestViewCreateCost.Runs);
        var store = harness.CommandBuffer.BlitEncoder();
        store.CopyBuffer(source, 0, view.Buffer, (nuint)view.Offset, (nuint)size);
        store.EndEncoding();
        harness.Submit();

        backing.Protect(piece, ShmScatteredBacking.ProtRead | ShmScatteredBacking.ProtWrite);
        var bytes = new byte[size];
        Assert.True(backing.TryRead(backing.Base, bytes));
        AssertEqualBytes(stores, bytes);
    }

    // The guest frees memory once its own view of the GPU says the work is done, which can be ahead of the GPU here. The
    // unmap ahead of the release drops the view, but its buffer is still read, so the pages must stay until the submission
    // has completed.
    [Fact]
    public void TheBackingUnderAViewIsNotEmptiedBeforeTheSubmissionsThatBoundItComplete()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        using var memory = Memory(backing);
        const ulong size = 2 * Mib;
        var inside = backing.BackingOffsetOf(backing.Base + (7 * ShmScatteredBacking.Piece));
        var outside = backing.BackingOffsetOf(backing.Base + size);

        memory.BeginSubmission(1, 0);
        Assert.False(memory.GpuMayReadBacking(inside, ShmScatteredBacking.Piece));
        Assert.True(memory.TryResolveGuestView(backing.Base, size, out _), $"Guest-view counters: {memory.GuestViewCounts}");
        Assert.True(memory.GpuMayReadBacking(inside, ShmScatteredBacking.Piece));
        Assert.False(memory.GpuMayReadBacking(outside, ShmScatteredBacking.Piece));

        memory.OnGuestUnmap(backing.Base, size);
        Assert.Equal(1L, memory.GuestViewCounts.Invalidated);
        Assert.True(memory.GpuMayReadBacking(inside, ShmScatteredBacking.Piece));

        memory.NoteCompleted(1);
        Assert.False(memory.GpuMayReadBacking(inside, ShmScatteredBacking.Piece));
    }

    // A page with no run of the backing behind it cannot be in a view; the range around it is left to staging.
    [Fact]
    public void ARangeWithAPageOutsideTheBackingGetsNoView()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        using var memory = Memory(backing);
        backing.Unback(9);
        memory.BeginSubmission(1, 0);
        Assert.False(memory.TryResolveGuestView(backing.Base, 2 * Mib, out _));
        Assert.True(memory.TryResolveGuestView(backing.Base + (10 * ShmScatteredBacking.Piece), 2 * Mib, out _));
        Assert.Equal(1L, memory.GuestViewCounts.Unbacked);
    }

    // The host unmaps of a streamed range follow while the GPU worker runs on: a bind behind the notice of the unmap and
    // ahead of the unmap itself makes a view over the old pages. The mapping that follows has to drop it.
    [Fact]
    public void AViewMadeBetweenTheNoticeOfAnUnmapAndTheUnmapGoesWhenTheRangeIsMappedAgain()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new ShmScatteredBacking(BackingBytes, ViewBytes);
        backing.FillAliasPattern(0x9E3779B1u);
        using var harness = new MetalTransferHarness(Device.Value);
        using var memory = Memory(backing);
        const ulong size = 2 * Mib;
        var piece = backing.Base + ShmScatteredBacking.Piece;

        memory.BeginSubmission(1, 0);
        memory.OnGuestUnmap(piece, ShmScatteredBacking.Piece);
        Assert.True(memory.TryResolveGuestView(backing.Base, size, out var early), $"Guest-view counters: {memory.GuestViewCounts}");
        backing.Remap(1, BackingBytes - ShmScatteredBacking.Piece);
        memory.OnGuestMapped(piece, ShmScatteredBacking.Piece);
        Assert.Equal(1L, memory.GuestViewCounts.Invalidated);

        Assert.True(memory.TryResolveGuestView(backing.Base, size, out var behind), $"Guest-view counters: {memory.GuestViewCounts}");
        Assert.NotEqual(early.Buffer, behind.Buffer);
        var expected = new byte[size];
        Assert.True(backing.TryRead(backing.Base, expected));
        Assert.Equal(expected, CopyOut(harness, behind.Buffer, behind.Offset, size));
    }

    // The staged-range cache holds at most its budget, which is a quarter of what it was.
    [Fact]
    public void TheStagedRangeCacheStaysWithinItsBudget()
    {
        Assert.True(MetalStagedRangeCache.DefaultBudgetBytes <= 256 * Mib);
        var cache = new MetalStagedRangeCache(new CountingBackend(), MetalStagedRangeCache.DefaultBudgetBytes);
        var serial = 1UL;
        for (var address = 0x10_0000_0000UL; address < 0x10_0000_0000UL + 2048 * Mib; address += 64 * Mib)
        {
            cache.Acquire(address, MetalStagedRangeCache.MaxBytes, written: false, serial, serial - 1, out _);
            Assert.True(cache.CacheBytes <= MetalStagedRangeCache.DefaultBudgetBytes);
            serial++;
        }

        Assert.True(cache.TakeCounters().Evictions > 0);
    }

    private sealed class CountingBackend : IStagedRangeBackend
    {
        private nint _next = 0x1000;

        public (nint Handle, nint Contents, ulong GpuAddress) CreateBuffer(ulong capacity)
        {
            _next += 0x10;
            return (_next, 0, (ulong)_next);
        }

        public void ReleaseBuffer(nint handle)
        {
        }

        public void AddWatch(ulong address, ulong size)
        {
        }

        public void RemoveWatch(ulong address, ulong size)
        {
        }
    }

    private static MetalGuestMemory Memory(ShmScatteredBacking backing) =>
        new(Device.Value, backing, backing, GranuleBytes, MaxWindowBytes);

    private static byte[] CopyOut(MetalTransferHarness harness, nint buffer, ulong offset, ulong size)
    {
        harness.Begin();
        var copy = harness.Buffer(size);
        var blit = harness.CommandBuffer.BlitEncoder();
        blit.CopyBuffer(buffer, (nuint)offset, copy, 0, (nuint)size);
        blit.EndEncoding();
        harness.Submit();
        return harness.Read(copy, 0, size);
    }

    // What the guest reads at each page is the backing page it is mapped from.
    private static void AssertGuestBytes(ShmScatteredBacking backing, ulong address, byte[] actual)
    {
        var expected = new byte[actual.Length];
        Assert.True(backing.TryRead(address, expected));
        Assert.Equal(backing.AliasBytes(backing.BackingOffsetOf(address), 64), expected.AsSpan(0, 64).ToArray());
        AssertEqualBytes(expected, actual);
    }

    private static void AssertEqualBytes(byte[] expected, byte[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var common = expected.AsSpan().CommonPrefixLength(actual);
        Assert.True(common == expected.Length, $"bytes differ first at 0x{common:X}");
    }

    private sealed class HostRig : IDisposable
    {
        private readonly MetalQueue _queue;
        private readonly PageGuard _pages = new(new SceneAddressSpace());

        public HostRig(nint device, ShmScatteredBacking backing)
        {
            _queue = MetalQueue.Create(device);
            Host = new MetalRenderHost(device, _queue, backing, backing, _pages, new MetalGpuWorkerRelay(static () => { }));
        }

        public MetalRenderHost Host { get; }

        public void Dispose()
        {
            Host.ImageCache.StopWatching();
            Host.Dispose();
            _pages.Dispose();
            _queue.Release();
        }
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Guest views run on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
}

/// <summary>
/// A shared-memory backing mapped whole once (the alias the windows slice) and once more as
/// guest memory, 64 KiB pages each from a scattered backing offset, at the host address the
/// guest sees it at, as backed views are.
/// </summary>
internal sealed unsafe class ShmScatteredBacking : IGuestBackedSpace, ICpuMemory, IDisposable
{
    public const ulong Piece = 64 * 1024;

    public const int ProtNone = 0;
    public const int ProtRead = 1;
    public const int ProtWrite = 2;
    private const int MapShared = 0x1;
    private const int MapPrivate = 0x2;
    private const int MapFixed = 0x10;
    private const int MapAnon = 0x1000;
    private const int ORdWr = 0x2;
    private const int OCreat = 0x200;
    private const int OExcl = 0x800;
    private static int s_count;

    private readonly int _descriptor;
    private readonly nint _alias;
    private readonly nint _viewReservation;
    private readonly ulong _backingBytes;
    private readonly ulong _viewBytes;
    private readonly ulong[] _offsets;
    private readonly HashSet<ulong> _unbacked = [];

    public ShmScatteredBacking(ulong backingBytes, ulong viewBytes)
    {
        _backingBytes = backingBytes;
        _viewBytes = viewBytes;
        var name = $"/se-gv-{Environment.ProcessId}-{Interlocked.Increment(ref s_count)}";
        _descriptor = shm_open(name, ORdWr | OCreat | OExcl, 0x180);
        if (_descriptor < 0)
        {
            throw new InvalidOperationException($"shm_open failed: errno={Marshal.GetLastPInvokeError()}");
        }

        shm_unlink(name);
        if (ftruncate(_descriptor, (long)backingBytes) != 0)
        {
            throw new InvalidOperationException($"ftruncate failed: errno={Marshal.GetLastPInvokeError()}");
        }

        _alias = mmap(0, (nuint)backingBytes, ProtRead | ProtWrite, MapShared, _descriptor, 0);
        // Rosetta mmap may return a 4 KiB boundary, while Metal's no-copy view
        // requires 16 KiB. Keep an extra piece reserved and align inside our own
        // reservation, so rounding a view down never reaches before its mapping.
        _viewReservation = mmap(0, (nuint)(viewBytes + Piece), ProtNone, MapPrivate | MapAnon, -1, 0);
        if (_alias == -1 || _viewReservation == -1)
        {
            throw new InvalidOperationException("mmap failed.");
        }
        Base = ((ulong)_viewReservation + Piece - 1) & ~(Piece - 1);

        var pieces = viewBytes / Piece;
        var backingPieces = backingBytes / Piece;
        _offsets = new ulong[pieces];
        for (var piece = 0UL; piece < pieces; piece++)
        {
            // 7919 is prime to the piece count, so no two pages share a backing page and no two
            // neighbours are neighbours in the backing.
            Remap((int)piece, (piece * 7919 + 13) % backingPieces * Piece);
        }
    }

    /// <summary>Where the guest sees the scattered pages; the host maps them at the same address.</summary>
    public ulong Base { get; }

    /// <summary>Maps one guest page from another backing offset, as a guest unmap and BatchMap would.</summary>
    public void Remap(int piece, ulong backingOffset)
    {
        var address = (nint)(Base + ((ulong)piece * Piece));
        if (mmap(address, (nuint)Piece, ProtRead | ProtWrite, MapShared | MapFixed, _descriptor, (long)backingOffset) != address)
        {
            throw new InvalidOperationException($"mmap of a guest page failed: errno={Marshal.GetLastPInvokeError()}");
        }

        _offsets[piece] = backingOffset;
    }

    /// <summary>Protects one guest page, as a write watch or the guest does; the alias stays as it is.</summary>
    public void Protect(int piece, int protection)
    {
        if (mprotect((nint)(Base + ((ulong)piece * Piece)), (nuint)Piece, protection) != 0)
        {
            throw new InvalidOperationException($"mprotect of a guest page failed: errno={Marshal.GetLastPInvokeError()}");
        }
    }

    /// <summary>Takes one guest page out of the backing: the CPU still reads and writes it, no window can hold it.</summary>
    public void Unback(int piece) => _unbacked.Add((ulong)piece);

    /// <summary>Fills the backing through the alias with a word pattern that differs everywhere.</summary>
    public void FillAliasPattern(uint seed)
    {
        var words = new Span<uint>((void*)_alias, checked((int)(_backingBytes / 4)));
        for (var index = 0; index < words.Length; index++)
        {
            words[index] = (uint)index * seed + 0x5A5A5A5Au;
        }
    }

    public byte[] AliasBytes(ulong offset, int length) =>
        new ReadOnlySpan<byte>((byte*)_alias + offset, length).ToArray();

    public ulong BackingOffsetOf(ulong address) =>
        _offsets[(address - Base) / Piece] + ((address - Base) % Piece);

    public void Dispose()
    {
        munmap(_viewReservation, (nuint)(_viewBytes + Piece));
        munmap(_alias, (nuint)_backingBytes);
        close(_descriptor);
    }

    private bool Contains(ulong address, ulong size) =>
        size != 0 && address >= Base && address - Base <= _viewBytes && size <= _viewBytes - (address - Base);

    public bool TryHoldRange(ulong address, ulong size) => false;
    public bool TryHoldRangeAtOrAbove(ulong searchStart, ulong size, ulong alignment, out ulong address) { address = 0; return false; }
    public bool TryMapBacked(ulong address, ulong size, ulong backingOffset, GuestPageProtection protection, out HostViewFailure failure) { failure = HostViewFailure.None; return false; }
    public bool TryUnmapBacked(ulong address, ulong size) => false;
    public bool TryClearBacking(ulong offset, ulong size) => false;
    public bool IsBackedView(ulong address) => Contains(address, 1);
    public bool IsBackedRange(ulong address, ulong size) => Contains(address, size);
    public (ulong Base, ulong Size) BackingAliasRange => ((ulong)_alias, _backingBytes);

    // One alias address only for pages that are neighbours in the backing too.
    public bool TryResolveBackingAlias(ulong address, ulong size, out ulong alias)
    {
        alias = 0;
        if (!Contains(address, size))
        {
            return false;
        }

        var first = (address - Base) / Piece;
        var last = (address + size - 1 - Base) / Piece;
        if (_unbacked.Contains(last))
        {
            return false;
        }

        for (var piece = first; piece < last; piece++)
        {
            if (_unbacked.Contains(piece) || _offsets[piece + 1] != _offsets[piece] + Piece)
            {
                return false;
            }
        }

        alias = (ulong)_alias + BackingOffsetOf(address);
        return true;
    }

    public bool TryResolveBackedHostView(ulong address, ulong size, out ulong host)
    {
        host = Contains(address, size) ? address : 0;
        return host != 0;
    }

    public bool TryWriteBacking(ulong address, ReadOnlySpan<byte> data) => TryWrite(address, data);

    public bool TryReadBacking(ulong address, Span<byte> data) => TryRead(address, data);

    public bool TryRead(ulong virtualAddress, Span<byte> destination)
    {
        if (!Contains(virtualAddress, (ulong)destination.Length))
        {
            return false;
        }

        new ReadOnlySpan<byte>((void*)virtualAddress, destination.Length).CopyTo(destination);
        AfterRead?.Invoke(virtualAddress, destination.Length);
        return true;
    }

    /// <summary>Runs once a read has its bytes, as what the GPU does in the meantime would.</summary>
    public Action<ulong, int>? AfterRead { get; set; }

    public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source)
    {
        if (!Contains(virtualAddress, (ulong)source.Length))
        {
            return false;
        }

        source.CopyTo(new Span<byte>((void*)virtualAddress, source.Length));
        return true;
    }

    public bool CanRead(ulong address, ulong size) => Contains(address, size);

    [DllImport("libc", SetLastError = true)]
    private static extern nint mmap(nint address, nuint length, int protection, int flags, int descriptor, long offset);

    [DllImport("libc", SetLastError = true)]
    private static extern int mprotect(nint address, nuint length, int protection);

    [DllImport("libc", SetLastError = true)]
    private static extern int munmap(nint address, nuint length);

    [DllImport("libc", SetLastError = true)]
    private static extern int ftruncate(int descriptor, long length);

    [DllImport("libc", SetLastError = true)]
    private static extern int close(int descriptor);

    [DllImport("libc", SetLastError = true)]
    private static extern int shm_open(string name, int flags, int mode);

    [DllImport("libc", SetLastError = true)]
    private static extern int shm_unlink(string name);
}
