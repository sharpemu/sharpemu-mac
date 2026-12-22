// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;

namespace SharpEmu.GpuSplit.Tests;

/// <summary>
/// The GPU process's store for one image at the start of a page, kept as the Metal image cache
/// keeps its images (MetalImageCache.PendingWritebacks.cs): a render makes it GPU-modified, a
/// writeback is recorded under the lock (the image's claim ends, the writeback's begins) and lands
/// later, a managed write's call writes the image back or waits for the writeback before the write
/// lands, and the write's record marks the image stale (dropping the GPU's bytes if it is still
/// GPU-modified then). The pending summary is published as the lock is let go.
/// </summary>
internal sealed unsafe class WritebackImageStore : IGuestImageStore
{
    public const ulong ImageBytes = 2048;
    // What a render changes; the rest of the image keeps what the last reload read.
    public const int GpuBytes = 1024;

    private readonly object _gate = new();
    private readonly byte[] _texture = new byte[ImageBytes];
    private readonly ManualResetEventSlim _landed = new(true);
    private IPendingWritebackPages? _pending;
    private ulong _address;
    private bool _modified;
    private bool _stale = true;
    private bool _inFlight;
    private int _precise;
    private int _landedWrites;
    private int _lostGpuBytes;

    public int PreciseCalls => Volatile.Read(ref _precise);

    public int LandedWrites => Volatile.Read(ref _landedWrites);

    public int LostGpuBytes => Volatile.Read(ref _lostGpuBytes);

    /// <summary>Spins between the image's claim ending and its writeback's beginning, to widen that gap.</summary>
    public int GapSpins { get; set; }

    public void Attach(ulong address, IPendingWritebackPages pending)
    {
        _address = address;
        _pending = pending;
        pending.Activate();
    }

    public void Render(byte value)
    {
        lock (_gate)
        {
            if (_stale)
            {
                new ReadOnlySpan<byte>((void*)_address, (int)ImageBytes).CopyTo(_texture);
                _stale = false;
            }

            if (!_modified)
            {
                _pending!.Add(_address, ImageBytes);
                _modified = true;
            }

            _texture.AsSpan(0, GpuBytes).Fill(value);
            _pending!.Publish();
        }
    }

    /// <summary>The bytes the writeback will store, or null when the image holds nothing to write back.</summary>
    public byte[]? RecordWriteback()
    {
        lock (_gate)
        {
            byte[]? snapshot = null;
            if (_modified)
            {
                snapshot = (byte[])_texture.Clone();
                _modified = false;
                _pending!.Remove(_address, ImageBytes);
                Thread.SpinWait(GapSpins);
                _pending.Add(_address, ImageBytes);
                _inFlight = true;
                _landed.Reset();
            }

            _pending!.Publish();
            return snapshot;
        }
    }

    public void LandWriteback(byte[] snapshot)
    {
        snapshot.CopyTo(new Span<byte>((void*)_address, (int)ImageBytes));
        lock (_gate)
        {
            _inFlight = false;
            _pending!.Remove(_address, ImageBytes);
            _pending.Publish();
            _landed.Set();
        }
    }

    public bool MarkPreciseCpuWrite(ulong address, ulong size)
    {
        Interlocked.Increment(ref _precise);
        while (true)
        {
            // As the Metal cache waits (MetalImageCache.WritebackFence.cs): no longer than the calling thread may.
            if (!_landed.Wait(GuestWriteWait.Limit(int.MaxValue)))
            {
                if (GuestWriteWait.EndsNow())
                {
                    return false;
                }

                continue;
            }

            lock (_gate)
            {
                if (_inFlight)
                {
                    continue;
                }

                if (_modified)
                {
                    _texture.CopyTo(new Span<byte>((void*)_address, (int)ImageBytes));
                    _modified = false;
                    _pending!.Remove(_address, ImageBytes);
                }

                _stale = true;
                _pending!.Publish();
                return true;
            }
        }
    }

    public bool MarkCpuWriteLanded(ulong address, ulong size)
    {
        Interlocked.Increment(ref _landedWrites);
        lock (_gate)
        {
            if (_modified)
            {
                // The write is in guest memory already: nothing may go under it, so the GPU's bytes are lost.
                Interlocked.Increment(ref _lostGpuBytes);
                _modified = false;
                _pending!.Remove(_address, ImageBytes);
            }

            _stale = true;
            _pending!.Publish();
            return true;
        }
    }

    public bool MarkCpuWrite(ulong address, ulong size) => false;

    public void Unregister(ulong address, ulong size)
    {
    }
}

[Collection(SplitCollection.Name)]
public sealed unsafe class SplitPendingWritebackTests
{
    private const GuestPageProtection ReadWrite = InProcessSplit.ReadWrite;

    private static InProcessSplit Start(WritebackImageStore store, out ulong image)
    {
        var split = new InProcessSplit(gpuStore: store);
        image = split.Guest.Address;
        split.GuestMemory.Register(image, SharedGuestMemory.ViewBytes, ReadWrite);
        var page = image;
        var watcher = new Thread(() => split.GpuMemory.Pages.AddWatch(page, 0x1000, blockReads: false));
        watcher.Start();
        Assert.True(watcher.Join(10_000));
        var pending = ((IPendingWritebackSource)split.Environment!.AddressSpace).PendingWritebacks;
        Assert.NotNull(pending);
        store.Attach(image, pending);
        return split;
    }

    // A managed write the way PhysicalVirtualMemory makes one.
    private static void ManagedWrite(InProcessSplit split, ulong address, ulong value)
    {
        Assert.True(split.GuestMemory.MarkCpuWrite(address, 8));
        *(ulong*)address = value;
        split.GuestMemory.MarkCpuWriteLanded(address, 8);
    }

    /// <summary>
    /// As many writes as the GPU process has call threads wait for a writeback that is not even committed: its worker
    /// may be parked in a bracket, and the call that ends the bracket needs one of those threads. The waits give their
    /// threads back after a bounded time, so another call is answered; the guest announces each write again, and none
    /// lands before the writeback has.
    /// </summary>
    [MacOSFact]
    public void WritesWaitingForAWritebackDoNotKeepTheCallThreads()
    {
        var store = new WritebackImageStore();
        using var split = Start(store, out var image);
        store.Render(0x6B);
        var snapshot = store.RecordWriteback()!;
        var slots = image + (ulong)WritebackImageStore.GpuBytes;
        var writers = Enumerable.Range(0, split.CallThreads).Select(index => Task.Factory.StartNew(
            () => ManagedWrite(split, slots + ((ulong)index * 8), (ulong)index + 1), TaskCreationOptions.LongRunning)).ToArray();
        Wait.Until(() => store.PreciseCalls >= writers.Length, "every write's first call");

        var other = Task.Factory.StartNew(() => split.Session.Backend.SubmitDone(null!), TaskCreationOptions.LongRunning);
        Assert.True(other.Wait(20_000), "another call was not answered while the writes waited");
        Wait.Until(() => store.PreciseCalls >= 2 * writers.Length, "the writes' second calls");
        Assert.DoesNotContain(writers, static writer => writer.IsCompleted);

        store.LandWriteback(snapshot);
        Assert.True(Task.WaitAll(writers, 20_000));
        for (var index = 0; index < writers.Length; index++)
        {
            Assert.Equal((ulong)index + 1, *(ulong*)(slots + ((ulong)index * 8)));
        }

        Assert.True(new ReadOnlySpan<byte>((void*)image, WritebackImageStore.GpuBytes).IndexOfAnyExcept((byte)0x6B) < 0);
        Assert.Equal(0, store.LostGpuBytes);
    }

    /// <summary>
    /// The GPU process sees a new, short wait each time the guest announces a write again, so no stall report there ever
    /// covers the whole one. The guest reports it, once however long it goes on.
    /// </summary>
    [MacOSFact]
    public void AWriteThatWaitsLongForAWritebackIsReportedOnceByTheGuest()
    {
        var store = new WritebackImageStore();
        using var split = Start(store, out var image);
        var savedBound = RemoteImageStore.WriteWaitReportMilliseconds;
        // Out of reach, then passed at once: which call is the reported one does not depend on how fast the calls come.
        RemoteImageStore.WriteWaitReportMilliseconds = int.MaxValue;
        try
        {
            store.Render(0x6B);
            var snapshot = store.RecordWriteback()!;
            var slot = image + (ulong)WritebackImageStore.GpuBytes;
            var reported = RemoteImageStore.WriteWaitsReported;
            var writer = Task.Factory.StartNew(() => ManagedWrite(split, slot, 7), TaskCreationOptions.LongRunning);
            Wait.Until(() => store.PreciseCalls >= 2, "the write's second call");
            Assert.Equal(reported, RemoteImageStore.WriteWaitsReported);
            RemoteImageStore.WriteWaitReportMilliseconds = 1;
            Wait.Until(() => store.PreciseCalls >= 5, "the write's fifth call");
            Assert.Equal(reported + 1, RemoteImageStore.WriteWaitsReported);
            Assert.False(writer.IsCompleted);

            store.LandWriteback(snapshot);
            Assert.True(writer.Wait(10_000));
            Assert.Equal(7UL, *(ulong*)slot);
            Assert.Equal(reported + 1, RemoteImageStore.WriteWaitsReported);
        }
        finally
        {
            RemoteImageStore.WriteWaitReportMilliseconds = savedBound;
        }
    }

    [MacOSFact]
    public void AWatchedWriteCallsOnlyWhereTheGpuHoldsBytesGuestMemoryLacks()
    {
        var store = new WritebackImageStore();
        using var split = Start(store, out var image);
        var slot = image + (ulong)WritebackImageStore.GpuBytes;

        // Watched, nothing GPU-written: no call, and the records invalidate the image.
        ManagedWrite(split, slot, 1);
        Wait.Until(() => store.LandedWrites >= 1, "the write's record");
        Assert.Equal(0, store.PreciseCalls);
        // Direct fixture renders bypass the worker's ordered command stream. Drain
        // both CPU-write records before creating the next generation of GPU bytes.
        Assert.Equal(IdleOutcome.Completed, split.Session.Backend.SubmitDone(null!));

        // GPU-written: the call writes the image back before the write lands over its page.
        store.Render(0x5A);
        ManagedWrite(split, slot, 2);
        Assert.Equal(1, store.PreciseCalls);
        Assert.True(new ReadOnlySpan<byte>((void*)image, WritebackImageStore.GpuBytes).IndexOfAnyExcept((byte)0x5A) < 0);
        Assert.Equal(2UL, *(ulong*)slot);
        Assert.Equal(IdleOutcome.Completed, split.Session.Backend.SubmitDone(null!));

        // A recorded writeback not landed yet: the call waits for it.
        store.Render(0x6B);
        var snapshot = store.RecordWriteback()!;
        // A dedicated thread, and the landing only once its call has reached the store: a pool task
        // on a busy host can start after the landing, when nothing is pending and no call is due.
        var writer = Task.Factory.StartNew(() => ManagedWrite(split, slot, 3), TaskCreationOptions.LongRunning);
        Wait.Until(() => store.PreciseCalls >= 2, "the write's call");
        Assert.False(writer.Wait(100));
        store.LandWriteback(snapshot);
        Assert.True(writer.Wait(10_000));
        Assert.Equal(2, store.PreciseCalls);
        Assert.Equal(3UL, *(ulong*)slot);

        // Landed and published: no call again.
        ManagedWrite(split, slot, 4);
        _ = split.Session.Backend.SubmitDone(null!);
        Assert.Equal(2, store.PreciseCalls);
        Assert.Equal(0, store.LostGpuBytes);
    }

    // CPU writes racing a GPU writeback into the same image: neither side's bytes may be lost.
    [MacOSFact]
    public void ManagedWritesRacingAWritebackLoseNeitherTheGpusBytesNorTheirOwn()
    {
        const int Rounds = 1500;
        var store = new WritebackImageStore { GapSpins = 2_000 };
        using var split = Start(store, out var image);
        var random = new Random(18);
        for (var round = 1; round <= Rounds; round++)
        {
            var value = (byte)(round % 251 + 1);
            var slot = image + (ulong)WritebackImageStore.GpuBytes + (ulong)(round % 128) * 8;
            var cpuValue = 0xC0DE_0000_0000UL | (uint)round;
            store.Render(value);
            var gpuDelay = random.Next(0, 4_000);
            var landDelay = random.Next(0, 4_000);
            var cpuDelay = random.Next(0, 6_000);
            using var go = new ManualResetEventSlim();
            var gpu = Task.Run(() =>
            {
                go.Wait();
                Thread.SpinWait(gpuDelay);
                if (store.RecordWriteback() is { } snapshot)
                {
                    Thread.SpinWait(landDelay);
                    store.LandWriteback(snapshot);
                }
            });
            var cpu = Task.Run(() =>
            {
                go.Wait();
                Thread.SpinWait(cpuDelay);
                ManagedWrite(split, slot, cpuValue);
            });
            go.Set();
            Assert.True(Task.WaitAll([gpu, cpu], 10_000));
            _ = split.Session.Backend.SubmitDone(null!);

            Assert.Equal(cpuValue, *(ulong*)slot);
            var gpuBytes = new ReadOnlySpan<byte>((void*)image, WritebackImageStore.GpuBytes);
            Assert.True(gpuBytes.IndexOfAnyExcept(value) < 0, $"round {round}: the GPU's bytes were lost");
            Assert.Equal(0, store.LostGpuBytes);
        }

        // Both paths ran: writes that met a pending writeback called, the others went as records.
        Assert.InRange(store.PreciseCalls, 1, Rounds - 1);
    }
}
