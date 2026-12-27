// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A heap view whose record pages are watched (MetalRenderHost.HeapWatch.cs): nothing is compared while nothing writes
/// them, and a record is read as written by the next dispatch whoever wrote it, each writer telling of its write the way
/// it does in the emulator. No flip passes in these scenes unless one says so, so nothing but the watch finds a write.
/// </summary>
public sealed partial class BindlessHeapSceneTests
{
    private static Heap WatchedLowRecords(SceneRig rig, bool verify = false, int records = 8)
    {
        rig.Host.HeapWatchEnabled = true;
        rig.Host.HeapWatchVerify = verify;
        rig.Host.HeapWatchMinBytes = 1;
        rig.Host.HeapWatchAfterCompares = 1;
        var heap = HeldLowRecords(rig, oneCompare: true, records, ownPage: true);
        rig.Host.HeapOneCompareVerify = 0;
        // The compare that makes the watch, and one that has every page armed.
        AssertPass(rig, heap, LowKeys, key => Expected(key), "watched");
        AssertPass(rig, heap, LowKeys, key => Expected(key), "armed");
        Assert.Equal(1, rig.Host.HeapRecordWatch!.ViewCount);
        return heap;
    }

    private static uint[] Record(Heap heap, int texture) =>
        Descriptors.Texture(heap.Textures[texture], Rgba8, 1, 1, type: Type2DArray, depthOrLastLayer: 1);

    public enum Writer
    {
        GuestStore,
        ManagedWrite,
        ManagedWriteLanded,
        StreamWrite,
        ShaderStore,
        Remap,
    }

    // Record 1 names texture 2 after the write, whoever made it, and the dispatch after it reads texture 2; the records
    // beside it stay as they were, and so does what a second write by the same writer does.
    [Theory]
    [InlineData(Writer.GuestStore)]
    [InlineData(Writer.ManagedWrite)]
    [InlineData(Writer.ManagedWriteLanded)]
    [InlineData(Writer.StreamWrite)]
    [InlineData(Writer.ShaderStore)]
    [InlineData(Writer.Remap)]
    public void AWatchedRecordIsReadAsWrittenWhoeverWritesIt(Writer writer)
    {
        using var rig = CreateRig(ownMemory: writer == Writer.Remap);
        if (rig is null) return;
        var heap = WatchedLowRecords(rig);
        var skips = rig.Host.HeapWatchSkips;
        var whole = rig.Host.HeapWatchWhole;
        for (var pass = 0; pass < 3; pass++)
        {
            AssertPass(rig, heap, LowKeys, key => Expected(key), "untouched");
        }

        // Nothing wrote the records: no byte of them was read again.
        Assert.Equal(skips + 3, rig.Host.HeapWatchSkips);
        Assert.Equal(0, rig.Host.HeapComparesChanged);

        Write(rig, heap, writer, texture: 2);
        AssertPass(rig, heap, LowKeys, key => Expected(key == 1 ? 2 : key), $"{writer}");
        AssertPass(rig, heap, LowKeys, key => Expected(key == 1 ? 2 : key), $"{writer}, read again");
        Write(rig, heap, writer, texture: 3);
        AssertPass(rig, heap, LowKeys, key => Expected(key == 1 ? 3 : key), $"{writer}, written again");
        Assert.Equal(whole, rig.Host.HeapWatchWhole);
        Assert.Equal(0, rig.Host.HeapWatchMissed);
        Assert.True(rig.Host.HeapWatchEnabled);
        Assert.Empty(rig.Fatals);
    }

    private static void Write(SceneRig rig, Heap heap, Writer writer, int texture)
    {
        var address = heap.Table + RecordBytes;
        var words = Record(heap, texture);
        var images = (IGuestImageStore)rig.Host.ImageCache;
        switch (writer)
        {
            case Writer.GuestStore:
                // The fault comes first, and lets the store land once the watch is gone.
                Assert.True(!rig.Host.HeapRecordWatch!.Holds(address) || images.MarkCpuWrite(address, RecordBytes));
                Assert.False(rig.Host.HeapRecordWatch!.Holds(address));
                rig.Memory.Write<uint>(address, words);
                break;
            case Writer.ManagedWrite:
                _ = images.MarkPreciseCpuWrite(address, RecordBytes);
                rig.Memory.Write<uint>(address, words);
                break;
            case Writer.ManagedWriteLanded:
                rig.Memory.Write<uint>(address, words);
                _ = images.MarkCpuWriteLanded(address, RecordBytes);
                break;
            case Writer.StreamWrite:
                rig.Submit(new ScenePm4().Packet(ScenePm4.OpWriteData, [1u << 8, (uint)address, (uint)(address >> 32), .. words]));
                break;
            case Writer.ShaderStore:
                // The textures lie 64 KiB apart, so 256 threads that each add one to the T#'s first word (the address, in
                // units of 256 bytes) make it the next one's.
                Assert.Equal(heap.Textures[texture - 1] + 0x10000, heap.Textures[texture]);
                rig.Submit(rig.Dispatch(new ScenePm4(), ComputeScenePrograms.AtomicAdd,
                    [.. Descriptors.Buffer(address, 4, 1, 20), 0, 0, 0, 0], 4, threadsX: 64));
                break;
            case Writer.Remap:
                // The table's page is unmapped and mapped again, and holds another table from then on.
                var page = heap.Table & ~0x3FFFUL;
                var held = rig.Memory.ReadRaw(page, 0x4000);
                MemoryMarshal.AsBytes<uint>(words).CopyTo(held.AsSpan((int)(address - page)));
                rig.UnmapRange(page, 0x4000);
                _ = Pass(rig, heap, LowKeys);
                Assert.False(rig.Host.HeapRecordWatch!.Holds(address), "a page of unmapped memory is armed");
                rig.MapRange(page, 0x4000);
                rig.Memory.Write<byte>(page, held);
                ((IGuestImageStore)rig.Host.ImageCache).MarkCpuWriteLanded(page, 0x4000);
                break;
        }
    }

    // A write nobody tells of, as through a second mapping of the memory: the next frame's first compare reads it, and one
    // more frame without a notice ends the watch for good. The verify mode only counts it, and reads it at once.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AWriteTheWatchMissesIsReadAFrameLaterAndEndsIt(bool verify)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var heap = WatchedLowRecords(rig, verify);
        WriteRecord(rig, heap, 1, 3);
        AssertPass(rig, heap, LowKeys, key => Expected(key == 1 && verify ? 3 : key), "in the same frame");
        Assert.Equal(0, rig.Host.HeapWatchMissed);

        rig.Host.NoteFlipForCompilingDraws();
        AssertPass(rig, heap, LowKeys, key => Expected(key == 1 ? 3 : key), "in the next frame");
        rig.Host.NoteFlipForCompilingDraws();
        AssertPass(rig, heap, LowKeys, key => Expected(key == 1 ? 3 : key), "a frame later");
        Assert.Equal(1, rig.Host.HeapWatchMissed);
        Assert.Equal(verify, rig.Host.HeapWatchEnabled);
        Assert.Equal(verify ? 1 : 0, rig.Host.HeapRecordWatch!.ViewCount);

        WriteRecord(rig, heap, 2, 0);
        AssertPass(rig, heap, LowKeys, key => Expected(key switch { 1 => 3, 2 => 0, _ => key }), "compared at every epoch again");
    }

    // A managed write's notice can come after the write, and after a compare that already found the record changed: that is
    // no miss.
    [Fact]
    public void ANoticeThatFollowsItsWriteLateIsNoMiss()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var heap = WatchedLowRecords(rig);
        rig.Host.NoteFlipForCompilingDraws();
        WriteRecord(rig, heap, 1, 3);
        AssertPass(rig, heap, LowKeys, key => Expected(key == 1 ? 3 : key), "found by the frame's whole compare");
        _ = ((IGuestImageStore)rig.Host.ImageCache).MarkCpuWriteLanded(heap.Table + RecordBytes, RecordBytes);
        for (var frame = 0; frame < 3; frame++)
        {
            rig.Host.NoteFlipForCompilingDraws();
            AssertPass(rig, heap, LowKeys, key => Expected(key == 1 ? 3 : key), $"frame {frame}");
        }

        Assert.Equal(0, rig.Host.HeapWatchMissed);
        Assert.True(rig.Host.HeapWatchEnabled);
    }

    // The process shuts down: every page watch goes, and a view is compared from then on.
    [Fact]
    public void AStoppedWatchHoldsNoPageAndTheRecordsAreComparedAgain()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var heap = WatchedLowRecords(rig);
        Assert.True(rig.Host.HeapRecordWatch!.Holds(heap.Table));
        rig.Host.ImageCache.StopWatching();
        Assert.False(rig.Host.HeapRecordWatch!.Holds(heap.Table));
        WriteRecord(rig, heap, 1, 3);
        AssertPass(rig, heap, LowKeys, key => Expected(key == 1 ? 3 : key), "stopped");
        Assert.False(rig.Host.HeapRecordWatch!.Holds(heap.Table));
    }

    // The live switch turns the watch of a running host on and off: once it is off no page is held, and a record written
    // without a notice is found by the compare, as before.
    [Fact]
    public void TheWatchFollowsItsLiveSwitch()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var previous = LiveSwitches.HeapWatch.Value;
        try
        {
            LiveSwitches.HeapWatch.SetNow(0);
            LiveSwitches.HeapWatch.SetNow(2);
            Assert.True(rig.Host.HeapWatchEnabled && rig.Host.HeapWatchVerify);
            LiveSwitches.HeapWatch.SetNow(1);
            Assert.True(rig.Host.HeapWatchEnabled && !rig.Host.HeapWatchVerify);
            var heap = WatchedLowRecords(rig);
            Assert.True(rig.Host.HeapRecordWatch!.Holds(heap.Table));

            LiveSwitches.HeapWatch.SetNow(0);
            Assert.False(rig.Host.HeapWatchEnabled);
            WriteRecord(rig, heap, 1, 3);
            AssertPass(rig, heap, LowKeys, key => Expected(key == 1 ? 3 : key), "switched off");
            Assert.False(rig.Host.HeapRecordWatch!.Holds(heap.Table));

            // One that missed a write stays off, but for the mode that only checks it.
            rig.Host.HeapWatchMissed = 1;
            LiveSwitches.HeapWatch.SetNow(1);
            Assert.False(rig.Host.HeapWatchEnabled);
            LiveSwitches.HeapWatch.SetNow(2);
            Assert.True(rig.Host.HeapWatchEnabled);
        }
        finally
        {
            LiveSwitches.HeapWatch.SetNow(previous);
        }
    }
}
