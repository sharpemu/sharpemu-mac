// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A store that a submission's completion lands (an end-of-pipe label, a WRITE_DATA, a GDS store, an atomic add) into the
/// bytes of a tiled target the GPU rendered before it. The target is written back later, when the cache releases it: that
/// writeback is recorded after the store and carries older pixels, and it went over the label the guest was waiting for.
/// The bytes a store and a render share belong to the one the stream made last (MetalImageCache.CompletionStores.cs).
/// </summary>
public sealed partial class CompletionLandedWriteSceneTests
{
    // One 64 KiB block of 32-bit texels: every byte is a texel's.
    private const uint TiledSide = 128;
    private const uint TiledBytes = TiledSide * TiledSide * 4;
    private const uint Tiled = 27;
    private const uint Redrawn = 0xFF00FF00;
    private const ulong StoredAt = 0x2480;
    private const uint Addend = 5;

    public enum StoreKind
    {
        Label,
        WriteData,
        Gds,
        AtomicAdd,
    }

    public enum After
    {
        // The target is released with nothing drawn since the store.
        Release,
        // The target is bound again by a draw that covers no pixel, then released: the store's bytes are read back in.
        BoundAgain,
        // The whole target is drawn again, then released: its pixels are the newer ones.
        DrawnAgain,
    }

    private static readonly uint[] StoredWords = [0x55667788, 0x11223344];

    public static TheoryData<StoreKind, bool, After> StoresIntoARenderedTarget()
    {
        var rows = new TheoryData<StoreKind, bool, After>();
        foreach (var kind in Enum.GetValues<StoreKind>())
        {
            foreach (var after in Enum.GetValues<After>())
            {
                rows.Add(kind, false, after);
                // An atomic add has no GPU path.
                if (kind != StoreKind.AtomicAdd) rows.Add(kind, true, after);
            }
        }

        return rows;
    }

    private static void RecordStore(SceneRig rig, StoreKind kind, ulong address)
    {
        var host = rig.Host;
        switch (kind)
        {
            case StoreKind.Label:
                host.RecordEndOfPipe(new EndOfPipeWrite(
                    EndOfPipeWriteKind.Write64, 1, address, ((ulong)StoredWords[1] << 32) | StoredWords[0]));
                break;
            case StoreKind.WriteData:
                host.RecordCommandProcessorWrite(address, MemoryMarshal.AsBytes<uint>(StoredWords), "WRITE_DATA");
                break;
            case StoreKind.Gds:
                BinaryPrimitives.WriteUInt32LittleEndian(host.GuestMemory.GdsWords()[8..], StoredWords[0]);
                BinaryPrimitives.WriteUInt32LittleEndian(host.GuestMemory.GdsWords()[12..], StoredWords[1]);
                host.RecordEndOfPipe(new EndOfPipeWrite(
                    EndOfPipeWriteKind.GdsWrite32, 1, address, GdsWordOffset: 2, GdsWordCount: 2));
                break;
            case StoreKind.AtomicAdd:
                Assert.True(host.DefersEndOfPipeLabel(EndOfPipeWriteKind.AtomicAdd32));
                host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.AtomicAdd32, 1, address, Addend));
                break;
        }
    }

    // What the two words hold once the store is in, over pixels of this colour.
    private static uint[] WordsAfter(StoreKind kind, uint pixels) =>
        kind == StoreKind.AtomicAdd ? [pixels + Addend, pixels] : StoredWords;

    // Retires every image nothing uses, on a clock of its own, as the cache does for a target the guest dropped.
    private sealed class Retirement
    {
        private readonly SceneRig _rig;
        private long _now = 1000 * Stopwatch.Frequency;

        public Retirement(SceneRig rig)
        {
            _rig = rig;
            rig.Host.ImageCache.ConfigureMemoryPolicy(
                MetalImageBudgetSettings.Defaults(24UL << 30) with { FixedBudget = 64UL << 30 },
                new MetalImageRetirementSettings { Frames = 2, Seconds = 1, InUseFrames = 0 },
                () => default, () => Volatile.Read(ref _now), () => 0);
        }

        public void Release(ulong address, ulong size)
        {
            var cache = _rig.Host.ImageCache;
            var deadline = Environment.TickCount64 + 10_000;
            while (cache.HasImageBytes(address, size))
            {
                Assert.True(Environment.TickCount64 < deadline, "the cache did not release the target");
                cache.MarkFrame();
                for (var step = 0; step < 40; step++)
                {
                    Volatile.Write(ref _now, _now + (Stopwatch.Frequency / 40));
                    _ = cache.Collect();
                }

                Thread.Sleep(1);
            }
        }
    }

    // Every CPU write told to the cache before and after it, as the GPU process's address space does.
    private static void AnnounceWrites(SceneRig rig)
    {
        IGuestImageStore images = rig.Host.ImageCache;
        rig.Memory.WriteAnnounced = (address, size, landed) =>
        {
            _ = landed ? images.MarkCpuWriteLanded(address, size) : images.MarkPreciseCpuWrite(address, size);
        };
    }

    private static void DrawTiled(SceneRig rig, ScenePm4 pm4, ulong target, SceneVertex[] quad) =>
        rig.DrawMesh(pm4, new SceneState(TiledSide, TiledSide).ColorTarget(0, target, TiledSide, TiledSide, tileMode: Tiled), quad);

    private static void WaitForLandings(SceneRig rig)
    {
        var deadline = Environment.TickCount64 + 10_000;
        while (Volatile.Read(ref rig.Host.ImageCache.PendingCompletionStores) != 0)
        {
            Assert.True(Environment.TickCount64 < deadline, "a store was not landed");
            Thread.Sleep(1);
        }
    }

    private void AssertTiled(SceneRig rig, ulong target, uint pixels, uint[] stored)
    {
        var words = MemoryMarshal.Cast<byte, uint>(rig.Memory.ReadRaw(target, (int)TiledBytes)).ToArray();
        var at = (int)(StoredAt / 4);
        Output.WriteLine($"stored=0x{words[at]:X8} 0x{words[at + 1]:X8} before=0x{words[at - 1]:X8} after=0x{words[at + 2]:X8}");
        Assert.Equal(stored, words[at..(at + 2)]);
        for (var index = 0; index < words.Length; index++)
        {
            if (index != at && index != at + 1)
            {
                Assert.True(words[index] == pixels, $"word {index} is 0x{words[index]:X8}, not the pixel 0x{pixels:X8}");
            }
        }
    }

    private static void AssertNoOrderFailures(SceneRig rig, StringWriter errors)
    {
        Assert.Equal(string.Empty, errors.ToString());
        Assert.Equal(0L, rig.Host.TakeCompletionStoreWritebacks());
        Assert.Equal(0L, rig.Host.TakeCompletionStoreOrderFailures());
        Assert.Equal(0L, rig.Host.TakeCompletionStoreEarlyUploads());
        Assert.Equal(0L, rig.Host.ImageCache.FenceStoresUnderWritebacks);
        Assert.Equal(0L, rig.Host.ImageCache.StorePublishCounts.Fallbacks);
        Assert.Empty(rig.Fatals);
    }

    [Theory]
    [MemberData(nameof(StoresIntoARenderedTarget))]
    public void AStoreAndARenderOfItsBytesKeepTheirOrderThroughTheTargetsRelease(StoreKind kind, bool gpuLabels, After after)
    {
        using var rig = CreateRig(gpuLabels);
        if (rig is null) return;
        var errors = new StringWriter();
        rig.Host.ErrorLines = errors;
        var target = rig.Memory.Allocate(TiledBytes, 0x10000);
        var retirement = new Retirement(rig);
        AnnounceWrites(rig);

        // Work in flight ahead of the store, so its completion is queued rather than run at once.
        var draw = new ScenePm4();
        DrawTiled(rig, draw, target, ColourQuad(-1, 1, 0, 0, 1));
        rig.Enqueue(draw.ToArray());
        rig.RecordPending();
        Assert.True(rig.Host.ImageCache.HasGpuModifiedImageBytes(target, TiledBytes), "the target was not GPU-written before the store");
        RecordStore(rig, kind, target + StoredAt);
        if (after == After.Release)
        {
            // The store is in guest memory, and the writeback the release records comes after it.
            WaitForLandings(rig);
        }
        else
        {
            var again = new ScenePm4();
            DrawTiled(rig, again, target, after == After.DrawnAgain ? ColourQuad(-1, 1, 0, 1, 0) : ColourQuad(2, 3, 0, 1, 0));
            rig.Enqueue(again.ToArray());
            rig.RecordPending();
            Assert.True(rig.Host.ImageCache.HasGpuModifiedImageBytes(target, TiledBytes), "the target was not bound again");
        }

        retirement.Release(target, TiledBytes);
        rig.Drain();

        if (after == After.DrawnAgain)
        {
            AssertTiled(rig, target, Redrawn, [Redrawn, Redrawn]);
        }
        else
        {
            AssertTiled(rig, target, Drawn, WordsAfter(kind, Drawn));
        }

        AssertNoOrderFailures(rig, errors);
    }

    /// <summary>
    /// A fill the GPU makes over part of a rendered tiled target leaves the pixels beside it, though the target cannot keep
    /// owning them with the filled bytes stale in it; one over the whole target replaces every pixel, and writes none back.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFillOverARenderedTargetDropsOnlyThePixelsItReplaces(bool whole)
    {
        using var rig = CreateRig(gpuLabels: true);
        if (rig is null) return;
        _ = rig.Memory.Allocate(0x100, 0x100);
        var target = rig.Memory.Allocate(TiledBytes, 0x10000);
        _ = rig.Memory.Allocate(0x100, 0x100);
        var draw = new ScenePm4();
        DrawTiled(rig, draw, target, ColourQuad(-1, 1, 0, 0, 1));
        rig.Enqueue(draw.ToArray());
        rig.RecordPending();
        Assert.True(rig.Host.ImageCache.HasGpuModifiedImageBytes(target, TiledBytes), "the target was not GPU-written before the fill");
        // Starting before the target, so it is not taken as a clear of it.
        var start = whole ? target - 0x100 : target + StoredAt;
        var size = whole ? TiledBytes + 0x200 : 0x100u;
        var publishedBefore = rig.Host.ImageCache.FencedWritebackCount;
        rig.Host.FillGuestMemory(start, size, Redrawn, allowHost: false);
        Assert.Equal(publishedBefore + (whole ? 0 : 1), rig.Host.ImageCache.FencedWritebackCount);
        rig.Drain();

        var words = MemoryMarshal.Cast<byte, uint>(rig.Read(target, (int)TiledBytes)).ToArray();
        for (var index = 0; index < words.Length; index++)
        {
            var filled = whole || ((ulong)index * 4 >= StoredAt && (ulong)index * 4 < StoredAt + size);
            Assert.True(words[index] == (filled ? Redrawn : Drawn), $"word {index} is 0x{words[index]:X8}");
        }

        Assert.Empty(rig.Fatals);
    }

    /// <summary>
    /// The target is released while the store is still to land. The release's writeback read the store's word back from
    /// guest memory (the old one) and put it over the store when that landed in between; now the release records none.
    /// </summary>
    [Theory]
    [InlineData(StoreKind.Label)]
    [InlineData(StoreKind.WriteData)]
    [InlineData(StoreKind.Gds)]
    [InlineData(StoreKind.AtomicAdd)]
    public void AReleaseRecordsNoWritebackOverAStoreStillToLand(StoreKind kind)
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var errors = new StringWriter();
        rig.Host.ErrorLines = errors;
        var target = rig.Memory.Allocate(TiledBytes, 0x10000);
        var retirement = new Retirement(rig);
        AnnounceWrites(rig);
        var draw = new ScenePm4();
        DrawTiled(rig, draw, target, ColourQuad(-1, 1, 0, 0, 1));
        rig.Enqueue(draw.ToArray());
        rig.RecordPending();
        using (var hold = new LandingHold(rig.Host))
        {
            RecordStore(rig, kind, target + StoredAt);
            retirement.Release(target, TiledBytes);
            Assert.True(Volatile.Read(ref rig.Host.ImageCache.PendingCompletionStores) == 1, "the store landed before the release");
            Assert.Equal(0L, rig.Host.TakeCompletionStoreWritebacks());
            hold.Release();
            rig.Drain();
            Assert.Equal(0, hold.TimedOut);
        }

        AssertTiled(rig, target, Drawn, WordsAfter(kind, Drawn));
        AssertNoOrderFailures(rig, errors);
    }

    /// <summary>
    /// A target rendered while a store into its bytes is still to land waits for the store: every kind is one a later
    /// acquire finds, not WRITE_DATA alone.
    /// </summary>
    [Theory]
    [InlineData(StoreKind.Label)]
    [InlineData(StoreKind.WriteData)]
    [InlineData(StoreKind.Gds)]
    [InlineData(StoreKind.AtomicAdd)]
    public void ATargetBoundWhileAStoreIsStillToLandWaitsForIt(StoreKind kind)
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var errors = new StringWriter();
        rig.Host.ErrorLines = errors;
        var target = rig.Memory.Allocate(TiledBytes, 0x10000);
        AnnounceWrites(rig);
        var draw = new ScenePm4();
        DrawTiled(rig, draw, target, ColourQuad(-1, 1, 0, 0, 1));
        rig.Enqueue(draw.ToArray());
        rig.RecordPending();
        using (var hold = new LandingHold(rig.Host))
        {
            _ = rig.Host.TakeCompletionStoreWaits();
            RecordStore(rig, kind, target + StoredAt);
            var again = new ScenePm4();
            DrawTiled(rig, again, target, ColourQuad(-1, 1, 0, 1, 0));
            rig.Enqueue(again.ToArray());
            rig.RecordPending();
            Assert.Equal(0, Volatile.Read(ref rig.Host.ImageCache.PendingCompletionStores));
            Assert.True(rig.Host.TakeCompletionStoreWaits() >= 1, "the draw did not wait for the store");
            Assert.Equal(0, hold.TimedOut);
        }

        // The store's own bytes, before anything of the second draw is written back.
        Assert.Equal(WordsAfter(kind, Drawn), MemoryMarshal.Cast<byte, uint>(rig.Memory.ReadRaw(target + StoredAt, 8)).ToArray());
        _ = rig.Read(target, (int)TiledBytes);
        rig.Drain();
        AssertTiled(rig, target, Redrawn, [Redrawn, Redrawn]);
        AssertNoOrderFailures(rig, errors);
    }
}
