// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Guest-written heap records (MetalRenderHost.HeapScan.cs, upstream's ScanWrittenRecords): a T# the guest writes into a
/// record of a held view is resolved before any shader marks it, so the first dispatch that samples it reads the texture
/// instead of null until a submission completes and its mark comes back. A scan-made element whose record stops naming a
/// texture is dropped, and a view whose records did not change resolves nothing again.
/// </summary>
public sealed partial class BindlessHeapSceneTests
{
    // A heap of 16 records whose first 8 hold textures and whose last 8 the guest has not filled yet, read through
    // records 0..7 until the view holds their elements.
    private static Heap HeldHalfFilled(SceneRig rig, out int[] lowKeys)
    {
        var heap = Build(rig, textures: 4, records: 16, tableRecords: 16);
        rig.Memory.Write<byte>(heap.Table + 8 * RecordBytes, new byte[8 * RecordBytes]);
        lowKeys = Enumerable.Range(0, Lanes).Select(lane => lane % 8).ToArray();
        _ = Pass(rig, heap, lowKeys);
        var held = Pass(rig, heap, lowKeys);
        for (var lane = 0; lane < Lanes; lane++)
        {
            AssertTexel(held[lane], Expected(lowKeys[lane] % 4), $"held lane {lane} key {lowKeys[lane]}");
        }

        return heap;
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARecordTheGuestWritesIsReadByTheFirstDispatchThatSamplesIt(bool scan)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.HeapScanEnabled = scan;
        var heap = HeldHalfFilled(rig, out var lowKeys);
        var written = rig.Host.HeapWrittenEntries;

        // The guest streams texture 3 into record 9; the next dispatch is the first that reads record 9.
        WriteRecord(rig, heap, 9, 3);
        var keys = Enumerable.Range(0, Lanes).Select(lane => lane % 2 == 0 ? 9 : lowKeys[lane]).ToArray();
        var first = Pass(rig, heap, keys);
        for (var lane = 0; lane < Lanes; lane++)
        {
            var expected = keys[lane] == 9 ? scan ? Expected(3) : Zero : Expected(keys[lane] % 4);
            AssertTexel(first[lane], expected, $"scan={scan} lane {lane} key {keys[lane]}");
        }

        Assert.Equal(scan ? written + 1 : written, rig.Host.HeapWrittenEntries);

        // Records that did not change are not resolved again, however often the view is compared.
        var resolved = rig.Host.HeapResolvedEntries;
        for (var pass = 0; pass < 3; pass++)
        {
            var again = Pass(rig, heap, keys);
            for (var lane = 0; lane < Lanes; lane++)
            {
                AssertTexel(again[lane], keys[lane] == 9 ? Expected(3) : Expected(keys[lane] % 4), $"scan={scan} pass {pass} lane {lane}");
            }
        }

        Assert.Equal(scan ? written + 1 : written, rig.Host.HeapWrittenEntries);
        // With the scan record 9 was resolved before the first dispatch; without it, once its mark came back.
        if (scan)
        {
            Assert.Equal(resolved, rig.Host.HeapResolvedEntries);
        }
        else
        {
            Assert.InRange(rig.Host.HeapResolvedEntries, resolved + 1, resolved + 2);
        }
    }

    [Fact]
    public void AScanMadeElementIsDroppedWhenItsRecordStopsNamingATexture()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.HeapScanEnabled = true;
        var heap = HeldHalfFilled(rig, out var lowKeys);
        var entries = rig.Host.HeapEntryCount;

        // Record 10 names texture 2, but no dispatch reads it: the scan alone makes its element.
        WriteRecord(rig, heap, 10, 2);
        _ = Pass(rig, heap, lowKeys);
        Assert.Equal(entries + 1, rig.Host.HeapEntryCount);

        // The guest clears the record: the element no shader asked for is dropped, and reads null.
        var dropped = rig.Host.HeapWrittenDropped;
        rig.Memory.Write<byte>(heap.Table + 10 * RecordBytes, new byte[RecordBytes]);
        _ = Pass(rig, heap, lowKeys);
        Assert.Equal(dropped + 1, rig.Host.HeapWrittenDropped);
        Assert.Equal(entries, rig.Host.HeapEntryCount);
        var keys = Enumerable.Range(0, Lanes).Select(lane => lane % 2 == 0 ? 10 : lowKeys[lane]).ToArray();
        var result = Pass(rig, heap, keys);
        for (var lane = 0; lane < Lanes; lane++)
        {
            AssertTexel(result[lane], keys[lane] == 10 ? Zero : Expected(keys[lane] % 4), $"lane {lane} key {keys[lane]}");
        }
    }

    // A record written twice before the dispatch that reads it reads the last T#, and a record rewritten from one texture
    // to another after the scan resolved it reads the new one.
    [Fact]
    public void AWrittenRecordReadsItsLatestTexture()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.HeapScanEnabled = true;
        var heap = HeldHalfFilled(rig, out var lowKeys);
        WriteRecord(rig, heap, 11, 3);
        WriteRecord(rig, heap, 11, 1);
        var keys = Enumerable.Range(0, Lanes).Select(lane => lane % 2 == 0 ? 11 : lowKeys[lane]).ToArray();
        var first = Pass(rig, heap, keys);
        WriteRecord(rig, heap, 11, 2);
        var second = Pass(rig, heap, keys);
        for (var lane = 0; lane < Lanes; lane += 2)
        {
            AssertTexel(first[lane], Expected(1), $"first lane {lane}");
            AssertTexel(second[lane], Expected(2), $"second lane {lane}");
        }
    }
}
