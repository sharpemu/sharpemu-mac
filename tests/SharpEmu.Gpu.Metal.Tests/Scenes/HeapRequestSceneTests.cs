// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Heap views grow on demand (MetalRenderHost.HeapRequests.cs, upstream 458c18e18): a shader that reads a record past its
/// view reads the null element and reports the records it needs in the feedback's request words; once its submission
/// completed, the next view of the program holds them, and the record reads its texture after its mark comes back.
/// </summary>
public sealed partial class BindlessHeapSceneTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AViewAShaderReadsPastGrowsToHoldTheRecordsItRead(bool requests)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        // The scan and the eager records would resolve the grown view's new records at once; without them they wait for
        // their marks, which shows the request alone.
        rig.Host.HeapScanEnabled = false;
        rig.Host.HeapEagerEnabled = false;
        rig.Host.HeapRequestsEnabled = requests;
        const int textures = 16;
        var heap = Build(rig, textures, records: 8, tableRecords: 16);
        var keys = Enumerable.Range(0, Lanes).Select(lane => lane % 16).ToArray();
        var grown = rig.Host.HeapViewRequests;

        // Pass 0 reads records 8..15 past the view of 8: null, and the request for 16 records. Pass 1's view holds 16 and
        // marks them; from pass 2 on they read their textures. Without the host's requests the view stays at 8.
        for (var pass = 0; pass < 5; pass++)
        {
            var result = Pass(rig, heap, keys);
            for (var lane = 0; lane < Lanes; lane++)
            {
                var resolved = keys[lane] < 8 ? pass >= 1 : requests && pass >= 2;
                AssertTexel(result[lane], resolved ? Expected(keys[lane] % textures) : Zero,
                    $"requests={requests} pass {pass} lane {lane} key {keys[lane]}");
            }
        }

        Assert.Equal(requests ? grown + 1 : grown, rig.Host.HeapViewRequests);
    }

    // The heap report counters (upstream's TakeHeapReport): every marked record is counted, the ones that took a texture
    // as resolved, and a record whose T# names unmapped texels (GuestImageTexels.HoldsMappedTexels) as unbacked: it reads
    // null instead of making an image whose upload has no guest bytes, and is looked at again later.
    [Fact]
    public void TheHeapReportCountsMarkedResolvedAndUnbackedRecords()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.HeapScanEnabled = false;
        // The marks alone make the entries: a record resolved before its first read, without a texture, is counted again.
        rig.Host.HeapEagerEnabled = false;
        const int textures = 8;
        var heap = Build(rig, textures, records: 16, tableRecords: 16);
        // Record 15 names a texture far past the scene's guest memory.
        rig.Memory.Write<uint>(heap.Table + 15 * RecordBytes,
            Descriptors.Texture(0x9_0000_0000, Rgba8, 1, 1, type: Type2DArray, depthOrLastLayer: 1));
        _ = rig.Host.TakeHeapReport();
        var (marked, resolved, unbacked) = (rig.Host.HeapMarked, rig.Host.HeapResolved, rig.Host.HeapUnbacked);
        var keys = Enumerable.Range(0, Lanes).Select(lane => lane % 16).ToArray();
        _ = Pass(rig, heap, keys);
        var second = Pass(rig, heap, keys);
        for (var lane = 0; lane < Lanes; lane++)
        {
            AssertTexel(second[lane], keys[lane] == 15 ? Zero : Expected(keys[lane] % textures), $"lane {lane} key {keys[lane]}");
        }

        Assert.Equal(marked + 16, rig.Host.HeapMarked);
        Assert.InRange(rig.Host.HeapResolved - resolved, 15, 30);
        Assert.True(rig.Host.HeapUnbacked > unbacked, $"unbacked {rig.Host.HeapUnbacked} (was {unbacked})");
        var report = rig.Host.TakeHeapReport();
        Assert.StartsWith("heap=marked:16,", report);
        Assert.Contains(",grown:0", report);
        Assert.StartsWith("heap=marked:0,resolved:0,", rig.Host.TakeHeapReport());
    }
}
