// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The compute input trace (MetalRenderHost.ComputeInputTrace.cs, upstream's ComputeInputTrace): its environment parsing,
/// and on a dispatch the watch of a guest address and the dump of a traced program's inputs.
/// </summary>
public sealed partial class BindlessHeapSceneTests
{
    [Fact]
    public void TheComputeTraceSettingsParseAsUpstreams()
    {
        var settings = new MetalRenderHost.ComputeInputTraceSettings("0xABC, def;0;junk", "200000100,0x10", "0x1234, 3 ,2");
        Assert.Equal([0xABCul, 0xDEFul], settings.TraceHashes.Order());
        Assert.Equal([0x10ul, 0x2_0000_0100ul], settings.WatchAddresses);
        Assert.Equal((0x1234ul, 3, 2), settings.WatchUserData);
        Assert.True(settings.Active);
        var none = new MetalRenderHost.ComputeInputTraceSettings(null, "", "0x1234,3");
        Assert.False(none.Active);
        Assert.Equal((0ul, 0, 0), MetalRenderHost.ComputeInputTraceSettings.ParseWatchUserData("1,-1,2"));
    }

    [Fact]
    public void AWatchedAddressAndATracedProgramArePrintedBeforeTheDispatch()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var heap = Build(rig, textures: 4, records: 8, tableRecords: 8);
        var output = new StringWriter();
        rig.Host.ComputeTraceOutput = output;
        // The keys the dispatch reads change between passes: the watch prints the change before the second dispatch.
        rig.Host.ComputeTrace = new MetalRenderHost.ComputeInputTraceSettings(null, $"0x{heap.Output + KeyOffset:X}", null);
        _ = Pass(rig, heap, Enumerable.Repeat(1, Lanes).ToArray());
        _ = Pass(rig, heap, Enumerable.Repeat(2, Lanes).ToArray());
        var text = output.ToString();
        Assert.Contains($"Watch 0x{heap.Output + KeyOffset:X16} changed before dispatch #1", text);
        Assert.Contains("first -> 10000000100000001000000010000000", text);
        Assert.Contains("10000000100000001000000010000000 -> 20000000200000002000000020000000", text);

        // The program the watch saw, traced: its user data (the block pointer), the table that pointer reaches, and the V#s
        // in it (the heap table at +0x10), four dispatches at most.
        var hash = ulong.Parse(System.Text.RegularExpressions.Regex.Match(text, "hash=0x([0-9A-F]{16})").Groups[1].Value,
            System.Globalization.NumberStyles.HexNumber);
        rig.Host.ComputeTrace = new MetalRenderHost.ComputeInputTraceSettings($"0x{hash:X}", null, null);
        output.GetStringBuilder().Clear();
        for (var pass = 0; pass < 5; pass++)
        {
            _ = Pass(rig, heap, Enumerable.Repeat(pass % 4, Lanes).ToArray());
        }

        text = output.ToString();
        Assert.Contains($"ComputeInputs hash=0x{hash:X16} sequence=1 ", text);
        Assert.Contains($"ComputeInputs hash=0x{hash:X16} sequence=4 ", text);
        Assert.DoesNotContain("sequence=5", text);
        Assert.Contains($"user_data[0] pointer address=0x{heap.Block:X16} bytes=128 gpu_dirty=False readable=True", text);
        Assert.Contains($"user_data[0]+16 V# stride=0 records={8 * RecordBytes}", text);
    }
}
