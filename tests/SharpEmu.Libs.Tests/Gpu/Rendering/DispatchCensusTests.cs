// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;
using ResourceSnapshot = SharpEmu.ShaderCompiler.Resources.ResourceSnapshot;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

/// <summary>
/// SHARPEMU_DISPATCH_CENSUS (RenderRecorder.DispatchCensus). The counts are the process's, so a dispatch another test records
/// while the census is on is counted too: every expectation is a lower bound.
/// </summary>
[Collection(SchedulingStateCollection.Name)]
public sealed class DispatchCensusTests : IDisposable
{
    private readonly FatalScope _fatal = new();
    private readonly int _before = LiveSwitches.DispatchCensus.Value;

    public void Dispose()
    {
        LiveSwitches.DispatchCensus.SetNow(_before);
        _ = RenderRecorder.TakeDispatchCensusReport();
        _fatal.Dispose();
    }

    private static ShaderProgramInfo TableProgram(bool usesDeviceAddresses = false)
    {
        var info = new ShaderResourceInfo();
        return new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute,
            Hash = 0xCE25_0000,
            UsesDeviceAddresses = usesDeviceAddresses,
            Resources = new SpecializedResourceInfo { Info = info },
            Bindings = BindingLayout.Allocate(info, [], usesGlobalDataShare: false, usesFlattenedTable: true, usesShaderBase: false),
        };
    }

    private static ResolvedDispatch Dispatch(ShaderProgramInfo program, uint[] table, uint[][]? buffers = null) => new()
    {
        Program = ComputeProgram(new ShaderStageResources(program, new ResourceSnapshot { FlattenedResourceTable = table, Buffers = buffers ?? [] })),
        GroupsX = 1,
        GroupsY = 1,
        GroupsZ = 1,
    };

    // Records the dispatches at their item sequences with the census on and returns its report.
    private static string Census(params (ResolvedDispatch Dispatch, long Sequence)[] dispatches)
    {
        LiveSwitches.DispatchCensus.SetNow(1);
        _ = RenderRecorder.TakeDispatchCensusReport();
        var host = new RecordingRenderHost();
        var recorder = new RenderRecorder(host, new FakePipelineProvider(), strictDrawResources: true, returnsRecords: false);
        foreach (var (dispatch, sequence) in dispatches)
        {
            host.ItemSequence = sequence;
            recorder.Record(dispatch);
        }

        return RenderRecorder.TakeDispatchCensusReport();
    }

    // The count of one name in the report's "group=[name:count,...]", 0 when it is not there.
    private static long Count(string report, string group, string name)
    {
        var list = Regex.Match(report, $@" {Regex.Escape(group)}=\[([^\]]*)\]");
        Assert.True(list.Success, $"{group} is missing in: {report}");
        foreach (var part in list.Groups[1].Value.Split(','))
        {
            var pair = part.Split(':');
            if (pair.Length == 2 && pair[0] == name)
            {
                return long.Parse(pair[1], System.Globalization.CultureInfo.InvariantCulture);
            }
        }

        return 0;
    }

    [Fact]
    public void ADispatchBehindOneOfItsProgramWithOtherBuffersIsAdjacentWithItsBuffersMoved()
    {
        var program = TableProgram();
        var report = Census(
            (Dispatch(program, [1, 2, 3], [BufferDescriptor(VertexBase, 4, 16)]), 1),
            (Dispatch(program, [1, 2, 3], [BufferDescriptor(VertexBase + 0x100, 4, 16)]), 2));

        Assert.StartsWith(" dispatch_census=(recorded=", report, StringComparison.Ordinal);
        Assert.True(Count(report, "kind", "direct") >= 2, report);
        Assert.True(Count(report, "class", "table") >= 2, report);
        Assert.True(Count(report, "basis", "new") >= 1, report);
        Assert.True(Count(report, "basis", "adjacent") >= 1, report);
        Assert.True(Count(report, "moved_adjacent", "buffers") >= 1, report);
        Assert.Equal(0, Count(report, "moved_adjacent", "none"));
        // Both were recorded in full (the replay takes a table alone) and both left a basis.
        Assert.True(Count(report, "full_path_seal", "sealed") >= 2, report);
    }

    [Fact]
    public void ADispatchWhoseTableAndBuffersMovedNamesBoth()
    {
        var program = TableProgram();
        var report = Census(
            (Dispatch(program, [1, 2, 3], [BufferDescriptor(VertexBase, 4, 16)]), 1),
            (Dispatch(program, [4, 5, 6], [BufferDescriptor(VertexBase + 0x100, 4, 16)]), 2));

        Assert.True(Count(report, "moved_adjacent", "buffers+table") >= 1, report);
    }

    [Fact]
    public void AnAdjacentDispatchIsCountedByKindAndClassAsStandingOrAsARebind()
    {
        var table = TableProgram();
        var addresses = TableProgram(usesDeviceAddresses: true);
        var report = Census(
            (Dispatch(table, [1], [[10]]), 1),
            (Dispatch(table, [2], [[10]]), 2),
            (Dispatch(table, [2], [[11]]), 3),
            (Dispatch(addresses, [5], [[20]]), 4),
            (Dispatch(addresses, [5], [[20]]), 5),
            (Dispatch(addresses, [5], [[20]]), 9));

        // The table alone moved, then the buffers; the device-address program repeats with nothing moved, and once apart.
        Assert.True(Count(report, "adjacent_stands", "direct/table") >= 1, report);
        Assert.True(Count(report, "adjacent_rebind", "direct/table") >= 1, report);
        Assert.True(Count(report, "adjacent_stands", "direct/device_addresses") >= 1, report);
    }

    [Fact]
    public void ItemsBetweenTwoDispatchesOfAProgramMakeTheSecondApart()
    {
        var program = TableProgram();
        var report = Census((Dispatch(program, [1, 2, 3]), 1), (Dispatch(program, [1, 2, 3]), 5));

        Assert.True(Count(report, "basis", "apart") >= 1, report);
        Assert.True(Count(report, "moved_apart", "none") >= 1, report);
        Assert.True(Count(report, "items_between", "2-4") >= 1, report);
        Assert.Equal(0, Count(report, "basis", "adjacent"));
    }

    [Fact]
    public void AProgramDispatchedBeforeTheLastOneIsRecent()
    {
        var first = TableProgram();
        var other = TableProgram();
        var report = Census((Dispatch(first, [1, 2, 3]), 1), (Dispatch(other, [1, 2, 3]), 2), (Dispatch(first, [7, 8, 9]), 3));

        Assert.True(Count(report, "basis", "new") >= 2, report);
        Assert.True(Count(report, "basis", "recent") >= 1, report);
        Assert.True(Count(report, "moved_recent", "table") >= 1, report);
        Assert.True(Regex.IsMatch(report, @" programs=([2-9]|\d\d)"), report);
    }

    [Fact]
    public void AProgramThatCannotSealIsCountedByItsReasonAndLeavesNoBasis()
    {
        var program = TableProgram(usesDeviceAddresses: true);
        var report = Census((Dispatch(program, [1, 2, 3]), 1), (Dispatch(program, [1, 2, 3]), 2));

        Assert.True(Count(report, "class", "device_addresses") >= 2, report);
        Assert.True(Count(report, "full_path_seal", "program") >= 2, report);
    }

    [Fact]
    public void OffNothingIsCountedAndTheReportIsEmpty()
    {
        LiveSwitches.DispatchCensus.SetNow(0);
        _ = RenderRecorder.TakeDispatchCensusReport();
        var host = new RecordingRenderHost();
        var recorder = new RenderRecorder(host, new FakePipelineProvider(), strictDrawResources: true, returnsRecords: false);
        var program = TableProgram();
        host.ItemSequence = 1;
        recorder.Record(Dispatch(program, [1, 2, 3]));
        host.ItemSequence = 2;
        recorder.Record(Dispatch(program, [1, 2, 3]));

        Assert.Equal("", RenderRecorder.TakeDispatchCensusReport());
    }

    [Fact]
    public void MovedNamesJoinTheInputsThatMoved()
    {
        Assert.Equal("none", RenderRecorder.MovedName(0));
        Assert.Equal("buffers", RenderRecorder.MovedName(4));
        Assert.Equal("images+heaps", RenderRecorder.MovedName(1 | 32));
    }
}
