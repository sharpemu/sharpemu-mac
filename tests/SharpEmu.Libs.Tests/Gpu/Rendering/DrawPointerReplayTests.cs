// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;
using ResourceSnapshot = SharpEmu.ShaderCompiler.Resources.ResourceSnapshot;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// Draws whose programs read guest memory through device addresses (SHARPEMU_DRAW_REPLAY_POINTER_READS): sealed and replayed on
// a host that binds their ranges again, refused as before anywhere else, and never when a program stores through one.
[Collection(SchedulingStateCollection.Name)]
public sealed class DrawPointerReplayTests : IDisposable
{
    private readonly RecordingRenderHost _host = new()
    {
        AcceptDrawReplay = true, AcceptDrawRepeat = true, ReplaysTableDraws = true, RebindsReplayedStages = true, KeepsReboundDraw = true,
        ReplaysPointerReads = true, Scope = new DrawScopeToken(1, 0, 0),
    };
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();
    private readonly RegisterBanks _banks = Banks();
    private readonly int _saved = LiveSwitches.DrawReplayPointerReads.Value;
    private long _sequence;

    public DrawPointerReplayTests()
    {
        _executor = new RenderExecutor(_host, _pipelines);
        LiveSwitches.DrawReplayPointerReads.SetNow(1);
        _ = RenderRecorderStatistics.TakeInPlaceReport();
    }

    public void Dispose()
    {
        LiveSwitches.DrawReplayPointerReads.SetNow(_saved);
        _fatal.Dispose();
    }

    private static ShaderProgramInfo Program(ShaderStageKind stage, ulong hash, bool pointers, bool stores = false, bool objectId = false)
    {
        var info = new ShaderResourceInfo { UsesDeviceAddresses = pointers, WritesDeviceAddresses = stores };
        return new ShaderProgramInfo
        {
            Stage = stage,
            Hash = hash,
            ParameterExportMask = 1,
            UsesDeviceAddresses = pointers,
            WritesDeviceAddresses = stores,
            Resources = new SpecializedResourceInfo { Info = info },
            Bindings = BindingLayout.Allocate(info, [], usesGlobalDataShare: false, usesFlattenedTable: false, usesShaderBase: false, usesObjectId: objectId),
        };
    }

    private static readonly ShaderProgramInfo Plain = Program(ShaderStageKind.Vertex, 0x90A7_0001, pointers: false);
    private static readonly ShaderProgramInfo Reading = Program(ShaderStageKind.Pixel, 0x90A7_0002, pointers: true);
    private static readonly ShaderProgramInfo Storing = Program(ShaderStageKind.Pixel, 0x90A7_0003, pointers: true, stores: true);
    private static readonly ShaderProgramInfo Counting = Program(ShaderStageKind.Pixel, 0x90A7_0004, pointers: true, objectId: true);

    private void Draw(ulong pointer, ShaderProgramInfo? pixel = null)
    {
        _pipelines.Graphics = Programs(
            vertexStage: new ShaderStageResources(Plain, new ResourceSnapshot()),
            pixelStage: new ShaderStageResources(pixel ?? Reading, new ResourceSnapshot
            {
                DeviceAddressRanges = [new DeviceAddressRange(0, pointer, 0x100, Planned: true, Written: pixel == Storing)],
            }));
        _banks.MarkWritten(1u << (int)RegisterStamp.ShaderPrograms);
        _host.ItemSequence = ++_sequence;
        _executor.DrawIndexed(1, _banks, Indexed(3));
    }

    private int Count(string prefix) => _host.Calls.Count(call => call.StartsWith(prefix, StringComparison.Ordinal));

    [Fact]
    public void ADrawWithTheSameRangesReplaysAndOneWithOthersIsBoundAgain()
    {
        Draw(0x1000);
        Draw(0x1000);
        Draw(0x2000);

        Assert.Equal(3, Count("draw_indexed "));
        Assert.Equal(1, Count("commit Graphics"));
        Assert.Equal(1, Count("replay_draw"));
        Assert.Equal(1, Count("replay_rebound vertex=False pixel=True"));
        Assert.Contains("pointer_replays=2 ", RenderRecorderStatistics.TakeInPlaceReport(), StringComparison.Ordinal);
    }

    // The switch at 0, a host that binds no ranges again, and a program that stores through a pointer: the full path, unsealed.
    [Theory]
    [InlineData("off")]
    [InlineData("host")]
    [InlineData("stores")]
    public void AnythingElseTakesTheFullPath(string reason)
    {
        if (reason == "off") LiveSwitches.DrawReplayPointerReads.SetNow(0);
        _host.ReplaysPointerReads = reason != "host";
        _ = DrawRepeat.TakeReport();
        Draw(0x1000, reason == "stores" ? Storing : Reading);
        Draw(0x1000, reason == "stores" ? Storing : Reading);

        Assert.Equal(2, Count("commit Graphics"));
        Assert.Equal(0, Count("replay_"));
        Assert.Equal(0, Count("seal_draw"));
        // A fragment store leaves the targets unkept, and then arming is not even asked.
        Assert.Contains(reason == "stores" ? " unarmed=() " : " unarmed=(arm_stores=2) arm_stores_by=(memory_use=2) ", DrawRepeat.TakeReport(), StringComparison.Ordinal);
    }

    // The switch flips while a draw is sealed: the next draw of it takes the full path, either way.
    [Fact]
    public void WhatWasSealedUnderAnotherSwitchIsNotReplayed()
    {
        Draw(0x1000);
        LiveSwitches.DrawReplayPointerReads.SetNow(0);
        Draw(0x1000);
        LiveSwitches.DrawReplayPointerReads.SetNow(1);
        Draw(0x1000);
        Assert.Equal(3, Count("commit Graphics"));
        Draw(0x1000);
        Assert.Equal(3, Count("commit Graphics"));
        Assert.Equal(1, Count("replay_draw"));
    }

    // What else of a program that reads through pointers keeps it from sealing is counted by name, and it arms no template:
    // nothing but the replay binds its ranges again.
    [Fact]
    public void AnotherReasonAgainstTheReplayIsCountedByName()
    {
        _ = DrawRepeat.TakeReport();
        Draw(0x1000, Counting);
        Draw(0x1000, Counting);

        Assert.Equal(0, Count("seal_draw"));
        Assert.Contains("pointer_seal_refused=(pointer_object_id=2)", RenderRecorderStatistics.TakeInPlaceReport(), StringComparison.Ordinal);
        Assert.Contains("arm_stores=2", DrawRepeat.TakeReport(), StringComparison.Ordinal);
    }

    // verify: the host works the replay out, the full path draws, and a difference between them is fatal.
    [Fact]
    public void VerifyComparesTheFullPathWithTheReplay()
    {
        LiveSwitches.DrawReplayPointerReads.SetNow(2);
        Draw(0x1000);
        Draw(0x2000);

        Assert.Equal(2, Count("commit Graphics"));
        Assert.Equal(0, Count("replay_"));
        Assert.Equal(1, Count("expect_replay vertex=False pixel=True"));
        Assert.Equal(1, Count("compare_replay"));
        Assert.Contains("pointer_replays=0 pointer_verified=1 ", RenderRecorderStatistics.TakeInPlaceReport(), StringComparison.Ordinal);

        _host.ReplayDifference = "planted";
        var message = Assert.ThrowsAny<Exception>(() => Draw(0x3000)).Message;
        Assert.Contains("SHARPEMU_DRAW_REPLAY_POINTER_READS=verify", message, StringComparison.Ordinal);
        Assert.Contains("planted", message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("0", 0)]
    [InlineData("1", 1)]
    [InlineData("verify", 2)]
    [InlineData("census", null)]
    public void ParsesTheSwitch(string text, int? expected) => Assert.Equal(expected, LiveSwitches.DrawReplayPointerReads.Parse(text));
}
