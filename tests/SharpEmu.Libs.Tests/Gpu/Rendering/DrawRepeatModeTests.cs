// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// SHARPEMU_DRAW_REPEAT is on unless turned off: 0 takes the full path for every draw, verify and census keep their
// meaning, and anything else is refused loudly.
[Collection(SchedulingStateCollection.Name)]
public sealed class DrawRepeatModeTests
{
    [Theory]
    [InlineData(null, DrawRepeat.RepeatMode.On)]
    [InlineData("", DrawRepeat.RepeatMode.On)]
    [InlineData("0", DrawRepeat.RepeatMode.Off)]
    [InlineData("off", DrawRepeat.RepeatMode.Off)]
    [InlineData("1", DrawRepeat.RepeatMode.On)]
    [InlineData(" On ", DrawRepeat.RepeatMode.On)]
    [InlineData("verify", DrawRepeat.RepeatMode.Verify)]
    [InlineData("census", DrawRepeat.RepeatMode.Census)]
    public void ParsesTheSwitch(string? value, DrawRepeat.RepeatMode expected) =>
        Assert.Equal(expected, DrawRepeat.Parse(value));

    [Fact]
    public void RefusesAnUnknownValue() =>
        Assert.Throws<InvalidOperationException>(() => DrawRepeat.Parse("2"));

    private static List<(string Name, object? Value)> State(ulong submission, nint encoder, string scissor) =>
    [
        (DrawRepeat.SubmissionEntry, submission),
        (DrawRepeat.PlacePrefix + "encoder", encoder),
        ("scissor", scissor),
    ];

    [Fact]
    public void AnotherEncoderInTheSameSubmissionIsADifference()
    {
        var difference = Assert.Single(DrawRepeat.StateDifferences(State(7, 1, "a"), State(7, 2, "a"), out var apart));
        Assert.StartsWith("place.encoder", difference, StringComparison.Ordinal);
        Assert.False(apart);
    }

    [Fact]
    public void ACommittedCommandBufferChangesThePlaceAlone()
    {
        Assert.Empty(DrawRepeat.StateDifferences(State(7, 1, "a"), State(8, 2, "a"), out var apart));
        Assert.True(apart);
        var difference = Assert.Single(DrawRepeat.StateDifferences(State(7, 1, "a"), State(8, 2, "b"), out _));
        Assert.StartsWith("scissor", difference, StringComparison.Ordinal);
    }

    [Fact]
    public void EntriesThatDoNotPairUpAreADifference()
    {
        Assert.Single(DrawRepeat.StateDifferences(State(7, 1, "a"), State(7, 1, "a")[..2], out _));
        Assert.NotEmpty(DrawRepeat.StateDifferences([("viewport", 1)], [("scissor", 1)], out _));
    }

    private static DrawRepeat.ArmRefusal? RefuseArm(ResolvedDraw record)
    {
        record.State.Programs = RenderExecutorFixtures.Programs();
        return RenderRecorder.RefuseArm(record, in record.State, new VertexInputInfo(), new PixelInputInfo(), in record.Draw, in record.Emission);
    }

    // A record's call-record callees may store where no binding says so (ResolvedDraw.WritesGuestMemory alone names them).
    [Fact]
    public void ADrawThatMayStoreAnywhereArmsNoRepeat()
    {
        Assert.Equal(DrawRepeat.ArmRefusal.Stores, RefuseArm(new ResolvedDraw { Kind = ResolvedDrawKind.Draw, WritesGuestMemory = true }));
        Assert.Equal(DrawRepeat.ArmRefusal.Stores, RefuseArm(new ResolvedDraw { Kind = ResolvedDrawKind.Draw, WritesMemory = true }));
        Assert.NotEqual(DrawRepeat.ArmRefusal.Stores, RefuseArm(new ResolvedDraw { Kind = ResolvedDrawKind.Draw }));
    }

    // A device-address read alone (WritesMemory) arms where whoever draws the template binds the ranges again; a store never does.
    [Fact]
    public void ADrawThatOnlyReadsThroughPointersArmsWhereItsRangesAreBoundAgain()
    {
        static DrawRepeat.ArmRefusal? Refuse(ResolvedDraw record) => RenderRecorder.RefuseArm(record, in record.State,
            new VertexInputInfo(), new PixelInputInfo(), in record.Draw, in record.Emission, pointersRebound: true);

        Assert.NotEqual(DrawRepeat.ArmRefusal.Stores, Refuse(new ResolvedDraw { Kind = ResolvedDrawKind.Draw, WritesMemory = true }));
        Assert.Equal(DrawRepeat.ArmRefusal.Stores,
            Refuse(new ResolvedDraw { Kind = ResolvedDrawKind.Draw, WritesMemory = true, WritesGuestMemory = true }));
        Assert.Equal(DrawRepeat.ArmRefusal.Stores,
            Refuse(new ResolvedDraw { Kind = ResolvedDrawKind.Draw, WritesMemory = true, WriteStages = GpuPipelineStage.FragmentShaderBit }));
    }

    // A draw without an index buffer arms unless its switch is off, with counts of the GPU too; an indexed one with those does not.
    [Fact]
    public void ADrawWithoutAnIndexBufferArmsUnlessItsSwitchIsOff()
    {
        static ResolvedDraw Draw(ulong record = 0, uint count = 3, bool indexed = false) => new()
        {
            Kind = ResolvedDrawKind.Draw, PrimitiveType = GuestPrimitiveType.TriangleList,
            Draw = new DrawCall("DrawAuto", RecordedOperation.DrawIndexAuto, count, 1, 0),
            Emission = new DrawEmission(indexed, 0, 0, 0, IndirectArgumentsAddress: record),
        };

        var saved = LiveSwitches.DrawDeltaNonIndexed.Value;
        try
        {
            foreach (var on in (int[])[1, 2])
            {
                LiveSwitches.DrawDeltaNonIndexed.SetNow(on);
                // Past everything but the vertex program, which the record has none of.
                Assert.Equal(DrawRepeat.ArmRefusal.DeviceAddresses, RefuseArm(Draw()));
                Assert.Equal(DrawRepeat.ArmRefusal.DeviceAddresses, RefuseArm(Draw(record: 0x1000, count: 0)));
                Assert.Equal(DrawRepeat.ArmRefusal.Emission, RefuseArm(Draw(record: 0x1000, indexed: true)));
                Assert.Equal(DrawRepeat.ArmRefusal.ZeroCount, RefuseArm(Draw(count: 0)));
            }

            LiveSwitches.DrawDeltaNonIndexed.SetNow(0);
            Assert.Equal(DrawRepeat.ArmRefusal.Emission, RefuseArm(Draw()));
        }
        finally
        {
            LiveSwitches.DrawDeltaNonIndexed.SetNow(saved);
        }
    }

    // arm_stores_by: the fragment stage before any other written stage, a store no stage names before a mere use.
    [Fact]
    public void ADrawRefusedForItsStoresIsCountedByWhatItStoresTo()
    {
        static ResolvedDraw Draw(GpuPipelineStage stages = GpuPipelineStage.None, bool guest = false) =>
            new() { Kind = ResolvedDrawKind.Draw, WritesMemory = true, WritesGuestMemory = guest || stages != GpuPipelineStage.None, WriteStages = stages };

        Assert.Equal(DrawRepeat.ArmStores.FragmentStage,
            RenderRecorder.ArmStoresOf(Draw(GpuPipelineStage.FragmentShaderBit | GpuPipelineStage.VertexShaderBit)));
        Assert.Equal(DrawRepeat.ArmStores.VertexStage, RenderRecorder.ArmStoresOf(Draw(GpuPipelineStage.VertexShaderBit)));
        Assert.Equal(DrawRepeat.ArmStores.GuestStore, RenderRecorder.ArmStoresOf(Draw(guest: true)));
        Assert.Equal(DrawRepeat.ArmStores.MemoryUse, RenderRecorder.ArmStoresOf(Draw()));
    }

    // arm_emission_by: counts the GPU reads before the draw not being indexed, then a fan, then patches.
    [Fact]
    public void ADrawRefusedForItsEmissionIsCountedByWhatItIsEmittedAs()
    {
        Assert.Equal(DrawRepeat.ArmEmission.Indirect,
            RenderRecorder.ArmEmissionOf(new DrawEmission(Indexed: false, 0, 0, 0, IndirectArgumentsAddress: 0x1000)));
        Assert.Equal(DrawRepeat.ArmEmission.Automatic, RenderRecorder.ArmEmissionOf(new DrawEmission(Indexed: false, 0, 0, 0)));
        Assert.Equal(DrawRepeat.ArmEmission.Fan, RenderRecorder.ArmEmissionOf(new DrawEmission(Indexed: true, 0, 0, 0, TriangleListIndices: 6)));
        Assert.Equal(DrawRepeat.ArmEmission.Patches, RenderRecorder.ArmEmissionOf(new DrawEmission(Indexed: true, 0, 0, 0, PatchControlPoints: 3)));
    }

    [Fact]
    public void ADrawThatMayBeAMetadataClearArmsNoRepeat() =>
        Assert.Equal(DrawRepeat.ArmRefusal.MetadataClear,
            RefuseArm(new ResolvedDraw { Kind = ResolvedDrawKind.Draw, MayBeMetadataClear = true }));
}
