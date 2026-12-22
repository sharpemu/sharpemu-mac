// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// SHARPEMU_DRAW_REPEAT is on unless turned off: 0 takes the full path for every draw, verify and census keep their
// meaning, and anything else is refused loudly.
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

    private static DrawRepeat.ArmRefusal? RefuseArm(ResolvedDraw record) =>
        RenderRecorder.RefuseArm(record, in record.State, new VertexInputInfo(), new PixelInputInfo(), in record.Draw, in record.Emission);

    // A record's call-record callees may store where no binding says so (ResolvedDraw.WritesGuestMemory alone names them).
    [Fact]
    public void ADrawThatMayStoreAnywhereArmsNoRepeat()
    {
        Assert.Equal(DrawRepeat.ArmRefusal.Stores, RefuseArm(new ResolvedDraw { Kind = ResolvedDrawKind.Draw, WritesGuestMemory = true }));
        Assert.Equal(DrawRepeat.ArmRefusal.Stores, RefuseArm(new ResolvedDraw { Kind = ResolvedDrawKind.Draw, WritesMemory = true }));
        Assert.NotEqual(DrawRepeat.ArmRefusal.Stores, RefuseArm(new ResolvedDraw { Kind = ResolvedDrawKind.Draw }));
    }

    [Fact]
    public void ADrawThatMayBeAMetadataClearArmsNoRepeat() =>
        Assert.Equal(DrawRepeat.ArmRefusal.MetadataClear,
            RefuseArm(new ResolvedDraw { Kind = ResolvedDrawKind.Draw, MayBeMetadataClear = true }));
}
