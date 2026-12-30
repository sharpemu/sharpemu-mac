// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using SharpEmu.ShaderCompiler.Tests.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests;

public sealed class Gen5InterpolantPackingTests
{
    private const Gen5InterpolantKind Low = Gen5InterpolantKind.HalfLow, High = Gen5InterpolantKind.HalfHigh, Full = Gen5InterpolantKind.Float;

    private static Gen5ManualInterpolationPlan Plan(Gen5SmoothInput[] smooth, params (uint Location, Gen5InterpolantKind Kind, uint Channel, uint Barycentric)[] reads) => new()
    {
        Attributes = 1,
        Interpolants = [.. reads.Select(read => new Gen5Interpolant(read.Location, read.Kind, read.Barycentric)).Distinct()],
        Rewrites = [.. reads.Select((read, index) => new Gen5InterpolationRewrite((uint)index * 4, 4, read.Location, read.Channel, read.Kind, 1f, 0f, false))],
        SmoothInputs = smooth,
    };

    // The surface pair of one title: nine halves in four vectors beside three channels of a plain param.
    private static readonly (uint, Gen5InterpolantKind, uint, uint)[] NineHalves =
    [
        (1, Low, 1, 1), (1, Low, 2, 1), (1, Low, 3, 1), (1, High, 1, 1), (1, High, 2, 1), (1, High, 3, 1),
        (2, Low, 0, 1), (2, Low, 1, 1), (2, High, 0, 1),
    ];

    [Fact]
    public void NineHalvesAndAPositionTakeThreeVectors()
    {
        var plan = Plan([new(0, 0b0111, 1)], NineHalves);
        var packed = Gen5InterpolantPacking.Pack(plan, 0, enabled: true);

        Assert.Equal(12, packed.Length);
        Assert.Equal(12, packed.Select(channel => (channel.Vector, channel.Component)).Distinct().Count());
        Assert.Equal(NineHalves.Select(read => (read.Item1, read.Item2, read.Item3)).Concat([(0u, Full, 0u), (0u, Full, 1u), (0u, Full, 2u)]).ToHashSet(),
            packed.Select(channel => (channel.Location, channel.Kind, channel.Channel)).ToHashSet());
        // The f32 channels first; only a vector of nothing but halves is one of halves.
        Assert.Equal([false, true, true], packed.Where(channel => channel.Component == 0).Select(channel => channel.Halves));
        Assert.Equal((3, 2), Gen5InterpolantPacking.Count([.. packed.Select(channel => channel.Encoded)]));
        Assert.Empty(Gen5InterpolantPacking.Pack(plan, 0, enabled: false));
    }

    [Fact]
    public void AVectorEncodesItsComponents()
    {
        foreach (var channel in Gen5InterpolantPacking.Pack(Plan([new(31, 0b1111, 6)], [.. NineHalves.Select(read => read with { Item4 = 6 })]), 0, enabled: true))
        {
            Assert.True(Gen5PackedChannel.IsPacked(channel.Encoded));
            Assert.Equal(channel with { Barycentric = 0 }, Gen5PackedChannel.Decode(channel.Encoded));
            Assert.Equal((channel.Location, channel.Kind), Gen5Interpolant.Decode(channel.Encoded));
            Assert.Equal(channel.Halves, Gen5Interpolant.IsEncodedAsHalves(channel.Encoded));
        }

        Assert.False(Gen5PackedChannel.IsPacked(new Gen5Interpolant(31, Gen5InterpolantKind.Int, 6).EncodedFor(0)));
    }

    [Fact]
    public void VectorsThatGetNoFewerStayAsTheyAre()
    {
        Assert.Empty(Gen5InterpolantPacking.Pack(Plan([], (1, Low, 0, 1), (1, Low, 3, 1)), 0, enabled: true));
        Assert.Empty(Gen5InterpolantPacking.Pack(Plan([new(0, 0b1111, 1)], (1, Low, 0, 1)), 0, enabled: true));
    }

    [Fact]
    public void OnlyComponentsOfOneBarycentricShareAVector()
    {
        Assert.Empty(Gen5InterpolantPacking.Pack(Plan([new(0, 1, 2)], (1, Low, 0, 1)), 0, enabled: true));
        var packed = Gen5InterpolantPacking.Pack(Plan([new(0, 1, 2), new(3, 1, 2)], (1, Low, 0, 1), (1, High, 0, 1)), 0, enabled: true);
        Assert.All(packed.GroupBy(channel => channel.Vector), vector => Assert.Single(vector.Select(channel => channel.Barycentric).Distinct()));
        Assert.Equal(1u, packed.Max(channel => channel.Vector));
    }

    [Fact]
    public void WhatIsReadAtSampleZeroKeepsItsInterpolant()
    {
        var plan = Plan([], (1, Low, 0, 0), (1, High, 0, 0));
        Assert.Equal(2, Gen5InterpolantPacking.Pack(plan, 0, enabled: true).Length);
        Assert.Empty(Gen5InterpolantPacking.Pack(plan, PixelSampleZero.BarycentricsFlag, enabled: true));
    }

    private static Gen5ShaderInstruction Interpolate(uint pc, string opcode, uint attribute, uint channel, uint weight) =>
        new(pc, Gen5ShaderEncoding.Vintrp, opcode, [0u], [Gen5Operand.Vector(weight)], [Gen5Operand.Vector(10)],
            new Gen5InterpolationControl(attribute, channel));

    private static Gen5SmoothInput[] Smooth(uint[] controls, uint customMask, uint planned, params Gen5ShaderInstruction[] instructions) =>
        Gen5InterpolantPacking.SmoothInputs(new(0x1000, [.. instructions, ResourceTestProgram.EndProgram(0x100)]), controls, customMask,
            0b110, planned); // PERSP_CENTER in v0 and v1, PERSP_CENTROID in v2 and v3

    [Fact]
    public void APlainParamIsReadAtOneBarycentricByEverySlot()
    {
        Gen5ShaderInstruction[] both =
        [
            Interpolate(0, "VInterpP1F32", 0, 0, 0), Interpolate(4, "VInterpP2F32", 0, 0, 1),
            Interpolate(8, "VInterpP1F32", 1, 2, 0), Interpolate(12, "VInterpP2F32", 1, 2, 1),
        ];
        Assert.Equal([new Gen5SmoothInput(5, 0b101, 1)], Smooth([5, 5], 0, 0, both));
        Assert.Equal([new Gen5SmoothInput(5, 1, 1), new Gen5SmoothInput(6, 4, 1)], Smooth([5, 6], 0, 0, both));
        Assert.Empty(Smooth([5, 5 | 0x400], 0, 0, both)); // a flat slot of the same param
        Assert.Empty(Smooth([5, 5], 2, 0, both)); // a custom one
        Assert.Empty(Smooth([5, 5], 0, 2, both)); // one of the plan
        Assert.Equal([new Gen5SmoothInput(5, 1, 1)], Smooth([5, 5 | (1u << 5)], 0, 0, both)); // a default value reads no param
        Assert.Empty(Smooth([5, 5], 0, 0, [.. both, Interpolate(16, "VInterpP2F32", 1, 2, 3)])); // the centroid too
        Assert.Empty(Smooth([5, 5], 0, 0, [.. both, Interpolate(16, "VInterpP2F32", 1, 2, 9)])); // a computed weight
        Assert.Empty(Smooth([5, 5], 0, 0, [.. both, Interpolate(16, "VInterpMovF32", 1, 2, 0)])); // a vertex value
    }
}
