// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// SHARPEMU_DRAW_RETAIN (RenderRecorder.Retain.cs): the switch, the content key a retained basis is found by, which
// adjacent-replay misses may look one up, and that every refusal is reported by its name.
public sealed class DrawRetainTests
{
    [Theory]
    [InlineData(null, DrawRetain.RetainMode.Off)]
    [InlineData("", DrawRetain.RetainMode.Off)]
    [InlineData("0", DrawRetain.RetainMode.Off)]
    [InlineData("off", DrawRetain.RetainMode.Off)]
    [InlineData("1", DrawRetain.RetainMode.On)]
    [InlineData(" On ", DrawRetain.RetainMode.On)]
    [InlineData("verify", DrawRetain.RetainMode.Verify)]
    public void ParsesTheSwitch(string? value, DrawRetain.RetainMode expected) =>
        Assert.Equal(expected, DrawRetain.Parse(value));

    [Fact]
    public void RefusesAnUnknownValue() =>
        Assert.Throws<InvalidOperationException>(() => DrawRetain.Parse("census"));

    private static ShaderStageResources Stage(uint[] table, uint[] userData, uint imageWord = 7, ulong shaderBase = 0x1000) =>
        new(null, new ResourceSnapshot
        {
            Images = [[imageWord, 2, 3, 4, 5, 6, 7, 8]],
            Samplers = [[9, 10, 11, 12]],
            Buffers = [[13, 14, 15, 16]],
            FlattenedResourceTable = table,
            UserData = userData,
        }, shaderBase);

    private static readonly VertexInputBuffer[] Buffers = [new(0x2000, 16, 4)];

    private static ulong Key(in ShaderStageResources vertex, in ShaderStageResources pixel, bool pixelActive = true,
        VertexInputBuffer[]? buffers = null, ShaderProgram? vertexProgram = null) =>
        RenderRecorder.RetainKey(vertex, pixel, pixelActive, vertexProgram ?? new ShaderProgram(1), new ShaderProgram(2),
            buffers ?? Buffers, []);

    // Equal words in other arrays, and other user data (which the host patches), give the same key.
    [Fact]
    public void TheKeyIsTheContentWithoutTheUserData()
    {
        var first = Key(Stage([1, 2, 3], [0x10, 0x20]), Stage([4, 5], [0x30]));
        var second = Key(Stage([1, 2, 3], [0x99, 0x98]), Stage([4, 5], [0x97]));
        Assert.Equal(first, second);
    }

    // Anything the replay compares moves the key: a table word, a descriptor word, the shader base, the program handle,
    // the vertex input, the pixel stage's activity.
    [Fact]
    public void EveryComparedInputMovesTheKey()
    {
        var basis = Key(Stage([1, 2, 3], []), Stage([4, 5], []));
        Assert.NotEqual(basis, Key(Stage([1, 2, 4], []), Stage([4, 5], [])));
        Assert.NotEqual(basis, Key(Stage([1, 2, 3], []), Stage([4, 6], [])));
        Assert.NotEqual(basis, Key(Stage([1, 2, 3], [], imageWord: 8), Stage([4, 5], [])));
        Assert.NotEqual(basis, Key(Stage([1, 2, 3], [], shaderBase: 0x2000), Stage([4, 5], [])));
        Assert.NotEqual(basis, Key(Stage([1, 2, 3], []), Stage([4, 5], []), vertexProgram: new ShaderProgram(3)));
        Assert.NotEqual(basis, Key(Stage([1, 2, 3], []), Stage([4, 5], []), buffers: [new(0x2000, 16, 5)]));
        Assert.NotEqual(basis, Key(Stage([1, 2, 3], []), Stage([4, 5], []), pixelActive: false));
    }

    // With no pixel stage its resources are not part of the key.
    [Fact]
    public void AnInactivePixelStageIsNotKeyed() =>
        Assert.Equal(
            Key(Stage([1], []), Stage([4, 5], []), pixelActive: false),
            Key(Stage([1], []), Stage([6], []), pixelActive: false));

    // The comparisons with the previous draw (0-20, program handles 23) and an unsealed previous draw (30) look a basis
    // up; the draws the replay never takes (indexed runs, targets not kept, other kinds, writes, stores, traces: 24-29)
    // and the refusals inside the preparation (attachments 21, host 22) do not, nor do device-address ranges and heaps
    // (8, 9, 17, 18), which are never sealed.
    [Fact]
    public void OnlyComparisonMissesLookABasisUp()
    {
        for (var reason = 0; reason <= 20; reason++)
        {
            Assert.Equal(reason is not (8 or 9 or 17 or 18), RenderRecorder.RetainableMiss(reason));
        }

        Assert.True(RenderRecorder.RetainableMiss(23));
        Assert.True(RenderRecorder.RetainableMiss(30));
        foreach (var reason in new[] { -1, 21, 22, 24, 25, 26, 27, 28, 29 })
        {
            Assert.False(RenderRecorder.RetainableMiss(reason), $"reason {reason}");
        }
    }

    // Each refusal is counted under its own name, and the report names every one that was counted.
    [Fact]
    public void EveryRefusalIsReportedByName()
    {
        _ = DrawRetain.TakeReport();
        for (var refusal = DrawRetain.Refusal.NoEntry; refusal < DrawRetain.Refusal.Count; refusal++)
        {
            Assert.False(DrawRetain.Refuse(refusal));
        }

        for (var refusal = DrawRetain.CaptureRefusal.HostOff; refusal < DrawRetain.CaptureRefusal.Count; refusal++)
        {
            DrawRetain.RefuseCapture(refusal);
        }

        var report = DrawRetain.TakeReport();
        for (var refusal = DrawRetain.Refusal.NoEntry; refusal < DrawRetain.Refusal.Count; refusal++)
        {
            Assert.Contains(DrawRetain.RefusalName(refusal) + ":1", report);
        }

        foreach (var name in new[] { "host_off:1", "unsealed:1", "stale:1", "images:1" })
        {
            Assert.Contains(name, report);
        }

        Assert.Contains("refused=[none]", DrawRetain.TakeReport());
    }
}
