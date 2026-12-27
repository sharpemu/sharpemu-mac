// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Iced.Intel;
using SharpEmu.Core.Loader;
using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Libs.Tests.Loader;

public sealed class RageSceneScaleTests
{
    private const ulong CodeBase = 0x800000000UL;
    private const ulong DataBase = 0x80A000000UL;
    private const int Upscaler = 0x100;
    private const int Pssr = 0x200;
    private const int OwnScale = 0x10;
    private const int Smallest = 0x14;
    private const int Table = 0x20;
    private static readonly float[] Levels = [0.7692308f, 0.6666667f, 0.5882353f, 0.5f];

    private static (byte[] Code, byte[] Data) Build()
    {
        var code = Enumerable.Repeat((byte)0xCC, 0x300).ToArray();
        // The console upscaler's two methods: set both scales to the constant, then answer the scaled size.
        new byte[] { 0xC4, 0xE2, 0x79, 0x18, 0x05, 0, 0, 0, 0, 0xC5, 0xF8, 0x13, 0x87, 0x90, 0, 0, 0, 0xC3 }.CopyTo(code, Upscaler);
        new byte[]
        {
            0xC5, 0xFA, 0x10, 0x87, 0x90, 0, 0, 0, 0xC5, 0xFA, 0x10, 0x0D, 9, 9, 9, 9, 0xC4, 0xE2, 0x79, 0x18, 0x15, 0, 0, 0, 0,
            0xC5, 0xF2, 0x5D, 0xC8, 0xC5, 0xFA, 0xC2, 0x05, 9, 9, 9, 9, 0x01, 0xC5, 0xE2, 0x2A, 0xD9, 0xC4, 0xE3, 0x71, 0x4A, 0xC2, 0,
            0xC5, 0xFA, 0x59, 0xCB, 0xC4, 0xC1, 0x5A, 0x2A, 0xD0, 0xC5, 0xFA, 0x59, 0xC2, 0xC5, 0xFA, 0x2C, 0xC1, 0x89, 0x06,
            0xC5, 0xFA, 0x2C, 0xC0, 0x89, 0x02, 0xC3,
        }.CopyTo(code, Upscaler + 0x20);
        Point(code, Upscaler + 5, DataBase + OwnScale);
        Point(code, Upscaler + 0x20 + 21, DataBase + Smallest);

        // PSSR's size method.
        new byte[]
        {
            0x41, 0x81, 0xF8, 0x70, 0x08, 0, 0, 0x75, 0x1A, 0x81, 0xF9, 0, 0x0F, 0, 0, 0x75, 0x12, 0x83, 0xF8, 0x03, 0x75, 0x0D,
            0xC7, 0x06, 0xC0, 0x08, 0, 0, 0xB8, 0xEC, 0x04, 0, 0, 0xEB, 0x3A, 0xFF, 0xC8, 0x83, 0xF8, 0x03, 0x77, 0x10, 0x89, 0xC0,
            0x48, 0x8D, 0x3D, 0, 0, 0, 0, 0xC5, 0xFA, 0x10, 0x04, 0x87,
        }.CopyTo(code, Pssr);
        Point(code, Pssr + 47, DataBase + Table);

        var data = new byte[0x40];
        BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(OwnScale), 2f / 3f);
        BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(Smallest), 0.2f);
        for (var level = 0; level < Levels.Length; level++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(data.AsSpan(Table + level * 4), Levels[level]);
        }

        return (code, data);
    }

    private static void Point(byte[] code, int displacement, ulong target) =>
        BinaryPrimitives.WriteInt32LittleEndian(
            code.AsSpan(displacement), checked((int)((long)target - (long)(CodeBase + (ulong)displacement + 4))));

    private static List<EngineResolution.Segment> Segments((byte[] Code, byte[] Data) image) =>
        [new(CodeBase, image.Code, Executable: true), new(DataBase, image.Data, Executable: false)];

    // The scale the patched method loads: follow its operand the way the processor does.
    private static float LoadedScale((byte[] Code, byte[] Data) image, RageSceneScale.Plan plan)
    {
        foreach (var write in plan.Writes)
        {
            var (bytes, start) = write.Address >= DataBase ? (image.Data, DataBase) : (image.Code, CodeBase);
            write.Bytes.CopyTo(bytes, (int)(write.Address - start));
        }

        var target = CodeBase + Upscaler + 9 + (ulong)(long)BinaryPrimitives.ReadInt32LittleEndian(image.Code.AsSpan(Upscaler + 5));
        return target >= DataBase
            ? BinaryPrimitives.ReadSingleLittleEndian(image.Data.AsSpan((int)(target - DataBase)))
            : BinaryPrimitives.ReadSingleLittleEndian(image.Code.AsSpan((int)(target - CodeBase)));
    }

    [Theory]
    [InlineData(1920u, 1080u, 960u, 540u)]
    [InlineData(1920u, 1080u, 1152u, 648u)]
    [InlineData(2560u, 1440u, 1600u, 900u)]
    [InlineData(2560u, 1440u, 1280u, 720u)]
    [InlineData(2560u, 1440u, 960u, 540u)]
    [InlineData(3840u, 2160u, 1920u, 1080u)]
    [InlineData(3840u, 2160u, 1600u, 900u)]
    [InlineData(3840u, 2160u, 1280u, 720u)]
    [InlineData(3840u, 2160u, 960u, 540u)]
    public void ACapGivesExactlyItsSizeInTheTitlesArithmetic(uint width, uint height, uint sceneWidth, uint sceneHeight)
    {
        var image = Build();
        var plan = RageSceneScale.PlanUpscaler(Segments(image), width, height, (sceneWidth, sceneHeight))!;

        Assert.Equal((sceneWidth, sceneHeight), (plan.SceneWidth, plan.SceneHeight));
        var scale = LoadedScale(image, plan);
        Assert.Equal(sceneWidth, (uint)(scale * (float)width));
        Assert.Equal(sceneHeight, (uint)(scale * (float)height));

        // The loader's later passes decode through the padding: whatever the scale, it stays instructions and the next
        // method still starts at one.
        var decoder = Decoder.Create(64, image.Code[Upscaler..(Upscaler + 0x28)]);
        while (decoder.IP < 0x20)
        {
            Assert.NotEqual(Code.INVALID, decoder.Decode().Code);
        }

        Assert.Equal(0x20UL, decoder.IP);

        // The shared constant and the code around the operand stay as they were.
        Assert.Equal(2f / 3f, BinaryPrimitives.ReadSingleLittleEndian(image.Data.AsSpan(OwnScale)));
        var untouched = Build().Code;
        untouched.AsSpan(Upscaler + 5, 4).Clear();
        untouched.AsSpan(Upscaler + 19, 5).Clear();
        image.Code.AsSpan(Upscaler + 5, 4).Clear();
        image.Code.AsSpan(Upscaler + 19, 5).Clear();
        Assert.Equal(untouched, image.Code);
    }

    [Theory]
    [InlineData(1600u, 900u)]
    [InlineData(1280u, 720u)]
    [InlineData(3840u, 2160u)]
    public void ACapAtOrAboveTheTitlesOwnSizeChangesNothing(uint capWidth, uint capHeight)
    {
        var plan = RageSceneScale.PlanUpscaler(Segments(Build()), 1920, 1080, (capWidth, capHeight))!;

        Assert.Empty(plan.Writes);
        Assert.Equal((1280u, 720u), (plan.SceneWidth, plan.SceneHeight));
    }

    [Fact]
    public void TheSceneNeverGoesBelowTheTitlesSmallestScale()
    {
        var image = Build();
        var plan = RageSceneScale.PlanUpscaler(Segments(image), 3840, 2160, (640, 360))!;

        Assert.Equal((768u, 432u), (plan.SceneWidth, plan.SceneHeight));
        Assert.Equal(0.2f, LoadedScale(image, plan));
    }

    [Theory]
    [InlineData(1000u, 1000u)]
    [InlineData(1200u, 500u)]
    public void ACapOfAnotherShapeKeepsTheDisplaysShape(uint capWidth, uint capHeight)
    {
        var plan = RageSceneScale.PlanUpscaler(Segments(Build()), 1920, 1080, (capWidth, capHeight))!;

        Assert.InRange(plan.SceneWidth, 1u, capWidth);
        Assert.InRange(plan.SceneHeight, 1u, capHeight);
        Assert.Equal(1920.0 / 1080.0, plan.SceneWidth / (double)plan.SceneHeight, 0.01);
        Assert.True(plan.SceneWidth == capWidth || plan.SceneHeight == capHeight);
    }

    [Fact]
    public void OtherCodeASecondSiteOrAScaleThatIsNoFractionIsNotTouched()
    {
        var other = Build();
        other.Code[Upscaler + 13] = 0x98; // stores to another field
        Assert.Null(RageSceneScale.PlanUpscaler(Segments(other), 1920, 1080, (960, 540)));

        var occupied = Build();
        occupied.Code[Upscaler + 21] = 0x90; // the padding is not free
        Assert.Null(RageSceneScale.PlanUpscaler(Segments(occupied), 1920, 1080, (960, 540)));

        var twice = Build();
        twice.Code.AsSpan(Upscaler, 0x70).CopyTo(twice.Code.AsSpan(0x280));
        Assert.Null(RageSceneScale.PlanUpscaler(Segments(twice), 1920, 1080, (960, 540)));

        foreach (var scale in new[] { 0f, 1.5f, float.NaN })
        {
            var strange = Build();
            BinaryPrimitives.WriteSingleLittleEndian(strange.Data.AsSpan(OwnScale), scale);
            Assert.Null(RageSceneScale.PlanUpscaler(Segments(strange), 1920, 1080, (960, 540)));
        }
    }

    [Fact]
    public void PssrLevelsAboveTheCapAreLoweredAndTheOthersKept()
    {
        var plan = RageSceneScale.PlanPssr(Segments(Build()), 1920, 1080, (1152, 648))!;

        var table = Assert.Single(plan.Writes);
        Assert.Equal(DataBase + Table, table.Address);
        var levels = Enumerable.Range(0, 4).Select(level => BinaryPrimitives.ReadSingleLittleEndian(table.Bytes.AsSpan(level * 4))).ToArray();
        Assert.Equal((1152u, 648u), ((uint)(levels[0] * 1920f), (uint)(levels[0] * 1080f)));
        Assert.Equal(levels[0], levels[1]);
        Assert.Equal(Levels[2..], levels[2..]);
        Assert.Equal((1152u, 648u), (plan.SceneWidth, plan.SceneHeight));
    }

    [Theory]
    [InlineData(1280u, 720u, true)]
    [InlineData(2560u, 1440u, false)] // 2240x1260 is inside this cap
    public void PssrsSpelledOutSizeGoesOnlyWhenItIsAboveTheCap(uint capWidth, uint capHeight, bool skipped)
    {
        var plan = RageSceneScale.PlanPssr(Segments(Build()), 3840, 2160, (capWidth, capHeight))!;

        var jump = plan.Writes.Where(write => write.Address == CodeBase + Pssr + 7).ToArray();
        Assert.Equal(skipped ? 1 : 0, jump.Length);
        Assert.All(jump, write => Assert.Equal(new byte[] { 0xEB }, write.Bytes));
    }

    [Fact]
    public void ACapAbovePssrsLargestLevelChangesNothing()
    {
        Assert.Empty(RageSceneScale.PlanPssr(Segments(Build()), 1920, 1080, (1600, 900))!.Writes);
    }

    [Fact]
    public void APssrTableWithAnotherReaderIsLeftAlone()
    {
        var image = Build();
        new byte[] { 0xC5, 0xFA, 0x10, 0x05, 0, 0, 0, 0 }.CopyTo(image.Code, 0x20); // vmovss xmm0, [table + 8]
        Point(image.Code, 0x24, DataBase + Table + 8);

        Assert.Null(RageSceneScale.PlanPssr(Segments(image), 1920, 1080, (960, 540)));
    }

    [Fact]
    public void ApplyWritesBothPathsAndSaysWhetherItKnowsTheEngine()
    {
        var image = Build();
        var memory = new WriteLog();

        Assert.True(RageSceneScale.Apply(memory, Segments(image), 1920, 1080, (960, 540)));
        Assert.Equal(
            [CodeBase + Upscaler + 19, CodeBase + Upscaler + 5, DataBase + Table],
            memory.Writes.Select(write => write.Address));

        // Without the upscaler's code the other path is capped all the same, and the user is told which one is not.
        var half = new WriteLog();
        Array.Clear(image.Code, (int)Upscaler, 32);
        var warnings = new List<string>();
        Assert.True(RageSceneScale.Apply(half, Segments(image), 1920, 1080, (960, 540), warnings.Add));

        Assert.Equal([DataBase + Table], half.Writes.Select(write => write.Address));
        Assert.StartsWith("the scene cap was not applied to the console's upscaler", Assert.Single(warnings));

        var unknown = new WriteLog();
        Assert.False(RageSceneScale.Apply(unknown, [new(CodeBase, new byte[0x100], Executable: true)], 1920, 1080, (960, 540)));
        Assert.Empty(unknown.Writes);
    }

    // The console's upscaler does not go below a fifth of the display: a cap under that is written as far as it goes, and said.
    [Theory]
    [InlineData(3840u, 2160u, 640u, 360u, "768x432")]
    [InlineData(1920u, 1080u, 960u, 540u, null)]
    [InlineData(1920u, 1080u, 3840u, 2160u, null)]
    public void ACapTheTitlesSmallestScaleIsAboveIsReportedAsNotReached(
        uint width, uint height, uint capWidth, uint capHeight, string? scene)
    {
        var warnings = new List<string>();
        Assert.True(RageSceneScale.Apply(new WriteLog(), Segments(Build()), width, height, (capWidth, capHeight), warnings.Add));

        if (scene is null)
        {
            Assert.Empty(warnings);
            return;
        }

        var warning = Assert.Single(warnings, text => text.Contains(scene, StringComparison.Ordinal));
        Assert.StartsWith($"the scene cap of {capWidth}x{capHeight} was not reached for the console's upscaler", warning);
    }

    private sealed class WriteLog : ICpuMemory
    {
        public List<(ulong Address, byte[] Bytes)> Writes { get; } = [];

        public bool TryRead(ulong virtualAddress, Span<byte> destination) => false;

        public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source)
        {
            Writes.Add((virtualAddress, source.ToArray()));
            return true;
        }
    }
}
