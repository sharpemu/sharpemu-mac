// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Metal;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// DPP reads of the quad in programs some of whose branches each lane takes alone: one shuffle where all four lanes are there
// (Gen5SingleLanePlan.LanesAreTogether).
public sealed partial class MslPixelSingleLaneTests
{
    private static readonly (string Name, uint Flags)[] QuadModes = [("plain", 0u), ("bound", 0x80000u), ("fi", 0x40000u)];

    // v_mov_b32 destination, source quad_perm:control
    private static uint[] QuadRead(uint destination, uint source, uint control, uint flags = 0) =>
        [Vop1(1, destination, 0xFA), 0xFF000000 | flags | (control << 8) | source];

    // EXEC without the lanes of some columns, so that a quad has lanes of both kinds.
    private static readonly uint[] SomeLanes = [MovB64(Live, Exec), Vopc(CmpGtF32, Literal, 4), F(1.7f), AndB64(Exec, Exec, Vcc)];

    private static readonly uint[] LaneBody = If([.. Store, Mov(10, 242)]);

    // Each lane stores and leaves the loop after as many rounds as the low bits of its column say.
    private static uint[] LaneLoop(params uint[] inside)
    {
        uint[] body = [Vop2(0x25, 13, Zero + 1, 13), .. Store, .. inside];
        return
        [
            MovB64(Data, Exec), Vop2(0x1B, 12, Zero + 3, 2), Mov(13, Zero),
            Vopc(CmpLtU32, V(13), 12), AndB64(Exec, Exec, Vcc), Sopp(Execz, body.Length + 1), .. body, Sopp(BranchAlways, -(body.Length + 4)),
            MovB64(Exec, Data),
        ];
    }

    // By name: the program, its reads with one shuffle, and how many of its branches are the wave's.
    private static readonly Dictionary<string, (uint[] Words, int Narrow, int OfTheWave)> QuadsBesideLaneBranches = new(StringComparer.Ordinal)
    {
        ["around-a-body"] =
        ([
            .. SomeLanes, .. QuadRead(9, 8, 0xB1), Vopc(CmpEqU32, Zero, 6), .. LaneBody, .. QuadRead(11, 10, 0x4E), .. Store,
            MovB64(Exec, Live), .. ExportAndEnd,
        ], 2, 0),
        // The body with the read is the wave's, the one beside it is not.
        ["inside-a-body"] =
        ([
            .. SomeLanes, Vopc(CmpEqU32, Zero, 6), .. LaneBody, Vopc(CmpGtF32, Literal, 5), F(1.1f), .. If(QuadRead(9, 10, 0x55)),
            MovB64(Exec, Live), .. ExportAndEnd,
        ], 1, 1),
        ["around-a-nested-body"] =
        ([
            Vopc(CmpEqU32, Zero, 6), AndSaveexecB64(Live, Vcc),
            .. Skip(Execz, [Vopc(CmpGtF32, Literal, 4), F(1.2f), .. LaneBody, Mov(9, V(5))]), OrB64(Exec, Exec, Live),
            .. QuadRead(8, 10, 0x1B), .. ExportAndEnd,
        ], 1, 0),
        ["around-a-loop"] =
        ([.. QuadRead(9, 8, 0xF5), .. LaneLoop(Mov(10, V(5))), .. QuadRead(11, 13, 0xB1), Vop1(6, 11, V(11)), .. ExportAndEnd], 2, 0),
        // A lane out of the loop is away for all of it.
        ["inside-a-loop"] =
        ([.. LaneLoop(QuadRead(10, 13, 0xB1)), Vop1(6, 10, V(10)), Vopc(CmpEqU32, Zero, 6), .. LaneBody, .. ExportAndEnd], 1, 1),
        // The lanes that are off leave the program there; the others end it in the body.
        ["before-the-end-in-a-body"] =
        ([
            .. QuadRead(9, 8, 0xA0), .. SomeLanes, .. Skip(Execz, [.. Store, Mov(10, 242), .. ExportWithoutMask]), 0xBF810000,
        ], 1, 0),
        // A read behind the way out keeps every lane in.
        ["behind-a-way-out"] =
        ([
            .. SomeLanes, .. Skip(Execz, [.. Store, .. QuadRead(9, 8, 0xB1), .. ExportWithoutMask]), 0xBF810000,
        ], 1, 1),
    };

    private static int NarrowReads(string source) => Regex.Matches(source, @"= quad_(shuffle|broadcast)\(\(exec \? ").Count;

    // Each branch of the wave asks simd_any, so a program with more branches than that has one its lanes take alone.
    private static int WaveBranches(string source) => source.Split("simd_any(exec)").Length - 1;

    private static int Branches(uint[] words) => words.Count(static word => word >> 16 == 0xBF80 + Execz);

    public static TheoryData<string> QuadPrograms => [.. QuadsBesideLaneBranches.Keys];

    [Theory]
    [MemberData(nameof(QuadPrograms))]
    public void AQuadReadIsOneShuffleWhereNoLaneIsAway(string name)
    {
        var (words, narrow, ofTheWave) = QuadsBesideLaneBranches[name];
        var shader = Compile(words, SimdLaneBits);
        Assert.True(shader.MasksHoldLaneBits, shader.WaveLanesReason);
        Assert.Equal((narrow, ofTheWave), (NarrowReads(shader.Source), WaveBranches(shader.Source)));
    }

    [Fact]
    public void QuadReadsBesideLaneBranchesDrawTheSamePicture() =>
        DrawBothForms(QuadsBesideLaneBranches.ToDictionary(static pair => pair.Key, static pair => pair.Value.Words, StringComparer.Ordinal),
            static shader => shader.MasksHoldLaneBits, Ballots with { RunningLaneSwizzles = false });

    // A read of the row crosses quads and is never one of the quad.
    [Fact]
    public void ARowReadStaysWide()
    {
        var source = Compile([Vopc(CmpEqU32, Zero, 6), .. LaneBody, Vop1(1, 9, 0xFA), 0xFF01110A, .. ExportAndEnd], SimdLaneBits).Source;
        Assert.Equal(0, WaveBranches(source));
        Assert.Equal(0, NarrowReads(source));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void RandomQuadReadsDrawTheSamePicture(int part)
    {
        var programs = Enumerable.Range(0, 24).ToDictionary(
            index => $"random quads {(part * 24) + index}", index => new RandomProgram((part * 24) + index, readsQuads: true).Words,
            StringComparer.Ordinal);
        var both = programs.Values.Count(static words =>
            Compile(words, SimdLaneBits) is { MasksHoldLaneBits: true } shader && NarrowReads(shader.Source) != 0 &&
            WaveBranches(shader.Source) < Branches(words));
        output.WriteLine($"{both} programs with a narrow read beside a branch of the lanes");
        Assert.True(both >= 4, "the programs no longer have both");
        DrawBothForms(programs, static _ => true, Ballots with { RunningLaneSwizzles = false }, isRandom: true);
    }
}
