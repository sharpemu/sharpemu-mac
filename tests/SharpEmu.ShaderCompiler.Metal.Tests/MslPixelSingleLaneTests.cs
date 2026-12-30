// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Pixel programs that never need another lane run each fragment on its own (Gen5SingleLaneAnalysis,
/// Gen5MslTranslator.SingleLane.cs). The programs here are drawn in both forms over triangles a pixel or two wide, whose quads
/// are mostly helpers, and have to leave the same picture and the same memory; every rule of the proof has a program that breaks
/// it and stays a wave. Programs that do need another lane may still keep the fragment's own bit in their masks
/// (Gen5MslCodegenOptions.PixelLaneBits); they are drawn against the ballots in the same way.
/// </summary>
public sealed partial class MslPixelSingleLaneTests(ITestOutputHelper output)
{
    private const uint Size = 32;

    // The proof before it followed parked scalars, let unread values be and balloted numbers (MslPixelSingleLaneTests.Spills.cs).
    private static readonly Gen5MslCodegenOptions PlainProof =
        new() { PixelLaneSpills = false, PixelUnreadMasks = false, PixelMaskNumbers = false };

    private static readonly Gen5MslCodegenOptions Ballots = new() { SinglePixelLanes = false, PixelLaneBits = false, QuadWaves = false };
    private static readonly Gen5MslCodegenOptions QuadBallots = Ballots with { QuadWaves = true };
    private static readonly Gen5MslCodegenOptions SimdLaneBits = new() { QuadWaves = false };

    // SGPRs: s[0:7] the image, s[8:11] the sampler, s[12:15] the buffer, from s16 on free.
    // VGPRs: v0, v1 the position; the prologue makes v2, v3 the pixel, v4, v5 a texture coordinate, v6 its checkerboard bit,
    // v7 the pixel's byte offset in the buffer and v8..v11 a colour.
    private const uint Vcc = 106, Exec = 126, Zero = 128, One = 129, Literal = 255;
    private const uint Live = 18, Mask = 20, Data = 22;

    private static uint V(uint register) => 256 + register;

    private static uint Sop1(uint op, uint destination, uint source) => 0xBE800000u | (destination << 16) | (op << 8) | source;

    private static uint MovB64(uint destination, uint source) => Sop1(0x04, destination, source);

    private static uint NotB64(uint destination, uint source) => Sop1(0x08, destination, source);

    private static uint WqmB64(uint destination, uint source) => Sop1(0x0A, destination, source);

    private static uint AndSaveexecB64(uint destination, uint source) => Sop1(0x24, destination, source);

    private static uint Sop2(uint op, uint destination, uint source0, uint source1) =>
        0x80000000u | (op << 23) | (destination << 16) | (source1 << 8) | source0;

    private static uint AndB64(uint destination, uint source0, uint source1) => Sop2(0x0F, destination, source0, source1);

    private static uint OrB64(uint destination, uint source0, uint source1) => Sop2(0x11, destination, source0, source1);

    private static uint Andn2B64(uint destination, uint source0, uint source1) => Sop2(0x15, destination, source0, source1);

    private static uint Sopp(uint op, int words = 0) => 0xBF800000u | (op << 16) | (ushort)(short)words;

    private static uint Vop1(uint op, uint destination, uint source) => 0x7E000000u | (destination << 17) | (op << 9) | source;

    private static uint Mov(uint destination, uint source) => Vop1(1, destination, source);

    private static uint Vop2(uint op, uint destination, uint source0, uint vector1) =>
        (op << 25) | (destination << 17) | (vector1 << 9) | source0;

    private static uint Vopc(uint op, uint source0, uint vector1) => 0x7C000000u | (op << 17) | (vector1 << 9) | source0;

    private const uint CmpGtF32 = 0x04, CmpEqU32 = 0xC2, CmpLtU32 = 0xC1, CmpxEqU32 = 0xD2;
    private const uint BranchAlways = 2, Scc0 = 4, Vccz = 6, Execz = 8, Execnz = 9;

    private static uint F(float value) => BitConverter.SingleToUInt32Bits(value);

    private static readonly uint[] Prologue =
    [
        Vop1(0x07, 2, V(0)),                    // v_cvt_u32_f32 v2, v0
        Vop1(0x07, 3, V(1)),                    // v_cvt_u32_f32 v3, v1
        Vop2(0x08, 4, Literal, 0), F(0.11f),    // v_mul_f32 v4, 0.11, v0
        Vop2(0x08, 5, Literal, 1), F(0.07f),    // v_mul_f32 v5, 0.07, v1
        Vop2(0x1D, 6, V(2), 3),                 // v_xor_b32 v6, v2, v3
        Vop2(0x1B, 6, One, 6),                  // v_and_b32 v6, 1, v6
        Vop2(0x1A, 7, Zero + 5, 3),             // v_lshlrev_b32 v7, 5, v3
        Vop2(0x25, 7, V(2), 7),                 // v_add_nc_u32 v7, v2, v7
        Vop2(0x1A, 7, Zero + 2, 7),             // v_lshlrev_b32 v7, 2, v7
        Mov(8, V(4)), Mov(9, V(5)), Mov(10, Zero), Mov(11, 242),
    ];

    private static readonly uint[] Sample = [0xF0800F08, 0x00400804];          // image_sample v[8:11], v[4:5], s[0:7], s[8:11] dmask:0xf dim:2D
    private static readonly uint[] SampleLz = [0xF09C0F08, 0x00400804];        // image_sample_lz of the same
    private static readonly uint[] Store = [0xE0701000, 0x80030207];           // buffer_store_dword v2, v7, s[12:15], 0 offen
    private static readonly uint[] AtomicAdd = [0xE0C81000, 0x80030207];       // buffer_atomic_add v2, v7, s[12:15], 0 offen
    private static readonly uint[] ExportAndEnd = [0xF800180F, 0x0B0A0908, 0xBF810000]; // exp mrt0 v8, v9, v10, v11 done vm; s_endpgm
    private static readonly uint[] ExportWithoutMask = [0xF800080F, 0x0B0A0908, 0xBF810000]; // the same without vm

    private static uint[] Skip(uint branch, params uint[] body) => [Sopp(branch, body.Length), .. body];

    // A body only the lanes of VCC run, as compilers write it.
    private static uint[] If(params uint[] body) =>
        [AndSaveexecB64(Mask, Vcc), .. Skip(Execz, body), OrB64(Exec, Exec, Mask)];

    private static readonly Dictionary<string, uint[]> Qualifying = new(StringComparer.Ordinal)
    {
        ["no-mask"] = [.. Sample, .. ExportAndEnd],
        // The dead lanes go on as helpers of their quad's derivatives and are left out by the exact mask at the export.
        ["discard-before-derivative"] =
        [
            MovB64(Live, Exec), WqmB64(Exec, Exec), Vopc(CmpEqU32, Zero, 6), Andn2B64(Live, Live, Vcc),
            .. Sample, AndB64(Exec, Exec, Live), .. ExportAndEnd,
        ],
        ["discard-after-derivative"] =
        [
            MovB64(Live, Exec), WqmB64(Exec, Exec), .. Sample, Vopc(CmpGtF32, Literal, 8), F(0.5f),
            Andn2B64(Live, Live, Vcc), AndB64(Exec, Exec, Live), .. ExportAndEnd,
        ],
        ["discard-around-derivative"] =
        [
            MovB64(Live, Exec), WqmB64(Exec, Exec), Vopc(CmpEqU32, Zero, 6), Andn2B64(Live, Live, Vcc),
            .. Sample, Vopc(CmpGtF32, Literal, 9), F(0.15f), Andn2B64(Live, Live, Vcc),
            AndB64(Exec, Exec, Live), Mov(10, Literal), F(0.25f), .. ExportAndEnd,
        ],
        // Memory is written in exact mode only, inside a branch the lanes leave on their own.
        ["whole-quad-then-exact"] =
        [
            MovB64(Live, Exec), WqmB64(Exec, Exec), .. Sample, AndB64(Exec, Exec, Live),
            Vopc(CmpEqU32, Zero, 6), .. If([.. Store, Mov(10, 242)]), .. ExportAndEnd,
        ],
        ["stores-under-exec"] =
        [
            Vopc(CmpGtF32, Literal, 4), F(0.6f), .. If([Mov(8, 242), .. Store, .. SampleLz]), .. ExportAndEnd,
        ],
        // The entry EXEC of a program with atomics leaves the helpers out.
        ["atomics-under-exec"] = [Vopc(CmpEqU32, Zero, 6), .. If(AtomicAdd), .. ExportAndEnd],
        ["nested-branches"] =
        [
            Vopc(CmpEqU32, Zero, 6),
            AndSaveexecB64(Mask, Vcc),
            .. Skip(Execz,
            [
                Vopc(CmpGtF32, Literal, 4), F(1.2f),
                AndSaveexecB64(Data, Vcc),
                .. Skip(Execz, [Mov(8, 242), .. Store]),
                OrB64(Exec, Exec, Data),
                Mov(10, 242),
            ]),
            OrB64(Exec, Exec, Mask),
            .. ExportAndEnd,
        ],
        // Each lane leaves the loop after its own number of turns.
        ["loop"] =
        [
            Mov(12, Zero), Vop2(0x1B, 13, Zero + 3, 2), MovB64(Live, Exec),
            Vopc(CmpLtU32, V(12), 13), AndB64(Exec, Exec, Vcc), Sopp(Execz, 5),
            Vop2(0x25, 12, One, 12), Vop2(0x03, 10, Literal, 10), F(0.125f), Mov(9, V(4)), Sopp(BranchAlways, -8),
            MovB64(Exec, Live), .. ExportAndEnd,
        ],
        // NOT sets every bit above the lane's own.
        ["scc-of-a-complement"] =
        [
            MovB64(Live, Exec), Vopc(CmpEqU32, Zero, 6), NotB64(Mask, Vcc),
            .. Skip(Scc0, [AndB64(Exec, Exec, Mask), Mov(8, 242), .. Store]),
            MovB64(Exec, Live), .. ExportAndEnd,
        ],
        ["vccz-of-a-mask"] =
        [
            MovB64(Live, Exec), Vopc(CmpEqU32, Zero, 6), NotB64(Vcc, Vcc),
            .. Skip(Vccz, [AndB64(Exec, Exec, Vcc), Mov(8, 242), .. Store]),
            MovB64(Exec, Live), .. ExportAndEnd,
        ],
        ["compare-into-exec"] =
        [
            MovB64(Live, Exec), Vopc(CmpxEqU32, Zero, 6), .. Skip(Execz, [Mov(8, 242), .. Store]),
            MovB64(Exec, Live), .. ExportAndEnd,
        ],
        // Without a valid mask the EXEC a fragment ends with decides whether it is kept.
        ["kept-by-exec"] =
        [
            Vopc(CmpEqU32, Zero, 6), AndB64(Exec, Exec, Vcc), .. Skip(Execz, [.. Store]), .. ExportWithoutMask,
        ],
        ["select-by-mask"] =
        [
            Vopc(CmpEqU32, Zero, 6), Vop2(0x01, 8, Zero, 11), .. ExportAndEnd,
        ],
        // A compare of numbers alone comes out the same in every lane: a branch on it is taken by all, derivatives and all.
        ["uniform-compare"] =
        [
            0xD4C2006A, 0x0001180C, .. Skip(Vccz, [Mov(8, 242), .. Sample]), // v_cmp_eq_u32_e64 vcc, s12, s12
            0xD4C2006A, 0x00011C0C, .. If(Sample),                            // v_cmp_eq_u32_e64 vcc, s12, s14
            .. ExportAndEnd,
        ],
        // The dead leave early with nothing kept, past the last derivative.
        ["kill-and-leave"] =
        [
            .. Sample, Vopc(CmpEqU32, Zero, 6), Andn2B64(Exec, Exec, Vcc),
            .. Skip(Scc0, [Mov(9, V(4)), .. ExportAndEnd]), 0xF8001890, 0x00000000, 0xBF810000,
        ],
        // The same number in every lane may be parked in VCC and branched on.
        ["numbers-in-vcc"] =
        [
            MovB64(Vcc, 12), .. Skip(Vccz, [Mov(8, 242), .. Sample]), .. ExportAndEnd,
        ],
    };

    // What breaks each rule, and what the proof says about it.
    private static readonly Dictionary<string, (uint[] Words, string Reason)> Refused = new(StringComparer.Ordinal)
    {
        ["readfirstlane"] = ([Vop1(2, Data, V(2)), Mov(8, Data), .. ExportAndEnd], "another lane"),
        ["readlane"] = ([0xD7600000 | Data, 0x00010102, Mov(8, Data), .. ExportAndEnd], "another lane"),
        ["writelane"] = ([0xD7610008, 0x00010081, .. ExportAndEnd], "another lane"),
        ["lane-count"] = ([0xD7650008, 0x000100C1, .. ExportAndEnd], "another lane"),
        ["dpp"] = ([0x7E1002FA, 0xFF00B108, .. ExportAndEnd], "DPP"),
        ["mask-to-vgpr"] = ([Vopc(CmpEqU32, Zero, 6), Mov(8, Vcc), .. ExportAndEnd], "a lane mask as a number"),
        ["mask-bit-count"] = ([Vopc(CmpEqU32, Zero, 6), Sop1(0x10, Data, Vcc), Mov(8, Data), .. ExportAndEnd], "a lane mask as a number"),
        ["mask-bit-search"] = ([Vopc(CmpEqU32, Zero, 6), Sop1(0x14, Data, Vcc), Mov(8, Data), .. ExportAndEnd], "a lane mask as a number"),
        ["mask-compare"] =
            ([Vopc(CmpEqU32, Zero, 6), 0xBF128000u | Vcc, .. Skip(Scc0, Mov(8, 242)), .. ExportAndEnd], "a lane mask as a number"),
        ["mask-with-a-number"] = ([Vopc(CmpEqU32, Zero, 6), AndB64(Vcc, Vcc, 12), .. ExportAndEnd], "mixed with a number"),
        ["number-as-mask"] = ([MovB64(Vcc, 12), Vop2(0x01, 8, Zero, 11), .. ExportAndEnd], "a number as a lane mask"),
        ["exec-from-a-number"] = ([MovB64(Exec, 12), .. ExportAndEnd], "EXEC set from a number"),
        ["select-by-any-lane"] =
            ([Vopc(CmpEqU32, Zero, 6), AndB64(Mask, Exec, Vcc), Sop2(0x0A, Data, Zero, One), Mov(8, Data), .. ExportAndEnd], "any lane is set"),
        // A lane the first mask has off comes back when a neighbour is on.
        ["second-whole-quad"] =
            ([Vopc(CmpEqU32, Zero, 6), AndB64(Mask, Exec, Vcc), WqmB64(Exec, Mask), .. Sample, .. ExportAndEnd], "whole-quad mode"),
        // Atomics leave the helpers out of EXEC, so whole-quad mode has to bring them back.
        ["whole-quad-with-atomics"] =
            ([MovB64(Live, Exec), WqmB64(Exec, Exec), .. Sample, AndB64(Exec, Exec, Live), .. AtomicAdd, .. ExportAndEnd], "whole-quad mode"),
        ["derivative-in-a-branch"] = ([Vopc(CmpEqU32, Zero, 6), .. If(Sample), .. ExportAndEnd], "implicit derivative"),
        // The early out of the dead takes them away from their quads' derivatives.
        ["derivative-after-an-early-out"] =
        ([
            MovB64(Live, Exec), Vopc(CmpEqU32, Zero, 6), Andn2B64(Live, Live, Vcc), .. Skip(Scc0, [.. Sample, AndB64(Exec, Exec, Live)]),
            .. ExportWithoutMask,
        ], "implicit derivative"),
        // Every lane runs the body when one needs it.
        ["body-without-exec"] =
            ([Vopc(CmpEqU32, Zero, 6), AndB64(Mask, Exec, Vcc), .. Skip(Scc0, Mov(8, 242)), .. ExportAndEnd], "a lane that is off"),
        // A count of the wave's turns, read behind the branch.
        ["number-out-of-a-branch"] =
        ([
            0xBE960380, Vopc(CmpEqU32, Zero, 6), AndSaveexecB64(Mask, Vcc), .. Skip(Execz, 0xBE960381, Mov(8, 242)), OrB64(Exec, Exec, Mask),
            Mov(9, Data), .. ExportAndEnd,
        ], "s22 depends on the other lanes"),
        // Off, the lane loses the pixel an earlier export kept only where another lane goes on.
        ["valid-mask-in-a-branch"] =
            ([0xF8001890, 0x00000000, Vopc(CmpEqU32, Zero, 6), AndB64(Exec, Exec, Vcc), .. Skip(Execz, [0xF800180F, 0x0B0A0908]), 0xBF810000], "valid mask depends"),
        // The complement of a mask no lane is in has bits set all the same, those of lanes that do not run.
        ["select-by-a-complement"] =
        ([
            0xD4C2006A, 0x0001180C, NotB64(Mask, Vcc), Sop2(0x0A, Data, Zero, One), Mov(8, Data), .. ExportAndEnd,
        ], "any lane is set"),
        ["relative-scalar"] = ([Sop1(0x2E, Data, 12), .. ExportAndEnd], "does not describe"),
    };

    // Programs that need other lanes and whose masks hold the lane's bit all the same. How a SIMD-group is packed is up to the
    // GPU, so what they draw must not depend on it.
    private static readonly Dictionary<string, uint[]> LaneBits = new(StringComparer.Ordinal)
    {
        ["derivative-in-a-branch"] = Refused["derivative-in-a-branch"].Words,
        ["derivative-in-a-nested-branch"] =
        [
            Vopc(CmpEqU32, Zero, 6),
            AndSaveexecB64(Mask, Vcc),
            .. Skip(Execz,
            [
                Vopc(CmpGtF32, Literal, 4), F(1.2f), AndSaveexecB64(Data, Vcc), .. Skip(Execz, [.. Sample, .. Store]),
                OrB64(Exec, Exec, Data), Mov(10, 242),
            ]),
            OrB64(Exec, Exec, Mask),
            .. ExportAndEnd,
        ],
        ["second-whole-quad"] =
        [
            MovB64(Live, Exec), Vopc(CmpEqU32, Zero, 2), Andn2B64(Live, Live, Vcc), Vopc(CmpGtF32, Literal, 4), F(1.7f),
            AndB64(Live, Live, Vcc), WqmB64(Exec, Live), .. Sample, AndB64(Exec, Exec, Live), .. Store, .. ExportAndEnd,
        ],
        ["whole-quad-with-atomics"] = Refused["whole-quad-with-atomics"].Words,
        ["whole-quad-of-a-checkerboard"] =
        [
            MovB64(Live, Exec), Vopc(CmpEqU32, Zero, 6), WqmB64(Exec, Vcc), .. Sample, MovB64(Exec, Live), .. ExportAndEnd,
        ],
        ["body-without-exec"] = [.. Sample, .. Refused["body-without-exec"].Words[..^3], Mov(8, V(4)), .. ExportAndEnd],
        // v8 of the neighbour, where that neighbour is on.
        ["quad-neighbour"] = [0x7E1002FA, 0xFF00B108, .. ExportAndEnd],
        ["quad-neighbour-that-may-be-off"] =
        [
            MovB64(Live, Exec), Vopc(CmpGtF32, Literal, 4), F(1.7f), AndB64(Exec, Exec, Vcc), 0x7E1002FA, 0xFF00B108, .. Store,
            MovB64(Exec, Live), .. ExportAndEnd,
        ],
        // The lanes with the first one's number go through together, once for each number there is.
        ["waterfall"] =
        [
            MovB64(Live, Exec), Vop2(0x1B, 12, Zero + 3, 2),
            Vop1(2, Data, V(12)), Vopc(CmpEqU32, Data, 12), AndSaveexecB64(Mask, Vcc), Vop1(6, 10, Data), .. Store,
            Andn2B64(Exec, Mask, Exec), Sopp(Execnz, -8), MovB64(Exec, Live), .. ExportAndEnd,
        ],
        // A branch each lane takes alone beside one the wave takes and the loop above.
        ["both-kinds-of-branch"] =
        [
            Vopc(CmpEqU32, Zero, 6), .. If([Mov(9, 242), .. Store]),
            Vopc(CmpGtF32, Literal, 4), F(1.7f), .. If(Sample),
            MovB64(Live, Exec), Vop2(0x1B, 12, Zero + 3, 3),
            Vop1(2, Data, V(12)), Vopc(CmpEqU32, Data, 12), AndSaveexecB64(Mask, Vcc), Vop1(6, 10, Data),
            Andn2B64(Exec, Mask, Exec), Sopp(Execnz, -6), MovB64(Exec, Live), .. ExportAndEnd,
        ],
        // Whole-wave code turns on every lane, also those that never ran, and ORs the rows; its own bit is in what a lane gets.
        ["whole-wave-scan"] =
        [
            Vopc(CmpEqU32, Zero, 6), AndB64(Live, Exec, Vcc), Vop2(0x1B, 12, Zero + 3, 2), Mov(14, One), Vop2(0x1A, 12, V(12), 14),
            Sop1(0x28, Mask, Exec), 0xD501000D, Zero | (V(12) << 9) | (Live << 18),
            Vop2(0x1C, 13, 0xFA, 13), 0xFF01110D, Vop2(0x1C, 13, 0xFA, 13), 0xFF01120D,
            Vop2(0x1C, 13, 0xFA, 13), 0xFF01140D, Vop2(0x1C, 13, 0xFA, 13), 0xFF01180D,
            AndB64(Exec, Mask, Live), Vop2(0x1B, 8, V(13), 12), Vop1(6, 8, V(8)), MovB64(Exec, Mask), .. ExportAndEnd,
        ],
        // Scratch memory each lane addresses by its number.
        ["scratch-by-lane"] =
        [
            0xB07C0000, 0xDAC00200, 0x00000400, Vopc(CmpEqU32, Zero, 6), .. If(0xDAC40200, 0x08000000), .. ExportAndEnd,
        ],
        ["lane-number"] = [0xD7650008, 0x000100C1, Vop2(0x1B, 8, Zero + 3, 8), Vop1(6, 8, V(8)), .. ExportAndEnd],
    };

    // A branch only the wave can take, on a mask that has bits of lanes that do not run.
    private static readonly uint[] BranchOnAComplement =
        [Vopc(CmpEqU32, Zero, 6), NotB64(Mask, Vcc), .. Skip(Scc0, Sample), .. ExportAndEnd];

    // Programs that read a mask as a number, or a number as one.
    public static TheoryData<string> BallotPrograms =>
    [
        "writelane", "mask-to-vgpr", "mask-bit-count", "mask-bit-search", "mask-compare", "mask-with-a-number", "number-as-mask",
        "exec-from-a-number", "select-by-any-lane", "select-by-a-complement", "relative-scalar",
    ];

    public static TheoryData<string> LaneBitPrograms => [.. LaneBits.Keys];

    public static TheoryData<string> QualifyingPrograms => [.. Qualifying.Keys];

    public static TheoryData<string> RefusedPrograms => [.. Refused.Keys];

    [Theory]
    [MemberData(nameof(QualifyingPrograms))]
    public void AProgramThatNeedsNoOtherLaneRunsWithoutBallots(string name)
    {
        var shader = Compile(Qualifying[name]);
        Assert.True(shader.RunsSingleLanes, shader.WaveLanesReason);
        Assert.Contains("const uint sharpemu_lane = 0u;", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("simd_ballot", shader.Source, StringComparison.Ordinal);

        var wave = Compile(Qualifying[name], Ballots);
        Assert.False(wave.RunsSingleLanes);
        Assert.Contains("[[thread_index_in_simdgroup]]", wave.Source, StringComparison.Ordinal);
    }

    [Theory]
    [MemberData(nameof(RefusedPrograms))]
    public void AProgramThatNeedsItsWaveKeepsIt(string name)
    {
        var (words, reason) = Refused[name];
        var shader = Compile(words, PlainProof with { PixelLaneBits = false });
        Assert.False(shader.RunsSingleLanes, shader.Source);
        Assert.Contains(reason, shader.WaveLanesReason, StringComparison.Ordinal);
        Assert.Equal(Compile(words, QuadBallots).Source, shader.Source);
    }

    [Theory]
    [MemberData(nameof(LaneBitPrograms))]
    public void AProgramThatNeedsOtherLanesKeepsItsOwnMaskBits(string name)
    {
        var shader = Compile(LaneBits[name]);
        Assert.False(shader.RunsSingleLanes);
        Assert.True(shader.MasksHoldLaneBits, shader.WaveLanesReason);
        // A program that only wants its lane's number asks the wave nothing.
        Assert.Contains(name is "lane-number" or "scratch-by-lane" ? "[[thread_index_in_simdgroup]]" : "[[thread_index_in_quadgroup]]",
            shader.Source, StringComparison.Ordinal);
        const string BallotInAMask = @"\bs\[?\d+\]? = sharpemu_(quad_)?ballot\((?!\(s\[?\d+\]? & 1u\))";
        Assert.DoesNotMatch(BallotInAMask, shader.Source);
        var simd = Compile(LaneBits[name], SimdLaneBits);
        Assert.Contains("[[thread_index_in_simdgroup]]", simd.Source, StringComparison.Ordinal);
        Assert.DoesNotMatch(BallotInAMask, simd.Source);
        Assert.False(Compile(LaneBits[name], new Gen5MslCodegenOptions { PixelLaneBits = false }).MasksHoldLaneBits);
    }

    [Theory]
    [MemberData(nameof(BallotPrograms))]
    public void AMaskReadAsANumberStaysABallot(string name)
    {
        var shader = Compile(Refused[name].Words, PlainProof);
        Assert.False(shader.MasksHoldLaneBits, shader.Source);
        Assert.Equal(Compile(Refused[name].Words, QuadBallots).Source, shader.Source);
    }

    [Fact]
    public void AWaveBranchNeedsAMaskOfRunningLanes()
    {
        var shader = Compile(BranchOnAComplement);
        Assert.False(shader.MasksHoldLaneBits, shader.Source);
        Assert.Contains("lanes that do not run", shader.WaveLanesReason, StringComparison.Ordinal);
    }

    [Fact]
    public void OnlyTheBranchesThatNeedTheWaveAreTakenByIt()
    {
        var source = Compile(LaneBits["both-kinds-of-branch"]).Source;
        // The derivative's and the loop's; the store's branch asks for the lane's bit.
        Assert.Equal(2, source.Split("quad_any(exec)").Length - 1);
        Assert.Matches(@"if \(!?\(?!?exec\)?\)", source);
    }

    [Fact]
    public void ABodyWithoutNestingKeepsItsWaveWhenItTakesDerivatives()
    {
        // The labelled form does not say where a block stands, so a derivative beside a branch lanes take alone is not let through.
        var refused = Gen5MslTranslator.SingleLanesRefused;
        var labelled = new Gen5MslCodegenOptions { LabelledFlow = Gen5MslLabelledFlow.Always };
        Assert.False(Compile(Qualifying["whole-quad-then-exact"], labelled).RunsSingleLanes);
        // With real lanes the wave takes those branches instead, and the masks still hold lane bits.
        var laneBitsRefused = Gen5MslTranslator.LaneBitsRefused;
        var laneBits = Compile(Qualifying["whole-quad-then-exact"], labelled);
        Assert.True(laneBits.MasksHoldLaneBits);
        Assert.Contains("quad_any(exec)", laneBits.Source, StringComparison.Ordinal);
        Assert.Equal(laneBitsRefused, Gen5MslTranslator.LaneBitsRefused);
        Assert.True(Gen5MslTranslator.SingleLanesRefused > refused);
        Assert.True(Compile(Qualifying["stores-under-exec"], labelled).RunsSingleLanes);
        Assert.True(Compile(Qualifying["discard-around-derivative"], labelled).RunsSingleLanes);
    }

    [Theory]
    [InlineData("float4 a = i.sample(s, c);", true)]
    [InlineData("float4 a = i.sample(s, c, metal::bias(b));", true)]
    [InlineData("float4 a = i.sample(s, c, metal::level(l));", false)]
    [InlineData("float4 a = i.sample(s, c, metal::gradient2d(x, y));", false)]
    [InlineData("float a = i.calculate_unclamped_lod(s, c);", true)]
    [InlineData("float2 a = dfdx(c);", true)]
    [InlineData("float4 a = i.read(c, 0u);", false)]
    public void DerivativesAreFoundInTheText(string text, bool expected) =>
        Assert.Equal(expected, Gen5MslTranslator.TakesDerivatives("uint x = 1u;\n" + text));

    [Theory]
    [InlineData("ImageSample", true)]
    [InlineData("ImageSampleC", true)]
    [InlineData("ImageSampleBCl", true)]
    [InlineData("ImageSampleCCl", true)]
    [InlineData("ImageSampleL", false)]
    [InlineData("ImageSampleCLz", false)]
    [InlineData("ImageSampleD", false)]
    [InlineData("ImageSampleCDClO", false)]
    [InlineData("ImageSampleCd", false)]
    [InlineData("ImageSampleCCdO", false)]
    [InlineData("ImageGetLod", true)]
    [InlineData("ImageGather4Lz", false)]
    [InlineData("ImageLoadMip", false)]
    public void ImplicitDerivativesAreKnownByName(string opcode, bool expected) =>
        Assert.Equal(expected, Ir.Gen5SingleLaneAnalysis.UsesImplicitDerivatives(opcode));

    [Fact]
    public void BothFormsDrawTheSamePicture() =>
        DrawBothForms(Qualifying, static shader => shader.RunsSingleLanes, anyWave: true);

    [Fact]
    public void LaneBitsAndBallotsDrawTheSamePicture() =>
        DrawBothForms(LaneBits, static shader => shader.MasksHoldLaneBits, anyWave: true);

    // Both forms with the SIMD-group as the wave and with the quad. What a program makes of the number of its wave's lanes differs
    // between the two; anyWave says that these programs make nothing of it, so that the quad's picture is the SIMD-group's too.
    private void DrawBothForms(Dictionary<string, uint[]> programs, Func<Gen5MslShader, bool> isOtherForm,
        Gen5MslCodegenOptions? reference = null, Gen5MslCodegenOptions? options = null, bool isRandom = false, bool anyWave = false)
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(
                OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate needs a Metal device.");
            output.WriteLine("No Metal device on this host; the draws are skipped.");
            return;
        }

        var texture = MetalNative.CreateFloatTexture(2, 16, 16, 1, 1, [.. Enumerable.Range(0, 5).Select(Level)]);
        var sampler = MetalNative.CreatePointSampler();
        var triangles = SmallTriangles();
        var failures = new List<string>();
        foreach (var (name, words) in programs)
        {
            (byte[] Texels, byte[] Buffer)? simd = null;
            foreach (var quads in new[] { false, true })
            {
                var form = quads ? "waves of a quad" : "waves of a SIMD-group";
                var shader = Compile(words, (options ?? new Gen5MslCodegenOptions()) with { QuadWaves = quads });
                Assert.True(isOtherForm(shader), name);
                var single = Draw(shader, triangles, texture, sampler);
                var wave = Draw(Compile(words, (reference ?? Ballots) with { QuadWaves = quads }), triangles, texture, sampler);
                var drawn = Enumerable.Range(0, (int)(Size * Size)).Count(pixel => wave.Texels.AsSpan(pixel * 16, 16).ContainsAnyExcept((byte)0));
                var written = MemoryMarshal.Cast<byte, uint>(wave.Buffer).ToArray().Count(static word => word != 0xCDCDCDCDu);
                output.WriteLine($"{name}, {form}: {drawn} pixels drawn, {written} dwords written");
                // A picture with nothing in it would match whatever the program did.
                Assert.InRange(drawn, isRandom ? 0 : 50, (int)(Size * Size) - 50);
                Assert.True(isRandom || written > 20 || !(words.AsSpan().IndexOf(Store) >= 0 || words.AsSpan().IndexOf(AtomicAdd) >= 0), name);
                if (!single.Texels.AsSpan().SequenceEqual(wave.Texels))
                {
                    failures.Add($"{name}, {form}: the pictures differ");
                }

                if (!single.Buffer.AsSpan().SequenceEqual(wave.Buffer))
                {
                    failures.Add($"{name}, {form}: the stores differ");
                }

                simd ??= (wave.Texels, wave.Buffer);
                if (anyWave && !(wave.Texels.AsSpan().SequenceEqual(simd.Value.Texels) && wave.Buffer.AsSpan().SequenceEqual(simd.Value.Buffer)))
                {
                    failures.Add($"{name}: the quad's waves draw another picture than the SIMD-group's");
                }
            }
        }

        Assert.Empty(failures);
    }

    // quad_perm of v8 over EXEC = the checkerboard's odd pixels in a column pattern, whole quads and helpers included:
    // broadcasts, mirrors, a control no mask and flip describe, and each of plain, BOUND_CTRL and FI.
    private static Dictionary<string, uint[]> QuadReads()
    {
        var programs = new Dictionary<string, uint[]>(StringComparer.Ordinal);
        foreach (var control in new uint[] { 0x00, 0x55, 0xFF, 0xB1, 0x4E, 0x1B, 0xF5, 0xA0, 0x39 })
        {
            foreach (var (mode, flags) in new[] { ("plain", 0u), ("bound", 0x80000u), ("fi", 0x40000u) })
            {
                programs[$"quad-{control:X2}-{mode}"] =
                [
                    MovB64(Live, Exec), WqmB64(Exec, Exec), Vop2(0x1B, 12, Zero + 3, 2), Vopc(CmpLtU32, V(6), 12), AndB64(Exec, Exec, Vcc),
                    0x7E1202FA, 0xFF000000 | flags | (control << 8) | 8, .. Store, MovB64(Exec, Live), .. ExportAndEnd,
                ];
            }
        }

        return programs;
    }

    [Fact]
    public void QuadReadsWithOneShuffleDrawTheSamePicture()
    {
        var asked = SimdLaneBits with { RunningLaneSwizzles = false };
        foreach (var (name, words) in QuadReads())
        {
            Assert.Contains("quad_", Compile(words, SimdLaneBits).Source.Split("fragment ")[^1], StringComparison.Ordinal);
            Assert.DoesNotContain("quad_shuffle(", Compile(words, asked).Source, StringComparison.Ordinal);
            Assert.DoesNotContain("quad_broadcast(", Compile(words, asked).Source, StringComparison.Ordinal);
            Assert.NotNull(name);
        }

        DrawBothForms(QuadReads(), static _ => true, asked);
        DrawBothForms(QuadReads(), static _ => true, Ballots with { RunningLaneSwizzles = false }, Ballots);
    }

    // The position is the fragment's until something writes the register or a branch joins.
    [Fact]
    public void AConversionOfThePositionIsACast()
    {
        const string cast = "= (uint)as_type<float>(";
        Assert.Equal(2, Compile(ExportAndEnd).Source.Split(cast).Length - 1);
        Assert.DoesNotContain(cast, Compile(ExportAndEnd, new Gen5MslCodegenOptions { NativeFloatEdges = false }).Source, StringComparison.Ordinal);
        // v_mul_f32 v0, 0.11, v0; v_cvt_u32_f32 v9, v0; v_cvt_u32_f32 v10, v1
        Assert.Equal(3, Compile([Vop2(0x08, 0, Literal, 0), F(0.11f), Vop1(0x07, 9, V(0)), Vop1(0x07, 10, V(1)), .. ExportAndEnd])
            .Source.Split(cast).Length - 1);
        // Behind a join nothing is known.
        Assert.Equal(2, Compile([Vopc(CmpEqU32, Zero, 6), .. If(Mov(9, 242)), Vop1(0x07, 10, V(1)), .. ExportAndEnd])
            .Source.Split(cast).Length - 1);
        DrawBothForms(new(StringComparer.Ordinal) { ["position"] = [Vop1(6, 8, V(2)), Vop1(6, 9, V(3)), .. ExportAndEnd] },
            static _ => true, new Gen5MslCodegenOptions { NativeFloatEdges = false });
    }

    // A level's texels differ from every other level's, so that a level picked wrongly shows.
    private static byte[] Level(int level)
    {
        var width = 16 >> level;
        var texels = new float[width * width * 4];
        for (var index = 0; index < texels.Length; index++)
        {
            texels[index] = (((index * 37) + (level * 11)) % 64) / 64f;
        }

        return MemoryMarshal.AsBytes(texels.AsSpan()).ToArray();
    }

    // Slivers and specks all over the target: their quads are partly covered, and many stand alone in a SIMD-group.
    private static float[] SmallTriangles()
    {
        var random = new Random(20261230);
        var positions = new List<float>();
        for (var triangle = 0; triangle < 160; triangle++)
        {
            var x = (random.NextSingle() * 2) - 1;
            var y = (random.NextSingle() * 2) - 1;
            for (var vertex = 0; vertex < 3; vertex++)
            {
                positions.Add(x + ((random.NextSingle() - 0.5f) * 0.3f));
                positions.Add(y + ((random.NextSingle() - 0.5f) * 0.3f));
            }
        }

        return [.. positions];
    }

    private const string VertexSource = """

        struct SharpEmuSingleLaneVertex
        {
            float4 position [[position]];
        };

        vertex SharpEmuSingleLaneVertex sharpemu_single_lane_vs(
            uint id [[vertex_id]],
            constant float2* positions [[buffer(0)]])
        {
            SharpEmuSingleLaneVertex vertex_out;
            vertex_out.position = float4(positions[id], 0.0f, 1.0f);
            return vertex_out;
        }
        """;

    private static (byte[] Texels, byte[] Buffer) Draw(Gen5MslShader shader, float[] triangles, nint texture, nint sampler)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source + VertexSource, out var library, out var error), $"{error}\n{shader.Source}");
        var contents = new byte[Size * Size * sizeof(uint)];
        contents.AsSpan().Fill(0xCD);
        Assert.True(MetalNative.TryRenderPixelProgram(library, "sharpemu_single_lane_vs", shader, triangles, Size,
            MetalNative.Rgba32FloatPixelFormat, contents, texture, sampler, out var texels, out var buffer, out error), error);
        MetalNative.ReleaseLibrary(library);
        return (texels, buffer);
    }

    private static Gen5MslShader Compile(uint[] body, Gen5MslCodegenOptions? options = null)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("pixel-single-lane", [.. Prologue, .. body], 0, 0));
        var userData = new uint[16];
        userData[0] = 0x20;
        userData[1] = 71u << 20;
        userData[3] = (9u << 28) | (4u << 16) | Gen5ShaderTranslator.IdentityImageDstSelect;
        userData[10] = 1u << 26;
        userData[12] = 0x200000;
        userData[14] = Size * Size * sizeof(uint);
        userData[15] = DescriptorConstants.IdentityDestinationSelect;
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Pixel,
            // POS_X_FLOAT and POS_Y_FLOAT: v0 and v1.
            runtimeInputs: new ResourceRuntimeInputs { UserData = userData }, pixelInputs: 0x300);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options ?? new Gen5MslCodegenOptions()), error);
        return shader;
    }
}
