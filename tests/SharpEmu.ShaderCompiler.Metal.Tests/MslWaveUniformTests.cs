// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The branches on VCC and the first-lane reads that the halves of a wave64 compute wave do without an exchange
/// (Gen5MslTranslator.WaveUniform.cs). Each program is translated with and without it: where the proof holds it has that many
/// exchanges fewer, elsewhere the same text, and on the device both store the same words. Random programs of the same kind
/// are in MslHalfLocalBranchFuzzTests.
/// </summary>
public sealed class MslWaveUniformTests
{
    private const uint Vcc = 106, Exec = 126;
    private const uint AllLanes = 0xBEFE04C1;                       // s_mov_b64 exec, -1
    private const uint Add5 = 0x4A0A0A85, Add1 = 0x4A0A0A81;        // v_add_nc_u32 v5, 5 (1), v5

    private static uint[] Vop3(uint op, uint destination, uint first, uint second, uint third = 0) =>
        [0xD4000000u | (op << 16) | destination, first | (second << 9) | (third << 18)];

    // v_cmp_gt_u32 pair, first, second
    private static uint[] Greater(uint pair, uint first, uint second) => Vop3(0xC4, pair, first, second);

    // The same as SDWA, of two scalars.
    private static uint[] GreaterSdwa(uint pair, uint first, uint second) => [0x7D8800F9 | (second << 9), 0x86868000 | (pair << 8) | first];

    private static uint[] Branch(uint op, params uint[] body) => [op | (uint)body.Length, .. body];

    private static uint[] Vccz(params uint[] body) => Branch(0xBF860000, body);

    private static uint[] Vccnz(params uint[] body) => Branch(0xBF870000, body);

    private static uint[] Execz(params uint[] body) => Branch(0xBF880000, body);

    private static uint FirstLane(uint scalar, uint vector) => 0x7E000500u | (scalar << 17) | vector;

    private static uint Move(uint vector, uint source) => 0x7E000200u | (vector << 17) | source;

    private static uint Sop2(uint op, uint destination, uint first, uint second) => 0x80000000u | (op << 23) | (destination << 16) | (second << 8) | first;

    private static uint[] ReadLane(uint scalar, uint vector, uint lane) => [0xD7600000 | scalar, ((128 + lane) << 9) | (0x100 + vector)];

    // EXEC = the lanes below bound, saved in s[2:3]; body; EXEC back. Without lanes from `from` up one half has none.
    private static uint[] Below(uint bound, params uint[] body) =>
        [0x7D880080 | bound, 0xBE82246A, .. body, 0xBEFE0402];      // v_cmp_gt_u32 vcc, bound, v0; s_and_saveexec_b64 s[2:3], vcc

    // v0 = lane, v4 = its address, v5 = 0, s20 = 7, s21 = 3; body; every lane stores v5.
    private static uint[] Program(params uint[][] body) =>
    [
        0xD7650000, 0x000100C1, 0xD7660000, 0x000200C1, 0x34080082, 0x7E0A0280, 0xBE940387, 0xBE950383,
        .. body.SelectMany(static words => words),
        0xE0701000, 0x80020504, 0xBF810000,
    ];

    public static TheoryData<string, uint[], int> Shapes()
    {
        var shapes = new TheoryData<string, uint[], int>();
        void Add(string name, int fewer, params uint[][] body) => shapes.Add(name, Program(body), fewer);
        var greater = Greater(Vcc, 20, 21);
        var smaller = Greater(Vcc, 21, 20);

        Add("scalar-compare-skips", 1, smaller, Vccz(Add5));
        Add("scalar-compare-runs", 1, greater, Vccz(Add5));
        Add("scalar-compare-vccnz", 1, greater, Vccnz(Add5));
        // The body may do anything when both halves have a lane: v_readlane_b32 s6, v0, 40 exchanges in it.
        Add("body-exchanges", 1, greater, Vccz([.. ReadLane(6, 0, 40), Move(6, 6), 0x4A0A0D05]));
        // A loop over s22 with its test at the bottom; every trip reads lane 40.
        Add("loop", 1, [0xBE960383], [.. ReadLane(6, 0, 40), Move(6, 6), 0x4A0A0D05, 0x8016C116, .. Greater(Vcc, 22, 128), 0xBF87FFF8]);
        // s[12:13] = scc ? exec : 0; vcc = (s20 > s21) | s[12:13].
        Add("selected-masks", 1, smaller, [0xBF088014, Sop2(0x0B, 12, Exec, 128), Sop2(0x11, Vcc, Vcc, 12)], Vccz(Add5));
        Add("masks-and-not", 1, greater, Greater(12, 21, 20), [Sop2(0x15, Vcc, Vcc, 12)], Vccz(Add5));
        // v12 = 7, v13 = v12 + 3 with every lane on; compared, and read back with lanes 0-19 on.
        uint[] same = [Move(12, 20), 0x4A1A1815 /* v_add_nc_u32 v13, s21, v12 */];
        Add("vector-compare", 1, same, Greater(Vcc, 256 + 13, 256 + 12), Vccz(Add5));
        Add("first-lane", 1, same, [FirstLane(6, 13), Move(6, 6), 0x4A0A0D05]);
        Add("first-lane-of-few", 1, same, Below(20, FirstLane(6, 13)), [Move(6, 6), 0x4A0A0D05]);
        // Lanes 0-19 are on, so the high half has none and VCC 0 for it.
        Add("narrowed", 1, Below(20, [.. greater, .. Vccz(Add5)]));
        Add("narrowed-vccnz", 1, Below(20, [.. smaller, .. Vccnz(Add5)]));
        // The loop runs s22 times and counts in a scalar: the half without a lane must not enter it where the wave skips it for s22 = 0.
        uint[] counted = [Add5, 0x8016C116, 0xBF078016, 0xBF85FFFC];    // v5 += ..; s22 -= 1; scc = s22 != 0; s_cbranch_scc1
        Add("narrowed-vccnz-over-a-loop-skipped", 1, [0xBE960380], Below(20, [.. greater, .. Vccnz(counted)]));
        Add("narrowed-vccnz-over-a-loop-run", 1, [0xBE960383], Below(20, [.. smaller, .. Vccnz(counted)]));
        Add("narrowed-vccz-over-a-loop-skipped", 1, [0xBE960380], Below(20, [.. smaller, .. Vccz(counted)]));
        Add("narrowed-in-an-if", 2, Below(20, Branch(0xBF880000, [Add1, .. greater, .. Vccz(Add5)])));

        // The body of a branch each half takes by its own EXEC: a half in it has a lane, until EXEC narrows.
        const uint save = 0xBE8E047E, few = 0x7DA80094, back = 0xBEFE040E;                    // s_mov_b64 s[14:15], exec; v_cmpx_gt_u32 20, v0; s_mov_b64 exec, s[14:15]
        uint[] read = [Move(12, 20), FirstLane(6, 12), Move(6, 6), 0x4A0A0D05];
        Add("first-lane-in-an-if", 2, Below(20, Execz(read)));
        Add("first-lane-in-an-if-of-both", 2, Below(50, Execz(read)));
        Add("first-lane-after-an-inner-if", 2, Below(50, Execz([save, few, Add1, back, .. read])));
        Add("live-scalar-in-an-if", 2, [0xBE850380], Below(20, Execz([.. greater, .. Vccz(0xBE850389), Move(6, 5), 0x4A0A0D05])));
        Add("sdwa-compare", 1, GreaterSdwa(Vcc, 20, 21), Vccz(Add5));
        Add("sdwa-compare-into-a-pair", 1, GreaterSdwa(12, 21, 20), [0xBEEA040C], Vccz(Add5));
        Add("sdwa-move", 1, [Move(12, 256), 0x7E1802F9, 0x00860614, FirstLane(6, 12), Move(6, 6), 0x4A0A0D05]); // v_mov_b32_sdwa v12, s20

        // Lanes 32-49 leave EXEC inside the body, so the high half has none for the read, and all of them add s6 later.
        Add("first-lane-where-exec-narrowed", 0, Below(50, Execz([Move(12, 20), save, few, Move(12, 21), FirstLane(6, 12), back, Move(6, 6), 0x4A0A0D05])));
        // The wave takes this branch as a whole, for the lane read in its body: the high half comes along without a lane.
        Add("first-lane-in-an-if-of-the-wave", 0, Below(20, Execz([.. ReadLane(7, 0, 40), .. read])));
        Add("first-lane-after-an-if", 0, Below(20, [Move(12, 20), .. Execz(Add1), FirstLane(6, 12)]), [Move(6, 6), 0x4A0A0D05]);
        // v12 keeps the lane's upper bytes.
        Add("sdwa-move-of-a-byte", 0, [0x4A1800FF, 0x00001000, 0x7E1802F9, 0x00861014, FirstLane(6, 12), Move(6, 6), 0x4A0A0D05]);
        Add("a-value-of-the-lane", 0, [0x7D880094], Vccz(Add5));                              // v_cmp_gt_u32 vcc, 20, v0
        // The high half gets its lanes back between the compare and the branch: its VCC says 0, the wave's does not.
        Add("lanes-back-before-the-branch", 0, Below(20, greater), Vccz(Add5));
        // Only lane 40 up is on, and s6 comes from there: the low half has no 7 in v12.
        uint[] high = [0x7D8600A8, 0xBE82246A];                                               // v_cmp_le_u32 vcc, 40, v0; s_and_saveexec_b64 s[2:3], vcc
        Add("written-by-some", 0, [Move(12, 128), .. high, Move(12, 20), FirstLane(6, 12), 0xBEFE0402, Move(6, 6), 0x4A0A0D05]);
        Add("written-by-some-then-all-on", 0, [Move(12, 128), .. high, Move(12, 20), 0xBEFE0402, FirstLane(6, 12), Move(6, 6), 0x4A0A0D05]);
        // s5 is written in the body and read after it; the high half may not have run it.
        Add("narrowed-live-scalar", 0, [0xBE850380], Below(20, [.. greater, .. Vccz(0xBE850389)]), [Move(6, 5), 0x4A0A0D05]);
        Add("narrowed-body-exchanges", 0, Below(20, [.. greater, .. Vccz([.. ReadLane(6, 0, 40), Move(6, 6), 0x4A0A0D05])]));
        Add("narrowed-loop", 0, [0xBE960383], Below(20, [Add5, 0x8016C116, .. Greater(Vcc, 22, 128), 0xBF87FFFB]));
        Add("mask-half-written", 0, greater, [0xBEEA0380], Vccz(Add5));                       // s_mov_b32 vcc_lo, 0
        // s[12:13] and s[14:15] are masks; s[13:14] is neither.
        Add("odd-pair", 0, Greater(12, 20, 21), Greater(14, 21, 20), [0xBEEA040D], Vccz(Add5));
        Add("mask-inverted", 0, greater, [0xBEEA086A], Vccz(Add5));                           // s_not_b64 vcc, vcc
        Add("selected-by-lanes", 0, [Move(13, 20), 0x7D880094, 0x02181A80],                   // v_cndmask_b32 v12, 0, v13, vcc
            Greater(Vcc, 256 + 12, 21), Vccz(Add5));
        Add("lane-count", 0, Vop3(0x365, 12, 193, 128), Greater(Vcc, 256 + 12, 21), Vccz(Add5)); // v_mbcnt_lo_u32_b32 v12, -1, 0
        return shapes;
    }

    private const string Exchange = "sharpemu_wave_set ^= 4u;";

    private static int Exchanges(Gen5MslShader shader) => shader.Source.Split(Exchange).Length - 1;

    private static Gen5MslShader Compile(uint[] words, bool uniform, uint threads = 64, uint threadCount = ShaderCompileRequest.UnboundedThreadCount, bool pairs = false)
    {
        var fixture = new Gen5ComputeFixture("wave-uniform", words, 8, (int)threads * 4);
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, 64, threads, localDataShareDwords: 64, threadCountX: threadCount);
        var options = pairs
            ? new Gen5MslCodegenOptions(ExecGuardElision: false, DeadMaskBallotElision: false) { HalfLocalExecBranches = false, WaveUniformValues = false }
            : new Gen5MslCodegenOptions { WaveUniformValues = uniform };
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader;
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void OnlyWhatEveryLaneHas_NeedsNoExchange(string name, uint[] words, int fewer)
    {
        foreach (var threadCount in new[] { ShaderCompileRequest.UnboundedThreadCount, 50u })
        {
            var alone = Compile(words, uniform: true, threadCount: threadCount);
            var exchanged = Compile(words, uniform: false, threadCount: threadCount);
            if (threadCount == ShaderCompileRequest.UnboundedThreadCount)
            {
                Assert.Equal((name, fewer), (name, Exchanges(exchanged) - Exchanges(alone)));
            }

            if (fewer == 0)
            {
                Assert.Equal(exchanged.Source, alone.Source);
            }

            if (RunsOnDevice())
            {
                var expected = Execute(Compile(words, uniform: false, threadCount: threadCount, pairs: true));
                Assert.Equal(expected, Execute(exchanged));
                Assert.Equal(expected, Execute(alone));
            }
        }
    }

    // The dispatch may end inside the group: until EXEC is set to all ones, a half may have no lane.
    [Fact]
    public void ALaneThatWasNotLaunched_KeepsTheFirstLaneExchange()
    {
        uint[] body = [Move(12, 20), FirstLane(6, 12), Move(6, 6), 0x4A0A0D05];
        var partial = Program(body, [AllLanes]);
        Assert.Equal(Compile(partial, false, threadCount: 20).Source, Compile(partial, true, threadCount: 20).Source);
        var set = Program([AllLanes], body);
        Assert.Equal(1, Exchanges(Compile(set, false, threadCount: 20)) - Exchanges(Compile(set, true, threadCount: 20)));
    }

    // A load from one address is one value unless the halves could load on either side of a store.
    [Fact]
    public void ALoadIsOneValue_OnlyWhereNoStoreCanComeBetween()
    {
        uint[] lane = [0xD7650000, 0x000100C1, 0xD7660000, 0x000200C1, 0x34080082, 0xBE940384];
        uint[] load = [Move(12, 20), 0xE0301000, 0x80020C0C, 0xBF8C0000, FirstLane(6, 12), 0xBF078006];  // v12 = buffer[4]; s6 = v12; scc = s6 != 0
        uint[] store = [0xE0701000, 0x80020404];
        int Fewer(uint[] words, uint threads = 64) => Exchanges(Compile(words, false, threads)) - Exchanges(Compile(words, true, threads));
        Assert.Equal(1, Fewer([.. lane, .. load, 0xBF810000]));
        Assert.Equal(0, Fewer([.. lane, .. load, .. store, 0xBF810000]));

        // ds_write_b32 by each lane, then ds_read_b32 v12, v12 of dword 4: kept in order within one wave.
        uint[] shared = [0xBEFC03C1, 0xD8340000, 0x00000004, Move(12, 20), 0xD8D80000, 0x0C00000C, 0xBF8C0000, FirstLane(6, 12), Move(5, 6)];
        uint[] program = [.. lane, .. shared, 0xE0701000, 0x80020504, 0xBF810000];
        Assert.Equal(1, Fewer(program));
        Assert.Equal(0, Fewer(program, 128));
        if (RunsOnDevice())
        {
            Assert.All(Execute(Compile(program, true)), static word => Assert.Equal(1u, word));
        }
    }

    private static bool RunsOnDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return false;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        return true;
    }

    private static uint[] Execute(Gen5MslShader shader)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), $"{error}\n{shader.Source}");
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, Enumerable.Repeat((byte)0xCD, 256).ToArray(),
            new byte[Resources.PushData.ByteSize], shader.ArgumentLayout!, 64, out var result, out error), error);
        var words = new uint[64];
        Buffer.BlockCopy(result, 0, words, 0, 256);
        return words;
    }
}
