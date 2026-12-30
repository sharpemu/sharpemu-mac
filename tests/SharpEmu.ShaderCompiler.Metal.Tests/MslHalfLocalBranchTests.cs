// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

public sealed class MslHalfLocalBranchTests
{
    // An if over lanes below the threshold whose body only stores: each half of the wave64
    // skips it on its own lanes, without an exchange.
    private static uint[] StoreIfProgram(uint threshold) =>
    [
        0xD7650000, 0x000100C1,   // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD7660000, 0x000200C1,   // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x34080082,               // v_lshlrev_b32 v4, 2, v0
        0x7D880080 | threshold,   // v_cmp_gt_u32 vcc, threshold, v0
        0xBE82246A,               // s_and_saveexec_b64 s[2:3], vcc
        0xBF880003,               // s_cbranch_execz join
        0x4A0A0085,               // v_add_nc_u32 v5, 5, v0
        0xE0701000, 0x80020504,   // buffer_store_dword v5, v4, s[8:11], 0 offen
        0xBEFE0402,               // join: s_mov_b64 exec, s[2:3]
        0xBF810000,               // s_endpgm
    ];

    // The same if, but its body leaves s5 behind for the code after it: the halves would
    // disagree on s5, so the branch keeps testing the whole wave.
    private static readonly uint[] LiveScalarProgram =
    [
        0xD7650000, 0x000100C1,   // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD7660000, 0x000200C1,   // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x34080082,               // v_lshlrev_b32 v4, 2, v0
        0xBE850380,               // s_mov_b32 s5, 0
        0x7D880094,               // v_cmp_gt_u32 vcc, 20, v0
        0xBE82246A,               // s_and_saveexec_b64 s[2:3], vcc
        0xBF880001,               // s_cbranch_execz join
        0xBE850387,               // s_mov_b32 s5, 7
        0xBEFE0402,               // join: s_mov_b64 exec, s[2:3]
        0x7E0A0205,               // v_mov_b32 v5, s5
        0xE0701000, 0x80020504,   // buffer_store_dword v5, v4, s[8:11], 0 offen
        0xBF810000,               // s_endpgm
    ];

    // A body that reads another lane (v_readfirstlane) needs the whole wave.
    private static readonly uint[] CrossLaneProgram =
    [
        0xD7650000, 0x000100C1,   // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD7660000, 0x000200C1,   // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x34080082,               // v_lshlrev_b32 v4, 2, v0
        0x7D880094,               // v_cmp_gt_u32 vcc, 20, v0
        0xBE82246A,               // s_and_saveexec_b64 s[2:3], vcc
        0xBF880003,               // s_cbranch_execz join
        0x7E0A0500,               // v_readfirstlane_b32 s5, v0
        0xE0701000, 0x80020004,   // buffer_store_dword v0, v4, s[8:11], 0 offen
        0xBEFE0402,               // join: s_mov_b64 exec, s[2:3]
        0xBF810000,               // s_endpgm
    ];

    private const string HalfLocalTest = "sharpemu_ballot(exec) == 0u";

    // What a half skips alone, a lane may too, by another test (MslLaneSkipTests).
    private static readonly Gen5MslCodegenOptions HalfSkips = new() { LaneSkips = false };

    private static Gen5MslShader Compile(Gen5ComputeFixture fixture, Gen5MslCodegenOptions options)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, 64, 64);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader;
    }

    private static int Count(string source, string text)
    {
        var count = 0;
        for (var at = source.IndexOf(text, StringComparison.Ordinal); at >= 0; at = source.IndexOf(text, at + 1, StringComparison.Ordinal))
        {
            count++;
        }

        return count;
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(20u)]
    [InlineData(40u)]
    [InlineData(64u)]
    public void ALaneLocalIf_TestsEachHalfsLanes_AndStoresTheSame(uint threshold)
    {
        var fixture = new Gen5ComputeFixture($"half-branch-{threshold}", StoreIfProgram(threshold), 8, 64 * 4);
        var half = Compile(fixture, HalfSkips);
        var before = Compile(fixture, new Gen5MslCodegenOptions { HalfLocalExecBranches = false });
        var guarded = Compile(fixture, new Gen5MslCodegenOptions(ExecGuardElision: false) { HalfLocalExecBranches = false });

        Assert.Contains(HalfLocalTest, half.Source);
        Assert.DoesNotContain(HalfLocalTest, before.Source);
        Assert.True(Count(half.Source, "threadgroup_barrier") < Count(before.Source, "threadgroup_barrier"),
            $"{Count(half.Source, "threadgroup_barrier")} barriers with half-local branches, {Count(before.Source, "threadgroup_barrier")} before");

        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        var expected = Execute(fixture, guarded);
        Assert.Equal(expected, Execute(fixture, before));
        var actual = Execute(fixture, half);
        Assert.Equal(expected, actual);
        for (var lane = 0; lane < 64; lane++)
        {
            Assert.Equal(lane < threshold ? (uint)(lane + 5) : 0xCDCDCDCDu,
                BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan(lane * 4, 4)));
        }
    }

    // In a group of four waves the halves meet at the wave's pair barrier, which they poll: the same ifs need none.
    [Theory]
    [InlineData(0u)]
    [InlineData(20u)]
    [InlineData(40u)]
    [InlineData(64u)]
    public void AnIfInAGroupOfSeveralWaves_TestsEachHalfsLanes_AndStoresTheSame(uint threshold)
    {
        const uint threads = 256;
        var fixture = new Gen5ComputeFixture($"half-branch-group-{threshold}", StoreIfProgram(threshold), 8, 64 * 4);
        Gen5MslShader Build(Gen5MslCodegenOptions options)
        {
            var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, 64, threads);
            Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
            return shader;
        }

        var half = Build(HalfSkips);
        var before = Build(new Gen5MslCodegenOptions { HalfLocalGroupBranches = false });
        Assert.Contains("sharpemu_wave_pair", before.Source);
        Assert.Contains(HalfLocalTest, half.Source);
        Assert.DoesNotContain(HalfLocalTest, before.Source);
        // A block every wave runs takes the group's barrier (Gen5MslTranslator.GroupWaves.cs), any other the pair's.
        static int Exchanges(Gen5MslShader shader) =>
            Count(shader.Source, "threadgroup_barrier(") + Count(shader.Source, "uint sharpemu_pair_spins") +
                Count(shader.Source, "/* the halves meet at their slots */");
        Assert.True(Exchanges(half) < Exchanges(before),
            $"{Exchanges(half)} exchanges with half-local branches, {Exchanges(before)} before");
        Assert.DoesNotContain(HalfLocalTest, Build(new Gen5MslCodegenOptions { HalfLocalExecBranches = false }).Source);

        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        var actual = Execute(fixture, half, threads);
        Assert.Equal(Execute(fixture, before, threads), actual);
        for (var lane = 0; lane < 64; lane++)
        {
            Assert.Equal(lane < threshold ? (uint)(lane + 5) : 0xCDCDCDCDu,
                BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan(lane * 4, 4)));
        }
    }

    [Fact]
    public void ABodyThatLeavesALiveScalarBehind_KeepsTheWholeWaveTest()
    {
        var fixture = new Gen5ComputeFixture("half-branch-live-scalar", LiveScalarProgram, 8, 64 * 4);
        var shader = Compile(fixture, HalfSkips);
        Assert.DoesNotContain(HalfLocalTest, shader.Source);

        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        var actual = Execute(fixture, shader);
        for (var lane = 0; lane < 64; lane++)
        {
            Assert.Equal(7u, BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan(lane * 4, 4)));
        }
    }

    [Fact]
    public void ABodyThatReadsAnotherLane_KeepsTheWholeWaveTest()
    {
        var fixture = new Gen5ComputeFixture("half-branch-cross-lane", CrossLaneProgram, 8, 64 * 4);
        Assert.DoesNotContain(HalfLocalTest, Compile(fixture, HalfSkips).Source);
    }

    // Lanes 0..19 take an if whose body is `body` (the high half has none of them); `after` runs
    // at the join, then every lane stores v5. `pre` runs before the if.
    private static uint[] IfProgram(uint[] pre, uint[] body, uint[] after) =>
    [
        0xD7650000, 0x000100C1,   // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD7660000, 0x000200C1,   // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x34080082,               // v_lshlrev_b32 v4, 2, v0
        0x7E0A0280,               // v_mov_b32 v5, 0
        0xBE840383,               // s_mov_b32 s4, 3
        0xBE8E0383,               // s_mov_b32 s14, 3
        .. pre,
        0x7D880094,               // v_cmp_gt_u32 vcc, 20, v0
        0xBE82246A,               // s_and_saveexec_b64 s[2:3], vcc
        0xBF880000 | (uint)body.Length, // s_cbranch_execz join
        .. body,
        0xBEFE0402,               // join: s_mov_b64 exec, s[2:3]
        .. after,
        0xE0701000, 0x80020504,   // buffer_store_dword v5, v4, s[8:11], 0 offen
        0xBF810000,               // s_endpgm
    ];

    private const uint AddFiveToV5 = 0x4A0A0085;        // v_add_nc_u32 v5, 5, v0

    public static TheoryData<string, uint[], bool> ProofShapes => new()
    {
        // The body writes s5 and the join reads only s4, as a 32-bit operand.
        { "s4-read-alone", IfProgram([], [0xBE850387, AddFiveToV5], [0x4A0A0A04]), true },
        // The join reads s[4:5] as a pair (s_mov_b64 s[6:7], s[4:5]), so s5 is live.
        { "s4-read-as-pair", IfProgram([], [0xBE850387, AddFiveToV5], [0xBE860404, 0x4A0A0A07]), false },
        // The body writes s12; the store after the join reads only its buffer resource s[8:11].
        { "beside-the-resource", IfProgram([], [0xBE8C0387, AddFiveToV5], []), true },
        // The body writes s11 (with its own value), inside that resource.
        { "inside-the-resource", IfProgram([], [0xBE8B030B, AddFiveToV5], []), false },
        // s_buffer_load_dwordx2 s[12:13] writes two registers; the join reads s14. It loads the two dwords past the lanes'
        // stores: nothing orders one half's load after the other half's store.
        { "past-the-load", IfProgram([], [0xF4240304, 0xFA000100, 0xBF8CC07F, AddFiveToV5], [0x4A0A0A0E]), true },
        // The join reads s13, which the load wrote.
        { "inside-the-load", IfProgram([], [0xF4240304, 0xFA000100, 0xBF8CC07F, AddFiveToV5], [0x4A0A0A0D]), false },
        // A nested if saves EXEC in s[4:5] and restores it before anything else writes s4; s4 is
        // written afterwards, which no longer hides the restore's subset.
        { "restore-then-overwrite", IfProgram([], [0x7D88008A, 0xBE84246A, AddFiveToV5, 0xBEFE0404, 0xBE840380], []), true },
        // s4 is overwritten between the save and the restore: the restore could turn lanes on.
        { "overwrite-then-restore", IfProgram([], [0x7D88008A, 0xBE84246A, AddFiveToV5, 0xBE840380, 0xBEFE0404], []), false },
        // v_mov_b32_dpp v5, v0 quad_perm:[1,0,3,2] reads a lane of its own quad.
        { "dpp-quad-perm", IfProgram([], [0x7E0A02FA, 0xFF00B100], []), true },
        // The same DPP, then v_readlane_b32 s5, v5, 40: a lane of the other half.
        { "dpp-then-readlane", IfProgram([], [0x7E0A02FA, 0xFF00B100, 0xD7600005, 0x00015105], []), false },
        // v_cndmask_b32 v5, v5, s4, s[2:3] reads one register of s4 and two of its mask.
        { "beside-a-selected-value", IfProgram([], [0xBE850387, AddFiveToV5], [0xD5010005, 0x00080905]), true },
        // v_cndmask_b32 v5, v5, s4, s[14:15]: the body writes s15.
        { "inside-a-select-mask", IfProgram([], [0xBE8F0387, AddFiveToV5], [0xD5010005, 0x00380905]), false },
        // v_mul_lo_u32 v5, v5, s4 has two sources; the third field's 0 is not a read of s0.
        { "s0-in-an-absent-field", IfProgram([], [0xBE800387, AddFiveToV5], [0xD5690005, 0x00000905]), true },
        // v_add3_u32 v5, v5, s4, s0 has three.
        { "s0-as-the-third-source", IfProgram([], [0xBE800387, AddFiveToV5], [0xD76D0005, 0x00000905]), false },
        // The body sets VCC to every lane, v_cos_f32 v6, v0 follows the join (it writes no VCC), then
        // v_cndmask_b32 v5, v5, v0, vcc reads it.
        { "vcc-across-a-cosine", IfProgram([], [0xBEEA04C1, AddFiveToV5], [0x7E0C6D00, 0x020A0105]), false },
        // The body writes s5; s_cmpk_eq_i32 s5, 7 only compares it: s_cselect_b32 s6, 9, 0 and v5 = s6 differ.
        { "s_cmpk-reads-its-destination", IfProgram([0xBE850380], [0xBE850387, AddFiveToV5], [0xB1850007, 0x85068089, 0x7E0A0206]), false },
        // Inside a nested if over lanes 0..9, s_and_saveexec_b64 s[6:7], s[14:15] with every lane in
        // s[14:15] leaves lanes 0..9 on, not the lanes of an EXEC pair nothing keeps up to date.
        { "saveexec-of-a-plain-mask", IfProgram([0xBE8E04C1],
            [0x7D88008A, 0xBE84246A, 0xBF880003, 0xBE86240E, AddFiveToV5, 0xBEFE0406, 0xBEFE0404], []), true },
        // s_andn2_wrexec_b64 s[6:7], s[14:15] in the body turns on the lanes that were off: a half that skipped it would not.
        { "wrexec-turns-lanes-on", IfProgram([0xBE8E04C1], [0xBE863A0E, AddFiveToV5], []), false },
        // s_cmpk_eq_i32 s4, 3 in the body writes no s4, which the join reads.
        { "s_cmpk-in-the-body", IfProgram([], [0xB1840003, AddFiveToV5], [0x4A0A0A04]), true },
    };

    [Theory]
    [MemberData(nameof(ProofShapes))]
    public void TheBodyProof_TakesExactlyTheHalfLocalShapes(string name, uint[] program, bool halfLocal)
    {
        var fixture = new Gen5ComputeFixture($"half-branch-proof-{name}", program, 8, (64 + 2) * 4);
        var half = Compile(fixture, HalfSkips);
        if (halfLocal)
        {
            Assert.Contains(HalfLocalTest, half.Source);
        }
        else
        {
            Assert.DoesNotContain(HalfLocalTest, half.Source);
        }

        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        var before = Compile(fixture, new Gen5MslCodegenOptions { HalfLocalExecBranches = false });
        var guarded = Compile(fixture, new Gen5MslCodegenOptions(ExecGuardElision: false) { HalfLocalExecBranches = false });
        var expected = Execute(fixture, guarded);
        Assert.Equal(expected, Execute(fixture, before));
        Assert.Equal(expected, Execute(fixture, half));
    }

    // The body narrows EXEC by plain data, so it writes the EXEC pair with no exchange, and the join counts that pair before
    // it restores EXEC. The high half, with no lane in the body, must not go on with the pair the branch saw.
    [Fact]
    public void AnExecPairTheJoinReads_KeepsTheWholeWaveTest()
    {
        uint[] program =
        [
            0xD7650000, 0x000100C1,   // v_mbcnt_lo_u32_b32 v0, -1, 0
            0xD7660000, 0x000200C1,   // v_mbcnt_hi_u32_b32 v0, -1, v0
            0x34080082,               // v_lshlrev_b32 v4, 2, v0
            0x7E0A0280,               // v_mov_b32 v5, 0
            0xBE8E03FF, 0x000000FF,   // s_mov_b32 s14, 0xff
            0xBE8F0380,               // s_mov_b32 s15, 0
            0x7D880094,               // v_cmp_gt_u32 vcc, 20, v0
            0xBE82246A,               // s_and_saveexec_b64 s[2:3], vcc
            0xBF880002,               // s_cbranch_execz join
            0xBE86240E,               // s_and_saveexec_b64 s[6:7], s[14:15]
            AddFiveToV5,
            0xBE85107E,               // join: s_bcnt1_i32_b64 s5, exec
            0xBEFE04C1,               // s_mov_b64 exec, -1
            0x7E0A0205,               // v_mov_b32 v5, s5
            0xE0701000, 0x80020504,   // buffer_store_dword v5, v4, s[8:11], 0 offen
            0xBF810000,               // s_endpgm
        ];
        var fixture = new Gen5ComputeFixture("half-branch-exec-pair", program, 8, 64 * 4);
        var shader = Compile(fixture, HalfSkips);
        Assert.DoesNotContain(HalfLocalTest, shader.Source);
        AssertStores(fixture, shader, _ => 8);
    }

    // After the join a linked call's test reads the caller's address pair s[20:21], which no operand of it names; the body
    // writes s20, so the halves would take different ways out of that test.
    [Fact]
    public void ARegisterALinkedCallsTestReads_IsLiveAtTheJoin()
    {
        const uint nop = 0xBF800000;
        var fixture = new Gen5ComputeFixture("half-branch-linked-call", IfProgram(
            [0xBE940380, 0xBE950380, 0xBE960380, 0xBE970380], [0xBE940387, AddFiveToV5], [nop, 0x4A0A0A81]), 8, 64 * 4);
        var program = Gen5ComputeFixtures.DecodeOrThrow(fixture);
        var test = program.Instructions.Single(static instruction => instruction.Opcode == "SNop");
        var linked = program with
        {
            Instructions = [.. program.Instructions.Select(instruction => instruction == test
                ? instruction with { Opcode = "SCbranchCallMismatch", Control = new ShaderCallMatchControl(test.Pc + 8, 20, 22, 0, 0) }
                : instruction)],
        };
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, 64, 64, program: linked);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, HalfSkips), error);
        Assert.DoesNotContain(HalfLocalTest, shader.Source);
    }

    // The branch into the second body exchanges once that body is refused, and then reads the EXEC pair the first body
    // narrows: the first is refused a round later, and the third, which neither touches, stays half-local.
    [Fact]
    public void ARefusedBranch_CanRefuseTheOneBeforeIt()
    {
        uint[] program =
        [
            0xD7650000, 0x000100C1,   // v_mbcnt_lo_u32_b32 v0, -1, 0
            0xD7660000, 0x000200C1,   // v_mbcnt_hi_u32_b32 v0, -1, v0
            0x34080082,               // v_lshlrev_b32 v4, 2, v0
            0x7E0A0280,               // v_mov_b32 v5, 0
            0x7D880094,               // v_cmp_gt_u32 vcc, 20, v0
            0xBE82246A,               // s_and_saveexec_b64 s[2:3], vcc
            0xBF880002,               // s_cbranch_execz +2
            0x7DA8008A,               // v_cmpx_gt_u32 10, v0
            AddFiveToV5,
            0xBF880006,               // s_cbranch_execz +6
            0xD4C40006, 0x00020088,   // v_cmp_gt_u32 s[6:7], 8, v0
            0xBF068080,               // s_cmp_eq_u32 0, 0
            0x858C8506,               // s_cselect_b64 s[12:13], s[6:7], 5
            0xD5010005, 0x00311283,   // v_cndmask_b32 v5, 3, 9, s[12:13]
            0xBEFE0402,               // s_mov_b64 exec, s[2:3]
            0x7D880084,               // v_cmp_gt_u32 vcc, 4, v0
            0xBE82246A,               // s_and_saveexec_b64 s[2:3], vcc
            0xBF880001,               // s_cbranch_execz +1
            AddFiveToV5,
            0xBEFE0402,               // s_mov_b64 exec, s[2:3]
            0xE0701000, 0x80020504,   // buffer_store_dword v5, v4, s[8:11], 0 offen
            0xBF810000,               // s_endpgm
        ];
        var fixture = new Gen5ComputeFixture("half-branch-two-rounds", program, 8, 64 * 4);
        var shader = Compile(fixture, HalfSkips);
        Assert.Equal(1, Count(shader.Source, HalfLocalTest));
        AssertStores(fixture, shader, static lane => lane < 4 ? lane + 5 : lane < 8 ? 9 : lane < 10 ? 3 : 0);
    }

    // Two ifs a half could skip alone, but the first body reads a lane mask as a pair (S_CSELECT_B64 with
    // the constant 5 has no per-lane form), which exchanges it: only that if goes back to the whole wave.
    [Fact]
    public void ABodyThatExchanges_KeepsTheOtherBranchesHalfLocal()
    {
        var program = IfProgram([], [
            0xD4C40006, 0x00020088,   // v_cmp_gt_u32 s[6:7], 8, v0
            0xBF068080,               // s_cmp_eq_u32 0, 0
            0x858C8506,               // s_cselect_b64 s[12:13], s[6:7], 5
            0xD5010005, 0x00311283,   // v_cndmask_b32 v5, 3, 9, s[12:13]
        ], [
            0x7D88008A,               // v_cmp_gt_u32 vcc, 10, v0
            0xBE82246A,               // s_and_saveexec_b64 s[2:3], vcc
            0xBF880001,               // s_cbranch_execz +1
            AddFiveToV5,
            0xBEFE0402,               // s_mov_b64 exec, s[2:3]
        ]);
        var fixture = new Gen5ComputeFixture("half-branch-one-exchanges", program, 8, 64 * 4);
        var half = Compile(fixture, HalfSkips);
        Assert.Equal(1, Count(half.Source, HalfLocalTest));
        AssertStores(fixture, half, static lane => lane < 10 ? lane + 5 : lane < 20 ? 3 : 0);
    }

    private static void AssertStores(Gen5ComputeFixture fixture, Gen5MslShader shader, Func<int, int> expected)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        var stored = Execute(fixture, shader);
        Assert.Equal(
            Enumerable.Range(0, 64).Select(expected),
            Enumerable.Range(0, 64).Select(lane => BinaryPrimitives.ReadInt32LittleEndian(stored.AsSpan(lane * 4, 4))));
    }

    private static byte[] Execute(Gen5ComputeFixture fixture, Gen5MslShader shader, uint threads = 64)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        var bytes = Enumerable.Repeat((byte)0xCD, fixture.StoreBackingBytes).ToArray();
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bytes,
            new byte[Resources.PushData.ByteSize], shader.ArgumentLayout!, threads,
            out var result, out var runError), runError);
        return result;
    }
}
