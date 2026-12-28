// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>A wave64 compute workgroup of several waves whose program reads a lane of the upper
/// half by number bridges each wave's two simdgroups (Gen5MslTranslator.IsBridgedComputeWaves):
/// Ghost of Tsushima's tiled light culler totals a wave from lanes 31 and 63, and run as wave32s
/// each half read its own lane 31 twice.</summary>
public sealed class Gen5MslBridgedWavesTests
{
    private const uint Threads = 128;

    private static Gen5MslShader Compile(string name, uint lane, Gen5MslCodegenOptions? options = null)
    {
        var words = new uint[]
        {
            0xD7600014, 0x00010100 | ((128u + lane) << 9), // v_readlane_b32 s20, v0, lane
            0x7E020214,                                    // v_mov_b32 v1, s20
            0x34040082,                                    // v_lshlrev_b32 v2, 2, v0
            0xE0701000, 0x80020102,                        // buffer_store_dword v1, v2, s[8:11], 0 offen
            0xBF810000,                                    // s_endpgm
        };
        var fixture = new Gen5ComputeFixture(name, words, StoreScalarResourceBase: 8, StoreBackingBytes: (int)Threads * 4);
        Gen5ComputeFixtures.DecodeOrThrow(fixture);
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, waveLaneCount: 64, localSizeX: Threads);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader;
    }

    [Fact]
    public void EachWaveReadsItsOwnUpperLane()
    {
        var shader = Compile("bridged-waves-lane63", 63);
        Assert.Contains("sharpemu_wave_pair", shader.Source, StringComparison.Ordinal);
        if (!MetalNative.IsAvailable)
        {
            Assert.False(
                OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the bridged wave test without a Metal device.");
            return;
        }

        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var libraryError), libraryError);
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(
                library, shader.EntryPoint, new byte[Threads * 4], new byte[Resources.PushData.ByteSize],
                shader.ArgumentLayout!, threadsPerThreadgroup: Threads, out var result, out var runError),
            runError);
        for (var thread = 0; thread < Threads; thread++)
        {
            Assert.Equal(thread < 64 ? 63u : 127u, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(thread * 4)));
        }
    }

    /// <summary>What a half takes from its partner is this exchange's value, and the partner is there within the poll limit.
    /// On Apple GPUs a count, an atomic, overtook the plain store of the slot it announced, whatever barrier or fence stood
    /// between them, and the other half read the slot from two exchanges earlier. With the count made to depend on a load it
    /// did not, but the plain accesses could stand still behind the polls until a half gave up, once in some hundred
    /// dispatches beside another program's rendering. Each wave of this group takes its own number of trips, so its exchanges
    /// meet in pairs, and each lane counts the trips in which lane 31 or 63 did not hold what every lane holds.</summary>
    [Fact]
    public void AnExchangeNeverHandsAHalfAnEarlierSlot()
    {
        const uint threads = 256;
        const uint groups = 14400;
        const int dispatches = 16;
        var words = new uint[]
        {
            0x7E2E0500,             // v_readfirstlane_b32 s23, v0
            0x90178617,             // s_lshr_b32 s23, s23, 6
            0x8117BC17,             // s_add_i32 s23, s23, 60: each wave has its own trip count
            0xBE940380,             // s_mov_b32 s20, 0
            0x7E060280,             // v_mov_b32 v3, 0
            0x81148114,             // loop: s_add_i32 s20, s20, 1
            0x7E020214,             // v_mov_b32 v1, s20
            0xD7600015, 0x00017F01, // v_readlane_b32 s21, v1, 63
            0xD7600016, 0x00013F01, // v_readlane_b32 s22, v1, 31
            0x7D8A0215,             // v_cmp_ne_u32 vcc, s21, v1
            0x50060680,             // v_add_co_ci_u32 v3, vcc, 0, v3, vcc
            0x7D8A0216,             // v_cmp_ne_u32 vcc, s22, v1
            0x50060680,             // v_add_co_ci_u32 v3, vcc, 0, v3, vcc
            0xBF0A1714,             // s_cmp_lt_u32 s20, s23
            0xBF85FFF4,             // s_cbranch_scc1 loop
            0x34040082,             // v_lshlrev_b32 v2, 2, v0
            0xE0C81000, 0x80020302, // buffer_atomic_add v3, v2, s[8:11], 0 offen
            0xBF810000,             // s_endpgm
        };
        var fixture = new Gen5ComputeFixture("bridged-waves-landed", words, StoreScalarResourceBase: 8, StoreBackingBytes: (int)threads * 4);
        Gen5ComputeFixtures.DecodeOrThrow(fixture);
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, waveLaneCount: 64, localSizeX: threads);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        Assert.Contains("sharpemu_wave_take(", shader.Source, StringComparison.Ordinal);
        if (!MetalNative.IsAvailable)
        {
            Assert.False(
                OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the bridged wave test without a Metal device.");
            return;
        }

        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var libraryError), libraryError);
        var wrong = new List<uint>();
        for (var dispatch = 0; dispatch < dispatches; dispatch++)
        {
            Assert.True(
                MetalNative.TryExecuteWithArgumentBuffer(
                    library, shader.EntryPoint, new byte[threads * 4], new byte[Resources.PushData.ByteSize],
                    shader.ArgumentLayout!, threads, out var result, out var stepCaps, out var runError, threadgroupCount: groups),
                runError);
            Assert.True(stepCaps == 0, $"{stepCaps} lanes gave up waiting for the other half in dispatch {dispatch}");
            wrong.Add(Enumerable.Range(0, (int)threads).Aggregate(0u,
                (sum, thread) => sum + BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(thread * 4))));
        }

        Assert.True(wrong.TrueForAll(static count => count == 0), $"lanes that read another trip's value, by dispatch: {string.Join(' ', wrong)}");
    }

    /// <summary>Runs <paramref name="words"/>, which leave a scalar in s20, and checks what every lane of the two waves holds
    /// there. With <paramref name="parked"/> the halves wait at the group's threadgroup barrier, else at their slots.</summary>
    private static void AssertEveryLaneHolds(string name, uint[] words, bool parked, Func<uint, uint> expected)
    {
        var shader = CompileProgram(name, words, parked);
        Assert.Equal(!parked, shader.Source.Contains("/* the halves meet at their slots */", StringComparison.Ordinal));
        if (RunOnDevice(shader, shader.Source) is not { } run)
        {
            return;
        }

        Assert.Equal(0u, run.StepCaps);
        Assert.Equal(Enumerable.Range(0, (int)Threads).Select(thread => expected((uint)thread / 64)), run.Lanes);
    }

    private static Gen5MslShader CompileProgram(string name, uint[] words, bool parked)
    {
        var fixture = new Gen5ComputeFixture(
            name,
            [
                .. words,
                0x7E020214,             // v_mov_b32 v1, s20
                0x34040082,             // v_lshlrev_b32 v2, 2, v0
                0xE0701000, 0x80020102, // buffer_store_dword v1, v2, s[8:11], 0 offen
                0xBF810000,             // s_endpgm
            ],
            StoreScalarResourceBase: 8, StoreBackingBytes: (int)Threads * 4);
        Gen5ComputeFixtures.DecodeOrThrow(fixture);
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, waveLaneCount: 64, localSizeX: Threads);
        var options = Gen5MslCodegenOptions.FromEnvironment with { GroupUniformBarriers = parked };
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        Assert.Contains("sharpemu_wave_take(", shader.Source, StringComparison.Ordinal);
        return shader;
    }

    private static (uint[] Lanes, uint StepCaps)? RunOnDevice(Gen5MslShader shader, string source)
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(
                OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the bridged wave test without a Metal device.");
            return null;
        }

        Assert.True(MetalNative.TryCompileLibrary(source, out var library, out var libraryError), libraryError);
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(
                library, shader.EntryPoint, new byte[Threads * 4], new byte[Resources.PushData.ByteSize],
                shader.ArgumentLayout!, Threads, out var result, out var stepCaps, out var runError),
            runError);
        return (Enumerable.Range(0, (int)Threads)
            .Select(thread => BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(thread * 4))).ToArray(), stepCaps);
    }

    /// <summary>V_READFIRSTLANE takes the low half's first active lane unless only the high half has one, and lane 0 when
    /// neither has.</summary>
    [Theory]
    [InlineData(0x00000010u, 0x00000100u, 4u, true)]
    [InlineData(0x00000010u, 0x00000100u, 4u, false)]
    [InlineData(0x80000000u, 0u, 31u, true)]
    [InlineData(0x80000000u, 0u, 31u, false)]
    [InlineData(0u, 0x00000100u, 40u, true)]
    [InlineData(0u, 0x00000100u, 40u, false)]
    [InlineData(0u, 0u, 0u, true)]
    [InlineData(0u, 0u, 0u, false)]
    public void TheFirstActiveLaneIsTheWholeWaves(uint execLow, uint execHigh, uint lane, bool parked) =>
        AssertEveryLaneHolds($"bridged-waves-first-{lane}-{parked}",
        [
            0xBEFE03FF, execLow,  // s_mov_b32 exec_lo, execLow
            0xBEFF03FF, execHigh, // s_mov_b32 exec_hi, execHigh
            0x7E280500,           // v_readfirstlane_b32 s20, v0
            0xBEFE04C1,           // s_mov_b64 exec, -1
        ], parked, wave => (wave * 64) + lane);

    /// <summary>Two lane reads in a row share an exchange where they can: a slot carries one value a half.</summary>
    [Theory]
    [InlineData(63u, 31u, true)]
    [InlineData(63u, 31u, false)]
    [InlineData(31u, 63u, true)]
    [InlineData(31u, 63u, false)]
    [InlineData(63u, 40u, true)]
    [InlineData(63u, 40u, false)]
    [InlineData(5u, 9u, true)]
    [InlineData(5u, 9u, false)]
    public void TwoLaneReadsInARowEachGetTheirOwnLane(uint first, uint second, bool parked) =>
        AssertEveryLaneHolds($"bridged-waves-lanes-{first}-{second}-{parked}",
        [
            0xD7600015, 0x00000100 | ((128u + first) << 9),  // v_readlane_b32 s21, v0, first
            0xD7600016, 0x00000100 | ((128u + second) << 9), // v_readlane_b32 s22, v0, second
            0x8F168816,                                                // s_lshl_b32 s22, s22, 8
            0x81141615,                                                // s_add_i32 s20, s21, s22
        ], parked, wave => (wave * 64) + first + (((wave * 64) + second) << 8));

    /// <summary>A mask holds both halves' lanes.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AMaskHoldsTheLanesOfBothHalves(bool parked) =>
        AssertEveryLaneHolds($"bridged-waves-mask-{parked}",
        [
            0x360800BF, // v_and_b32 v4, 63, v0
            0x7D8808A8, // v_cmp_gt_u32 vcc, 40, v4
            0xBE94106A, // s_bcnt1_i32_b64 s20, vcc
        ], parked, static _ => 40u);

    /// <summary>A slot that does not carry the exchange's number is never taken for its value: the half waits, and says so
    /// when it gives up. Here each wave's upper half stores its first value under the number before.</summary>
    [Fact]
    public void AHalfReportsASlotThatNeverGetsItsNumber()
    {
        const string tag = "const uint tag = (exchange << 17u)";
        const string limit = "++polls == 1048576u";
        var shader = CompileProgram("bridged-waves-stale-number", [0xD7600014, 0x00017F00], parked: false); // v_readlane_b32 s20, v0, 63
        Assert.Contains(tag, shader.Source, StringComparison.Ordinal);
        Assert.Contains(limit, shader.Source, StringComparison.Ordinal);
        var stale = shader.Source
            .Replace(tag, "const uint tag = ((exchange - (lane >> 5u)) << 17u)", StringComparison.Ordinal)
            .Replace(limit, "++polls == 1024u", StringComparison.Ordinal);
        if (RunOnDevice(shader, stale) is { } run)
        {
            Assert.Equal((Threads / 2, " waits=wave-exchange"),
                (Gen5MslStepReport.Count(run.StepCaps), Gen5MslStepReport.DescribeWaits(run.StepCaps)));
        }
    }

    /// <summary>Every multi-wave group is bridged by default (GTA V's BVH-build radix sort needs
    /// whole waves without reading an upper lane by number); SHARPEMU_MSL_MULTIWAVE64=0 narrows
    /// the bridge to programs that do.</summary>
    [Fact]
    public void AProgramThatReadsOnlyTheLowerHalfKeepsOneSimdgroupAWaveWhenOnlyUpperLaneReadersBridge()
    {
        var upperLaneOnly = Gen5MslCodegenOptions.FromEnvironment with { MultiWaveCompute64 = false };
        Assert.DoesNotContain("sharpemu_wave_pair", Compile("bridged-waves-lane5", 5, upperLaneOnly).Source,
            StringComparison.Ordinal);
        Assert.Contains("sharpemu_wave_pair", Compile("bridged-waves-lane63", 63, upperLaneOnly).Source,
            StringComparison.Ordinal);
        Assert.Contains("sharpemu_wave_pair", Compile("bridged-waves-lane5", 5).Source, StringComparison.Ordinal);
    }
}
