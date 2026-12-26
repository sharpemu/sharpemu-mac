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

    /// <summary>A half may count itself in at the pair barrier only once what it stored has landed: on Apple GPUs the
    /// count, an atomic, overtook the plain store of the exchange slot about once in ten million exchanges, whatever
    /// barrier or fence stood between them, and the other half read the slot from two exchanges earlier. Each wave of
    /// this group takes its own number of trips, so its exchanges meet at the pair barrier, and each lane counts the
    /// trips in which lane 31 or 63 did not hold what every lane holds. With the count made first, one dispatch in
    /// three or so comes back with such a trip.</summary>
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
        Assert.Contains("sharpemu_pair_spins", shader.Source, StringComparison.Ordinal);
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
            Assert.Equal(0u, stepCaps);
            wrong.Add(Enumerable.Range(0, (int)threads).Aggregate(0u,
                (sum, thread) => sum + BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(thread * 4))));
        }

        Assert.True(wrong.TrueForAll(static count => count == 0), $"lanes that read another trip's value, by dispatch: {string.Join(' ', wrong)}");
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
