// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A wave64 compute group of at most 32 threads that must be one wave but never turns on a lane the launch left off, as one
/// simdgroup (Gen5MslCodegenOptions.NarrowPartialWaves), against the same wave padded to 64 threads: every way to see another
/// lane, or the mask's upper half as a number, gives the same.
/// </summary>
public sealed class MslNarrowPartialWaveTests(ITestOutputHelper output)
{
    private const int Rows = 8;

    private static Gen5ComputeFixture CrossLane(uint x, uint y, uint? widen = null) => new(
        "narrow-partial-wave",
        [
            0x160E02FF, x,          // v_mul_u32_u24 v7, X, v1
            0x4A0E0F00,             // v_add_nc_u32 v7, v0, v7                  the thread's number in the group
            0x340C0E82,             // v_lshlrev_b32 v6, 2, v7
            0x4A060E87,             // v_add_nc_u32 v3, 7, v7
            0xBE90047E,             // s_mov_b64 s[16:17], exec
            0xD4C40002, 0x00010D07, // v_cmp_gt_u32 s[2:3], v7, 6
            0xBE8E0802,             // s_not_b64 s[14:15], s[2:3]               the upper half is all ones
            0xBE8C1002,             // s_bcnt1_i32_b64 s12, s[2:3]
            0xBE8D100E,             // s_bcnt1_i32_b64 s13, s[14:15]
            0xBE92107E,             // s_bcnt1_i32_b64 s18, exec
            0xD765000B, 0x00010002, // v_mbcnt_lo_u32_b32 v11, s2, 0
            0xD766000B, 0x00021603, // v_mbcnt_hi_u32_b32 v11, s3, v11
            0xD7600013, 0x00010B03, // v_readlane_b32 s19, v3, 5
            0xD7600014, 0x00015103, // v_readlane_b32 s20, v3, 40               a lane that never ran: no write reached it
            0xBE842402,             // s_and_saveexec_b64 s[4:5], s[2:3]
            0xBF880002,             // s_cbranch_execz +2
            0x7E2A0503,             // v_readfirstlane_b32 s21, v3
            0x4A060681,             // v_add_nc_u32 v3, 1, v3
            0xBEFE0404,             // s_mov_b64 exec, s[4:5]
            .. widen is { } mask ? [mask] : Array.Empty<uint>(),
            0x7E10020C,             // v_mov_b32 v8, s12
            0xD76F0008, 0x0421100D, // v_lshl_or_b32 v8, s13, 8, v8
            0xD76F0008, 0x04212012, // v_lshl_or_b32 v8, s18, 16, v8
            0x7E120213,             // v_mov_b32 v9, s19
            0xD76F0009, 0x04251014, // v_lshl_or_b32 v9, s20, 8, v9
            0xD76F0009, 0x04252015, // v_lshl_or_b32 v9, s21, 16, v9
            0x7E1402FF, 0x000000EE, // v_mov_b32 v10, 0xee
            0x7E1402FA, 0xFF011103, // v_mov_b32_dpp v10, v3 row_shr:1
            0xE0701000, 0x80020306, // buffer_store_dword v3, v6, s[8:11], 0 offen
            0xE0701100, 0x80020806, // buffer_store_dword v8, v6, s[8:11], 0 offen offset:256
            0xE0701200, 0x80020906, // buffer_store_dword v9, v6, s[8:11], 0 offen offset:512
            0xE0701300, 0x80020A06, // buffer_store_dword v10, v6, s[8:11], 0 offen offset:768
            0xE0701400, 0x80020B06, // buffer_store_dword v11, v6, s[8:11], 0 offen offset:1024
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: Rows * 256);

    // V_WRITELANE writes its lane whatever EXEC says: the guest's wave has the scalar in a lane the group has no thread for. The
    // compiler's own spills come back from a copy, unless something else wrote the register since.
    private static Gen5ComputeFixture ParkedScalar(uint lane, bool rewritten) => new(
        "narrow-parked-scalar",
        [
            0x34060082,                         // v_lshlrev_b32 v3, 2, v0
            0xBE8C03FF, 0x00001234,             // s_mov_b32 s12, 0x1234
            0xD7610004, 0x0000000C | ((lane + 128) << 9), // v_writelane_b32 v4, s12, lane
            .. rewritten ? [0x7E080300u] : Array.Empty<uint>(), // v_mov_b32 v4, v0          the lanes in EXEC only
            0xD7600013, 0x00000104 | ((lane + 128) << 9), // v_readlane_b32 s19, v4, lane
            0xBE90047E,                         // s_mov_b64 s[16:17], exec           only a group that writes EXEC is padded
            0xBEFE0410,                         // s_mov_b64 exec, s[16:17]
            0x7E0A0213,                         // v_mov_b32 v5, s19
            0xE0701000, 0x80020503,             // buffer_store_dword v5, v3, s[8:11], 0 offen
            0xBF810000,                         // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: Rows * 256);

    [Theory]
    [InlineData(40u, true, 64u)]
    [InlineData(40u, false, 32u)] // from the copy
    [InlineData(20u, true, 32u)]  // a lane the simdgroup has
    public void AGroupThatReadsAScalarParkedInAnUpperLaneStaysAWholeWave(uint lane, bool rewritten, uint threads)
    {
        Assert.Equal(threads, Threads(Compile(ParkedScalar(lane, rewritten), 32, 1, narrow: true)));
        Assert.Equal(64u, Threads(Compile(ParkedScalar(lane, rewritten), 32, 1, narrow: false)));
    }

    [Theory]
    [InlineData(40u, true, 0x1234u)]
    [InlineData(40u, false, 0x1234u)]
    [InlineData(20u, true, 20u)] // the lane ran and wrote its own number over the scalar
    public void AParkedScalarIsReadBackFromItsLane(uint lane, bool rewritten, uint expected)
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the narrow wave test without a Metal device.");
            output.WriteLine("No Metal device on this host; the execution skipped.");
            return;
        }

        foreach (var narrow in new[] { true, false })
        {
            var stored = Run(Compile(ParkedScalar(lane, rewritten), 32, 1, narrow));
            Assert.All(stored[..32], word => Assert.Equal(expected, word));
        }
    }

    private static Gen5MslShader Compile(Gen5ComputeFixture fixture, uint x, uint y, bool narrow)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, waveLaneCount: 64, localSizeX: x, localSizeY: y);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error,
            new Gen5MslCodegenOptions { NarrowPartialWaves = narrow }), error);
        return shader;
    }

    private static uint Threads(Gen5MslShader shader) => shader.ThreadgroupSizeX * shader.ThreadgroupSizeY * shader.ThreadgroupSizeZ;

    [Theory]
    [InlineData(32u, 1u, null, 32u)]
    [InlineData(8u, 4u, null, 32u)]
    [InlineData(8u, 2u, null, 32u)]
    [InlineData(48u, 1u, null, 64u)]        // more lanes than a simdgroup has
    [InlineData(32u, 1u, 0xBEFE04C1u, 64u)] // s_mov_b64 exec, -1 turns the upper lanes on
    public void OnlyAGroupWithoutUpperLanesIsOneSimdgroup(uint x, uint y, uint? widen, uint threads)
    {
        var shader = Compile(CrossLane(x, y, widen), x, y, narrow: true);
        Assert.Equal(threads, Threads(shader));
        Assert.Equal(threads == 64, shader.Source.Contains("threadgroup_barrier(", StringComparison.Ordinal) &&
            shader.Source.Contains("sharpemu_wave_scratch[", StringComparison.Ordinal));
        Assert.Equal(64u, Threads(Compile(CrossLane(x, y, widen), x, y, narrow: false)));
    }

    [Theory]
    [InlineData(32u, 1u)]
    [InlineData(8u, 4u)]
    [InlineData(8u, 2u)]
    [InlineData(5u, 3u)]
    [InlineData(1u, 9u)]
    public void OneSimdgroupStoresWhatTheWholeWaveDoes(uint x, uint y)
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the narrow wave test without a Metal device.");
            output.WriteLine("No Metal device on this host; the execution skipped.");
            return;
        }

        var narrow = Run(Compile(CrossLane(x, y), x, y, narrow: true));
        var whole = Run(Compile(CrossLane(x, y), x, y, narrow: false));
        Assert.Equal(whole, narrow);

        var threads = x * y;
        var above = threads - 7; // threads numbered over 6
        for (var thread = 0u; thread < 64; thread++)
        {
            Assert.Equal(thread < threads ? thread + 7 + (thread > 6 ? 1u : 0u) : 0xAAAAAAAAu, narrow[thread]);
            if (thread >= threads) continue;
            Assert.Equal(above | ((64 - above) << 8) | (threads << 16), narrow[64 + thread]);
            Assert.Equal(12u | (0u << 8) | (14u << 16), narrow[128 + thread]);
            Assert.Equal(thread > 7 ? thread - 7 : 0u, narrow[256 + thread]);
        }
    }

    private static uint[] Run(Gen5MslShader shader)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), $"{compileError}\n{shader.Source}");
        var backing = new byte[Rows * 256];
        Array.Fill(backing, (byte)0xAA);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, backing, new byte[Resources.PushData.ByteSize],
            shader.ArgumentLayout ?? throw new InvalidOperationException("no argument layout"), Threads(shader), out var result, out var error), error);
        return MemoryMarshal.Cast<byte, uint>(result).ToArray();
    }
}
