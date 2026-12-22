// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// S_AND_SAVEEXEC reads the EXEC it narrows without naming it. When its mask is plain data the translator may compute it from
/// the 64-bit EXEC pair, which then has to hold the lanes an earlier block left on: here V_CMPX narrows EXEC, a scalar branch
/// ends the block, and no other instruction reads the pair.
/// </summary>
public sealed class MslSaveexecPairFormTests
{
    private const uint LanesBelow40 = 0x7DA800A8;   // v_cmpx_gt_u32 40, v0
    private const uint NoLane = 0x7DA80080;         // v_cmpx_gt_u32 0, v0

    private static uint[] Program(uint narrowsExec, params uint[] afterSaveexec) =>
    [
        0xD7650000, 0x000100C1,   // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD7660000, 0x000200C1,   // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x34080082,               // v_lshlrev_b32 v4, 2, v0
        0x7E0A0280,               // v_mov_b32 v5, 0
        0xBE8E03C1,               // s_mov_b32 s14, -1: plain data, no lane mask
        0xBE8F03C1,               // s_mov_b32 s15, -1
        narrowsExec,
        0xBF060E0E,               // s_cmp_eq_u32 s14, s14
        0xBF840001,               // s_cbranch_scc0 +1
        0x4A0A0083,               // v_add_nc_u32 v5, 3, v0
        0xBE82240E,               // s_and_saveexec_b64 s[2:3], s[14:15]
        .. afterSaveexec,
        0xE0701000, 0x80020504,   // buffer_store_dword v5, v4, s[8:11], 0 offen
        0xBF810000,               // s_endpgm
    ];

    [Fact]
    public void ALaneAnEarlierBlockTurnedOff_StaysOff() =>
        AssertStores("lanes", exchanges: 0, Program(LanesBelow40,
            0x4A0A0085,           // v_add_nc_u32 v5, 5, v0
            0xBEFE04C1),          // s_mov_b64 exec, -1
            lane => lane < 40 ? lane + 5 : 0);

    [Fact]
    public void ThePairReadAfterwards_CountsTheLanesLeftOn() =>
        AssertStores("pair", exchanges: 1, Program(LanesBelow40,
            0xBE85107E,           // s_bcnt1_i32_b64 s5, exec
            0xBEFE04C1,           // s_mov_b64 exec, -1
            0x7E0A0205),          // v_mov_b32 v5, s5
            _ => 40);

    [Fact]
    public void TheSavedExec_HoldsTheLanesTheEarlierBlockLeftOn() =>
        AssertStores("saved", exchanges: 1, Program(LanesBelow40,
            0xBE851002,           // s_bcnt1_i32_b64 s5, s[2:3]
            0xBEFE04C1,           // s_mov_b64 exec, -1
            0x7E0A0205),          // v_mov_b32 v5, s5
            _ => 40);

    [Theory]
    [InlineData(LanesBelow40, 9)]
    [InlineData(NoLane, 0)]
    public void Scc_SaysWhetherALaneIsLeft(uint narrowsExec, int expected) =>
        AssertStores($"scc-{expected}", exchanges: 1, Program(narrowsExec,
            0x85058089,           // s_cselect_b32 s5, 9, 0
            0xBEFE04C1,           // s_mov_b64 exec, -1
            0x7E0A0205),          // v_mov_b32 v5, s5
            _ => expected);

    private static void AssertStores(string name, int exchanges, uint[] program, Func<int, int> expected)
    {
        var fixture = new Gen5ComputeFixture($"saveexec-pair-form-{name}", program, 8, 64 * 4);
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, 64, 64);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, new Gen5MslCodegenOptions()), error);
        // Without a device: the pair is exchanged when a result is read as one, and not read at all when none is.
        Assert.Equal(exchanges, shader.Source.Split("threadgroup_barrier(").Length - 1);
        Assert.Equal(exchanges != 0, shader.Source.Contains("(ulong)s126", StringComparison.Ordinal));
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint,
            Enumerable.Repeat((byte)0xCD, fixture.StoreBackingBytes).ToArray(), new byte[Resources.PushData.ByteSize],
            shader.ArgumentLayout!, 64, out var result, out var runError), runError);
        Assert.Equal(
            Enumerable.Range(0, 64).Select(expected),
            Enumerable.Range(0, 64).Select(lane => BinaryPrimitives.ReadInt32LittleEndian(result.AsSpan(lane * 4, 4))));
    }
}
