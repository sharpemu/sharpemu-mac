// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// S_CSELECT_B64 between lane masks: SCC is one value for the wave, so a lane needs its own bit of the chosen mask only, and
/// the two halves of a wave64 have nothing to exchange.
/// </summary>
public sealed class MslSelectLaneMaskTests
{
    private const uint Below40 = 2;    // s[2:3]: lanes 0..39
    private const uint Below8 = 12;    // s[12:13]: lanes 0..7
    private const uint Exec = 126;
    private const uint Zero = 128;
    private const uint MinusOne = 193;

    /// <summary>s[6:7] (or VCC) = SCC ? first : second, then every lane stores 9 where its bit is set and 3 where not.</summary>
    private static uint[] Program(bool scc, uint first, uint second, uint destination, uint[] reads) =>
    [
        0xD7650000, 0x000100C1,                      // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD7660000, 0x000200C1,                      // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x34080082,                                  // v_lshlrev_b32 v4, 2, v0
        0xD4C40002, 0x000200A8,                      // v_cmp_gt_u32 s[2:3], 40, v0
        0xD4C4000C, 0x00020088,                      // v_cmp_gt_u32 s[12:13], 8, v0
        scc ? 0xBF068080u : 0xBF078080u,             // s_cmp_eq_u32 / s_cmp_lg_u32 0, 0
        0x85800000 | (destination << 16) | (second << 8) | first,
        .. reads,
        0xE0701000, 0x80020504,                      // buffer_store_dword v5, v4, s[8:11], 0 offen
        0xBF810000,                                  // s_endpgm
    ];

    [Theory]
    [InlineData(true, Below40, Zero, 6u, 40)]
    [InlineData(false, Below40, Zero, 6u, 0)]
    [InlineData(true, Below40, MinusOne, 6u, 40)]
    [InlineData(false, Below40, MinusOne, 6u, 64)]
    [InlineData(true, Below40, Below8, 6u, 40)]
    [InlineData(false, Below40, Below8, 6u, 8)]
    [InlineData(true, Exec, Below8, 6u, 64)]
    [InlineData(false, Below8, Exec, 6u, 64)]
    [InlineData(true, Below8, Below40, 106u, 8)]
    [InlineData(false, Below8, Below40, 106u, 40)]
    [InlineData(true, Below40, Below40, 2u, 40)]
    public void ALanePicksItsOwnBit_WithNoExchange(bool scc, uint first, uint second, uint destination, int lanesOn)
    {
        // v_cndmask_b32 v5, 3, 9, destination
        var shader = Compile(Program(scc, first, second, destination, [0xD5010005, 0x00001283 | 0x00010000 | (destination << 18)]));
        Assert.DoesNotContain("threadgroup_barrier", shader.Source, StringComparison.Ordinal);
        AssertStores(shader, lane => lane < lanesOn ? 9 : 3);
    }

    [Theory]
    [InlineData(true, 8)]
    [InlineData(false, 40)]
    public void ExecFromASelect_TurnsThoseLanesOn(bool scc, int lanesOn)
    {
        var shader = Compile(Program(scc, Below8, Below40, Exec, [
            0x7E0A0289,               // v_mov_b32 v5, 9
            0xBEFE04C1,               // s_mov_b64 exec, -1
            0x4A0A0A83,               // v_add_nc_u32 v5, 3, v5
        ]));
        Assert.DoesNotContain("threadgroup_barrier", shader.Source, StringComparison.Ordinal);
        AssertStores(shader, lane => lane < lanesOn ? 12 : 3);
    }

    [Theory]
    [InlineData(true, 40)]
    [InlineData(false, 8)]
    public void TheChosenMaskReadAsData_CountsBothHalves(bool scc, int lanesOn)
    {
        var shader = Compile(Program(scc, Below40, Below8, 6, [
            0xBE851006,               // s_bcnt1_i32_b64 s5, s[6:7]
            0x7E0A0205,               // v_mov_b32 v5, s5
        ]));
        AssertStores(shader, _ => lanesOn);
    }

    [Theory]
    [InlineData(true, 9)]
    [InlineData(false, 3)]
    public void SccIsLeftAsItWas(bool scc, int expected)
    {
        // The select of an empty or a full mask must not write SCC: s_cselect_b32 s5, 9, 3 reads the compare's.
        var shader = Compile(Program(scc, Zero, Below40, 6, [0x85058389, 0x7E0A0205]));
        AssertStores(shader, _ => expected);
    }

    [Theory]
    [InlineData(true, 9)]
    [InlineData(false, 3)]
    public void ASelectOfAPairThatNeedsNoExchange_AddsNone(bool scc, int expected)
    {
        // VCC = SCC ? EXEC : 0, whose pair S_CBRANCH_VCCZ reads: EXEC's pair is known from the wave's entry.
        var shader = Compile(Program(scc, Exec, Zero, 106, [
            0x7E0A0283,               // v_mov_b32 v5, 3
            0xBF860001,               // s_cbranch_vccz +1
            0x4A0A0A86,               // v_add_nc_u32 v5, 6, v5
        ]));
        Assert.DoesNotContain("threadgroup_barrier", shader.Source, StringComparison.Ordinal);
        AssertStores(shader, _ => expected);
    }

    private const int DispatchedLanes = 40;

    /// <summary>Data that passes through 64-bit moves and selects keeps the bits whose lanes the dispatch leaves out of the
    /// group: those lanes have left, so an exchange of lane bits would zero them.</summary>
    [Theory]
    [InlineData(new[] { 0xBF078080u, 0x85861604u }, 0x44444444)]   // s_cmp_lg_u32 0, 0; s_cselect_b64 s[6:7], s[4:5], s[22:23]
    [InlineData(new[] { 0xBF068080u, 0x85861604u }, 0x22222222)]   // s_cmp_eq_u32 0, 0; the same
    [InlineData(new[] { 0xBE860404u }, 0x22222222)]                // s_mov_b64 s[6:7], s[4:5]
    [InlineData(new[] { 0xBE860804u }, unchecked((int)0xDDDDDDDD))] // s_not_b64 s[6:7], s[4:5]
    public void InAPartialGroup_DataKeepsTheBitsOfLanesThatNeverRan(uint[] operation, int expected)
    {
        var shader = Compile([
            0xD7650000, 0x000100C1,   // v_mbcnt_lo_u32_b32 v0, -1, 0
            0xD7660000, 0x000200C1,   // v_mbcnt_hi_u32_b32 v0, -1, v0
            0x34080082,               // v_lshlrev_b32 v4, 2, v0
            0xBE9403FF, 0x11111111,   // s_mov_b32 s20..s23
            0xBE9503FF, 0x22222222,
            0xBE9603FF, 0x33333333,
            0xBE9703FF, 0x44444444,
            0xBE840414,               // s_mov_b64 s[4:5], s[20:21]
            .. operation,
            0x7E0A0207,               // v_mov_b32 v5, s7
            0xE0701000, 0x80020504,   // buffer_store_dword v5, v4, s[8:11], 0 offen
            0xBF810000,               // s_endpgm
        ], DispatchedLanes);
        AssertStores(shader, lane => lane < DispatchedLanes ? expected : unchecked((int)0xCDCDCDCD));
    }

    [Fact]
    public void InAPartialGroup_AnInvertedMaskHasTheLanesThatNeverRan()
    {
        var shader = Compile([
            0xD7650000, 0x000100C1,   // v_mbcnt_lo_u32_b32 v0, -1, 0
            0xD7660000, 0x000200C1,   // v_mbcnt_hi_u32_b32 v0, -1, v0
            0x34080082,               // v_lshlrev_b32 v4, 2, v0
            0xD4C4000C, 0x00020088,   // v_cmp_gt_u32 s[12:13], 8, v0
            0xBE86080C,               // s_not_b64 s[6:7], s[12:13]
            0xBE851006,               // s_bcnt1_i32_b64 s5, s[6:7]
            0x7E0A0205,               // v_mov_b32 v5, s5
            0xE0701000, 0x80020504,   // buffer_store_dword v5, v4, s[8:11], 0 offen
            0xBF810000,               // s_endpgm
        ], DispatchedLanes);
        AssertStores(shader, lane => lane < DispatchedLanes ? 56 : unchecked((int)0xCDCDCDCD));
    }

    private static Gen5ComputeFixture Fixture(uint[] program) => new("select-lane-mask", program, 8, 64 * 4);

    private static Gen5MslShader Compile(uint[] program, uint threads = ShaderCompileRequest.UnboundedThreadCount)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(Fixture(program), 64, 64, threadCountX: threads);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, new Gen5MslCodegenOptions()), error);
        return shader;
    }

    private static void AssertStores(Gen5MslShader shader, Func<int, int> expected)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint,
            Enumerable.Repeat((byte)0xCD, 64 * 4).ToArray(), new byte[Resources.PushData.ByteSize],
            shader.ArgumentLayout!, 64, out var result, out var runError), runError);
        Assert.Equal(
            Enumerable.Range(0, 64).Select(expected),
            Enumerable.Range(0, 64).Select(lane => BinaryPrimitives.ReadInt32LittleEndian(result.AsSpan(lane * 4, 4))));
    }
}
