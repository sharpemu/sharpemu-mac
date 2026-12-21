// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// EXEC shadows (Gen5MslCodegenOptions.ExecShadows, Ir.Gen5ExecShadowAnalysis): writes under a narrowed EXEC that a
/// masked-off lane reads back after the restore drop their guards, the masked-off lanes' value is kept in a shadow and
/// merged back once before the restore, and the program writes the same bytes as the program with every guard.
/// </summary>
public sealed class MslExecShadowTests
{
    // An inner if (lanes 0..19) writes v5 three times; lanes 20..63 read the old v5 (7) after the restore, so every
    // one of those writes needs its guard without a shadow. With one, the three writes run in every lane and one
    // select before the restore puts lanes 20..63's 7 back.
    private static readonly uint[] InnerIfProgram =
    [
        0xD7650000, 0x000100C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD7660000, 0x000200C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x34080082,             // v_lshlrev_b32 v4, 2, v0
        0x7E0A0287,             // v_mov_b32 v5, 7
        0xBE82047E,             // s_mov_b64 s[2:3], exec
        0x7DA80094,             // v_cmpx_gt_u32 exec, 20, v0
        0x4A0A0105,             // v_add_nc_u32 v5, v5, v0
        0x4A0A0105,             // v_add_nc_u32 v5, v5, v0
        0x4A0A0105,             // v_add_nc_u32 v5, v5, v0
        0xBEFE0402,             // s_mov_b64 exec, s[2:3]
        0x4A0C0105,             // v_add_nc_u32 v6, v5, v0
        0xE0701000, 0x80020604, // buffer_store_dword v6, v4, s[8:11], 0 offen
        0xBF810000,             // s_endpgm
    ];

    [Fact]
    public void TheInnerIf_MergesOnceBeforeTheRestore_AndWritesWhatTheGuardedProgramWrites()
    {
        var fixture = new Gen5ComputeFixture("exec-shadow-inner-if", InnerIfProgram, 8, 64 * 4);
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, 64, 64);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shadowed, out var error,
            new Gen5MslCodegenOptions { ExecShadows = true }), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var plain, out error,
            new Gen5MslCodegenOptions()), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var guarded, out error,
            new Gen5MslCodegenOptions(ExecGuardElision: false)), error);

        Assert.Contains("uint vsh5 = 0u;", shadowed.Source);
        Assert.Contains("v5 = exec ? v5 : vsh5;", shadowed.Source);
        Assert.DoesNotContain("vsh", plain.Source);
        Assert.True(Guards(shadowed.Source) < Guards(plain.Source),
            $"shadowed {Guards(shadowed.Source)} guards, plain {Guards(plain.Source)}");
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        var expected = Execute(fixture, guarded);
        Assert.Equal(expected, Execute(fixture, plain));
        var actual = Execute(fixture, shadowed);
        Assert.Equal(expected, actual);
        for (var lane = 0; lane < 64; lane++)
        {
            var value = BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan(lane * 4, 4));
            Assert.Equal(lane < 20 ? (uint)(7 + 4 * lane) : (uint)(7 + lane), value);
        }
    }

    // The inner if again, with an S_CBRANCH_EXECZ over one more instruction before the restore. The analysis counts an
    // EXEC branch as a merge point, so v5's select goes before the branch and none before the restore; the branch is a
    // block's last instruction, and the translator's branch code returned before writing the merge, which left lanes
    // 20..63 with the clobbered v5 (Demon's Souls kernel 2119E37A).
    private static readonly uint[] BranchMergeProgram =
    [
        0xD7650000, 0x000100C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD7660000, 0x000200C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x34080082,             // v_lshlrev_b32 v4, 2, v0
        0x7E0A0287,             // v_mov_b32 v5, 7
        0xBE82047E,             // s_mov_b64 s[2:3], exec
        0x7DA80094,             // v_cmpx_gt_u32 exec, 20, v0
        0x4A0A0105,             // v_add_nc_u32 v5, v5, v0
        0x4A0A0105,             // v_add_nc_u32 v5, v5, v0
        0x4A0A0105,             // v_add_nc_u32 v5, v5, v0
        0xBF880001,             // s_cbranch_execz 1
        0x4A0E0100,             // v_add_nc_u32 v7, v0, v0
        0xBEFE0402,             // s_mov_b64 exec, s[2:3]
        0x4A0C0105,             // v_add_nc_u32 v6, v5, v0
        0xE0701000, 0x80020604, // buffer_store_dword v6, v4, s[8:11], 0 offen
        0xBF810000,             // s_endpgm
    ];

    [Fact]
    public void AMergeBeforeABlockEndingBranch_IsWritten()
    {
        var fixture = new Gen5ComputeFixture("exec-shadow-branch-merge", BranchMergeProgram, 8, 64 * 4);
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, 64, 64);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shadowed, out var error,
            new Gen5MslCodegenOptions { ExecShadows = true }), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var guarded, out error,
            new Gen5MslCodegenOptions(ExecGuardElision: false)), error);

        Assert.Contains("v5 = exec ? v5 : vsh5;", shadowed.Source);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        var actual = Execute(fixture, shadowed);
        Assert.Equal(Execute(fixture, guarded), actual);
        for (var lane = 0; lane < 64; lane++)
        {
            var value = BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan(lane * 4, 4));
            Assert.Equal(lane < 20 ? (uint)(7 + 4 * lane) : (uint)(7 + lane), value);
        }
    }

    // The switch is part of the translation identity: a cached translation of one setting is never served to the other.
    [Fact]
    public void TheSwitch_IsATranslationSwitch() =>
        Assert.Contains("SHARPEMU_MSL_EXEC_SHADOWS", Gen5MslTranslationSwitches.Translation);

    private static byte[] Execute(Gen5ComputeFixture fixture, Gen5MslShader shader)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        var bytes = Enumerable.Repeat((byte)0xCD, fixture.StoreBackingBytes).ToArray();
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bytes,
            new byte[Resources.PushData.ByteSize], shader.ArgumentLayout!, 64,
            out var result, out var runError), runError);
        return result;
    }

    private static int Guards(string source) =>
        source.Split('\n').Count(static line => line.TrimStart().StartsWith("if (exec)", StringComparison.Ordinal));
}
