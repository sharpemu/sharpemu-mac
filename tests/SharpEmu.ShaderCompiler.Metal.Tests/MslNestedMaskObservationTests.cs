// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Text.RegularExpressions;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The nested-mask rules of the lane-exact unobserved writes (Gen5MslCodegenOptions.NestedMaskUnobservedWrites):
/// translated with a partial EXEC, the program frees guards the previous analysis kept and writes the same bytes as
/// the program with every guard.
/// </summary>
public sealed class MslNestedMaskObservationTests
{
    // A bounds check (lanes 0..47), an outer write of v7, then an inner if (lanes 0..19) saved with S_MOV and
    // restored from the copy. v7 is read after the if by lanes 0..47 only, so its write needs no guard; the
    // inner write of v5 keeps its guard, since lanes 20..47 read the old v5 (7) after the restore. Lanes 48..63
    // store nothing.
    private static readonly uint[] InnerIfProgram =
    [
        0xD7650000, 0x000100C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD7660000, 0x000200C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x34080082,             // v_lshlrev_b32 v4, 2, v0
        0x7E0C02C0,             // v_mov_b32 v6, 64
        0x7E0A0287,             // v_mov_b32 v5, 7
        0x7DA800B0,             // v_cmpx_gt_u32 exec, 48, v0 (never restored)
        0x4A0E0085,             // v_add_nc_u32 v7, 5, v0
        0xBE82047E,             // s_mov_b64 s[2:3], exec
        0x7DA80094,             // v_cmpx_gt_u32 exec, 20, v0
        0x4A0A0107,             // v_add_nc_u32 v5, v7, v0
        0xBEFE0402,             // s_mov_b64 exec, s[2:3]
        0x4A0C0F05,             // v_add_nc_u32 v6, v5, v7
        0xE0701000, 0x80020604, // buffer_store_dword v6, v4, s[8:11], 0 offen
        0xBF810000,             // s_endpgm
    ];

    // A bounds check (lanes 0..47), THEN (lanes 0..19) writes v5, ELSE (lanes 20..47) writes v5 = 1 before
    // reading it: THEN's write needs no guard, ELSE's keeps it (the THEN lanes read v5 after the join).
    private static readonly uint[] IfElseProgram =
    [
        0xD7650000, 0x000100C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD7660000, 0x000200C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x34080082,             // v_lshlrev_b32 v4, 2, v0
        0x7DA800B0,             // v_cmpx_gt_u32 exec, 48, v0 (never restored)
        0x7D880094,             // v_cmp_gt_u32 vcc, 20, v0
        0xBE82246A,             // s_and_saveexec_b64 s[2:3], vcc
        0x4A0A0085,             // v_add_nc_u32 v5, 5, v0
        0x8AFE7E02,             // s_andn2_b64 exec, s[2:3], exec
        0x7E0A0281,             // v_mov_b32 v5, 1
        0x88FE027E,             // s_or_b64 exec, exec, s[2:3]
        0x4A0C0B05,             // v_add_nc_u32 v6, v5, v5
        0xE0701000, 0x80020604, // buffer_store_dword v6, v4, s[8:11], 0 offen
        0xBF810000,             // s_endpgm
    ];

    public static TheoryData<string> Programs => new() { "inner-if", "if-else" };

    [Theory]
    [MemberData(nameof(Programs))]
    public void ThePartialMaskProgram_FreesGuards_AndWritesWhatTheGuardedProgramWrites(string name)
    {
        var program = name == "inner-if" ? InnerIfProgram : IfElseProgram;
        var fixture = new Gen5ComputeFixture("nested-mask-" + name, program, 8, 64 * 4);
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, 64, 64);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var nested, out var error,
            new Gen5MslCodegenOptions()), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var before, out error,
            new Gen5MslCodegenOptions { NestedMaskUnobservedWrites = false }), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var guarded, out error,
            new Gen5MslCodegenOptions(ExecGuardElision: false)), error);

        Assert.True(UnguardedWrites(nested.Source) > UnguardedWrites(before.Source),
            $"nested {UnguardedWrites(nested.Source)} unguarded writes, before {UnguardedWrites(before.Source)}");
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        var expected = Execute(fixture, guarded);
        Assert.Equal(expected, Execute(fixture, before));
        var actual = Execute(fixture, nested);
        Assert.Equal(expected, actual);
        for (var lane = 0; lane < 64; lane++)
        {
            var value = BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan(lane * 4, 4));
            // Lanes 48..63 store nothing: the store keeps its guard.
            var want = lane >= 48 ? 0xCDCDCDCDu
                : name == "inner-if" ? lane < 20 ? (uint)(3 * lane + 10) : (uint)(lane + 12)
                : lane < 20 ? (uint)(2 * (lane + 5)) : 2u;
            Assert.Equal(want, value);
        }
    }

    private static byte[] Execute(Gen5ComputeFixture fixture, Gen5MslShader shader)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        var bytes = Enumerable.Repeat((byte)0xCD, fixture.StoreBackingBytes).ToArray();
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bytes,
            new byte[Resources.PushData.ByteSize], shader.ArgumentLayout!, 64,
            out var result, out var runError), runError);
        return result;
    }

    // Vector register writes outside any "if (exec)" guard or run, in the entry body.
    private static int UnguardedWrites(string source)
    {
        var count = 0;
        var depth = 0;
        var pending = false;
        var guardDepths = new Stack<bool>();
        foreach (var raw in source.Split('\n'))
        {
            var line = raw.Trim();
            if (line.StartsWith("if (exec) {", StringComparison.Ordinal))
            {
                continue;
            }

            if (line == "if (exec)")
            {
                pending = true;
                continue;
            }

            if (line == "{")
            {
                guardDepths.Push(pending);
                depth += pending ? 1 : 0;
                pending = false;
                continue;
            }

            pending = false;
            if (line.StartsWith('}'))
            {
                if (guardDepths.Count > 0 && guardDepths.Pop())
                {
                    depth--;
                }

                continue;
            }

            if (depth == 0 && Regex.IsMatch(line, @"^v\d+ = "))
            {
                count++;
            }
        }

        return count;
    }
}
