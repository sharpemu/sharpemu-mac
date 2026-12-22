// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Ir;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The exact register sets and masks of the unobserved writes (Gen5MslCodegenOptions.ExactLaneUnobservedWrites):
/// the program frees guards the previous analysis kept and writes the same bytes as the program with every guard.
/// </summary>
public sealed class MslExactLaneObservationTests
{
    private const uint Untouched = 0xCDCDCDCD;

    // Lanes 0..39 run a loop of three trips. Each loads a word and adds it to v6 under the loop's own mask, so both
    // writes need no guard; an inner if (lanes 0..19) adds the lane to v6 and keeps its guard, since lanes 20..39
    // carry v6 round the loop. A rotated copy of v6 is stored: lane 32 takes it from lane 47, which is off and
    // holds what the unguarded sum left there, and must read 0.
    private static readonly uint[] LoopProgram =
    [
        0xD7650000, 0x000100C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD7660000, 0x000200C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x34080082,             // v_lshlrev_b32 v4, 2, v0
        0x7E0C0280,             // v_mov_b32 v6, 0
        0x7DA800A8,             // v_cmpx_gt_u32 exec, 40, v0 (never restored)
        0xBE82047E,             // s_mov_b64 s[2:3], exec
        0xBE840380,             // s_mov_b32 s4, 0
        0xE0301000, 0x80020804, // loop: buffer_load_dword v8, v4, s[8:11], 0 offen
        0x4A0C0D08,             // v_add_nc_u32 v6, v8, v6
        0x7DA80094,             // v_cmpx_gt_u32 exec, 20, v0
        0x4A0C0D00,             // v_add_nc_u32 v6, v0, v6
        0xBEFE0402,             // s_mov_b64 exec, s[2:3]
        0x80048104,             // s_add_u32 s4, s4, 1
        0xBF0A8304,             // s_cmp_lt_u32 s4, 3
        0xBF85FFF7,             // s_cbranch_scc1 loop
        0x7E1202FA, 0xFF092106, // v_mov_b32_dpp v9, v6 row_ror:1 bound_ctrl:0
        0xE0701000, 0x80020904, // buffer_store_dword v9, v4, s[8:11], 0 offen
        0xBF810000,             // s_endpgm
    ];

    [Fact]
    public void TheLoop_FreesGuards_AndWritesWhatTheGuardedProgramWrites()
    {
        var fixture = new Gen5ComputeFixture("exact-lanes-loop", LoopProgram, 8, 64 * 4);
        var exact = Compile(fixture, new Gen5MslCodegenOptions());
        var before = Compile(fixture, new Gen5MslCodegenOptions { ExactLaneUnobservedWrites = false });
        var guarded = Compile(fixture, new Gen5MslCodegenOptions(ExecGuardElision: false));

        Assert.False(IsGuarded(exact.Source, "v8"));
        Assert.True(IsGuarded(before.Source, "v8"));
        // The sum loses its guard, the inner one does not.
        Assert.True(IsGuarded(exact.Source, "v6"));
        Assert.True(GuardedWrites(exact.Source, "v6") < GuardedWrites(before.Source, "v6"));
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        var expected = Execute(fixture, guarded);
        Assert.Equal(expected, Execute(fixture, before));
        var actual = Execute(fixture, exact);
        Assert.Equal(expected, actual);
        for (var lane = 0; lane < 64; lane++)
        {
            var source = (lane & ~15) + ((lane - 1) & 15);
            var sum = source >= 40 ? 0 : unchecked(3 * Untouched + (source < 20 ? 3 * (uint)source : 0));
            Assert.Equal(lane < 40 ? sum : Untouched, BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan(lane * 4, 4)));
        }
    }

    // ---- The checks of the emitted text ----

    [Theory]
    [InlineData("uint t1 = v[4];\nif (exec) { v[8] = t1; }", null)]
    [InlineData("uint t1 = v[4] + v[5];\nv[8] = t1;", "reads v5")]
    [InlineData("uint t1 = v[4];", "leaves a destination register")]
    [InlineData("uint t1 = v[t0];\nv[8] = t1;", "reads a register by number")]
    [InlineData("uint t1 = recv[7];\nv[8] = t1;", null)]
    public void AMemoryInstructionsText_IsHeldAgainstItsDescription(string text, string? violation)
    {
        Assert.Equal(violation, Gen5MslTranslator.ExactRegisterViolation(text,
            default(VectorRegisterSet).With(4), default(VectorRegisterSet).With(8)));
    }

    // A lane picking its own bit of a saved mask is lane-local; a broadcast, a half of the wave in turn, a scalar
    // write or a wave-uniform value is not.
    [Theory]
    [InlineData("v[3] = ((((sharpemu_lane < 32u ? (s[2]) : (s[3])) >> (sharpemu_lane & 31u)) & 1u) != 0u) ? v[1] : v[2];", true)]
    [InlineData("if (sharpemu_lane < 32u) { v[3] = v[1]; }", false)]
    [InlineData("if (sharpemu_lane == t4) { t5 = v[1]; }", false)]
    [InlineData("s[2] = t4;", false)]
    [InlineData("uint t5 = simd_shuffle(v[1], t4);", false)]
    [InlineData("vcc = v[1] == 0u;", false)]
    public void AnExecRun_HoldsLaneLocalTextOnly(string text, bool laneLocal)
    {
        Assert.Equal(laneLocal, Gen5MslTranslator.IsLaneLocalRun(text));
    }

    // A 2D DIM names two coordinates, and a 3D T# behind it makes the lowering read a third register for the slice.
    // v2 is written by lanes 0..3 alone, so the exact analysis would take its guard; the text gives the read away and
    // the program is translated with the previous analysis. Behind a 2D T# nothing reads v2 and the guard goes.
    [Theory]
    [InlineData(Gen5ImageFixtures.ImageType3D, true)]
    [InlineData(Gen5ImageFixtures.ImageType2D, false)]
    public void ALoweringThatReadsAnUnnamedRegister_IsTranslatedWithThePreviousAnalysis(uint descriptorType, bool refused)
    {
        const uint exec = 126;
        ShaderCompileRequest? request = null;
        Assert.True(Gen5ImageFixtures.TryCompile("ImageStore", descriptorType, out _, out var error,
            instructionDimension: Gen5ImageFixtures.Dim2D, inspect: (built, _) => request = built,
            prologue:
            [
                new(0, Gen5ShaderEncoding.Sop1, "SMovB64", [0u], [Gen5Operand.Scalar(exec)], [Gen5Operand.Scalar(20)], null),
                new(0, Gen5ShaderEncoding.Vopc, "VCmpxGtU32", [0u], [Gen5Operand.Source(132), Gen5Operand.Vector(0)], [], null),
                new(0, Gen5ShaderEncoding.Vop1, "VMovB32", [0u], [Gen5Operand.Source(129)], [Gen5Operand.Vector(2)], null),
                new(0, Gen5ShaderEncoding.Sop1, "SMovB64", [0u], [Gen5Operand.Scalar(20)], [Gen5Operand.Scalar(exec)], null),
            ]), error);

        var refusals = Gen5MslTranslator.ExactLanesRefused;
        Assert.True(Gen5MslTranslator.TryCompileProgram(request!, out var exact, out error, new Gen5MslCodegenOptions()), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request!, out var before, out error,
            new Gen5MslCodegenOptions { ExactLaneUnobservedWrites = false }), error);

        Assert.True(IsGuarded(before.Source, "v2"), before.Source);
        Assert.Equal(refused, exact.Source == before.Source);
        Assert.Equal(refused, IsGuarded(exact.Source, "v2"));
        if (refused)
        {
            Assert.True(Gen5MslTranslator.ExactLanesRefused > refusals);
        }
    }

    private static Gen5MslShader Compile(Gen5ComputeFixture fixture, Gen5MslCodegenOptions options)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, 64, 64);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader;
    }

    private static byte[] Execute(Gen5ComputeFixture fixture, Gen5MslShader shader)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        var bytes = Enumerable.Repeat((byte)0xCD, fixture.StoreBackingBytes).ToArray();
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bytes,
            new byte[PushData.ByteSize], shader.ArgumentLayout!, 64,
            out var result, out var runError), runError);
        return result;
    }

    private static bool IsGuarded(string source, string register) => GuardedWrites(source, register) != 0;

    // Writes of the register behind "if (exec) { ... }" on one line or inside an "if (exec)" block.
    private static int GuardedWrites(string source, string register)
    {
        var count = Regex.Count(source, $@"if \(exec\) \{{ {register} = ");
        var guards = new Stack<bool>();
        var pending = false;
        foreach (var raw in source.Split('\n'))
        {
            var line = raw.Trim();
            if (line == "{")
            {
                guards.Push(pending);
            }
            else if (line.StartsWith('}') && guards.Count > 0)
            {
                guards.Pop();
            }
            else if (guards.Contains(true) && line.StartsWith(register + " = ", StringComparison.Ordinal))
            {
                count++;
            }

            pending = line == "if (exec)";
        }

        return count;
    }
}
