// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// V_MIN/MAX/MIN3/MAX3/MED3_F32 lowered without the bit-level helpers
/// (<see cref="Gen5MslCodegenOptions.NativeFloatMinMax"/>) give the helpers' bits for every
/// pair of a sweep of special values: zeros of both signs, denormals, infinities, quiet and
/// signalling NaNs with payloads, and ordinary numbers. The operands come from a buffer, so
/// nothing is folded at compile time; each variant runs with the switch on and off, in the
/// flushing FLOAT_MODE and in the one that keeps f32 denormals, and the outputs must match.
/// </summary>
public sealed class MslNativeMinMaxSweepTests(ITestOutputHelper output)
{
    private const int Lanes = 1024;

    private static readonly uint[] Values =
    [
        0x00000000u, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x3F000000u, 0xBF000000u, 0x7F800000u, 0xFF800000u,
        0x7F7FFFFFu, 0xFF7FFFFFu, 0x00800000u, 0x80800000u, 0x00000001u, 0x80000001u, 0x007FFFFFu, 0x807FFFFFu,
        0x7FC00000u, 0xFFC00000u, 0x7F800001u, 0xFF800002u, 0x7FC12345u, 0x7FFFFFFFu, 0x40000000u, 0xC0000000u,
        0x0DA24260u, 0x8DA24260u, 0x3F800001u, 0x3F7FFFFFu, 0x40490FDBu, 0xC0490FDBu, 0x4B000000u, 0x00400000u,
    ];

    // v1..v3 are read from the buffer, the inserted instruction writes v4 (see Fixture).
    public static readonly TheoryData<string, uint[]> Variants = new()
    {
        { "v_max_f32_e32 v4, v1, v2", [0x20080501u] },
        { "v_min_f32_e32 v4, v1, v2", [0x1E080501u] },
        { "v_max_f32_e64 v4, v1, v2 clamp", [0xD5108004u, 0x02020501u] },
        { "v_max_f32_e64 v4, -v1, |v2|", [0xD5100204u, 0x22020501u] },
        { "v_max3_f32 v4, v1, v2, v3", [0xD5540004u, 0x040E0501u] },
        { "v_min3_f32 v4, v1, v2, v3", [0xD5510004u, 0x040E0501u] },
        { "v_med3_f32 v4, v1, v2, v3", [0xD5570004u, 0x040E0501u] },
        { "v_max_f32_e32 v4, 0, v1", [0x20080280u] },
        { "v_min_f32_e32 v4, 0, v1", [0x1E080280u] },
        { "v_max_f32_e32 v4, 0x80000000, v1", [0x200802FFu, 0x80000000u] },
        { "v_min_f32_e32 v4, 0x80000000, v1", [0x1E0802FFu, 0x80000000u] },
        { "v_max_f32_e64 v4, neg(0), v1", [0xD5100004u, 0x22020280u] },
        { "v_min_f32_e64 v4, neg(0), v1", [0xD50F0004u, 0x22020280u] },
        { "v_max_f32_e32 v4, 1.0, v1", [0x200802F2u] },
        { "v_min_f32_e32 v4, 1.0, v1", [0x1E0802F2u] },
        { "v_max_f32_e32 v4, -1.0, v1", [0x200802F3u] },
        { "v_min_f32_e32 v4, -1.0, v1", [0x1E0802F3u] },
        { "v_max_f32_e32 v4, 0x7f800000, v1", [0x200802FFu, 0x7F800000u] },
        { "v_min_f32_e32 v4, 0x7f800000, v1", [0x1E0802FFu, 0x7F800000u] },
        { "v_max_f32_e32 v4, 0xff800000, v1", [0x200802FFu, 0xFF800000u] },
        { "v_min_f32_e32 v4, 0xff800000, v1", [0x1E0802FFu, 0xFF800000u] },
        { "v_max_f32_e32 v4, 1, v1", [0x20080281u] },
        { "v_min_f32_e32 v4, 0x80000001, v1", [0x1E0802FFu, 0x80000001u] },
        { "v_max_f32_e32 v4, 0x7f7fffff, v1", [0x200802FFu, 0x7F7FFFFFu] },
        { "v_max_f32_e64 v4, v1, 0", [0xD5100004u, 0x02010101u] },
        { "v_max_f32_e64 v4, |v1|, 0", [0xD5100104u, 0x02010101u] },
        { "v_min_f32_e64 v4, -v1, 0", [0xD50F0004u, 0x22010101u] },
        { "v_max_f32_e64 v4, 0, v1 clamp", [0xD5108004u, 0x02020280u] },
        { "v_max3_f32 v4, v1, v2, 0", [0xD5540004u, 0x02020501u] },
        { "v_min3_f32 v4, v1, 1.0, v2", [0xD5510004u, 0x0409E501u] },
        { "v_max3_f32 v4, 0, v1, -1.0", [0xD5540004u, 0x03CE0280u] },
        { "v_med3_f32 v4, v1, 0, 1.0", [0xD5570004u, 0x03C90101u] },
        { "v_med3_f32 v4, v1, -1.0, 1.0", [0xD5570004u, 0x03C9E701u] },
        { "v_med3_f32 v4, 0, v1, 1.0", [0xD5570004u, 0x03CA0280u] },
        { "v_med3_f32 v4, 1.0, 0, v1", [0xD5570004u, 0x040500F2u] },
        { "v_med3_f32 v4, v1, 0x80000000, 1.0", [0xD5570004u, 0x03C9FF01u, 0x80000000u] },
        { "v_med3_f32 v4, v1, -1.0, 0x80000000", [0xD5570004u, 0x03FDE701u, 0x80000000u] },
        { "v_med3_f32 v4, v1, 1.0, 1.0", [0xD5570004u, 0x03C9E501u] },
        { "v_med3_f32 v4, -v1, 0, 1.0", [0xD5570004u, 0x23C90101u] },
        { "v_med3_f32 v4, v1, 0.5, 2.0", [0xD5570004u, 0x03D1E101u] },
    };

    private static Gen5ComputeFixture Fixture(uint[] operation) => new(
        "minmax-sweep",
        [
            0x34140082u,              // v_lshlrev_b32 v10, 2, v0
            0xE0301000u, 0x8002010Au, // buffer_load_dword v1, v10, s[8:11], 0 offen
            0x4A1614FFu, 0x00001000u, // v_add_nc_u32 v11, 0x1000, v10
            0xE0301000u, 0x8002020Bu, // buffer_load_dword v2, v11, s[8:11], 0 offen
            0x4A1614FFu, 0x00002000u, // v_add_nc_u32 v11, 0x2000, v10
            0xE0301000u, 0x8002030Bu, // buffer_load_dword v3, v11, s[8:11], 0 offen
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            .. operation,
            0x4A1614FFu, 0x00003000u, // v_add_nc_u32 v11, 0x3000, v10
            0xE0701000u, 0x8002040Bu, // buffer_store_dword v4, v11, s[8:11], 0 offen
            0xBF810000u,              // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: 4 * Lanes * sizeof(uint));

    private static Gen5MslShader Compile(uint[] operation, uint floatMode, bool native, bool plain = false)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(Fixture(operation), localSizeX: Lanes, floatMode: floatMode);
        Assert.True(
            Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error,
                new Gen5MslCodegenOptions(NativeFloatMinMax: native) { NativeFloatEdges = plain }),
            error);
        return shader;
    }

    [Theory]
    [MemberData(nameof(Variants))]
    public void ConstantOperandsAndFlushedPairsSkipTheHelpers(string assembly, uint[] operation)
    {
        var native = Compile(operation, ShaderCompileRequest.DefaultFloatMode, native: true);
        var helper = Compile(operation, ShaderCompileRequest.DefaultFloatMode, native: false);
        // The prelude's own definitions and calls are in both sources alike.
        static int Calls(string source) =>
            source.Split("sharpemu_max_f32(").Length + source.Split("sharpemu_min_f32(").Length +
            source.Split("sharpemu_med3_f32(").Length;
        var keepsHelper = assembly is "v_med3_f32 v4, v1, v2, v3" or "v_med3_f32 v4, v1, 1.0, 1.0" or "v_med3_f32 v4, v1, -1.0, 0x80000000";
        if (keepsHelper)
        {
            Assert.Equal(Calls(helper.Source), Calls(native.Source));
        }
        else
        {
            Assert.True(Calls(native.Source) < Calls(helper.Source), assembly);
        }
    }

    [Theory]
    [MemberData(nameof(Variants))]
    public void NativeLoweringMatchesTheHelpersBitForBit(string assembly, uint[] operation)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Numerical execution requires the exclusive Metal device gate.");
            return;
        }

        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        var threeOperands = assembly.Contains("3_f32", StringComparison.Ordinal);
        foreach (var floatMode in new[] { ShaderCompileRequest.DefaultFloatMode, 0xF0u })
        {
            var native = Compile(operation, floatMode, native: true);
            var helper = Compile(operation, floatMode, native: false);
            for (var run = 0; run < (threeOperands ? Values.Length : 1); run++)
            {
                var buffer = new byte[4 * Lanes * sizeof(uint)];
                for (var lane = 0; lane < Lanes; lane++)
                {
                    BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(lane * 4), Values[lane % Values.Length]);
                    BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan((Lanes + lane) * 4), Values[lane / Values.Length]);
                    BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan((2 * Lanes + lane) * 4), Values[(run + lane) % Values.Length]);
                }

                var expected = Execute(helper, buffer);
                var actual = Execute(native, buffer);
                for (var lane = 0; lane < Lanes; lane++)
                {
                    var want = BinaryPrimitives.ReadUInt32LittleEndian(expected.AsSpan((3 * Lanes + lane) * 4));
                    var got = BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan((3 * Lanes + lane) * 4));
                    Assert.True(
                        want == got,
                        $"{assembly} float_mode=0x{floatMode:X2} a=0x{Values[lane % Values.Length]:X8} b=0x{Values[lane / Values.Length]:X8} " +
                        $"c=0x{Values[(run + lane) % Values.Length]:X8}: helper 0x{want:X8}, native 0x{got:X8}");
                }
            }
        }
    }

    // Gen5MslCodegenOptions.NativeFloatEdges: fmin and fmax alone. The number, the NaN that is left and the choice against a
    // NaN are the helpers'; only which of two zeros, and what becomes of a denormal, may differ, and that not in a program that
    // keeps its denormals.
    [Theory]
    [MemberData(nameof(Variants))]
    public void PlainMinMaxDiffersOnlyInZerosAndDenormals(string assembly, uint[] operation)
    {
        var plainFlushing = Compile(operation, ShaderCompileRequest.DefaultFloatMode, native: true, plain: true);
        var keepsRules = assembly is "v_med3_f32 v4, v1, v2, v3";
        var body = plainFlushing.Source.Split("kernel void")[1];
        Assert.Equal(!keepsRules, body.Contains("fmin(", StringComparison.Ordinal) || body.Contains("fmax(", StringComparison.Ordinal));
        Assert.Equal(keepsRules, body.Contains("& 0x7F800000u) == 0u", StringComparison.Ordinal));
        Assert.Equal(Compile(operation, 0xF0u, native: true).Source.Split("kernel void")[1],
            Compile(operation, 0xF0u, native: true, plain: true).Source.Split("kernel void")[1]);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Numerical execution requires the exclusive Metal device gate.");
            return;
        }

        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        var helper = Compile(operation, ShaderCompileRequest.DefaultFloatMode, native: false);
        for (var run = 0; run < (assembly.Contains("3_f32", StringComparison.Ordinal) ? Values.Length : 1); run++)
        {
            var buffer = new byte[4 * Lanes * sizeof(uint)];
            for (var lane = 0; lane < Lanes; lane++)
            {
                BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(lane * 4), Values[lane % Values.Length]);
                BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan((Lanes + lane) * 4), Values[lane / Values.Length]);
                BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan((2 * Lanes + lane) * 4), Values[(run + lane) % Values.Length]);
            }

            var expected = Execute(helper, buffer);
            var actual = Execute(plainFlushing, buffer);
            for (var lane = 0; lane < Lanes; lane++)
            {
                var want = BinaryPrimitives.ReadUInt32LittleEndian(expected.AsSpan((3 * Lanes + lane) * 4));
                var got = BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan((3 * Lanes + lane) * 4));
                Assert.True(
                    want == got || (IsNaN(want) && IsNaN(got)) || ((want & 0x7F800000u) == 0 && (got & 0x7F800000u) == 0),
                    $"{assembly} a=0x{Values[lane % Values.Length]:X8} b=0x{Values[lane / Values.Length]:X8} " +
                    $"c=0x{Values[(run + lane) % Values.Length]:X8}: helper 0x{want:X8}, plain 0x{got:X8}");
            }
        }
    }

    private const int Bits = -1;

    public static readonly TheoryData<string, uint[], int> Functions = new()
    {
        { "v_rcp_f32 v4, v1", [0x7E085501u], 0 },
        { "v_rsq_f32 v4, v1", [0x7E085D01u], 0 },
        { "v_sqrt_f32 v4, v1", [0x7E086701u], 2 },
        { "v_exp_f32 v4, v1", [0x7E084B01u], 0 },
        { "v_log_f32 v4, v1", [0x7E084F01u], 4 },
        { "v_fract_f32 v4, v1", [0x7E084101u], 0 },
        { "v_sin_f32 v4, v1", [0x7E086B01u], 1 },
        { "v_cos_f32 v4, v1", [0x7E086D01u], 1 },
        { "v_cvt_u32_f32 v4, v1", [0x7E080F01u], Bits },
        // There and back is not a rounding toward zero: a negative number comes back as 0, a large one as the limit.
        { "v_cvt_u32_f32 v4, v1; v_cvt_f32_u32 v4, v4", [0x7E080F01u, 0x7E080D04u], Bits },
    };

    // The same switch around the functions: the bits of the guarded form for every input but for which NaN it is, a log2 within
    // four ulp of the guest's and exact for a power of two, a square root within two and exact for a square. A sweep of all
    // 2^32 inputs on an M4 gave the same.
    [Theory]
    [MemberData(nameof(Functions))]
    public void PlainFunctionsGiveTheGuardedResults(string assembly, uint[] operation, int ulps)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(Fixture(operation), localSizeX: Lanes);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var plain, out var error, new Gen5MslCodegenOptions { HalfTurnTrig = false }), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var guarded, out error, new Gen5MslCodegenOptions { NativeFloatEdges = false }), error);
        var body = plain.Source.Split("kernel void")[1];
        Assert.DoesNotContain("sharpemu_flush_f32_denorm(", body, StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_log2_f32(", body, StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_pick(isnan(", body, StringComparison.Ordinal);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Numerical execution requires the exclusive Metal device gate.");
            return;
        }

        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        var state = 0x12345678u;
        for (var run = 0; run < 16; run++)
        {
            var buffer = new byte[4 * Lanes * sizeof(uint)];
            for (var lane = 0; lane < Lanes; lane++)
            {
                state = state * 1664525u + 1013904223u;
                // Special values, every power of two, then numbers of every exponent and sign, and small ones around exp2's range.
                var input = run == 0 && lane < Values.Length ? Values[lane]
                    : run == 0 && lane is >= 256 and < 510 ? (uint)(lane - 255) << 23
                    : run == 0 && lane >= 512 ? BitConverter.SingleToUInt32Bits((lane - 511) * (lane - 511))
                    : run == 1 ? BitConverter.SingleToUInt32Bits((lane + 512) * (lane + 512))
                    : run % 2 == 0 ? state : BitConverter.SingleToUInt32Bits((int)state / 2147483648f * 160f);
                BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(lane * 4), input);
            }

            var expected = Execute(guarded, buffer);
            var actual = Execute(plain, buffer);
            for (var lane = 0; lane < Lanes; lane++)
            {
                var want = BinaryPrimitives.ReadUInt32LittleEndian(expected.AsSpan((3 * Lanes + lane) * 4));
                var got = BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan((3 * Lanes + lane) * 4));
                var distance = (want ^ got) >> 31 != 0 ? long.MaxValue : Math.Abs((long)(want & 0x7FFFFFFFu) - (got & 0x7FFFFFFFu));
                var exact = (BinaryPrimitives.ReadUInt32LittleEndian(buffer.AsSpan(lane * 4)) & 0x7FFFFFu) == 0 && ulps == 4 ||
                    run is 0 or 1 && (run == 1 || lane >= 512) && ulps == 2;
                Assert.True(
                    want == got || (ulps != Bits && IsNaN(want) && IsNaN(got)) || (distance <= ulps && !exact),
                    $"{assembly} input=0x{BinaryPrimitives.ReadUInt32LittleEndian(buffer.AsSpan(lane * 4)):X8}: guarded 0x{want:X8}, plain 0x{got:X8}");
            }
        }
    }

    // V_SIN_F32 and V_COS_F32 as sinpi and cospi of the fraction of a turn: at least as close to the sine as the guarded form is, for turns
    // of every size, exact at the quarter turns, and a NaN of an infinity.
    [Theory]
    [InlineData("v_sin_f32 v4, v1", 0x7E086B01u, "sinpi(2.0f * (", false)]
    [InlineData("v_cos_f32 v4, v1", 0x7E086D01u, "cospi(2.0f * (", true)]
    public void HalfTurnTrigIsAsExactAsTheReducedForm(string assembly, uint word, string call, bool cosine)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(Fixture([word]), localSizeX: Lanes);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var half, out var error, new Gen5MslCodegenOptions()), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var reduced, out error, new Gen5MslCodegenOptions { HalfTurnTrig = false }), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var guest, out error, new Gen5MslCodegenOptions { NativeFloatEdges = false }), error);
        Assert.Contains(call, half.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(call, reduced.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(call, guest.Source, StringComparison.Ordinal);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Numerical execution requires the exclusive Metal device gate.");
            return;
        }

        var state = 0x12345678u;
        var worst = 0.0;
        for (var run = 0; run < 16; run++)
        {
            var buffer = new byte[4 * Lanes * sizeof(uint)];
            for (var lane = 0; lane < Lanes; lane++)
            {
                state = state * 1664525u + 1013904223u;
                // Special values, every quarter turn around zero, then numbers of every exponent and turns of growing size.
                var input = run == 0 && lane < Values.Length ? Values[lane]
                    : run == 0 ? BitConverter.SingleToUInt32Bits((lane - 512) * 0.25f)
                    : run % 2 == 0 ? state : BitConverter.SingleToUInt32Bits((int)state / 2147483648f * (1 << run));
                BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(lane * 4), input);
            }

            var actual = Execute(half, buffer);
            for (var lane = 0; lane < Lanes; lane++)
            {
                var input = BinaryPrimitives.ReadSingleLittleEndian(buffer.AsSpan(lane * 4));
                var got = BinaryPrimitives.ReadSingleLittleEndian(actual.AsSpan((3 * Lanes + lane) * 4));
                if (!float.IsFinite(input))
                {
                    Assert.True(float.IsNaN(got), $"{assembly} input={input}: {got}");
                    continue;
                }

                var turns = input - Math.Round((double)input);
                var want = cosine ? Math.Cos(turns * 2 * Math.PI) : Math.Sin(turns * 2 * Math.PI);
                worst = Math.Max(worst, Math.Abs(want - got));
                Assert.True(Math.Abs(want - got) <= TrigError, $"{assembly} input={input}: {got}, not {want}");
                Assert.True(turns * 4 != Math.Round(turns * 4) || got == (float)Math.Round(want), $"{assembly} input={input}: {got}");
            }
        }

        output.WriteLine($"{assembly}: worst error {worst:G3}");
    }

    // 1.3e-7 over four million turns; the reduced form is up to 2.2e-7 off.
    private const double TrigError = 1.5e-7;

    // Two halves packed toward zero: a normal one is the guarded form's, a smaller one within its last step.
    [Fact]
    public void PackedHalvesDifferOnlyBelowTheNormals()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Numerical execution requires the exclusive Metal device gate.");
            return;
        }

        uint[] operation = [0x5E080501u]; // v_cvt_pkrtz_f16_f32 v4, v1, v2
        var request = Gen5ComputeFixtures.CreateComputeRequest(Fixture(operation), localSizeX: Lanes);
        // The forms without the half step, which has the guest's bits for every value (MslPackHalfTests).
        var plainOptions = new Gen5MslCodegenOptions { PackHalfStep = false };
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var plain, out var error, plainOptions), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var guarded, out error, plainOptions with { NativeFloatEdges = false }), error);
        Assert.Contains(") < INFINITY ? ", plain.Source.Split("kernel void")[1], StringComparison.Ordinal);
        Assert.DoesNotContain("isfinite(", plain.Source.Split("kernel void")[1], StringComparison.Ordinal);
        var state = 0x12345678u;
        for (var run = 0; run < 8; run++)
        {
            var buffer = new byte[4 * Lanes * sizeof(uint)];
            for (var lane = 0; lane < 2 * Lanes; lane++)
            {
                state = state * 1664525u + 1013904223u;
                // Special values, then numbers around the halves' range: exponents 2^-26 to 2^17.
                BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(lane * 4),
                    run == 0 && lane < Values.Length ? Values[lane] : run == 0 && lane == Values.Length ? 0x477FF000u
                        : (state & 0x807FFFFFu) | ((101 + ((state >> 23) % 44)) << 23));
            }

            var expected = Execute(guarded, buffer);
            var actual = Execute(plain, buffer);
            for (var half = 0; half < 2 * Lanes; half++)
            {
                var at = 3 * Lanes * 4 + (half * 2);
                var want = BinaryPrimitives.ReadUInt16LittleEndian(expected.AsSpan(at));
                var got = BinaryPrimitives.ReadUInt16LittleEndian(actual.AsSpan(at));
                Assert.True(
                    want == got || (Half.IsNaN(BitConverter.UInt16BitsToHalf(want)) && Half.IsNaN(BitConverter.UInt16BitsToHalf(got))) ||
                    ((want & 0x7C00) == 0 && Math.Abs(want - got) <= 1),
                    $"half {half}: guarded 0x{want:X4}, plain 0x{got:X4}");
            }
        }
    }

    // Without the flush of its operands a cube coordinate keeps every bit, and V_CUBESC/V_CUBETC may hand on a denormal in
    // place of the zero of its sign, which the arithmetic that reads it takes for that zero.
    [Theory]
    [InlineData("v_cubeid_f32", 0xD5440004u, true)]
    [InlineData("v_cubesc_f32", 0xD5450004u, false)]
    [InlineData("v_cubetc_f32", 0xD5460004u, false)]
    [InlineData("v_cubema_f32", 0xD5470004u, true)]
    public void CubeCoordinatesNeedNoFlush(string assembly, uint word, bool exact)
    {
        uint[] operation = [word, 0x040E0501u]; // v4, v1, v2, v3
        var request = Gen5ComputeFixtures.CreateComputeRequest(Fixture(operation), localSizeX: Lanes);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var plain, out var error, new Gen5MslCodegenOptions()), error);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var guarded, out error, new Gen5MslCodegenOptions { NativeFloatEdges = false }), error);
        static int Flushes(string source) => source.Split("kernel void")[1].Split("sharpemu_flush_f32_denorm(").Length - 1;
        Assert.Equal(3, Flushes(guarded.Source));
        Assert.Equal(0, Flushes(plain.Source));
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Numerical execution requires the exclusive Metal device gate.");
            return;
        }

        // Every triple of the special values: 32 runs of 1024.
        var denormals = 0;
        for (var run = 0; run < Values.Length; run++)
        {
            var buffer = new byte[4 * Lanes * sizeof(uint)];
            for (var lane = 0; lane < Lanes; lane++)
            {
                BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(lane * 4), Values[run]);
                BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan((Lanes + lane) * 4), Values[lane % Values.Length]);
                BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan((2 * Lanes + lane) * 4), Values[lane / Values.Length]);
            }

            var expected = Execute(guarded, buffer);
            var actual = Execute(plain, buffer);
            for (var lane = 0; lane < Lanes; lane++)
            {
                var want = BinaryPrimitives.ReadUInt32LittleEndian(expected.AsSpan((3 * Lanes + lane) * 4));
                var got = BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan((3 * Lanes + lane) * 4));
                if (!exact && (got & 0x7F800000u) == 0 && got != want)
                {
                    denormals++;
                    got &= 0x80000000u;
                }

                Assert.True(want == got || (IsNaN(want) && IsNaN(got)),
                    $"{assembly} of 0x{Values[run]:X8}, 0x{Values[lane % Values.Length]:X8}, 0x{Values[lane / Values.Length]:X8}: " +
                    $"guarded 0x{want:X8}, plain 0x{got:X8}");
            }
        }

        Assert.Equal(exact, denormals == 0);
    }

    // A position another program must reproduce keeps the guest's log2.
    [Fact]
    public void AVertexProgramKeepsTheGuestsLogarithm() =>
        Assert.DoesNotContain("fast::log2(", Gen5ComputeFixtures.CompileVertexOrThrow(options: new Gen5MslCodegenOptions()).Source, StringComparison.Ordinal);

    private static bool IsNaN(uint bits) => (bits & 0x7FFFFFFFu) > 0x7F800000u;

    public static readonly TheoryData<string, uint[]> Reciprocals = new()
    {
        { "v_rcp_f32 v4, v1", [0x7E085501u] },
        { "v_rsq_f32 v4, v1", [0x7E085D01u] },
        { "v_sqrt_f32 v4, v1", [0x7E086701u] },
    };

    // The fast forms (Gen5MslCodegenOptions.FastReciprocals) against the precise ones over
    // the special values and a spread of numbers of every exponent and sign: a special input
    // (zero, denormal, infinity, NaN, negative under a root) or a result that is not a normal
    // number must come out with the same bits, and a normal result within 1 ULP.
    [Theory]
    [MemberData(nameof(Reciprocals))]
    public void FastReciprocalsKeepTheSpecialResults(string assembly, uint[] operation)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Numerical execution requires the exclusive Metal device gate.");
            return;
        }

        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        foreach (var floatMode in new[] { ShaderCompileRequest.DefaultFloatMode, 0xF0u })
        {
            var request = Gen5ComputeFixtures.CreateComputeRequest(Fixture(operation), localSizeX: Lanes, floatMode: floatMode);
            Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var fast, out var error, new Gen5MslCodegenOptions(FastReciprocals: true) { NativeFloatEdges = false }), error);
            Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var precise, out error, new Gen5MslCodegenOptions(FastReciprocals: false) { NativeFloatEdges = false }), error);
            var squareRoot = assembly.StartsWith("v_sqrt", StringComparison.Ordinal);
            if (squareRoot)
                Assert.DoesNotContain("fast::sqrt(", fast.Source.Split("kernel void")[1], StringComparison.Ordinal);
            else
                Assert.Contains("fast::", fast.Source.Split("kernel void")[1], StringComparison.Ordinal);
            var worst = 0L;
            var state = 0x12345678u;
            for (var run = 0; run < 8; run++)
            {
                var inputs = new uint[Lanes];
                for (var lane = 0; lane < Lanes; lane++)
                {
                    state = state * 1664525u + 1013904223u;
                    inputs[lane] = run == 0 && lane < Values.Length ? Values[lane] : state;
                    // fast::sqrt gave 0x4EEFAD10 instead of 0x4EEFAD0E for this input.
                    if (run == 0 && lane == Values.Length)
                        inputs[lane] = 0x5E606496u;
                }

                var buffer = new byte[4 * Lanes * sizeof(uint)];
                for (var lane = 0; lane < Lanes; lane++)
                {
                    BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(lane * 4), inputs[lane]);
                }

                var expected = Execute(precise, buffer);
                var actual = Execute(fast, buffer);
                for (var lane = 0; lane < Lanes; lane++)
                {
                    var want = BinaryPrimitives.ReadUInt32LittleEndian(expected.AsSpan((3 * Lanes + lane) * 4));
                    var got = BinaryPrimitives.ReadUInt32LittleEndian(actual.AsSpan((3 * Lanes + lane) * 4));
                    var input = inputs[lane];
                    var exponent = want & 0x7F800000u;
                    var special = (input & 0x7F800000u) is 0 or 0x7F800000u || exponent is 0 or 0x7F800000u ||
                        (input & 0x80000000u) != 0 && !assembly.StartsWith("v_rcp", StringComparison.Ordinal);
                    var ulps = Math.Abs((long)(int)(want & 0x7FFFFFFFu) - (int)(got & 0x7FFFFFFFu));
                    Assert.True(
                        special || squareRoot ? want == got : (want & 0x80000000u) == (got & 0x80000000u) && ulps <= 1,
                        $"{assembly} float_mode=0x{floatMode:X2} input=0x{input:X8}: precise 0x{want:X8}, fast 0x{got:X8}");
                    if (!special)
                    {
                        worst = Math.Max(worst, ulps);
                    }
                }
            }

            output.WriteLine($"{assembly} float_mode=0x{floatMode:X2}: worst {worst} ulp from the precise form");
        }
    }

    private static byte[] Execute(Gen5MslShader shader, byte[] buffer)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, buffer,
            new byte[PushData.ByteSize], shader.ArgumentLayout!, Lanes, out var result, out error), error);
        return result;
    }
}
