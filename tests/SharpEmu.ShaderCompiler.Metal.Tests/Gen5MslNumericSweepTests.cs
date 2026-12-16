// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Metal.Tests.Conformance;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Device sweeps of the numeric lowerings upstream changed in 3b5896ee4 (V_SIN/V_COS turns, V_LOG/V_EXP
/// boundaries, V_FRACT_F16): each runs the real decoder and translator over edge inputs, checked
/// bit-exactly, and a seeded random sweep against a CPU model of upstream's lowering.
/// </summary>
public sealed class Gen5MslNumericSweepTests(ITestOutputHelper output)
{
    private const uint SinF32 = 0x35, CosF32 = 0x36, SinF16 = 0x60, CosF16 = 0x61;
    private const uint ExpF32 = 0x25, LogF32 = 0x27, FractF16 = 0x5F;

    private static float F(uint bits) => BitConverter.UInt32BitsToSingle(bits);
    private static uint Bits(float value) => BitConverter.SingleToUInt32Bits(value);

    /// <summary>Upstream's EmitTrigTurns on the host: turns = x - round(x), exact zeros at |turns| = 0.5
    /// (sine) and 0.25 (cosine), sin(+-0) keeps the zero, then sin/cos(turns * 2pi) in double.</summary>
    private static double TrigModel(double x, bool cosine, out bool exactZero)
    {
        var turns = Math.Abs(x) >= 8388608 ? 0 : x - Math.Round(x, MidpointRounding.AwayFromZero);
        exactZero = Math.Abs(turns) == (cosine ? 0.25 : 0.5) || (!cosine && turns == 0);
        return exactZero ? 0 : cosine ? Math.Cos(turns * 2 * Math.PI) : Math.Sin(turns * 2 * Math.PI);
    }

    // sin(0.5), sin(1), cos(0.25) and cos(0.75) are exact zeros on the guest; the old x - floor(x)
    // reduction left -8.7e-8, 6.1e-17 and -1.8e-7 there.
    [Theory]
    [InlineData(false, 0x3F000000u, 0x00000000u)] // sin(0.5)
    [InlineData(false, 0xBF000000u, 0x00000000u)] // sin(-0.5)
    [InlineData(false, 0x3F800000u, 0x00000000u)] // sin(1)
    [InlineData(false, 0xBF800000u, 0x00000000u)] // sin(-1)
    [InlineData(false, 0x00000000u, 0x00000000u)]
    [InlineData(false, 0x80000000u, 0x80000000u)] // sin(-0) = -0
    [InlineData(false, 0x80000001u, 0x80000000u)] // a denormal reads as a zero of its sign
    [InlineData(false, 0x3E800000u, 0x3F800000u)] // sin(0.25) = 1
    [InlineData(false, 0xBE800000u, 0xBF800000u)] // sin(-0.25) = -1
    [InlineData(false, 0x4AFFFFFFu, 0x00000000u)] // 2^23 - 0.5: turns -0.5
    [InlineData(false, 0x4B000000u, 0x00000000u)] // 2^23: no fraction
    [InlineData(false, 0x7F800000u, 0xFFC00000u)]
    [InlineData(false, 0xFF800000u, 0xFFC00000u)]
    [InlineData(true, 0x3E800000u, 0x00000000u)] // cos(0.25)
    [InlineData(true, 0xBE800000u, 0x00000000u)] // cos(-0.25)
    [InlineData(true, 0x3F400000u, 0x00000000u)] // cos(0.75)
    [InlineData(true, 0x3F000000u, 0xBF800000u)] // cos(0.5) = -1
    [InlineData(true, 0x00000000u, 0x3F800000u)]
    [InlineData(true, 0x80000000u, 0x3F800000u)]
    [InlineData(true, 0x4B000000u, 0x3F800000u)]
    [InlineData(true, 0x4AFFFFFEu, 0x3F800000u)] // 2^23 - 1
    [InlineData(true, 0x7F800000u, 0xFFC00000u)]
    public void SineAndCosineOfF32ReduceToTurnsWithExactZeros(bool cosine, uint input, uint expected)
    {
        var instruction = NumericSweep.Vop1(cosine ? CosF32 : SinF32);
        if (!NumericSweep.RequireDevice()) { NumericSweep.Source(instruction); return; }
        Assert.Equal(expected, NumericSweep.Run(instruction, [input])[0]);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SineAndCosineOfF32MatchTheTurnsModelOverASweep(bool cosine)
    {
        var random = new Random(cosine ? 31 : 17);
        var inputs = new List<uint>();
        for (var i = 0; i < 2048; i++) inputs.Add(Bits((float)(random.NextDouble() * 8 - 4)));
        for (var i = 0; i < 1024; i++) inputs.Add(Bits((float)(random.NextDouble() * 2e7 - 1e7)));
        for (var k = 1; k <= 64; k++) inputs.Add(Bits(k * 0.125f));
        for (var k = 1; k <= 64; k++) inputs.Add(Bits(-k * 0.25f));
        var instruction = NumericSweep.Vop1(cosine ? CosF32 : SinF32);
        if (!NumericSweep.RequireDevice()) { NumericSweep.Source(instruction); return; }
        var results = NumericSweep.Run(instruction, inputs);
        var worst = 0.0;
        for (var i = 0; i < inputs.Count; i++)
        {
            var expected = TrigModel(F(inputs[i]), cosine, out var exactZero);
            if (exactZero)
            {
                // Every swept input is nonzero, so its exact zero is +0.
                Assert.True(results[i] == 0, $"{(cosine ? "cos" : "sin")}(0x{inputs[i]:X8}) = 0x{results[i]:X8}, expected +0");
                continue;
            }

            var error = Math.Abs(F(results[i]) - expected);
            worst = Math.Max(worst, error);
            Assert.True(error <= 1.0 / (1 << 20), $"{(cosine ? "cos" : "sin")}(0x{inputs[i]:X8}) = 0x{results[i]:X8}, model {expected:R}");
        }

        output.WriteLine($"worst absolute error {worst:E3} over {inputs.Count} inputs");
    }

    // The F16 forms get the same reduction on the widened half: every half input, against the model
    // rounded to f16 (one f16 ulp of slack for the f32 sin/cos), with the exact zeros bit-exact.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SineAndCosineOfF16ReduceToTurnsOverEveryHalf(bool cosine)
    {
        var instruction = NumericSweep.Vop1(cosine ? CosF16 : SinF16);
        if (!NumericSweep.RequireDevice()) { NumericSweep.Source(instruction); return; }
        var inputs = Enumerable.Range(0, 0x10000).Select(static bits => (uint)bits).ToList();
        var results = NumericSweep.Run(instruction, inputs);
        for (var i = 0; i < inputs.Count; i++)
        {
            var half = BitConverter.UInt16BitsToHalf((ushort)inputs[i]);
            var result = (ushort)(results[i] & 0xFFFF);
            Assert.True((results[i] >> 16) == 0, $"0x{inputs[i]:X4}: the upper half changed (0x{results[i]:X8})");
            if (Half.IsNaN(half) || Half.IsInfinity(half))
            {
                Assert.True(Half.IsNaN(BitConverter.UInt16BitsToHalf(result)), $"0x{inputs[i]:X4} -> 0x{result:X4}, expected NaN");
                continue;
            }

            var expected = TrigModel((double)half, cosine, out var exactZero);
            if (exactZero)
            {
                var zero = !cosine && inputs[i] == 0x8000 ? (ushort)0x8000 : (ushort)0;
                Assert.True(result == zero, $"{(cosine ? "cos" : "sin")}(0x{inputs[i]:X4}) = 0x{result:X4}, expected 0x{zero:X4}");
                continue;
            }

            var rounded = (double)(Half)expected;
            var ulp = Math.Max(Math.Abs((double)Half.BitIncrement((Half)expected) - rounded), Math.Pow(2, -24));
            Assert.True(Math.Abs((double)BitConverter.UInt16BitsToHalf(result) - expected) <= ulp,
                $"{(cosine ? "cos" : "sin")}(0x{inputs[i]:X4}) = 0x{result:X4}, model {expected:R}");
        }
    }

    // V_LOG_F32: log2(2^k) = k exactly for every normal power of two, log2(+inf) = +inf, log2(+-0) and
    // of a denormal = -inf, a negative operand gives 0xFFC00000.
    [Fact]
    public void LogF32IsExactOnPowersOfTwoAndAtItsBoundaries()
    {
        var inputs = new List<uint>();
        var expected = new List<uint>();
        for (var k = -126; k <= 127; k++)
        {
            inputs.Add((uint)(k + 127) << 23);
            expected.Add(Bits(k));
        }

        (uint In, uint Out)[] edges =
        [
            (0x7F800000, 0x7F800000), (0, 0xFF800000), (0x80000000, 0xFF800000), (1, 0xFF800000),
            (0x807FFFFF, 0xFF800000), (0xBF800000, 0xFFC00000), (0xFF800000, 0xFFC00000), (0x3F800000, 0),
        ];
        foreach (var (input, output) in edges)
        {
            inputs.Add(input);
            expected.Add(output);
        }

        var instruction = NumericSweep.Vop1(LogF32);
        if (!NumericSweep.RequireDevice()) { NumericSweep.Source(instruction); return; }
        var results = NumericSweep.Run(instruction, inputs);
        for (var i = 0; i < inputs.Count; i++)
        {
            Assert.True(expected[i] == results[i], $"log2(0x{inputs[i]:X8}) = 0x{results[i]:X8}, expected 0x{expected[i]:X8}");
        }
    }

    /// <summary>Upstream's EmitLog2F32 on the host, fma by fma (sharpemu_log2_f32).</summary>
    private static uint Log2Model(uint bits)
    {
        if ((bits & 0x7F800000u) == 0) return 0xFF800000;
        if (float.IsNaN(F(bits)) || bits == 0x7F800000) return bits;
        if ((bits & 0x80000000u) != 0) return 0xFFC00000;
        var mantissa = F((bits & 0x7FFFFF) | 0x3F800000);
        var upper = mantissa >= 4f / 3;
        var reduced = upper ? mantissa * 0.5f : mantissa;
        var whole = (float)((int)(bits >> 23) - (upper ? 126 : 127));
        var x = reduced - 1f;
        ReadOnlySpan<float> coefficients = [-0.7213475704f, 0.4808958173f, -0.3606685400f,
            0.2887182832f, -0.2407077998f, 0.2016990036f, -0.1751666814f, 0.2032371908f, -0.1882154942f];
        var p = coefficients[^1];
        for (var i = coefficients.Length - 2; i >= 0; i--) p = MathF.FusedMultiplyAdd(p, x, coefficients[i]);
        var square = x * x;
        var low = x * 2.494222429e-8f;
        var correction = MathF.FusedMultiplyAdd(square, p, low);
        var fractional = MathF.FusedMultiplyAdd(x, 1.442695022f, correction);
        return Bits(whole + fractional);
    }

    // Bit for bit upstream's polynomial, and within 1 ulp of log2 (Metal's fast::log2 was 3 ulps at 0x3F800005).
    [Fact]
    public void LogF32MatchesUpstreamsPolynomialAndLog2WithinOneUlpOverASweep()
    {
        var random = new Random(5);
        var inputs = new List<uint>();
        for (var i = 0; i < 4096; i++) inputs.Add(0x00800000u + (uint)random.NextInt64(0x7F000000));
        for (var i = 1; i <= 4096; i++) inputs.Add(0x3F800000u + (uint)i);
        for (var i = 1; i <= 4096; i++) inputs.Add(0x3F800000u - (uint)i);
        var instruction = NumericSweep.Vop1(LogF32);
        if (!NumericSweep.RequireDevice()) { NumericSweep.Source(instruction); return; }
        var results = NumericSweep.Run(instruction, inputs);
        long worst = 0;
        for (var i = 0; i < inputs.Count; i++)
        {
            var exact = Math.Log2(F(inputs[i]));
            var ulps = UlpDistance(results[i], exact);
            worst = Math.Max(worst, ulps);
            Assert.True(Log2Model(inputs[i]) == results[i], $"log2(0x{inputs[i]:X8}) = 0x{results[i]:X8}, model 0x{Log2Model(inputs[i]):X8}");
            Assert.True(ulps <= 1, $"log2(0x{inputs[i]:X8}) = 0x{results[i]:X8}, exact {exact:R} ({ulps} ulps)");
        }

        output.WriteLine($"worst {worst} ulps over {inputs.Count} inputs");
    }

    // V_EXP_F32: a result below 2^-126 is a zero of its sign in every FLOAT_MODE (upstream's
    // EmitFlushF32DenormToSignedZero around the exp2); 2^-126 itself is kept.
    [Theory]
    [InlineData(0xC0u)]
    [InlineData(0xF0u)]
    public void ExpF32FlushesADenormalResult(uint floatMode)
    {
        var inputs = new List<uint>();
        var expected = new List<uint>();
        inputs.Add(Bits(-126f));
        expected.Add(0x00800000);
        for (var k = 127; k <= 160; k++)
        {
            inputs.Add(Bits(-k));
            expected.Add(0);
            inputs.Add(Bits(-k + 0.5f));
            expected.Add(0);
        }

        (uint In, uint Out)[] edges =
        [
            (0xFF800000, 0), (0x7F800000, 0x7F800000), (0, 0x3F800000), (0x80000000, 0x3F800000),
            (0x80000001, 0x3F800000), (0x43000000, 0x7F800000), (0x42FE0000, 0x7F000000), (0x3F800000, 0x40000000),
        ];
        foreach (var (input, output) in edges)
        {
            inputs.Add(input);
            expected.Add(output);
        }

        var instruction = NumericSweep.Vop1(ExpF32);
        if (!NumericSweep.RequireDevice()) { NumericSweep.Source(instruction); return; }
        var results = NumericSweep.Run(instruction, inputs, floatMode: floatMode);
        for (var i = 0; i < inputs.Count; i++)
        {
            Assert.True(expected[i] == results[i], $"exp2(0x{inputs[i]:X8}) = 0x{results[i]:X8}, expected 0x{expected[i]:X8}");
        }
    }

    [Fact]
    public void ExpF32MatchesExp2WithinOneUlpOverASweep()
    {
        var random = new Random(9);
        var inputs = new List<uint>();
        for (var i = 0; i < 4096; i++) inputs.Add(Bits((float)(random.NextDouble() * 252 - 126)));
        var instruction = NumericSweep.Vop1(ExpF32);
        if (!NumericSweep.RequireDevice()) { NumericSweep.Source(instruction); return; }
        var results = NumericSweep.Run(instruction, inputs);
        for (var i = 0; i < inputs.Count; i++)
        {
            var exact = Math.Pow(2, F(inputs[i]));
            var ulps = UlpDistance(results[i], exact);
            if (exact < Math.Pow(2, -126))
            {
                Assert.Equal(0u, results[i]);
                continue;
            }

            Assert.True(ulps <= 1, $"exp2(0x{inputs[i]:X8}) = 0x{results[i]:X8}, exact {exact:R} ({ulps} ulps)");
        }
    }

    // V_FRACT_F16: a fraction that rounds to 1.0 in f16 (a tiny negative operand) is clamped to
    // 2047/2048; an infinity is a NaN; every other half is S0 - floor(S0) rounded once.
    [Fact]
    public void FractF16NeverReachesOneOverEveryHalf()
    {
        var instruction = NumericSweep.Vop1(FractF16);
        if (!NumericSweep.RequireDevice()) { NumericSweep.Source(instruction); return; }
        var inputs = Enumerable.Range(0, 0x10000).Select(static bits => (uint)bits).ToList();
        var results = NumericSweep.Run(instruction, inputs);
        for (var i = 0; i < inputs.Count; i++)
        {
            var half = BitConverter.UInt16BitsToHalf((ushort)inputs[i]);
            var result = (ushort)(results[i] & 0xFFFF);
            if (Half.IsNaN(half) || Half.IsInfinity(half))
            {
                Assert.True(Half.IsNaN(BitConverter.UInt16BitsToHalf(result)), $"fract(0x{inputs[i]:X4}) = 0x{result:X4}, expected NaN");
                continue;
            }

            var x = (double)half;
            var rounded = (Half)(x - Math.Floor(x));
            var expected = rounded >= Half.One ? (ushort)0x3BFF : BitConverter.HalfToUInt16Bits(rounded);
            Assert.True(expected == result, $"fract(0x{inputs[i]:X4}) = 0x{result:X4}, expected 0x{expected:X4}");
        }

        Assert.Equal(0x3BFFu, results[0x8001] & 0xFFFF);
    }

    // Twin of upstream Gen5FloatContractionTests.FractionClampsBelowOneWithOneCompareWhereNanIsPreserved, f32 half: V_FRACT_F32
    // (VOP1 0x20) clamps a fraction that rounds to one (a tiny negative operand) to the largest value below one, 0x3F7FFFFF,
    // an infinity is a NaN, a NaN stays a NaN, and every other value is S0 - floor(S0) rounded once.
    [Fact]
    public void FractF32NeverReachesOneAndKeepsNan()
    {
        var instruction = NumericSweep.Vop1(0x20);
        if (!NumericSweep.RequireDevice()) { NumericSweep.Source(instruction); return; }
        var random = new Random(0x5F32);
        var inputs = new List<uint>
        {
            0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x3F800000, 0xBF800000, 0x3F000000,
            0xBF000000, 0x3FC00000, 0xBFC00000, 0x3F7FFFFF, 0xBF7FFFFF, 0x4B000000, 0xCB000000, 0x4AFFFFFF, 0xCAFFFFFF,
            0x7F7FFFFF, 0xFF7FFFFF, 0x33800000, 0xB3800000, 0xB3000000, 0xB4000000, 0xB2FFFFFF, 0xB8000000, 0x2F800000,
            0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001, 0xFFFFFFFF,
        };
        for (var i = 0; i < 20000; i++) inputs.Add((uint)random.NextInt64(0, 0x100000000L));
        // Tiny negatives, where S0 - floor(S0) rounds to one.
        for (var i = 0; i < 2000; i++) inputs.Add(0x80000000u | (uint)random.Next(0x2A000000, 0x34000000));
        var results = NumericSweep.Run(instruction, inputs);
        for (var i = 0; i < inputs.Count; i++)
        {
            var x = (double)F(inputs[i]);
            var result = results[i];
            if (double.IsNaN(x) || double.IsInfinity(x))
            {
                Assert.True(float.IsNaN(F(result)), $"fract(0x{inputs[i]:X8}) = 0x{result:X8}, expected NaN");
                continue;
            }

            // A denormal operand reads as a signed zero; the fraction of a zero is a positive zero.
            if (Math.Abs(x) < 1.1754943508222875e-38) x = 0;
            var fraction = x - Math.Floor(x);
            var rounded = (float)fraction;
            var expected = rounded >= 1f ? 0x3F7FFFFFu : Bits(rounded);
            Assert.True(expected == result, $"fract(0x{inputs[i]:X8}) = 0x{result:X8}, expected 0x{expected:X8}");
        }
    }

    /// <summary>Upstream's normalized encode: clamp, scale the exact value (exact in double: 24 x 16 bits),
    /// round to nearest even once; NaN gives 0.</summary>
    private static uint NormModel(uint bits, bool signed)
    {
        var x = (double)F(bits);
        if (double.IsNaN(x)) return 0;
        var scale = signed ? 32767.0 : 65535.0;
        var scaled = Math.Round(Math.Clamp(x, signed ? -1 : 0, 1) * scale, MidpointRounding.ToEven);
        return (uint)(int)scaled & 0xFFFF;
    }

    // V_CVT_PKNORM_I16_F32 / V_CVT_PKNORM_U16_F32 round the exact product once, ties to even, against Metal's
    // pack_float_to_[su]norm2x16: the floats nearest every code midpoint and their neighbours, and the specials.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PackNormRoundsTheExactProductOnceAtEveryMidpoint(bool signed)
    {
        var scale = signed ? 32767 : 65535;
        var a = new List<uint>();
        var b = new List<uint>();
        for (var k = signed ? -scale : 0; k < scale; k++)
        {
            var midpoint = Bits((float)((k + 0.5) / scale));
            a.Add(midpoint);
            b.Add(k % 2 == 0 ? midpoint + 1 : midpoint - 1);
        }

        uint[] specials = [0, 0x80000000, 1, 0x80000001, 0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000, 0x7F800000,
            0xFF800000, 0x7FC00000, 0xFFC00000, 0x3F800001, 0xBF800001, 0x37000080, 0x3F7FFFFF];
        foreach (var special in specials)
        {
            a.Add(special);
            b.Add(special ^ 0x80000000);
        }

        var instruction = NumericSweep.Vop3(signed ? 0x368u : 0x369u, sources: 2);
        if (!NumericSweep.RequireDevice()) { NumericSweep.Source(instruction); return; }
        var results = NumericSweep.Run(instruction, a, b);
        for (var i = 0; i < a.Count; i++)
        {
            var expected = NormModel(a[i], signed) | (NormModel(b[i], signed) << 16);
            Assert.True(expected == results[i], $"pknorm(0x{a[i]:X8}, 0x{b[i]:X8}) = 0x{results[i]:X8}, expected 0x{expected:X8}");
        }
    }

    // A typed buffer load decodes a UNORM/SNORM code once, correctly rounded (upstream SpirvNormalized.DecodeMagnitude):
    // every 8-bit (8_8_8_8, format 56/57) and 16-bit (16_16, format 23/24) code as the X component.
    [Theory]
    [InlineData(56u, 8, false)]
    [InlineData(57u, 8, true)]
    [InlineData(23u, 16, false)]
    [InlineData(24u, 16, true)]
    public void NormalizedDecodeIsCorrectlyRoundedForEveryCode(uint format, int bits, bool signed)
    {
        if (!NumericSweep.RequireDevice()) { NumericSweep.Source(NumericSweep.LoadFormatXy); return; }
        var codes = 1 << bits;
        var inputs = new List<uint>();
        for (var code = 0; code < codes; code++) inputs.Add((uint)code);
        var results = NumericSweep.Run(NumericSweep.LoadFormatXy, inputs, descriptorFormat: format);
        for (var i = 0; i < inputs.Count; i++)
        {
            var code = (uint)i;
            var expected = Decode(code, bits, signed);
            Assert.True(expected == results[i], $"format {format} code 0x{code:X}: 0x{results[i]:X8}, expected 0x{expected:X8}");
        }

        static uint Decode(uint code, int bits, bool signed)
        {
            if (!signed) return Bits((float)(code / (double)((1u << bits) - 1)));
            var value = (int)(code << (32 - bits)) >> (32 - bits);
            return Bits((float)Math.Max(value / (double)((1u << (bits - 1)) - 1), -1));
        }
    }

    // A typed buffer store encodes clamp(x) * (2^w - 1) rounded once on the exact product, ties to even (upstream
    // SpirvNormalized.Encode): the floats nearest every 16-bit UNORM/SNORM code midpoint, their neighbours, specials.
    [Theory]
    [InlineData(7u, false)]
    [InlineData(8u, true)]
    public void NormalizedEncodeRoundsTheExactProductOnce(uint format, bool signed)
    {
        if (!NumericSweep.RequireDevice()) { NumericSweep.Source(NumericSweep.StoreFormatX); return; }
        var scale = signed ? 32767 : 65535;
        var inputs = new List<uint>();
        for (var k = signed ? -scale : 0; k < scale; k++)
        {
            var midpoint = Bits((float)((k + 0.5) / scale));
            inputs.Add(midpoint);
            inputs.Add(k % 2 == 0 ? midpoint + 1 : midpoint - 1);
        }

        inputs.AddRange([0, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x3F000000, 0xBF000000]);
        var results = NumericSweep.Run(NumericSweep.StoreFormatX, inputs, descriptorFormat: format);
        for (var i = 0; i < inputs.Count; i++)
        {
            var expected = NormModel(inputs[i], signed);
            Assert.True(expected == results[i], $"format {format} store 0x{inputs[i]:X8}: 0x{results[i]:X8}, expected 0x{expected:X8}");
        }
    }

    private static long UlpDistance(uint result, double exact)
    {
        var rounded = (float)exact;
        var a = (long)(int)result;
        var b = (long)(int)Bits(rounded);
        a = a < 0 ? int.MinValue - a : a;
        b = b < 0 ? int.MinValue - b : b;
        return Math.Abs(a - b);
    }
}
