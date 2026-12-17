// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The 16-bit depth conversions at guest precision (upstream 3b5896ee4 and d06586e7f, TilerShaders): widening to float32 is
// code / 65535 rounded once (SpirvNormalized.DecodeMagnitude), narrowing float32 is clamp(x) * 65535 rounded once on the
// exact product, ties to even, NaN and negatives 0 (SpirvNormalized.Encode), narrowing 24-bit fixed point is
// round(v * 257 / 65793) in integers. Each case runs the real kernels on the device against a CPU model.
public sealed partial class MetalImageTransferTests
{
    private const uint ExactWidth = 256;

    [Fact]
    public void DepthWidenToFloat32IsCorrectlyRoundedForEveryCode()
    {
        if (!RequireDevice()) return;
        var codes = Enumerable.Range(0, 65536).Select(code => (uint)code).ToArray();
        var wide = RunDepthConversion(codes, MetalDepthConversion.Widen, float32: true);
        var errors = codes.Where(code => wide[code] != BitConverter.SingleToUInt32Bits((float)(code / 65535.0)))
            .Select(code => $"0x{code:X4}: 0x{wide[code]:X8}").ToList();
        Assert.True(errors.Count == 0, $"{errors.Count} codes off: {string.Join(", ", errors.Take(8))}");
    }

    [Fact]
    public void DepthNarrowFromFloat32RoundsTheExactProductOnce()
    {
        if (!RequireDevice()) return;
        var inputs = new List<uint>
        {
            0, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x3F000000,
            0x3F800001, 0x00000001, 0x80000001, 0x00800000, BitConverter.SingleToUInt32Bits(0.6525749564170837f),
        };
        for (var k = 0; k < 65535; k++)
        {
            // The float nearest each code midpoint and its neighbour toward the other side.
            var midpoint = BitConverter.SingleToUInt32Bits((float)((k + 0.5) / 65535));
            inputs.Add(midpoint);
            inputs.Add(k % 2 == 0 ? midpoint + 1 : midpoint - 1);
        }

        var random = new Random(7);
        for (var i = 0; i < 4096; i++) inputs.Add(BitConverter.SingleToUInt32Bits(random.NextSingle()));
        var narrow = RunDepthConversion([.. inputs], MetalDepthConversion.Narrow, float32: true);
        var errors = new List<string>();
        for (var i = 0; i < inputs.Count; i++)
        {
            var expected = EncodeUnorm16(inputs[i]);
            if (narrow[i] != expected) errors.Add($"0x{inputs[i]:X8}: {narrow[i]}, expected {expected}");
        }

        Assert.True(errors.Count == 0, $"{errors.Count} of {inputs.Count} off: {string.Join(", ", errors.Take(8))}");
    }

    [Fact]
    public void DepthNarrowFromFixed24IsRoundedInIntegers()
    {
        if (!RequireDevice()) return;
        var inputs = new List<uint> { 0, 1, 128, 129, 65921, 66177, 131714, 0xFFFFFF, 0xFFFFFFFF, 0xAB000000, 0x12FFFFFF };
        var random = new Random(11);
        for (var i = 0; i < 16384; i++) inputs.Add((uint)random.Next());
        for (uint whole = 0; whole < 256; whole++)
        {
            // Around every 65793-step: the codes whose rounding sits closest to a half.
            inputs.Add(whole * 65793 + 32768);
            inputs.Add(whole * 65793 + 32896);
        }

        var narrow = RunDepthConversion([.. inputs], MetalDepthConversion.Narrow, float32: false);
        var errors = new List<string>();
        for (var i = 0; i < inputs.Count; i++)
        {
            var v = (ulong)(inputs[i] & 0xFFFFFF);
            var expected = (uint)((v * 65535 * 2 + 16777215) / (16777215UL * 2));
            if (narrow[i] != expected) errors.Add($"0x{inputs[i]:X8}: {narrow[i]}, expected {expected}");
        }

        Assert.True(errors.Count == 0, $"{errors.Count} of {inputs.Count} off: {string.Join(", ", errors.Take(8))}");
    }

    // SpirvNormalized.Encode for 16-bit UNORM: NaN and x <= 0 give 0, x >= 1 gives 65535, otherwise the exact product
    // rounded to nearest, ties to even.
    private static uint EncodeUnorm16(uint bits)
    {
        var value = BitConverter.UInt32BitsToSingle(bits);
        if (float.IsNaN(value) || value <= 0) return 0;
        if (value >= 1) return 65535;
        var exponent = (int)((bits >> 23) & 0xFF);
        var mantissa = (ulong)(bits & 0x7FFFFF) | (exponent == 0 ? 0UL : 0x800000UL);
        var shift = 150 - Math.Max(exponent, 1);
        if (shift >= 63) return 0;
        var product = mantissa * 65535UL;
        var floor = product >> shift;
        var remainder = product & ((1UL << shift) - 1);
        var half = 1UL << (shift - 1);
        return (uint)(remainder > half || (remainder == half && (floor & 1) == 1) ? floor + 1 : floor);
    }

    // Runs one conversion over the inputs laid out ExactWidth per row: widen reads 16-bit codes, narrow 32-bit words.
    private uint[] RunDepthConversion(uint[] inputs, MetalDepthConversion direction, bool float32)
    {
        using var harness = new MetalTransferHarness(Device.Value);
        var height = (uint)((inputs.Length + ExactWidth - 1) / ExactWidth);
        var widen = direction == MetalDepthConversion.Widen;
        var sourceElement = widen ? 2u : 4u;
        var targetElement = widen ? 4u : 2u;
        var layout = new MetalDepthConversionLayout
        {
            Width = ExactWidth,
            Height = height,
            Layers = 1,
            SourceRowStride = ExactWidth * sourceElement,
            TargetRowStride = ExactWidth * targetElement,
            SourceSliceStride = ExactWidth * sourceElement * height,
            TargetSliceStride = ExactWidth * targetElement * height,
        };
        var source = new byte[layout.SourceSliceStride];
        for (var i = 0; i < inputs.Length; i++)
        {
            if (widen) BitConverter.TryWriteBytes(source.AsSpan(i * 2), (ushort)inputs[i]);
            else BitConverter.TryWriteBytes(source.AsSpan(i * 4), inputs[i]);
        }

        var sourceBuffer = harness.Buffer(source);
        var target = harness.Buffer(layout.TargetSliceStride);
        harness.Begin();
        var encoder = harness.Tiler.BeginCompute(harness);
        harness.Tiler.EncodeDepthConversion(encoder, new MetalBufferSpan(sourceBuffer, 0, layout.SourceSliceStride),
            new MetalBufferSpan(target, 0, layout.TargetSliceStride), direction, float32, layout);
        MetalTiler.EndEncoding(encoder);
        harness.Submit();
        var bytes = harness.Read(target, 0, layout.TargetSliceStride);
        return [.. Enumerable.Range(0, inputs.Length)
            .Select(i => widen ? BitConverter.ToUInt32(bytes, i * 4) : BitConverter.ToUInt16(bytes, i * 2))];
    }
}
