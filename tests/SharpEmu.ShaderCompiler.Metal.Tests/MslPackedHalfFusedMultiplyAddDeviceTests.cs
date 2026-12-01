// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The Metal port of upstream's PackedHalfFusedMultiplyAddDeviceTests (e8f959ec4f): V_PK_FMA_F16 (plain, with op_sel
/// and neg, with clamp), V_PK_FMAC_F16 and V_FMA_F16 over every ordered triple of an edge value set (signed zeros,
/// subnormals, the normal range's edges, Inf, NaN) and over random triples, each compared with a*b+c rounded once to
/// nearest even. The MSL translator uses Metal's half fma for these; this is what proves it rounds once.
/// </summary>
public sealed class MslPackedHalfFusedMultiplyAddDeviceTests(ITestOutputHelper output)
{
    private const uint Lanes = 1024;
    private const int RowBytes = 64;

    private static readonly ushort[] Halves =
    [
        0x0000, 0x8000, 0x0001, 0x8001, 0x0002, 0x03FF, 0x83FF, 0x0400, 0x8400, 0x0401,
        0x1400, 0x2E66, 0x3555, 0xB555, 0x3800, 0x3BFF, 0x3C00, 0xBC00, 0x3C01, 0x4000,
        0x4200, 0x4900, 0x5640, 0x5BFF, 0x6BFF, 0x77FF, 0x7800, 0x7BFE, 0x7BFF, 0xFBFF,
        0x7C00, 0xFC00, 0x7E00, 0x0C00, 0x8C01, 0x1001, 0x9002, 0x0200, 0x8200, 0x13FF,
    ];

    // Row r (thread r of a 1024-thread group) at r * 64: a, b, c as dwords, then the five results from byte 12.
    // v20 = (a, b), v21 = (b, c), v22 = (c, a) as (low, high) halves.
    private static readonly Gen5ComputeFixture Fixture = new(
        "packed-f16-fma",
        [
            0x340E0086,             // v_lshlrev_b32 v7, 6, v0
            0xE03C1000, 0x80020807, // buffer_load_dwordx3 v[8:10], v7, s[8:11], 0 offen
            0xBF8C3F70,             // s_waitcnt vmcnt(0)
            0x34281290,             // v_lshlrev_b32 v20, 16, v9
            0x38282908,             // v_or_b32 v20, v8, v20
            0x342A1490,             // v_lshlrev_b32 v21, 16, v10
            0x382A2B09,             // v_or_b32 v21, v9, v21
            0x342C1090,             // v_lshlrev_b32 v22, 16, v8
            0x382C2D0A,             // v_or_b32 v22, v10, v22
            0x7E160280, 0x7E180280, 0x7E1A0280, 0x7E1C0280, 0x7E1E0280, // v_mov_b32 v11..v15, 0
            0xCC0E400B, 0x1C5A2B14, // v_pk_fma_f16 v11, v20, v21, v22
            0xCC0E3A0C, 0xA45A2B14, // v_pk_fma_f16 v12, v20, v21, v22 op_sel:[1,1,1] op_sel_hi:[0,0,0] neg_lo:[1,0,1] neg_hi:[0,1,0]
            0xCC0EC00D, 0x1C5A2B14, // v_pk_fma_f16 v13, v20, v21, v22 clamp
            0x7E1C0316,             // v_mov_b32 v14, v22
            0x781C2B14,             // v_pk_fmac_f16 v14, v20, v21
            0xD74B000F, 0x042A1308, // v_fma_f16 v15, v8, v9, v10
            0xE078100C, 0x80020B07, // buffer_store_dwordx4 v[11:14], v7, s[8:11], 0 offen offset:12
            0xE070101C, 0x80020F07, // buffer_store_dword v15, v7, s[8:11], 0 offen offset:28
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: (int)Lanes * RowBytes);

    [Fact]
    public void FusedMultiplyAddsOfEdgeValuesRoundOnce() =>
        Check([.. from a in Halves from b in Halves from c in Halves select (a, b, c)]);

    // 2^16 triples of random halves (upstream runs 2^20 on Vulkan; one 1024-row dispatch each here).
    [Fact]
    public void FusedMultiplyAddsOfRandomValuesRoundOnce()
    {
        var random = new System.Random(0x5EED);
        Check([.. Enumerable.Range(0, 1 << 16).Select(_ =>
            ((ushort)random.Next(0x10000), (ushort)random.Next(0x10000), (ushort)random.Next(0x10000)))]);
    }

    private void Check((ushort A, ushort B, ushort C)[] triples)
    {
        if (SkipWithoutMetalDevice("the packed f16 fused multiply-add test")) return;

        // A raw buffer with a valid data format (an INVALID one is a null buffer, whose loads read zero).
        var userData = new uint[16];
        userData[Fixture.StoreScalarResourceBase] = 0x200000;
        userData[Fixture.StoreScalarResourceBase + 2] = (uint)Fixture.StoreBackingBytes;
        userData[Fixture.StoreScalarResourceBase + 3] = DescriptorConstants.IdentityDestinationSelect | (20u << 12) | (3u << 28);
        var request = Gen5ComputeFixtures.RequestOrThrow(Gen5ComputeFixtures.DecodeOrThrow(Fixture), ShaderStage.Compute, 32, Lanes,
            runtimeInputs: new ResourceRuntimeInputs { UserData = userData });
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var compileError), compileError);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), $"{error}\n{shader.Source}");
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_DUMP_MSL") == "1") output.WriteLine(shader.Source);
        var failures = new List<string>();
        var wrong = 0;
        for (var start = 0; start < triples.Length; start += (int)Lanes)
        {
            var count = Math.Min((int)Lanes, triples.Length - start);
            var rows = new byte[Fixture.StoreBackingBytes];
            for (var row = 0; row < count; row++)
            {
                var (a, b, c) = triples[start + row];
                BinaryPrimitives.WriteUInt32LittleEndian(rows.AsSpan(row * RowBytes), a);
                BinaryPrimitives.WriteUInt32LittleEndian(rows.AsSpan((row * RowBytes) + 4), b);
                BinaryPrimitives.WriteUInt32LittleEndian(rows.AsSpan((row * RowBytes) + 8), c);
            }

            Assert.True(
                MetalNative.TryExecuteWithArgumentBuffer(
                    library, shader.EntryPoint, rows, new byte[Resources.PushData.ByteSize],
                    shader.ArgumentLayout ?? throw new InvalidOperationException("no argument layout"),
                    Lanes, out var result, out error),
                error);
            for (var row = 0; row < count; row++)
            {
                var (a, b, c) = triples[start + row];
                var offset = (row * RowBytes) + 12;
                uint Word(int index) => BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(offset + (index * 4)));
                static ushort Neg(ushort value) => (ushort)(value ^ 0x8000);
                void Expect(string name, uint actual, ushort expected)
                {
                    if (Same(actual, expected)) return;
                    if (wrong++ < 12) failures.Add($"{name} ({a:X4}, {b:X4}, {c:X4}): 0x{actual:X4}, expected 0x{expected:X4}");
                }

                Expect("pk lo", Word(0) & 0xFFFF, Fma(a, b, c));
                Expect("pk hi", Word(0) >> 16, Fma(b, c, a));
                Expect("pk op_sel neg lo", Word(1) & 0xFFFF, Fma(Neg(b), c, Neg(a)));
                Expect("pk op_sel neg hi", Word(1) >> 16, Fma(a, Neg(b), c));
                Expect("pk clamp lo", Word(2) & 0xFFFF, Clamp(Fma(a, b, c)));
                Expect("pk clamp hi", Word(2) >> 16, Clamp(Fma(b, c, a)));
                Expect("pkfmac lo", Word(3) & 0xFFFF, Fma(a, b, c));
                Expect("pkfmac hi", Word(3) >> 16, Fma(b, c, a));
                Expect("fma", Word(4) & 0xFFFF, Fma(a, b, c));
            }
        }

        output.WriteLine($"{triples.Length} triples, {wrong} results differ");
        Assert.True(wrong == 0, $"{wrong} results differ:{Environment.NewLine}{string.Join(Environment.NewLine, failures)}");
    }

    private static bool Same(uint actual, ushort expected) =>
        IsNan(expected) ? IsNan((ushort)actual) : actual == expected;

    private static bool IsNan(ushort half) => (half & 0x7FFF) > 0x7C00;

    // The clamp modifier: NaN and every value up to zero (-0 included) become +0, values above one become one.
    private static ushort Clamp(ushort half) =>
        IsNan(half) || (half & 0x8000) != 0 ? (ushort)0 : half > 0x3C00 ? (ushort)0x3C00 : half;

    // a * b + c rounded once to nearest even.
    private static ushort Fma(ushort a, ushort b, ushort c)
    {
        const ushort nan = 0x7E00;
        bool Infinite(ushort half) => (half & 0x7FFF) == 0x7C00;
        bool Zero(ushort half) => (half & 0x7FFF) == 0;
        var productSign = (a ^ b) & 0x8000;
        if (IsNan(a) || IsNan(b) || IsNan(c)) return nan;
        if (Infinite(a) || Infinite(b))
        {
            if (Zero(a) || Zero(b)) return nan;
            if (Infinite(c) && (c & 0x8000) != productSign) return nan;
            return (ushort)(productSign | 0x7C00);
        }

        if (Infinite(c)) return c;
        var exact = Signed(a) * Signed(b) + (Signed(c) << 24);
        if (exact == 0)
        {
            // An exact zero is -0 only when both terms are -0 (round to nearest even).
            var productZero = Zero(a) || Zero(b);
            return (ushort)(productZero && Zero(c) && productSign != 0 && (c & 0x8000) != 0 ? 0x8000 : 0);
        }

        return Round(exact);
    }

    // A finite half as an integer in units of 2^-24.
    private static Int128 Signed(ushort half)
    {
        var exponent = (half >> 10) & 0x1F;
        var mantissa = half & 0x3FF;
        Int128 magnitude = exponent == 0 ? mantissa : (Int128)(mantissa | 0x400) << (exponent - 1);
        return (half & 0x8000) != 0 ? -magnitude : magnitude;
    }

    // Rounds a non-zero integer in units of 2^-48 to the nearest even f16.
    private static ushort Round(Int128 value)
    {
        var sign = value < 0 ? 0x8000 : 0;
        var magnitude = (UInt128)(value < 0 ? -value : value);
        var top = 127 - (int)UInt128.LeadingZeroCount(magnitude);
        var exponent = Math.Max(top - 48, -14);
        var shift = exponent + 38;
        var quotient = magnitude >> shift;
        var remainder = magnitude - (quotient << shift);
        var half = (UInt128)1 << (shift - 1);
        if (remainder > half || (remainder == half && (quotient & 1) != 0)) quotient++;
        if (quotient < 1024) return (ushort)(sign | (int)quotient);
        var biased = exponent + 15;
        if (quotient == 2048)
        {
            quotient = 1024;
            biased++;
        }

        return (ushort)(biased >= 31 ? sign | 0x7C00 : sign | (biased << 10) | ((int)quotient - 1024));
    }

    private bool SkipWithoutMetalDevice(string activity)
    {
        if (MetalNative.IsAvailable) return false;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            $"The required gate cannot run {activity} without a Metal device.");
        output.WriteLine($"No Metal device on this host; {activity} skipped.");
        return true;
    }
}
