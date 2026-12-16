// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Twin of upstream Gen5ShaderClockTests.AScalarCacheInvalidateDecodesWithoutOperandsAndCompiles: S_DCACHE_INV (SMEM 0x20)
/// invalidates the scalar data cache, has no operands and leaves the registers alone.
/// </summary>
public sealed class Gen5MslScalarCacheInvalidateTests(ITestOutputHelper output)
{
    private static readonly Gen5ComputeFixture Fixture = new(
        "scalar-cache-invalidate",
        [
            0xF4800000, 0xFA000000, // s_dcache_inv
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 0,
        StoreBackingBytes: 0);

    [Fact]
    public void AScalarCacheInvalidateDecodesWithoutOperandsAndCompiles()
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(Fixture);
        var invalidate = program.Instructions[0];
        Assert.Equal("SDcacheInv", invalidate.Opcode);
        Assert.Empty(invalidate.Destinations);
        Assert.Empty(invalidate.Sources);

        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Fixture);
        if (!MetalNative.IsAvailable)
        {
            Assert.False(
                OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot compile the shader without a Metal device.");
            output.WriteLine("No Metal device on this host; the runtime compile is skipped.");
            return;
        }

        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out _, out var error), $"{error}\n{shader.Source}");
    }

    // The registers around the invalidate are untouched: s_mov, s_dcache_inv, then v_mov from the scalar and a store.
    [Fact]
    public void AScalarCacheInvalidateLeavesTheRegistersAlone()
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(
                OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run the execution test without a Metal device.");
            return;
        }

        var fixture = new Gen5ComputeFixture(
            "scalar-cache-invalidate-run",
            [
                0xD7650000, 0x000100C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
                0xBE8003FF, 0x13572468, // s_mov_b32 s0, 0x13572468
                0xF4800000, 0xFA000000, // s_dcache_inv
                0x7E040200,             // v_mov_b32 v2, s0
                0x34080082,             // v_lshlrev_b32 v4, 2, v0
                0xE0701000, 0x80020204, // buffer_store_dword v2, v4, s[8:11], 0 offen
                0xBF810000,             // s_endpgm
            ],
            StoreScalarResourceBase: 8,
            StoreBackingBytes: 128);
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(fixture);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), $"{error}\n{shader.Source}");
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(
                library,
                shader.EntryPoint,
                new byte[fixture.StoreBackingBytes],
                new byte[Resources.PushData.ByteSize],
                shader.ArgumentLayout ?? throw new InvalidOperationException("no argument layout"),
                32,
                out var result,
                out error),
            error);
        for (var lane = 0; lane < 32; lane++)
        {
            Assert.Equal(0x13572468u, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(lane * 4)));
        }
    }
}
