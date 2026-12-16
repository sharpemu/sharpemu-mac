// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Integer IMAGE_ATOMIC_* on an 8_UINT image (upstream #1210, ImageAtomicLocks): Metal has no 8-bit texture atomic,
/// so the translator reads, changes and writes the byte under a lock word of the pair-lock table. Each case runs on
/// an R8Uint texture against a CPU model of the 8-bit operation, and many lanes of several threadgroups contend
/// for one texel to show no update is lost and no SIMD-group deadlocks on its own lock.
/// </summary>
public sealed class MetalByteImageAtomicTests(ITestOutputHelper output)
{
    private const uint Format8Uint = 5;
    private const nuint PixelFormatR8Uint = 13;
    private const uint Width = 4;

    [Theory]
    [InlineData("ImageAtomicSwap", 0x34u, 0x11u, 0u, 0x11u)]
    [InlineData("ImageAtomicAdd", 0xF0u, 0x21u, 0u, 0x11u)] // wraps at 8 bits
    [InlineData("ImageAtomicSub", 0x10u, 0x21u, 0u, 0xEFu)]
    [InlineData("ImageAtomicAnd", 0x3Cu, 0x0Fu, 0u, 0x0Cu)]
    [InlineData("ImageAtomicOr", 0x30u, 0x0Fu, 0u, 0x3Fu)]
    [InlineData("ImageAtomicXor", 0x3Cu, 0xFFu, 0u, 0xC3u)]
    [InlineData("ImageAtomicUmin", 0x80u, 0x11u, 0u, 0x11u)]
    [InlineData("ImageAtomicUmax", 0x80u, 0x11u, 0u, 0x80u)]
    // Signed bytes: 0x80 is -128, below 0x11.
    [InlineData("ImageAtomicSmin", 0x80u, 0x11u, 0u, 0x80u)]
    [InlineData("ImageAtomicSmax", 0x80u, 0x11u, 0u, 0x11u)]
    [InlineData("ImageAtomicSmax", 0x7Fu, 0xFFu, 0u, 0x7Fu)]
    // INC wraps to zero at the limit DATA names, DEC reloads it from zero or from above it.
    [InlineData("ImageAtomicInc", 5u, 9u, 0u, 6u)]
    [InlineData("ImageAtomicInc", 9u, 9u, 0u, 0u)]
    [InlineData("ImageAtomicDec", 5u, 9u, 0u, 4u)]
    [InlineData("ImageAtomicDec", 0u, 9u, 0u, 9u)]
    [InlineData("ImageAtomicDec", 11u, 9u, 0u, 9u)]
    // CMPSWAP takes the new value from VDATA and the comparator from VDATA+1, both as bytes.
    [InlineData("ImageAtomicCmpswap", 0x34u, 0x1AB, 0x134u, 0xABu)]
    [InlineData("ImageAtomicCmpswap", 0x34u, 0xAB, 0x35u, 0x34u)]
    public void AByteAtomicAppliesItsOperationAndReturnsThePreOperationTexel(
        string opcode, uint initial, uint data, uint comparator, uint expectedTexel)
    {
        var shader = Compile(opcode, [1, 0], [data, comparator], glc: true);
        if (!RequireDevice())
        {
            return;
        }

        byte[] seed = [0xA5, (byte)initial, 0xA5, 0xA5];
        var (result, texels) = Execute(shader, seed, 1, 1);
        Assert.Equal(initial, BinaryPrimitives.ReadUInt32LittleEndian(result));
        Assert.Equal<byte[]>([0xA5, (byte)expectedTexel, 0xA5, 0xA5], texels);
    }

    [Fact]
    public void AByteAtomicWithoutGlcLeavesVdataAloneAndAnOutOfRangeOneTouchesNothing()
    {
        var shader = Compile("ImageAtomicAdd", [1, 0], [7, 0], glc: false);
        var outside = Compile("ImageAtomicAdd", [64, 0], [7, 0], glc: true);
        if (!RequireDevice())
        {
            return;
        }

        var (result, texels) = Execute(shader, [1, 2, 3, 4], 1, 1);
        Assert.Equal(7u, BinaryPrimitives.ReadUInt32LittleEndian(result));
        Assert.Equal<byte[]>([1, 9, 3, 4], texels);
        (_, texels) = Execute(outside, [1, 2, 3, 4], 1, 1);
        Assert.Equal<byte[]>([1, 2, 3, 4], texels);
    }

    /// <summary>Every lane of seven 64-lane threadgroups adds one to the same byte: the lock serializes them, so the
    /// texel ends 3 + 448 modulo 256 (not a multiple of 256, so a dropped batch shows) and its neighbours are untouched.
    /// INC with a limit of 255 and SUB of 0xFF count the same way.</summary>
    [Theory]
    [InlineData("ImageAtomicAdd", 1u)]
    [InlineData("ImageAtomicInc", 255u)]
    [InlineData("ImageAtomicSub", 0xFFu)]
    public void ContendingLanesOfSeveralThreadgroupsLoseNoUpdate(string opcode, uint data)
    {
        var shader = Compile(opcode, [2, 0], [data, 0], glc: true);
        if (!RequireDevice())
        {
            return;
        }

        const uint lanes = 64, groups = 7;
        var (_, texels) = Execute(shader, [9, 9, 3, 9], lanes, groups);
        output.WriteLine($"{opcode}: texel {texels[2]} after {lanes * groups} updates");
        Assert.Equal<byte[]>([9, 9, (byte)((3 + lanes * groups) & 255), 9], texels);
    }

    [Fact]
    public void AByteAtomicLocksAPairLockSlotAndBindsNoLockBuffer()
    {
        var shader = Compile("ImageAtomicAdd", [1, 0], [1, 0], glc: true, inspect: request =>
        {
            Assert.NotNull(request.Bindings.Find(DescriptorBindingKind.ImageAtomicLocks));
            var image = Assert.Single(request.Resources.Info.Images);
            Assert.Equal(GuestImageFormat.Format8Uint, image.ConversionFormat);
            Assert.False(image.Atomic);
        });
        Assert.Contains("sharpemu_pair_try_lock(", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("atomic_fetch_add(", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(shader.ArgumentLayout!.Fields, field => field.Kind == DescriptorBindingKind.ImageAtomicLocks);
        Assert.Contains(shader.ArgumentLayout.Fields, field => field.FieldKind == MslArgumentFieldKind.PairLocks);
    }

    private static Gen5MslShader Compile(string opcode, uint[] address, uint[] data, bool glc,
        Action<ShaderCompileRequest>? inspect = null)
    {
        Assert.True(Gen5ImageFixtures.TryCompile(opcode, Gen5ImageFixtures.ImageType2D, out var shader, out var error,
            dmask: 1, unifiedFormat: Format8Uint, addressValues: address, storeResults: true, storeValues: data, glc: glc,
            inspect: inspect is null ? null : (request, _) => inspect(request)), error);
        Assert.Contains("access::read_write", shader!.Source, StringComparison.Ordinal);
        return shader;
    }

    private static (byte[] Result, byte[] Texels) Execute(Gen5MslShader shader, byte[] seed, uint lanes, uint groups)
    {
        var texture = MetalNative.CreateRawTexture(PixelFormatR8Uint, Width, 1, 1, seed);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), $"{error}\n{shader.Source}");
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
            new byte[PushData.ByteSize], shader.ArgumentLayout!, lanes, out var result, out var stepCaps, out error,
            texture, threadgroupCount: groups), error);
        Assert.Equal(0u, stepCaps);
        return (result, MetalNative.ReadRawTexture(texture, Width, 1, 1));
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Image atomic execution requires the exclusive Metal device gate.");
            return false;
        }

        Assert.True(MetalNative.IsAvailable, "The required gate needs a Metal device.");
        return true;
    }
}
