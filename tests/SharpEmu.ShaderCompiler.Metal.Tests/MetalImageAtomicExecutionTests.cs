// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Every IMAGE_ATOMIC_* form run on the device against an R32Uint texture
/// created for shader atomics. Each case seeds one texel, runs the atomic with
/// GLC set so the pre-operation value comes back in VDATA, and checks both the
/// returned value and the texel the atomic left behind.
/// </summary>
public sealed class MetalImageAtomicExecutionTests(ITestOutputHelper output)
{
    // dfmt 4 / nfmt 4: a single-channel 32-bit uint image, the only class that
    // reaches an atomic binding.
    private const uint AtomicUintFormat = 20u;
    private const uint Width = 4;
    private const uint Height = 1;

    // The seeded texel and the operands the fixture puts in VDATA and VDATA+1.
    private const uint Initial = 0x00001234;
    private const uint Operand = 0x00000011;
    private const uint Replacement = 0x0000ABCD;

    [Theory]
    [InlineData("ImageAtomicSwap", Initial, Operand, Replacement, Initial, Operand)]
    [InlineData("ImageAtomicAdd", Initial, Operand, Replacement, Initial, 0x00001245u)]
    [InlineData("ImageAtomicSub", Initial, Operand, Replacement, Initial, 0x00001223u)]
    [InlineData("ImageAtomicUmin", Initial, Operand, Replacement, Initial, Operand)]
    [InlineData("ImageAtomicUmax", Initial, Operand, Replacement, Initial, Initial)]
    [InlineData("ImageAtomicAnd", Initial, Operand, Replacement, Initial, 0x00000010u)]
    [InlineData("ImageAtomicOr", Initial, Operand, Replacement, Initial, 0x00001235u)]
    [InlineData("ImageAtomicXor", Initial, Operand, Replacement, Initial, 0x00001225u)]
    // The signed minimum and maximum have to beat Metal's unsigned members: the
    // seeded texel reads as a large negative int, so signed and unsigned differ.
    [InlineData("ImageAtomicSmin", 0x80000000u, Operand, Replacement, 0x80000000u, 0x80000000u)]
    [InlineData("ImageAtomicUmin", 0x80000000u, Operand, Replacement, 0x80000000u, Operand)]
    [InlineData("ImageAtomicSmax", 0x80000000u, Operand, Replacement, 0x80000000u, Operand)]
    [InlineData("ImageAtomicUmax", 0x80000000u, Operand, Replacement, 0x80000000u, 0x80000000u)]
    // INC wraps to zero at the limit DATA names, DEC reloads it from zero.
    [InlineData("ImageAtomicInc", 5u, 9u, Replacement, 5u, 6u)]
    [InlineData("ImageAtomicInc", 9u, 9u, Replacement, 9u, 0u)]
    [InlineData("ImageAtomicInc", 11u, 9u, Replacement, 11u, 0u)]
    [InlineData("ImageAtomicDec", 5u, 9u, Replacement, 5u, 4u)]
    [InlineData("ImageAtomicDec", 0u, 9u, Replacement, 0u, 9u)]
    [InlineData("ImageAtomicDec", 11u, 9u, Replacement, 11u, 9u)]
    // CMPSWAP takes the new value from VDATA and the comparator from VDATA+1.
    [InlineData("ImageAtomicCmpswap", Initial, Replacement, Initial, Initial, Replacement)]
    [InlineData("ImageAtomicCmpswap", Initial, Replacement, Operand, Initial, Initial)]
    // The float forms compare the texel's bit pattern as a float: 2.0 in memory
    // against 1.0 and 4.0 operands.
    [InlineData("ImageAtomicFmin", 0x40000000u, 0x3F800000u, 0u, 0x40000000u, 0x3F800000u)]
    [InlineData("ImageAtomicFmin", 0x40000000u, 0x40800000u, 0u, 0x40000000u, 0x40000000u)]
    [InlineData("ImageAtomicFmax", 0x40000000u, 0x40800000u, 0u, 0x40000000u, 0x40800000u)]
    [InlineData("ImageAtomicFmax", 0x40000000u, 0x3F800000u, 0u, 0x40000000u, 0x40000000u)]
    [InlineData("ImageAtomicFcmpswap", 0x40000000u, 0x3F800000u, 0x40000000u, 0x40000000u, 0x3F800000u)]
    [InlineData("ImageAtomicFcmpswap", 0x40000000u, 0x3F800000u, 0x40800000u, 0x40000000u, 0x40000000u)]
    public void AtomicAppliesItsOperationAndReturnsThePreOperationTexel(
        string opcode, uint initial, uint data, uint comparator, uint expectedReturn, uint expectedTexel)
    {
        // Address (1, 0): the second texel, so an atomic that wrote the wrong
        // texel would show up as an untouched target and a changed neighbour.
        Assert.True(
            Gen5ImageFixtures.TryCompile(
                opcode,
                Gen5ImageFixtures.ImageType2D,
                out var shader,
                out var error,
                dmask: 1,
                unifiedFormat: AtomicUintFormat,
                addressValues: [1, 0],
                storeResults: true,
                storeValues: [data, comparator],
                glc: true),
            error);
        Assert.Contains("access::read_write", shader!.Source, StringComparison.Ordinal);
        if (!RequireDevice())
        {
            return;
        }

        uint[] seed = [0xFEEDFACE, initial, 0xFEEDFACE, 0xFEEDFACE];
        var texture = MetalNative.CreateAtomicUintTexture(Width, Height, seed);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out error), $"{error}\n{shader.Source}");
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
                new byte[PushData.ByteSize], shader.ArgumentLayout!, 1, out var result, out error, texture),
            error);

        Assert.Equal(expectedReturn, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(0)));
        uint[] expected = [0xFEEDFACE, expectedTexel, 0xFEEDFACE, 0xFEEDFACE];
        Assert.Equal(expected, MetalNative.ReadAtomicUintTexture(texture, Width, Height));
    }

    // A 64-bit image atomic (DMASK 0x3) on a 32_32_UINT image works on whole texels,
    // VDATA holding the low dword and VDATA+1 the high one: a visibility buffer keeps
    // depth in the high half, so the maximum must compare the halves together.
    [Theory]
    [InlineData("ImageAtomicUmax", 0x00000005_00001234UL, 0x00000006_00000001UL, 0x00000006_00000001UL)]
    [InlineData("ImageAtomicUmax", 0x00000005_00001234UL, 0x00000004_FFFFFFFFUL, 0x00000005_00001234UL)]
    [InlineData("ImageAtomicUmax", 0x00000005_00001234UL, 0x00000005_00001235UL, 0x00000005_00001235UL)]
    [InlineData("ImageAtomicUmin", 0x00000005_00001234UL, 0x00000004_FFFFFFFFUL, 0x00000004_FFFFFFFFUL)]
    [InlineData("ImageAtomicUmin", 0x00000005_00001234UL, 0x00000006_00000001UL, 0x00000005_00001234UL)]
    public void A64BitAtomicComparesWholeTexels(string opcode, ulong initial, ulong data, ulong expectedTexel)
    {
        Assert.True(
            Gen5ImageFixtures.TryCompile(
                opcode,
                Gen5ImageFixtures.ImageType2D,
                out var shader,
                out var error,
                dmask: 3,
                unifiedFormat: 62u,
                addressValues: [1, 0],
                storeResults: true,
                storeValues: [(uint)data, (uint)(data >> 32)],
                glc: false),
            error);
        Assert.Contains("texture2d<ulong, access::read_write>", shader!.Source, StringComparison.Ordinal);
        if (!RequireDevice())
        {
            return;
        }

        const ulong Untouched = 0xFEEDFACE_DEADBEEF;
        ulong[] seed = [Untouched, initial, Untouched, Untouched];
        var texture = MetalNative.CreateAtomicUlongTexture(Width, Height, seed);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out error), $"{error}\n{shader.Source}");
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
                new byte[PushData.ByteSize], shader.ArgumentLayout!, 1, out _, out error, texture),
            error);

        ulong[] expected = [Untouched, expectedTexel, Untouched, Untouched];
        Assert.Equal(expected, MetalNative.ReadAtomicUlongTexture(texture, Width, Height));
    }

    // Twin of upstream Gen5ImageAtomic64Tests.AStoreToA64BitAtomicTexelWritesItsR64Image (8b5ac76eb EmitWideImageStore): a
    // store to the 32_32 texel a 64-bit atomic uses goes through the same ulong (R64) texture, its enabled data dwords the
    // low and high halves and a half without one written as zero. The maximum keeps the larger seed, so the texel the
    // store leaves is its own.
    [Theory]
    [InlineData(ShaderStage.Compute, 3u, 0x00000004_00000002UL)]
    [InlineData(ShaderStage.Pixel, 3u, 0x00000004_00000002UL)]
    [InlineData(ShaderStage.Compute, 1u, 0x00000000_00000002UL)]
    public void AStoreToA64BitAtomicTexelWritesItsUlongTexture(ShaderStage stage, uint storeDmask, ulong expectedTexel)
    {
        Assert.True(
            Gen5ImageFixtures.TryCompile(
                "ImageAtomicUmax",
                Gen5ImageFixtures.ImageType2D,
                out var shader,
                out var error,
                dmask: 3,
                unifiedFormat: 62u,
                stage: stage,
                addressValues: [1, 0],
                storeValues: [2u, 4u],
                followingOpcode: "ImageStore",
                glc: false,
                storeDmask: storeDmask),
            error);
        Assert.Contains("texture2d<ulong, access::read_write>", shader!.Source, StringComparison.Ordinal);
        if (stage != ShaderStage.Compute || !RequireDevice())
        {
            return;
        }

        const ulong Untouched = 0xFEEDFACE_DEADBEEF;
        ulong[] seed = [Untouched, 0x00000005_00000000UL, Untouched, Untouched];
        var texture = MetalNative.CreateAtomicUlongTexture(Width, Height, seed);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out error), $"{error}\n{shader.Source}");
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
                new byte[PushData.ByteSize], shader.ArgumentLayout!, 1, out _, out error, texture),
            error);

        ulong[] expected = [Untouched, expectedTexel, Untouched, Untouched];
        Assert.Equal(expected, MetalNative.ReadAtomicUlongTexture(texture, Width, Height));
    }

    // A load of the texel a 64-bit atomic uses is a sampled access in the shared resource model
    // (MemoryAccessInfo.ImageClass), so it reads its own uint view of the image and never the ulong texture, which takes
    // only the atomics and whole-texel stores (anything else on it is refused, as upstream's EmitWideImageStore guard does).
    [Fact]
    public void ALoadOfA64BitAtomicTexelReadsItsOwnUintView()
    {
        Assert.True(
            Gen5ImageFixtures.TryCompile(
                "ImageAtomicUmax",
                Gen5ImageFixtures.ImageType2D,
                out var shader,
                out var error,
                dmask: 3,
                unifiedFormat: 62u,
                addressValues: [1, 0],
                storeValues: [2u, 4u],
                followingOpcode: "ImageLoad",
                glc: false),
            error);
        Assert.Contains("texture2d<ulong, access::read_write>", shader!.Source, StringComparison.Ordinal);
        Assert.Contains("texture2d<uint>", shader.Source, StringComparison.Ordinal);
    }

    // Upstream 8c32abf9dd binds a 32_SINT atomic image (and, as before, a 32_FLOAT one) as uint: the image cache keeps
    // the guest's own texture (R32Sint, created with the atomic usage; R32Float, which Metal refuses that usage for) and
    // binds the R32Uint view the request builder asks for. Each atomic runs through that view on the device and leaves
    // the bits the guest operation gives.
    [Theory]
    [InlineData(21u, 54u, "ImageAtomicSmin", 0xFFFFFFF0u, 5u, 0u, 0xFFFFFFF0u)]
    [InlineData(21u, 54u, "ImageAtomicSmax", 0xFFFFFFF0u, 5u, 0u, 5u)]
    [InlineData(21u, 54u, "ImageAtomicAdd", 0xFFFFFFF0u, 0x20u, 0u, 0x10u)]
    [InlineData(21u, 54u, "ImageAtomicSwap", 0xFFFFFFF0u, Replacement, 0u, Replacement)]
    [InlineData(21u, 54u, "ImageAtomicCmpswap", 0xFFFFFFF0u, Replacement, 0xFFFFFFF0u, Replacement)]
    [InlineData(21u, 54u, "ImageAtomicCmpswap", 0xFFFFFFF0u, Replacement, 0u, 0xFFFFFFF0u)]
    [InlineData(22u, 55u, "ImageAtomicFmin", 0x40000000u, 0xBF800000u, 0u, 0xBF800000u)]
    [InlineData(22u, 55u, "ImageAtomicFmax", 0x40000000u, 0x40800000u, 0u, 0x40800000u)]
    [InlineData(22u, 55u, "ImageAtomicSwap", 0x40000000u, 0x3F800000u, 0u, 0x3F800000u)]
    [InlineData(22u, 55u, "ImageAtomicFcmpswap", 0x40000000u, 0x3F800000u, 0x40000000u, 0x3F800000u)]
    [InlineData(22u, 55u, "ImageAtomicUmax", 0x40000000u, 0x7F000000u, 0u, 0x7F000000u)]
    public void AnAtomicOnASignedOrFloatImageRunsThroughItsUintView(
        uint unifiedFormat, uint pixelFormat, string opcode, uint initial, uint data, uint comparator, uint expectedTexel)
    {
        Assert.True(
            Gen5ImageFixtures.TryCompile(
                opcode,
                Gen5ImageFixtures.ImageType2D,
                out var shader,
                out var error,
                dmask: 1,
                unifiedFormat: unifiedFormat,
                addressValues: [1, 0],
                storeResults: true,
                storeValues: [data, comparator],
                glc: true),
            error);
        Assert.Contains("texture2d<uint, access::read_write>", shader!.Source, StringComparison.Ordinal);
        if (!RequireDevice())
        {
            return;
        }

        uint[] seed = [0xFEEDFACE, initial, 0xFEEDFACE, 0xFEEDFACE];
        var bytes = new byte[Width * 4];
        for (var index = 0; index < seed.Length; index++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(index * 4), seed[index]);
        }

        // As MetalImageTransfer.UsageOf creates them: the atomic usage only for R32Sint.
        var texture = MetalNative.CreateTexture(pixelFormat, Width, Height, 4, bytes,
            pixelFormat == 54 ? MetalNative.CacheAtomicUsage : MetalNative.CacheUsage);
        var view = MetalNative.NewView(texture, 53);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out error), $"{error}\n{shader.Source}");
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
                new byte[PushData.ByteSize], shader.ArgumentLayout!, 1, out var result, out error, view),
            error);

        Assert.Equal(initial, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(0)));
        var after = MetalNative.ReadRawTexture(texture, Width, Height, 4);
        uint[] expected = [0xFEEDFACE, expectedTexel, 0xFEEDFACE, 0xFEEDFACE];
        Assert.Equal(expected, Enumerable.Range(0, 4).Select(index => BinaryPrimitives.ReadUInt32LittleEndian(after.AsSpan(index * 4))).ToArray());
    }

    // 64-bit atomics on 32_32_SINT and 32_32_FLOAT images (upstream 8c32abf9dd): their RG32Sint and RG32Float textures
    // through the RG32Uint view, which MSL types ulong, compare whole texels.
    [Theory]
    [InlineData(63u, 104u, "ImageAtomicUmax", 0x00000005_00001234UL, 0x00000006_00000001UL, 0x00000006_00000001UL)]
    [InlineData(63u, 104u, "ImageAtomicUmin", 0x00000005_00001234UL, 0x00000004_FFFFFFFFUL, 0x00000004_FFFFFFFFUL)]
    [InlineData(64u, 105u, "ImageAtomicUmax", 0x00000005_00001234UL, 0x00000005_00001235UL, 0x00000005_00001235UL)]
    [InlineData(64u, 105u, "ImageAtomicUmin", 0x00000005_00001234UL, 0x00000006_00000001UL, 0x00000005_00001234UL)]
    public void A64BitAtomicOnASignedOrFloatPairImageRunsThroughItsUintView(
        uint unifiedFormat, uint pixelFormat, string opcode, ulong initial, ulong data, ulong expectedTexel)
    {
        Assert.True(
            Gen5ImageFixtures.TryCompile(
                opcode,
                Gen5ImageFixtures.ImageType2D,
                out var shader,
                out var error,
                dmask: 3,
                unifiedFormat: unifiedFormat,
                addressValues: [1, 0],
                storeResults: true,
                storeValues: [(uint)data, (uint)(data >> 32)],
                glc: false),
            error);
        Assert.Contains("texture2d<ulong, access::read_write>", shader!.Source, StringComparison.Ordinal);
        if (!RequireDevice())
        {
            return;
        }

        const ulong Untouched = 0xFEEDFACE_DEADBEEF;
        ulong[] seed = [Untouched, initial, Untouched, Untouched];
        var bytes = new byte[Width * 8];
        for (var index = 0; index < seed.Length; index++)
        {
            BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(index * 8), seed[index]);
        }

        var texture = MetalNative.CreateTexture(pixelFormat, Width, Height, 8, bytes, MetalNative.CacheUsage);
        var view = MetalNative.NewView(texture, 103);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out error), $"{error}\n{shader.Source}");
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
                new byte[PushData.ByteSize], shader.ArgumentLayout!, 1, out _, out error, view),
            error);

        var after = MetalNative.ReadRawTexture(texture, Width, Height, 8);
        ulong[] expected = [Untouched, expectedTexel, Untouched, Untouched];
        Assert.Equal(expected, Enumerable.Range(0, 4).Select(index => BinaryPrimitives.ReadUInt64LittleEndian(after.AsSpan(index * 8))).ToArray());
    }

    [Theory]
    [InlineData("ImageAtomicAdd", false)]
    [InlineData("ImageAtomicUmax", true)]
    public void A64BitAtomicMetalCannotRunIsRefused(string opcode, bool glc)
    {
        Assert.False(
            Gen5ImageFixtures.TryCompile(
                opcode,
                Gen5ImageFixtures.ImageType2D,
                out _,
                out var error,
                dmask: 3,
                unifiedFormat: 62u,
                addressValues: [1, 0],
                storeResults: true,
                storeValues: [1, 0],
                glc: glc));
        Assert.Contains("64-bit", error, StringComparison.Ordinal);
    }

    [Fact]
    public void AnAtomicWithoutGlcLeavesVdataAlone()
    {
        // Without GLC the pre-operation value is not returned, so VDATA still
        // holds the operand the program put there.
        Assert.True(
            Gen5ImageFixtures.TryCompile(
                "ImageAtomicAdd",
                Gen5ImageFixtures.ImageType2D,
                out var shader,
                out var error,
                dmask: 1,
                unifiedFormat: AtomicUintFormat,
                addressValues: [1, 0],
                storeResults: true,
                storeValues: [Operand, 0],
                glc: false),
            error);
        if (!RequireDevice())
        {
            return;
        }

        uint[] seed = [0xFEEDFACE, Initial, 0xFEEDFACE, 0xFEEDFACE];
        var texture = MetalNative.CreateAtomicUintTexture(Width, Height, seed);
        Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out var library, out error), error);
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
                new byte[PushData.ByteSize], shader.ArgumentLayout!, 1, out var result, out error, texture),
            error);

        Assert.Equal(Operand, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(0)));
        uint[] expected = [0xFEEDFACE, 0x00001245, 0xFEEDFACE, 0xFEEDFACE];
        Assert.Equal(expected, MetalNative.ReadAtomicUintTexture(texture, Width, Height));
    }

    [Fact]
    public void AnOutOfRangeAtomicTouchesNoTexel()
    {
        // Metal leaves an atomic on an out-of-range texel undefined, so the
        // emitted bounds check has to drop it.
        Assert.True(
            Gen5ImageFixtures.TryCompile(
                "ImageAtomicAdd",
                Gen5ImageFixtures.ImageType2D,
                out var shader,
                out var error,
                dmask: 1,
                unifiedFormat: AtomicUintFormat,
                addressValues: [64, 0],
                storeResults: true,
                storeValues: [Operand, 0],
                glc: true),
            error);
        if (!RequireDevice())
        {
            return;
        }

        uint[] seed = [0xFEEDFACE, Initial, 0xFEEDFACE, 0xFEEDFACE];
        var texture = MetalNative.CreateAtomicUintTexture(Width, Height, seed);
        Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out var library, out error), error);
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16],
                new byte[PushData.ByteSize], shader.ArgumentLayout!, 1, out _, out error, texture),
            error);

        Assert.Equal(seed, MetalNative.ReadAtomicUintTexture(texture, Width, Height));
    }

    [Fact]
    public void TheUsageMaskTheImageCacheBuildsAcceptsAnAtomicTexture()
    {
        // MetalImageTransfer.UsageOf gives a single-sample non-sRGB image
        // ShaderRead | RenderTarget | PixelFormatView | ShaderWrite, plus
        // ShaderAtomic for R32Uint/R32Sint. Metal has to accept that whole mask
        // together, or every R32 integer image in the cache would fail to
        // create rather than only the atomics failing to compile.
        const nuint CacheUsage = 1 | 4 | 16 | 2 | 32;
        if (!RequireDevice())
        {
            return;
        }

        var texture = MetalNative.CreateAtomicUintTexture(Width, Height, [1, 2, 3, 4], CacheUsage);
        Assert.NotEqual(0, texture);
        Assert.Equal<uint[]>([1, 2, 3, 4], MetalNative.ReadAtomicUintTexture(texture, Width, Height));

        // RG32Uint, the 64-bit atomic texel, gets the same mask.
        var wide = MetalNative.CreateAtomicUlongTexture(Width, Height, [1, 2, 3, ulong.MaxValue], CacheUsage);
        Assert.NotEqual(0, wide);
        Assert.Equal<ulong[]>([1, 2, 3, ulong.MaxValue], MetalNative.ReadAtomicUlongTexture(wide, Width, Height));
    }

    private bool RequireDevice()
    {
        if (!MetalNative.IsAvailable)
        {
            Assert.False(
                OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
                "The required gate cannot run an image atomic without a Metal device.");
            output.WriteLine("No Metal device on this host; the image atomic execution check is skipped.");
            return false;
        }

        return true;
    }
}
