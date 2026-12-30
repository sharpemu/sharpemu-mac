// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The cheaper forms around an image store (Gen5MslTranslator.StateWords.cs, TexelGuards.cs) against the forms they replace: the store
/// channel map as a function constant, one unsigned comparison for a texel's address, and no test of a thread against a
/// dispatch without a thread count.
/// </summary>
public sealed class MslImageStoreFormTests(ITestOutputHelper output)
{
    private const uint Size = 4;

    private static readonly Gen5MslCodegenOptions Constants = new() { BufferWordConstants = true };
    private static readonly Gen5MslCodegenOptions NoConstants = new() { BufferWordConstants = true, StateWordConstants = false };
    private static readonly Gen5MslCodegenOptions TwoGuards = new() { BufferWordConstants = false, UnsignedTexelGuards = false };
    private static readonly Gen5MslCodegenOptions OneGuard = new() { BufferWordConstants = false };

    // XYZW, ZYXW, WZYX, X001, XYZ1, XXXX, 0000, XYXY.
    private static readonly uint[] Selects = [0xFAC, 0xF2E, 0x977, 0x204, 0x3AC, 0x924, 0x000, 0xB2C];

    // Guest format, MTLPixelFormat, bytes per texel: RGBA8Unorm, RGBA16Float, RGBA32Uint, RGBA32Float.
    public static TheoryData<uint, uint, uint> Formats() => new() { { 56, 70, 4 }, { 71, 115, 8 }, { 75, 123, 16 }, { 77, 125, 16 } };

    [Fact]
    public void TheStoreMapIsAConstantThatNamesTheDwordItReplaces()
    {
        var (request, _) = Request(71, 0xFAC, [1, 0], [0, 0, 0, 0]);
        var shader = Compile(request, Constants);
        var dword = request.Bindings.StorageImageSwizzlesDword;
        var constant = Assert.Single(shader.BufferWordConstants);

        Assert.Equal(new Gen5MslShader.BufferWordConstant(PortableBufferWord.FirstStateWordConstantIndex, dword), constant);
        Assert.Equal(shader.BufferWordConstants, Gen5MslShader.ParseBufferWordConstants(shader.Source));

        // A program past the limit of the buffer words keeps its state words.
        Assert.Equal(shader.BufferWordConstants,
            Compile(request, Constants with { BufferWordConstantInstructionLimit = 1 }).BufferWordConstants);

        // Without the constants of the buffer words, or with the switch off, the map is read from shader data alone.
        Assert.Empty(Compile(request, NoConstants).BufferWordConstants);
        Assert.Equal(Compile(request, OneGuard).Source, Compile(request, OneGuard with { StateWordConstants = false }).Source);
        Assert.DoesNotContain("sharpemu_fc_bw", Compile(request, OneGuard).Source, StringComparison.Ordinal);
    }

    // The function made for the bound image's map, the one made without a value and the form without the constant store the
    // same texel, for every select and for data on both sides of the half range.
    [Theory]
    [MemberData(nameof(Formats))]
    public void EveryFormOfTheMapStoresTheSameTexel(uint guestFormat, uint pixelFormat, uint texelBytes)
    {
        if (!DeviceGate())
        {
            return;
        }

        uint[][] texels =
        [
            [Bits(0.25f), Bits(-1.5f), Bits(65504f), Bits(3f)],
            [Bits(70000f), Bits(-1e30f), Bits(float.PositiveInfinity), Bits(float.NegativeInfinity)],
            [Bits(65519f), Bits(-65520f), 0x477F_E001, Bits(float.MaxValue)],
        ];
        var compared = 0;
        foreach (var select in Selects)
        {
            foreach (var texel in texels)
            {
                var (request, snapshot) = Request(guestFormat, select, [1, 2], texel);
                var data = ShaderData(request, snapshot);
                var word = data[request.Bindings.StorageImageSwizzlesDword];
                var plain = Store(Compile(request, NoConstants), request, data, pixelFormat, texelBytes, null);
                var specialized = Compile(request, Constants);
                var index = specialized.BufferWordConstants.Single().Index;
                Assert.Equal(plain, Store(specialized, request, data, pixelFormat, texelBytes, []));
                Assert.Equal(plain, Store(specialized, request, data, pixelFormat, texelBytes, [(index, word)]));

                // The function with a value takes the value: the shader data is not read again.
                var wrong = (uint[])data.Clone();
                wrong[request.Bindings.StorageImageSwizzlesDword] ^= 0x1249;
                Assert.Equal(plain, Store(specialized, request, wrong, pixelFormat, texelBytes, [(index, word)]));
                compared++;
            }
        }

        output.WriteLine($"{compared} stores of format {guestFormat} in four forms");
    }

    // Coordinates inside, one past the extent, far past it and negative, on each axis: only the ones inside write, and to
    // the same texel, whichever form asks.
    [Fact]
    public void OneUnsignedComparisonDropsWhatTwoSignedOnesDrop()
    {
        var (sample, _) = Request(77, 0xFAC, [1, 0], [0, 0, 0, 0]);
        Assert.DoesNotContain(" >= 0 &&", Compile(sample, OneGuard).Source, StringComparison.Ordinal);
        Assert.Contains(" >= 0 &&", Compile(sample, TwoGuards).Source, StringComparison.Ordinal);
        if (!DeviceGate())
        {
            return;
        }

        uint[] coordinates = [0, 3, 4, 5, 0x7FFF_FFFF, 0x8000_0000, 0x8000_0001, 0xFFFF_FFFC, 0xFFFF_FFFF];
        uint[] texel = [Bits(1f), Bits(2f), Bits(3f), Bits(4f)];
        var untouched = Enumerable.Repeat((byte)0xA5, (int)(Size * Size * 16)).ToArray();
        // The axes have a guard each: one moves while the other stays inside.
        foreach (var (x, y) in coordinates.SelectMany(static value => new[] { (value, 1u), (1u, value) }))
        {
            var (request, snapshot) = Request(77, 0xFAC, [x, y], texel);
            var data = ShaderData(request, snapshot);
            var two = Store(Compile(request, TwoGuards), request, data, 125, 16, null);
            var one = Store(Compile(request, OneGuard), request, data, 125, 16, null);
            Assert.Equal(two, one);
            Assert.Equal(x < Size && y < Size, Convert.ToHexString(untouched) != one);
        }
    }

    private static uint Bits(float value) => BitConverter.SingleToUInt32Bits(value);

    private static (ShaderCompileRequest Request, ResourceSnapshot Snapshot) Request(
        uint guestFormat, uint select, uint[] address, uint[] texel)
    {
        (ShaderCompileRequest, ResourceSnapshot)? made = null;
        Assert.True(Gen5ImageFixtures.TryCompile("ImageStore", Gen5ImageFixtures.ImageType2D, out _, out var error,
            unifiedFormat: guestFormat, dstSelect: select, addressValues: address, storeValues: texel,
            runtimeImageSwizzles: true, inspect: (request, snapshot) => made = (request, snapshot)), error);
        return made!.Value;
    }

    private static Gen5MslShader Compile(ShaderCompileRequest request, Gen5MslCodegenOptions options)
    {
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader;
    }

    private static uint[] ShaderData(ShaderCompileRequest request, ResourceSnapshot snapshot)
    {
        var data = new uint[request.Bindings.ShaderDataDwordCount];
        RuntimeImageSwizzle.WriteStoreMaps(data, request.Bindings, request.Resources.Info.Images, snapshot.Images);
        return data;
    }

    private static string Store(Gen5MslShader shader, ShaderCompileRequest request, uint[] data, uint pixelFormat, uint texelBytes,
        IReadOnlyList<(uint Index, uint Value)>? constants)
    {
        Assert.True(request.Bindings.UsesPushData);
        var push = new byte[PushData.ByteSize];
        Buffer.BlockCopy(data, 0, push, (int)request.Bindings.PushDataStartDword * 4, data.Length * 4);
        var initial = Enumerable.Repeat((byte)0xA5, (int)(Size * Size * texelBytes)).ToArray();
        var texture = MetalNative.CreateRawTexture(pixelFormat, Size, Size, texelBytes, initial);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error + shader.Source);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16], push,
            shader.ArgumentLayout!, 1, out _, out _, out error, texture, constants: constants), error);
        return Convert.ToHexString(MetalNative.ReadRawTexture(texture, Size, Size, texelBytes));
    }

    private bool DeviceGate()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Texture execution requires the exclusive Metal device gate.");
            return false;
        }

        Assert.True(MetalNative.IsAvailable, "The required gate needs a Metal device.");
        return true;
    }
}
