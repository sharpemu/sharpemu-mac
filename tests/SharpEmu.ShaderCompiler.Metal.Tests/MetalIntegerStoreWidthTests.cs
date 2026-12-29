// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// An integer image store clamps each register to the range of its format (300 to 8_SINT stores 127), as a typed buffer
/// store does (upstream 647f86927). Metal's write saturates to the view's format by itself, but a signed image the program only
/// writes goes through an unsigned view, where a negative value would store all ones: that store clamps to the
/// signed range of the width its image's width slot (ImageStoreWidth) or store channel map gives, which the host writes
/// from the bound T# (Gen5MslTranslator.WriteStoreWidths).
/// </summary>
public sealed class MetalIntegerStoreWidthTests(ITestOutputHelper output)
{
    private const uint Size = 2;

    // Guest unified format, MTLPixelFormat of the view the host binds, bytes per texel, whether the guest's format is
    // signed, component widths (X first). A write-only signed image is viewed as unsigned (upstream 99f9fe930).
    private static readonly (uint Format, uint View, uint Bytes, bool Signed, uint[] Widths)[] Formats =
    [
        (5, 13, 1, false, [8]), // 8_UINT -> R8Uint
        (6, 13, 1, true, [8]), // 8_SINT -> R8Uint
        (11, 23, 2, false, [16]), // 16_UINT -> R16Uint
        (12, 23, 2, true, [16]), // 16_SINT -> R16Uint
        (54, 91, 4, false, [10, 10, 10, 2]), // 2_10_10_10_UINT (X, Y, Z 10 bits, W 2) -> RGB10A2Uint
        (60, 73, 4, false, [8, 8, 8, 8]), // 8_8_8_8_UINT -> RGBA8Uint
        (61, 73, 4, true, [8, 8, 8, 8]), // 8_8_8_8_SINT -> RGBA8Uint
    ];

    // Above, below and inside the signed ranges, and past the unsigned ones.
    private static readonly uint[][] Registers =
    [
        [300, unchecked((uint)-200), unchecked((uint)-75), 31],
        [0xFFFF_82AB, 0x0001_2345, 0xFFFF_FC01, 0xFFFF_FFFE],
        [0x7FFF_FFFF, 0x8000_0000, 127, unchecked((uint)-1)],
        [unchecked((uint)-1), 128, unchecked((uint)-129), 1],
    ];

    public static TheoryData<int, int, bool, bool> Cases()
    {
        var cases = new TheoryData<int, int, bool, bool>();
        for (var format = 0; format < Formats.Length; format++)
        for (var values = 0; values < Registers.Length; values++)
        foreach (var d16 in new[] { false, true })
        foreach (var runtimeSelect in new[] { false, true })
        {
            cases.Add(format, values, d16, runtimeSelect);
        }

        return cases;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void AnIntegerStoreClampsToTheRangeOfTheGuestsFormat(int format, int values, bool d16, bool runtimeSelect)
    {
        var (guestFormat, pixelFormat, texelBytes, signed, widths) = Formats[format];
        var registers = Registers[values];
        // Under D16 the data is packed two halves to a register.
        var data = d16 ? new[] { (registers[0] & 0xFFFF) | (registers[1] << 16), (registers[2] & 0xFFFF) | (registers[3] << 16) } : registers;
        BindingLayout? layout = null;
        ResourceSnapshot? snapshot = null;
        ShaderCompileRequest? request = null;
        Assert.True(Gen5ImageFixtures.TryCompile("ImageStore", Gen5ImageFixtures.ImageType2D, out var shader, out var error,
            unifiedFormat: guestFormat, dmask: 0xF, d16: d16, addressValues: [1, 0], storeValues: data, runtimeImageSwizzles: runtimeSelect,
            inspect: (compiled, resources) => (request, layout, snapshot) = (compiled, compiled.Bindings, resources)), error);
        Assert.Equal((runtimeSelect ? 1u : 0u, runtimeSelect ? 0u : 1u), (layout!.StorageImageSwizzleCount, layout.StorageImageWidthCount));

        // The shader data the descriptor path writes (MetalRenderHost.WriteStageShaderData): here the channel map or the width slot.
        var shaderData = new uint[layout.ShaderDataDwordCount];
        RuntimeImageSwizzle.WriteStoreMaps(shaderData, layout, request!.Resources.Info.Images, snapshot!.Images);
        Gen5MslTranslator.WriteStoreWidths(shaderData, layout, request.Resources.Info.Images, request.Resources.Info.UsesRuntimeImageSwizzles,
            snapshot.Images);
        var expectedCode = !signed ? 0u : widths[0] == 8 ? 1u : 2u;
        Assert.Equal(expectedCode, 3u & (runtimeSelect
            ? shaderData[layout.StorageImageSwizzlesDword] >> Gen5MslTranslator.StoreWidthCodeShift
            : shaderData[layout.StorageImageWidthsDword]));
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Texture execution requires the exclusive Metal device gate; only the layout and source are checked.");
            return;
        }

        Assert.True(MetalNative.IsAvailable, "The required gate needs a Metal device.");
        Assert.True(layout.UsesPushData);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out error), error + shader.Source);
        var push = new byte[PushData.ByteSize];
        Buffer.BlockCopy(shaderData, 0, push, (int)layout.PushDataStartDword * 4, shaderData.Length * 4);
        var texture = MetalNative.CreateRawTexture(pixelFormat, Size, Size, texelBytes,
            Enumerable.Repeat((byte)0xA5, (int)(Size * Size * texelBytes)).ToArray());
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16], push,
            shader.ArgumentLayout!, 1, out _, out error, texture), error);
        var texel = MetalNative.ReadRawTexture(texture, Size, Size, texelBytes).AsSpan((int)texelBytes, (int)texelBytes).ToArray();

        // Each component clamped to its range, packed from bit 0 (X first).
        var packed = 0ul;
        var shift = 0;
        for (var component = 0; component < widths.Length; component++)
        {
            var width = (int)widths[component];
            var clamped = signed
                ? Math.Clamp(d16 ? (short)registers[component] : (long)(int)registers[component], -(1L << (width - 1)), (1L << (width - 1)) - 1)
                : Math.Min(d16 ? (ushort)registers[component] : (long)registers[component], (1L << width) - 1);
            packed |= ((ulong)clamped & ((1ul << width) - 1)) << shift;
            shift += width;
        }

        var expected = BitConverter.GetBytes(packed).AsSpan(0, (int)texelBytes).ToArray();
        Assert.Equal(Convert.ToHexString(expected), Convert.ToHexString(texel));
    }
}
