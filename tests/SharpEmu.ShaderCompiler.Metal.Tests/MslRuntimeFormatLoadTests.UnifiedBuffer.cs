// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

public sealed partial class MslRuntimeFormatLoadTests
{
    // Typed-buffer unified formats 30-35 (10_11_11), 37-42 (11_11_10) and 46-47 (10_10_10_2 USCALED/SSCALED)
    // fill gaps the image table leaves (Gfx10UnifiedFormat.TryDecodeBuffer, upstream 3b5896ee4). A V# with one
    // of them decodes each packed component with its number format: UNORM, SNORM, USCALED, SSCALED, UINT, SINT.
    public static TheoryData<uint> UnifiedBufferFormats()
    {
        var data = new TheoryData<uint>();
        foreach (var format in Enumerable.Range(30, 18).Select(static f => (uint)f))
        {
            if (format is >= 30 and <= 35 or >= 37 and <= 42 or 46 or 47) data.Add(format);
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(UnifiedBufferFormats))]
    public void BufferOnlyUnifiedFormatsDecodeTheirPackedComponents(uint format)
    {
        Assert.True(Gfx10UnifiedFormat.TryDecodeBuffer(format, out var dataFormat, out var numberFormat));
        // The image table names the 10_11_11 and 11_11_10 ones too (upstream 6b234a242), and the two agree. The scaled
        // 10_10_10_2 ones stay reserved there.
        Assert.Equal(format is not (46 or 47), Gfx10UnifiedFormat.TryDecode(format, out var imageDataFormat, out var imageNumberFormat));
        if (format is not (46 or 47)) Assert.Equal((dataFormat, numberFormat), (imageDataFormat, imageNumberFormat));
        var (shader, layout) = Compile(Fixture(3), false);
        if (!RequireDevice()) return;
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error);
        foreach (var packed in new uint[] { 0xFFFFFFFF, 0x00000000, 0x80100401, 0x7FEFFBFE, 0x12345678, 0xC0300C03 })
        {
            var data = new byte[BufferBytes];
            BinaryPrimitives.WriteUInt32LittleEndian(data, packed);
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, data,
                Push(layout, (format << 12) | 0xFAC, 0), shader.ArgumentLayout!, 1, out var result, out error), error);
            for (var component = 0u; component < 3; component++)
            {
                Assert.True(Gfx10UnifiedFormat.TryGetComponentLayout(dataFormat, component, out _, out var bit, out var bits));
                var raw = (packed >> (int)bit) & ((1u << (int)bits) - 1);
                var signed = (int)(raw << (32 - (int)bits)) >> (32 - (int)bits);
                var maximum = (1u << (int)bits) - 1;
                var expected = numberFormat switch
                {
                    0 => BitConverter.SingleToUInt32Bits((float)raw / maximum),
                    1 => BitConverter.SingleToUInt32Bits(Math.Max((float)signed / (maximum >> 1), -1f)),
                    2 => BitConverter.SingleToUInt32Bits(raw),
                    3 => BitConverter.SingleToUInt32Bits(signed),
                    4 => raw,
                    _ => (uint)signed,
                };
                var actual = BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan((int)component * 4));
                Assert.True(expected == actual,
                    $"format {format} (data {dataFormat}, number {numberFormat}) packed 0x{packed:X8} component {component}: 0x{actual:X8}, expected 0x{expected:X8}");
            }
        }
    }
}
