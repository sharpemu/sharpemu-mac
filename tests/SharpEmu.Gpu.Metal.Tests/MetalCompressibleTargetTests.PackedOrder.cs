// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The channel order of the packed 16-bit formats on the device. Each GpuFormat is Vulkan's definition (VK_FORMAT_*:
/// the first-named channel in the most significant bits); Metal names its packed formats from the least significant
/// bit, so MTLPixelFormatB5G6R5Unorm is R5G6B5UnormPack16's bits and B5G6R5UnormPack16 - the guest 5_6_5 texture, red
/// in bits 0-4 - is read through a red/blue-exchanging view (MetalV2Formats.HostMapping). A guest render target keeps
/// its X in the low bits of the word (GuestSurfaceFormats.RenderTargetFormat, upstream's Vulkan decoder): the export
/// mapping routes it to the Metal channel stored there, for draws and for clears. Every word is checked against the
/// CPU's decode or encode of the guest layout.
/// </summary>
public sealed unsafe partial class MetalCompressibleTargetTests
{
    private const uint Texels = 4;
    private static readonly ushort[] Words = [0x1234, 0xF00F, 0x8421, 0x7BEF];

    private const string OrderSource = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void sample_texels(texture2d<float, access::read> t [[texture(0)]], device float4* out [[buffer(0)]],
            uint i [[thread_position_in_grid]]) { out[i] = t.read(uint2(i, 0)); }
        kernel void store_words(texture2d<uint, access::write> t [[texture(0)]], constant uint* words [[buffer(0)]],
            uint i [[thread_position_in_grid]]) { t.write(uint4(words[i]), uint2(i, 0)); }
        struct Fragment { float4 position [[position]]; };
        vertex Fragment fullscreen(uint v [[vertex_id]])
        {
            float2 p = float2((v << 1) & 2, v & 2);
            return { float4(p * 2.0f - 1.0f, 0.0f, 1.0f) };
        }
        fragment float4 colour(Fragment in [[stage_in]], constant float4* colours [[buffer(0)]])
        {
            return colours[uint(in.position.x)];
        }
        """;

    // The Vulkan bit layout of each format: (bits, first bit) for R, G, B, A; no alpha reads 1.
    private static (int Bits, int Offset)[] VulkanLayout(GpuFormat format) => format switch
    {
        GpuFormat.B5G6R5UnormPack16 => [(5, 0), (6, 5), (5, 11), (0, 0)],
        GpuFormat.R5G6B5UnormPack16 => [(5, 11), (6, 5), (5, 0), (0, 0)],
        GpuFormat.A1R5G5B5UnormPack16 => [(5, 10), (5, 5), (5, 0), (1, 15)],
        GpuFormat.R5G5B5A1UnormPack16 => [(5, 11), (5, 6), (5, 1), (1, 0)],
        GpuFormat.R4G4B4A4UnormPack16 => [(4, 12), (4, 8), (4, 4), (4, 0)],
        _ => throw new ArgumentOutOfRangeException(nameof(format)),
    };

    // The guest render-target word (upstream's Vulkan decoder and GuestSurfaceFormats): (bits, first bit) for X, Y, Z, W.
    private static (int Bits, int Offset)[] GuestTargetLayout(ChannelLayout layout) => layout switch
    {
        ChannelLayout.Bits5_6_5 => [(5, 0), (6, 5), (5, 11)],
        ChannelLayout.Bits5_5_5_1 => [(5, 0), (5, 5), (5, 10), (1, 15)],
        ChannelLayout.Bits1_5_5_5 => [(1, 0), (5, 1), (5, 6), (5, 11)],
        ChannelLayout.Bits4_4_4_4 => [(4, 0), (4, 4), (4, 8), (4, 12)],
        _ => throw new ArgumentOutOfRangeException(nameof(layout)),
    };

    [Theory]
    [InlineData(GpuFormat.B5G6R5UnormPack16)]
    [InlineData(GpuFormat.R5G6B5UnormPack16)]
    [InlineData(GpuFormat.A1R5G5B5UnormPack16)]
    [InlineData(GpuFormat.R5G5B5A1UnormPack16)]
    [InlineData(GpuFormat.R4G4B4A4UnormPack16)]
    public void ASampledPackedViewReadsTheChannelsItsFormatDefines(GpuFormat format)
    {
        if (!RequireDevice()) return;
        var pixelFormat = (nuint)MetalV2Formats.PixelFormat(format);
        var view = SwizzledView(PackedTexture(pixelFormat, Words), pixelFormat, format);
        AssertDecodes(format, Words, Sample(view));
    }

    // A storage write moves the guest word through the R16Uint view the cache binds (MetalV2Formats.UintStorageFormat);
    // the image sampled afterwards reads the channels the word encodes.
    [Fact]
    public void AWordStoredThroughTheUintViewSamplesAsTheGuest565Colour()
    {
        if (!RequireDevice()) return;
        var pixelFormat = (nuint)MetalV2Formats.PixelFormat(GpuFormat.B5G6R5UnormPack16);
        var texture = PackedTexture(pixelFormat, new ushort[Texels]);
        var words = new byte[Texels * 4];
        for (var index = 0; index < Texels; index++) BitConverter.TryWriteBytes(words.AsSpan(index * 4), (uint)Words[index]);
        Run(command =>
        {
            var encoder = MetalNative.Send(command, MetalNative.Selector("computeCommandEncoder"));
            MetalNative.SendVoid(encoder, MetalNative.Selector("setComputePipelineState:"), Kernel("store_words"));
            MetalNative.SendSetAtIndex(encoder, MetalNative.Selector("setTexture:atIndex:"),
                MetalNative.Send(texture, MetalNative.Selector("newTextureViewWithPixelFormat:"),
                    (nint)MetalV2Formats.UintStorageFormat(pixelFormat)), 0);
            MetalNative.SendSetBuffer(encoder, MetalNative.Selector("setBuffer:offset:atIndex:"), Buffer(words), 0, 0);
            Dispatch(encoder);
        });

        AssertDecodes(GpuFormat.B5G6R5UnormPack16, Words, Sample(SwizzledView(texture, pixelFormat, GpuFormat.B5G6R5UnormPack16)));
    }

    // The image cache's own view of an uploaded guest 5_6_5 texture exchanges red and blue.
    [Fact]
    public void TheCachesViewOfAGuest565TextureReadsRedFromTheLowBits()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var bytes = new byte[Side * Side * 2];
        for (var index = 0; index < Texels; index++) BitConverter.TryWriteBytes(bytes.AsSpan(index * 2), Words[index]);
        rig.Write(ImageAddress, bytes);
        var request = FormatRequest(GpuFormat.B5G6R5UnormPack16, GuestPixelFormat.Bits5_6_5UNorm, 2,
            GpuFormat.B5G6R5UnormPack16, ImageRole.Texture);
        var identifier = rig.Cache.FindImage(ref request);
        var view = rig.Cache.AcquireTextureView(identifier, request);
        rig.Harness.Submit();
        rig.Harness.Begin();

        var swizzle = MetalFlipCopyPool.SwizzleOf(view);
        Assert.Equal((MtlTextureSwizzle.Blue, MtlTextureSwizzle.Green, MtlTextureSwizzle.Red, MtlTextureSwizzle.Alpha),
            ((MtlTextureSwizzle)swizzle.Red, (MtlTextureSwizzle)swizzle.Green, (MtlTextureSwizzle)swizzle.Blue, (MtlTextureSwizzle)swizzle.Alpha));
        AssertDecodes(GpuFormat.B5G6R5UnormPack16, Words, Sample(view));
    }

    // A draw and a clear into each packed guest target land the guest word: the Metal pipeline's export mapping is
    // the image path's, and the attachment the format the image path creates.
    [Theory]
    [InlineData(ChannelLayout.Bits5_6_5)]
    [InlineData(ChannelLayout.Bits5_5_5_1)]
    [InlineData(ChannelLayout.Bits1_5_5_5)]
    [InlineData(ChannelLayout.Bits4_4_4_4)]
    public void ADrawAndAClearIntoAPackedTargetWriteTheGuestWord(ChannelLayout layout)
    {
        var shared = GuestSurfaceFormats.RenderTargetFormat(layout, ChannelType.UNorm, ChannelOrder.Standard);
        Assert.True(MetalGuestFormats.TryDecodeRenderTargetFormat((uint)layout, 0, 0, out var metal));
        Assert.Equal(MetalV2Formats.PixelFormat(shared.HostFormat), (ulong)metal.Format);
        for (var component = 0u; component < 4; component++)
        {
            Assert.Equal(shared.ExportMapping.Map(component), metal.ExportMapping.Map(component));
        }

        if (!RequireDevice()) return;
        var guest = GuestTargetLayout(layout);
        // Exact channel values, k / max, so the unorm conversion has nothing to round.
        var logical = new float[Texels][];
        var expected = new ushort[Texels];
        for (var texel = 0; texel < Texels; texel++)
        {
            logical[texel] = [0f, 0f, 0f, 1f];
            var word = 0;
            for (var component = 0; component < guest.Length; component++)
            {
                var maximum = (1 << guest[component].Bits) - 1;
                var value = (texel * 7 + component * 3 + 1) % (maximum + 1);
                logical[texel][component] = value / (float)maximum;
                word |= value << guest[component].Offset;
            }

            expected[texel] = (ushort)word;
        }

        // The fragment output and the clear colour as the host gives them: physical channel c = logical[Map(c)].
        var colours = new byte[Texels * 16];
        for (var texel = 0; texel < Texels; texel++)
        {
            for (var component = 0; component < 4; component++)
            {
                BitConverter.TryWriteBytes(colours.AsSpan(texel * 16 + component * 4),
                    logical[texel][(int)metal.ExportMapping.Map((uint)component)]);
            }
        }

        var pixelFormat = (nuint)metal.Format;
        var drawn = PackedTexture(pixelFormat, new ushort[Texels]);
        Run(command => Draw(command, drawn, pixelFormat, colours, clear: null));
        Assert.Equal(expected, Words16(drawn));

        var cleared = PackedTexture(pixelFormat, new ushort[Texels]);
        var clear = new MtlClearColor
        {
            Red = logical[1][(int)metal.ExportMapping.Map(0)],
            Green = logical[1][(int)metal.ExportMapping.Map(1)],
            Blue = logical[1][(int)metal.ExportMapping.Map(2)],
            Alpha = logical[1][(int)metal.ExportMapping.Map(3)],
        };
        Run(command => Draw(command, cleared, pixelFormat, colours, clear));
        Assert.Equal(Enumerable.Repeat(expected[1], (int)Texels).ToArray(), Words16(cleared));
    }

    private static void AssertDecodes(GpuFormat format, ushort[] words, float[] texels)
    {
        var layout = VulkanLayout(format);
        for (var texel = 0; texel < words.Length; texel++)
        {
            for (var channel = 0; channel < 4; channel++)
            {
                var (bits, offset) = layout[channel];
                var maximum = (1 << bits) - 1;
                var expected = bits == 0 ? 1 : (words[texel] >> offset) & maximum;
                var actual = (int)MathF.Round(texels[texel * 4 + channel] * (bits == 0 ? 1 : maximum));
                Assert.True(expected == actual,
                    $"{format} word 0x{words[texel]:X4} channel {"RGBA"[channel]}: expected {expected}, read {actual}");
            }
        }
    }

    // The view MetalCachedImage makes of a texture for a sampled view of the format.
    private static nint SwizzledView(nint texture, nuint pixelFormat, GpuFormat format)
    {
        var swizzle = MetalCachedImage.SwizzleOf(MetalV2Formats.HostMapping(format, default), out _);
        return MetalV2Native.SendNewSwizzledTextureView(texture,
            MetalNative.Selector("newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:"), pixelFormat,
            (nuint)Mtl.TextureType2D, new NsRange { Location = 0, Length = 1 }, new NsRange { Location = 0, Length = 1 }, swizzle);
    }

    private static nint PackedTexture(nuint pixelFormat, ushort[] words)
    {
        var descriptor = MetalNative.SendTextureDescriptor(MetalNative.Class("MTLTextureDescriptor"),
            MetalNative.Selector("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"), pixelFormat, Texels, 1, false);
        MetalNative.SendVoidNUInt(descriptor, MetalNative.Selector("setUsage:"),
            (nuint)(Mtl.TextureUsageShaderRead | Mtl.TextureUsageShaderWrite | Mtl.TextureUsageRenderTarget | Mtl.TextureUsagePixelFormatView));
        MetalNative.SendVoidNUInt(descriptor, MetalNative.Selector("setStorageMode:"), 0);
        var texture = MetalNative.Send(Device.Value, MetalNative.Selector("newTextureWithDescriptor:"), descriptor);
        Assert.NotEqual(0, texture);
        fixed (ushort* raw = words)
        {
            MetalNative.SendReplaceRegion(texture, MetalNative.Selector("replaceRegion:mipmapLevel:withBytes:bytesPerRow:"),
                new MtlRegion { Width = Texels, Height = 1, Depth = 1 }, 0, (nint)raw, Texels * 2);
        }

        return texture;
    }

    private static float[] Sample(nint view)
    {
        var output = Buffer(new byte[Texels * 16]);
        Run(command =>
        {
            var encoder = MetalNative.Send(command, MetalNative.Selector("computeCommandEncoder"));
            MetalNative.SendVoid(encoder, MetalNative.Selector("setComputePipelineState:"), Kernel("sample_texels"));
            MetalNative.SendSetAtIndex(encoder, MetalNative.Selector("setTexture:atIndex:"), view, 0);
            MetalNative.SendSetBuffer(encoder, MetalNative.Selector("setBuffer:offset:atIndex:"), output, 0, 0);
            Dispatch(encoder);
        });
        var values = new float[Texels * 4];
        new ReadOnlySpan<float>((void*)MetalNative.Send(output, MetalNative.Selector("contents")), values.Length).CopyTo(values);
        return values;
    }

    private static ushort[] Words16(nint texture)
    {
        var output = Buffer(new byte[Texels * 2]);
        Run(command =>
        {
            var blit = MetalNative.Send(command, MetalNative.Selector("blitCommandEncoder"));
            MetalNative.SendCopyTextureToBuffer(blit,
                MetalNative.Selector("copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:" +
                    "destinationOffset:destinationBytesPerRow:destinationBytesPerImage:"),
                texture, 0, 0, default, new MtlSize { Width = Texels, Height = 1, Depth = 1 }, output, 0, Texels * 2, Texels * 2);
            MetalNative.SendVoid(blit, MetalNative.Selector("endEncoding"));
        });
        var words = new ushort[Texels];
        new ReadOnlySpan<ushort>((void*)MetalNative.Send(output, MetalNative.Selector("contents")), words.Length).CopyTo(words);
        return words;
    }

    private static void Draw(nint command, nint target, nuint pixelFormat, byte[] colours, MtlClearColor? clear)
    {
        var pass = MetalNative.Send(MetalNative.Class("MTLRenderPassDescriptor"), MetalNative.Selector("renderPassDescriptor"));
        var attachment = MetalNative.SendAtIndex(MetalNative.Send(pass, MetalNative.Selector("colorAttachments")),
            MetalNative.Selector("objectAtIndexedSubscript:"), 0);
        MetalNative.SendVoid(attachment, MetalNative.Selector("setTexture:"), target);
        MetalNative.SendVoidNUInt(attachment, MetalNative.Selector("setLoadAction:"),
            (nuint)(clear is null ? Mtl.LoadActionLoad : Mtl.LoadActionClear));
        MetalNative.SendVoidNUInt(attachment, MetalNative.Selector("setStoreAction:"), (nuint)Mtl.StoreActionStore);
        if (clear is { } colour)
        {
            MetalNative.SendVoidClearColor(attachment, MetalNative.Selector("setClearColor:"), colour);
        }

        var encoder = MetalNative.Send(command, MetalNative.Selector("renderCommandEncoderWithDescriptor:"), pass);
        if (clear is null)
        {
            MetalNative.SendVoid(encoder, MetalNative.Selector("setRenderPipelineState:"), RenderPipeline(pixelFormat));
            MetalNative.SendSetBuffer(encoder, MetalNative.Selector("setFragmentBuffer:offset:atIndex:"), Buffer(colours), 0, 0);
            MetalNative.SendDrawPrimitivesInstanced(encoder,
                MetalNative.Selector("drawPrimitives:vertexStart:vertexCount:instanceCount:"), 3, 0, 3, 1);
        }

        MetalNative.SendVoid(encoder, MetalNative.Selector("endEncoding"));
    }

    private static readonly Lazy<nint> OrderLibrary = new(static () =>
    {
        nint error = 0;
        var library = MetalNative.Send(Device.Value, MetalNative.Selector("newLibraryWithSource:options:error:"),
            MetalNative.NsString(OrderSource), 0, ref error);
        Assert.True(library != 0, "the packed-order test library did not compile");
        return library;
    });

    private static nint Function(string name) =>
        MetalNative.Send(OrderLibrary.Value, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString(name));

    private static nint Kernel(string name)
    {
        nint error = 0;
        var pipeline = MetalNative.Send(Device.Value, MetalNative.Selector("newComputePipelineStateWithFunction:error:"),
            Function(name), ref error);
        Assert.NotEqual(0, pipeline);
        return pipeline;
    }

    private static nint RenderPipeline(nuint pixelFormat)
    {
        var descriptor = MetalNative.Send(MetalNative.Send(MetalNative.Class("MTLRenderPipelineDescriptor"),
            MetalNative.Selector("alloc")), MetalNative.Selector("init"));
        MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexFunction:"), Function("fullscreen"));
        MetalNative.SendVoid(descriptor, MetalNative.Selector("setFragmentFunction:"), Function("colour"));
        MetalNative.SendVoidNUInt(MetalNative.SendAtIndex(MetalNative.Send(descriptor, MetalNative.Selector("colorAttachments")),
            MetalNative.Selector("objectAtIndexedSubscript:"), 0), MetalNative.Selector("setPixelFormat:"), pixelFormat);
        nint error = 0;
        var pipeline = MetalNative.Send(Device.Value, MetalNative.Selector("newRenderPipelineStateWithDescriptor:error:"),
            descriptor, ref error);
        Assert.NotEqual(0, pipeline);
        return pipeline;
    }

    private static void Dispatch(nint encoder)
    {
        MetalNative.SendDispatch(encoder, MetalNative.Selector("dispatchThreadgroups:threadsPerThreadgroup:"),
            new MtlSize { Width = 1, Height = 1, Depth = 1 }, new MtlSize { Width = Texels, Height = 1, Depth = 1 });
        MetalNative.SendVoid(encoder, MetalNative.Selector("endEncoding"));
    }

    private static nint Buffer(byte[] bytes)
    {
        fixed (byte* raw = bytes)
        {
            return MetalNative.SendBuffer(Device.Value, MetalNative.Selector("newBufferWithBytes:length:options:"),
                (nint)raw, (nuint)bytes.Length, 0);
        }
    }

    private static readonly Lazy<nint> OrderQueue = new(static () =>
        MetalNative.Send(Device.Value, MetalNative.Selector("newCommandQueue")));

    private static void Run(Action<nint> encode)
    {
        var command = MetalNative.Send(OrderQueue.Value, MetalNative.Selector("commandBuffer"));
        encode(command);
        MetalNative.SendVoid(command, MetalNative.Selector("commit"));
        MetalNative.SendVoid(command, MetalNative.Selector("waitUntilCompleted"));
        Assert.Equal(0, MetalNative.Send(command, MetalNative.Selector("error")));
    }
}
