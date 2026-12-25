// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;

namespace SharpEmu.Gpu.Metal.Tests.SuperResolution;

/// <summary>
/// A device, a queue and shared textures for driving <see cref="MetalSuperResolution"/> directly: the
/// scene is drawn on the CPU (an analytic pattern point-sampled at jittered render-pixel centres) and
/// uploaded, each dispatch is committed and waited for, and outputs are read back as floats.
/// </summary>
internal sealed unsafe class SuperResolutionRig : IDisposable
{
    public const ulong Rgba16Float = MtlFormat.Rgba16Float;
    public const ulong Rgba8Unorm = MtlFormat.Rgba8Unorm;
    public const ulong Rg16Float = MtlFormat.Rg16Float;
    public const ulong R32Float = MtlFormat.R32Float;
    public const ulong R16Float = MtlFormat.R16Float;

    private readonly List<nint> _textures = [];

    public SuperResolutionRig(nint device)
    {
        Device = device;
        Queue = MetalNative.Send(device, MetalNative.Selector("newCommandQueue"));
    }

    public nint Device { get; }

    public nint Queue { get; }

    /// <summary>A shared 2D texture usable as a shader read and write target.</summary>
    public nint Texture(ulong format, uint width, uint height)
    {
        var descriptor = MetalNative.SendTextureDescriptor(
            MetalNative.Class("MTLTextureDescriptor"),
            MetalNative.Selector("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
            (nuint)format, width, height, false);
        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setUsage:"), 1 | 2);
        MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setStorageMode:"), 0);
        var texture = MetalNative.Send(Device, MetalNative.Selector("newTextureWithDescriptor:"), descriptor);
        if (texture == 0)
        {
            throw new InvalidOperationException($"texture {format} {width}x{height} not created");
        }

        _textures.Add(texture);
        return texture;
    }

    public void Upload<T>(nint texture, T[] texels, uint width, uint height, int components) where T : unmanaged
    {
        fixed (T* data = texels)
        {
            MetalNative.SendReplaceRegion(
                texture, MetalNative.Selector("replaceRegion:mipmapLevel:withBytes:bytesPerRow:"),
                new MtlRegion { Width = width, Height = height, Depth = 1 }, 0, (nint)data,
                (nuint)(width * components * sizeof(T)));
        }
    }

    /// <summary>An RGBA16Float texture holding <paramref name="value"/>(x, y) in r, g and b (alpha 1).</summary>
    public void UploadGray(nint texture, uint width, uint height, Func<int, int, float> value)
    {
        var texels = new Half[width * height * 4];
        for (var y = 0; y < height; y++)
        {
            for (var x = 0; x < width; x++)
            {
                var v = (Half)value(x, y);
                var at = (int)((y * width + x) * 4);
                texels[at] = v;
                texels[at + 1] = v;
                texels[at + 2] = v;
                texels[at + 3] = (Half)1;
            }
        }

        Upload(texture, texels, width, height, 4);
    }

    public void Fill(nint texture, ulong format, uint width, uint height, float value)
    {
        switch (format)
        {
            case Rgba16Float:
                Upload(texture, Enumerable.Repeat((Half)value, (int)(width * height * 4)).ToArray(), width, height, 4);
                break;
            case Rg16Float:
                Upload(texture, Enumerable.Repeat((Half)value, (int)(width * height * 2)).ToArray(), width, height, 2);
                break;
            case R16Float:
                Upload(texture, Enumerable.Repeat((Half)value, (int)(width * height)).ToArray(), width, height, 1);
                break;
            case R32Float:
                Upload(texture, Enumerable.Repeat(value, (int)(width * height)).ToArray(), width, height, 1);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(format));
        }
    }

    /// <summary>Encodes one compute pass on a command buffer of its own and waits for it.</summary>
    public void Compute(Action<nint> encode)
    {
        using var pool = MetalAutoreleasePool.Enter();
        var commandBuffer = MetalNative.Send(Queue, MetalNative.Selector("commandBuffer"));
        var encoder = MetalNative.Send(commandBuffer, MetalNative.Selector("computeCommandEncoder"));
        encode(encoder);
        MetalNative.SendVoid(encoder, MetalNative.Selector("endEncoding"));
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("commit"));
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("waitUntilCompleted"));
    }

    /// <summary>Encodes one dispatch on a command buffer of its own and waits for it.</summary>
    public MetalSuperResolutionPath Run(MetalSuperResolution upscaler, MetalSuperResolutionFrame frame)
    {
        using var pool = MetalAutoreleasePool.Enter();
        var commandBuffer = MetalNative.Send(Queue, MetalNative.Selector("commandBuffer"));
        var path = upscaler.Encode(commandBuffer, frame);
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("commit"));
        MetalNative.SendVoid(commandBuffer, MetalNative.Selector("waitUntilCompleted"));
        var status = (ulong)MetalV2Native.SendValue(commandBuffer, MetalNative.Selector("status"));
        if (status != 4)
        {
            throw new InvalidOperationException($"The PSSR command buffer did not complete: status={status}.");
        }

        return path;
    }

    /// <summary>An RGBA16Float texture's texels as floats (4 per texel).</summary>
    public float[] ReadRgba16(nint texture, uint width, uint height)
    {
        var bytes = (nuint)(width * height * 8);
        var buffer = MetalNative.SendNewBuffer(Device, MetalNative.Selector("newBufferWithLength:options:"), bytes, 0);
        try
        {
            using var pool = MetalAutoreleasePool.Enter();
            var commandBuffer = MetalNative.Send(Queue, MetalNative.Selector("commandBuffer"));
            var blit = MetalNative.Send(commandBuffer, MetalNative.Selector("blitCommandEncoder"));
            MetalNative.SendCopyTextureToBufferOptions(
                blit,
                MetalNative.Selector(
                    "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:" +
                    "toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:"),
                texture, 0, 0, default, new MtlSize { Width = width, Height = height, Depth = 1 },
                buffer, 0, width * 8, bytes, 0);
            MetalNative.SendVoid(blit, MetalNative.Selector("endEncoding"));
            MetalNative.SendVoid(commandBuffer, MetalNative.Selector("commit"));
            MetalNative.SendVoid(commandBuffer, MetalNative.Selector("waitUntilCompleted"));
            var halves = new Half[width * height * 4];
            fixed (Half* destination = halves)
            {
                Buffer.MemoryCopy((void*)MetalNative.Send(buffer, MetalNative.Selector("contents")), destination, (long)bytes, (long)bytes);
            }

            return halves.Select(half => (float)half).ToArray();
        }
        finally
        {
            MetalNative.SendVoid(buffer, MetalNative.Selector("release"));
        }
    }

    public void Dispose()
    {
        foreach (var texture in _textures)
        {
            MetalNative.SendVoid(texture, MetalNative.Selector("release"));
        }

        MetalNative.SendVoid(Queue, MetalNative.Selector("release"));
    }
}

/// <summary>The synthetic scene: a pattern with detail above the render resolution's Nyquist limit.</summary>
internal static class SuperResolutionScene
{
    /// <summary>The scene's value at output-pixel position (x, y).</summary>
    public delegate float Pattern(double x, double y);

    // Two gratings with periods of 3.2 and 3.6 output pixels (1.6 and 1.8 render pixels at 2x): they
    // alias in any single render-resolution frame and only a jittered accumulation can resolve them.
    public static float Gratings(double x, double y) => (float)(0.5 +
        0.22 * Math.Sin(2 * Math.PI * (x * Math.Cos(0.52) + y * Math.Sin(0.52)) / 3.2) +
        0.22 * Math.Sin(2 * Math.PI * (x * Math.Cos(1.75) + y * Math.Sin(1.75)) / 3.6));

    public static float Rings(double x, double y) => (float)(0.5 + 0.4 * Math.Cos(Math.Sqrt((x - 61) * (x - 61) + (y - 67) * (y - 67)) * 1.9));

    /// <summary>
    /// Halton(2, 3) jitter in render pixels, in [-0.5, 0.5): the sub-pixel offset sequence a temporal
    /// upscaler is fed.
    /// </summary>
    public static (float X, float Y) Jitter(int frame) => ((float)(Halton(frame + 1, 2) - 0.5), (float)(Halton(frame + 1, 3) - 0.5));

    private static double Halton(int index, int radix)
    {
        double result = 0, fraction = 1.0 / radix;
        while (index > 0)
        {
            result += fraction * (index % radix);
            index /= radix;
            fraction /= radix;
        }

        return result;
    }

    /// <summary>
    /// Render pixel (i, j) as the guest's jittered projection draws it, in upstream's convention (the one
    /// its jitter-compensated blit undoes): the raster is displaced by +jitter, so the pixel centre holds
    /// the scene at (i + 0.5 - jitter) render pixels, scaled to output pixels.
    /// </summary>
    public static float RenderSample(Pattern pattern, int i, int j, (float X, float Y) jitter, double scale, (double X, double Y) shift) =>
        pattern((i + 0.5 - jitter.X) * scale - shift.X, (j + 0.5 - jitter.Y) * scale - shift.Y);

    /// <summary>Root-mean-square error of the output's red channel against the pattern at output-pixel centres, inside a border.</summary>
    public static double Error(float[] rgba, uint width, uint height, Pattern pattern, (double X, double Y) shift, int border = 6)
    {
        double sum = 0;
        var count = 0;
        for (var y = border; y < height - border; y++)
        {
            for (var x = border; x < width - border; x++)
            {
                var difference = rgba[(y * width + x) * 4] - pattern(x + 0.5 - shift.X, y + 0.5 - shift.Y);
                sum += difference * difference;
                count++;
            }
        }

        return Math.Sqrt(sum / count);
    }
}
