// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// Textures of any format with the usage the image cache gives them, the views it makes of them, and a kernel over an
// argument buffer of texture handles (MetalPackedStorageImageTests, MetalImageAtomicExecutionTests,
// MetalNonUniformTextureIndexTests).
internal static partial class MetalNative
{
    // MTLTextureUsage: ShaderRead | ShaderWrite | RenderTarget | PixelFormatView (MetalImageTransfer.UsageOf for a
    // single-sample colour image), and the same with ShaderAtomic (R32Uint, R32Sint, RG32Uint).
    public const nuint CacheUsage = 1 | 2 | 4 | 16;
    public const nuint CacheAtomicUsage = CacheUsage | 32;

    /// <summary>A single-level shared 2D texture of any pixel format and usage, filled from raw bytes.</summary>
    public static nint CreateTexture(nuint pixelFormat, uint width, uint height, uint bytesPerPixel, byte[] bytes, nuint usage)
    {
        var descriptor = Send(Send(objc_getClass("MTLTextureDescriptor"), Selector("alloc")), Selector("init"));
        SendInteger(descriptor, Selector("setPixelFormat:"), pixelFormat);
        SendInteger(descriptor, Selector("setTextureType:"), 2);
        SendInteger(descriptor, Selector("setWidth:"), width);
        SendInteger(descriptor, Selector("setHeight:"), height);
        SendInteger(descriptor, Selector("setStorageMode:"), 0);
        SendInteger(descriptor, Selector("setUsage:"), usage);
        var texture = Send(Device.Value, Selector("newTextureWithDescriptor:"), descriptor);
        if (texture == 0) throw new InvalidOperationException($"Failed to create a pixel format {pixelFormat} texture with usage {usage}.");
        unsafe
        {
            fixed (byte* raw = bytes)
            {
                SendReplace(texture, Selector("replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:"),
                    new MtlRegion { Width = width, Height = height, Depth = 1 }, 0, 0,
                    (nint)raw, width * bytesPerPixel, 0);
            }
        }

        return texture;
    }

    /// <summary>A whole-texture view in another pixel format (newTextureViewWithPixelFormat:), as MetalCachedImage makes it.</summary>
    public static nint NewView(nint texture, nuint pixelFormat)
    {
        var view = Send(texture, Selector("newTextureViewWithPixelFormat:"), (nint)pixelFormat);
        if (view == 0) throw new InvalidOperationException($"Failed to view a texture as pixel format {pixelFormat}.");
        return view;
    }

    /// <summary>
    /// Runs one threadgroup of a kernel whose buffer 0 is an argument buffer of texture handles (gpuResourceID, eight
    /// bytes each, in order) and whose buffer 1 is the result.
    /// </summary>
    public static bool TryRunOverTextureHandles(nint library, string entryPoint, IReadOnlyList<nint> textures, int resultBytes,
        uint threads, out byte[] result, out string error)
    {
        var handles = new byte[Math.Max(textures.Count * 8, 8)];
        for (var index = 0; index < textures.Count; index++)
        {
            BitConverter.TryWriteBytes(handles.AsSpan(index * 8), SendULong(textures[index], Selector("gpuResourceID")));
        }

        var argumentBuffer = SharedBuffer(handles);
        var resultBuffer = SharedBuffer(new byte[resultBytes]);
        return RunKernel(library, entryPoint, [(argumentBuffer, 0), (resultBuffer, 1)], [resultBuffer, .. textures],
            threads, resultBuffer, resultBytes, out result, out error);
    }
}
