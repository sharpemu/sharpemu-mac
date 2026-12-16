// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>Depth textures and comparison samplers for the run-time depth compare tests.</summary>
internal static partial class MetalNative
{
    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendCopyBufferToTexture(nint receiver, nint selector, nint buffer, nuint offset,
        nuint rowBytes, nuint imageBytes, MtlSize size, nint texture, nuint slice, nuint level, MtlOrigin origin);

    /// <summary>A single-level private Depth32Float 2D texture holding the given depths (a depth texture cannot
    /// be shared with the CPU, so the values are copied in by a blit).</summary>
    public static nint CreateDepth32Texture(uint width, uint height, float[] depths)
    {
        var descriptor = Send(Send(objc_getClass("MTLTextureDescriptor"), Selector("alloc")), Selector("init"));
        SendInteger(descriptor, Selector("setPixelFormat:"), Depth32FloatPixelFormat);
        SendInteger(descriptor, Selector("setTextureType:"), 2);
        SendInteger(descriptor, Selector("setWidth:"), width);
        SendInteger(descriptor, Selector("setHeight:"), height);
        SendInteger(descriptor, Selector("setStorageMode:"), 2);
        SendInteger(descriptor, Selector("setUsage:"), 1);
        var texture = Send(Device.Value, Selector("newTextureWithDescriptor:"), descriptor);
        if (texture == 0) throw new InvalidOperationException("Failed to create a Depth32Float fixture texture.");
        var bytes = new byte[depths.Length * sizeof(float)];
        Buffer.BlockCopy(depths, 0, bytes, 0, bytes.Length);
        var source = SharedBuffer(bytes);
        var commandBuffer = Send(SharedQueue.Value, Selector("commandBuffer"));
        var blit = Send(commandBuffer, Selector("blitCommandEncoder"));
        var rowBytes = (nuint)(width * sizeof(float));
        SendCopyBufferToTexture(
            blit,
            Selector("copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:"),
            source, 0, rowBytes, rowBytes * height, new MtlSize { Width = width, Height = height, Depth = 1 }, texture, 0, 0, default);
        SendVoid(blit, Selector("endEncoding"));
        SendVoid(commandBuffer, Selector("commit"));
        SendVoid(commandBuffer, Selector("waitUntilCompleted"));
        if (Send(commandBuffer, Selector("error")) is var failure and not 0)
        {
            throw new InvalidOperationException("Depth fixture upload failed: " + DescribeError(failure));
        }

        return texture;
    }

    /// <summary>A normalized-coordinate, clamp-to-edge sampler with the given min/mag filter (0 nearest, 1 linear)
    /// and MTLCompareFunction (the S# DEPTH_COMPARE_FUNC order), as the host builds a comparison sampler.</summary>
    public static nint CreateCompareSampler(nuint filter, nuint compareFunction)
    {
        var descriptor = Send(Send(objc_getClass("MTLSamplerDescriptor"), Selector("alloc")), Selector("init"));
        SendVoidBool(descriptor, Selector("setSupportArgumentBuffers:"), true);
        SendInteger(descriptor, Selector("setNormalizedCoordinates:"), 1);
        SendInteger(descriptor, Selector("setMinFilter:"), filter);
        SendInteger(descriptor, Selector("setMagFilter:"), filter);
        SendInteger(descriptor, Selector("setCompareFunction:"), compareFunction);
        return Send(Device.Value, Selector("newSamplerStateWithDescriptor:"), descriptor);
    }
}
