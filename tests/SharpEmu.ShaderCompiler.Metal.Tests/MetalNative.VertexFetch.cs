// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>A vertex function that stores what it was given, without a rasterizer behind it.</summary>
internal static partial class MetalNative
{
    /// <summary>
    /// Draws <paramref name="count"/> points through <paramref name="entryPoint"/> and returns the four words each stored
    /// at buffer 3: one instance of <paramref name="count"/> vertices, or as many instances of one vertex when
    /// <paramref name="attribute"/> is stepped per instance. The vertex bytes are bound at the attribute's slot (2), and
    /// <paramref name="attribute"/>, when given, is in the pipeline's vertex descriptor.
    /// </summary>
    public static bool TryStoreVertices(
        nint library, string entryPoint, Gen5MslVertexAttribute? attribute, byte[] vertices, uint offset, int count,
        out uint[] words, out string error, bool perInstance = false)
    {
        using var scope = new ObjCScope();
        words = [];
        error = string.Empty;
        var function = scope.Own(Send(library, Selector("newFunctionWithName:"), NsString(entryPoint)));
        var descriptor = scope.Own(Send(Send(objc_getClass("MTLRenderPipelineDescriptor"), Selector("alloc")), Selector("init")));
        SendVoid(descriptor, Selector("setVertexFunction:"), function);
        SendInteger(descriptor, Selector("setRasterizationEnabled:"), 0);
        SendInteger(SendIndexed(Send(descriptor, Selector("colorAttachments")), Selector("objectAtIndexedSubscript:"), 0),
            Selector("setPixelFormat:"), ColorPixelFormat);
        if (attribute is { } described)
        {
            var layoutDescriptor = scope.Own(Send(Send(objc_getClass("MTLVertexDescriptor"), Selector("alloc")), Selector("init")));
            var entry = SendIndexed(Send(layoutDescriptor, Selector("attributes")), Selector("objectAtIndexedSubscript:"), described.Location);
            SendInteger(entry, Selector("setFormat:"), described.Format);
            SendInteger(entry, Selector("setOffset:"), described.Offset);
            SendInteger(entry, Selector("setBufferIndex:"), described.BufferSlot);
            var layout = SendIndexed(Send(layoutDescriptor, Selector("layouts")), Selector("objectAtIndexedSubscript:"), described.BufferSlot);
            // As the backend writes them: per vertex 1, per instance 2, constant 0 with a step rate of 0.
            SendInteger(layout, Selector("setStride:"), described.Stride == 0 ? 32u : described.Stride);
            SendInteger(layout, Selector("setStepFunction:"), described.Stride == 0 ? 0u : described.PerInstance ? 2u : 1u);
            if (described.Stride == 0)
            {
                SendInteger(layout, Selector("setStepRate:"), 0);
            }

            SendVoid(descriptor, Selector("setVertexDescriptor:"), layoutDescriptor);
        }

        nint nsError = 0;
        var pipeline = scope.Own(Send(Device.Value, Selector("newRenderPipelineStateWithDescriptor:error:"), descriptor, ref nsError));
        if (pipeline == 0)
        {
            error = $"render pipeline creation failed: {DescribeError(nsError)}";
            return false;
        }

        var textureDescriptor = scope.Own(Send(Send(objc_getClass("MTLTextureDescriptor"), Selector("alloc")), Selector("init")));
        SendInteger(textureDescriptor, Selector("setPixelFormat:"), ColorPixelFormat);
        SendInteger(textureDescriptor, Selector("setWidth:"), 1);
        SendInteger(textureDescriptor, Selector("setHeight:"), 1);
        SendInteger(textureDescriptor, Selector("setUsage:"), 4); // RenderTarget
        SendInteger(textureDescriptor, Selector("setStorageMode:"), 2); // Private
        var target = scope.Own(Send(Device.Value, Selector("newTextureWithDescriptor:"), textureDescriptor));
        var pass = Send(objc_getClass("MTLRenderPassDescriptor"), Selector("renderPassDescriptor"));
        SendVoid(SendIndexed(Send(pass, Selector("colorAttachments")), Selector("objectAtIndexedSubscript:"), 0), Selector("setTexture:"), target);

        var results = scope.Own(SharedBuffer(new byte[count * 16]));
        var commandBuffer = Send(SharedQueue.Value, Selector("commandBuffer"));
        var encoder = Send(commandBuffer, Selector("renderCommandEncoderWithDescriptor:"), pass);
        SendVoid(encoder, Selector("setRenderPipelineState:"), pipeline);
        SendSetBuffer(encoder, Selector("setVertexBuffer:offset:atIndex:"), scope.Own(SharedBuffer(vertices)), offset, 2);
        SendSetBuffer(encoder, Selector("setVertexBuffer:offset:atIndex:"), results, 0, 3);
        SendDrawPrimitivesBaseInstance(encoder, Selector("drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:"),
            0, 0, perInstance ? 1 : (nuint)count, perInstance ? (nuint)count : 1, 0);
        SendVoid(encoder, Selector("endEncoding"));
        SendVoid(commandBuffer, Selector("commit"));
        SendVoid(commandBuffer, Selector("waitUntilCompleted"));
        if (Send(commandBuffer, Selector("error")) is not 0 and var commandError)
        {
            error = "GPU execution failed: " + DescribeError(commandError);
            return false;
        }

        words = ReadWords(results, count * 4);
        return true;
    }
}
