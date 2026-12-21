// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A translated vertex program and a translated pixel program from two libraries, linked into one render pipeline the
/// way the render host links them (by user(locnN) name), each with its own buffers bound; the target is read back and
/// the best GPU time (command buffer GPUStartTime to GPUEndTime) of <c>passes</c> timed runs after a warm-up reported.
/// </summary>
internal static partial class MetalNative
{
    public static bool TryRenderLinkedPair(
        nint vertexLibrary,
        string vertexEntryPoint,
        IReadOnlyList<(byte[] Bytes, uint Index)> vertexBuffers,
        nint fragmentLibrary,
        string fragmentEntryPoint,
        IReadOnlyList<(byte[] Bytes, uint Index)> fragmentBuffers,
        uint vertexCount,
        uint width,
        uint height,
        nuint pixelFormat,
        uint passes,
        out byte[] texels,
        out double bestGpuMilliseconds,
        out string error)
    {
        using var scope = new ObjCScope();
        texels = [];
        bestGpuMilliseconds = double.MaxValue;
        error = string.Empty;
        var vertexFunction = scope.Own(Send(vertexLibrary, Selector("newFunctionWithName:"), NsString(vertexEntryPoint)));
        var fragmentFunction = scope.Own(Send(fragmentLibrary, Selector("newFunctionWithName:"), NsString(fragmentEntryPoint)));
        if (vertexFunction == 0 || fragmentFunction == 0)
        {
            error = $"entry points '{vertexEntryPoint}'/'{fragmentEntryPoint}' not both found";
            return false;
        }

        var descriptor = scope.Own(Send(Send(objc_getClass("MTLRenderPipelineDescriptor"), Selector("alloc")), Selector("init")));
        SendVoid(descriptor, Selector("setVertexFunction:"), vertexFunction);
        SendVoid(descriptor, Selector("setFragmentFunction:"), fragmentFunction);
        var attachment = SendIndexed(Send(descriptor, Selector("colorAttachments")), Selector("objectAtIndexedSubscript:"), 0);
        SendInteger(attachment, Selector("setPixelFormat:"), pixelFormat);
        nint nsError = 0;
        var pipeline = scope.Own(SendRenderPipeline(
            Device.Value, Selector("newRenderPipelineStateWithDescriptor:error:"), descriptor, ref nsError));
        if (pipeline == 0)
        {
            error = $"render pipeline creation failed: {DescribeError(nsError)}";
            return false;
        }

        var target = scope.Own(CreateRenderTarget(width, height, pixelFormat: pixelFormat));
        if (target == 0)
        {
            error = "failed to create the render target";
            return false;
        }

        var vertexHandles = vertexBuffers.Select(buffer => (scope.Own(SharedBuffer(buffer.Bytes.Length == 0 ? new byte[4] : buffer.Bytes)), buffer.Index)).ToArray();
        var fragmentHandles = fragmentBuffers.Select(buffer => (scope.Own(SharedBuffer(buffer.Bytes.Length == 0 ? new byte[4] : buffer.Bytes)), buffer.Index)).ToArray();
        var queue = SharedQueue.Value;
        for (var run = 0u; run <= passes; run++)
        {
            var pass = Send(objc_getClass("MTLRenderPassDescriptor"), Selector("renderPassDescriptor"));
            var passAttachment = SendIndexed(Send(pass, Selector("colorAttachments")), Selector("objectAtIndexedSubscript:"), 0);
            SendVoid(passAttachment, Selector("setTexture:"), target);
            SendInteger(passAttachment, Selector("setLoadAction:"), 2); // MTLLoadActionClear
            SendInteger(passAttachment, Selector("setStoreAction:"), 1); // MTLStoreActionStore
            SendClearColor(passAttachment, Selector("setClearColor:"), default);
            var commandBuffer = Send(queue, Selector("commandBuffer"));
            var encoder = Send(commandBuffer, Selector("renderCommandEncoderWithDescriptor:"), pass);
            if (encoder == 0)
            {
                error = "failed to create the render command encoder";
                return false;
            }

            SendVoid(encoder, Selector("setRenderPipelineState:"), pipeline);
            foreach (var (buffer, index) in vertexHandles)
            {
                SendSetBuffer(encoder, Selector("setVertexBuffer:offset:atIndex:"), buffer, 0, index);
            }

            foreach (var (buffer, index) in fragmentHandles)
            {
                SendSetBuffer(encoder, Selector("setFragmentBuffer:offset:atIndex:"), buffer, 0, index);
            }

            SendDrawPrimitives(encoder, Selector("drawPrimitives:vertexStart:vertexCount:"), 3, 0, vertexCount);
            SendVoid(encoder, Selector("endEncoding"));
            SendVoid(commandBuffer, Selector("commit"));
            SendVoid(commandBuffer, Selector("waitUntilCompleted"));
            var commandError = Send(commandBuffer, Selector("error"));
            if (commandError != 0)
            {
                error = "GPU execution failed: " + DescribeError(commandError);
                return false;
            }

            if (run != 0)
            {
                bestGpuMilliseconds = Math.Min(bestGpuMilliseconds,
                    (SendDouble(commandBuffer, Selector("GPUEndTime")) - SendDouble(commandBuffer, Selector("GPUStartTime"))) * 1000.0);
            }
        }

        texels = ReadFloatTexture(target, width, height, 1, 1);
        return true;
    }
}
