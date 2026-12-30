// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

internal static partial class MetalNative
{
    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    private static partial void SendUseResourceStages(nint receiver, nint selector, nint resource, nuint usage, nuint stages);

    /// <summary>Draws triangles with a translated pixel program that reads its resources through its argument buffer: every
    /// buffer field points at one buffer of <paramref name="bufferContents"/>, which comes back as the draw left it, every
    /// texture field at <paramref name="texture"/>. The vertex function reads the positions from buffer 0.</summary>
    public static bool TryRenderPixelProgram(
        nint library,
        string vertexEntryPoint,
        Gen5MslShader shader,
        float[] positions,
        uint size,
        nuint pixelFormat,
        byte[] bufferContents,
        nint texture,
        nint sampler,
        out byte[] texels,
        out byte[] buffer,
        out string error)
    {
        using var scope = new ObjCScope();
        texels = [];
        buffer = [];
        var data = scope.Own(SharedBuffer(bufferContents));
        var stepReport = scope.Own(SharedBuffer(new byte[sizeof(uint)]));
        var pairLocks = scope.Own(SharedBuffer(new byte[Gen5MslArgumentLayout.PairLockTableWords * sizeof(uint)]));
        var arguments = scope.Own(SharedBuffer(FillArguments(
            shader.ArgumentLayout!, SendULong(data, Selector("gpuAddress")), (uint)bufferContents.Length,
            SendULong(stepReport, Selector("gpuAddress")), SendULong(pairLocks, Selector("gpuAddress")), texture, sampler)));
        var push = scope.Own(SharedBuffer(new byte[4096]));
        var vertices = scope.Own(SharedBuffer(MemoryMarshal.AsBytes(positions.AsSpan()).ToArray()));

        var descriptor = scope.Own(Send(
            Send(objc_getClass("MTLRenderPipelineDescriptor"), Selector("alloc")), Selector("init")));
        SendVoid(descriptor, Selector("setVertexFunction:"),
            scope.Own(Send(library, Selector("newFunctionWithName:"), NsString(vertexEntryPoint))));
        SendVoid(descriptor, Selector("setFragmentFunction:"),
            scope.Own(Send(library, Selector("newFunctionWithName:"), NsString(shader.EntryPoint))));
        SendInteger(SendIndexed(Send(descriptor, Selector("colorAttachments")), Selector("objectAtIndexedSubscript:"), 0),
            Selector("setPixelFormat:"), pixelFormat);
        nint nsError = 0;
        var pipeline = scope.Own(SendRenderPipeline(
            Device.Value, Selector("newRenderPipelineStateWithDescriptor:error:"), descriptor, ref nsError));
        var target = scope.Own(CreateRenderTarget(size, size, pixelFormat: pixelFormat));
        if (pipeline == 0 || target == 0)
        {
            error = $"no render pipeline or target: {DescribeError(nsError)}";
            return false;
        }

        var pass = Send(objc_getClass("MTLRenderPassDescriptor"), Selector("renderPassDescriptor"));
        var attachment = SendIndexed(Send(pass, Selector("colorAttachments")), Selector("objectAtIndexedSubscript:"), 0);
        SendVoid(attachment, Selector("setTexture:"), target);
        SendInteger(attachment, Selector("setLoadAction:"), 2); // MTLLoadActionClear
        SendInteger(attachment, Selector("setStoreAction:"), 1); // MTLStoreActionStore
        SendClearColor(attachment, Selector("setClearColor:"), default);

        var commandBuffer = Send(SharedQueue.Value, Selector("commandBuffer"));
        var encoder = Send(commandBuffer, Selector("renderCommandEncoderWithDescriptor:"), pass);
        SendVoid(encoder, Selector("setRenderPipelineState:"), pipeline);
        SendSetBuffer(encoder, Selector("setVertexBuffer:offset:atIndex:"), vertices, 0, 0);
        SendSetBuffer(encoder, Selector("setFragmentBuffer:offset:atIndex:"), arguments, 0, (nuint)Gen5MslArgumentLayout.ResourcesBufferIndex);
        SendSetBuffer(encoder, Selector("setFragmentBuffer:offset:atIndex:"), push, 0, (nuint)Gen5MslArgumentLayout.PushDataBufferIndex);
        foreach (var resident in new[] { data, stepReport, pairLocks, SharedTable.Value })
        {
            // MTLResourceUsageRead | Write, MTLRenderStageFragment.
            SendUseResourceStages(encoder, Selector("useResource:usage:stages:"), resident, 3, 2);
        }

        SendUseResourceStages(encoder, Selector("useResource:usage:stages:"), texture, 1, 2);
        SendDrawPrimitives(encoder, Selector("drawPrimitives:vertexStart:vertexCount:"), 3, 0, (nuint)(positions.Length / 2));
        SendVoid(encoder, Selector("endEncoding"));
        SendVoid(commandBuffer, Selector("commit"));
        SendVoid(commandBuffer, Selector("waitUntilCompleted"));
        if (Send(commandBuffer, Selector("error")) is var failure && failure != 0)
        {
            error = "GPU execution failed: " + DescribeError(failure);
            return false;
        }

        texels = ReadFloatTexture(target, size, size, 1, 1);
        buffer = ReadSharedBuffer(data, bufferContents.Length);
        error = string.Empty;
        return true;
    }
}
