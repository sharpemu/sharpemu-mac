// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

internal static partial class MetalNative
{
    /// <summary>
    /// Runs a kernel once for each push data, as that many calls of <see cref="TryExecuteWithArgumentBuffer(nint, string, byte[], byte[], Gen5MslArgumentLayout, uint, out byte[], out string, nint, nint)"/>
    /// would: every dispatch has its own copy of the data buffer and its own argument, push, step-report and
    /// pair-lock buffers, so no dispatch sees another's writes. They are encoded into one command buffer that is
    /// waited for once. A test comparing two kernels over thousands of cases otherwise spends nearly all its
    /// time waiting for one single-thread command buffer at a time.
    /// </summary>
    public static bool TryExecuteEachWithArgumentBuffer(
        nint library,
        string entryPoint,
        byte[] bufferContents,
        IReadOnlyList<byte[]> pushes,
        Gen5MslArgumentLayout layout,
        uint threadsPerThreadgroup,
        out byte[][] results,
        out string error,
        IReadOnlyList<(uint Index, uint Value)>? constants = null)
    {
        results = [];
        var pool = objc_autoreleasePoolPush();
        var made = new List<nint>(pushes.Count * 5);
        try
        {
            var pipeline = Pipeline(library, entryPoint, constants, out error);
            if (pipeline == 0)
            {
                return false;
            }

            var queue = SharedQueue.Value;
            if (queue == 0)
            {
                error = "failed to create the command queue";
                return false;
            }

            var dispatches = new (nint Data, nint StepReport, nint PairLocks, nint Arguments, nint Push)[pushes.Count];
            for (var index = 0; index < pushes.Count; index++)
            {
                var data = Made(made, SharedBuffer(bufferContents));
                var stepReport = Made(made, SharedBuffer(new byte[sizeof(uint)]));
                // The zeroed pair-lock table the v2 host binds for every program.
                var pairLocks = Made(made, SharedBuffer(new byte[Gen5MslArgumentLayout.PairLockTableWords * sizeof(uint)]));
                if (data == 0 || stepReport == 0 || pairLocks == 0)
                {
                    error = $"failed to create the buffers of execution {index}";
                    return false;
                }

                var arguments = Made(made, SharedBuffer(FillArguments(layout,
                    SendULong(data, Selector("gpuAddress")), (uint)bufferContents.Length,
                    SendULong(stepReport, Selector("gpuAddress")), SendULong(pairLocks, Selector("gpuAddress")))));
                var push = Made(made, SharedBuffer(pushes[index].Length == 0 ? new byte[4] : pushes[index]));
                if (arguments == 0 || push == 0)
                {
                    error = $"failed to create the argument or push buffer of execution {index}";
                    return false;
                }

                dispatches[index] = (data, stepReport, pairLocks, arguments, push);
            }

            var commandBuffer = Send(queue, Selector("commandBuffer"));
            var encoder = Send(commandBuffer, Selector("computeCommandEncoder"));
            SendVoid(encoder, Selector("setComputePipelineState:"), pipeline);
            var groups = new MtlSize { Width = 1, Height = 1, Depth = 1 };
            var threads = new MtlSize { Width = threadsPerThreadgroup, Height = 1, Depth = 1 };
            foreach (var dispatch in dispatches)
            {
                SendSetBuffer(encoder, Selector("setBuffer:offset:atIndex:"), dispatch.Arguments, 0,
                    (nuint)Gen5MslArgumentLayout.ResourcesBufferIndex);
                SendSetBuffer(encoder, Selector("setBuffer:offset:atIndex:"), dispatch.Push, 0,
                    (nuint)Gen5MslArgumentLayout.PushDataBufferIndex);
                foreach (var resident in (ReadOnlySpan<nint>)[dispatch.Data, dispatch.StepReport, dispatch.PairLocks, SharedTable.Value])
                {
                    SendUseResource(encoder, Selector("useResource:usage:"), resident, ReadWriteUsage);
                }

                SendDispatch(encoder, Selector("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
            }

            SendVoid(encoder, Selector("endEncoding"));
            SendVoid(commandBuffer, Selector("commit"));
            SendVoid(commandBuffer, Selector("waitUntilCompleted"));
            var commandError = Send(commandBuffer, Selector("error"));
            if (commandError != 0)
            {
                error = "GPU execution failed: " + DescribeError(commandError);
                return false;
            }

            var copies = new byte[dispatches.Length][];
            for (var index = 0; index < dispatches.Length; index++)
            {
                var contents = Send(dispatches[index].Data, Selector("contents"));
                if (contents == 0)
                {
                    error = $"buffer contents of execution {index} unavailable after execution";
                    return false;
                }

                copies[index] = new byte[bufferContents.Length];
                Marshal.Copy(contents, copies[index], 0, bufferContents.Length);
            }

            results = copies;
            return true;
        }
        finally
        {
            foreach (var created in made)
            {
                SendVoid(created, Selector("release"));
            }

            objc_autoreleasePoolPop(pool);
        }
    }
}
