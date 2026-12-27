// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// What a compute pipeline the compiler service cannot build turns into, after <see cref="MetalCompilerService"/> has
/// tried it alone: an empty kernel. Its dispatches write nothing, and the title keeps running instead of aborting (AI LIMIT
/// hit this in game on compute 0x78D69BF917444167 with about 5.9 GB of GPU allocations). A render pipeline has no such
/// stand-in. Set SHARPEMU_METAL_V2_COMPILER_FAILURE_FATAL=1 to keep the old fatal.
/// </summary>
internal sealed partial class MetalRenderHost
{
    private static readonly bool CompilerFailureFatal =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_COMPILER_FAILURE_FATAL") == "1";

    private const string EmptyKernelSource = "#include <metal_stdlib>\nkernel void sharpemu_empty_kernel() {}\n";

    private readonly object _emptyKernelGate = new();
    private nint _emptyKernelFunction;
    private int _emptyKernelPipelines;

    /// <summary>
    /// The empty kernel for a compute pipeline the compiler service kept going away from, or 0 when the failure is a
    /// different kind, with <c>SHARPEMU_METAL_V2_COMPILER_FAILURE_FATAL=1</c>, or without <paramref name="emptyKernel"/>
    /// (a buffer-word variant, whose generic pipeline computes the same).
    /// </summary>
    private nint RecoverComputePipelineState(ulong hash, nint error, bool emptyKernel = true)
    {
        if (!emptyKernel || CompilerFailureFatal || error == 0 || !MetalCompilerService.IsFailure(MetalNative.DescribeError(error)))
        {
            return 0;
        }

        var state = NewEmptyComputePipelineState();
        if (state != 0)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][ERROR] compute pipeline 0x{hash:X16} could not be built ({MetalNative.DescribeError(error)}); " +
                $"its dispatches run an empty kernel and write nothing (empty pipelines so far: " +
                $"{Interlocked.Increment(ref _emptyKernelPipelines)}). " +
                "Set SHARPEMU_METAL_V2_COMPILER_FAILURE_FATAL=1 to stop here instead.");
        }

        return state;
    }

    // A new, owned pipeline state for an empty kernel. The function is compiled once per host and
    // kept, but each caller gets its own state, so every pipeline entry releases only its own.
    private nint NewEmptyComputePipelineState()
    {
        nint function;
        lock (_emptyKernelGate)
        {
            if (_emptyKernelFunction == 0)
            {
                var options = MetalNative.Send(
                    MetalNative.Send(MetalNative.Class("MTLCompileOptions"), MetalNative.Selector("alloc")),
                    MetalNative.Selector("init"));
                nint libraryError = 0;
                var library = MetalCompilerService.Send(
                    _device,
                    MetalNative.Selector("newLibraryWithSource:options:error:"),
                    MetalNative.NsString(EmptyKernelSource),
                    options,
                    ref libraryError);
                MetalNative.SendVoid(options, SelRelease);
                if (library == 0)
                {
                    return 0;
                }

                _emptyKernelFunction = MetalNative.Send(
                    library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString("sharpemu_empty_kernel"));
                MetalNative.SendVoid(library, SelRelease);
            }

            function = _emptyKernelFunction;
        }

        if (function == 0)
        {
            return 0;
        }

        nint error = 0;
        return MetalCompilerService.Send(_device, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), function, ref error);
    }
}
