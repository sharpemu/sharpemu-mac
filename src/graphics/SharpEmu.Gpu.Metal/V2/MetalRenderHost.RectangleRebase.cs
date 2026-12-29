// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// An indexed indirect rectangle list whose counts the GPU has yet to write, drawn without
/// reading them on the CPU.
/// </summary>
/// <remarks>
/// <para>
/// A rectangle list draws two triangles per rectangle (DrawRectangles), so its vertex count is
/// twice the index count's whole rectangles, which Metal cannot read from the guest's argument
/// record (indexCount, instanceCount, firstIndex, vertexOffset, firstInstance), and the program
/// takes the record's first index and vertex offset from a block the CPU writes.
/// Reading the record on the CPU waits for the queue to drain: Black Myth: Wukong draws ~50 of
/// these a frame from counts a compute pass has just written, mostly empty, and its GPU worker
/// spent ~24% of its time in that one wait a frame.
/// </para>
/// <para>
/// So the pass builds the draw itself. A vertex function with rasterization off is
/// launched as a point draw from the record: Metal reads it as (vertexCount, instanceCount,
/// vertexStart, baseInstance), so there is one invocation per index from vertex firstIndex,
/// with the vertex offset for the base instance. Each writes its index plus the vertex offset
/// as a 32-bit index, and the first writes MTLDrawPrimitivesIndirectArguments
/// (6 * (indexCount / 3), instanceCount, 0, firstInstance). After a vertex-to-vertex buffer barrier,
/// the rectangle draw reads both. A draw the GPU gave no indices or instances
/// leaves the arguments as the CPU cleared them, so it draws nothing. Nothing ends the pass.
/// </para>
/// <para>
/// Measured on an M5 Pro: inside one pass, with and without multisampling and under the Metal
/// validation layer, the second draw's indirect arguments and index reads see the
/// rasterization-off draw's stores behind the barrier, over 1500 draws of random counts,
/// first indices, vertex offsets and instance counts. The pipeline names no attachment, and
/// the validation layer accepts it in any pass.
/// SHARPEMU_METAL_V2_RECT_INDIRECT_GPU=0 reads the record on the CPU as before.
/// </para>
/// </remarks>
internal sealed partial class MetalRenderHost
{
    internal static readonly bool IndexedRectanglesOnGpu =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_RECT_INDIRECT_GPU") != "0";

    // The vertex-stage slots the rebase draw uses: record, guest indices, rebased indices,
    // draw arguments and its block. The rectangle draw rebinds the last two as its own index
    // and draw-block slots; a rectangle list's vertex buffers stay below the first.
    internal const int RectangleRebaseFirstSlot = 26;
    private const int RebaseRecordSlot = 26;
    private const int RebaseIndexSlot = 27;
    private const int RebaseIndicesOutSlot = 28;
    private const int RebaseArgumentsSlot = 29;
    private const int RebaseBlockSlot = 30;

    // Indices are made for at most this many of the guest's (4 MiB of ring a draw); a draw
    // whose bound index range is larger, or unbounded, is read on the CPU.
    private const uint MaxRectangleRebaseIndices = 1u << 20;

    private const string RectangleRebaseFunction = "sharpemu_rect_rebase";

    // The rectangle draw's Gen5RectDraw follows its arguments in the same allocation, at
    // this dword, where the rebase draw writes its base vertex.
    private const uint RebaseRectDrawWord = 8;

    private const string RectangleRebaseSource = """
        #include <metal_stdlib>
        using namespace metal;

        constant uint RectDrawWord = 8u;

        struct SharpEmuRectRebase
        {
            uint index_limit;
            uint index_type;
            uint index_start;
        };

        vertex void sharpemu_rect_rebase(
            uint vertex_id [[vertex_id]],
            uint instance_id [[instance_id]],
            uint base_instance [[base_instance]],
            device const uint* record [[buffer(26)]],
            device const uint* indices [[buffer(27)]],
            device uint* rebased_indices [[buffer(28)]],
            device uint* draw_arguments [[buffer(29)]],
            constant SharpEmuRectRebase& draw [[buffer(30)]])
        {
            if (instance_id != base_instance)
            {
                return;
            }

            const uint count = min(record[0], draw.index_limit);
            const uint local = vertex_id - record[2];
            if (local >= count)
            {
                return;
            }

            const uint at = vertex_id + draw.index_start;
            const uint index = draw.index_type == 1u
                ? (indices[at >> 1u] >> ((at & 1u) * 16u)) & 0xFFFFu
                : indices[at];
            rebased_indices[local] = index + base_instance;
            if (local == 0u)
            {
                draw_arguments[0] = (count / 3u) * 6u;
                draw_arguments[1] = record[1];
                draw_arguments[2] = 0u;
                draw_arguments[3] = record[4];
                // Gen5RectDraw's base_vertex: the rebased indices carry the vertex offset, so
                // the rectangle draw's block has none, and the program's base vertex comes here.
                draw_arguments[RectDrawWord + 4u] = base_instance;
            }
        }
        """;


    private nint _rectangleRebasePipeline;
    private uint _rectangleRebaseLimit;

    /// <summary>
    /// Whether an indexed indirect rectangle list keeps its counts on the GPU: when pending GPU
    /// work writes the record (otherwise reading it costs no drain, and a draw the CPU finds
    /// empty is left out whole) and its bound index range is small enough to rebase.
    /// </summary>
    public bool TakesIndirectIndexedRectangleListArguments(
        VertexInputInfo vertexInput, ulong argumentsAddress, ulong argumentsSize, uint indexLimit) =>
        IndexedRectanglesOnGpu && indexLimit <= MaxRectangleRebaseIndices &&
        TakesLaunchArguments(argumentsAddress, argumentsSize);

    private void DrawRectanglesIndexedIndirect(MetalPipelineEntry entry, BufferBinding arguments)
    {
        var limit = _rectangleRebaseLimit;
        if (limit > MaxRectangleRebaseIndices)
        {
            throw Fatal($"An indirect rectangle list reached the rebase with an index range too large for it: limit={limit}.");
        }

        var rebasedIndices = _guestMemory.Allocate(Math.Max(limit, 1u) * (ulong)sizeof(uint), 256, out _);
        var drawArguments = _guestMemory.Allocate(
            (RebaseRectDrawWord * 4u) + Gen5MslRectangleList.DrawInfoByteSize, 256, out var drawArgumentBytes);
        if (!rebasedIndices.IsValid || !drawArguments.IsValid)
        {
            throw Fatal($"An indirect rectangle list has no ring space for its indices: limit={limit}.");
        }

        drawArgumentBytes.Clear();
        // The rectangle draw's block: a 32-bit indexed draw from index 0 with no vertex offset
        // (the rebased indices carry it); the rebase draw fills in base_vertex.
        var rectDraw = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(drawArgumentBytes)
            .Slice((int)RebaseRectDrawWord, (int)(Gen5MslRectangleList.DrawInfoByteSize / sizeof(uint)));
        rectDraw[2] = 2;
        var rebase = RectangleRebasePipeline();
        _renderEncoder.SetRenderPipelineState(rebase);
        _boundRenderState = rebase;
        _renderEncoder.SetBuffer(MetalStage.Vertex, (nint)arguments.Handle, (nuint)arguments.Offset, RebaseRecordSlot);
        var stream = IndexStream();
        _renderEncoder.SetBuffer(MetalStage.Vertex, _indexBuffer, stream.Offset, RebaseIndexSlot);
        _renderEncoder.SetBuffer(MetalStage.Vertex, rebasedIndices.Buffer, (nuint)rebasedIndices.Offset, RebaseIndicesOutSlot);
        _renderEncoder.SetBuffer(MetalStage.Vertex, drawArguments.Buffer, (nuint)drawArguments.Offset, RebaseArgumentsSlot);
        Span<uint> block = [limit, _indexType == Mtl.IndexTypeUInt32 ? 2u : 1u, stream.Start];
        unsafe
        {
            fixed (uint* words = block)
            {
                _renderEncoder.SetBytes(MetalStage.Vertex, (nint)words, (nuint)(block.Length * sizeof(uint)), RebaseBlockSlot);
            }
        }

        for (var slot = RectangleRebaseFirstSlot; slot <= RebaseBlockSlot; slot++)
        {
            _boundVertexBuffers[slot - VertexBufferSlotBase] = -1;
        }

        _renderEncoder.DrawIndirect(Mtl.PrimitivePoint, (nint)arguments.Handle, (nuint)arguments.Offset);
        _renderEncoder.MemoryBarrier(Mtl.BarrierScopeBuffers, Mtl.RenderStageVertex, Mtl.RenderStageVertex);

        // The rectangle draw: DrawRectangles' bindings for a 32-bit indexed draw from index 0
        // with no vertex offset, the rebased indices as its index buffer.
        _renderEncoder.SetRenderPipelineState(entry.State);
        _boundRenderState = entry.State;
        _renderEncoder.SetBuffer(MetalStage.Vertex, drawArguments.Buffer,
            (nuint)drawArguments.Offset + (RebaseRectDrawWord * 4u),
            Gen5MslRectangleList.DrawInfoBufferIndex);

        _renderEncoder.SetBuffer(MetalStage.Vertex, rebasedIndices.Buffer,
            (nuint)rebasedIndices.Offset,
            Gen5MslRectangleList.IndexBufferIndex);
        _renderEncoder.DrawIndirect(Mtl.PrimitiveTriangle, drawArguments.Buffer, (nuint)drawArguments.Offset);
        Interlocked.Increment(ref _indirectGpuDraws);
        Interlocked.Increment(ref _indirectRectangleDraws);
    }

    private nint RectangleRebasePipeline()
    {
        if (_rectangleRebasePipeline != 0)
        {
            return _rectangleRebasePipeline;
        }

        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            var options = MetalNative.Send(
                MetalNative.Send(MetalNative.Class("MTLCompileOptions"), MetalNative.Selector("alloc")),
                MetalNative.Selector("init"));
            MetalNative.ApplyMslCompileOptions(options);
            nint error = 0;
            var library = MetalCompilerService.Send(
                _device, MetalNative.Selector("newLibraryWithSource:options:error:"),
                MetalNative.NsString(RectangleRebaseSource), options, ref error);
            MetalNative.SendVoid(options, SelRelease);
            if (library == 0)
            {
                throw Fatal($"The rectangle rebase function did not compile: {MetalNative.DescribeError(error)}.");
            }

            var function = MetalNative.Send(
                library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString(RectangleRebaseFunction));
            MetalNative.SendVoid(library, SelRelease);
            if (function == 0)
            {
                throw Fatal("The rectangle rebase function is missing.");
            }

            var descriptor = MetalNative.Send(
                MetalNative.Send(MetalNative.Class("MTLRenderPipelineDescriptor"), MetalNative.Selector("alloc")),
                MetalNative.Selector("init"));
            MetalNative.SendVoid(descriptor, MetalNative.Selector("setVertexFunction:"), function);
            MetalNative.SendVoidBool(descriptor, MetalNative.Selector("setRasterizationEnabled:"), false);
            error = 0;
            var pipeline = MetalCompilerService.Send(
                _device, MetalNative.Selector("newRenderPipelineStateWithDescriptor:error:"), descriptor, ref error);
            MetalNative.SendVoid(descriptor, SelRelease);
            MetalNative.SendVoid(function, SelRelease);
            if (pipeline == 0)
            {
                throw Fatal($"The rectangle rebase pipeline did not build: {MetalNative.DescribeError(error)}.");
            }

            _rectangleRebasePipeline = pipeline;
            return pipeline;
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }
}
