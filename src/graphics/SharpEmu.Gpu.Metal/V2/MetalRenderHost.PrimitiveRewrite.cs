// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

// Last-provoking-vertex and point polygon mode draws (MetalPrimitiveRewrite): the draw's vertex order is rewritten on the
// command thread into a transient list of 32-bit indices, drawn indexed with the rewritten primitive.
internal sealed partial class MetalRenderHost
{
    private static readonly nint SelRewriteIndexContents = MetalNative.Selector("contents");
    private long _rewrittenDraws;
    private long _unrewrittenDraws;
    private static long _unrewrittenPointPipelines;
    private static long _pointModeCulledPipelines;
    private static long _unsquarePointDraws;
    private static long _pointPipelinesWithoutSize;

    /// <summary>Point polygon mode pipelines the rewrite cannot draw as points (mesh, rectangle, fan or patch topologies).</summary>
    internal static long UnrewrittenPointPipelines => Interlocked.Read(ref _unrewrittenPointPipelines);

    /// <summary>Point polygon mode pipelines that cull faces, which Metal's points cannot honour.</summary>
    internal static long PointModeCulledPipelines => Interlocked.Read(ref _pointModeCulledPipelines);

    /// <summary>Point draws whose PA_SU_POINT_SIZE width and height differ; Metal points are square (the width is drawn).</summary>
    internal static long UnsquarePointDraws => Interlocked.Read(ref _unsquarePointDraws);

    /// <summary>Point pipelines drawn by a program the point form does not cover (mesh, rectangle or domain programs) that
    /// exports no point size: Apple GPUs draw nothing for them.</summary>
    internal static long PointPipelinesWithoutSize => Interlocked.Read(ref _pointPipelinesWithoutSize);

    /// <summary>Draws whose vertex order was rewritten (last provoking vertex, point polygon mode).</summary>
    internal long RewrittenDraws => Interlocked.Read(ref _rewrittenDraws);

    /// <summary>
    /// Draws that needed a rewrite and drew in Metal's own vertex order. Unreachable: the executor decides from the draw's
    /// resolved pixel program (RenderExecutor.ResolvedDrawRoutesForVertexOrderRewrite, a superset of this host's
    /// Gen5MslPixelVertexOrder) whether a draw needs one, and hands such a draw its indirect arguments read on the CPU and,
    /// when GPU work may still write them, its indices as host data read in stream order. An indirect draw that its
    /// remembered pixel answer left on the GPU (RenderExecutor.PixelReadsVertexOrder, stale when code read raw at the
    /// address changed) is started again on the CPU path once its program is resolved, before anything of it is recorded.
    /// So an indirect draw or a guest index range recorded GPU work may still write does not get here with such a pipeline.
    /// Kept, with its warning, so a path that breaks that is seen. Mesh pipelines (ordered by the shared recorder,
    /// MeshIndexAssembly) and rectangle lists (corners made by the host) are not rewritten and not counted.
    /// </summary>
    internal long UnrewrittenDraws => Interlocked.Read(ref _unrewrittenDraws);

    /// <summary>
    /// SupportsLastProvokingVertex: Metal's provoking vertex is fixed (the first), so the shared validation's refusal is
    /// lifted only because the draws of such a pipeline are rewritten (MetalPrimitiveRewrite.LastProvoking).
    /// </summary>
    bool SharpEmu.Libs.Gpu.Rendering.IRenderHost.SupportsLastProvokingVertex => true;

    /// <summary>The rewrite reads counts and indices on the CPU as the draw is encoded (RenderExecutor.RoutesForVertexOrderRewrite).</summary>
    bool SharpEmu.Libs.Gpu.Rendering.IRenderHost.RewritesVertexOrderOnCpu => true;

    private long _rewriteCpuReads;
    private long _rewriteCpuWaits;
    private long _rewriteCpuReadsTotal;
    private long _rewriteCpuWaitsTotal;

    /// <summary>CPU reads of counts or indices the executor made for the rewrite (indirect records, GPU-written index
    /// ranges), since the host was made. An indirect record read for the rewrite is counted here only, not in
    /// indirect_cpu/indirect_cpu_waits (RenderExecutor.NoteCpuArgumentsRead).</summary>
    internal long RewriteCpuReads => Interlocked.Read(ref _rewriteCpuReadsTotal);

    /// <summary>Of those, the reads of bytes recorded GPU work still wrote: each waited for it (a flush and a queue drain,
    /// which also ends the open render pass).</summary>
    internal long RewriteCpuWaits => Interlocked.Read(ref _rewriteCpuWaitsTotal);

    bool SharpEmu.Libs.Gpu.Rendering.IRenderHost.NoteVertexOrderRead(ulong address, ulong size, bool indirect)
    {
        var pending = HasPendingGpuWrite(address, size);
        if (indirect || pending)
        {
            Interlocked.Increment(ref _rewriteCpuReads);
            Interlocked.Increment(ref _rewriteCpuReadsTotal);
        }

        if (pending)
        {
            Interlocked.Increment(ref _rewriteCpuWaits);
            Interlocked.Increment(ref _rewriteCpuWaitsTotal);
        }

        return pending;
    }

    /// <summary>The rewrite counters of the PERF line: reads and waits reported and reset, unrewritten draws since start
    /// (0 unless a path misses the executor's routing).</summary>
    internal string TakeRewriteCounters() =>
        $"rewrite_cpu_reads={Interlocked.Exchange(ref _rewriteCpuReads, 0)} " +
        $"rewrite_cpu_waits={Interlocked.Exchange(ref _rewriteCpuWaits, 0)} " +
        $"unrewritten_draws={UnrewrittenDraws}";

    // The rewrite a pipeline's draws take. Point polygon mode draws each triangle's vertices as points (the pipeline's
    // vertex function is then the point form, which writes [[point_size]]: UsesPointForm); last provoking vertex rotates
    // each primitive. A point has one vertex, so point mode needs no provoking-vertex rotation as well. The rotation only
    // shows through a pixel program that reads a flat, per-vertex or barycentric input (pixelReadsVertexOrder,
    // Gen5MslPixelVertexOrder): without one (no pixel program, a depth-only or shadow draw, smooth inputs only) the draw is
    // drawn as it is, so the executor leaves its counts and indices on the GPU (RenderExecutor.RoutesForVertexOrderRewrite).
    internal static byte PrimitiveRewriteOf(PipelineStaticParameters parameters, bool meshOrRectangles, bool pixelReadsVertexOrder)
    {
        if (parameters.PolygonMode == GpuPolygonMode.Point)
        {
            // The shared resolver gives point mode to triangle topologies only (ShaderPipelineCache.ResolvePolygonMode).
            if (meshOrRectangles || !MetalPrimitiveRewrite.Applies(MetalPrimitiveRewrite.TriangleVertexPoints, parameters.Topology))
            {
                Interlocked.Increment(ref _unrewrittenPointPipelines);
                MetalV2Diagnostics.WarnOnce(
                    "point-polygon-mode-unrewritable",
                    $"A pipeline in point polygon mode draws topology {parameters.Topology}" +
                    (meshOrRectangles ? " through a mesh or rectangle-list program" : string.Empty) +
                    ", which the point rewrite does not cover: its triangles are filled (counted in unrewritten_point_pipelines).");
            }
            else
            {
                if (parameters.CullFront || parameters.CullBack)
                {
                    // The guest culls a triangle before drawing its vertices; Metal does not cull points, and the facing
                    // of a triangle is known only after its vertices are transformed.
                    Interlocked.Increment(ref _pointModeCulledPipelines);
                    MetalV2Diagnostics.WarnOnce(
                        "point-polygon-mode-cull",
                        $"A pipeline in point polygon mode culls faces (front={parameters.CullFront} back={parameters.CullBack}): " +
                        "the vertices of culled triangles are drawn as well (counted in point_mode_culled_pipelines).");
                }

                return MetalPrimitiveRewrite.TriangleVertexPoints;
            }
        }

        // A mesh pipeline's vertices are already put in last-provoking order by the shared recorder
        // (MeshIndexAssembly.ExpandTriangles), and a rectangle list's corners are generated by the host.
        if (PipelineStaticParameters.ProvokingVertexLastOf(parameters) && !meshOrRectangles && pixelReadsVertexOrder)
        {
            return MetalPrimitiveRewrite.LastProvoking;
        }

        return MetalPrimitiveRewrite.None;
    }

    // The point-size block of a point-form pipeline's draw (Gen5MslPointSize): PA_SU_POINT_SIZE for a program that exports
    // no size, PA_SU_POINT_MINMAX for one that does. On every draw, from the draw's dynamic state.
    private unsafe void BindPointState(in DynamicDrawState state)
    {
        if (state.PointWidth != state.PointHeight)
        {
            Interlocked.Increment(ref _unsquarePointDraws);
            MetalV2Diagnostics.WarnOnce(
                "point-size-unsquare",
                $"PA_SU_POINT_SIZE asks for {state.PointWidth}x{state.PointHeight}-pixel points; Metal points are square, " +
                "so they are drawn as wide as the width (counted in unsquare_point_draws).");
        }

        var block = stackalloc float[4];
        block[0] = state.PointWidth;
        block[1] = state.PointSizeMin;
        block[2] = state.PointSizeMax;
        block[3] = 0f;
        MetalV2Native.SendSetBytes(_renderEncoder, SelSetVertexBytes, (nint)block, Gen5MslPointSize.PointStateByteSize,
            Gen5MslPointSize.PointStateBufferIndex);
        _encodeVerify?.NoteBytes(MetalGraphicsBindingStage.Vertex, Gen5MslPointSize.PointStateBufferIndex);
        // A vertex-buffer slot another pipeline may use (a point pipeline binds at most 28 buffers); forget it.
        _boundVertexBuffers[Gen5MslPointSize.PointStateBufferIndex - VertexBufferSlotBase] = -1;
    }

    private bool RewritesDraw(MetalPipelineEntry entry) =>
        entry.Rewrite != MetalPrimitiveRewrite.None && MetalPrimitiveRewrite.Applies(entry.Rewrite, entry.Topology);

    private void NoteUnrewrittenIndirectDraw(MetalPipelineEntry entry)
    {
        Interlocked.Increment(ref _unrewrittenDraws);
        MetalV2Diagnostics.WarnOnce(
            "primitive-rewrite-indirect",
            $"An indirect draw of topology {entry.Topology} needs its vertex order rewritten (rewrite {entry.Rewrite}) but reached " +
            "the host with its counts in GPU memory, which RenderExecutor.RoutesForVertexOrderRewrite should have prevented: " +
            "it draws with Metal's own order (counted in unrewritten_draws).");
    }

    // A direct draw of a rewriting pipeline: count vertices (or indices from firstIndexOrVertex of the bound index buffer).
    // The indices are read on the CPU as the draw is encoded. The executor hands such a draw its indices as host data read
    // in stream order when GPU work may still write them (RoutesForVertexOrderRewrite), so a guest index range recorded GPU work may still write does not reach
    // here; one that did would be refused (counted, drawn unrewritten by the caller): false.
    private unsafe bool DrawRewritten(MetalPipelineEntry entry, bool indexed, uint count, uint instanceCount, uint firstIndexOrVertex,
        int baseVertex, uint firstInstance)
    {
        var elementSize = indexed ? (_indexType == Mtl.IndexTypeUInt32 ? 4u : 2u) : 0u;
        var capacity = MetalPrimitiveRewrite.MaximumCount(entry.Topology, checked((int)count));
        if (capacity == 0)
        {
            return true;
        }

        if (indexed && _indexGuestAddress != 0)
        {
            var address = _indexGuestAddress + ((ulong)firstIndexOrVertex * elementSize);
            var size = (ulong)count * elementSize;
            // HasPendingGpuWrite's test, on the encoding thread: a GPU-modified image or a recorded buffer write.
            if ((_gpuWrites.MayCover(address, size) || _imageCache.MayOwn(address, size)) &&
                (_imageCache.HasGpuModifiedImageBytes(address, size) || PendingSerialHinted(address, size) != 0))
            {
                Interlocked.Increment(ref _unrewrittenDraws);
                MetalV2Diagnostics.WarnOnce(
                    "primitive-rewrite-gpu-indices",
                    $"A draw needing its vertex order rewritten (rewrite {entry.Rewrite}) reads indices at 0x{address:X16} " +
                    "that recorded GPU work may still write, which RenderExecutor.RoutesForVertexOrderRewrite should have prevented: " +
                    "it draws with Metal's own order (counted in unrewritten_draws).");
                return false;
            }
        }

        var output = ArrayPool<uint>.Shared.Rent(capacity);
        byte[]? source = null;
        try
        {
            ReadOnlySpan<byte> indices = default;
            if (indexed)
            {
                var byteCount = checked((int)(count * elementSize));
                source = ArrayPool<byte>.Shared.Rent(byteCount);
                var bytes = source.AsSpan(0, byteCount);
                var offset = (ulong)firstIndexOrVertex * elementSize;
                if (_indexGuestAddress != 0)
                {
                    if (!TryReadGuest(_indexGuestAddress + offset, bytes))
                    {
                        throw Fatal($"The index buffer of a rewritten draw cannot be read: address=0x{_indexGuestAddress + offset:X16}.");
                    }
                }
                else
                {
                    var contents = MetalNative.Send(_indexBuffer, SelRewriteIndexContents);
                    if (contents == 0)
                    {
                        throw Fatal("The index buffer of a rewritten draw has no CPU contents.");
                    }

                    new ReadOnlySpan<byte>((byte*)contents + _indexOffset + offset, byteCount).CopyTo(bytes);
                }

                indices = bytes;
            }

            var written = MetalPrimitiveRewrite.Rewrite(entry.Rewrite, entry.Topology, indices, elementSize, firstIndexOrVertex,
                (int)count, output);
            if (written == 0)
            {
                return true;
            }

            var binding = UploadTransient(MemoryMarshal.AsBytes(output.AsSpan(0, written)), sizeof(uint));
            var primitive = MetalPrimitiveRewrite.PrimitiveOf(entry.Rewrite, entry.Topology);
            var passes = FacePassCount(entry);
            for (var pass = 0; pass < passes; pass++)
            {
                if (passes > 1)
                {
                    SelectFacePass(pass);
                }

                MetalV2Native.SendDrawIndexedBaseVertex(
                    _renderEncoder, SelDrawIndexedPrimitives, primitive, (nuint)written, Mtl.IndexTypeUInt32,
                    (nint)binding.Handle, (nuint)binding.Offset, Math.Max(instanceCount, 1), indexed ? baseVertex : 0, firstInstance);
            }

            EndFacePasses(entry, passes);
            Interlocked.Increment(ref _rewrittenDraws);
            return true;
        }
        finally
        {
            ArrayPool<uint>.Shared.Return(output);
            if (source is not null)
            {
                ArrayPool<byte>.Shared.Return(source);
            }
        }
    }
}
