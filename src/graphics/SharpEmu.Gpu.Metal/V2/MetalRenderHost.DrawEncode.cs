// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

// Per-draw encoder state that is sent only when it changes: buffer offsets that move inside one bound buffer, the
// rasterizer's encoder state, and the depth/stencil state object of the previous draw. Each has its own off-switch so a
// regression can be bisected in one build, and SHARPEMU_METAL_ENCODE_VERIFY=1 checks at every draw that the encoder
// holds what the draw needs, from a record of what was really sent to it (MetalEncodeVerify).
internal sealed partial class MetalRenderHost
{
    private static readonly nint SelSetVertexBufferOffset = MetalNative.Selector("setVertexBufferOffset:atIndex:");
    private static readonly nint SelSetFragmentBufferOffset = MetalNative.Selector("setFragmentBufferOffset:atIndex:");
    private static readonly nint SelSetMeshBufferOffset = MetalNative.Selector("setMeshBufferOffset:atIndex:");

    // SHARPEMU_METAL_BUFFER_OFFSET_REBIND=0: a slot whose buffer is already bound and only the offset moved is bound
    // again in full (-set*Buffer:offset:atIndex:) instead of with -set*BufferOffset:atIndex:.
    internal bool BufferOffsetRebind { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_BUFFER_OFFSET_REBIND") != "0";

    // SHARPEMU_METAL_RASTER_STATE_SHADOW=0: cull, winding, depth clip and fill are sent on every pipeline change.
    internal bool RasterStateShadow { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_RASTER_STATE_SHADOW") != "0";

    // SHARPEMU_METAL_DEPTH_STENCIL_MEMO=0: every draw hashes its depth/stencil key and looks the state object up.
    internal bool DepthStencilMemo { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_DEPTH_STENCIL_MEMO") != "0";

    private MetalEncodeVerify? _encodeVerify =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_ENCODE_VERIFY") == "1" ? new MetalEncodeVerify() : null;

    /// <summary>Turns the encoder-state verify on or off (tests); on, every draw checks the open encoder's state.</summary>
    internal bool EncodeVerify
    {
        get => _encodeVerify is not null;
        set
        {
            if (value == EncodeVerify) return;
            // A verify that starts mid-encoder knows nothing of what was sent before it; it starts at the next encoder.
            _encodeVerify = value ? new MetalEncodeVerify(armed: _renderEncoder == 0) : null;
        }
    }

    internal long EncodeVerifyChecks => _encodeVerify?.Checks ?? 0;

    private long _stageBufferOffsetRebinds;
    private long _vertexBufferOffsetRebinds;
    private long _rasterStateSends;
    private long _rasterStateSkipped;
    private long _depthStencilMemoHits;
    private long _depthStencilMemoMisses;

    internal (long StageOffsets, long VertexOffsets) BufferOffsetRebinds => (_stageBufferOffsetRebinds, _vertexBufferOffsetRebinds);

    internal (long Sent, long Skipped) RasterStateCounters => (_rasterStateSends, _rasterStateSkipped);

    internal (long Hits, long Misses) DepthStencilMemoCounters => (_depthStencilMemoHits, _depthStencilMemoMisses);

    // The draw_encode counters are cumulative; mesh_early (indirect mesh draws whose counts were read before resolving,
    // learned programs that were not mesh pipelines, draws still read half-way) is per window.
    internal string FormatDrawEncodeCounters()
    {
        var (early, mispredicted, late) = SharpEmu.Libs.Gpu.Rendering.RenderExecutor.TakeEarlyMeshIndirectCounters();
        return $"draw_encode=[cumulative=1 offset_rebinds={_stageBufferOffsetRebinds}/{_vertexBufferOffsetRebinds} " +
            $"raster_sent={_rasterStateSends} raster_skipped={_rasterStateSkipped} " +
            $"ds_memo={_depthStencilMemoHits}/{_depthStencilMemoMisses} union_memo={_unionJoinMemoHits}/{_unionJoinMemoMisses}" +
            (_encodeVerify is { } verify ? $" verify_checks={verify.Checks}" : "") +
            $"] mesh_early=(early={early},mispredicted={mispredicted},late={late})";
    }

    private const int RasterCull = 0;
    private const int RasterWinding = 1;
    private const int RasterDepthClip = 2;
    private const int RasterFill = 3;
    private const nint UnknownRasterState = -1;

    private static readonly string[] RasterStateNames = ["cull", "winding", "depth_clip", "fill"];

    // What the open encoder holds for each raster state; unknown until sent (a new encoder starts with none known).
    private readonly nint[] _boundRasterState = [UnknownRasterState, UnknownRasterState, UnknownRasterState, UnknownRasterState];

    private void SetRasterState(int which, nint value)
    {
        if (RasterStateShadow && _boundRasterState[which] == value)
        {
            _rasterStateSkipped++;
            return;
        }

        var selector = which switch
        {
            RasterCull => SelSetCullMode,
            RasterWinding => SelSetFrontFacingWinding,
            RasterDepthClip => SelSetDepthClipMode,
            _ => SelSetTriangleFillMode,
        };
        MetalV2Native.SendVoidValue(_renderEncoder, selector, (nuint)value);
        _boundRasterState[which] = value;
        _encodeVerify?.NoteRaster(which, value);
        _rasterStateSends++;
    }

    private static nint OffsetSelectorOf(MetalGraphicsBindingStage stage) => stage switch
    {
        MetalGraphicsBindingStage.Vertex => SelSetVertexBufferOffset,
        MetalGraphicsBindingStage.Mesh => SelSetMeshBufferOffset,
        _ => SelSetFragmentBufferOffset,
    };

    // The depth/stencil state of the previous lookup and everything MixDepthStencilKey reads for it: the pipeline entry
    // (its depth/stencil presence, static parameters and vertex hash never change once built) and the dynamic fields.
    private MetalPipelineEntry? _dsMemoEntry;
    private DepthStencilMemoFields _dsMemoFields;
    private nint _dsMemoState;

    private readonly record struct DepthStencilMemoFields(
        bool DepthTest,
        bool DepthWrite,
        SharpEmu.Libs.Gpu.Abstractions.GpuCompareOp DepthCompare,
        bool StencilTest,
        uint FrontCompareMask,
        uint FrontWriteMask,
        uint BackCompareMask,
        uint BackWriteMask,
        SharpEmu.Libs.Gpu.Rendering.StencilOperations FrontOperations,
        SharpEmu.Libs.Gpu.Rendering.StencilOperations BackOperations)
    {
        public static DepthStencilMemoFields Of(in SharpEmu.Libs.Gpu.Rendering.DynamicDrawState state) => new(
            state.DepthTestEnabled, state.DepthWriteEnabled, state.DepthCompare, state.StencilTestEnabled,
            state.FrontStencil.CompareMask, state.FrontStencil.WriteMask, state.BackStencil.CompareMask, state.BackStencil.WriteMask,
            state.FrontStencilOperations, state.BackStencilOperations);
    }

    private void ForgetDepthStencilMemo()
    {
        _dsMemoEntry = null;
        _dsMemoState = 0;
    }

    // SHARPEMU_METAL_ENCODE_VERIFY: the encoder holds what this draw needs. Buffers are compared with what
    // BindStageBuffers and the vertex-buffer loop asked for this draw (the full binds the unshadowed path sends), the
    // raster states with the entry's, and the depth/stencil state with a fresh keyed lookup.
    private void VerifyEncodedDrawState(MetalPipelineEntry entry)
    {
        var verify = _encodeVerify!;
        string? divergence = verify.CheckExpectedBuffers();
        if (divergence is null)
        {
            Span<nint> raster =
            [
                MetalV2Diagnostics.IgnoreCulling ? Mtl.CullModeNone : entry.CullMode, entry.Winding, entry.DepthClipMode, entry.FillMode,
            ];
            for (var which = 0; which < raster.Length && divergence is null; which++)
            {
                if (!verify.HoldsRaster(which, raster[which], out var held))
                {
                    divergence = $"{RasterStateNames[which]} holds {held}, the draw needs {raster[which]}";
                }
            }
        }

        if (divergence is null)
        {
            var expected = LookUpDepthStencilState(entry, in _dynamicState);
            if (!verify.HoldsDepthStencil(expected, out var held))
            {
                divergence = $"depth/stencil state holds 0x{held:X}, the draw needs 0x{expected:X}";
            }
        }

        verify.FinishDraw();
        if (divergence is not null)
        {
            throw Fatal($"SHARPEMU_METAL_ENCODE_VERIFY: the render encoder's state differs from the draw's: {divergence} " +
                $"(pipeline={entry.Id} {entry.Profile}).");
        }
    }
}
