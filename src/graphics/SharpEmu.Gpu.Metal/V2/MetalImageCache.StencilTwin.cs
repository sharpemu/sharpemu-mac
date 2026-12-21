// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// A multisampled depth-stencil surface whose stencil plane a shader reads through an 8-bit integer
// view binds a stencil view (X32_Stencil8) of the depth texture, as a depth surface sampled as its
// colour twin binds the depth texture (MetalImageCache.DepthTwin.cs). Nothing else can serve that
// read: the hand-over between a depth image and an 8-bit image over its stencil bytes goes through a
// buffer (MetalImageTransfer.TryEncodeStencilFromColor) or guest memory, and a multisampled texture
// has neither a blit to a buffer nor an upload. Ghost of Tsushima copies its two-sample checkerboard
// G-buffer depth and stencil into the depth target its terrain draws against; the stencil came through
// an 8-bit image nothing had filled, so every object's stencil reference read zero and the terrain
// material passes treated the objects' pixels by stale stencil.
//
// Only sampling goes this way; an image the guest stores into keeps its own texture.
//
// A single-sample plane read by a compute dispatch goes the same way (SingleSampleStencilTwins). Otherwise the
// 8-bit image got the plane by a blit out of the depth texture into a staging buffer and a second blit into its own
// texture (TryCopyStencilToColorOnDevice), each time the stencil had changed since: Demon's Souls reads its 1080p
// scene stencil from three lighting dispatches and draws a frame, ~0.12-0.13 ms of GPU per copy at the end of the
// frame. The view needs the depth texture made with the pixel-format-view usage (MetalImageTransfer.UsageOf); on an
// M4 that left the load and store of a 1080p D32S8 attachment unchanged for flat, sloped and noise depth (20 passes
// each, about 2.3, 2.7 and 4.7 ms with or without it), so the depth plane stays compressed. Dispatches only: a
// draw may sample the plane of the depth target its own pass is writing, which a view would read from memory the
// tiles have not stored yet, so a draw keeps the copy, which ends the pass first.
internal sealed partial class MetalImageCache
{
    // SHARPEMU_METAL_V2_STENCIL_TWIN=0 gives such a read its own (unfilled) 8-bit texture again.
    private static readonly bool StencilTwinsEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_STENCIL_TWIN") != "0";

    // SHARPEMU_METAL_V2_STENCIL_TWIN_SINGLE=0 copies a single-sample stencil plane into the 8-bit image a dispatch
    // samples again, and makes single-sample D32S8 textures without the pixel-format-view usage.
    internal static readonly bool SingleSampleStencilTwins = StencilTwinsEnabled &&
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_STENCIL_TWIN_SINGLE") != "0";

    private long _stencilTwinBinds;
    private long _stencilTwinSingleBinds;
    private long _stencilTwinSingleRefused;

    // SHARPEMU_METAL_V2_TRACE_STENCIL_TWIN=1 (diagnostic): each multisampled 8-bit integer request once per address, with
    // what each stencil owner over its bytes would need to serve it.
    internal static readonly bool TraceStencilTwins = Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_TRACE_STENCIL_TWIN") == "1";
    private readonly Dictionary<ulong, int> _tracedStencilTwins = new();

    internal void TraceStencilTwin(in ImageRequest request, bool storage = false)
    {
        ref readonly var requested = ref request.Description;
        var key = requested.Data.Address ^ ((ulong)request.Role << 56);
        var seen = _tracedStencilTwins.GetValueOrDefault(key) + 1;
        _tracedStencilTwins[key] = seen;
        if (_tracedStencilTwins.Count > 64 || seen is not (1 or 50 or 500 or 5000))
        {
            return;
        }

        var owners = new System.Text.StringBuilder();
        using (_lock.Hold())
        {
            foreach (var ownerIdentifier in _stencilOwners)
            {
                if (_slots.TryGet(ownerIdentifier) is not { } depth || !depth.Description.HasStencil)
                {
                    continue;
                }

                ref readonly var described = ref depth.Description;
                if (described.Stencil.Address != requested.Data.Address &&
                    !GuestRangeOverlap.Bytes(described.Stencil.Address, described.Stencil.Size, requested.Data.Address, requested.Data.Size))
                {
                    continue;
                }

                owners.Append($" owner@0x{described.Data.Address:X} stencil=0x{described.Stencil.Address:X}+0x{described.Stencil.Size:X} " +
                    $"fmt={depth.Shape.PixelFormat} samples={described.Samples} extent={described.Extent.Width}x{described.Extent.Height} " +
                    $"level0={depth.FirstLevel == 0} view_usage={(depth.Shape.Usage & Mtl.TextureUsagePixelFormatView) != 0} tex={depth.Texture != 0};");
            }
        }

        Console.Error.WriteLine(
            $"[METAL-V2][STENCIL-TWIN] request@0x{requested.Data.Address:X}+0x{requested.Data.Size:X} role={request.Role} storage={storage} " +
            $"view={request.View.Format} samples={requested.Samples} extent={requested.Extent.Width}x{requested.Extent.Height} " +
            $"levels={requested.Resources.Levels} layers={requested.TransferLayers}{(owners.Length == 0 ? " no stencil owner" : owners.ToString())}" +
            (owners.Length == 0 ? AllStencilOwners() : string.Empty));
    }

    private string AllStencilOwners()
    {
        var all = new System.Text.StringBuilder(" all:");
        using (_lock.Hold())
        {
            foreach (var ownerIdentifier in _stencilOwners)
            {
                if (_slots.TryGet(ownerIdentifier) is { } depth)
                {
                    ref readonly var described = ref depth.Description;
                    all.Append($" [0x{described.Data.Address:X}+0x{described.Data.Size:X} stencil=0x{described.Stencil.Address:X}+0x{described.Stencil.Size:X} " +
                        $"samples={described.Samples} {described.Extent.Width}x{described.Extent.Height}]");
                }
            }
        }

        return all.ToString();
    }

    /// <summary>Sampled stencil reads served by a depth texture's stencil view since the last read.</summary>
    public long TakeStencilTwinBinds() => Interlocked.Exchange(ref _stencilTwinBinds, 0);

    /// <summary>The stencil twin counters for the stats line: <c>[binds:n,single:n,single_refused:n]</c>.</summary>
    public string TakeStencilTwinText() =>
        $"[binds:{TakeStencilTwinBinds()},single:{Interlocked.Exchange(ref _stencilTwinSingleBinds, 0)}," +
        $"single_refused:{Interlocked.Exchange(ref _stencilTwinSingleRefused, 0)}]";

    /// <summary>
    /// The depth image whose stencil plane <paramref name="request"/> samples as 8-bit integers, if one is cached:
    /// the caller binds it, and its view of the request is the stencil view. A multisampled plane is served for any
    /// stage; a single-sample one only for a compute dispatch (<paramref name="compute"/>), see the header.
    /// </summary>
    public bool TryFindStencilTwin(in ImageRequest request, bool compute, out ResourceSlotIdentifier depthImage)
    {
        depthImage = ResourceSlotIdentifier.Invalid;
        ref readonly var requested = ref request.Description;
        if (TraceStencilTwins && requested.PixelFormat == GpuFormat.R8Uint && requested.Samples > 1)
        {
            TraceStencilTwin(in request);
        }

        var single = requested.Samples <= 1;
        if (!StencilTwinsEnabled || request.Role != ImageRole.Texture || (single && (!SingleSampleStencilTwins || !compute)) ||
            requested.PixelFormat != GpuFormat.R8Uint || request.View.Format != GpuFormat.R8Uint ||
            requested.Resources.Levels != 1 || requested.TransferLayers != 1)
        {
            return false;
        }

        using var held = _lock.Hold();
        foreach (var ownerIdentifier in _stencilOwners)
        {
            if (_slots.TryGet(ownerIdentifier) is not { } depth || !depth.Description.HasStencil ||
                depth.Description.Stencil.Address != requested.Data.Address || depth.Texture == 0 ||
                depth.FirstLevel != 0 || depth.Shape.PixelFormat != MtlFormat.Depth32FloatStencil8 ||
                depth.Description.Samples != Math.Max(requested.Samples, 1u) ||
                depth.Description.Extent.Width != requested.Extent.Width ||
                depth.Description.Extent.Height != requested.Extent.Height)
            {
                continue;
            }

            if ((depth.Shape.Usage & Mtl.TextureUsagePixelFormatView) == 0 ||
                (single && (depth.IsWindowLinearView || depth.Description.TransferLayers != 1 ||
                    !requested.SameTiling(in depth.Description))))
            {
                // The plane is there but the view cannot serve it byte for byte: the copy path takes the read,
                // which needs the same tiling (TryCopyStencilToColorOnDevice).
                if (single)
                {
                    _stencilTwinSingleRefused++;
                }

                continue;
            }

            _stencilTwinBinds++;
            if (single)
            {
                _stencilTwinSingleBinds++;
            }

            depthImage = ownerIdentifier;
            return true;
        }

        return false;
    }
}
