// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Gpu.Metal.V2;

// The HTile of depth Metal renders to (MetalImageCache.Htile.cs), as upstream's VulkanVideoPresenter marks and publishes it.
internal sealed partial class MetalRenderHost
{
    // The host keeps depth uncompressed and writes no HTile; the words of a depth target it renders to are generated from the
    // texture when the guest reads them. Multisampled targets and mips above 0 are not maintained and keep whatever the guest
    // left in them (upstream VulkanVideoPresenter.HtileIsMaintained). The level is the texture's: the words are generated
    // from its level 0.
    private static bool HtileIsMaintained(in DepthTargetResolution resolution, in ImageRequest request) =>
        MetalImageCache.HtileIsMaintained(resolution.Samples, request.View.BaseLevel) && resolution.HtileSize != 0;

    // A bind whose registers write depth or stencil leaves the HTile slices it renders to stale (upstream HtileMarkOf: the
    // register write aspects, not a load-as-clear). The slices are the surface's own: one that starts partway into a cached
    // array (its placement) renders to the array's layer placement + slice, which the generation reads.
    private void MarkHtileStaleForBind(
        in DepthAttachmentState depth, in ImageRequest request, Libs.Gpu.Buffers.ResourceSlotIdentifier image)
    {
        var resolution = depth.Target.Target;
        if (!resolution.HasHtile || (depth.Target.State.Uses(resolution.Format) & DepthAttachmentUse.WritesAspects) == 0 ||
            !HtileIsMaintained(in resolution, in request))
        {
            return;
        }

        var sliceSize = resolution.HtileSize / Math.Max(1u, request.Description.Resources.Layers);
        _imageCache.MarkHtileStale(resolution.HtileAddress, request.SurfaceBaseLayer, request.View.LayerCount, image,
            request.PlacedLayer, sliceSize, resolution.HtileSize, depth.Target.State.DepthClearValue,
            depth.Target.State.StencilClearValue);
    }

    // Before a masked HTILE depth clear dispatch: the shader reads the old HTile words before it replaces their depth
    // bits, so words still owed by a depth-writing bind are generated now, not after the dispatch overwrote half of them.
    public void PrepareMaskedHtileDepthClear(ulong address, ulong size) => _imageCache.PublishStaleHtiles(address, size);

    // The shared engine recognised a masked HTILE depth clear dispatch (RenderExecutor.DecodeMaskedHtileClear); the dispatch
    // itself ran. The depth surface behind that HTile is cleared to the dispatch's depth from here on.
    public void NoteMaskedHtileDepthClear(ulong address, ulong size, float depth, bool stencil = false) =>
        _imageCache.NoteMaskedHtileDepthClear(address, size, depth, stencil);

    // A fill of these bytes was made, or recorded: the layers whose HTile it is have, or no longer have, a clear pending.
    public void NoteHtileFill(ulong address, ulong size, uint word) => _imageCache.NoteHtileFill(address, size, word);

    // A generation clears the slice's stale bit as it is recorded, and the words land with the submission. A submission
    // that fails (out of memory) drops them with the rest of its work: the slice keeps the guest's old words and is no
    // longer stale, and a replayed store of the same submission over it (MetalRenderHost.LabelReplay.cs) restores the
    // stored words only. Marking the slice stale again is not safe: the next read would generate the whole slice over the
    // replayed store and over any later submission's store into it, which were recorded with the slice not stale (no
    // generation under them). Regenerating it correctly needs the generation re-recorded ahead of those stores. So a
    // failed submission's slices are counted (PERF failed_htile_slices) and reported once per host, not repaired.
    // Both on the worker: generations are recorded by the thread that commits.
    private ulong _htileGenerationSerial;
    private int _htileGenerationSlices;

    // Without the completion handler (SHARPEMU_METAL_V2_POLL_COMPLETIONS=1) a commit tracks nothing, so the slices of a
    // committed serial wait here for its sampling. Worker only.
    private readonly Dictionary<ulong, int> _untrackedHtileGenerations = [];
    private long _droppedHtileSlices;
    private int _droppedHtileReports;

    /// <summary>HTile slices whose generated words a failed submission dropped, since startup.</summary>
    internal long DroppedHtileSlices => Interlocked.Read(ref _droppedHtileSlices);

    void IMetalImageCacheOwner.NoteHtileGenerationRecorded(ulong serial)
    {
        if (_htileGenerationSerial != serial)
        {
            _htileGenerationSerial = serial;
            _htileGenerationSlices = 0;
        }

        _htileGenerationSlices++;
    }

    // At the commit of serial: the slices generated into it, which its tracking carries from here.
    private int TakeHtileGenerationsOf(ulong serial)
    {
        var slices = _htileGenerationSerial == serial ? _htileGenerationSlices : 0;
        if (slices == 0 && _htileGenerationSlices != 0)
        {
            // Generations recorded under a serial that is not the one committing: should it fail, they go uncounted.
            MetalV2Diagnostics.WarnOnce(
                "htile-generation-serial",
                $"HTile generations were recorded under serial {_htileGenerationSerial} but serial {serial} commits; " +
                $"a failure of the submission that carried them is not counted (slices={_htileGenerationSlices}).");
        }

        _htileGenerationSerial = 0;
        _htileGenerationSlices = 0;
        return slices;
    }

    private void KeepUntrackedHtileGenerations(ulong serial, int slices)
    {
        if (slices != 0)
        {
            _untrackedHtileGenerations[serial] = slices;
        }
    }

    // Without the handler, as the serial is sampled (or let go unsampled): a failed one's slices are counted.
    private void NoteUntrackedHtileGenerationsSampled(ulong serial, bool failed)
    {
        if (_untrackedHtileGenerations.Count != 0 && _untrackedHtileGenerations.Remove(serial, out var slices) && failed)
        {
            NoteDroppedHtileGenerations(serial, slices);
        }
    }

    private void NoteDroppedHtileGenerations(ulong serial, int slices)
    {
        if (slices <= 0)
        {
            return;
        }

        Interlocked.Add(ref _droppedHtileSlices, slices);
        if (Interlocked.Exchange(ref _droppedHtileReports, 1) == 0)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][WARN] A failed submission dropped the HTile words it generated: serial={serial} slices={slices}. " +
                "Those slices keep the words the guest left and are not generated again; a store the host replays over " +
                "them is the guest's. Later ones are counted on the PERF line (failed_htile_slices).");
        }
    }
}
