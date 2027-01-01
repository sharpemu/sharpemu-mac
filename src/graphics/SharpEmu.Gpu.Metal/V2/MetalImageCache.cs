// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

// What the cache needs from the render host to move image contents: a command
// buffer with no open encoder, GPU fills of guest memory, texture clears, and a
// way to finish recorded work before the CPU reads guest bytes.
internal interface IMetalImageCacheOwner
{
    nint Device { get; }

    // Whether transfers are recorded for a Metal 4 queue, which takes another kind of sparse texture.
    bool UsesMetal4 { get; }

    // The serial of the command buffer being recorded, without touching its
    // encoders: noting that an image is GPU-written must not end the render pass.
    ulong CurrentSerial { get; }

    // The newest submission the GPU has finished.
    ulong CompletedSerial { get; }

    // The guest is about to unmap the range: what the host still owes its bytes lands first (MetalRenderHost.GuestUnmap.cs).
    void BeforeGuestUnmap(ulong address, ulong size) { }

    // Ends any open encoder and hands over the command buffer being recorded.
    IMetalSubmissionContext BeginTransfer(MetalTransferCause cause);

    // Lands the command-processor copies held for the commit that write these guest bytes, so
    // a transfer reading them next sees them (MetalRenderHost.LabelsAtCommit).
    void LandHeldCopies(ulong address, ulong size)
    {
    }

    // The words of one HTile slice were generated into the submission of this serial, and its stale bit cleared
    // (MetalImageCache.GenerateHtileSlice): a failure of that submission drops them (MetalRenderHost.Htile.cs).
    void NoteHtileGenerationRecorded(ulong serial)
    {
    }

    // An upload is about to read these guest bytes into a texture that is then clean over them: a command-processor
    // store into them still owed is an order failure, counted (MetalRenderHost.NoteUploadOverCompletionStores).
    void NoteUploadFromGuest(ulong address, ulong size)
    {
    }

    // Waits until the command-processor stores into these guest bytes that a completion lands on the CPU (no GPU copy:
    // GPU labels off, or held behind an owed host label) have landed, so a reload reading the bytes next sees them
    // (MetalRenderHost.LandCompletionStores). On the worker, without the cache lock: the completion takes it.
    void LandCompletionStores(ulong address, ulong size)
    {
    }

    // A writeback of these guest bytes was recorded into the submission with this serial: a store a completion still owes
    // into them would lie under it, which is an order failure, counted (MetalRenderHost.NoteWritebackOverCompletionStores).
    void NoteWritebackRecorded(ulong address, ulong size, ulong serial)
    {
    }

    // A store the completion thread lands found a writeback of its bytes in flight, which will complete over it: an order
    // failure, counted (MetalRenderHost.NoteStoreUnderWriteback).
    void NoteStoreUnderWriteback(ulong address, ulong size, ulong serial)
    {
    }

    // Whether a GPU write recorded ahead of now and held to an encoder boundary or the commit - a command-processor copy,
    // a guest fill the open pass holds - lands in these guest bytes (MetalImageCache.OrderWindowViewAfterHeldWrites).
    // With nothing held this is a count read.
    bool HeldWritesTouch(ulong address, ulong size) => false;

    // A window view is bound over a held write that did not land ahead of it: an error line and a counter.
    void NoteWindowViewOverHeldWrite(ulong address, ulong size)
    {
    }

    // The same, for a transfer that reads or writes only these textures (zero for an
    // unused one). A clear still waiting for its pass has to land before the transfer
    // only when the transfer touches the cleared texture; every other one keeps waiting.
    IMetalSubmissionContext BeginTransfer(MetalTransferCause cause, nint texture, nint otherTexture = 0) =>
        BeginTransfer(cause);

    // Recorded or in-flight GPU work still writes into this guest range, so its bytes
    // are not settled yet.
    bool HasPendingGpuWrite(ulong address, ulong size);

    // The same for stores that named the range: neither a shader that may write anywhere (MetalGpuWriteRanges.NoteUnbounded)
    // nor an image whose contents have yet to be written back.
    bool HasPendingNamedGpuWrite(ulong address, ulong size) => HasPendingGpuWrite(address, size);

    // A transfer begun now would end an open render pass (MetalRenderHost.UploadPrelude.cs).
    bool UploadWouldEndRenderPass => false;

    // The host's share of the conditions for uploading this texture from these guest bytes ahead
    // of the open command buffer: what the open buffer has recorded over either.
    MetalPreludeBlock PreludeBlocks(nint texture, ulong address, ulong size) => MetalPreludeBlock.None;

    // An upload met an open render pass and ended it; blocks are the prelude conditions it failed.
    void NotePassEndingUpload(MetalImageDirtyCause cause, MetalPreludeBlock blocks)
    {
    }

    // SHARPEMU_METAL_V2_UPLOAD_PRELUDE: an upload that fails no prelude condition is encoded ahead
    // of the open command buffer, through BeginUploadPrelude and EndUploadPrelude.
    bool UploadPreludeEnabled => false;

    // A command buffer committed ahead of the open one when EndUploadPrelude is called, or null when
    // none can be had (the switch off, no render pass open).
    IMetalSubmissionContext? BeginUploadPrelude() => null;

    void EndUploadPrelude(IMetalSubmissionContext prelude)
    {
    }

    // The upload a prelude was begun for encoded nothing.
    void NoteUploadPreludeUnencoded()
    {
    }

    // Copies the guest bytes of a range into its staged (ring) copy on the GPU, behind the work still
    // writing them, so a transfer reading the staged copy next sees what that work leaves there.
    void GatherStagedRange(ulong address, in MetalGuestRange staging)
    {
    }

    // Whether an upload asks if the GPU still writes a range before the CPU stages it, not only afterwards
    // (MetalRenderHost.PendingBeforeStaging).
    bool AsksBeforeStaging => true;

    // A range's last pending GPU write completed while the CPU was staging it; whether to gather it on the GPU.
    bool StageOvertaken(ulong address, ulong size) => true;

    // HasPendingGpuWrite for each of pending.Length adjacent slices of sliceSize bytes from
    // address, marking the ones that are pending; true when any is.
    bool MarkPendingGpuWrites(ulong address, ulong sliceSize, Span<bool> pending)
    {
        var any = false;
        for (var slice = 0; slice < pending.Length; slice++)
        {
            pending[slice] = HasPendingGpuWrite(address + sliceSize * (ulong)slice, sliceSize);
            any |= pending[slice];
        }

        return any;
    }

    // Fills a guest byte range that is metadata with a repeating dword, in the order of recorded work.
    void FillGuestRange(ulong address, ulong size, uint value);

    // Recorded work stores into this guest range, so a later read of these bytes
    // waits for the submission being recorded and a read of anything else does not.
    void NoteGuestWrite(ulong address, ulong size);

    // Finishes every recorded command buffer so the CPU sees the GPU's writes. False when the wait returned before the GPU
    // finished (the presenter cut it short to stop the worker, or the teardown ran out of time): the writes may still land.
    bool WaitForGpu();

    // Blocks a thread other than the GPU worker until the submission with this serial has
    // completed, asking the worker to commit it if it is still being recorded. False when it
    // did not complete in time, or when called on the worker, which would wait for itself.
    // No default: an owner that never completes a serial would hold a CPU write forever.
    bool WaitForSubmissionOffWorker(ulong serial, int timeoutMilliseconds);

    // Hands work to the GPU worker from another thread without waiting for it. False when it
    // was not handed over: on the worker itself, or with the worker gone.
    bool TryRunOnWorker(Action work) => false;

    // Whether the calling thread is the GPU worker.
    bool IsWorkerThread => false;

    // Whether the calling thread runs the completion work of submissions (MetalCompletionQueue), which the worker waits
    // for. No default: a wait of that thread for a submission still open would never end.
    bool IsCompletionThread { get; }

    // Whether waits for a submission now end before it completes: the host is stopping (the presenter
    // cancelled the completion waits, the worker stopped, or its teardown ran out of time).
    bool CompletionWaitsEnded => false;

    // Commits the command buffer being recorded. On the worker.
    void CommitRecorded()
    {
    }

    // The colour's components are integers where the texture's pixel format is one.
    void ClearTextureColor(nint texture, ulong pixelFormat, in SubresourceRange range, uint width, uint height, in GpuClearColor color);

    void ClearTextureDepthStencil(
        nint texture,
        ulong pixelFormat,
        in SubresourceRange range,
        uint width,
        uint height,
        float depth,
        byte stencil,
        bool clearDepth,
        bool clearStencil);
}

/// <summary>
/// The address-keyed image store, with the semantics of the Vulkan
/// <c>GuestImageCache</c>: images are found by guest range through a page-owner
/// table, CPU writes are caught by the shared HLE page guard, and GPU writes are
/// written back to guest memory lazily.
///
/// Unified memory removes most of the Vulkan machinery: guest memory is the single
/// source of truth for every image, so a replacement, a growth or an eviction is
/// "write the texture back, then drop it" rather than an image-to-image copy. There
/// are no size caps, no CPU detiling and no qualified-descriptor list: an unknown
/// format maps to a default and logs once.
/// </summary>
internal sealed partial class MetalImageCache : IGuestImageStore, IDisposable
{
    private const ulong TicksBeforeRemoval = 32;
    private const ulong MiB = 1024 * 1024;

    private static readonly nint SelAlloc = MetalNative.Selector("alloc");
    private static readonly nint SelInit = MetalNative.Selector("init");
    private static readonly nint SelRelease = MetalNative.Selector("release");
    private static readonly nint SelNewTexture = MetalNative.Selector("newTextureWithDescriptor:");
    private static readonly nint SelSetTextureType = MetalNative.Selector("setTextureType:");
    private static readonly nint SelSetPixelFormat = MetalNative.Selector("setPixelFormat:");
    private static readonly nint SelSetWidth = MetalNative.Selector("setWidth:");
    private static readonly nint SelSetHeight = MetalNative.Selector("setHeight:");
    private static readonly nint SelSetDepth = MetalNative.Selector("setDepth:");
    private static readonly nint SelSetMipmapLevelCount = MetalNative.Selector("setMipmapLevelCount:");
    private static readonly nint SelSetArrayLength = MetalNative.Selector("setArrayLength:");
    private static readonly nint SelSetSampleCount = MetalNative.Selector("setSampleCount:");
    private static readonly nint SelSetUsage = MetalNative.Selector("setUsage:");
    private static readonly nint SelSetStorageMode = MetalNative.Selector("setStorageMode:");
    private static readonly nint SelSetCompressionType = MetalNative.Selector("setCompressionType:");
    private static readonly nint SelNewBufferTexture = MetalNative.Selector("newTextureWithDescriptor:offset:bytesPerRow:");
    private static readonly nint SelMinimumLinearAlignment =
        MetalNative.Selector("minimumLinearTextureAlignmentForPixelFormat:");

    private readonly IMetalImageCacheOwner _owner;
    private readonly IMetalImageTransfer _transfer;
    private readonly MetalGuestMemory _guestMemory;
    private readonly PageGuard _pages;
    private readonly IGuestBackedSpace _backing;
    private readonly RegionLock _lock = new(RegionLock.Category.ImageCache);
    private readonly MetalImageSlots _slots = new();
    private readonly MetalImagePageOwners _pageOwners = new();

    /// <summary>The staged guest ranges whose page watches and invalidations share this cache's hooks.</summary>
    public MetalStagedRangeCache? StagedRanges { get; set; }
    private readonly SortedDictionary<ulong, SurfaceMetadata> _surfaceMetadata = new();
    private readonly Dictionary<(GpuFormat Format, bool Volume, bool Storage), ResourceSlotIdentifier> _nullImages = new();

    // Evicted images whose Metal objects a recorded submission still names.
    private readonly List<(ulong Serial, MetalCachedImage Image)> _retiring = new();
    private ulong _totalUsedMemory;
    private ulong _collectionTick;
    // Collection ticks at which the current and the previous presented frame began:
    // an image used in either is part of the working set and is never evicted for
    // budget, whatever its tick age. Ticks advance per completed submission, and a
    // 4K frame spans hundreds of them, so a tick-age rule alone evicts images the same
    // frame is still about to use and the cache thrashes (Demon's Souls at 3 GB:
    // 64 MB targets written back and re-uploaded every frame, 0.5 fps).
    private ulong _frameStartTick;
    private ulong _previousFrameStartTick;
    private uint _queryEpoch;
    private long _imageSetVersion;
    private long _createdImages;
    private long _uploads;
    private long _writebacks;
    private long _evictions;
    private bool _watchingStopped;
    private bool _disposed;
    private readonly Dictionary<ulong, ulong> _linearAlignments = new();
    private long _linearViews;
    private long _linearViewPromotions;

    public MetalImageCache(
        IMetalImageCacheOwner owner,
        IMetalImageTransfer transfer,
        MetalGuestMemory guestMemory,
        PageGuard pages,
        IGuestBackedSpace backing)
    {
        _owner = owner;
        _transfer = transfer;
        _guestMemory = guestMemory;
        MetalBlockCubeDump.Peek ??= guestMemory.TryPeek;
        _pages = pages;
        _backing = backing;
        InitializeLossy();
        ConfigureMemoryPolicy(
            MetalImageBudgetSettings.FromEnvironment(MetalHostMemory.Physical),
            MetalImageRetirementSettings.FromEnvironment(),
            MetalHostMemory.Sample,
            System.Diagnostics.Stopwatch.GetTimestamp,
            static () => MetalHostMemory.PressureEvents);
    }

    public ulong TotalUsedMemory => _totalUsedMemory;

    public int ImageCount => _slots.Count;

    /// <summary>Images that are live textures over the guest window.</summary>
    public long LinearViewCount => Volatile.Read(ref _linearViews);

    /// <summary>Window views that became owned textures since the last read.</summary>
    public long TakeLinearViewPromotions() => Interlocked.Exchange(ref _linearViewPromotions, 0);

    public (long Images, long Uploads, long Writebacks, long Evictions) Counters =>
        (Volatile.Read(ref _createdImages), Volatile.Read(ref _uploads),
            Volatile.Read(ref _writebacks), Volatile.Read(ref _evictions));

    private static bool IsValidRange(ulong address, ulong size) =>
        ImageDescription.IsValidRange(new GuestSpan(address, size));

    /// <summary>
    /// The image for a request: an existing one when the backing matches or the
    /// overlap rules say so, otherwise a new one. The request's view may come back
    /// retargeted at a mip or a layer of a larger cached image.
    /// </summary>
    public ResourceSlotIdentifier FindImage(ref ImageRequest request, bool exactFormat = false)
    {
        if (request.PlacedLevel != 0 || request.PlacedLayer != 0)
        {
            UnplaceView(ref request);
        }

        // A texture described from its first resident level is looked up as its whole chain
        // (MetalImageCache.ResidentLevels.cs); the request comes back that way, its view on guest levels.
        TakeWholeChain(ref request);
        ValidateRequest(in request);
        if (ImageDescription.IsEmptyRange(request.Description.Data))
        {
            using var nullHeld = _lock.Hold();
            return GetNullImage(in request);
        }

        var metadataBaseLayer = request.View.BaseLayer;
        ResourceSlotIdentifier result;
        bool scanDcc;
        long imageWriteSequence;
        // The scanned slices' write order (AdoptDccMetadataLocked); a request with more slices brings its own array.
        Span<long> layerWrites = stackalloc long[DccLayerWriteStackSlices];
        var hasCmask = TakeCmask(ref request, out var cmask);
        // One hold for the lookup and the DCC metadata the request brings: a texture
        // binding takes the lock once, and only a DCC slice scan takes it again.
        using (var held = _lock.Hold())
        {
            result = LookUpImageLocked(ref request, exactFormat);
            scanDcc = AdoptDccMetadataLocked(result, in request, out imageWriteSequence, ref layerWrites);
        }

        if (hasCmask)
        {
            request.Description.Metadata = cmask;
            MaterializeCmaskClear(result, in request, in cmask, metadataBaseLayer);
        }

        if (scanDcc)
        {
            MaterializeDccClear(result, in request, metadataBaseLayer, imageWriteSequence, layerWrites);
        }

        return result;
    }

    private const int DccLayerWriteStackSlices = 64;

    // Caller holds the lock.
    private ResourceSlotIdentifier LookUpImageLocked(ref ImageRequest request, bool exactFormat)
    {
        var candidates = FindImagesInRange(request.Description.Data.Address, request.Description.Data.Size, pageOverlap: false);
        // Whether a new sampled texture may start at its binding's level while the chain is not mapped (ResidentLevels.cs).
        var gpuContents = request.Role == ImageRole.Texture && request.View.BaseLevel != 0 && PartialMipChains &&
            CandidatesHoldGpuContents(in candidates);
        var result = ResourceSlotIdentifier.Invalid;
        foreach (var candidate in candidates)
        {
            if (HasSameBacking(_slots[candidate].Description, request.Description, exactFormat))
            {
                result = candidate;
            }
        }

        // Where the requested description starts inside the result: the level and layer its
        // view counts from. The request's own view is relative to that start (a colour target's
        // description is the array prefix through SLICE_MAX, its view starts at SLICE_START).
        var viewMip = 0u;
        var viewLayer = 0u;
        if (!result.IsValid)
        {
            foreach (var candidate in candidates)
            {
                // Resolving one overlap may release another candidate, or the image an
                // earlier one chose, so each step starts from what is still live.
                if (_slots.TryGet(candidate) is null)
                {
                    continue;
                }

                if (result.IsValid && _slots.TryGet(result) is null)
                {
                    result = ResourceSlotIdentifier.Invalid;
                    viewMip = 0;
                    viewLayer = 0;
                }

                var merged = result.IsValid ? _slots[result].Description : request.Description;
                var overlap = ResolveOverlap(in merged, in request, candidate, result, exactFormat);
                if (!overlap.Image.IsValid)
                {
                    continue;
                }

                if (overlap.Layer >= 0)
                {
                    // The candidate holds `merged` at (Mip, Layer); the request sits where it sat in
                    // `merged`, which is the request itself until an image was chosen.
                    viewMip = (uint)overlap.Mip + (result.IsValid ? viewMip : 0);
                    viewLayer = (uint)overlap.Layer + (result.IsValid ? viewLayer : 0);
                }
                else if (overlap.Image != result)
                {
                    // The candidate is the requested surface itself.
                    viewMip = 0;
                    viewLayer = 0;
                }

                // An unrelated overlap keeps the image chosen so far, and where the request sits in it.
                result = overlap.Image;
            }
        }

        if (result.IsValid && _slots.TryGet(result) is null)
        {
            result = ResourceSlotIdentifier.Invalid;
            viewMip = 0;
            viewLayer = 0;
        }

        if (result.IsValid)
        {
            var resolved = _slots[result];
            var formatMismatch = exactFormat && resolved.Description.PixelFormat != request.Description.PixelFormat;
            var fewerResources = resolved.Description.Resources < request.Description.Resources;
            // A volume view needs a 3D image, and only a volume request makes one: an image made again from any
            // other request is flat too, so each lookup would replace the image with another that never serves
            // the view. A program that reads a 2D texture as a volume through a bindless heap looked it up every
            // frame and filled device memory with copies of it (upstream 957d1dc90). The image is kept; the caller
            // refuses or warns on the view as before (MetalCachedImage.GetOrCreateView, the bindless heap's check).
            var wrongViewType = !resolved.SupportsViewType(request.View) &&
                (request.View.Type != GpuImageViewType.Type3D || request.Description.IsVolume);
            if (formatMismatch || fewerResources || wrongViewType)
            {
                var cause = formatMismatch
                    ? MetalImageReleaseCause.FormatMismatch
                    : fewerResources ? MetalImageReleaseCause.FewerResources : MetalImageReleaseCause.ViewType;
                ReportRelease(cause, resolved.Description, request.Description, request.View);
                ReleaseImage(result, cause);
                result = ResourceSlotIdentifier.Invalid;
                viewMip = 0;
                viewLayer = 0;
            }
        }

        if (!result.IsValid)
        {
            var sampledOnly = request.Role == ImageRole.Texture;
            result = InsertImage(
                request.Description, sampledOnly, request.Role,
                sampledOnly ? InsertFirstLevel(in request, gpuContents) : 0,
                lossyAllowed: sampledOnly && ViewKeepsLossy(in request));
        }

        var image = _slots[result];
        if (viewMip != 0 || viewLayer != 0)
        {
            PlaceViewInContainer(ref request, image.Description, viewMip, viewLayer);
        }

        TouchImage(image);
        return result;
    }

    // Views placed past the levels or layers of the image that holds their description (warned once).
    private long _viewsPastContainer;

    public long TakeViewsPastContainer() => Interlocked.Exchange(ref _viewsPastContainer, 0);

    // Requests looked up again whose view a caller had narrowed below its placement (warned once).
    private long _viewsBelowPlacement;

    public long TakeViewsBelowPlacement() => Interlocked.Exchange(ref _viewsBelowPlacement, 0);

    // A request found inside a larger cached image keeps its own view, counted from where its
    // description starts in that image. A colour target's description is the array prefix through
    // CB_COLOR_VIEW.SLICE_MAX and its view starts at SLICE_START: Demon's Souls binds its four-layer
    // G-buffer as four targets of one, two, three and four layers viewing layers 0 to 3, and the
    // two- and three-layer prefixes, found at layer 0 of the cached array, drew into layer 0 while
    // layers 1 and 2 were never written (the lighting pass read stale bytes: a black model under
    // lit tiles). Its shadow cascades, DB_DEPTH_VIEW slices of one array, all went to slice 0 the same way.
    private void PlaceViewInContainer(ref ImageRequest request, in ImageDescription container, uint mip, uint layer)
    {
        var view = request.View;
        var baseLevel = (ulong)view.BaseLevel + mip;
        var baseLayer = (ulong)view.BaseLayer + layer;
        if (baseLevel >= container.Resources.Levels || baseLayer >= container.Resources.Layers)
        {
            // The description fits the image (ImageDescription.FindMatchingArraySlice) and the view was validated
            // against the description, so this is not expected to happen. Counted (views_past_container in the
            // CHURN line) and warned; nothing clamps the view, so the bind that uses it fails loudly.
            Interlocked.Increment(ref _viewsPastContainer);
            MetalV2Diagnostics.WarnOnce(
                $"view-past-container:{container.PixelFormat}:{container.Extent.Width}x{container.Extent.Height}",
                $"A view inside a larger cached image starts past its end: {container.PixelFormat} " +
                $"{container.Extent.Width}x{container.Extent.Height} levels={container.Resources.Levels} " +
                $"layers={container.Resources.Layers} 0x{container.Data.Address:X16}; the request starts at " +
                $"level {mip} layer {layer} and views level {view.BaseLevel} layer {view.BaseLayer} of it.");
        }

        request.View = view with { BaseLevel = (uint)baseLevel, BaseLayer = (uint)baseLayer };
        request.PlacedLevel = mip;
        request.PlacedLayer = layer;
    }

    // A request found before (a recorded attachment looked up again once its image is gone) carries a view placed in
    // that image, past its own description: the placement comes out first, so the request validates and a new lookup
    // places the guest's own view, never adding the placement twice. Before, such a lookup failed validation (fatal).
    private void UnplaceView(ref ImageRequest request)
    {
        var view = request.View;
        if (view.BaseLevel < request.PlacedLevel || view.BaseLayer < request.PlacedLayer)
        {
            // Only a caller that narrowed the placed view below its placement gets here (counted, warned once); its
            // view then starts where its description does.
            Interlocked.Increment(ref _viewsBelowPlacement);
            MetalV2Diagnostics.WarnOnce(
                $"view-below-placement:{request.Description.PixelFormat}:{request.Description.Extent.Width}x{request.Description.Extent.Height}",
                $"A request looked up again views below where its last lookup placed it: {request.Description.PixelFormat} " +
                $"{request.Description.Extent.Width}x{request.Description.Extent.Height} 0x{request.Description.Data.Address:X16}; " +
                $"placed at level {request.PlacedLevel} layer {request.PlacedLayer}, views level {view.BaseLevel} layer {view.BaseLayer}.");
        }

        request.View = view with
        {
            BaseLevel = view.BaseLevel - Math.Min(view.BaseLevel, request.PlacedLevel),
            BaseLayer = view.BaseLayer - Math.Min(view.BaseLayer, request.PlacedLayer),
        };
        request.PlacedLevel = 0;
        request.PlacedLayer = 0;
    }

    public MetalCachedImage GetImage(ResourceSlotIdentifier imageIdentifier) => _slots[imageIdentifier];

    /// <summary>Changes whenever an image is added to or dropped from the cache.</summary>
    public long ImageSetVersion => Volatile.Read(ref _imageSetVersion);

    // The guest range of the image each of the last ImageSetChangeCount versions added or dropped, so a
    // memo of lookups (a bindless table's) redoes only the ones a change could answer differently. A version that moved
    // for something else (NoteImageSetMoved) is kept negated: no image came or went with it.
    private const int ImageSetChangeCount = 512;
    private readonly (long Version, ulong Start, ulong End)[] _imageSetChanges = new (long, ulong, ulong)[ImageSetChangeCount];
    private readonly Lock _imageSetChangeGate = new();

    private void NoteImageSetChanged(GuestSpan range)
    {
        lock (_imageSetChangeGate)
        {
            MetalImageEpochs.NoteOwnMove();
            var version = Interlocked.Increment(ref _imageSetVersion);
            // An image without a guest range is found by no address; it still counts as a change of everything.
            _imageSetChanges[version % ImageSetChangeCount] = ImageDescription.IsEmptyRange(range)
                ? (version, 0, ulong.MaxValue)
                : (version, range.Address, range.Address + range.Size);
        }
    }

    // The version moves although every image stays: whoever keeps an answer by the version alone, or asks which ranges
    // changed, has to ask again, and only a reader of the images themselves (imagesOnly below) may pass over it.
    private void NoteImageSetMoved()
    {
        lock (_imageSetChangeGate)
        {
            MetalImageEpochs.NoteOwnMove();
            var version = Interlocked.Increment(ref _imageSetVersion);
            _imageSetChanges[version % ImageSetChangeCount] = (-version, 0, 0);
        }
    }

    // How many image-set changes a read-only binding memo entry is checked across before it just misses.
    internal const int ImageSetWalkCap = 16;

    /// <summary>
    /// Whether no image added or dropped after version <paramref name="since"/> overlaps the guest bytes
    /// [<paramref name="address"/>, +<paramref name="size"/>) - which then have the same images over them as at
    /// <paramref name="since"/> - and the version that holds for (<paramref name="now"/>). False when one does, when
    /// more than <see cref="ImageSetWalkCap"/> changes were made since, or when the ring no longer holds them all
    /// (MetalReadBindingMemoV2).
    /// </summary>
    public bool ImageSetUnchangedOver(long since, ulong address, ulong size, out long now)
    {
        lock (_imageSetChangeGate)
        {
            now = Volatile.Read(ref _imageSetVersion);
            if (since < 0 || now < since || now - since > ImageSetWalkCap)
            {
                return false;
            }

            var end = size > ulong.MaxValue - address ? ulong.MaxValue : address + size;
            for (var version = since + 1; version <= now; version++)
            {
                var change = _imageSetChanges[version % ImageSetChangeCount];
                if (change.Version != version || (change.Start < end && address < change.End))
                {
                    return false;
                }
            }

            return true;
        }
    }

    /// <summary>
    /// The images whose guest bytes overlap the range - those FlushGpuWrites would look at - up to two of them, how
    /// many there are, and the image-set version they are listed at (read under the lock that adds and drops images).
    /// </summary>
    public void ListOverlapping(
        ulong address, ulong size, out MetalCachedImage? first, out MetalCachedImage? second, out int count, out long version)
    {
        first = second = null;
        count = 0;
        using var held = _lock.Hold();
        version = ImageSetVersion;
        if (!IsValidRange(address, size))
        {
            return;
        }

        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: false))
        {
            if (_slots.TryGet(imageIdentifier) is not { } image || !image.Overlaps(address, size))
            {
                continue;
            }

            if (count == 0)
            {
                first = image;
            }
            else if (count == 1)
            {
                second = image;
            }

            count++;
        }
    }

    /// <summary>
    /// The guest ranges of the images added or dropped after version <paramref name="since"/> up to
    /// <paramref name="until"/>, sorted by start and merged; false when they are no longer all known. A version that
    /// moved with no image coming or going (<see cref="NoteImageSetMoved"/>) is not known either, unless the caller asks
    /// about the images alone (<paramref name="imagesOnly"/>).
    /// </summary>
    public bool CollectImageSetChanges(long since, long until, List<(ulong Start, ulong End)> ranges, bool imagesOnly = false)
    {
        ranges.Clear();
        if (since < 0 || until < since || until - since > ImageSetChangeCount)
        {
            return false;
        }

        lock (_imageSetChangeGate)
        {
            for (var version = since + 1; version <= until; version++)
            {
                var change = _imageSetChanges[version % ImageSetChangeCount];
                if (imagesOnly && change.Version == -version)
                {
                    continue;
                }

                if (change.Version != version)
                {
                    return false;
                }

                ranges.Add((change.Start, change.End));
            }
        }

        // Sorted and merged: a lookup's range meets one of them only if it meets the last that starts before its end.
        ranges.Sort(static (left, right) => left.Start.CompareTo(right.Start));
        var merged = 0;
        for (var index = 1; index < ranges.Count; index++)
        {
            if (ranges[index].Start <= ranges[merged].End)
            {
                ranges[merged] = (ranges[merged].Start, Math.Max(ranges[merged].End, ranges[index].End));
            }
            else
            {
                ranges[++merged] = ranges[index];
            }
        }

        if (ranges.Count != 0)
        {
            ranges.RemoveRange(merged + 1, ranges.Count - merged - 1);
        }

        return true;
    }

    /// <summary>The counts of the mutations a memo of this cache's state has to see (MetalImageEpochs).</summary>
    public MetalImageEpochs Epochs { get; } = new();

    public bool TryGetImage(ResourceSlotIdentifier imageIdentifier, out MetalCachedImage image)
    {
        using var held = _lock.Hold();
        var found = _slots.TryGet(imageIdentifier);
        image = found!;
        return found is not null;
    }

    private long _aliasesKept;
    private long _aliasPublishes;
    private long _aliasNarrowWrites;
    private long _aliasReadsSkipped;

    /// <summary>
    /// How often an alias was kept instead of dropped, resynchronized, and handed over to a
    /// write over just the bytes the two share.
    /// </summary>
    public (long Kept, long Published, long Narrow, long ReadsSkipped) AliasCounters =>
        (Interlocked.Exchange(ref _aliasesKept, 0), Interlocked.Exchange(ref _aliasPublishes, 0),
         Interlocked.Exchange(ref _aliasNarrowWrites, 0), Interlocked.Exchange(ref _aliasReadsSkipped, 0));

    // SHARPEMU_METAL_V2_ALIAS_SKIP_MISMATCH=0 publishes every GPU-written alias a read
    // overlaps, whatever its layout.
    private static readonly bool AliasReadSkipMismatchEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_ALIAS_SKIP_MISMATCH") != "0";

    // Whether bytes laid out for one image read back as anything but noise through the
    // other: the same tile mode, element size and row stride, so a texel of one is a
    // texel of the other. A depth-tiled shadow array over a render-target-tiled 720p
    // transient, or a 4 byte surface over an 8 byte one, shares addresses and nothing
    // else; on the console such a read returns scrambled bytes too.
    // The row stride is in elements: a block-compressed pitch counts texels, four to a
    // block, so a BC3 surface and the RGBA32Uint view a compute shader writes its blocks
    // through (UE5's virtual texture pool) have the same rows at a quarter of the pitch.
    // Comparing texel pitches skipped every such read, and the pool kept stale tiles.
    // SHARPEMU_METAL_V2_ALIAS_WRITE_SKIP_LAYOUT (on; =0 off) drops, instead of round-tripping through guest memory, the
    // contents of an image another one writes over whole through a texel layout they do not fit (see the overlap loop).
    internal bool AliasWriteSkipLayout { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_ALIAS_WRITE_SKIP_LAYOUT") != "0";

    private long _aliasWritesDiscarded;

    internal long TakeAliasWritesDiscarded() => Interlocked.Exchange(ref _aliasWritesDiscarded, 0);

    internal static bool SameTexelLayout(in ImageDescription a, in ImageDescription b) =>
        a.SameTiling(in b) && a.BytesPerBlock == b.BytesPerBlock &&
        ((ulong)a.BlockExtent.Width * a.BytesPerBlock == (ulong)b.BlockExtent.Width * b.BytesPerBlock ||
         IsOneLevelOf(in a, in b) || IsOneLevelOf(in b, in a));

    // A one-level image placed where a later level of a mip chain starts in one of its layers, with that level's rows,
    // is that level: Ghost of Tsushima's probe encoder writes each BC6H level of its 256x256 cube faces through an
    // R32G32B32A32Uint image of the level's blocks (mip 1 is 32x32 at +0x2000 of each face). Set against the chain's
    // first level, every level past it read as a mismatch, the sampled cube kept an empty mip 1, and the menu katana
    // reflected black.
    private static bool IsOneLevelOf(in ImageDescription level, in ImageDescription chain)
    {
        if (level.Resources.Levels != 1 || chain.Resources.Levels < 2 || chain.Resources.Layers == 0 ||
            level.Data.Address < chain.Data.Address || level.Data.End > chain.Data.End ||
            chain.Data.Size % chain.Resources.Layers != 0)
        {
            return false;
        }

        var sliceStride = chain.Data.Size / chain.Resources.Layers;
        var delta = level.Data.Address - chain.Data.Address;
        var shift = chain.IsBlock ? 2 : 0;
        for (var mip = 1; mip < (int)chain.Resources.Levels; mip++)
        {
            var layout = chain.MipLayout[mip];
            var start = layout.Offset + layout.TailOffset;
            if (layout.Size != 0 && delta >= start && (delta - start) % sliceStride == 0 &&
                (ulong)(layout.Pitch >> shift) * chain.BytesPerBlock == (ulong)level.BlockExtent.Width * level.BytesPerBlock)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Makes this image the one that agrees with guest memory, against every other
    /// cached image over the same bytes. Two images can describe one surface — a depth
    /// buffer that is also sampled as a colour format needs a texture of each — and
    /// then the one the GPU last wrote owns the contents. Publishing it and marking
    /// this one stale is what the old drop-and-recreate did implicitly.
    ///
    /// <paramref name="keepsDepthPlane"/> says the write is to the stencil plane alone.
    ///
    /// Caller holds the lock.
    /// </summary>
    // SHARPEMU_METAL_V2_NEWER_WRITER_WINS=0 restores publishing every GPU-modified alias into the
    // image being acquired, whichever of the two wrote the shared bytes last.
    private static readonly bool NewerWriterWins =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_NEWER_WRITER_WINS") != "0";

    private long _aliasNewerKept;

    /// <summary>Alias syncs that kept this image's newer contents instead of publishing an older alias.</summary>
    public long TakeAliasNewerKept() => Interlocked.Exchange(ref _aliasNewerKept, 0);

    // role names the use for the alias trace: rt, rt-overwrite, rt-load, depth, depth-read, storage, texture, other.
    // replaces: what follows stores every texel of the image; replacesPadding: and every other byte of its range.
    private void SynchronizeAliases(
        ResourceSlotIdentifier imageIdentifier, bool takesGpuOwnership, bool keepsDepthPlane = false,
        string role = "other", bool claimsStencil = true, bool replaces = false, bool replacesPadding = false)
    {
        var image = _slots[imageIdentifier];
        _aliasSyncRole = role;
        var address = image.Description.Data.Address;
        var size = image.Description.Data.Size;
        if (takesGpuOwnership)
        {
            // No lossy image may hold, or be made over, what this image is about to write.
            NoteGpuWrittenImageLocked(image);
        }

        SynchronizeStencilPlanes(imageIdentifier, image, takesGpuOwnership, claimsStencil);
        if (ImageDescription.IsEmptyRange(image.Description.Data) || !_pageOwners.MayHaveOwners(address, size))
        {
            return;
        }

        // An image found alone over its bytes stays alone until an image comes or goes over them,
        // which moves the owner-list counts there: a target bound draw after draw is no longer
        // looked up against every image on its pages each time.
        var pageVersions = _pageOwners.VersionSum(address, size);
        if (image.AlonePageVersions == pageVersions)
        {
            return;
        }

        var kind = !takesGpuOwnership ? SyncRead : keepsDepthPlane ? SyncWriteKeepingDepth : SyncWrite;
        if (AliasSyncSkipEnabled && SyncStillHolds(image, pageVersions, kind))
        {
            _aliasSyncsSkipped++;
            return;
        }

        var alone = true;
        var takesOtherLayouts = !takesGpuOwnership && TakesOtherLayouts(imageIdentifier, image);
        _syncedScratch.Clear();
        _levelSources.Clear();
        _resizedSource = null;
        var writtenBefore = _writebackBytes;
        foreach (var otherIdentifier in FindImagesInRange(address, size, pageOverlap: false))
        {
            if (otherIdentifier == imageIdentifier ||
                _slots.TryGet(otherIdentifier) is not { } other || !other.Overlaps(address, size))
            {
                continue;
            }

            alone = false;
            _syncedScratch.Add(other);
            if (image.SharesOnlyPaddingWith(other, _transfer))
            {
                // Neither reads, writes or publishes a byte of the other's (MetalImageCache.BlockLevels.cs).
                continue;
            }

            if (takesGpuOwnership && other.IsWindowLinearView)
            {
                // This image is about to write bytes the window view reads in place, and
                // the write lands in a texture, not in guest memory.
                PromoteLinearView(other);
            }

            // An image that owes its stencil alone holds nothing newer of the depth bytes shared here than their owner does,
            // and its stencil lies elsewhere: it stays owed whoever takes these bytes (MetalImageCache.DepthPlaneIdle.cs).
            var owesStencilAlone = other.OwesStencilAlone;
            var otherOwedGuestMemory = other.IsGpuModified && !owesStencilAlone;
            var dropsTexels = false;
            if (otherOwedGuestMemory)
            {
                // Only the bytes the two actually share change hands. The overlap may be
                // a fraction of either surface, and publishing or reloading the rest of
                // them moves bytes neither image is asking about: a 64 KiB overlap on a
                // 19 MiB target used to cost a full retile of one and a full detile of
                // the other, every time the pair was used.
                ReportAliasPair(image, other);
                _aliasTraceMark = _writebackBytes;
                _aliasDeviceRefusal = "-";
                var sharedStart = Math.Max(image.Description.Data.Address, other.Description.Data.Address);
                var sharedEnd = Math.Min(
                    image.Description.Data.Address + image.Description.Data.Size,
                    other.Description.Data.Address + other.Description.Data.Size);
                var sharedSize = sharedEnd > sharedStart ? sharedEnd - sharedStart : 0;
                var (otherStart, otherEnd) = other.OverlapWithin(sharedStart, sharedSize);
                if (!takesGpuOwnership && TryQueueBlockLevels(image, other))
                {
                    // Copied once every other image has given its bytes (MetalImageCache.BlockLevels.cs).
                    continue;
                }

                if (otherEnd > otherStart && other.IsStaleOver(otherStart, otherEnd))
                {
                    // The other image already gave these bytes up to a write through an
                    // alias and owns only the rest: its texture is stale here, so it has
                    // nothing to publish, and the image that wrote them since - this one,
                    // or one this loop publishes on its own turn - is what holds them.
                    if (takesGpuOwnership && FitsTexels(in image.Description, in other.Description))
                    {
                        // Given up as noise before, perhaps: these texels the other image can read.
                        other.ForgetNoise(otherStart, otherEnd);
                    }

                    continue;
                }

                if (!takesGpuOwnership && ReloadedRunsEnabled && other.OwesNothingOver(otherStart, otherEnd))
                {
                    // As above, and the other has reloaded the run from guest memory since. That did not make it the
                    // run's owner again: the image that took it still holds the newest bytes, and gives them on its own
                    // turn. Settling the run once more would mark this image or the other stale again, whose next bind
                    // does the same to the next one, with nothing written in between (MetalImageCache.ReloadedRuns.cs).
                    _reloadedRunsKept++;
                    ClassifyAlias("reloaded-run", image, other, sharedSize);
                    continue;
                }

                // An image that owes its stencil alone wrote none of these bytes, however late that write was.
                if (NewerWriterWins && image.IsGpuModified && !image.OwesStencilAlone &&
                    image.GpuWriteSequence > other.GpuWriteSequence)
                {
                    // This image wrote the shared bytes after the other did - typically a DCC
                    // fast clear this lookup just materialized - so its texture holds what the
                    // guest last put there. Publishing the other into it would put the older
                    // contents back over the newer: UE5's shadow mask came out of its clear
                    // white, then had the lower half of an overlapping transient copied over
                    // it, and its per-object shadow channel left every character unlit; the
                    // refraction buffer kept stale offsets the same way (the screen blocks).
                    // The other gives the run up instead, and takes it back from this image
                    // through the ordinary path when it is used again.
                    if (!TryHandOverAliasRun(other, otherStart, otherEnd, out _))
                    {
                        WriteBackToGuest(other, MetalWritebackCause.ImageOverlap);
                        other.ClearGpuModified();
                        other.MarkCpuDirty(MetalImageDirtyCause.AliasWrite);
                    }

                    _aliasNewerKept++;
                    NoteAliasPublication("newer-kept", image, other, otherOwedGuestMemory, otherStart, otherEnd);
                    continue;
                }

                if (replaces && TryGiveUpReplacedRun(other, image, otherStart, otherEnd, replacesPadding))
                {
                    // This image's pass writes all of it before anything reads it, so neither the pass nor the other
                    // image has a use for what its texels held; what its padding shares with the other image was just
                    // published (MetalImageCache.ReplacedRuns.cs).
                    other.MarkCpuDirty(MetalImageDirtyCause.AliasWrite, otherStart, otherEnd);
                    _aliasDiscarded++;
                    _aliasDiscardedBytes += (long)sharedSize;
                    ClassifyAlias("replaced-run", image, other, sharedSize);
                    continue;
                }

                if (!replaces && TryQueueResizedSibling(image, other, takesGpuOwnership) && !takesGpuOwnership)
                {
                    // Copied after the loop (MetalImageCache.ResizeSiblings.cs); the other keeps its bytes.
                    _aliasPublishes++;
                    NoteAliasPublication("resized-sibling", image, other, otherOwedGuestMemory, otherStart, otherEnd);
                    continue;
                }

                if ((image.Description.Data.Address != other.Description.Data.Address ||
                     image.Description.Data.Size != other.Description.Data.Size) &&
                    TryPublishAliasLayerSubset(image, other, takesGpuOwnership, otherStart, otherEnd))
                {
                    // Whole layers laid out alike: a slice copy is what the round trip would leave in this
                    // texture (MetalImageCache.AliasSubset), and it settled the other image's ownership by use.
                    _aliasPublishes++;
                    NoteAliasPublication("device-subset", image, other, otherOwedGuestMemory, otherStart, otherEnd);
                    continue;
                }

                var reusesBefore = _deviceAliasReuses;
                if (TryPublishAliasOnDevice(image, other))
                {
                    _aliasPublishes++;
                    NoteAliasPublication(
                        _deviceAliasReuses != reusesBefore ? "on-device-reuse" : "on-device",
                        image, other, otherOwedGuestMemory, otherStart, otherEnd);
                    // A device copy leaves the source GPU-modified, so a write through this
                    // image still has to take ownership from it, or both would publish.
                    if (takesGpuOwnership)
                    {
                        GiveUpDepthPlaneLocked(other);
                        other.MarkCpuDirty(MetalImageDirtyCause.AliasWrite);
                    }

                    continue;
                }

                var (dirtyStart, dirtyEnd) = image.OverlapWithin(sharedStart, sharedSize);
                if (!takesGpuOwnership && AliasReadSkipMismatchEnabled &&
                    !(takesOtherLayouts && !other.Description.IsDepth) &&
                    !SameTexelLayout(in image.Description, in other.Description) &&
                    // A clear reads the same through any layout, and what this image gave up there is all it has instead.
                    !(other.HoldsClear && (image.NoiseOverlaps(dirtyStart, dirtyEnd) ||
                        IsResizeSibling(in image.Description, in other.Description))))
                {
                    // A read through a layout the written bytes do not fit gets noise on the
                    // console and would get noise here, after a retile of the other image
                    // out and this one back in. Demon's Souls binds a shadow array over the
                    // memory its 720p post-process transients reuse and never samples it in
                    // scenes without shadow casters: three such round trips a frame at the
                    // title. The texture keeps what it last held; the other stays
                    // GPU-modified, so a reader whose layout does fit is still served. What this image gave up
                    // to such a write stays stale, and its refresh leaves it (KeepsNoiseForRead).
                    _aliasReadsSkipped++;
                    NoteAliasPublication("read-skip-layout", image, other, otherOwedGuestMemory, otherStart, otherEnd);
                    continue;
                }

                var noise = takesGpuOwnership && !keepsDepthPlane && IsNoiseToWriter(in image.Description, other);
                var otherOwnsRun = noise && !other.StaleOverlaps(otherStart, otherEnd);
                if (noise && TryGiveUpReplacedRun(other, image, otherStart, otherEnd, replacesPadding: true))
                {
                    // Bytes the write cannot read as anything but noise (MetalImageCache.AliasNoise.cs).
                    MarkDropped(other, otherStart, otherEnd);
                    if (DiffersInRowLengthOnly(in image.Description, in other.Description))
                    {
                        _aliasNoiseRowOnly++;
                    }

                    KeepTexelsOverNoise(image, dirtyStart, dirtyEnd, otherOwnsRun);
                    _aliasWritesDiscarded++;
                    _aliasLayoutSkips++;
                    _aliasNoiseRuns++;
                    _aliasNoiseBytes += (long)sharedSize;
                    ClassifyAlias("layout-skip-run", image, other, sharedSize);
                    continue;
                }

                var declined = MetalAliasFallbackReason.None;
                if (takesGpuOwnership && TryHandOverAliasRun(other, otherStart, otherEnd, out declined))
                {
                    // The other image keeps GPU ownership of everything but the shared
                    // run, so it is neither written back whole nor reloaded whole: a small
                    // transient placed inside a 4K target costs its own bytes, not the
                    // target's 64 MiB, on every use of the pair.
                    MarkAliasRunDirty(image, dirtyStart, dirtyEnd);
                    _aliasPublishes++;
                    _aliasNarrowWrites++;
                    NoteAliasRoundTrip(whole: false, sharedSize);
                    NoteAliasPublication("narrow-write", image, other, otherOwedGuestMemory, otherStart, otherEnd);
                    continue;
                }

                if (takesGpuOwnership && declined == MetalAliasFallbackReason.RunPastHalf &&
                    !other.Description.HasStencil && DropsTexels(in image.Description, other) &&
                    !(other.IsCpuDirty && (otherStart < other.DirtyStart || otherEnd > other.DirtyEnd)))
                {
                    // The same over most of the other image: it keeps GPU ownership of the rest, as a
                    // hand-over leaves it, but nothing publishes the run - its bytes do not fit this layout - and this
                    // image does not reload it. Guest memory there is stale until this image's own write is published.
                    MarkDropped(other, otherStart, otherEnd);
                    _aliasWritesDiscarded++;
                    _aliasLayoutSkips++;
                    ClassifyAlias("layout-skip-run", image, other, sharedSize);
                    continue;
                }

                // Whether the other image is dropped for its layout alone: its own next read keeps what it holds.
                var discard = takesGpuOwnership && declined == MetalAliasFallbackReason.RunIsWholeOther &&
                    ((dropsTexels = DropsTexels(in image.Description, other)) ||
                     (replaces && ReplacedRunsEnabled && !other.Description.HasStencil &&
                      (replacesPadding || _transfer.CanDiscardAliasForOverwrite(in image.Description, in other.Description))));
                if (discard)
                {
                    // A write through a layout the other image's bytes do not fit, over all of
                    // them: what this image does not overwrite would read as scrambled bytes on the console,
                    // and the other keeps nothing outside the run, so its contents are dropped instead of
                    // going out through guest memory and back in. The trailing ownership step below still
                    // runs for it.
                    if (noise)
                    {
                        KeepTexelsOverNoise(image, dirtyStart, dirtyEnd, otherOwnsRun);
                    }

                    _aliasWritesDiscarded++;
                    _aliasLayoutSkips++;
                    ClassifyAlias("layout-skip-whole", image, other, sharedSize);
                }
                else if (takesGpuOwnership)
                {
                    // The other image gives up GPU ownership below, and nothing writes back
                    // an image that does not own it: a run published on its own would leave
                    // the rest of the other image in its texture only, for the refresh that
                    // follows to replace with the stale guest bytes.
                    NoteAliasFallback(write: true, declined, image, other, otherOwedGuestMemory, otherStart, otherEnd);
                    WriteBackToGuest(other, MetalWritebackCause.ImageOverlap);
                    NoteAliasRoundTrip(whole: true, sharedSize);
                    NoteAliasPublication("whole-write", image, other, otherOwedGuestMemory, otherStart, otherEnd);
                }
                else
                {
                    var whole = PublishAliasRange(other, sharedStart, sharedSize);
                    NoteAliasRoundTrip(whole != MetalAliasFallbackReason.None, sharedSize);
                    if (whole != MetalAliasFallbackReason.None)
                    {
                        NoteAliasFallback(write: false, whole, image, other, otherOwedGuestMemory, otherStart, otherEnd);
                    }

                    NoteAliasPublication(
                        whole == MetalAliasFallbackReason.None ? "read-run" : "whole-read",
                        image, other, otherOwedGuestMemory, otherStart, otherEnd);
                }

                if (!discard)
                {
                    MarkAliasRunDirty(image, dirtyStart, dirtyEnd);
                }

                _aliasPublishes++;
            }

            if (takesGpuOwnership && keepsDepthPlane && !otherOwedGuestMemory &&
                !(image.Description.HasStencil &&
                  other.Overlaps(image.Description.Stencil.Address, image.Description.Stencil.Size)))
            {
                // A pass that writes only the stencil plane leaves the bytes this image
                // shares with the other one - its depth plane - as they were, so an alias
                // that owed guest memory nothing still agrees with both.
                continue;
            }

            if (takesGpuOwnership)
            {
                // Whatever this image is about to write leaves the others stale - but only
                // over the bytes it shares with them. The rest of the other image already
                // agrees with guest memory when it owes guest memory nothing and its page
                // watch still reports every CPU store, so its next refresh needs only the
                // shared run. Otherwise the whole image is marked as before: an image
                // still GPU-modified here has bytes only its texture holds, and one with
                // no watch may have missed CPU stores a whole refresh would pick up.
                var narrow = (!other.IsGpuModified || owesStencilAlone) && other.IsWatchedWhole;
                if (!owesStencilAlone)
                {
                    other.ClearGpuModified();
                }

                var (staleStart, staleEnd) = other.OverlapWithin(address, size);
                if (dropsTexels && !other.Description.HasStencil)
                {
                    MarkDropped(other, 0, other.Description.Data.Size);
                    continue;
                }

                if (!narrow || staleEnd <= staleStart)
                {
                    (staleStart, staleEnd) = (0, other.Description.Data.Size);
                }

                if (other.NoiseRuns.Length != 0 && DropsTexels(in image.Description, other))
                {
                    // Dropped by an earlier write through a layout it does not fit, and written over by one again.
                    other.MarkUnderNoise(MetalImageDirtyCause.AliasWrite, staleStart, staleEnd, givesUp: false);
                }
                else
                {
                    other.MarkCpuDirty(MetalImageDirtyCause.AliasWrite, staleStart, staleEnd);
                }
            }
        }

        TakeQueuedBlockLevels(image);
        var taken = TakeResizedSibling(image, reads: !takesGpuOwnership);
        _aliasMovedWritebackBytes += _writebackBytes - writtenBefore;
        image.AlonePageVersions = alone ? pageVersions : -1;
        RecordSync(image, alone, pageVersions, kind);
        if (!taken)
        {
            image.SyncedOthers = null;
        }
    }

    // The kinds of alias sync. A write leaves every other image over the bytes cleared of GPU
    // ownership and stale over what they share, so nothing is left for a later sync of any kind to
    // publish or mark; one that keeps the depth plane leaves the others that owed guest memory
    // nothing as they were, which a full write still has to mark. A read can publish others into
    // this image again only while it is the image, not they, that wrote last.
    private const byte SyncRead = 1;
    private const byte SyncWriteKeepingDepth = 2;
    private const byte SyncWrite = 3;

    // Past this many images beside it, an image's syncs always run.
    private const int MaxSyncedOthers = 8;

    // SHARPEMU_METAL_V2_ALIAS_SYNC_SKIP=0 runs every alias sync of an image beside others in full.
    private static readonly bool AliasSyncSkipEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_ALIAS_SYNC_SKIP") != "0";

    private readonly List<MetalCachedImage> _syncedScratch = [];
    private long _aliasSyncsSkipped;

    /// <summary>Alias syncs skipped because the last one left nothing to change; reported and reset.</summary>
    public long TakeAliasSyncsSkipped() => Interlocked.Exchange(ref _aliasSyncsSkipped, 0);

    // Every count here only grows, so the sum moves whenever any of them does.
    private static long SyncVersion(MetalCachedImage image, MetalCachedImage[] others)
    {
        var version = Volatile.Read(ref image.BindingVersion);
        foreach (var other in others)
        {
            version += Volatile.Read(ref other.BindingVersion) + other.ContentVersion;
        }

        return version;
    }

    // Whether the last sync of this image left nothing a sync of this kind would change: the same
    // images over its bytes, none of them (nor this one's binding state) moved since, and a kind
    // that the last one leaves nothing to do for.
    private static bool SyncStillHolds(MetalCachedImage image, long pageVersions, byte kind)
    {
        if (image.SyncedOthers is not { } others || image.SyncedPageVersions != pageVersions ||
            SyncVersion(image, others) != image.SyncedVersion)
        {
            return false;
        }

        return image.SyncedKind switch
        {
            SyncWrite => true,
            SyncWriteKeepingDepth => kind != SyncWrite,
            _ => kind == SyncRead && image.ContentVersion == image.SyncedContent,
        };
    }

    // Caller holds the lock, after the sync's loop: the others' versions as it left them.
    private void RecordSync(MetalCachedImage image, bool alone, long pageVersions, byte kind)
    {
        if (alone || !AliasSyncSkipEnabled ||
            _syncedScratch.Count > (image.HoldsAnyLevels ? MaxSyncedLevelImages : MaxSyncedOthers))
        {
            image.SyncedOthers = null;
            return;
        }

        var others = image.SyncedOthers;
        if (others is null || others.Length != _syncedScratch.Count || !SameImages(others, _syncedScratch))
        {
            others = [.. _syncedScratch];
        }

        image.SyncedOthers = others;
        image.SyncedPageVersions = pageVersions;
        image.SyncedVersion = SyncVersion(image, others);
        image.SyncedContent = image.ContentVersion;
        image.SyncedKind = kind;
    }

    // The reload that ends a read's sync. It is that sync's outcome, not a change since: with nothing else moved, the next
    // sync would publish what is published and have the same bytes loaded again. A record that did not hold before the
    // reload does not hold after it.
    private void RefreshAfterSync(MetalCachedImage image)
    {
        var binding = image.BindingVersion;
        var content = image.ContentVersion;
        RefreshFromGuest(image, reads: true);
        image.SyncedVersion += image.BindingVersion - binding;
        if (image.SyncedContent == content)
        {
            image.SyncedContent = image.ContentVersion;
        }
    }

    private static bool SameImages(MetalCachedImage[] others, List<MetalCachedImage> current)
    {
        for (var index = 0; index < others.Length; index++)
        {
            if (!ReferenceEquals(others[index], current[index]))
            {
                return false;
            }
        }

        return true;
    }

    // Depth images with a stencil plane. The page owner index holds an image's depth
    // bytes only, and the stencil plane lives elsewhere (DB_STENCIL_*_BASE), so an image
    // over those bytes - the R8 view a deferred lighting pass samples the stencil through
    // - would never find the depth image that wrote them.
    private readonly HashSet<ResourceSlotIdentifier> _stencilOwners = new();

    // Moves when an image joins or leaves _stencilOwners (texture memo stamps).
    private long _stencilOwnersVersion;

    /// <summary>
    /// The stencil plane counterpart of the alias rules: the stencil a depth target writes
    /// lands in its texture, and an image that reads those bytes must see it, as one that
    /// writes them must leave the depth image reloading its stencil. A shader that samples
    /// the plane as R8 is how a title tells lit geometry from sky, so a stale plane
    /// unlights the whole scene.
    ///
    /// Caller holds the lock.
    /// </summary>
    private void SynchronizeStencilPlanes(
        ResourceSlotIdentifier imageIdentifier, MetalCachedImage image, bool takesGpuOwnership, bool claimsStencil = true)
    {
        if (!StencilPlaneSyncEnabled || _stencilOwners.Count == 0 ||
            ImageDescription.IsEmptyRange(image.Description.Data))
        {
            return;
        }

        var address = image.Description.Data.Address;
        var size = image.Description.Data.Size;
        var foreignPlanes = !StencilOverlapMemo || image.NoForeignStencilVersion != _stencilOwnersVersion;
        var foundForeign = false;
        if (foreignPlanes)
        {
            foreach (var ownerIdentifier in _stencilOwners)
            {
                if (ownerIdentifier == imageIdentifier || _slots.TryGet(ownerIdentifier) is not { } depth ||
                    !depth.Description.HasStencil || depth.Overlaps(address, size) ||
                    !GuestRangeOverlap.Bytes(depth.Description.Stencil.Address, depth.Description.Stencil.Size, address, size))
                {
                    continue;
                }

                foundForeign = true;
                NoteForeignStencilShare(depth, image);
                if (TracedStencilPlane != 0 && depth.Description.Stencil.Address == TracedStencilPlane)
                {
                    Console.Error.WriteLine(
                        $"[METAL-V2][STENCIL-VIEW] view={image.Description.PixelFormat} {image.Description.Extent.Width}x{image.Description.Extent.Height}s{image.Description.Samples} " +
                        $"v{image.ContentVersion} takesGpu={takesGpuOwnership} depth {depth.Description.Extent.Width}x{depth.Description.Extent.Height} " +
                        $"depthGpu={depth.IsGpuModified} depthStale={depth.StencilPlaneStale}");
                }

                var (start, end) = image.OverlapWithin(depth.Description.Stencil.Address, depth.Description.Stencil.Size);
                var copiedOnDevice = false;
                // A plane the depth image left to the guest (StencilPlaneUnclaimed) holds nothing newer in its texture.
                var depthOwesStencil = !depth.StencilPlaneStale && !depth.StencilPlaneUnclaimed;
                if (depth.IsGpuModified && depthOwesStencil)
                {
                    // Only the depth image's texture holds the stencil: copied straight into this
                    // texture when the device can, and otherwise both planes go out together.
                    copiedOnDevice = TryCopyStencilToColorOnDevice(depth, image);
                    if (!copiedOnDevice)
                    {
                        WriteBackToGuest(depth, MetalWritebackCause.ImageOverlap);
                        MarkAliasRunDirty(image, start, end);
                        _stencilPlanePublishes++;
                    }
                }

                if (takesGpuOwnership)
                {
                    // Written back above if it owed anything. The depth plane its texture holds is
                    // still the newest; only the stencil is this image's from now on, and it is
                    // copied over on the device when the depth image binds next. Reloading both
                    // planes from guest memory instead round-trips the depth plane, and a reload
                    // that does not give back exactly what was written left Black Myth: Wukong's
                    // scene depth as garbage or zeros, every pass that tests or samples it with it.
                    // A depth image that handed its stencil over on the device, or had already
                    // given it up, still owes guest memory its depth plane and keeps it.
                    if (!copiedOnDevice && depthOwesStencil)
                    {
                        depth.ClearGpuModified();
                    }

                    if (StencilDeviceHandOver)
                    {
                        depth.StencilPlaneStale = true;
                    }
                    else
                    {
                        // An unclaimed plane was not published above: the depth plane goes out (without the stencil)
                        // before both reload.
                        if (depth.IsGpuModified)
                        {
                            WriteBackToGuest(depth, MetalWritebackCause.ImageOverlap);
                        }

                        depth.MarkCpuDirty(MetalImageDirtyCause.AliasWrite);
                    }
                }
            }
        }

        if (foreignPlanes && !foundForeign)
        {
            image.NoForeignStencilVersion = _stencilOwnersVersion;
        }

        if (!image.Description.HasStencil)
        {
            return;
        }

        if (!claimsStencil)
        {
            LeaveStencilPlaneToGuest(imageIdentifier, image);
            return;
        }

        image.StencilPlaneUnclaimed = false;
        ClaimSharedStencilPlaneLocked(imageIdentifier, image);

        // A depth image binds: an image that wrote its stencil bytes since hands them over,
        // on the device when it can (the depth plane stays as the texture holds it), and
        // otherwise by publishing them while the depth image reloads both planes from guest
        // memory.
        var stencil = image.Description.Stencil;
        foreach (var otherIdentifier in FindImagesInRange(stencil.Address, stencil.Size, pageOverlap: false))
        {
            if (otherIdentifier == imageIdentifier || _slots.TryGet(otherIdentifier) is not { } other ||
                !other.Overlaps(stencil.Address, stencil.Size) || image.Overlaps(other.Description.Data.Address, other.Description.Data.Size))
            {
                continue;
            }

            NoteForeignStencilShare(image, other);
            var wasModified = other.IsGpuModified;
            var wasStale = image.StencilPlaneStale;
            var wasHeld = image.HoldsStencilFrom(other);
            var handedOver = false;
            if (StencilDeviceHandOver && image.IsCpuDirty && other.IsGpuModified && !other.IsCpuDirty &&
                CanCopyStencilOnDevice(image, other))
            {
                // The depth plane is owed from guest memory (an alias wrote it there) and the stencil from the
                // other image's texture. Publishing that stencil to reload both planes brought back what guest
                // memory last held instead (Ghost of Tsushima's terrain took last frame's stencil); the device copy
                // lands on top of the reload (CompletePendingStencilCopy).
                image.PendingStencilSource = other;
                image.PendingStencilSourceSlot = otherIdentifier;
                handedOver = true;
            }
            else
            {
                handedOver = (other.IsGpuModified || image.StencilPlaneStale) && TryCopyStencilOnDevice(image, other);
            }

            if (TracedStencilPlane != 0 && stencil.Address == TracedStencilPlane)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][STENCIL-HANDOVER] depth=0x{image.Description.Data.Address:X} {image.Description.Extent.Width}x{image.Description.Extent.Height}s{image.Description.Samples} " +
                    $"depthGpu={image.IsGpuModified} depthCpuDirty={image.IsCpuDirty} other={other.Description.PixelFormat} " +
                    $"{other.Description.Extent.Width}x{other.Description.Extent.Height}s{other.Description.Samples} tile={other.Description.TileMode} " +
                    $"tex=0x{other.Texture:X} v{other.ContentVersion} gpuModified={wasModified} cpuDirty={other.IsCpuDirty} " +
                    $"stale={wasStale} held={wasHeld} handedOver={handedOver} takesGpu={takesGpuOwnership}");
            }
            if (!handedOver && other.IsGpuModified)
            {
                // The depth plane is written out first so the reload keeps it, and the
                // other image second so its stencil bytes are the ones left in guest memory.
                WriteBackToGuest(image, MetalWritebackCause.ImageOverlap);
                WriteBackToGuest(other, MetalWritebackCause.ImageOverlap);
                image.MarkCpuDirty(MetalImageDirtyCause.AliasWrite);
                _stencilPlanePublishes++;
            }

            if (takesGpuOwnership)
            {
                // Published above if it owed anything, or now held by the depth image's
                // stencil, so a whole reload loses nothing.
                other.ClearGpuModified();
                other.MarkCpuDirty(MetalImageDirtyCause.AliasWrite);
            }
        }

        if (image.StencilPlaneStale &&
            TryReloadStencilPlaneAloneLocked(image, leavesDepthStale: TakesDepthFromAnotherImageLocked(imageIdentifier, image)))
        {
            // Only the stencil came back from guest memory; the depth plane the texture holds stays as it is.
            image.StencilPlaneStale = false;
        }
        else if (image.StencilPlaneStale)
        {
            // The image that took the stencil over is gone (its bytes were published when it
            // was released): only guest memory has them now. A depth plane still owed goes
            // out first (the writeback leaves the stale stencil out), so the reload keeps it.
            if (image.IsGpuModified)
            {
                WriteBackToGuest(image, MetalWritebackCause.ImageOverlap);
            }

            image.StencilPlaneStale = false;
            image.MarkCpuDirty(MetalImageDirtyCause.AliasWrite);
        }
    }

    // Upstream's DepthTargetUse (GuestImageCache.AcquireDepthTargetCore): the DB reads the stencil plane only with the
    // stencil test enabled and writes it only on a stencil write or clear, so a depth bind that does neither leaves that
    // memory to the guest, which can keep other data there (a colour texture). Such a bind takes no image's bytes over
    // and claims no GPU ownership of the plane: when another image over the plane holds bytes guest memory does not, the
    // depth image's stencil is marked stale (its writeback leaves the plane alone, and the next bind that uses stencil
    // takes the bytes over as above). Caller holds the lock.
    private void LeaveStencilPlaneToGuest(ResourceSlotIdentifier imageIdentifier, MetalCachedImage image)
    {
        // The image owes guest memory nothing: its texture's stencil is what guest memory held at the last upload or
        // publish, so from now on the plane is the guest's and neither the writeback nor a hand-over carries it (upstream:
        // no record claims, uploads or owns the plane). A GPU-modified image that claimed the plane before still owes the
        // stencil that bind wrote, and keeps it until published.
        if (!image.IsGpuModified && !image.StencilPlaneUnclaimed)
        {
            image.StencilPlaneUnclaimed = true;
            _stencilPlanesUnclaimed++;
        }

        var stencil = image.Description.Stencil;
        foreach (var otherIdentifier in FindImagesInRange(stencil.Address, stencil.Size, pageOverlap: false))
        {
            if (otherIdentifier == imageIdentifier || _slots.TryGet(otherIdentifier) is not { } other ||
                !other.Overlaps(stencil.Address, stencil.Size) || image.Overlaps(other.Description.Data.Address, other.Description.Data.Size))
            {
                continue;
            }

            if (other.IsGpuModified && !image.StencilPlaneStale)
            {
                if (TracedImageAddress != 0 && image.Description.Data.Address == TracedImageAddress)
                {
                    Console.Error.WriteLine(
                        $"[METAL-V2][IMAGE-TRACE] stencil left stale: other={other.Description.PixelFormat} " +
                        $"0x{other.Description.Data.Address:X}+0x{other.Description.Data.Size:X} tile={other.Description.TileMode} " +
                        $"depthGpu={image.IsGpuModified} serial={_owner.CurrentSerial} stack={TraceStack()}");
                }

                image.StencilPlaneStale = true;
                _stencilPlanesLeft++;
            }
        }
    }

    private long _stencilPlanesLeft;
    private long _stencilPlanesUnclaimed;

    /// <summary>Depth binds that left a plane their image held nothing newer of to the guest (StencilPlaneUnclaimed).</summary>
    public long TakeStencilPlanesUnclaimed() => Interlocked.Exchange(ref _stencilPlanesUnclaimed, 0);

    /// <summary>
    /// SHARPEMU_METAL_V2_STENCIL_USE=0 makes every depth bind of a surface with stencil claim its plane again, as before
    /// the port of upstream's DepthTargetUse. Tests switch it.
    /// </summary>
    internal static bool StencilUseClaims { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_STENCIL_USE") != "0";

    /// <summary>Depth binds that used no stencil and left a plane another image holds to it (LeaveStencilPlaneToGuest).</summary>
    public long TakeStencilPlanesLeft() => Interlocked.Exchange(ref _stencilPlanesLeft, 0);

    // SHARPEMU_METAL_V2_TRACE_STENCIL_PLANE=<hex address>: every hand-over decision into the depth image whose
    // stencil plane starts there.
    private static readonly ulong TracedStencilPlane =
        ulong.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_TRACE_STENCIL_PLANE"),
            System.Globalization.NumberStyles.HexNumber, null, out var tracedPlane) ? tracedPlane : 0;

    // SHARPEMU_METAL_V2_STENCIL_DEVICE=0 hands a stencil plane written through another image
    // back to its depth image through guest memory again (both planes reloaded).
    private static readonly bool StencilDeviceHandOver =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_STENCIL_DEVICE") != "0";

    private long _stencilDeviceHandOvers;

    // The stencil an 8-bit image over a depth image's stencil bytes holds, copied into the
    // depth texture's stencil plane. Caller holds the lock.
    private bool TryCopyStencilOnDevice(
        MetalCachedImage depth, MetalCachedImage other, bool pending = false, bool leavesDepthStale = false)
    {
        if (!CanCopyStencilOnDevice(depth, other) || (depth.IsCpuDirty && !leavesDepthStale) || (!pending && other.IsCpuDirty))
        {
            return false;
        }

        if (depth.HoldsStencilFrom(other))
        {
            depth.StencilPlaneStale = false;
            return true;
        }

        EnsureSparseBacked(depth);
        var context = _owner.BeginTransfer(MetalTransferCause.Writeback, other.Texture, depth.Texture);
        depth.DeviceCopiedSinceRefresh = true;
        if (!_transfer.TryEncodeStencilFromColor(
                context, in other.Description, other.Texture, in depth.Description, depth.Texture))
        {
            return false;
        }

        // The stencil plane changed on the GPU and guest memory does not have it yet.
        if (DepthPlaneIdle)
        {
            depth.MarkStencilGpuModified();
        }
        else
        {
            depth.MarkGpuModified(depthPlaneChanged: false);
        }

        depth.NoteStencilFrom(other);
        _stencilDeviceHandOvers++;
        return true;
    }

    // Whether the stencil an 8-bit image over a depth image's stencil bytes holds can be copied into the depth
    // texture on the device at all (whatever either image owes guest memory). It asks everything
    // MetalImageTransfer.TryEncodeStencilFromColor does: a copy left for after the reload takes the other image's
    // ownership first, so one refused then would lose what the GPU wrote (another depth target over the plane).
    private static bool CanCopyStencilOnDevice(MetalCachedImage depth, MetalCachedImage other) =>
        StencilDeviceHandOver && depth.Texture != 0 && other.Texture != 0 &&
        !depth.IsWindowLinearView && !other.IsWindowLinearView &&
        depth.FirstLevel == 0 && other.FirstLevel == 0 &&
        other.Description.Data.Address == depth.Description.Stencil.Address &&
        other.Description.Samples == 1 && depth.Description.Samples == 1 &&
        !other.Description.IsBlock && other.Description.BytesPerBlock == 1 && other.Description.Resources.Levels == 1 &&
        other.Description.TransferLayers == 1 && depth.Description.TransferLayers == 1 &&
        other.Description.Extent.Width == depth.Description.Extent.Width &&
        other.Description.Extent.Height == depth.Description.Extent.Height;

    // The stencil copy SynchronizeStencilPlanes left for after the depth image's reload: done once the image
    // holds guest memory again, kept while the reload is still owed. Caller holds the lock.
    private void CompletePendingStencilCopy(MetalCachedImage image)
    {
        if (image.PendingStencilSource is not { } source || image.IsCpuDirty)
        {
            return;
        }

        image.PendingStencilSource = null;
        var live = ReferenceEquals(_slots.TryGet(image.PendingStencilSourceSlot), source);
        if (live && TryCopyStencilOnDevice(image, source, pending: true))
        {
            return;
        }

        // The source went away or cannot be copied: its bytes go back through guest memory as before.
        if (live && source.IsGpuModified)
        {
            WriteBackToGuest(source, MetalWritebackCause.ImageOverlap);
            image.MarkCpuDirty(MetalImageDirtyCause.AliasWrite);
            RefreshFromGuestCore(image);
            _stencilPlanePublishes++;
        }
        else if (live)
        {
            // The bind that left the copy took the source's ownership, so nothing can publish it any more.
            MetalV2Diagnostics.WarnOnce(
                "stencil-pending-copy-lost",
                $"A stencil left to be copied after its depth image's reload could not be: plane=0x{image.Description.Stencil.Address:X16} " +
                $"source={source.Description.PixelFormat} {source.Description.Extent.Width}x{source.Description.Extent.Height}.");
        }
    }

    // SHARPEMU_METAL_V2_STENCIL_TO_COLOR_DEVICE=0 publishes a depth image's GPU-written
    // stencil to the 8-bit image over it through guest memory again (both planes written
    // back, the 8-bit image reloaded).
    private static readonly bool StencilToColorOnDevice =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_STENCIL_TO_COLOR_DEVICE") != "0";

    private long _stencilColorCopies;

    // The stencil plane a GPU-modified depth image's texture holds, copied into the 8-bit
    // image over its bytes. The depth image stays GPU-modified and owes guest memory both
    // planes as before; the 8-bit image owes it nothing. Caller holds the lock.
    private bool TryCopyStencilToColorOnDevice(MetalCachedImage depth, MetalCachedImage image)
    {
        if (!StencilToColorOnDevice || !StencilDeviceHandOver || depth.Texture == 0 || image.Texture == 0 ||
            (depth.IsCpuDirty && !depth.OwesStencilAlone) || image.IsGpuModified ||
            depth.IsWindowLinearView || image.IsWindowLinearView ||
            depth.FirstLevel != 0 || image.FirstLevel != 0 ||
            !image.Description.SameTiling(in depth.Description) ||
            image.Description.Data.Address != depth.Description.Stencil.Address ||
            image.Description.Data.Size > depth.Description.Stencil.Size)
        {
            return false;
        }

        if (image.StillHoldsStencilCopyOf(depth))
        {
            return true;
        }

        EnsureSparseBacked(image);
        var context = _owner.BeginTransfer(MetalTransferCause.Writeback, depth.Texture, image.Texture);
        image.DeviceCopiedSinceRefresh = true;
        if (!_transfer.TryEncodeColorFromStencil(
                context, in depth.Description, depth.Texture, in image.Description, image.Texture))
        {
            return false;
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded(ProfileLabel("stencil-to-color", in image.Description));
        }
        if (TracedImageAddress != 0 && depth.Description.Data.Address == TracedImageAddress && _tracedUploads++ < 200)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][IMAGE-TRACE] stencil-to-color into 0x{image.Description.Data.Address:X} " +
                $"serial={_owner.CurrentSerial} stack={TraceStack()}");
        }

        // The whole image is the plane's bytes, and its texture now holds them.
        image.RefreshComplete();
        image.NoteStencilCopyOf(depth);
        _stencilColorCopies++;
        return true;
    }

    /// <summary>Stencil planes copied into the 8-bit image over them on the device.</summary>
    public long TakeStencilColorCopies() => Interlocked.Exchange(ref _stencilColorCopies, 0);

    private long _stencilPlanePublishes;

    // The plane read on purpose is an 8-bit depth-tiled image at DB_STENCIL_*_BASE. Any
    // other surface over it is memory the title reuses, which the hand-over above treats
    // like any alias; said once per pair, since a whole-plane publish into such a surface
    // is the first thing to rule out when bands of garbage cross a frame.
    private static void NoteForeignStencilShare(MetalCachedImage depth, MetalCachedImage other)
    {
        ref readonly var plane = ref depth.Description.Stencil;
        ref readonly var data = ref other.Description.Data;
        if (data.Address == plane.Address && other.Description.BytesPerBlock == 1 &&
            other.Description.TileMode == GuestTileMode.Depth)
        {
            return;
        }

        MetalV2Diagnostics.WarnOnce(
            $"stencil-plane-foreign:{plane.Address:X}:{data.Address:X}:{other.Description.PixelFormat}",
            $"A surface that is not a view of a stencil plane shares its bytes: plane=0x{plane.Address:X16}+0x{plane.Size:X} " +
            $"surface=0x{data.Address:X16}+0x{data.Size:X} {other.Description.Extent.Width}x{other.Description.Extent.Height} " +
            $"format={other.Description.PixelFormat} tile={other.Description.TileMode}.");
    }

    // SHARPEMU_METAL_V2_STENCIL_PLANES=0 leaves stencil planes unsynchronised again, for a
    // comparison.
    private static readonly bool StencilPlaneSyncEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_STENCIL_PLANES") != "0";

    // An image found clear of every other stencil plane skips the walk until the owner set changes
    // (MetalCachedImage.NoForeignStencilVersion). SHARPEMU_METAL_V2_STENCIL_OVERLAP_MEMO=0 walks it every bind.
    private static readonly bool StencilOverlapMemo =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_STENCIL_OVERLAP_MEMO") != "0";

    /// <summary>Stencil planes handed between a depth image and an image over them.</summary>
    public long TakeStencilPlanePublishes() => Interlocked.Exchange(ref _stencilPlanePublishes, 0);

    public long TakeStencilDeviceHandOvers() => Interlocked.Exchange(ref _stencilDeviceHandOvers, 0);

    // A write through an alias takes over the run a GPU-written image shares with it and
    // leaves that image GPU-modified for the rest: the run is published, so guest memory
    // holds the image's bytes there until the write through the alias lands, and the
    // image is marked stale over the run alone, so its next use reloads just that run.
    // False - and the caller writes the image back whole, as before - unless that reload
    // is certain to be a narrow one: an image dirty over the run while it stays
    // GPU-modified must never be refreshed whole, since that would replace bytes only its
    // texture holds. A run already stale on the image is refused for the same reason
    // when it lies outside the stale interval, which one interval cannot hold apart. With
    // run sets (MetalImageCache.RunSets) it is refused only when the set is full, which the
    // caller's whole writeback then merges by publishing; and a run past half of the image
    // is reloaded alone like any other (NarrowRefreshPastHalf). And it is refused when the runs the
    // image then is stale over could not be reloaded without the bytes around them (TryKeepHandOverReloadNarrow).
    private bool TryHandOverAliasRun(
        MetalCachedImage other, ulong start, ulong end, out MetalAliasFallbackReason declined)
    {
        var runSets = other.RunCapacity > 1;
        declined = !SubRangeTransfersEnabled ? MetalAliasFallbackReason.SubRangeDisabled
            : end <= start ? MetalAliasFallbackReason.EmptyRun
            : other.Description.HasStencil ? MetalAliasFallbackReason.Stencil
            : start == 0 && end >= other.Description.Data.Size ? MetalAliasFallbackReason.RunIsWholeOther
            : !runSets && end - start > other.Description.Data.Size / 2 ? MetalAliasFallbackReason.RunPastHalf
            : runSets && !other.CanAddStaleRun(start, end) ? MetalAliasFallbackReason.RunSetFull
            : !runSets && other.IsCpuDirty && (start < other.DirtyStart || end > other.DirtyEnd)
                ? MetalAliasFallbackReason.OtherDirtyOutsideRun
            : MetalAliasFallbackReason.None;
        if (declined == MetalAliasFallbackReason.RunSetFull)
        {
            _runStats.NoteMerged();
        }

        if (declined != MetalAliasFallbackReason.None)
        {
            return false;
        }

        if (!TryKeepHandOverReloadNarrow(other, start, end, out declined))
        {
            Interlocked.Increment(ref _handOversNotNarrow);
            return false;
        }

        if (!other.IsPublished(start, end) &&
            NoteRefusedReadThrough(other, start, end) &&
            !TryWriteBackRun(other, start, end, MetalWritebackCause.ImageOverlap, out declined))
        {
            return false;
        }

        other.MarkCpuDirty(MetalImageDirtyCause.AliasWrite, start, end);
        return true;
    }

    // Marks the run an image shares with a GPU-written alias stale. An image that is
    // itself GPU-modified may already be stale over a run another alias took from it,
    // and one interval cannot hold two runs with bytes only its texture holds between
    // them - a refresh of the merged interval would replace those bytes with the guest's.
    // The run it holds is refreshed first instead. That is safe here: an alias still
    // owing those bytes overlaps this image too, so this same loop publishes it and marks
    // the run stale again. With run sets only a full set is refreshed first.
    private void MarkAliasRunDirty(MetalCachedImage image, ulong start, ulong end)
    {
        if (image.IsGpuModified && image.IsCpuDirty && end > start &&
            (image.RunCapacity > 1
                ? !image.CanAddStaleRun(start, end)
                : start > image.DirtyEnd || end < image.DirtyStart))
        {
            if (image.RunCapacity > 1)
            {
                _runStats.NoteMerged();
            }

            RefreshFromGuest(image);
        }

        image.MarkCpuDirty(MetalImageDirtyCause.AliasWrite, start, end);
    }

    /// <summary>The texture a shader binds for one image request.</summary>
    public nint AcquireTextureView(ResourceSlotIdentifier imageIdentifier, in ImageRequest request) =>
        AcquireTextureView(imageIdentifier, in request, out _);

    /// <summary>The texture a shader binds for one image request, with its cached gpuResourceID.</summary>
    public nint AcquireTextureView(ResourceSlotIdentifier imageIdentifier, in ImageRequest request, out ulong resourceId)
    {
        LandCompletionStoresUnder(imageIdentifier, in request.Description);
        using var held = _lock.Hold();
        return AcquireTextureViewLocked(imageIdentifier, in request, out resourceId);
    }

    /// <summary>
    /// <see cref="AcquireTextureView(ResourceSlotIdentifier, in ImageRequest, out ulong)"/> for a sampled
    /// binding the caller memoises: in the same hold, the stamp that says when the view it returns is
    /// still what an acquire of the same binding would return (<see cref="TryReacquireTextureView"/>).
    /// <paramref name="requestPagesBefore"/> is <see cref="RequestPageVersions"/> read before the lookup
    /// that found the image; no stamp when an image came or went over the request since. With
    /// <paramref name="scansDcc"/> a request or image with DCC metadata gets one too: the caller scans that metadata itself
    /// before each use of the stamp (<see cref="ScanMemoisedDcc"/>).
    /// </summary>
    public nint AcquireTextureViewForMemo(
        ResourceSlotIdentifier imageIdentifier, in ImageRequest request, long requestPagesBefore,
        out ulong resourceId, out TextureMemoStamp? stamp, bool scansDcc = false)
    {
        LandCompletionStoresUnder(imageIdentifier, in request.Description);
        using var held = _lock.Hold();
        var view = AcquireTextureViewLocked(imageIdentifier, in request, out resourceId);
        stamp = TryStampTextureLocked(imageIdentifier, in request, requestPagesBefore, scansDcc);
        return view;
    }

    /// <summary>Why the last stamp was not taken, or the last reacquire refused (diagnostic counts; under the lock).</summary>
    internal enum MemoRefusal : byte
    {
        None, Deferred, EmptyRange, DccRequest, NoTexture, DccImage, PageVersions, Aliases, Stencil, BindingVersion,
        AliasVersion, DepthClears, Reshaped, Count,
    }

    internal MemoRefusal LastStampRefusal;
    internal MemoRefusal LastReacquireRefusal;

    /// <summary>When a memoised sampled binding still holds; see <see cref="TryStampTextureLocked"/>.</summary>
    internal readonly record struct TextureMemoStamp(
        MetalCachedImage Image, long ImageVersion, ulong RangeStart, ulong RangeSize, long PageVersions, long StencilOwners,
        MetalCachedImage[]? Others = null, long OthersVersion = 0, long DepthClears = -1);

    // The images over the same bytes a memoised binding can stand beside: past this many the
    // binding takes the full acquire every time (LiveSwitches.MemoMaxAliases,
    // SHARPEMU_METAL_V2_MEMO_MAX_ALIASES=<n>). A title that streams its textures through one arena leaves the
    // images of what lay there before under a large new texture: at eight nearly every one of its stale heap entries (~42k
    // of ~43k a window) was refused a stamp and looked up in full each submission, and at 64 still up to 50k a window while
    // it loaded, for as long as 40 seconds. Checking the versions of even a few hundred costs far less than a lookup.

    // Report counters (under the lock): the stamps asked for over more than ManyAliases images, those images, how many of them
    // the guest had written over (CPU-dirty and not GPU-modified), how many of these no recent frame used, and the most over one.
    private const int ManyAliases = 64;
    private long _manyAliasStamps, _manyAliases, _manyAliasesStale, _manyAliasesStaleIdle, _mostAliases;

    private void NoteManyAliases(List<MetalCachedImage> others)
    {
        _manyAliasStamps++;
        _manyAliases += others.Count;
        _mostAliases = Math.Max(_mostAliases, others.Count);
        foreach (var other in others)
        {
            if (other.IsCpuDirty && !other.IsGpuModified)
            {
                _manyAliasesStale++;
                _manyAliasesStaleIdle += IsUnusedForOverlap(other) ? 1 : 0;
            }
        }
    }

    /// <summary>What was counted of bindings that stand beside many images since the last report.</summary>
    internal string TakeManyAliases()
    {
        using var held = _lock.Hold();
        var text = string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"stamps:{_manyAliasStamps},images:{_manyAliases},stale:{_manyAliasesStale},stale_idle:{_manyAliasesStaleIdle},most:{_mostAliases}");
        _manyAliasStamps = _manyAliases = _manyAliasesStale = _manyAliasesStaleIdle = _mostAliases = 0;
        return text;
    }

    // SHARPEMU_METAL_V2_ALIAS_MEMO=0 memoises only an image alone over its bytes, as before.
    private static readonly bool AliasMemoEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_ALIAS_MEMO") != "0";

    // What the acquire of an image beside others depends on: their versions and contents, and the
    // image's own content (a write to it since makes the newer-writer rule act on the others). Each
    // count only grows, so the sum moves whenever any of them does.
    private static long AliasVersion(MetalCachedImage image, MetalCachedImage[] others)
    {
        var version = image.ContentVersion;
        foreach (var other in others)
        {
            version += Volatile.Read(ref other.BindingVersion) + other.ContentVersion;
        }

        return version;
    }

    /// <summary>The owner-list change counts over a request's bytes, read before its lookup.</summary>
    public long RequestPageVersions(in ImageRequest request) =>
        _pageOwners.StampVersionSum(request.Description.Data.Address, request.Description.Data.Size);

    /// <summary>
    /// The stamp of a sampled binding just acquired, or null when it may not be memoised. No depth
    /// image whose stencil plane lies over its bytes and the request's may be there, and no image
    /// whose acquire reads guest DCC metadata (a DCC request or image), which changes without the
    /// cache counting it. The stamp then holds while the image's own
    /// <see cref="MetalCachedImage.BindingVersion"/>, the owner lists over those bytes and the stencil
    /// owners stay as they are and no deferred refresh waits. Up to LiveSwitches.MemoMaxAliases other images may
    /// lie over the bytes too (Black Myth: Wukong's pooled transients: about two thirds of its
    /// unmemoised bindings): the acquire just made left them and the image agreeing, the lookup
    /// picks among the same images by their descriptions, and while none of them nor the image's
    /// contents change (AliasVersion) the next acquire would publish nothing and pick the same image.
    /// With <paramref name="scansDcc"/> the caller reads the DCC metadata of the request before each use, as a lookup does;
    /// an acquire itself reads it only where the image knows its address and not its size (MaterializeSampledDccClear).
    /// Caller holds the lock.
    /// </summary>
    private TextureMemoStamp? TryStampTextureLocked(ResourceSlotIdentifier imageIdentifier, in ImageRequest request, long requestPagesBefore,
        bool scansDcc = false)
    {
        ref readonly var data = ref request.Description.Data;
        LastStampRefusal = _deferredRefreshes.Count != 0 ? MemoRefusal.Deferred
            : ImageDescription.IsEmptyRange(data) ? MemoRefusal.EmptyRange
            : ReadsDccUnseen(in request.Description.Metadata, scansDcc) ? MemoRefusal.DccRequest
            : _slots.TryGet(imageIdentifier) is not { } found || found.Texture == 0 ? MemoRefusal.NoTexture
            : ReadsDccUnseen(in found.Description.Metadata, scansDcc) ? MemoRefusal.DccImage
            : ImageDescription.IsEmptyRange(found.Description.Data) ? MemoRefusal.EmptyRange
            : _pageOwners.StampVersionSum(data.Address, data.Size) != requestPagesBefore ? MemoRefusal.PageVersions
            : MemoRefusal.None;
        if (LastStampRefusal != MemoRefusal.None || _slots.TryGet(imageIdentifier) is not { } image)
        {
            return null;
        }

        var start = Math.Min(data.Address, image.Description.Data.Address);
        var end = Math.Max(data.Address + data.Size, image.Description.Data.Address + image.Description.Data.Size);
        List<MetalCachedImage>? others = null;
        foreach (var other in FindImagesInRange(start, end - start, pageOverlap: false))
        {
            if (other == imageIdentifier)
            {
                continue;
            }

            if (!AliasMemoEnabled || _slots.TryGet(other) is not { } otherImage ||
                (others ??= new List<MetalCachedImage>(2)).Count >= LiveSwitches.MemoMaxAliases.Value)
            {
                LastStampRefusal = MemoRefusal.Aliases;
                return null;
            }

            others.Add(otherImage);
        }

        if (others is { Count: > ManyAliases })
        {
            NoteManyAliases(others);
        }

        if (StencilPlaneOver(start, end - start))
        {
            LastStampRefusal = MemoRefusal.Stencil;
            return null;
        }

        var aliases = others?.ToArray();
        return new TextureMemoStamp(image, image.BindingVersion, start, end - start,
            _pageOwners.StampVersionSum(start, end - start), _stencilOwnersVersion,
            aliases, aliases is null ? 0 : AliasVersion(image, aliases), SampledDepthClearStamp(image, in request));
    }

    private static bool ReadsDccUnseen(in MetadataDescription metadata, bool scansDcc) =>
        metadata.Kind == MetadataKind.Dcc && (!scansDcc || metadata.Range.Size == 0);

    /// <summary>
    /// What <see cref="FindImage"/> does with the DCC metadata of a request, for one whose image <paramref name="stamp"/> names:
    /// a deferred clear the guest or the GPU has written into it since is applied, which moves the image's version and ends the
    /// stamp. False when the image is no longer the one the request finds. The request is the one a lookup gave back.
    /// </summary>
    internal bool ScanMemoisedDcc(ResourceSlotIdentifier imageIdentifier, in ImageRequest request, in TextureMemoStamp stamp)
    {
        bool scanDcc;
        long imageWriteSequence;
        Span<long> layerWrites = stackalloc long[DccLayerWriteStackSlices];
        using (var held = _lock.Hold())
        {
            if (stamp.Image.BindingVersion != stamp.ImageVersion || !ReferenceEquals(_slots.TryGet(imageIdentifier), stamp.Image))
            {
                return false;
            }

            scanDcc = AdoptDccMetadataLocked(imageIdentifier, in request, out imageWriteSequence, ref layerWrites);
        }

        if (scanDcc)
        {
            // The layer the view starts at in the request's own description, as FindImage has it before it places the view.
            MaterializeDccClear(
                imageIdentifier, in request, request.View.BaseLayer - Math.Min(request.View.BaseLayer, request.PlacedLayer),
                imageWriteSequence, layerWrites);
        }

        return true;
    }

    /// <summary>
    /// <see cref="TextureStampMayHold"/> for a caller that skips the reacquire and checks deferred refreshes itself: the
    /// stencil owners are as stamped too, and with <paramref name="imageSetUnchanged"/> (no image came or went since the
    /// pass that last confirmed the stamp) no owner page can have moved.
    /// </summary>
    public bool StampHoldsUnlocked(in TextureMemoStamp stamp, bool imageSetUnchanged) =>
        Volatile.Read(ref stamp.Image.BindingVersion) == stamp.ImageVersion &&
        !WindowViewOwesHeldWrites(stamp.Image) &&
        stamp.StencilOwners == Volatile.Read(ref _stencilOwnersVersion) &&
        (stamp.Others is null || AliasVersion(stamp.Image, stamp.Others) == stamp.OthersVersion) &&
        SampledDepthClearStampHolds(stamp.DepthClears) &&
        (imageSetUnchanged || _pageOwners.StampVersionSum(stamp.RangeStart, stamp.RangeSize) == stamp.PageVersions);

    /// <summary>
    /// Whether a stamp still holds, read without the lock: a hint for skipping the lookup, which
    /// <see cref="TryReacquireTextureView"/> confirms under the lock. <paramref name="ownersAt"/> is where the owner index
    /// (<see cref="MetalImagePageOwners.Changes"/>) stood when a reacquire last found the stamp's page versions unmoved: while
    /// no image came or went anywhere since, they are not summed again.
    /// </summary>
    public bool TextureStampMayHold(in TextureMemoStamp stamp, long ownersAt = -1) =>
        !HasDeferredRefreshes &&
        Volatile.Read(ref stamp.Image.BindingVersion) == stamp.ImageVersion &&
        (stamp.Others is null || AliasVersion(stamp.Image, stamp.Others) == stamp.OthersVersion) &&
        SampledDepthClearStampHolds(stamp.DepthClears) &&
        (ownersAt == _pageOwners.Changes || _pageOwners.StampVersionSum(stamp.RangeStart, stamp.RangeSize) == stamp.PageVersions);

    /// <summary>
    /// A window view reads (or a storage binding of one writes) guest memory in place, so guest memory is never newer
    /// than it (MetalCachedImage.MarkCpuDirty) and a write into its bytes leaves nothing to reload. A GPU write recorded
    /// ahead of the bind and held to an encoder boundary or the commit - a command-processor copy (EncodeOrderedCopies),
    /// a guest fill the open pass holds - is not in guest memory yet when the bound draw or dispatch runs, though, and on
    /// the PS5 (upstream stores a command-processor write at its packet) every later reader sees it. So the bind lands
    /// those writes first, as a buffer binding over them does (OrderAfterDeferredCopies). False when one would still
    /// land after the bind: the caller does the full acquire, which lands it. With nothing held: a count read.
    /// </summary>
    private bool WindowViewOwesHeldWrites(MetalCachedImage image) =>
        image.IsWindowLinearView && ((_guestMemory.OrdersReplacedWindows && image.WindowReplaced) ||
            _owner.HeldWritesTouch(image.Description.Data.Address, image.Description.Data.Size));

    // The images that were made as window views; those that are none any more leave at the next RenewWindowViews.
    private readonly List<MetalCachedImage> _windowViews = new();
    private long _windowViewsRenewed;

    /// <summary>Window views that got their texture again because their window was replaced.</summary>
    internal long WindowViewsRenewed => Volatile.Read(ref _windowViewsRenewed);

    /// <summary>
    /// Windows were replaced: every view in one of them gets a texture over the new window, and what holds the old texture's
    /// handle (memos, bindless tables, the heap) looks again.
    /// </summary>
    internal void RenewWindowViews()
    {
        using var held = _lock.Hold();
        for (var index = _windowViews.Count - 1; index >= 0; index--)
        {
            var image = _windowViews[index];
            if (image.Registered && image.IsWindowLinearView)
            {
                RenewWindowView(image);
            }

            if (!image.Registered || !image.IsWindowLinearView)
            {
                _windowViews[index] = _windowViews[^1];
                _windowViews.RemoveAt(_windowViews.Count - 1);
            }
        }
    }

    // Caller holds the lock. An owned texture, filled as any other image's, where its bytes have no one window any more.
    private void RenewWindowView(MetalCachedImage image)
    {
        if (!image.WindowReplaced || !_guestMemory.OrdersReplacedWindows)
        {
            return;
        }

        var shape = _transfer.ShapeFor(image.Description);
        if (!TryMakeLinearView(in image.Description, ref shape, out var texture, out var window))
        {
            PromoteLinearView(image);
            return;
        }

        RetireImage(image.RenewWindowView(texture, in shape, window));
        _windowViewsRenewed++;
    }

    private void OrderWindowViewAfterHeldWrites(MetalCachedImage image)
    {
        if (!WindowViewOwesHeldWrites(image))
        {
            return;
        }

        ref readonly var data = ref image.Description.Data;
        _owner.LandHeldCopies(data.Address, data.Size);
        if (_owner.HeldWritesTouch(data.Address, data.Size))
        {
            _owner.NoteWindowViewOverHeldWrite(data.Address, data.Size);
        }
    }

    private nint AcquireTextureViewLocked(ResourceSlotIdentifier imageIdentifier, in ImageRequest request, out ulong resourceId)
    {
        // An attachment waiting for its pass is not marked written yet; anything bound
        // now must see it the way the acquire left it before the wait existed.
        DrainDeferredRefreshesLocked();
        var image = _slots[imageIdentifier];
        TouchImage(image);
        var traced = TracedImageAddress != 0 && image.Description.Data.Address == TracedImageAddress &&
            (_tracedAcquires++ < 64 || request.Role == ImageRole.StorageImage && _tracedAcquires < 4000);
        if (traced)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][IMAGE-TRACE] acquire role={request.Role} view={request.View.Type}/{request.View.Format} tex=0x{image.Texture:X} " +
                $"gpuModified={image.IsGpuModified} cpuDirty={image.IsCpuDirty} v{image.ContentVersion} serial={_owner.CurrentSerial}");
        }

        if (request.Role == ImageRole.StorageImage)
        {
            NoteStorageViewFormat(image, in request.View);
            PromoteLinearView(image);
            EnsureStorageUsageLocked(image);
            EnsureSparseBacked(image);
            WatchImage(imageIdentifier);
            if (request.StorageHtileAddress != 0)
            {
                ClearDepthBeforeStoreLocked(image, in request);
            }

            SynchronizeAliases(imageIdentifier, takesGpuOwnership: true, role: "storage");
            OrderWindowViewAfterHeldWrites(image);
            RefreshFromGuest(image);
            // Read or written is not known here: counted as a read (conservative), and as a write of unknown extent.
            NoteRefusedRead(
                image, RefusedRead.Storage, "bind",
                layerMask: LayerMask(request.View.BaseLayer, Math.Max(request.View.LayerCount, 1)));
            NoteRefusedRewrite(image, whole: false);
            image.Uses.Storage = true;
            image.MarkGpuModified();
            image.NoteLayerWrite(request.View.BaseLayer, Math.Max(request.View.LayerCount, 1));
            NoteLinearGpuWrite(image);
            image.GpuWriteSerial = _owner.CurrentSerial;
            image.NoteUse(image.GpuWriteSerial);
        }
        else
        {
            RenewWindowView(image);
            if (image.IsWindowLinearView &&
                (request.Role != ImageRole.Texture || !image.CanWindowViewServe(request.View)))
            {
                // A render target needs an owned texture, and so does a view whose format
                // or component swizzle the window texture cannot give.
                PromoteLinearView(image);
            }

            // Every sampled binding comes through here, the ones that reuse an earlier
            // lookup too, so this is where the texture follows the binding's BASE_LEVEL.
            if (request.Role == ImageRole.Texture)
            {
                FitResidentLevelsLocked(image, in request.View);
            }
            else
            {
                PromoteLinearView(image);
            }

            WatchImage(imageIdentifier);
            if (request.Role == ImageRole.Texture && request.TextureHtileAddress != 0)
            {
                _ = ClearDepthLayersBeforeUseLocked(image, in request, request.TextureHtileAddress, filledOnly: true);
            }

            if (!TrySampleStencilAlone(imageIdentifier, image, in request))
            {
                SynchronizeAliases(imageIdentifier, takesGpuOwnership: false, role: "texture");
                OrderWindowViewAfterHeldWrites(image);
                RefreshAfterSync(image);
            }

            NoteRefusedSampled(image, request.View.BaseLayer, request.View.LayerCount);
            image.Uses.Texture = true;
            image.NoteUse(_owner.CurrentSerial);
        }

        // A depth surface sampled while its HTILE holds a clear the next depth bind would load reads the cleared value
        // (MetalImageCache.SampledDepthClear.cs).
        if (request.Role == ImageRole.Texture && SampleClearsDepthLocked(image) is { } pendingClear)
        {
            ClearDepthBeforeSampleLocked(imageIdentifier, image, pendingClear);
        }

        MaterializeSampledDccClear(imageIdentifier, image, in request);
        if (request.Role == ImageRole.Texture && image.Description.IsDepth &&
            TryDepthTwinView(image, in request.View, out var depthView))
        {
            // A colour twin sampled through the depth texture: a same-format view, whose
            // swizzle needs no usage the depth texture lacks.
            EnsureSparseViewLocked(image, in depthView);
            return image.GetOrCreateView(depthView, out resourceId);
        }

        EnsureViewUsageLocked(image, in request.View);
        var acquired = image.GetOrCreateView(request.View, out resourceId);
        if (traced)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][IMAGE-TRACE]   -> tex=0x{image.Texture:X} view=0x{acquired:X} gpuModified={image.IsGpuModified} " +
                $"cpuDirty={image.IsCpuDirty} v{image.ContentVersion}");
        }

        return acquired;
    }

    private int _tracedAcquires;

    /// <summary>
    /// The per-use part of <see cref="AcquireTextureView(ResourceSlotIdentifier, in ImageRequest, out ulong)"/>
    /// for a sampled binding memoised with <paramref name="stamp"/>: while the stamp holds nothing can
    /// have changed which view the binding resolves to or what acquiring it does first, so the view it
    /// got then still holds. The image still notes the use and fits its resident levels to the
    /// binding (a reshape moves its version and answers false). False sends the caller to the full
    /// acquire.
    /// </summary>
    /// <summary>
    /// Stamps the images of a memoised bindless table as this submission's, as reacquiring each view
    /// would (<see cref="TryReacquireTextureView"/>): the caller has seen that nothing a binding resolves
    /// to has changed since the stamps were taken.
    /// </summary>
    public void NoteMemoisedTextureUses(ReadOnlySpan<TextureMemoStamp?> stamps)
    {
        using var held = _lock.Hold();
        var serial = _owner.CurrentSerial;
        foreach (var stamp in stamps)
        {
            if (stamp is { } taken)
            {
                TouchImage(taken.Image);
                taken.Image.NoteUse(serial);
            }
        }
    }

    public bool TryReacquireTextureView(ResourceSlotIdentifier imageIdentifier, in ImageRequest request, in TextureMemoStamp stamp)
    {
        using var held = _lock.Hold();
        return TryReacquireTextureViewHeld(imageIdentifier, in request, in stamp);
    }

    /// <summary>
    /// One hold of the cache lock for a run of <see cref="TryReacquireTextureViewHeld"/> calls: a stage
    /// that binds eight memoised textures takes the lock once instead of eight times, which is
    /// eight fewer chances to queue behind an upload, a compile or a fault handler. Nothing between
    /// the hold and its end may take the cache lock again (the lock is not reentrant).
    /// </summary>
    internal SharpEmu.HLE.GpuMemory.RegionLock.Held HoldForReacquire() => _lock.Hold();

    // Whether the stencil plane of a depth image lies over these bytes. Caller holds the lock.
    private bool StencilPlaneOver(ulong start, ulong size)
    {
        foreach (var ownerIdentifier in _stencilOwners)
        {
            if (_slots.TryGet(ownerIdentifier) is { } depth && depth.Description.HasStencil &&
                GuestRangeOverlap.Bytes(depth.Description.Stencil.Address, depth.Description.Stencil.Size, start, size))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// The stamp for the stencil planes as they are now, when none of them lies over its bytes: one that came or went
    /// elsewhere is no reason to look the binding up again. The caller holds the lock.
    /// </summary>
    internal bool TryRestampStencilHeld(in TextureMemoStamp stamp, out TextureMemoStamp restamped)
    {
        restamped = stamp with { StencilOwners = _stencilOwnersVersion };
        return !StencilPlaneOver(stamp.RangeStart, stamp.RangeSize);
    }

    /// <summary>Moves with the stencil planes a stamp must not overlap (<see cref="TextureMemoStamp"/>).</summary>
    internal long StencilOwnersVersion => Volatile.Read(ref _stencilOwnersVersion);

    /// <summary>
    /// Whether a change of the stamp's images is all that can end it while the image set and the stencil owners stay: not
    /// when a pending depth clear can (<see cref="SampledDepthClearStampHolds"/>), or a write held over a window view.
    /// </summary>
    internal static bool EndsOnlyWithItsImages(in TextureMemoStamp stamp) =>
        stamp.DepthClears < 0 && !stamp.Image.IsWindowLinearView;

    /// <summary>The uses <see cref="TryReacquireTextureViewHeld"/> notes, for an image whose bindings all still hold. The
    /// caller holds the lock.</summary>
    internal void NoteTextureUseHeld(MetalCachedImage image)
    {
        TouchImage(image);
        image.NoteUse(_owner.CurrentSerial);
    }

    /// <summary>
    /// <see cref="NoteTextureUseHeld"/> for all the images that joined <paramref name="shared"/>, in one step. The first use of a
    /// frame is noted in each of them, which keeps the tick of the use before it (<see cref="TouchImage"/>); after that a use
    /// moves nothing but the two values the images share. The caller holds the lock.
    /// </summary>
    internal void NoteSharedUseHeld(MetalImageSharedUse shared, Dictionary<MetalCachedImage, int>.KeyCollection images)
    {
        if (shared.Tick < _frameStartTick)
        {
            foreach (var image in images)
            {
                NoteTextureUseHeld(image);
            }
        }

        shared.Tick = _collectionTick;
        shared.Serial = _owner.CurrentSerial;
        if (SharpEmu.Logging.MemoryTelemetry.Enabled)
        {
            shared.Timestamp = Volatile.Read(ref MetalCachedImage.AccessClock);
        }
    }

    /// <summary>The image is one of those whose uses are noted in <paramref name="shared"/>, from now on.</summary>
    internal void JoinSharedUse(MetalCachedImage image, MetalImageSharedUse shared)
    {
        using var held = _lock.Hold();
        // What was noted this frame counts for the image as well now: its last use before the frame is kept first.
        if (shared.Tick >= _frameStartTick)
        {
            TouchImage(image);
        }

        image.JoinSharedUse(shared);
    }

    /// <summary>The image's uses are its own again.</summary>
    internal void LeaveSharedUse(MetalCachedImage image, MetalImageSharedUse shared)
    {
        using var held = _lock.Hold();
        image.LeaveSharedUse(shared);
    }

    /// <summary><see cref="TryReacquireTextureView"/> for a caller that already holds the lock (<see cref="HoldForReacquire"/>).</summary>
    /// <param name="deferredApart">The caller has seen that no waiting attachment is one of the stamp's images
    /// (<see cref="DefersRefreshOfAny"/>).</param>
    internal bool TryReacquireTextureViewHeld(ResourceSlotIdentifier imageIdentifier, in ImageRequest request, in TextureMemoStamp stamp,
        bool deferredApart = false)
    {
        var ownersAt = -1L;
        return TryReacquireTextureViewHeld(imageIdentifier, in request, in stamp, ref ownersAt, deferredApart);
    }

    /// <summary>The same for a holder that keeps where the owner index stood when its stamp was last confirmed
    /// (<see cref="TextureStampMayHold"/>); -1 for a new stamp.</summary>
    internal bool TryReacquireTextureViewHeld(ResourceSlotIdentifier imageIdentifier, in ImageRequest request, in TextureMemoStamp stamp,
        ref long ownersAt, bool deferredApart = false)
    {
        var image = stamp.Image;
        var owners = _pageOwners.Changes;
        LastReacquireRefusal = _deferredRefreshes.Count != 0 && !deferredApart ? MemoRefusal.Deferred
            : !ReferenceEquals(_slots.TryGet(imageIdentifier), image) ? MemoRefusal.NoTexture
            : image.BindingVersion != stamp.ImageVersion ? MemoRefusal.BindingVersion
            : _stencilOwnersVersion != stamp.StencilOwners ? MemoRefusal.Stencil
            : stamp.Others is not null && AliasVersion(image, stamp.Others) != stamp.OthersVersion ? MemoRefusal.AliasVersion
            : !SampledDepthClearStampHolds(stamp.DepthClears) ? MemoRefusal.DepthClears
            : ownersAt != owners && _pageOwners.StampVersionSum(stamp.RangeStart, stamp.RangeSize) != stamp.PageVersions ? MemoRefusal.PageVersions
            : WindowViewOwesHeldWrites(image) ? MemoRefusal.Deferred
            : MemoRefusal.None;
        if (LastReacquireRefusal != MemoRefusal.None)
        {
            return false;
        }

        ownersAt = owners;
        TouchImage(image);
        FitResidentLevelsLocked(image, in request.View);
        if (image.BindingVersion != stamp.ImageVersion)
        {
            LastReacquireRefusal = MemoRefusal.Reshaped;
            return false;
        }

        image.NoteUse(_owner.CurrentSerial);
        return true;
    }

    /// <summary>
    /// A DCC fast clear stays pending until the surface binds as a colour target again.
    /// A shader that samples the surface before that must still see the cleared contents,
    /// and MaterializeDccClear cannot do it: a texture request carries no metadata range
    /// of its own, and the register clear colour it would need is only known while the
    /// surface is a target. What the image remembers from when it *was* a target is
    /// enough, so the clear is materialized here from the tracked state, or from the
    /// guest's own DCC bytes when the fill was never seen.
    ///
    /// Without this a sampled surface reads as its raw DCC-coded bytes: a flat field of
    /// the repeated key with the odd block of real payload, which is what Demon's Souls
    /// showed instead of Boletarian Palace.
    ///
    /// Caller holds the lock.
    /// </summary>
    private void MaterializeSampledDccClear(
        ResourceSlotIdentifier imageIdentifier, MetalCachedImage image, in ImageRequest request)
    {
        const byte DccClearToZero = 0x00;
        ref readonly var description = ref image.Description;
        if (description.Metadata.Kind != MetadataKind.Dcc || description.Metadata.Range.Size != 0 ||
            description.Resources.Levels != 1)
        {
            return;
        }

        var metadataAddress = description.Metadata.Range.Address;
        var sliceSize = description.DccSliceSize;
        var view = request.View;
        var layers = description.TransferLayers;
        WatchOpenedMetadataLocked(metadataAddress, sliceSize * layers);
        for (var layer = view.BaseLayer; layer < view.BaseLayer + view.LayerCount && layer < layers; layer++)
        {
            // A tracked clear only counts when it was a clear to zero: every other code
            // needs the register colour, which a sampled binding does not have.
            var tracked = IsMetadataClearedLocked(metadataAddress, layer, out var trackedValue) &&
                (byte)trackedValue == DccClearToZero;
            GpuClearColor clear = default;
            var guestSlice = 0UL;
            if (!tracked)
            {
                // Metadata that recorded work is still writing is not settled enough to read.
                if (sliceSize == 0 ||
                    _owner.HasPendingGpuWrite(metadataAddress + sliceSize * layer, sliceSize) ||
                    !TryReadGuestDccClear(metadataAddress, sliceSize, layer, out guestSlice, out var code))
                {
                    continue;
                }

                if (FixedDccClearRefusalLocked(imageIdentifier, request.ColorMetadataFormat, code) is { } refusal)
                {
                    ReportFixedDccClearRefused(in description, request.ColorMetadataFormat, guestSlice, code, refusal);
                    continue;
                }

                if (!PackedClearValue.TryDecodeDccColor(
                        request.ColorMetadataFormat, code * 0x01010101u, description.Metadata,
                        allowClearToRegister: false, out clear))
                {
                    continue;
                }

                // Nothing marks the guest bytes, so the claim is what keeps the next
                // sample from clearing over whatever is drawn into the surface in between.
                if (!TryClaimMaterializedDccLocked(imageIdentifier, guestSlice, sliceSize, code) &&
                    !IsClearOfAnotherClassDueLocked(imageIdentifier, guestSlice, code, request.ColorMetadataFormat, layer))
                {
                    Interlocked.Increment(ref _dccRepeatsSkipped);
                    continue;
                }
            }

            // The late rule of DecideDccClear: keys a host fill wrote stand for the layer as it was then; a layer the GPU
            // wrote after the fill keeps that write, and the keys are consumed without the clear.
            if (_dccKeyFills.Count != 0 && sliceSize != 0)
            {
                var sliceAddress = metadataAddress + sliceSize * layer;
                var keys = _dccKeyFills.Newest(sliceAddress, sliceSize);
                if (keys >= 0)
                {
                    _dccKeyFills.Forget(sliceAddress, sliceSize);
                    if (image.LayerWriteSequence(layer) > keys)
                    {
                        Interlocked.Increment(ref _dccLateClearsSkipped);
                        if (tracked)
                        {
                            SetMetadataSliceLocked(metadataAddress, layer, false);
                        }

                        continue;
                    }
                }
            }

            ClearImageRange(imageIdentifier, request.ColorMetadataFormat, new SubresourceRange(view.BaseLevel, 1, layer, 1), in clear);
            Interlocked.Increment(ref _sampledDccClears);
            if (tracked)
            {
                SetMetadataSliceLocked(metadataAddress, layer, false);
            }
            else
            {
                NoteDccClearedLocked(imageIdentifier, guestSlice, request.ColorMetadataFormat, layer, in clear);
            }
        }
    }

    /// <summary>
    /// The DCC key of one layer, when every byte of that layer's metadata slice carries
    /// it. A slice that is not uniform is not a fast clear and is left alone.
    ///
    /// Caller holds the lock.
    /// </summary>
    private bool TryReadGuestDccClear(ulong address, ulong sliceSize, uint layer, out ulong guestSlice, out byte code)
    {
        guestSlice = 0;
        code = 0;
        const ulong MetadataBlockSize = 0x1000;
        if (sliceSize == 0 || sliceSize % MetadataBlockSize != 0 || address % MetadataBlockSize != 0 ||
            sliceSize > ulong.MaxValue / (layer + 1UL))
        {
            return false;
        }

        guestSlice = address + (sliceSize * layer);
        Span<byte> firstByte = stackalloc byte[1];
        if (!_backing.TryReadBacking(guestSlice, firstByte))
        {
            return false;
        }

        code = firstByte[0];
        var buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(
            checked((int)Math.Min(sliceSize, 64 * 1024)));
        try
        {
            return IsUniformSlice(guestSlice, sliceSize, code, buffer);
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private long _sampledDccClears;

    /// <summary>How many sampled surfaces had a pending DCC clear materialized.</summary>
    public long TakeSampledDccClears() => Interlocked.Exchange(ref _sampledDccClears, 0);

    /// <param name="deferRefresh">
    /// The caller begins a pass on the view before anything else uses the image, or drains
    /// the wait (MetalImageCache.DeferredRefresh): the upload of a CPU-dirty image is left
    /// to that pass.
    /// </param>
    public nint AcquireColorTargetView(
        ResourceSlotIdentifier imageIdentifier, in ImageRequest request, bool deferRefresh = false)
    {
        LandCompletionStoresUnder(imageIdentifier, in request.Description);
        using var held = _lock.Hold();
        var image = _slots[imageIdentifier];
        DrainOverlappingDeferredRefreshesLocked(image);
        TouchImage(image);
        PromoteLinearView(image);
        EnsureViewUsageLocked(image, in request.View);
        WatchImage(imageIdentifier);
        var deferAliases = deferRefresh && AliasTransitionsEnabled && CanDeferRefresh(image) &&
            !image.Description.HasStencil && !image.Description.IsBlock && !image.Description.IsVolume &&
            image.Description.Resources.Levels == 1 && image.Description.TransferLayers == 1;
        if (!deferAliases) SynchronizeAliases(imageIdentifier, takesGpuOwnership: true, role: "rt");
        // The pass about to begin may clear or overwrite all of it; BeginRendering decides
        // whether the upload is worth making (MetalImageCache.DeferredRefresh).
        var defer = deferRefresh && (CanDeferRefresh(image) || CanDeferLayerRefresh(image));
        // Stale layers the view does not name need no pass to decide them: they stay stale and nothing waits.
        var keepStale = defer && TryKeepOtherLayersStaleLocked(image, request.View.BaseLayer, request.View.LayerCount);
        defer &= !keepStale;
        if (!defer && !keepStale)
        {
            RefreshFromGuest(image);
        }

        // After the upload, which gives back the tiles of layers whose guest bytes are zero:
        // the pass writes these layers (a sparse image never waits for its pass to upload).
        MapSparseLayers(image, request.View.BaseLayer, request.View.LayerCount);
        image.Uses.RenderTarget = true;
        if (request.Description.Metadata.Kind == MetadataKind.Dcc && request.Description.Metadata.Range.Size == 0)
        {
            var changed = !MetalImageEpochs.SameMetadata(in image.Description.Metadata, in request.Description.Metadata);
            image.Description.Metadata = request.Description.Metadata;
            RegisterDccMetadata(request.Description);
            if (changed)
            {
                image.BumpBindingVersion();
                Epochs.NoteShapeChanged();
            }
        }

        if (defer)
        {
            image.NoteUse(_owner.CurrentSerial);
            var deferredView = image.GetOrCreateView(request.View);
            DeferRefreshLocked(deferredView, imageIdentifier, image, depth: false, stencilOnly: false, deferAliases,
                request.View.BaseLayer, request.View.LayerCount);
            return deferredView;
        }

        if (keepStale)
        {
            image.MarkGpuModifiedKeepingStale();
        }
        else
        {
            image.MarkGpuModified();
        }

        image.NoteLayerWrite(request.View.BaseLayer, request.View.LayerCount);
        NoteLinearGpuWrite(image);
        image.GpuWriteSerial = _owner.CurrentSerial;
        image.NoteUse(image.GpuWriteSerial);
        return image.GetOrCreateView(request.View);
    }

    /// <summary>
    /// A depth bind acquired as read-only (<see cref="AcquireDepthTargetView"/> with writes false) that loads the clear
    /// its HTile state holds, which the acquisition itself registered: the load writes the surface, so the image takes
    /// ownership of its bytes and is GPU-modified as after a writing bind (upstream GuestImageCache.MarkDepthTargetCleared:
    /// MarkImageGpuWrite of the whole image). A bind that neither tests, writes nor clears stencil
    /// (<paramref name="usesStencil"/> false) leaves the stencil plane to the guest here too (upstream DepthTargetUse).
    /// </summary>
    public void MarkDepthTargetCleared(ResourceSlotIdentifier imageIdentifier, in ImageRequest request, bool usesStencil = true)
    {
        using var held = _lock.Hold();
        if (_slots.TryGet(imageIdentifier) is not { } image)
        {
            return;
        }

        Interlocked.Increment(ref _readOnlyDepthClearLoads);
        WatchImage(imageIdentifier);
        SynchronizeAliases(imageIdentifier, takesGpuOwnership: true, role: "depth-clear-load",
            claimsStencil: usesStencil || !StencilUseClaims);
        RefreshFromGuest(image);
        MapSparseLayers(image, request.View.BaseLayer, request.View.LayerCount);
        image.MarkGpuModified();
        image.NoteLayerWrite(request.View.BaseLayer, request.View.LayerCount);
        NoteLinearGpuWrite(image);
        image.GpuWriteSerial = _owner.CurrentSerial;
    }

    /// <summary>
    /// Tests: a writeback of an image this answers true for records nothing (<see cref="MetalWritebackOutcome.Failed"/>), as
    /// one whose guest memory has no window does. Null in the emulator.
    /// </summary>
    internal Func<MetalCachedImage, bool>? RefuseWritebackForTest { get; set; }

    private long _readOnlyDepthClearLoads;
    private long _movedStencilPlanes;
    private long _stencilPlaneMovesRefused;

    /// <summary>Stencil plane moves put off because the old plane's writeback recorded nothing (AcquireDepthTargetView).</summary>
    public long TakeStencilPlaneMovesRefused() => Interlocked.Exchange(ref _stencilPlaneMovesRefused, 0);

    /// <summary>Depth binds that moved the image's stencil plane (AcquireDepthTargetView).</summary>
    public long TakeMovedStencilPlanes() => Interlocked.Exchange(ref _movedStencilPlanes, 0);

    /// <summary>Read-only depth binds that loaded an HTile clear their acquisition registered (MarkDepthTargetCleared).</summary>
    public long TakeReadOnlyDepthClearLoads() => Interlocked.Exchange(ref _readOnlyDepthClearLoads, 0);

    /// <param name="writes">
    /// False when the pass only tests against the target: no depth or stencil write and
    /// no load clear. Such a pass reads the image like a sampled texture, so it neither
    /// takes the bytes from the image's aliases nor leaves the image owing guest memory a
    /// writeback - which is what made SILENT HILL retile its 4K depth plane out and back
    /// through the R32 alias it samples for every soft-particle draw.
    /// </param>
    /// <param name="writesDepth">
    /// False when what the pass writes is the stencil plane alone. The depth plane then
    /// stays what it was, and so does every alias that holds a copy of it.
    /// </param>
    /// <param name="deferRefresh">As for <see cref="AcquireColorTargetView"/>.</param>
    /// <param name="usesStencil">
    /// False when the pass neither tests nor writes stencil: the stencil plane stays the guest's memory
    /// (LeaveStencilPlaneToGuest, upstream DepthTargetUse).
    /// </param>
    /// <param name="usesDepth">
    /// False when the pass neither tests, bounds, writes nor clears depth: a depth plane guest memory has newer bytes of may
    /// stay stale then (TryLeaveDepthPlaneStale).
    /// </param>
    public nint AcquireDepthTargetView(
        ResourceSlotIdentifier imageIdentifier,
        in ImageRequest request,
        bool writes = true,
        bool writesDepth = true,
        bool deferRefresh = false,
        bool usesStencil = true,
        bool usesDepth = true)
    {
        LandCompletionStoresUnder(imageIdentifier, in request.Description);
        using var held = _lock.Hold();
        var image = _slots[imageIdentifier];
        DrainOverlappingDeferredRefreshesLocked(image);
        TouchImage(image);
        PromoteLinearView(image);
        writes |= !ReadOnlyDepthPassesEnabled;

        writesDepth |= !ReadOnlyDepthPassesEnabled;
        var stencilOnly = writes && !writesDepth && image.Description.HasStencil;
        if (writes)
        {
            WatchImage(imageIdentifier);
        }

        var stencil = request.Description.HasStencil
            ? ImageStencilPlane(in image.Description, in request.Description)
            : default;
        // The surface bound again with its stencil plane somewhere else (upstream 8b5ac76eb, DetachMovedStencilPlane): the
        // stencil the GPU wrote belongs to the former plane, so it goes there before the image takes the other plane, and
        // the image then loads the new plane's bytes (below) instead of writing its old stencil over them.
        var stencilMoved = request.Description.HasStencil && image.Description.HasStencil &&
            ImageDescription.IsValidRange(image.Description.Stencil) && stencil != image.Description.Stencil;
        if (stencilMoved)
        {
            Interlocked.Increment(ref _movedStencilPlanes);
            if (image.IsGpuModified && WriteBackToGuest(image, MetalWritebackCause.ImageOverlap) == MetalWritebackOutcome.Failed)
            {
                // Nothing went out: the texture alone holds the GPU's depth and the old plane's stencil, and the reload
                // below would destroy them. The image keeps its plane for this bind (counted, warned once); a later bind
                // moves it once the writeback can be recorded.
                Interlocked.Increment(ref _stencilPlaneMovesRefused);
                MetalV2Diagnostics.WarnOnce(
                    "stencil-plane-move-refused",
                    $"A depth surface bound with its stencil plane moved could not publish its old plane first; it keeps " +
                    $"the old plane for now: address=0x{image.Description.Data.Address:X16} " +
                    $"old=0x{image.Description.Stencil.Address:X16} new=0x{stencil.Address:X16}.");
                stencil = image.Description.Stencil;
                stencilMoved = false;
            }
        }

        // A bind that neither tests nor writes stencil leaves the plane to the guest (LeaveStencilPlaneToGuest); one that
        // moves the plane has already published the old one and reloads the new one below either way.
        var stencilAlone = !usesDepth && !writesDepth && usesStencil && request.Description.HasStencil &&
            stencil == image.Description.Stencil && TryAcquireStencilAlone(imageIdentifier, image, writes);
        if (!stencilAlone)
        {
            SynchronizeAliases(
                imageIdentifier, takesGpuOwnership: writes, keepsDepthPlane: stencilOnly, role: writes ? "depth" : "depth-read",
                claimsStencil: usesStencil || stencilMoved || !StencilUseClaims);
        }

        if (writesDepth && image.OwesStencilAlone && image.IsCpuDirty)
        {
            // The stencil goes out, and what is left is an image guest memory holds all of: a pass that overwrites its
            // depth plane needs no reload of it.
            WriteBackToGuest(image, MetalWritebackCause.ImageOverlap);
        }

        // Only a target the pass writes can be one it clears. The refresh reads the
        // stencil plane from where the image has it, so a request that moves the plane
        // refreshes now, before the description changes.
        var defer = !stencilAlone && deferRefresh && writes && (CanDeferRefresh(image) || CanDeferLayerRefresh(image)) &&
            (!request.Description.HasStencil || stencil == image.Description.Stencil);
        // As for a colour target: stale layers the view does not name stay stale and nothing waits.
        var keepStale = defer && TryKeepOtherLayersStaleLocked(image, request.View.BaseLayer, request.View.LayerCount);
        defer &= !keepStale;
        if (!defer && !keepStale && !stencilAlone)
        {
            RefreshFromGuest(image);
        }

        // After the upload, as for a colour target.
        if (writes)
        {
            MapSparseLayers(image, request.View.BaseLayer, request.View.LayerCount);
        }

        image.Uses.DepthTarget = true;
        if (request.Description.HasMetadata)
        {
            var before = image.Description.Metadata;
            image.Description.Metadata = request.Description.Metadata;
            image.Description.Metadata.Range = ImageHtileRange(in image.Description, in request.Description);
            RegisterHtileMetadata(request.Description, imageIdentifier, request.PlacedLayer, image.Description.Resources.Layers);
            if (!MetalImageEpochs.SameMetadata(in before, in image.Description.Metadata))
            {
                image.BumpBindingVersion();
                Epochs.NoteShapeChanged();
            }
        }

        if (request.Description.HasStencil)
        {
            var planeChanged = image.Description.Stencil != stencil;
            image.Description.Stencil = stencil;
            if (planeChanged && image.Registered)
            {
                RebuildStencilPlaneSpansLocked();
            }

            if (stencilMoved)
            {
                image.BumpBindingVersion();
                // Another plane's memory is this image's now: the foreign-plane memos (NoForeignStencilVersion) of
                // images over either plane are stale.
                _stencilOwnersVersion++;
                image.MarkCpuDirty(MetalImageDirtyCause.Invalidated);
                RefreshFromGuest(image);
            }
        }

        if (defer)
        {
            image.NoteUse(_owner.CurrentSerial);
            var deferredView = image.GetOrCreateView(request.View);
            DeferRefreshLocked(deferredView, imageIdentifier, image, depth: true, stencilOnly, aliasesPending: false,
                request.View.BaseLayer, request.View.LayerCount);
            return deferredView;
        }

        if (writes)
        {
            if (stencilAlone)
            {
                image.MarkStencilGpuModified();
            }
            else if (keepStale)
            {
                image.MarkGpuModifiedKeepingStale(depthPlaneChanged: !stencilOnly);
            }
            else
            {
                image.MarkGpuModified(depthPlaneChanged: !stencilOnly);
            }

            image.NoteLayerWrite(request.View.BaseLayer, request.View.LayerCount);
            NoteLinearGpuWrite(image);
            image.GpuWriteSerial = _owner.CurrentSerial;
        }

        image.NoteUse(writes ? image.GpuWriteSerial : _owner.CurrentSerial);
        return image.GetOrCreateView(request.View);
    }

    // The stencil plane of a depth image, from a depth target request that binds some of
    // its layers. DB_STENCIL_*_BASE always names slice 0 and DB_DEPTH_VIEW only picks the
    // slices a pass writes, so a request for slices 0..SLICE_MAX carries SLICE_MAX + 1
    // stencil slices: one padded 64 KiB-block S8 surface each, laid end to end from the
    // base. The image keeps the plane for every one of its layers - a cube bound one face
    // at a time still owns six stencil slices.
    internal static GuestSpan ImageStencilPlane(in ImageDescription image, in ImageDescription request) =>
        ImageLayerPlane(in image, in request, request.Stencil, "stencil");

    // The HTILE range of a depth image, the same way: DB_HTILE_DATA_BASE also names slice 0,
    // so a request for slices 0..SLICE_MAX carries SLICE_MAX + 1 HTILE slices, and the
    // image keeps the HTILE of every one of its layers.
    internal static GuestSpan ImageHtileRange(in ImageDescription image, in ImageDescription request) =>
        ImageLayerPlane(in image, in request, request.Metadata.Range, "HTILE");

    // A plane the request carries one slice per bound layer of, over every image layer:
    // the request's per-slice stride, rebased to the image's slice 0.
    private static GuestSpan ImageLayerPlane(
        in ImageDescription image, in ImageDescription request, GuestSpan plane, string name)
    {
        var imageLayers = image.Resources.Layers;
        var requestLayers = request.Resources.Layers;
        var imageSlice = imageLayers == 0 ? 0 : image.Data.Size / imageLayers;
        if (imageLayers == 0 || requestLayers == 0 || requestLayers > imageLayers ||
            image.Data.Size % imageLayers != 0 || plane.Size % requestLayers != 0 ||
            request.Data.Address < image.Data.Address || imageSlice == 0 ||
            (request.Data.Address - image.Data.Address) % imageSlice != 0)
        {
            throw GpuFatal.Fatal(
                $"A {name} request does not bind layers of its depth image: " +
                $"image=0x{image.Data.Address:X16}+0x{image.Data.Size:X} layers={imageLayers} " +
                $"request=0x{request.Data.Address:X16}+0x{request.Data.Size:X} layers={requestLayers} " +
                $"{name}=0x{plane.Address:X16}+0x{plane.Size:X}.");
        }

        var firstLayer = (request.Data.Address - image.Data.Address) / imageSlice;
        var planeSlice = plane.Size / requestLayers;
        if (firstLayer + requestLayers > imageLayers || plane.Address < planeSlice * firstLayer)
        {
            throw GpuFatal.Fatal(
                $"A {name} request reaches past its depth image: firstLayer={firstLayer} layers={requestLayers} " +
                $"imageLayers={imageLayers} {name}=0x{plane.Address:X16}+0x{plane.Size:X}.");
        }

        return new GuestSpan(plane.Address - (planeSlice * firstLayer), planeSlice * imageLayers);
    }

    // SHARPEMU_METAL_V2_READONLY_DEPTH=0 treats every depth attachment as written again.
    private static readonly bool ReadOnlyDepthPassesEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_READONLY_DEPTH") != "0";

    public void MarkGpuWritten(ResourceSlotIdentifier imageIdentifier)
    {
        LandCompletionStoresUnder(imageIdentifier);
        using var held = _lock.Hold();
        if (_slots.TryGet(imageIdentifier) is not { } image)
        {
            return;
        }

        PromoteLinearView(image);
        EnsureSparseBacked(image);
        WatchImage(imageIdentifier);
        // A resolve or a depth copy writes one subresource, and taking GPU ownership
        // drops whatever the image still owes from guest memory and its aliases. Take
        // both first, as a colour target does, or every subresource the write leaves
        // alone keeps whatever the texture held before.
        SynchronizeAliases(imageIdentifier, takesGpuOwnership: true);
        RefreshFromGuest(image);
        // A resolve or depth copy writes one subresource, perhaps not all of it.
        NoteRefusedRewrite(image, whole: false);
        image.MarkGpuModified();
        NoteLinearGpuWrite(image);
        image.GpuWriteSerial = _owner.CurrentSerial;
    }

    /// <summary>
    /// A blit or resolve is about to write into this image's texture: a window view would
    /// write the guest bytes with no record of it, so it gets an owned texture first, and a
    /// texture held from its BASE_LEVEL gets the whole chain the write names levels of.
    /// </summary>
    public void PrepareImageWrite(MetalCachedImage image)
    {
        if (!image.IsWindowLinearView && image.FirstLevel == 0 && !image.Shape.Lossy && image.Sparse is null)
        {
            return;
        }

        // The promotion copies the guest bytes into an owned texture.
        LandCompletionStoresUnder(in image.Description);
        using var held = _lock.Hold();
        PromoteLinearView(image);
        EnsureSparseBacked(image);
    }

    public void RefreshImage(ResourceSlotIdentifier imageIdentifier, string? readRole = null)
    {
        LandCompletionStoresUnder(imageIdentifier);
        using var held = _lock.Hold();
        DrainDeferredRefreshesLocked();
        if (_slots.TryGet(imageIdentifier) is { } image)
        {
            WatchImage(imageIdentifier);
            SynchronizeAliases(imageIdentifier, takesGpuOwnership: false);
            RefreshAfterSync(image);
            if (readRole is not null)
            {
                NoteRefusedRead(image, RefusedRead.Transfer, readRole);
            }
        }
    }

    /// <summary>
    /// Writes every GPU-modified image that overlaps the range back into guest
    /// memory. Called before a buffer binding, an incompatible image request or a
    /// host read can observe the bytes. <paramref name="written"/> says the consumer also
    /// writes them, and is followed by <see cref="InvalidateMemoryFromGpu"/> over the range.
    /// True when a GPU-modified image overlapped the range (it was published or written back). Whoever keeps an answer
    /// across flushes asks <see cref="UnlistedBytesUnder"/> about what this produces besides the images.
    /// </summary>
    public bool FlushGpuWrites(ulong address, ulong size, MetalWritebackCause cause, bool written = false)
    {
        using var phaseScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.GpuWriteFlush);
        // HTile words of rendered depth are what the consumer reads (MetalImageCache.Htile.cs).
        PublishStaleHtiles(address, size);
        // A depth image's stencil plane is not in the page index: its pending stencil goes out here too, and a written
        // consumer leaves the plane in the texture stale (MetalImageCache.StencilPlaneWrites.cs).
        var planes = false;
        if (IsValidRange(address, size) && MayHaveStencilPlane(address, size))
        {
            using var planeHeld = _lock.Hold();
            planes = PublishStencilPlanesLocked(address, size, written, cause);
        }

        if (!IsValidRange(address, size) || !_pageOwners.MayHaveOwners(address, size))
        {
            return planes;
        }

        var found = planes;
        using var held = _lock.Hold();
        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: false))
        {
            if (_slots.TryGet(imageIdentifier) is { } image && image.GpuOverlaps(address, size))
            {
                found = true;
                if (TransferTraceActive)
                {
                    TraceTransferLine($"consumer 0x{address:X}+0x{size:X} cause={cause} written={written} of 0x{image.Description.Data.Address:X}+0x{image.Description.Data.Size:X}");
                }

                if (TryPublishConsumerRunLocked(image, address, size, cause, written))
                {
                    continue;
                }

                WriteBackToGuest(image, cause);
            }
        }

        return found;
    }

    /// <summary>What <see cref="FlushGpuWrites"/> can owe a range that neither the page index nor the image set tells of.</summary>
    internal enum UnlistedBytes : byte
    {
        None,

        /// <summary>A depth image's stencil plane, which a pass can make the image owe at any time.</summary>
        StencilPlane,

        /// <summary>HTile words behind the depth a pass drew, until this flush generates them.</summary>
        HtileWords,
    }

    /// <summary>
    /// Whether a flush of the range has bytes to produce that no image is listed for. A caller that answers a read from an
    /// earlier flush because the images over the range stand asks this on every answer: these bytes go out of date without
    /// an image being added, dropped or newly GPU-modified. A kind FlushGpuWrites learns to produce on a read belongs here
    /// as well. Two span tests without the lock; words that are stale take it.
    /// </summary>
    public UnlistedBytes UnlistedBytesUnder(ulong address, ulong size) =>
        MayHaveStencilPlaneUnder(address, size) ? UnlistedBytes.StencilPlane :
        HasStaleHtile(address, size) ? UnlistedBytes.HtileWords :
        UnlistedBytes.None;

    /// <summary>A GPU shader or transfer wrote these guest bytes: the images reload.</summary>
    /// <param name="held">
    /// False for a store the GPU makes into guest memory in place, in stream order with the work recorded after it (a
    /// written storage binding or device-address range a window covers): a window view over the bytes then only moves its
    /// own binding version, and memos keyed on the global binding epoch keep holding. True (every other caller) for a
    /// store that is not in guest memory when later work runs - one the CPU lands at completion, a copy or fill held to an
    /// encoder boundary or the commit, a staged copy written back later - which moves the global epoch too.
    /// </param>
    public void InvalidateMemoryFromGpu(ulong address, ulong size, bool held = true)
    {
        if (!IsValidRange(address, size))
        {
            return;
        }

        if (DccTraceActive && DccTraceAddress != 0 && DccTraceAddress >= address && DccTraceAddress - address < size &&
            Interlocked.Increment(ref _dccTraceLines) <= DccTraceMax)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][DCC] gpu-write range=0x{address:X}+0x{size:X} claims={_materializedDccSlices.Count} " +
                $"deferred={_deferredDccSlices.Count} fills={_recordedDccFills.Count}");
        }

        // A GPU write into DCC metadata is the guest asking for, or replacing, a clear.
        if (_materializedDccSlices.Count != 0 || _deferredDccSlices.Count != 0 || _recordedDccFills.Count != 0)
        {
            using var rearmPhase = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.DccRearm);
            using var rearmHeld = _lock.Hold();
            ReArmMaterializedDccLocked(address, size);
            NoteRecordedDccStoreLocked(address, size);
        }

        if (OverlapsCmask(address, size))
        {
            // Its target may be drawn to again without a lookup (RenderRecorder.RepeatsKeptTargets), which would miss the clear.
            Epochs.NoteDccChanged();
        }

        NoteGuestStoreOrder(address, size);
        if (_lossyTextures)
        {
            // Recorded with no image over the bytes too: a sampled image made over them
            // later holds what the GPU wrote, and is not made lossy (MetalImageCache.Lossy.cs).
            _gpuWrittenBytes.Mark(address, size);
        }

        if (MayHaveStencilPlane(address, size))
        {
            using var planeHeld = _lock.Hold();
            NoteStencilPlanesWrittenLocked(address, size);
        }

        if (!_pageOwners.MayHaveOwners(address, size))
        {
            return;
        }

        using var hold = _lock.Hold();
        InvalidateImagesUnderGpuWriteLocked(address, size, held);
    }

    // The write and image sizes of the invalidations reported (InvalidateImagesUnderGpuWriteLocked); under the lock.
    private readonly HashSet<(ulong Write, ulong Image)> _gpuInvalidatesReported = new();

    // The images over a GPU or command-processor write: a window view's memos stop holding; an owned image keeps the
    // texture's other bytes where it can and goes stale over the written ones, or gives the texture up to guest memory
    // and goes stale over them. keepWatch leaves a stale image's page watch, so a guest store into the rest of it is still
    // seen before its next use. Caller holds the lock.
    private void InvalidateImagesUnderGpuWriteLocked(ulong address, ulong size, bool held, bool keepWatch = false)
    {
        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: true))
        {
            if (_slots.TryGet(imageIdentifier) is not { } image || !image.Overlaps(address, size))
            {
                continue;
            }

            if (image.IsWindowLinearView)
            {
                image.NoteWindowWrittenByGpu(held);
            }

            if (TryKeepGpuOwnershipOverGpuWriteLocked(image, address, size))
            {
                continue;
            }

            if (image.Shape.Lossy && image.Texture != 0)
            {
                // It reloads what the GPU wrote, which it may not approximate. The new
                // texture is dirty whole, as the reload below has to be.
                ReshapeLevelsLocked(image, image.FirstLevel, dropLossy: true);
                _lossyGpuBytePromotions++;
            }

            // Asked by the sizes, under the lock: the key and the message are strings, and most writes report nothing new.
            if (_gpuInvalidatesReported.Add((size, image.Description.Data.Size)))
            {
                MetalV2Diagnostics.WarnOnce(
                    $"gpu-invalidate:{size:X}:{image.Description.Data.Size:X}",
                    $"A GPU write to guest memory invalidated a cached image, so the image uploads again: " +
                    $"write=0x{address:X16}+0x{size:X} image=0x{image.Description.Data.Address:X16}+0x{image.Description.Data.Size:X} " +
                    $"extent={image.Description.Extent.Width}x{image.Description.Extent.Height} " +
                    $"format={image.Description.PixelFormat} gpu_modified={image.IsGpuModified}.");
            }

            if (!image.OwesStencilAlone)
            {
                image.ClearGpuModified();
            }

            // Only the bytes the write names: a shader store into one corner of a surface
            // leaves the rest of it as good as it was, and a page-granular overlap is the
            // one case that cannot be narrowed, which FindImagesInRange already separates.
            var (start, end) = image.OverlapWithin(address, size);
            if (end > start)
            {
                image.MarkCpuDirty(MetalImageDirtyCause.GpuWrite, start, end);
            }
            else
            {
                image.MarkCpuDirty(MetalImageDirtyCause.GpuWrite);
            }

            if (!keepWatch)
            {
                UnwatchImage(imageIdentifier);
            }
        }
    }

    /// <summary>
    /// Whether a live image covers these pages. Lock-free and never wrong in the
    /// direction that matters: a false answer means no image can own the bytes,
    /// which is what lets the command stream read a packet without the full test.
    /// A depth image's stencil plane is not in the page index (MetalImageCache.StencilPlaneWrites.cs), so its span
    /// counts too: otherwise a synchronized read of a plane the depth image still owes took guest memory's older
    /// bytes without publishing the stencil (upstream keeps the plane as a record in its page index).
    /// </summary>
    public bool MayOwn(ulong address, ulong size) =>
        IsValidRange(address, size) && (_pageOwners.MayHaveOwners(address, size) || MayHaveStencilPlane(address, size));

    /// <summary>The page index's <see cref="MetalImagePageOwners.Additions"/>: no image has come over a range
    /// <see cref="MayOwn"/> refused since, while it stands. A stencil plane may have: it is not in the page index.</summary>
    public long OwnerAdditions => _pageOwners.Additions;

    // A depth image that owes guest memory the stencil a pass wrote owns its plane's bytes too (the page index holds the
    // depth plane only): a host store or fill there must not land before that stencil is published.
    /// <summary>True while a GPU-modified image owns bytes in the range.</summary>
    public bool HasGpuModifiedImageBytes(ulong address, ulong size)
    {
        if (!IsValidRange(address, size))
        {
            return false;
        }

        var pages = _pageOwners.MayHaveOwners(address, size);
        var planes = MayHaveStencilPlane(address, size);
        if (!pages && !planes)
        {
            return false;
        }

        using var held = _lock.Hold();
        if (pages)
        {
            foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: false))
            {
                if (_slots.TryGet(imageIdentifier) is { } image && image.GpuOverlaps(address, size))
                {
                    return true;
                }
            }
        }

        return planes && OwesStencilPlaneInRangeLocked(address, size);
    }

    /// <summary>
    /// True while a live image's guest bytes overlap the range, whatever its state: the exact answer behind
    /// <see cref="MayOwn"/>, which answers by page (upstream's QueryRegion(...).ImageBytes, 90d306cb1).
    /// </summary>
    public bool HasImageBytes(ulong address, ulong size)
    {
        if (!IsValidRange(address, size) || !_pageOwners.MayHaveOwners(address, size))
        {
            return false;
        }

        using var held = _lock.Hold();
        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: false))
        {
            if (_slots.TryGet(imageIdentifier) is not null)
            {
                return true;
            }
        }

        return false;
    }

    // Diagnostics (SHARPEMU_PREFETCH_DRAW_LOOKAHEAD=census): the live images over the range, with their extent and state.
    internal string DescribeRangeOwners(ulong address, ulong size)
    {
        if (!IsValidRange(address, size) || !_pageOwners.MayHaveOwners(address, size))
        {
            return "none";
        }

        using var held = _lock.Hold();
        var owners = new List<string>();
        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: false))
        {
            if (_slots.TryGet(imageIdentifier) is { } image)
            {
                owners.Add(FormattableString.Invariant(
                    $"0x{image.Description.Data.Address:X}+0x{image.Description.Data.Size:X} {image.Description.GuestFormat} ") +
                    FormattableString.Invariant(
                    $"{image.Description.Extent.Width}x{image.Description.Extent.Height}x{image.Description.Extent.Depth} tile={image.Description.TileMode} ") +
                    $"gpu_modified={image.IsGpuModified} cpu_dirty={image.IsCpuDirty} gpu_overlaps={image.GpuOverlaps(address, size)}");
            }
        }

        return owners.Count == 0 ? "none" : string.Join(" | ", owners);
    }

    // Two surfaces over exactly the same guest bytes hand their contents over on the
    // device, with guest memory left out of it entirely. The pair that costs the most is
    // a depth-stencil target and the single-channel float alias something samples it
    // through: the round trip retiles the depth plane out to guest memory and detiles it
    // straight back, and the device can copy it instead. A 16-bit depth plane and its R16
    // alias go both ways, so the colour side can be the source and the depth the target.
    //
    // Guest memory is not updated, and does not need to be: the written image stays
    // GPU-modified, so the lazy writeback rules still publish it the moment the CPU, a
    // buffer binding or a differently shaped request wants those bytes.
    private bool TryPublishAliasOnDevice(MetalCachedImage image, MetalCachedImage other)
    {
        if (!DeviceAliasPublishEnabled || image.Texture == 0 || other.Texture == 0 ||
            image.IsWindowLinearView || other.IsWindowLinearView ||
            image.FirstLevel != 0 || other.FirstLevel != 0 ||
            image.Texture == other.Texture || other.IsCpuDirty ||
            image.Description.Data.Address != other.Description.Data.Address ||
            image.Description.Data.Size != other.Description.Data.Size)
        {
            if (AliasClassifyEnabled) _aliasDeviceRefusal = DeviceAliasRefusal(image, other);
            RefuseAliasTransition("range-or-owner");
            return false;
        }

        // Nothing has touched either texture since the last copy between them: the alias
        // already holds what the copy would put there. A depth target that only tests
        // depth (soft particles) leaves its version alone, so every draw after the first
        // samples the alias without a copy - and without the copy ending the open pass.
        if (AliasReuseEnabled && image.StillHoldsPublicationFrom(other))
        {
            _deviceAliasReuses++;
            return true;
        }

        EnsureSparseBacked(image);
        var context = _owner.BeginTransfer(MetalTransferCause.Writeback, other.Texture, image.Texture);
        image.DeviceCopiedSinceRefresh = true;
        var refusal = "disabled";
        var fused = AliasTransitionsEnabled && _transfer.TryEncodeFusedAlias(
            context, in other.Description, other.Texture, in image.Description, image.Texture, out refusal);
        if (fused)
        {
            _aliasFused++;
            _aliasFusedBytes += (long)image.Description.Data.Size;
        }
        else
        {
            RefuseAliasTransition(refusal);
            if (!_transfer.TryEncodeTextureToTexture(
                    context, in other.Description, other.Texture, in image.Description, image.Texture))
            {
                return false;
            }
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded(ProfileLabel("alias-on-device", in image.Description));
        }
        TraceTransfer("alias-on-device", image, 0, image.Description.Data.Size,
            $"from={other.Description.PixelFormat} v{other.ContentVersion}");
        // The target now holds what the source holds, so it owes guest memory no upload - and what it had
        // published is not its content any more (the source still owes these bytes).
        image.RefreshComplete();
        image.ForgetPublished(0, image.Description.Data.Size);
        image.NotePublishedFrom(other);
        _deviceAliasPublishes++;
        return true;
    }

    private long _deviceAliasPublishes;
    private long _deviceAliasReuses;

    // SHARPEMU_METAL_V2_ALIAS_REUSE=0 copies the alias on every use again, for a comparison.
    private static readonly bool AliasReuseEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_ALIAS_REUSE") != "0";

    /// <summary>Alias publications whose copy the alias already held.</summary>
    public long TakeDeviceAliasReuses() => Interlocked.Exchange(ref _deviceAliasReuses, 0);

    /// <summary>Alias publications the device served without touching guest memory.</summary>
    public long TakeDeviceAliasPublishes() => Interlocked.Exchange(ref _deviceAliasPublishes, 0);

    // SHARPEMU_METAL_V2_ALIAS_ON_DEVICE=0 sends every alias through guest memory again.
    // The device copy only claims a 32-bit depth plane and an R32 colour alias, and a
    // 16-bit depth plane and an R16 colour alias either way round (switched off alone by
    // SHARPEMU_METAL_V2_D16_ALIAS_DEVICE=0), and a block-compressed surface and the integer
    // view of its blocks either way round (SHARPEMU_METAL_V2_BLOCK_ALIAS_DEVICE=0; one level of
    // a chain: MetalImageCache.BlockLevels.cs), with the
    // same tile mode, pitch and footprint
    // (MetalImageTransfer.TryEncodeTextureToTexture): neither transfer converts anything
    // for those pairs, so texel for texel the target gets exactly the bits the round trip
    // would have detiled into it.
    // Test hook: an instance setting, so a test runs the same pair with the device copy off.
    internal bool DeviceAliasPublishEnabled { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_ALIAS_ON_DEVICE") != "0";

    // Publishes just the shared bytes of a GPU-written image, leaving the texture
    // authoritative for the rest of it. The image stays GPU-modified, so what is left is
    // still published when something asks for it; the published run is what stops the
    // same bytes being written again on every use of the pair.
    //
    // Returns why the image was written back whole instead, or None.
    private MetalAliasFallbackReason PublishAliasRange(MetalCachedImage other, ulong address, ulong size)
    {
        var (start, end) = other.OverlapWithin(address, size);
        if (!SubRangeTransfersEnabled || end <= start || other.Description.HasStencil)
        {
            WriteBackToGuest(other, MetalWritebackCause.ImageOverlap);
            return !SubRangeTransfersEnabled ? MetalAliasFallbackReason.SubRangeDisabled
                : end <= start ? MetalAliasFallbackReason.EmptyRun
                : MetalAliasFallbackReason.Stencil;
        }

        if (other.IsPublished(start, end))
        {
            return MetalAliasFallbackReason.None;
        }

        NoteRefusedRead(other, RefusedRead.Writeback, "alias-run", start, end);
        if (!TryWriteBackRun(other, start, end, MetalWritebackCause.ImageOverlap, out var failure))
        {
            WriteBackToGuest(other, MetalWritebackCause.ImageOverlap);
            return start == 0 && end >= other.Description.Data.Size
                ? MetalAliasFallbackReason.RunIsWholeOther
                : failure;
        }

        return MetalAliasFallbackReason.None;
    }

    // Retiles one run of a GPU-written image into guest memory. Unlike a whole writeback
    // this leaves the image GPU-modified: the texture still owns every byte outside the
    // run, and saying otherwise would lose them the next time anything read the image.
    private bool TryWriteBackRun(
        MetalCachedImage image, ulong start, ulong end, MetalWritebackCause cause,
        out MetalAliasFallbackReason failure)
    {
        using var censusScope = MetalGpuReferenceCensus.Scope(MetalRefKind.ImageWriteback);
        ref readonly var description = ref image.Description;
        if (image.Texture == 0 || ImageDescription.IsEmptyRange(description.Data))
        {
            failure = MetalAliasFallbackReason.NoTexture;
            return false;
        }

        if (TrySkipWholeStaleWriteback(image))
        {
            // Guest memory holds every byte of the run already; the image owns none of them.
            failure = MetalAliasFallbackReason.None;
            return true;
        }

        if (image.OwesStencilAlone)
        {
            // Its depth is guest memory's already, and the texture may be stale over it.
            failure = MetalAliasFallbackReason.Stencil;
            return false;
        }

        if (!TryCoveringRun(in description, start, end, out var aligned, out var alignedEnd))
        {
            failure = MetalAliasFallbackReason.CoveringRunRefused;
            return false;
        }

        if (image.IsCpuDirty && image.StaleOverlaps(aligned, alignedEnd))
        {
            if (TryWriteBackAroundStale(image, aligned, alignedEnd, cause))
            {
                failure = MetalAliasFallbackReason.None;
                return true;
            }

            RefreshBeforeWriteback(image);
        }

        var destination = _guestMemory.ResolveWritable(
            description.Data.Address + aligned, alignedEnd - aligned);
        if (!destination.IsValid || destination.Size < alignedEnd - aligned)
        {
            failure = MetalAliasFallbackReason.RunUnmapped;
            return false;
        }

        _owner.LandHeldCopies(description.Data.Address + aligned, alignedEnd - aligned);
        var context = _owner.BeginTransfer(MetalTransferCause.Writeback, image.Texture);
        var range = new SubresourceRange(0, description.Resources.Levels, 0, description.TransferLayers);
        if (!_transfer.EncodeTextureToGuest(
                context, in description, range, image.Texture, destination, default, aligned, alignedEnd - aligned))
        {
            // Nothing was retiled, so the run is not published; the caller writes the image back whole.
            failure = MetalAliasFallbackReason.RetileRefused;
            return false;
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded(ProfileLabel("writeback-run", in description));
        }
        TraceTransfer("writeback-run", image, aligned, alignedEnd, $"cause={cause}");
        image.MarkPublished(aligned, alignedEnd);
        NoteOwnGuestWrite(description.Data.Address + aligned, alignedEnd - aligned);
        // Fenced as a whole writeback is: a store that replaces the image without asking it
        // for its bytes (DiscardFullyOverwrittenByCpuLocked) waits for this run to land first.
        FenceWriteback(description.Data.Address + aligned, alignedEnd - aligned, context.SubmissionSerial, cause);
        _writebackBytes += (long)(alignedEnd - aligned);
        _writebackCauses[(int)cause]++;
        _partialWritebacks++;
        _partialWritebackBytesSaved += (long)(description.Data.Size - (alignedEnd - aligned));
        Interlocked.Increment(ref _writebacks);
        failure = MetalAliasFallbackReason.None;
        return true;
    }

    // One line per distinct pair of aliasing surfaces, with the bytes each round trip
    // moves, so the cost can be attributed to the surfaces rather than to a counter.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<
        (GpuFormat, uint, uint, GpuFormat, uint, uint), byte> _reportedAliasPairs = new();

    private static void ReportAliasPair(MetalCachedImage requested, MetalCachedImage overlapped)
    {
        ref readonly var wanted = ref requested.Description;
        ref readonly var held = ref overlapped.Description;
        // The report is once per pair of surface shapes, but it is asked for on every bind
        // that aliases; answer the repeats from a struct key so they build no strings.
        var pairKey = (wanted.PixelFormat, wanted.Extent.Width, wanted.Extent.Height,
            held.PixelFormat, held.Extent.Width, held.Extent.Height);
        if (_reportedAliasPairs.ContainsKey(pairKey) || !_reportedAliasPairs.TryAdd(pairKey, 0))
        {
            return;
        }

        var overlapStart = Math.Max(wanted.Data.Address, held.Data.Address);
        var overlapEnd = Math.Min(
            wanted.Data.Address + wanted.Data.Size, held.Data.Address + held.Data.Size);
        var shared = overlapEnd > overlapStart ? overlapEnd - overlapStart : 0;
        MetalV2Diagnostics.WarnOnce(
            $"alias-pair:{wanted.PixelFormat}:{wanted.Extent.Width}x{wanted.Extent.Height}:" +
            $"{held.PixelFormat}:{held.Extent.Width}x{held.Extent.Height}",
            "Two cached images share guest bytes, so every use of one publishes the other and " +
            "reloads itself whole: " +
            $"requested=<{AliasImageText(in wanted)}>, overlapped=<{AliasImageText(in held)}>, " +
            $"shared=0x{shared:X} of 0x{wanted.Data.Size:X}/0x{held.Data.Size:X}.");
    }

    private static bool SameExtent(in GpuExtent3D left, in GpuExtent3D right) =>
        left.Width == right.Width && left.Height == right.Height && left.Depth == right.Depth;

    // The cached image holds exactly the requested surface; only the view may differ.
    private static bool HasSameBacking(in ImageDescription cached, in ImageDescription requested, bool exactFormat)
    {
        if (cached.Data.Address != requested.Data.Address || cached.Data.Size != requested.Data.Size ||
            !SameExtent(cached.Extent, requested.Extent) || cached.Samples != requested.Samples ||
            cached.BytesPerBlock != requested.BytesPerBlock || !cached.SameTiling(in requested) ||
            cached.Resources != requested.Resources ||
            !ViewFormatRules.AreCompatible(cached.PixelFormat, requested.PixelFormat))
        {
            return false;
        }

        // A 1D description and a 2D one of the same single row are one texture (MetalV2Formats.TextureType), so a T# and
        // a shader that disagree about the dimension share the image instead of replacing it on each lookup.
        if (TextureClass(cached.Type) != TextureClass(requested.Type) && !SameExtent(requested.Extent, new GpuExtent3D(1, 1, 1)))
        {
            return false;
        }

        return !exactFormat || cached.PixelFormat == requested.PixelFormat;
    }

    // The type of texture the cache makes for a description type: a 1D image is a 2D texture of height 1.
    private static GuestImageType TextureClass(GuestImageType type) =>
        type == GuestImageType.Color1D ? GuestImageType.Color2D : type;

    private readonly record struct OverlapResolution(ResourceSlotIdentifier Image, int Mip = -1, int Layer = -1);

    // Whether an overlapping cached image may go: neither this frame nor a recurring use, nor the last few ticks, needs it.
    private bool IsUnusedForOverlap(MetalCachedImage cached) => !UsedThisFrameForOverlap(cached) &&
        _collectionTick - Math.Min(_collectionTick, cached.LastAccessTick) > TicksBeforeRemoval;

    // Resolves a cached image that shares guest bytes with the request. Guest memory
    // is authoritative, so anything the cached image cannot serve is written back and
    // dropped instead of being copied image-to-image.
    private OverlapResolution ResolveOverlap(
        in ImageDescription requested,
        in ImageRequest request,
        ResourceSlotIdentifier cachedImageIdentifier,
        ResourceSlotIdentifier mergedImageIdentifier,
        bool exactFormat)
    {
        if (_slots.TryGet(cachedImageIdentifier) is not { } cached)
        {
            return new OverlapResolution(mergedImageIdentifier);
        }

        ref var cachedInfo = ref cached.Description;
        var role = request.Role;
        var safeToDelete = IsUnusedForOverlap(cached);
        var requestedBlock = requested.BytesPerBlock * requested.Samples;
        var cachedBlock = cachedInfo.BytesPerBlock * cachedInfo.Samples;
        var requestedExtent = requested.BlockExtent;
        var cachedExtent = cachedInfo.BlockExtent;
        var sameSurface = requested.Data.Address == cachedInfo.Data.Address &&
            requestedExtent.Width == cachedExtent.Width && requestedExtent.Height == cachedExtent.Height &&
            requestedBlock == cachedBlock;

        // Same surface, reinterpreted: a compatible format binds through a view. The block
        // extent compares pitches, and a padded pitch hides the width: Black Myth: Wukong's
        // transient heap puts a 30x34 and a 60x34 RGBA16F target (both pitch 128) at one
        // address, and the 60x34 motion-blur tile target bound the 30x34 texture, so only
        // the left half of its tiles was ever written.
        if (sameSurface && !exactFormat && requested.Data.Size == cachedInfo.Data.Size &&
            SameExtent(requested.Extent, cachedInfo.Extent) &&
            requested.Resources == cachedInfo.Resources && requested.SameTiling(in cachedInfo) &&
            requested.Type == cachedInfo.Type && requested.IsBlock == cachedInfo.IsBlock &&
            ViewFormatRules.AreCompatible(cachedInfo.PixelFormat, requested.PixelFormat))
        {
            return new OverlapResolution(mergedImageIdentifier.IsValid ? mergedImageIdentifier : cachedImageIdentifier);
        }

        // One layer or mip of the cached image binds as a view of it, at its base address
        // too: layer 0 of an array is the address the array starts at. Kept as an alias
        // instead, Demon's Souls' 3840x2160 four-layer R32Uint G-buffer and the 2D target
        // of its first layer took ownership from each other on every draw - a whole
        // writeback and upload of both and a broken render pass, 19 times a frame.
        // An uncompressed view of a compressed level's blocks, or the other way round, matches too, but Metal has no texture
        // view with another block size (it aborts): those stay two images and hand their blocks over as aliases.
        var blockView = requested.ViewsBlocksOf(cachedInfo);
        var requestedMip = blockView ? -1 : requested.FindMatchingMipLevel(cachedInfo);
        if (requestedMip >= 0)
        {
            var layer = requested.FindMatchingArraySlice(cachedInfo, requestedMip);
            if (layer >= 0 && (!exactFormat || cachedInfo.PixelFormat == requested.PixelFormat))
            {
                return new OverlapResolution(cachedImageIdentifier, requestedMip, layer);
            }
        }

        // The cached image is a piece of the requested one: its GPU contents go back to
        // guest memory, from where the new, larger image uploads them.
        if (!blockView && cachedInfo.FindMatchingMipLevel(requested) >= 0)
        {
            ReportRelease(MetalImageReleaseCause.SubsetOfLarger, cachedInfo, requested, default);
            ReleaseImage(cachedImageIdentifier, MetalImageReleaseCause.SubsetOfLarger);
            return new OverlapResolution(mergedImageIdentifier);
        }

        if (sameSurface && !exactFormat)
        {
            // A depth surface sampled as its colour twin binds the depth texture itself
            // (MetalImageCache.DepthTwin.cs), and a colour twin that only served samples
            // gives way to the depth target that now owns the bytes.
            if (ServesAsDepthTwin(cached, in requested, in request))
            {
                _depthTwinBinds++;
                return new OverlapResolution(mergedImageIdentifier.IsValid ? mergedImageIdentifier : cachedImageIdentifier);
            }

            if (IsReleasableColorTwin(cached, in requested, role))
            {
                _depthTwinReleases++;
                ReportRelease(MetalImageReleaseCause.SameAddressReplaced, cachedInfo, requested, default);
                ReleaseImage(cachedImageIdentifier, MetalImageReleaseCause.SameAddressReplaced);
                return new OverlapResolution(mergedImageIdentifier);
            }
        }

        // Two read-only copies of a streamed area stay side by side (ResidentLevels.cs, KeepsStreamedNeighbour).
        if (KeepsStreamedNeighbour(cached, in request))
        {
            return new OverlapResolution(mergedImageIdentifier);
        }

        if (sameSurface)
        {
            // Anything else at the same address needs its own texture. A surface the
            // title is still using both ways keeps both, because dropping one of a
            // pair it alternates between every frame recreates a texture and uploads
            // it again each time: Silent Hill's 3840x2160 depth buffer, written as
            // D32S8 and then sampled as R32F, paid three transfers of it per frame.
            // Aliases stay coherent through SynchronizeAliases on acquisition.
            if (!safeToDelete)
            {
                _aliasesKept++;
                return new OverlapResolution(mergedImageIdentifier);
            }

            ReportRelease(MetalImageReleaseCause.SameAddressReplaced, cachedInfo, requested, default);
            ReleaseImage(cachedImageIdentifier, MetalImageReleaseCause.SameAddressReplaced);
            return new OverlapResolution(mergedImageIdentifier);
        }

        _ = role;
        if (requested.Data.Address >= cachedInfo.Data.Address && safeToDelete)
        {
            ReportRelease(MetalImageReleaseCause.OverlapEvicted, cachedInfo, requested, default);
            ReleaseImage(cachedImageIdentifier, MetalImageReleaseCause.OverlapEvicted);
        }

        return new OverlapResolution(mergedImageIdentifier);
    }

    private void ValidateRequest(in ImageRequest request)
    {
        request.Description.Validate();
        ref readonly var description = ref request.Description;
        var view = request.View;
        if (view.Format == GpuFormat.Undefined || view.LevelCount == 0 || view.LayerCount == 0 ||
            view.BaseLevel >= description.Resources.Levels ||
            view.LevelCount > description.Resources.Levels - view.BaseLevel ||
            (!description.IsVolume && (view.BaseLayer >= description.Resources.Layers ||
                view.LayerCount > description.Resources.Layers - view.BaseLayer)))
        {
            throw GpuFatal.Fatal(
                $"The image view description is invalid: format={(int)view.Format} mip={view.BaseLevel}+{view.LevelCount} " +
                $"layer={view.BaseLayer}+{view.LayerCount} levels={description.Resources.Levels} layers={description.Resources.Layers}.");
        }
    }

    // A descriptor with no memory still needs something to bind; one 1x1 image per format serves. Storage bindings get
    // their own (upstream 3b5896ee4): a shader's store through a null storage descriptor must not reach the texel a
    // sampled or depth-compare null descriptor reads (a depth-compare view takes no zero swizzle).
    private ResourceSlotIdentifier GetNullImage(in ImageRequest request)
    {
        var format = request.Description.PixelFormat;
        // A volume's binding takes a volume: Metal has no 3D view of a flat texture.
        var volume = request.View.Type == GpuImageViewType.Type3D;
        var storage = request.Role == ImageRole.StorageImage || (request.View.Usage & GpuImageUsage.StorageBit) != 0;
        if (_nullImages.TryGetValue((format, volume, storage), out var found) && _slots.TryGet(found) is not null)
        {
            return found;
        }

        var description = ImageDescription.Create();
        description.PixelFormat = format;
        description.GuestFormat = request.Description.GuestFormat;
        description.Type = volume ? GuestImageType.Color3D : GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(1, 1, 1);
        description.Resources = SubresourceCount.Single;
        description.Pitch = 1;
        description.BytesPerBlock = Math.Max(request.Description.BytesPerBlock, 1);
        description.Samples = 1;
        description.TileMode = GuestTileMode.Linear;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = description.BytesPerBlock, Pitch = 1, Height = 1 };
        var imageIdentifier = InsertImage(description, role: storage ? ImageRole.StorageImage : ImageRole.Texture);
        _slots[imageIdentifier].RefreshComplete();
        _nullImages[(format, volume, storage)] = imageIdentifier;
        return imageIdentifier;
    }

    // firstLevel above zero makes a sampled texture of the guest levels from there down
    // (MetalImageCache.BaseLevel.cs).
    private ResourceSlotIdentifier InsertImage(
        in ImageDescription description, bool sampledOnly = false, ImageRole role = ImageRole.Texture,
        uint firstLevel = 0, bool lossyAllowed = false)
    {
        var admitted = Admit(in description);
        var shape = firstLevel != 0 ? _transfer.ShapeFor(in admitted, firstLevel) : CreationShape(in admitted, role);
        nint viewTexture = 0;
        MetalWindowPartition.Window? viewWindow = null;
        var windowView = sampledOnly && firstLevel == 0 && TryCreateLinearView(in admitted, ref shape, out viewTexture, out viewWindow);
        if (!windowView && sampledOnly && lossyAllowed)
        {
            shape = LossyShapeFor(in admitted, shape);
        }

        MetalSparseResidency? sparse = null;
        var texture = windowView ? viewTexture : CreateImageTexture(in shape, in admitted, out sparse);
        // Stamped before the collection below runs: an image that has never been used
        // reads as the oldest one in the cache, so an over-budget collection evicted the
        // image it was making room for and the caller read a freed slot.
        var image = new MetalCachedImage(in admitted, in shape, texture)
        {
            LastAccessTick = _collectionTick,
            NeededWindowFrame = _idleClock.Frames,
            LevelsChangedFrame = _idleClock.Frames,
            Sparse = sparse,
        };
        AdmitRunSets(image);
        if (windowView)
        {
            image.MarkWindowLinearView(viewWindow);
            _windowViews.Add(image);
            Interlocked.Increment(ref _linearViews);
        }

        if (firstLevel != 0)
        {
            var (start, end) = _transfer.LevelBytes(in admitted, firstLevel);
            image.SetResidentLevels(firstLevel, start, end);
            _baseLevelCreated++;
        }

        image.AllocatedBytes = TextureAllocatedBytes(image);
        NoteRecreatedLocked(in admitted);

        image.Epochs = Epochs;
        var imageIdentifier = _slots.Insert(image);
        NoteImageSetChanged(image.Description.Data);
        Epochs.NoteBindingChanged();
        if (!ImageDescription.IsEmptyRange(description.Data))
        {
            AddToIndex(imageIdentifier);
        }

        Interlocked.Increment(ref _createdImages);
        if (TracedImageAddress != 0 && admitted.Data.Address == TracedImageAddress)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][IMAGE-TRACE] insert 0x{admitted.Data.Address:X} {admitted.PixelFormat} {admitted.Type} {admitted.TileMode} " +
                $"{admitted.Extent.Width}x{admitted.Extent.Height}x{admitted.Extent.Depth} role={role} sampledOnly={sampledOnly} " +
                $"window={windowView} tex=0x{texture:X} slot={imageIdentifier.Index}{Environment.NewLine}{Environment.StackTrace}");
        }

        CollectIfOverBudget();
        return imageIdentifier;
    }

    // SHARPEMU_METAL_V2_TRACE_IMAGE_ADDR=<hex> (diagnostic): every image created or released at that guest address, with
    // the stack that asked for it.
    private int _tracedWritebacks;

    internal static readonly ulong TracedImageAddress =
        ulong.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_TRACE_IMAGE_ADDR"),
            System.Globalization.NumberStyles.HexNumber, null, out var tracedImage) ? tracedImage : 0;

    // Minimum linear texture alignment of a pixel format, asked of the device once.
    private ulong LinearAlignment(ulong pixelFormat)
    {
        if (!_linearAlignments.TryGetValue(pixelFormat, out var alignment))
        {
            alignment = (ulong)MetalV2Native.SendWithValue(_owner.Device, SelMinimumLinearAlignment, (nuint)pixelFormat);
            _linearAlignments[pixelFormat] = alignment;
        }

        return alignment;
    }

    // A sampled-only linear image whose bytes sit in one guest window becomes a texture over
    // those bytes. Caller holds the lock. False leaves the image to the owned-texture path.
    private bool TryCreateLinearView(
        in ImageDescription description, ref MetalTextureShape shape, out nint texture, out MetalWindowPartition.Window? window)
    {
        texture = 0;
        window = null;
        if (!MetalLinearWindowView.Enabled || _watchingStopped || description.Data.Size == 0 ||
            description.TileMode != GuestTileMode.Linear || description.Type != GuestImageType.Color2D)
        {
            return false;
        }

        // An image over bytes another image also covers would need the alias bookkeeping
        // that owned textures carry; only an image alone on its pages is worth the view.
        if (_pageOwners.MayHaveOwners(description.Data.Address, description.Data.Size) &&
            FindImagesInRange(description.Data.Address, description.Data.Size, pageOverlap: true).Count != 0)
        {
            return false;
        }

        return TryMakeLinearView(in description, ref shape, out texture, out window);
    }

    // The texture of TryCreateLinearView over the window the image's bytes lie in now.
    private bool TryMakeLinearView(
        in ImageDescription description, ref MetalTextureShape shape, out nint texture, out MetalWindowPartition.Window? window)
    {
        texture = 0;
        window = null;
        if (description.IsBlock || !MetalLinearWindowView.SupportsLinearFormat(shape.PixelFormat) ||
            !_guestMemory.TryResolveInPlace(description.Data.Address, description.Data.Size, out var range, out _, out window) ||
            !MetalLinearWindowView.Qualifies(
                in description, in shape, range.Offset, LinearAlignment(shape.PixelFormat), out var bytesPerRow))
        {
            return false;
        }

        // ShaderRead alone, plus the pixel-format view usage a view of another format needs.
        var viewShape = shape with { Usage = (ulong)(MtlTextureUsage.ShaderRead | MtlTextureUsage.PixelFormatView) };
        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLTextureDescriptor"), SelAlloc), SelInit);
        if (descriptor == 0)
        {
            return false;
        }

        try
        {
            MetalV2Native.SendVoidValue(descriptor, SelSetTextureType, (nuint)viewShape.TextureType);
            MetalV2Native.SendVoidValue(descriptor, SelSetPixelFormat, (nuint)viewShape.PixelFormat);
            MetalV2Native.SendVoidValue(descriptor, SelSetWidth, viewShape.Width);
            MetalV2Native.SendVoidValue(descriptor, SelSetHeight, viewShape.Height);
            MetalV2Native.SendVoidValue(descriptor, SelSetUsage, (nuint)viewShape.Usage);
            // The window buffer is shared; a texture over it has to be too.
            MetalV2Native.SendVoidValue(descriptor, SelSetStorageMode, Mtl.StorageModeShared);
            texture = MetalV2Native.SendNewBufferTexture(
                range.Buffer, SelNewBufferTexture, descriptor, (nuint)range.Offset, (nuint)bytesPerRow);
        }
        finally
        {
            MetalNative.SendVoid(descriptor, SelRelease);
        }

        if (texture == 0)
        {
            return false;
        }

        shape = viewShape;
        return true;
    }

    /// <summary>
    /// Gives a window view an owned texture, to be filled from guest memory like any other
    /// image. The old texture waits for the submissions that bound it. Caller holds the lock.
    ///
    /// Every path that writes an image or binds it as anything but a sampled texture comes
    /// here first, so a texture held from its BASE_LEVEL gets the whole chain here too: a
    /// write may name any level, and a GPU-written image is retiled back whole.
    /// </summary>
    private void PromoteLinearView(MetalCachedImage image)
    {
        if (image.FirstLevel != 0)
        {
            ReshapeLevelsLocked(image, 0, dropLossy: true);
            _baseLevelPromotions++;
            return;
        }

        // A lossy texture is sampled-only; whatever else is about to use the image needs a
        // texture that can be written and kept exactly.
        if (image.Shape.Lossy)
        {
            ReshapeLevelsLocked(image, 0, dropLossy: true);
            return;
        }

        if (!image.IsWindowLinearView)
        {
            return;
        }

        var shape = _transfer.ShapeFor(image.Description);
        var texture = CreateTexture(in shape, image.Description);
        RetireImage(image.PromoteToOwned(texture, in shape));
        RecountAllocatedLocked(image);
        _releaseCauses[(int)MetalImageReleaseCause.LinearViewPromoted]++;
        Interlocked.Decrement(ref _linearViews);
        Interlocked.Increment(ref _linearViewPromotions);
    }

    // An image format the transfer cannot carry would be a fatal error there, and a
    // texture is never worth stopping the title for: the description takes the
    // size-equivalent format instead, and the substitution is logged once.
    private static ImageDescription Admit(in ImageDescription description)
    {
        if (MetalV2Formats.IsSupported(description.PixelFormat))
        {
            return description;
        }

        var substitute = MetalV2Formats.SubstituteFor(description.BytesPerBlock);
        MetalV2Diagnostics.WarnOnce(
            $"admit:{(int)description.PixelFormat}",
            $"No Metal format carries this image; using the size-equivalent one: " +
            $"format={(int)description.PixelFormat} guestFormat={(uint)description.GuestFormat} " +
            $"bytesPerBlock={description.BytesPerBlock} substitute={(int)substitute}.");
        var admitted = description;
        admitted.PixelFormat = substitute;
        return admitted;
    }

    private nint CreateTexture(in MetalTextureShape shape, in ImageDescription description)
    {
        var descriptor = NewTextureDescriptor(in shape);
        try
        {
            var texture = MetalNative.Send(_owner.Device, SelNewTexture, descriptor);
            if (texture == 0)
            {
                throw GpuFatal.Fatal(
                    $"A Metal texture could not be created: format={shape.PixelFormat} type={shape.TextureType} " +
                    $"extent={shape.Width}x{shape.Height}x{shape.Depth} mips={shape.MipLevels} layers={shape.ArrayLength} " +
                    $"samples={shape.SampleCount} usage=0x{shape.Usage:X} address=0x{description.Data.Address:X16}.");
            }

            return texture;
        }
        finally
        {
            MetalNative.SendVoid(descriptor, SelRelease);
        }
    }

    // A private-storage texture descriptor for the shape; the caller releases it.
    private static nint NewTextureDescriptor(in MetalTextureShape shape)
    {
        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLTextureDescriptor"), SelAlloc), SelInit);
        if (descriptor == 0)
        {
            throw GpuFatal.Fatal("A Metal texture descriptor could not be created.");
        }

        MetalV2Native.SendVoidValue(descriptor, SelSetTextureType, (nuint)shape.TextureType);
        MetalV2Native.SendVoidValue(descriptor, SelSetPixelFormat, (nuint)shape.PixelFormat);
        MetalV2Native.SendVoidValue(descriptor, SelSetWidth, Math.Max(shape.Width, 1));
        MetalV2Native.SendVoidValue(descriptor, SelSetHeight, Math.Max(shape.Height, 1));
        MetalV2Native.SendVoidValue(descriptor, SelSetDepth, Math.Max(shape.Depth, 1));
        MetalV2Native.SendVoidValue(descriptor, SelSetMipmapLevelCount, Math.Max(shape.MipLevels, 1));
        MetalV2Native.SendVoidValue(descriptor, SelSetArrayLength, Math.Max(shape.ArrayLength, 1));
        MetalV2Native.SendVoidValue(descriptor, SelSetSampleCount, Math.Max(shape.SampleCount, 1));
        MetalV2Native.SendVoidValue(descriptor, SelSetUsage, (nuint)shape.Usage);
        MetalV2Native.SendVoidValue(descriptor, SelSetStorageMode, Mtl.StorageModePrivate);
        // Metal asserts on a lossy descriptor with a usage that cannot be compressed, so
        // the usage decides here whatever the shape asks for.
        if (shape.Lossy && (shape.Usage & CompressionBreakingUsage) == 0)
        {
            MetalV2Native.SendVoidValue(descriptor, SelSetCompressionType, CompressionTypeLossy);
        }

        return descriptor;
    }

    // How much of an image one transfer may map and stage at a time. A guest-memory
    // window is 4 GiB, but the staging a tiled transfer asks for is as large as the piece
    // it is given, so a very large image is moved a few layers at a time rather than
    // asking the ring for hundreds of megabytes in one submission.
    private const ulong MaxTransferPieceBytes = 32UL * 1024 * 1024;

    /// <summary>The piece size transfers are cut to; a test lowers it to reach the cap with a small image.</summary>
    internal ulong TransferPieceBytes { get; set; } = MaxTransferPieceBytes;

    // The pieces an image is transferred in: one piece for anything that maps whole, and
    // otherwise runs of whole layers, which is the only split whose guest bytes are
    // contiguous and whose subresources are expressible as a SubresourceRange. An image
    // that cannot be split that way stays a single piece and reports itself if it fails.
    private static bool TrySplitLayers(in ImageDescription description, out uint layers, out ulong layerBytes)
    {
        layers = description.TransferLayers;
        layerBytes = 0;
        if (layers <= 1 || description.Resources.Levels != 1 || description.IsVolume ||
            description.Data.Size % layers != 0)
        {
            return false;
        }

        layerBytes = description.Data.Size / layers;
        return layerBytes != 0;
    }

    // Uploads the guest bytes of a CPU-dirty image through the tiler, then any stencil copy owed on top of them. A use
    // that only reads the image keeps the texels it gave up as noise (KeepsNoiseForRead); one that writes it, and so
    // owns every byte afterwards, takes what guest memory holds.
    private void RefreshFromGuest(MetalCachedImage image, bool reads = false)
    {
        RefreshFromGuestCore(image, reads);
        if (image.PendingStencilSource is not null)
        {
            CompletePendingStencilCopy(image);
        }
    }

    private void RefreshFromGuestCore(MetalCachedImage image, bool reads = false)
    {
        using var censusScope = MetalGpuReferenceCensus.Scope(MetalRefKind.ImageUpload);
        if (!image.IsCpuDirty || image.Texture == 0 || ImageDescription.IsEmptyRange(image.Description.Data))
        {
            return;
        }

        if (reads && KeepsNoiseForRead(image))
        {
            return;
        }

        if (TryLoadDepthPlaneAlone(image))
        {
            return;
        }

        ref readonly var description = ref image.Description;
        // A texture held from its BASE_LEVEL reads only the coarser levels' bytes; guest
        // memory changing anywhere else changes nothing it holds.
        var residentStart = image.ResidentStart;
        var residentEnd = image.ResidentEnd;
        if (image.FirstLevel != 0 &&
            (image.DirtyEnd <= residentStart || image.DirtyStart >= residentEnd))
        {
            image.RefreshComplete();
            return;
        }

        if (TryRefreshLayers(image, reads) || TryRefreshHeldLevels(image) || TryRefreshDirtyRun(image, reads))
        {
            return;
        }

        if (image.IsGpuModified)
        {
            // Stale over a run an alias took while the texture still owns the rest: a
            // whole upload would replace bytes guest memory was never given. The run
            // stays stale rather than costing them - which serves the texture's older
            // bytes there, so it is counted (alias_run_refresh_refused) and warned about.
            Interlocked.Increment(ref _aliasRunRefreshRefused);
            var refusal = NoteRunRefusal(image);
            MetalV2Diagnostics.WarnOnce(
                $"alias-run-refresh:{description.PixelFormat}:{description.Extent.Width}x{description.Extent.Height}",
                "A GPU-written image stale over an alias run could not reload just that run, so it keeps " +
                $"its texture there: {description.PixelFormat} {description.Extent.Width}x{description.Extent.Height} " +
                $"0x{description.Data.Address:X16}+0x{description.Data.Size:X} " +
                $"dirty=0x{image.DirtyStart:X}..0x{image.DirtyEnd:X} runs={image.StaleRuns.Length} " +
                $"reason={RunRefusalNames[(int)refusal]} levels={description.Resources.Levels} " +
                $"layers={description.TransferLayers}.");
            return;
        }

        // Sized before anything below lands or ends: whether this upload meets an open render pass,
        // and which of the prelude's conditions it fails (MetalImageCache.UploadPrelude.cs). One that
        // fails none runs ahead of the open command buffer instead of ending its pass.
        MetalPreludeBlock? prelude = null;
        var hoisted = false;
        var moved = false;
        if (_owner.UploadWouldEndRenderPass)
        {
            var blocks = PreludeBlocks(image, residentStart, residentEnd, whole: true);
            hoisted = TryUploadInPrelude(image, residentStart, residentEnd, ref blocks, out moved);
            prelude = blocks;
        }

        var gathersBefore = _uploadGathers;
        IMetalSubmissionContext? context = null;
        if (!hoisted)
        {
            PrepareSparseUpload(image, residentStart, residentEnd);
            NoteUploadFromGuest(description.Data.Address + residentStart, residentEnd - residentStart);
            _owner.LandHeldCopies(description.Data.Address + residentStart, residentEnd - residentStart);
            if (description.HasStencil)
            {
                // The upload reads the stencil plane too: a command-processor store held for the commit over it lands first.
                NoteUploadFromGuest(description.Stencil.Address, description.Stencil.Size);
                _owner.LandHeldCopies(description.Stencil.Address, description.Stencil.Size);
            }

            context = _owner.BeginTransfer(MetalTransferCause.Upload, image.Texture);
            var residentSize = residentEnd - residentStart;
            var whole = residentSize <= TransferPieceBytes
                ? ResolveUploadSource(description.Data.Address + residentStart, residentSize)
                : default;
            if (whole.IsValid && whole.Size >= residentSize)
            {
                var stencil = description.HasStencil
                    ? ResolveUploadSource(description.Stencil.Address, description.Stencil.Size)
                    : default;
                moved = EncodeUpload(
                    context, in description, ResidentRange(image), whole, stencil, image.Texture,
                    residentStart, residentSize, image.FirstLevel);
            }
            else
            {
                moved = UploadInPieces(context, image);
            }
        }

        if (!moved)
        {
            // Nothing reached the texture, so it still disagrees with guest memory: the
            // image stays CPU-dirty and the next use tries again, rather than sampling
            // whatever the texture held as though it were the guest's bytes.
            return;
        }

        _uploadCauses[(int)image.DirtyCause]++;
        if (hoisted)
        {
            NoteHoistedUse(image, true);
        }
        else
        {
            NotePassEndingUpload(image.DirtyCause, prelude, gathersBefore);
        }

        NoteUploadForTrace(image, image.DirtyCause, residentEnd - residentStart, run: false);
        TraceTransfer("upload", image, residentStart, residentEnd, $"cause={image.DirtyCause} hoisted={hoisted}");
        if (TracedImageAddress != 0 && description.Data.Address == TracedImageAddress && _tracedUploads++ < 200)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][IMAGE-TRACE] upload cause={image.DirtyCause} bytes=0x{residentEnd - residentStart:X} " +
                $"hoisted={hoisted} serial={_owner.CurrentSerial} stack={TraceStack()}");
        }

        if (context is { WantsEncodedLabels: true })
        {
            context.ProfileEncoded(ProfileLabel("upload", in description));
        }

        NoteRefusedEnded(image, released: false);
        if (description.HasStencil)
        {
            image.ForgetStencilFrom();
        }

        image.RefreshComplete();
        Interlocked.Increment(ref _uploads);
    }

    // A surface whose dirty bytes are a small part of it is refreshed over just those
    // bytes: the run is widened to where the transfer plan says both its ends fall on
    // block-row boundaries, so every subresource it carries is carried whole. False when
    // the run is most of the image, cannot be aligned or cannot be mapped - the whole
    // image is then refreshed as before, because a partial refresh that loses bytes would
    // leave the texture disagreeing with guest memory for good.
    // With run sets an image may be stale over several runs: each is refreshed alone, every
    // one planned before any is encoded, and the half rule counts them all. A read leaves what is noise out.
    private bool TryRefreshDirtyRun(MetalCachedImage image, bool reads)
    {
        ref readonly var description = ref image.Description;
        // Only what the texture's levels read counts: the whole image, or for a texture
        // held from its BASE_LEVEL the coarser levels' run.
        var residentStart = image.ResidentStart;
        var residentEnd = image.ResidentEnd;
        if (!SubRangeTransfersEnabled || description.HasStencil)
        {
            _runRefusal = !SubRangeTransfersEnabled ? MetalRunRefusal.SubRangeOff : MetalRunRefusal.Stencil;
            return false;
        }

        Span<(ulong Start, ulong End)> wanted = stackalloc (ulong, ulong)[(2 * MetalCachedImage.MaxRuns) + 1];
        var staleRuns = image.StaleRuns;
        var leavesNoise = reads && image.NoiseRuns.Length != 0;
        if (leavesNoise)
        {
            staleRuns = wanted[..image.StaleRunsToRead(wanted)];
        }

        Span<(ulong Start, ulong End)> runs = stackalloc (ulong, ulong)[(2 * MetalCachedImage.MaxRuns) + 1];
        var count = 0;
        ulong stale = 0;
        foreach (var run in staleRuns)
        {
            var dirtyStart = Math.Max(run.Start, residentStart);
            var dirtyEnd = Math.Min(run.End, residentEnd);
            if (dirtyEnd > dirtyStart)
            {
                runs[count++] = (dirtyStart, dirtyEnd);
                stale += dirtyEnd - dirtyStart;
            }
        }

        var overHalf = stale > (residentEnd - residentStart) / 2;
        // A GPU-written image stale over every resident byte owes guest memory none of them: the run is the whole
        // resident range, reloaded through this same path (its sources, its order after the publication that made
        // the bytes) rather than refused for widening to the whole image (MetalImageCache.WholeStale.cs).
        var wholeStale = count != 0 && IsWholeStale(image, runs[..count], residentStart, residentEnd);
        if (wholeStale)
        {
            if (residentEnd - residentStart > TransferPieceBytes)
            {
                _runRefusal = MetalRunRefusal.WholeTooLarge;
                return false;
            }

            runs[0] = (residentStart, residentEnd);
            count = 1;
        }

        if (count == 0 || (overHalf && !NarrowRefreshPastHalf(image) && !wholeStale && !leavesNoise))
        {
            _runRefusal = count == 0 ? MetalRunRefusal.NoResidentRun : MetalRunRefusal.OverHalf;
            return false;
        }

        // A whole-stale run is the resident range already: nothing to widen, and no byte around it to protect.
        for (var index = 0; index < count && !wholeStale; index++)
        {
            if (!TryWidenRun(image, ref runs[index]))
            {
                return false;
            }
        }

        var cause = image.DirtyCause;
        var anyHoisted = false;
        foreach (var (start, end) in runs[..count])
        {
            if (!TryReloadRun(image, start, end, cause, wholeStale, ref anyHoisted))
            {
                return false;
            }

            _partialUploadBytesSaved += (long)(residentEnd - residentStart - (end - start));
        }

        NoteHoistedUse(image, anyHoisted);
        if (image.FirstLevel != 0)
        {
            // What is still dirty lies outside the levels the texture holds.
            image.RefreshComplete();
        }

        if (overHalf)
        {
            _runStats.NoteRefreshOverHalf();
        }

        if (wholeStale)
        {
            NoteWholeStaleReloaded(image);
        }

        return true;
    }

    // A run's ends moved out to where the transfer plan can cut (TryCoveringRun), inside the levels the texture holds.
    private bool TryWidenRun(MetalCachedImage image, ref (ulong Start, ulong End) run)
    {
        ref readonly var description = ref image.Description;
        if (!TryCoveringRun(in description, run.Start, run.End, out var start, out var end))
        {
            _runRefusal = MetalRunRefusal.NoCoveringRun;
            return false;
        }

        // The run's ends widen outward to cuts of the whole chain; the resident run's own
        // ends are where its levels' transfers start and stop, so cutting there loses none.
        var staleRun = run;
        run = (Math.Max(start, image.ResidentStart), Math.Min(end, image.ResidentEnd));
        // A GPU-written image owns the bytes around its stale run. Where the widened run reaches bytes guest
        // memory was never given (not published, not stale), the reload puts older bytes over them: counted
        // and warned about, since nothing here can reload less than a whole block row.
        if (image.IsGpuModified && run != staleRun &&
            !GuestHoldsImageBytes(image, run.Start, run.End, staleRun.Start, staleRun.End))
        {
            Interlocked.Increment(ref _aliasRunWidened);
            MetalV2Diagnostics.WarnOnce(
                $"alias-run-widened:{description.PixelFormat}:{description.Extent.Width}x{description.Extent.Height}",
                "A GPU-written image reloads a stale run widened over bytes only its texture holds: " +
                $"{description.PixelFormat} {description.Extent.Width}x{description.Extent.Height} " +
                $"0x{description.Data.Address:X16}+0x{description.Data.Size:X} " +
                $"stale=0x{staleRun.Start:X}..0x{staleRun.End:X} reload=0x{run.Start:X}..0x{run.End:X}.");
        }

        return true;
    }

    // Uploads the guest bytes [start, end) of the image, which the transfer plan can cut there. False when nothing of
    // them reached the texture; the caller decides what becomes of the image.
    private bool TryReloadRun(
        MetalCachedImage image, ulong start, ulong end, MetalImageDirtyCause cause, bool wholeStale, ref bool anyHoisted)
    {
        ref readonly var description = ref image.Description;
        // Each run goes ahead of the open buffer on its own conditions; one that stays in it names the
        // texture there, so no later run of this image moves ahead of it.
        MetalPreludeBlock? prelude = null;
        var hoisted = false;
        var moved = false;
        if (_owner.UploadWouldEndRenderPass)
        {
            // Whole: a device copy into the texture since its last refresh orders before the reload.
            var blocks = PreludeBlocks(image, start, end, whole: wholeStale);
            hoisted = TryUploadInPrelude(image, start, end, ref blocks, out moved);
            anyHoisted |= hoisted;
            prelude = blocks;
        }

        var gathersBefore = _uploadGathers;
        IMetalSubmissionContext? context = null;
        if (!hoisted)
        {
            var source = ResolveUploadSource(description.Data.Address + start, end - start);
            if (!source.IsValid || source.Size < end - start)
            {
                _runRefusal = MetalRunRefusal.SourceInvalid;
                NoteHoistedUse(image, anyHoisted);
                return false;
            }

            PrepareSparseUpload(image, start, end);
            NoteUploadFromGuest(description.Data.Address + start, end - start);
            _owner.LandHeldCopies(description.Data.Address + start, end - start);
            context = _owner.BeginTransfer(MetalTransferCause.Upload, image.Texture);
            moved = EncodeUpload(
                context, in description, ResidentRange(image), source, default, image.Texture, start, end - start,
                image.FirstLevel);
        }

        if (!moved)
        {
            // Nothing of this run reached the texture; the whole refresh decides what becomes of the image.
            _runRefusal = MetalRunRefusal.NotMoved;
            NoteHoistedUse(image, anyHoisted);
            return false;
        }

        _uploadCauses[(int)cause]++;
        if (!hoisted)
        {
            NotePassEndingUpload(cause, prelude, gathersBefore);
        }

        NoteUploadForTrace(image, cause, end - start, run: true);
        TraceTransfer("upload-run", image, start, end, $"cause={cause} hoisted={hoisted}");
        _partialUploads++;
        if (context is { WantsEncodedLabels: true })
        {
            context.ProfileEncoded(ProfileLabel("upload-run", in description));
        }

        if (image.FirstLevel == 0)
        {
            image.RefreshComplete(start, end);
            image.NoteReloadedRun(start, end);
        }

        NoteRefusedReloadedRun(image, start, end);
        Interlocked.Increment(ref _uploads);
        return true;
    }

    // Past half a stale run still goes alone for a GPU-written array (layered deferral leaves one stale over the
    // layers its passes have not overwritten yet): the whole refresh is no option there - it would replace the
    // layers only the texture holds - so the half rule, a cost rule, would only keep the stale layers.
    // TryRefreshDirtyRun and TryNarrowReloadRun both ask this, so they give one answer.
    // With run sets every GPU-written image goes the same way: a whole refresh is forbidden for any of them.
    private long _aliasRunWidened;

    private bool NarrowRefreshPastHalf(MetalCachedImage image) =>
        image.IsGpuModified && (image.RunCapacity > 1 || (LayerDeferEnabled && image.Description.IsLayered));

    // Whether TryRefreshDirtyRun, given [start, end) as the image's whole stale interval, reloads exactly that run
    // and nothing past it: sub-range transfers on, the half rule met, a covering run that does not widen, and guest
    // bytes it reads in place. A GPU-written image left stale over a run that fails this would keep its older texels.
    private bool CanReloadRunExactly(MetalCachedImage image, ulong start, ulong end)
    {
        ref readonly var description = ref image.Description;
        var resident = image.ResidentEnd - image.ResidentStart;
        return end > start && SubRangeTransfersEnabled && !description.HasStencil && image.FirstLevel == 0 &&
            (end - start <= resident / 2 || NarrowRefreshPastHalf(image)) &&
            TryCoveringRun(in description, start, end, out var runStart, out var runEnd) &&
            runStart == start && runEnd == end &&
            _guestMemory.TryResolveInPlace(description.Data.Address + start, end - start, out _);
    }

    // The run a restricted transfer may be given for a dirty range. The plan's own
    // alignments move *into* a range - a start forward, an end back - because they exist
    // to cut an image into runs that together cover it, where a byte one run drops the
    // next one picks up. A single run has no next one, so here each end is moved *out*
    // instead: the start back and the end forward, to the nearest cuts no part of the
    // transfer plan straddles - a block row of a tiled surface, a texel row of a linear
    // one, a layer of a depth plane. Each cut is confirmed by the opposite alignment
    // standing still on it, and an end that cannot be confirmed reaches the image's end
    // or its first byte instead. A run that widens to the whole image is refused, and
    // the caller transfers the whole image as before: bytes a run dropped would stay
    // stale, and a texture that disagrees with guest memory never catches up.
    // SHARPEMU_METAL_V2_DEPTH_LAYER_RUNS (on; =0 off): a depth run may begin at a layer boundary past the first.
    private static readonly bool DepthLayerRuns =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DEPTH_LAYER_RUNS") != "0";

    private bool TryCoveringRun(
        in ImageDescription description, ulong dirtyStart, ulong dirtyEnd, out ulong start, out ulong end) =>
        TryCoveringRun(_transfer, in description, dirtyStart, dirtyEnd, out start, out end);

    internal static bool TryCoveringRun(
        IMetalImageTransfer transfer, in ImageDescription description,
        ulong dirtyStart, ulong dirtyEnd, out ulong start, out ulong end) =>
        TryCoveringRun(transfer, in description, dirtyStart, dirtyEnd, DepthLayerRuns, out start, out end);

    internal static bool TryCoveringRun(
        IMetalImageTransfer transfer, in ImageDescription description,
        ulong dirtyStart, ulong dirtyEnd, bool depthLayerRuns, out ulong start, out ulong end)
    {
        // A colour surface begins a run at the cut it is dirty from: the texel row of a
        // linear one, the block row of a tiled one - a tile row of a 4 KiB mode, a macro
        // tile row of a 64 KiB one. A depth run begins at the layer it is dirty from: the
        // depth kernels walk a layer at a time, and MetalImageTransferTests.CoveringRuns
        // moves runs from layers 1-3 of D32 and D32S8 bit for bit.
        // SHARPEMU_METAL_V2_DEPTH_LAYER_RUNS=0 starts a depth run at the first byte again.
        start = description.IsDepth && !depthLayerRuns
            ? 0
            : transfer.AlignRunEnd(in description, 0, Math.Min(dirtyStart, dirtyEnd));
        if (transfer.AlignRunStart(in description, start) != start)
        {
            // Not a boundary a run may begin at after all; from the first byte, which is.
            start = 0;
        }

        // The first cut at or after the dirty end, confirmed as one a run may end at.
        end = Math.Min(transfer.AlignRunStart(in description, dirtyEnd), description.Data.Size);
        if (end < dirtyEnd || transfer.AlignRunEnd(in description, start, end) != end)
        {
            // Nothing between the dirty end and the image's end can be dropped, so a run
            // that reaches the end covers whatever the alignment would have cut.
            end = description.Data.Size;
        }

        return end > start && end - start < description.Data.Size;
    }

    private long _partialUploads;
    private long _partialUploadBytesSaved;
    private long _partialWritebacks;
    private long _partialWritebackBytesSaved;

    /// <summary>What the sub-range transfers have saved, for the periodic report.</summary>
    public (long Uploads, long UploadBytes, long Writebacks, long WritebackBytes) TakePartialTransfers() =>
        (Interlocked.Exchange(ref _partialUploads, 0),
         Interlocked.Exchange(ref _partialUploadBytesSaved, 0),
         Interlocked.Exchange(ref _partialWritebacks, 0),
         Interlocked.Exchange(ref _partialWritebackBytesSaved, 0));

    // SHARPEMU_METAL_V2_SUBRANGE=0 refreshes and publishes whole images again, for a
    // comparison or a bisect.
    private static readonly bool SubRangeTransfersEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_SUBRANGE") != "0";

    // Moves an image that is too large to map or stage whole, a run of layers at a time.
    // Layers that are not one window-resident span are cut into the runs that are, so an
    // image whose guest range crosses a window edge still lands whole.
    // SHARPEMU_METAL_V2_UPLOAD_GATHER=0 lets an upload read a staged range as the CPU copied it, pending GPU writes or not.
    private static readonly bool UploadGatherEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_UPLOAD_GATHER") != "0";

    private long _uploadGathers;

    /// <summary>Uploads whose staged source the GPU gathered behind pending writes, since the last call.</summary>
    public long TakeUploadGathers() => Interlocked.Exchange(ref _uploadGathers, 0);

    // The GPU view of guest bytes an upload reads. A range one window covers is read in place, after
    // everything recorded before it. Any other range is staged: the CPU copies what guest memory holds
    // right now, which misses whatever recorded or in-flight GPU work has yet to store there - the retile
    // of the alias an image was just handed over from, above all. Those staged bytes are gathered again
    // on the GPU, behind that work. Black Myth: Wukong's sky capture hands its six faces between 1- to
    // 6-layer images through guest memory; whenever a window edge cut their range (it moves with the
    // command buffers), a face came back as whatever the transient memory held before - stale bytes
    // read as half floats, NaN and Inf that the sky light and Lumen's history then kept, tinting the
    // characters of the Erlang cinematic white, purple, red, green or blue in about half the runs.
    // A staged copy reads guest memory with the resident-backing policy (ImageRead, MetalImageCache.ResidentLevels.cs).
    private MetalGuestRange ResolveUploadSource(ulong address, ulong size, bool whole = false)
    {
        // Asked before the CPU copies the range too: work that completes while it copies is not pending afterwards.
        // A range a window covers, nearly every one, is not copied.
        var pending = false;
        if (UploadGatherEnabled && _owner.AsksBeforeStaging)
        {
            if (_guestMemory.TryResolveInPlace(address, size, out var window))
            {
                return window;
            }

            pending = _owner.HasPendingGpuWrite(address, size);
        }

        var source = _guestMemory.Resolve(address, size, whole, ImageRead);
        if (UploadGatherEnabled && source.IsValid && !_guestMemory.IsInPlace(source))
        {
            var staged = Math.Min(size, source.Size);
            if (_owner.HasPendingGpuWrite(address, staged) || (pending && _owner.StageOvertaken(address, staged)))
            {
                _owner.GatherStagedRange(address, source with { Size = staged });
                _uploadGathers++;
            }
        }

        return source;
    }

    private bool UploadInPieces(IMetalSubmissionContext context, MetalCachedImage image)
    {
        ref readonly var description = ref image.Description;
        if (!TrySplitLayers(in description, out var layers, out var layerBytes))
        {
            // One window, never the ring: a range this large is past what the ring
            // stages, and staging it would carry only its prefix. A texture held from its
            // BASE_LEVEL maps the coarser levels' run alone (a split image has one level,
            // so the layer pieces below never have a first level to keep).
            var residentStart = image.ResidentStart;
            var residentSize = image.ResidentEnd - residentStart;
            var source = _guestMemory.ResolveWritable(description.Data.Address + residentStart, residentSize);
            if (!source.IsValid)
            {
                return UploadInRuns(context, image, residentStart, image.ResidentEnd);
            }

            var stencil = description.HasStencil
                ? ResolveUploadSource(description.Stencil.Address, description.Stencil.Size)
                : default;
            return EncodeUpload(
                context, in description, ResidentRange(image), source, stencil, image.Texture,
                residentStart, residentSize, image.FirstLevel);
        }

        var batch = (uint)Math.Clamp(TransferPieceBytes / layerBytes, 1, layers);
        var stencilLayerBytes = description.HasStencil && layers != 0 ? description.Stencil.Size / layers : 0;
        MetalV2Diagnostics.InfoOnce(
            "image-pieces",
            $"An image is transferred in pieces because it does not map or stage whole: " +
            $"address=0x{description.Data.Address:X16} size=0x{description.Data.Size:X} layers={layers} " +
            $"batch={batch} ({_guestMemory.DescribeResolve(description.Data.Address, description.Data.Size)}).");
        var moved = false;
        for (uint first = 0; first < layers; first += batch)
        {
            var count = Math.Min(batch, layers - first);
            var pieceBase = layerBytes * first;
            var pieceSize = layerBytes * count;
            // A piece past the run size - a single layer that large - is past what the
            // ring stages whole, so only a window may carry it in one transfer.
            var piece = pieceSize <= TransferPieceBytes
                ? ResolveUploadSource(description.Data.Address + pieceBase, pieceSize)
                : _guestMemory.ResolveWritable(description.Data.Address + pieceBase, pieceSize);
            if (!piece.IsValid || piece.Size < pieceSize)
            {
                // These layers are not one span a transfer can read; cut them into the
                // runs that are rather than leaving the whole piece stale.
                moved |= UploadInRuns(context, image, pieceBase, pieceBase + pieceSize);
                continue;
            }

            var stencilPiece = description.HasStencil && stencilLayerBytes != 0
                ? ResolveUploadSource(
                    description.Stencil.Address + (stencilLayerBytes * first), stencilLayerBytes * count)
                : default;
            var range = new SubresourceRange(0, description.Resources.Levels, first, count);
            moved |= EncodeUpload(
                context, in description, range, piece, stencilPiece, image.Texture, pieceBase, pieceSize);
        }

        return moved;
    }

    // One upload piece. One the transfer refused (a multisampled image, a source shorter than
    // the piece) reached nothing, so it is counted and named, and the caller treats those
    // bytes as not uploaded.
    private bool EncodeUpload(
        IMetalSubmissionContext context, in ImageDescription description, SubresourceRange range,
        MetalGuestRange source, MetalGuestRange stencil, nint texture, ulong guestBase, ulong pieceSize,
        uint textureFirstLevel = 0, bool expandBlocks = false)
    {
        if (expandBlocks
                ? _transfer.TryEncodeExpandedBlocks(context, in description, range, source, texture, guestBase, pieceSize)
                : _transfer.EncodeGuestToTexture(
                    context, in description, range, source, stencil, texture, guestBase, pieceSize, textureFirstLevel))
        {
            return true;
        }

        Interlocked.Increment(ref _refusedUploads);
        MetalV2Diagnostics.WarnOnce(
            $"upload-refused:{description.PixelFormat}:{description.Samples}:{description.TileMode}",
            "An image upload encoded nothing, so the texture does not hold the guest's bytes there and the " +
            $"image stays stale over them: address=0x{description.Data.Address:X16} piece=0x{guestBase:X}+0x{pieceSize:X} " +
            $"{ProfileLabel("upload", in description)}.");
        return false;
    }

    // A GPU-written image stale over a run an alias took from it holds old bytes there,
    // and a writeback that carries them would overwrite whatever the alias has published
    // since. The run is reloaded from guest memory first, so the writeback puts back
    // what guest memory already holds. It stays stale afterwards: the alias may not have
    // published yet, and when it does this image has to reload the run again.
    // Set (under the lock) while RefreshBeforeWriteback reloads: its runs go stale again, so the reload is no early read.
    private int _refreshingBeforeWriteback;

    private void NoteUploadFromGuest(ulong address, ulong size)
    {
        if (_refreshingBeforeWriteback == 0)
        {
            _owner.NoteUploadFromGuest(address, size);
        }
    }

    private void RefreshBeforeWriteback(MetalCachedImage image)
    {
        if (!image.IsCpuDirty)
        {
            return;
        }

        var cause = image.DirtyCause;
        Span<(ulong Start, ulong End)> runs = stackalloc (ulong, ulong)[MetalCachedImage.MaxRuns];
        var count = image.StaleRuns.Length;
        image.StaleRuns.CopyTo(runs);
        _refreshingBeforeWriteback++;
        try
        {
            RefreshFromGuest(image);
        }
        finally
        {
            _refreshingBeforeWriteback--;
        }

        foreach (var (start, end) in runs[..count])
        {
            image.MarkCpuDirty(cause, start, end);
        }
    }

    // Retiles a GPU-written image back into guest memory; afterwards guest memory and
    // the texture agree, so the image stays cached and clean.
    // SHARPEMU_METAL_V2_TRACE_BIG_WRITEBACKS=<MB> (diagnostic): each writeback of an image at least that large, once
    // per address and cause, with the stack that asked for it.
    private static readonly ulong TraceBigWritebackBytes =
        ulong.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_TRACE_BIG_WRITEBACKS"), out var bigMegabytes)
            ? bigMegabytes << 20 : 0;

    private readonly HashSet<(ulong, MetalWritebackCause)> _tracedBigWritebacks = new();

    // Writebacks over that size so far, for a caller that wants to know whether its flush made one.
    internal long BigWritebacks;

    // The callers of a traced image's transfer, innermost first (SHARPEMU_METAL_V2_TRACE_IMAGE_ADDR).
    private static string TraceStack() =>
        string.Join(" < ", new System.Diagnostics.StackTrace(2, false).GetFrames()
            .Select(static frame => frame.GetMethod())
            .Where(static method => method?.DeclaringType is not null)
            .Take(10)
            .Select(static method => $"{method!.DeclaringType!.Name}.{method.Name}"));

    private int _tracedUploads;

    private void TraceBigWriteback(in ImageDescription description, MetalWritebackCause cause)
    {
        if (_tracedBigWritebacks.Count >= 64 || !_tracedBigWritebacks.Add((description.Data.Address, cause)))
        {
            return;
        }

        var frames = new System.Diagnostics.StackTrace(2, false).GetFrames()
            .Select(static frame => frame.GetMethod())
            .Where(static method => method?.DeclaringType is not null)
            .Take(14)
            .Select(static method => $"{method!.DeclaringType!.Name}.{method.Name}");
        Console.Error.WriteLine(
            $"[METAL-V2][BIG-WRITEBACK] address=0x{description.Data.Address:X} {ProfileLabel("writeback", in description)} " +
            $"cause={cause} stack={string.Join(" < ", frames)}");
    }

    private MetalWritebackOutcome WriteBackToGuest(MetalCachedImage image, MetalWritebackCause cause)
    {
        using var censusScope = MetalGpuReferenceCensus.Scope(MetalRefKind.ImageWriteback);
        if (!image.IsGpuModified || image.Texture == 0 || ImageDescription.IsEmptyRange(image.Description.Data))
        {
            image.ClearGpuModified();
            return MetalWritebackOutcome.Complete;
        }

        if (TrySkipWholeStaleWriteback(image) || TryWriteBackStencilAlone(image, cause))
        {
            return MetalWritebackOutcome.Complete;
        }

        if (RefuseWritebackForTest?.Invoke(image) == true)
        {
            // A writeback that records nothing, as one without a guest window does below.
            Interlocked.Increment(ref _unrecordedWritebacks);
            return MetalWritebackOutcome.Failed;
        }

        if (image.IsCpuDirty && TryWriteBackAroundStale(image, 0, image.Description.Data.Size, cause))
        {
            // Guest memory holds every byte of the image now, and the newer copy of the stale ones.
            image.ClearGpuModified();
            return MetalWritebackOutcome.Complete;
        }

        RefreshBeforeWriteback(image);
        NoteRefusedRead(image, RefusedRead.Writeback, cause.ToString());
        ref readonly var description = ref image.Description;
        if (TraceBigWritebackBytes != 0 && description.Data.Size >= TraceBigWritebackBytes)
        {
            BigWritebacks++;
            TraceBigWriteback(in description, cause);
        }

        _owner.LandHeldCopies(description.Data.Address, description.Data.Size);
        var destination = description.Data.Size <= TransferPieceBytes
            ? _guestMemory.ResolveWritable(description.Data.Address, description.Data.Size)
            : default;
        var context = _owner.BeginTransfer(MetalTransferCause.Writeback, image.Texture);
        ulong written;
        if (destination.IsValid && destination.Size >= description.Data.Size)
        {
            // A stencil plane another image took over is that image's to publish; one left to the guest is the guest's.
            var stencil = description.HasStencil && !image.StencilPlaneStale && !image.StencilPlaneUnclaimed
                ? _guestMemory.ResolveWritable(description.Stencil.Address, description.Stencil.Size)
                : default;
            var range = new SubresourceRange(0, description.Resources.Levels, 0, description.TransferLayers);
            written = _transfer.EncodeTextureToGuest(
                context, in description, range, image.Texture, destination, stencil, 0, description.Data.Size)
                ? description.Data.Size
                : 0;
        }
        else
        {
            written = WriteBackInPieces(context, image);
        }

        if (written == 0)
        {
            // Nothing recorded: the texture alone still holds the image.
            Interlocked.Increment(ref _unrecordedWritebacks);
            MetalV2Diagnostics.WarnOnce(
                $"writeback-unrecorded:{description.PixelFormat}:{description.Samples}:{description.TileMode}",
                "A GPU-written image's writeback recorded nothing, so it stays GPU-written and only its texture " +
                $"holds it: address=0x{description.Data.Address:X16} {ProfileLabel("writeback", in description)} " +
                $"({_guestMemory.DescribeResolve(description.Data.Address, description.Data.Size)}).");
            return MetalWritebackOutcome.Failed;
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded(ProfileLabel("writeback", in description));
        }
        // Asked before the flags are cleared: a plane that is stale or left to the guest is not in this writeback.
        var carriesStencil = description.HasStencil && !image.StencilPlaneStale && !image.StencilPlaneUnclaimed;
        image.ClearGpuModified();
        _writebackBytes += (long)written;
        // The retile is a GPU store into guest memory: until it completes the bytes
        // in guest memory are the old ones, so a read of them has to wait for it.
        NoteOwnGuestWrite(description.Data.Address, description.Data.Size);
        // And a guest store into them waits for it too (MetalImageCache.WritebackFence.cs).
        FenceWriteback(description.Data.Address, description.Data.Size, context.SubmissionSerial, cause);
        if (carriesStencil)
        {
            // Noted whether or not every piece of the plane found a window: the hazard is
            // that a read sees stale bytes, and over-noting only costs a wait.
            NoteOwnGuestWrite(description.Stencil.Address, description.Stencil.Size);
            FenceWriteback(description.Stencil.Address, description.Stencil.Size, context.SubmissionSerial, cause);
        }

        _writebackCauses[(int)cause]++;
        Interlocked.Increment(ref _writebacks);
        TraceTransfer("writeback", image, 0, written, $"cause={cause}");
        if (TracedImageAddress != 0 && description.Data.Address == TracedImageAddress && _tracedWritebacks++ < 200)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][IMAGE-TRACE] writeback cause={cause} written=0x{written:X}/0x{description.Data.Size:X} " +
                $"tex=0x{image.Texture:X} levels={description.Resources.Levels} serial={context.SubmissionSerial} " +
                $"stencilStale={image.StencilPlaneStale} unclaimed={image.StencilPlaneUnclaimed} stack={TraceStack()}");
        }

        if (written < description.Data.Size)
        {
            // Some bytes no run could carry: guest memory holds the old ones there.
            Interlocked.Increment(ref _shortWritebacks);
            return MetalWritebackOutcome.Partial;
        }

        return MetalWritebackOutcome.Complete;
    }

    // The writeback counterpart of UploadInPieces: a run of layers at a time, writing
    // only through windows, because a retile stores into guest memory and the upload ring
    // is nobody's guest memory. A run with no writable window keeps the texture
    // authoritative for those layers and says so. Returns the image bytes carried.
    private ulong WriteBackInPieces(IMetalSubmissionContext context, MetalCachedImage image)
    {
        ref readonly var description = ref image.Description;
        if (!TrySplitLayers(in description, out var layers, out var layerBytes))
        {
            return WriteBackInRuns(context, image, 0, description.Data.Size);
        }

        var batch = (uint)Math.Clamp(TransferPieceBytes / layerBytes, 1, layers);
        var stencilLayerBytes = description.HasStencil && !image.StencilPlaneStale && !image.StencilPlaneUnclaimed && layers != 0 ? description.Stencil.Size / layers : 0;
        var written = 0UL;
        for (uint first = 0; first < layers; first += batch)
        {
            var count = Math.Min(batch, layers - first);
            var pieceBase = layerBytes * first;
            var pieceSize = layerBytes * count;
            var piece = _guestMemory.ResolveWritable(description.Data.Address + pieceBase, pieceSize);
            if (!piece.IsValid || piece.Size < pieceSize)
            {
                // These layers are not one backed span; cut them into the runs that are
                // rather than leaving the whole piece in the texture.
                written += WriteBackInRuns(context, image, pieceBase, pieceBase + pieceSize);
                continue;
            }

            var stencilPiece = description.HasStencil && stencilLayerBytes != 0
                ? _guestMemory.ResolveWritable(
                    description.Stencil.Address + (stencilLayerBytes * first), stencilLayerBytes * count)
                : default;
            var range = new SubresourceRange(0, description.Resources.Levels, first, count);
            written += _transfer.EncodeTextureToGuest(
                context, in description, range, image.Texture, piece, stencilPiece, pieceBase, pieceSize)
                ? pieceSize
                : 0;
        }

        return written;
    }

    // The last resort of a writeback: a range of an image whose guest bytes are not one
    // backed span at all, cut into runs the way an upload is (PlanUploadRuns). A run one
    // window holds whole is written in place. A run none does - a depth slice, which the
    // depth kernels write only whole, scattered over the backing in 64 KB pieces; a band
    // that crosses a window edge - is staged (WriteBackStaged). Only bytes no window holds at
    // all, a hole in the guest mapping, stay in the texture. Returns the image bytes carried.
    private ulong WriteBackInRuns(IMetalSubmissionContext context, MetalCachedImage image, ulong from, ulong to)
    {
        ref readonly var description = ref image.Description;
        var address = description.Data.Address;
        var runs = new List<UploadRun>();
        // What no run is planned for shows as written falling short of the range below.
        _ = PlanUploadRuns(
            _transfer, in description, from, to, TransferPieceBytes,
            (offset, size) => _guestMemory.ResolveWritablePrefix(address + offset, size).Size, runs,
            _guestMemory.MaxWindowBytes);
        var range = new SubresourceRange(0, description.Resources.Levels, 0, description.TransferLayers);
        // The stencil plane is named by layers, not by the depth plane's bytes: one
        // layer of stencil is a byte per texel where one layer of depth is four, so a
        // run's stencil bytes are its layers' stencil bytes.
        var layers = description.TransferLayers;
        var layerBytes = layers != 0 ? description.Data.Size / layers : 0;
        var stencilLayerBytes = description.HasStencil && !image.StencilPlaneStale && !image.StencilPlaneUnclaimed && layers != 0 ? description.Stencil.Size / layers : 0;
        var written = 0UL;
        StringBuilder? trace = null;
        foreach (var run in runs)
        {
            var stencil = stencilLayerBytes != 0 && layerBytes != 0
                ? _guestMemory.ResolveWritable(
                    description.Stencil.Address + (stencilLayerBytes * (run.Offset / layerBytes)),
                    stencilLayerBytes * Math.Max(1UL, run.Size / layerBytes))
                : default;
            var carried = 0UL;
            if (!run.Staged)
            {
                var destination = _guestMemory.ResolveWritable(address + run.Offset, run.Size);
                if (destination.IsValid && destination.Size >= run.Size &&
                    _transfer.EncodeTextureToGuest(
                        context, in description, range, image.Texture,
                        destination with { Size = run.Size }, stencil, run.Offset, run.Size))
                {
                    carried = run.Size;
                }
            }
            else
            {
                carried = WriteBackStaged(context, image, range, run.Offset, run.Size, stencil);
            }

            if (carried < run.Size)
            {
                trace ??= Opened(from, written);
            }

            if (trace != null)
            {
                Trace(trace, carried == run.Size ? (run.Staged ? "staged" : "run") : "lost", run.Offset, run.Size);
            }

            written += carried;
        }

        var size = Math.Min(to, description.Data.Size);
        if (written < size - from && TryTakeUnwrittenWritebackReport(out var suppressed))
        {
            // Counted from what the runs carried rather than from the steps over holes:
            // a block row the boundary falls inside is not carried either, and saying so
            // is how a surface that comes out part stale is recognised. Written once the
            // cache lock is let go (FlushUnwrittenWritebackReports).
            _unwrittenWritebackReports.Enqueue(new UnwrittenWritebackReport(
                address + from, size - from, size - from - written, description, trace?.ToString() ?? "", suppressed));
        }

        return written;
    }

    private readonly record struct UnwrittenWritebackReport(
        ulong Address, ulong Size, ulong Unwritten, ImageDescription Description, string Runs, long Suppressed);

    private readonly System.Collections.Concurrent.ConcurrentQueue<UnwrittenWritebackReport> _unwrittenWritebackReports = new();
    private long _lastUnwrittenWritebackReport;
    private long _suppressedUnwrittenWritebackReports;

    // At most one report a second; the next one says how many it stands for.
    private bool TryTakeUnwrittenWritebackReport(out long suppressed)
    {
        suppressed = 0;
        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        var last = Interlocked.Read(ref _lastUnwrittenWritebackReport);
        if ((last != 0 && now - last < System.Diagnostics.Stopwatch.Frequency) ||
            Interlocked.CompareExchange(ref _lastUnwrittenWritebackReport, now, last) != last)
        {
            Interlocked.Increment(ref _suppressedUnwrittenWritebackReports);
            return false;
        }

        suppressed = Interlocked.Exchange(ref _suppressedUnwrittenWritebackReports, 0);
        return true;
    }

    // Without the cache lock: formats and writes the reports writebacks queued under it.
    private void FlushUnwrittenWritebackReports()
    {
        while (_unwrittenWritebackReports.TryDequeue(out var report))
        {
            var description = report.Description;
            Console.Error.WriteLine(
                $"[METAL-V2][WARN] A GPU-written image has guest bytes no run covers, so those stay in the texture: " +
                $"address=0x{report.Address:X16} size=0x{report.Size:X} unwritten=0x{report.Unwritten:X} " +
                $"{ProfileLabel("writeback", in description)} runs=[{report.Runs}] " +
                $"({_guestMemory.DescribeResolve(description.Data.Address, description.Data.Size)})" +
                (report.Suppressed != 0 ? $"; {report.Suppressed} more since the last report." : "."));
        }
    }

    // A writeback run no window holds whole: the texture is retiled into scratch and the
    // scratch copied into each backed piece of the run, all on the GPU in this command
    // buffer, and the caller notes and fences the image's range as for any writeback. The
    // scratch first takes the guest's bytes, so a byte of the run the retile does not write
    // keeps its value, as it does in place. The scratch is a hazard-tracked staging buffer,
    // so Metal orders the three passes through it (each reads or writes it); the guest ring
    // and windows are untracked. Returns the run bytes carried: every backed one.
    private ulong WriteBackStaged(
        IMetalSubmissionContext context, MetalCachedImage image, SubresourceRange range, ulong offset, ulong size,
        MetalGuestRange stencil)
    {
        ref readonly var description = ref image.Description;
        var address = description.Data.Address + offset;
        var pieces = new List<(ulong At, MetalGuestRange Guest)>();
        for (var at = 0UL; at < size;)
        {
            var piece = _guestMemory.ResolveWritablePrefix(address + at, size - at);
            if (!piece.IsValid || piece.Size == 0)
            {
                at += Math.Min(size - at, HoleStepBytes - ((address + at) & (HoleStepBytes - 1)));
                continue;
            }

            var length = Math.Min(piece.Size, size - at);
            pieces.Add((at, piece with { Size = length }));
            at += length;
        }

        if (pieces.Count == 0)
        {
            return 0;
        }

        var scratch = _transfer.AcquireTrackedScratch(context, size);
        var copies = new (MetalGuestRange From, MetalGuestRange To)[pieces.Count];
        var carried = 0UL;
        for (var index = 0; index < pieces.Count; index++)
        {
            var (at, guest) = pieces[index];
            copies[index] = (guest, scratch with { Offset = scratch.Offset + at, Size = guest.Size, GpuAddress = scratch.GpuAddress + at });
            carried += guest.Size;
        }

        _transfer.EncodeBufferCopies(context, copies);
        if (!_transfer.EncodeTextureToGuest(context, in description, range, image.Texture, scratch, stencil, offset, size))
        {
            // The retile encoded nothing: copying the scratch back would only rewrite the
            // guest's own bytes, and the run is not carried.
            return 0;
        }

        for (var index = 0; index < copies.Length; index++)
        {
            copies[index] = (copies[index].To, copies[index].From);
        }

        _transfer.EncodeBufferCopies(context, copies);
        Interlocked.Increment(ref _stagedWritebackRuns);
        return carried;
    }

    /// <summary>One run of an upload walk: image bytes, and whether the ring stages them.</summary>
    internal readonly record struct UploadRun(ulong Offset, ulong Size, bool Staged);

    // The upload counterpart of WriteBackInRuns: a range of an image whose guest bytes
    // are not one window-resident span - most often a large image that crosses the edge
    // between two windows. Each run is the longest prefix one window covers, pulled back
    // to a boundary no subresource straddles, and the transfer is restricted to it. A run
    // is at most TransferPieceBytes, except a subresource the transfer moves only whole that
    // is larger - a depth slice past the piece - which is one run of its own size
    // (PlanUploadRuns). Asking for a run moves the window edge inside it out of the way when
    // the command buffer has not used the windows beside that edge yet, so a backed byte
    // reaches the texture through a window, and the ring stages only what no window holds
    // now: whole, even a run past the ring's cap.
    private bool UploadInRuns(
        IMetalSubmissionContext context, MetalCachedImage image, ulong from, ulong to, bool expandBlocks = false)
    {
        ref readonly var description = ref image.Description;
        var address = description.Data.Address;
        var runs = new List<UploadRun>();
        var uncovered = PlanUploadRuns(
            _transfer, in description, from, to, TransferPieceBytes,
            (offset, size) => _guestMemory.ResolveWritablePrefix(address + offset, size).Size, runs,
            _guestMemory.MaxWindowBytes);
        var range = ResidentRange(image);
        // The stencil plane is named by layers, as in WriteBackInRuns.
        var layers = description.TransferLayers;
        var layerBytes = layers != 0 ? description.Data.Size / layers : 0;
        var stencilLayerBytes = description.HasStencil && layers != 0 ? description.Stencil.Size / layers : 0;
        var moved = 0UL;
        var staged = 0UL;
        foreach (var run in runs)
        {
            // Staged whole: a run past the ring's cap is one subresource the transfer cannot
            // cut (PlanUploadRuns), and a prefix of it would be refused as too short.
            var source = run.Staged
                ? ResolveUploadSource(address + run.Offset, run.Size, whole: true)
                : _guestMemory.ResolveWritable(address + run.Offset, run.Size);
            if (!source.IsValid || source.Size < run.Size)
            {
                uncovered += run.Size;
                continue;
            }

            var stencil = stencilLayerBytes != 0 && layerBytes != 0
                ? ResolveUploadSource(
                    description.Stencil.Address + (stencilLayerBytes * (run.Offset / layerBytes)),
                    stencilLayerBytes * Math.Max(1UL, run.Size / layerBytes))
                : default;
            if (!EncodeUpload(
                    context, in description, range, source with { Size = run.Size }, stencil, image.Texture,
                    run.Offset, run.Size, image.FirstLevel, expandBlocks))
            {
                uncovered += run.Size;
                continue;
            }

            moved += run.Size;
            staged += run.Staged ? run.Size : 0;
        }

        MetalV2Diagnostics.InfoOnce(
            expandBlocks ? "block-expansion-runs" : "image-upload-runs",
            $"An image that is not one window-resident span is uploaded in runs: " +
            $"address=0x{address + from:X16} size=0x{Math.Min(to, description.Data.Size) - from:X} " +
            $"runs={runs.Count} staged=0x{staged:X} " +
            $"({_guestMemory.DescribeResolve(address, description.Data.Size)}).");
        if (uncovered != 0)
        {
            MetalV2Diagnostics.WarnOnce(
                "upload-unresolved",
                $"An image has guest bytes no upload run covers, so the texture keeps what it holds there: " +
                $"address=0x{address + from:X16} size=0x{Math.Min(to, description.Data.Size) - from:X} " +
                $"uncovered=0x{uncovered:X} {ProfileLabel("upload", in description)} " +
                $"({_guestMemory.DescribeResolve(address, description.Data.Size)}).");
        }

        return moved != 0;
    }

    // The runs an upload of [from, to) is cut into, given how many bytes from an image
    // offset one window holds (zero when none holds the first byte). The walk is the one
    // WriteBackInRuns makes: start where a run may begin, take the window's prefix up to
    // maxRunBytes, pull its end back to a cut no subresource straddles. Where that leaves
    // nothing - no window holds a whole block row from here - the bytes up to the first
    // cut past what the window holds are staged instead, never more than maxRunBytes, so
    // the ring stays inside its cap. The one exception is a subresource the transfer moves
    // only whole and that is larger than maxRunBytes - a depth slice, which the depth
    // kernels walk a layer at a time: it is one run, in place or staged, up to
    // maxUnitBytes (the largest window, which bounds what a window or the ring holds
    // whole), since a cap below it would leave it in neither direction. Returns the bytes
    // no run carries.
    internal static ulong PlanUploadRuns(
        IMetalImageTransfer transfer, in ImageDescription description, ulong from, ulong to, ulong maxRunBytes,
        Func<ulong, ulong, ulong> windowPrefix, List<UploadRun> runs, ulong maxUnitBytes = 0)
    {
        var size = Math.Min(to, description.Data.Size);
        var uncovered = 0UL;
        for (var offset = from; offset < size;)
        {
            var start = transfer.AlignRunStart(in description, offset);
            if (start > offset)
            {
                // Inside a transfer whose head a step stepped past; nothing carries it.
                uncovered += Math.Min(size, start) - offset;
                offset = start;
                continue;
            }

            var remaining = Math.Min(size - offset, maxRunBytes);
            if (remaining < size - offset && transfer.AlignRunEnd(in description, offset, offset + remaining) <= offset)
            {
                // No cut within a run's worth: the subresource here is larger than a run.
                var unitEnd = Math.Min(transfer.AlignRunStart(in description, offset + remaining), size);
                if (unitEnd - offset <= maxUnitBytes && transfer.AlignRunEnd(in description, offset, unitEnd) == unitEnd)
                {
                    remaining = unitEnd - offset;
                }
            }

            var resident = Math.Min(windowPrefix(offset, remaining), remaining);
            var end = resident != 0
                ? transfer.AlignRunEnd(in description, offset, offset + resident)
                : offset;
            if (end > offset)
            {
                runs.Add(new UploadRun(offset, end - offset, Staged: false));
                offset = end;
                continue;
            }

            // A hole in the guest mapping, or a window edge that cannot move in this
            // command buffer: stage up to the first cut past what the window holds, and at
            // least past one page.
            var cut = transfer.AlignRunStart(in description, offset + Math.Max(resident, HoleStepBytes));
            end = transfer.AlignRunEnd(in description, offset, Math.Min(Math.Min(cut, size), offset + remaining));
            if (end <= offset)
            {
                // One block row larger than a run: nothing may carry it.
                var step = Math.Min(size - offset, Math.Max(resident, HoleStepBytes));
                uncovered += step;
                offset += step;
                continue;
            }

            runs.Add(new UploadRun(offset, end - offset, Staged: true));
            offset = end;
        }

        return uncovered;
    }

    // The trace is opened at the first run that falls short, so the runs before it are not
    // in it; what they carried goes in as one entry, and the entries then account for every
    // byte. A walk that carries everything allocates no trace.
    private static StringBuilder Opened(ulong from, ulong carried)
    {
        var trace = new StringBuilder();
        if (carried != 0)
        {
            Trace(trace, "run", from, carried);
        }

        return trace;
    }

    // What a run walk did, for the warning that follows a walk which left bytes behind:
    // which offsets carried and which were stepped over says whether the loss is a gap
    // in the guest mapping or a cut the transfer cannot make.
    private static void Trace(StringBuilder trace, string kind, ulong offset, ulong bytes)
    {
        if (trace.Length > 512)
        {
            return;
        }

        if (trace.Length != 0)
        {
            trace.Append(' ');
        }

        trace.Append($"{kind}@0x{offset:X}+0x{bytes:X}");
    }

    // How far a run walk steps past guest bytes no window covers. One guest page: the
    // smallest unit a mapping can begin on, so no backed run is skipped.
    private const ulong HoleStepBytes = 4096;

    // What a transfer is, for the GPU profiler: the shape the tiler actually walks.
    private static string ProfileLabel(string direction, in ImageDescription description) =>
        $"{direction} format={description.PixelFormat} type={description.Type} " +
        $"extent={description.Extent.Width}x{description.Extent.Height}x{description.Extent.Depth} " +
        $"levels={description.Resources.Levels} layers={description.TransferLayers} " +
        $"tile={description.TileMode} samples={description.Samples} addr=0x{description.Data.Address:X} " +
        $"bytes=0x{description.Data.Size:X}";

    // Linear images the GPU wrote since the last end-of-pipe write. Linear is the layout a
    // guest CPU reads in place - a readback staging surface - so these are the GPU writes
    // the guest can read without asking the GPU for them.
    private readonly HashSet<MetalCachedImage> _unpublishedLinearWrites = new();

    private void NoteLinearGpuWrite(MetalCachedImage image)
    {
        if (image.Description.TileMode == GuestTileMode.Linear)
        {
            _unpublishedLinearWrites.Add(image);
        }
    }

    /// <summary>
    /// Writes back every linear image the GPU wrote since the last call. An end-of-pipe
    /// write tells the guest that the work before it is done, and a CPU that then reads a
    /// linear surface that work wrote reads guest memory, which a cached texture reaches
    /// only through a writeback. SILENT HILL: The Short Message reads its exposure this
    /// way; without it the pre-exposure stays 1 and the title backdrop renders black.
    /// </summary>
    public void PublishLinearGpuWrites()
    {
        using var held = _lock.Hold();
        if (_unpublishedLinearWrites.Count == 0)
        {
            return;
        }

        foreach (var image in _unpublishedLinearWrites)
        {
            WriteBackToGuest(image, MetalWritebackCause.HostRead);
        }

        _unpublishedLinearWrites.Clear();
    }

    // Upstream 4c7d4b550 "[GPU] Keep small linear image readbacks current" (SmallLinearReadbackBytes): a linear image of
    // at most 256 bytes is a word or a small block the guest CPU polls (a counter, a constants block a shader filled),
    // and it may poll it with no end-of-pipe label in between, so it is published at the end of every guest
    // submission too, as upstream reads such an image back on every collection pass after the submission.
    internal const ulong SmallLinearPublishBytes = 256;

    private readonly List<MetalCachedImage> _smallLinearPublishScratch = [];

    /// <summary>
    /// Writes back the small linear images (<see cref="SmallLinearPublishBytes"/> or less) the GPU wrote since the last
    /// publication; the command stream runs it after every completed guest submission. Larger linear images keep
    /// waiting for an end-of-pipe write (<see cref="PublishLinearGpuWrites"/>) or a host read.
    /// </summary>
    public int PublishSmallLinearGpuWrites()
    {
        using var held = _lock.Hold();
        if (_unpublishedLinearWrites.Count == 0)
        {
            return 0;
        }

        var small = _smallLinearPublishScratch;
        foreach (var image in _unpublishedLinearWrites)
        {
            if (image.Description.Data.Size <= SmallLinearPublishBytes)
            {
                small.Add(image);
            }
        }

        foreach (var image in small)
        {
            _unpublishedLinearWrites.Remove(image);
            WriteBackToGuest(image, MetalWritebackCause.HostRead);
        }

        var published = small.Count;
        small.Clear();
        return published;
    }

    /// <summary>Writes every GPU-modified image back, then lets the CPU read guest memory.</summary>
    public void FlushAllGpuWrites()
    {
        using var held = _lock.Hold();
        var pending = new List<MetalCachedImage>();
        _slots.ForEach((_, image) =>
        {
            if (image.IsGpuModified)
            {
                pending.Add(image);
            }
        });
        foreach (var image in pending)
        {
            WriteBackToGuest(image, MetalWritebackCause.DrainAll);
        }
    }

    private readonly long[] _uploadCauses = new long[5];
    private readonly long[] _writebackCauses = new long[7];
    private long _stagedWritebackRuns;
    private long _shortWritebacks;
    private long _unrecordedWritebacks;
    private long _refusedUploads;
    private readonly long[] _releaseCauses = new long[11];

    private static readonly string[] _releaseCauseNames =
        ["format", "resources", "viewtype", "same_address", "subset", "overlap", "budget", "unmapped", "linear_promoted", "retired", "stale"];

    /// <summary>The release reasons since the last read, as "name=count" pairs.</summary>
    public void AppendReleaseCauses(System.Text.StringBuilder target)
    {
        for (var index = 0; index < _releaseCauses.Length; index++)
        {
            var count = Interlocked.Exchange(ref _releaseCauses[index], 0);
            if (count != 0)
            {
                target.Append(" drop_").Append(_releaseCauseNames[index]).Append('=').Append(count);
            }
        }
    }

    // Names the two descriptions behind a release, once per shape pair. A cache that
    // recreates a surface every frame does it for one reason with one pair of shapes.
    private void ReportRelease(
        MetalImageReleaseCause cause,
        in ImageDescription cached,
        in ImageDescription requested,
        in ImageViewDescription view)
    {
        MetalV2Diagnostics.WarnOnce(
            $"image-drop:{cause}:{cached.PixelFormat}:{requested.PixelFormat}:{cached.Extent.Width}x{cached.Extent.Height}" +
            $":{requested.Extent.Width}x{requested.Extent.Height}:{cached.Resources.Levels}:{requested.Resources.Levels}",
            $"A cached image is dropped and recreated: cause={cause} " +
            $"cached=0x{cached.Data.Address:X16}+0x{cached.Data.Size:X} {cached.Extent.Width}x{cached.Extent.Height}x{cached.Extent.Depth} " +
            $"{cached.PixelFormat} type={cached.Type} tile={cached.TileMode} " +
            $"levels={cached.Resources.Levels} layers={cached.Resources.Layers} samples={cached.Samples} " +
            $"requested=0x{requested.Data.Address:X16}+0x{requested.Data.Size:X} " +
            $"{requested.Extent.Width}x{requested.Extent.Height}x{requested.Extent.Depth} " +
            $"{requested.PixelFormat} type={requested.Type} tile={requested.TileMode} " +
            $"levels={requested.Resources.Levels} layers={requested.Resources.Layers} samples={requested.Samples} " +
            $"view_type={view.Type} view_format={view.Format} view_levels={view.BaseLevel}+{view.LevelCount} " +
            $"view_layers={view.BaseLayer}+{view.LayerCount}.");
    }

    /// <summary>
    /// Where the uploads and the writebacks since the last read came from. A static
    /// menu that uploads and writes back every frame is churning, and only the cause
    /// says which side of the host is asking for it.
    /// </summary>
    public (long Created, long CpuWrite, long GpuWrite, long Invalidated, long Alias,
        long Binding, long Storage, long HostRead, long GuestCopy, long Overlap, long Release, long Drain)
        TakeTransferCauses()
    {
        var uploads = (
            Interlocked.Exchange(ref _uploadCauses[0], 0),
            Interlocked.Exchange(ref _uploadCauses[1], 0),
            Interlocked.Exchange(ref _uploadCauses[2], 0),
            Interlocked.Exchange(ref _uploadCauses[3], 0),
            Interlocked.Exchange(ref _uploadCauses[4], 0));
        return (uploads.Item1, uploads.Item2, uploads.Item3, uploads.Item4, uploads.Item5,
            Interlocked.Exchange(ref _writebackCauses[0], 0),
            Interlocked.Exchange(ref _writebackCauses[1], 0),
            Interlocked.Exchange(ref _writebackCauses[2], 0),
            Interlocked.Exchange(ref _writebackCauses[3], 0),
            Interlocked.Exchange(ref _writebackCauses[4], 0),
            Interlocked.Exchange(ref _writebackCauses[5], 0),
            Interlocked.Exchange(ref _writebackCauses[6], 0));
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        ReleaseAllFencedWritebacks();
        // Teardown follows a full GPU wait, so nothing is still naming these.
        foreach (var (_, retiring) in _retiring)
        {
            retiring.Dispose();
        }

        _retiring.Clear();
        _slots.ForEach(static (_, image) => image.Dispose());
    }

    /// <summary>True once the cache has released its images.</summary>
    internal bool IsDisposed => _disposed;

    /// <summary>
    /// Flushes GPU-owned contents and drops every image. The flush's write-backs are recorded,
    /// and some of them committed, without anyone waiting for the GPU: <paramref name="gpuFinished"/>
    /// is asked once after them and has to commit and wait for what they left. When it says the
    /// GPU has not finished the images are left alive (the GPU may still use them) and this
    /// returns false.
    /// </summary>
    public bool Shutdown(Func<bool>? gpuFinished = null)
    {
        try
        {
            FlushAllGpuWrites();
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"[METAL-V2][WARN] The image cache could not drain on shutdown: {exception.Message}");
        }

        using (var held = _lock.Hold())
        {
            var registered = new List<ResourceSlotIdentifier>();
            _slots.ForEach((imageIdentifier, image) =>
            {
                if (image.Registered)
                {
                    registered.Add(imageIdentifier);
                }
            });
            foreach (var imageIdentifier in registered)
            {
                RemoveFromIndex(imageIdentifier);
            }
        }

        if (gpuFinished is not null && !gpuFinished())
        {
            return false;
        }

        Dispose();
        return true;
    }
}
