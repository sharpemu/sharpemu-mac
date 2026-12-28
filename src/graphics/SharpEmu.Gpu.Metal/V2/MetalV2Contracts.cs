// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// A guest byte range as seen by the GPU: an MTLBuffer (a no-copy guest window or an
// upload ring slice) and the byte offset of the range's first byte inside it.
internal readonly record struct MetalGuestRange(nint Buffer, ulong Offset, ulong Size, ulong GpuAddress)
{
    public bool IsValid => Buffer != 0;
}

// The command buffer currently being recorded and the completion serials of the queue.
// Resources a transfer allocates for this command buffer may be reused once
// CompletedSerial >= SubmissionSerial. Callers end any open encoder before passing it,
// except one they leave to be shared (TryShareComputeEncoder).
internal interface IMetalSubmissionContext
{
    nint Device { get; }

    MetalCommandBuffer CommandBuffer { get; }

    // The serial the shared event reaches when CommandBuffer completes.
    ulong SubmissionSerial { get; }

    // The last serial the shared event has reached.
    ulong CompletedSerial { get; }

    // Profiling only: everything encoded into CommandBuffer up to here belongs to this
    // label. The host closes and times the command buffer under
    // SHARPEMU_METAL_V2_PROFILE_SHADERS=1 and does nothing otherwise, which is why this
    // may be called from any encode path without a cost.
    void ProfileEncoded(string label)
    {
        _ = label;
    }

    // Whether ProfileEncoded reads its label. A caller formats the label only when it does:
    // transfers run tens of thousands of times a second, and the strings were garbage.
    bool WantsEncodedLabels => false;

    // The compute encoder a transfer made of compute dispatches alone may record them into
    // instead of opening one of its own, or zero. The host leaves its open compute encoder
    // to an image upload or writeback (SHARPEMU_METAL_V2_TRANSFER_IN_ENCODER) and hands it
    // over only when nothing that lands at that encoder's end - a deferred command-processor
    // write, a staged store - touches guest bytes [guestAddress, guestAddress + size); the
    // dispatches are fenced from the encoder's own by memory barriers. The caller records
    // its dispatches and then calls EndSharedCompute, never endEncoding.
    MetalEncoder TryShareComputeEncoder(ulong guestAddress, ulong size)
    {
        _ = guestAddress;
        _ = size;
        return default;
    }

    // The transfer has recorded its dispatches into the shared compute encoder.
    void EndSharedCompute()
    {
    }

    // Ends the encoder this transfer was allowed to share, as a transfer: called before the
    // transfer opens an encoder of its own, since a command buffer has one open at a time.
    void ReleaseSharedEncoder()
    {
    }

    // An encoder of this command buffer starts only once the one before it has finished:
    // called right after the encoder is created, before anything is encoded into it, and
    // EncoderEnding right before it ends (MetalRenderHost.EncoderOrdering).
    void EncoderStarted(MetalEncoder encoder, bool render)
    {
        _ = encoder;
        _ = render;
    }

    void EncoderEnding(MetalEncoder encoder, bool render)
    {
        _ = encoder;
        _ = render;
    }

    // Profiling only, called only under SHARPEMU_METAL_V2_PROFILE_PASSES=1 in place of the
    // plain blitCommandEncoder / computeCommandEncoder call: opens that encoder on
    // commandBuffer through its pass descriptor with GPU timestamps at its start and end, and
    // records it under site (or under the transfer being encoded when site is null). Zero
    // tells the caller to open the plain encoder itself: a context that records no profile.
    MetalEncoder OpenProfiledEncoder(MetalCommandBuffer commandBuffer, MetalProfiledEncoder kind, string? site, bool concurrent)
    {
        _ = commandBuffer;
        _ = kind;
        _ = site;
        _ = concurrent;
        return default;
    }
}

// The encoders the pass profile times besides render passes and the shared compute encoder.
internal enum MetalProfiledEncoder
{
    Blit,
    // A compute encoder the tiler opens for a transfer of its own.
    TilerCompute,
    // A compute encoder the host opens outside the shared one (occlusion, labels, stores).
    HostCompute,
}

// Moves image contents between guest memory and Metal textures entirely on the GPU.
// Implemented by MetalImageTransfer (tiler workstream); used by MetalImageCache.
// Why an encoder was torn down to record a transfer. Every one of these ends the open
// render pass, and a pass restart costs the attachment a store and a reload, so which
// cause dominates decides what is worth avoiding.
internal enum MetalTransferCause
{
    Upload,
    Writeback,
    ColorClear,
    DepthClear,
    GuestFill,
    GuestCopy,
    ImageCopy,
    EndOfPipeLabel,
}

internal interface IMetalImageTransfer
{
    // The HTile words of one rendered depth slice into guest memory (MetalImageTransfer.Htile.cs). False: nothing recorded,
    // and the caller reports it.
    bool EncodeHtileGeneration(
        IMetalSubmissionContext context, nint depthTexture, in MetalHtileGeneration generation, MetalGuestRange destination) => false;

    // The Metal texture shape the cache must allocate for a description (format,
    // type, extent, mips, layers, usage). The transfer and the cache agree on it.
    // A firstLevel above zero shapes a texture that holds only guest levels
    // [firstLevel, levels): its level 0 is the guest's level firstLevel.
    MetalTextureShape ShapeFor(in ImageDescription description, uint firstLevel = 0);

    // The guest bytes, as offsets into description.Data, that the transfer reads for the
    // levels from firstLevel down: the smallest run every transfer of those levels lies in,
    // from the same plan an upload uses. (0, Data.Size) for firstLevel zero.
    (ulong Start, ulong End) LevelBytes(in ImageDescription description, uint firstLevel);

    // Detiles/copies every subresource in range from guest memory into the texture.
    //
    // source covers [guestBase, guestBase + pieceSize) of description.Data — the piece of
    // the image the caller could map — and range names the subresources inside it.
    // Passing (0, description.Data.Size) with the whole range is the ordinary whole-image
    // transfer; a caller that cannot map a very large image whole splits it into pieces so
    // that each one lands in a guest-memory window and the staging stays piece-sized.
    // Stencil, when present, is passed separately and is cut the same way.
    //
    // textureFirstLevel is the guest level the texture's level 0 holds (see ShapeFor):
    // range still names guest levels, which must all be at or past it, and each lands
    // in texture level (guest level - textureFirstLevel). False when the transfer refused
    // the piece and encoded nothing (a multisampled image, a source shorter than the piece):
    // the texture still holds whatever it held, not the guest's bytes.
    bool EncodeGuestToTexture(IMetalSubmissionContext context, in ImageDescription description,
        SubresourceRange range, MetalGuestRange source, MetalGuestRange stencilSource, nint texture,
        ulong guestBase, ulong pieceSize, uint textureFirstLevel = 0);

    // Retiles/copies every subresource in range from the texture back into guest memory,
    // with the same piece contract as the upload, textureFirstLevel included: a texture
    // held from a later level writes only the guest levels it holds, at their full-chain
    // offsets, and leaves every other byte of the destination as it was. False when the
    // transfer refused the piece and encoded nothing (a multisampled image, a destination
    // shorter than the piece): the texture alone still holds those bytes.
    bool EncodeTextureToGuest(IMetalSubmissionContext context, in ImageDescription description,
        SubresourceRange range, nint texture, MetalGuestRange destination, MetalGuestRange stencilDestination,
        ulong guestBase, ulong pieceSize, uint textureFirstLevel = 0);

    // Scratch for this command buffer in a hazard-tracked staging buffer: Metal orders the
    // passes that read and write it, where the guest ring and windows are untracked.
    MetalGuestRange AcquireTrackedScratch(IMetalSubmissionContext context, ulong size);

    // Copies each range's bytes into the range beside it, in order, in one blit pass: how a
    // writeback no window holds whole is gathered into scratch and scattered back out.
    void EncodeBufferCopies(IMetalSubmissionContext context, ReadOnlySpan<(MetalGuestRange From, MetalGuestRange To)> copies);

    // Hands one cached surface's contents to another over the same guest bytes, on the
    // device. False when the pair is not one the transfer can carry, and the caller
    // publishes through guest memory instead.
    bool TryEncodeTextureToTexture(IMetalSubmissionContext context,
        in ImageDescription sourceDescription, nint sourceTexture,
        in ImageDescription targetDescription, nint targetTexture);

    // Whether target layers [targetFirstLayer, + layers) lie on exactly the guest bytes, and texels, of source layers
    // [sourceFirstLayer, + layers) (MetalImageTransfer.LayerSubset). False keeps the round trip through guest memory.
    bool TryMatchLayerSubset(in ImageDescription source, in ImageDescription target,
        out uint sourceFirstLayer, out uint targetFirstLayer, out uint layers)
    {
        sourceFirstLayer = targetFirstLayer = layers = 0;
        return false;
    }

    // The guest bytes of whole layers of a one-level layered image (MetalImageTransfer.LayerSubset); false when its
    // layers are not equal runs that tile its bytes.
    bool TryLayerBytes(in ImageDescription description, uint baseLayer, uint count, out ulong start, out ulong end)
    {
        start = end = 0;
        return false;
    }

    // Copies whole level-0 slices between two textures of one format and extent; false with nothing encoded otherwise.
    bool TryEncodeLayerSubsetCopy(IMetalSubmissionContext context, nint sourceTexture, uint sourceFirstLayer,
        nint targetTexture, uint targetFirstLayer, uint layers, uint width, uint height) => false;

    // Copies the rectangle two single-layer textures of one format share, top left on top left, in every level both have.
    bool TryEncodeSharedRectangle(IMetalSubmissionContext context, nint sourceTexture, in MetalTextureShape source,
        nint targetTexture, in MetalTextureShape target) => false;

    // The guest bytes each level of each layer of a tiled image lies in; false for an image that has no such plan
    // (MetalImageTransfer.LevelRuns).
    bool TryGetTiledLevelRuns(in ImageDescription description, List<MetalLevelRun> runs)
    {
        runs.Clear();
        return false;
    }

    // As EncodeGuestToTexture for a tiled colour image, with every element read as the first one of its 256-byte block
    // (DCC key 0x10). False when that is not how its bytes can be read, or the transfer refused the piece; nothing encoded.
    bool TryEncodeExpandedBlocks(IMetalSubmissionContext context, in ImageDescription description, SubresourceRange range,
        MetalGuestRange source, nint texture, ulong guestBase, ulong pieceSize) => false;

    // As EncodeGuestToTexture, of guest bytes that are all zero.
    bool TryEncodeZeroLevels(IMetalSubmissionContext context, in ImageDescription description, SubresourceRange range,
        nint texture, ulong guestBase, ulong pieceSize, uint textureFirstLevel) => false;

    // Which levels and layers of a block-compressed image an image of integer words holds the blocks of
    // (MetalImageTransfer.BlockLevels). False keeps the round trip through guest memory.
    bool TryMatchBlockLevels(in ImageDescription words, in ImageDescription blocks, out MetalBlockLevels match)
    {
        match = default;
        return false;
    }

    // Where the image's texels end in its guest bytes; what follows is padding no transfer of it writes
    // (MetalImageTransfer.BlockLevels).
    ulong TexelEnd(in ImageDescription description) => description.Data.Size;

    // Copies the blocks of matched word textures into the compressed texture, whose level 0 is guest level
    // targetFirstLevel; false with nothing encoded.
    bool TryEncodeBlockLevels(IMetalSubmissionContext context, ReadOnlySpan<MetalBlockLevelCopy> copies,
        in ImageDescription blocks, nint target, uint targetFirstLevel) => false;

    bool HasDenseAliasCoverage(in ImageDescription description) => false;

    // How many of the surface's first bytes all belong to texels: a pass that writes every texel stores each of them.
    // What follows holds padding too, which it leaves alone. 0 when that is not known.
    ulong BytesWithoutPadding(in ImageDescription description) => 0;

    // Whether the surface is one row of tiles, so that its row length places no texel.
    bool IsOneBlockRow(in ImageDescription description) => false;

    bool CanDiscardAliasForOverwrite(in ImageDescription target, in ImageDescription source) => false;

    // A single texture-to-texture pass, without any intermediate buffer. A refusal
    // encodes nothing and leaves the conservative publication path available.
    bool TryEncodeFusedAlias(IMetalSubmissionContext context,
        in ImageDescription sourceDescription, nint sourceTexture,
        in ImageDescription targetDescription, nint targetTexture, out string refusal)
    {
        refusal = "unsupported-transfer";
        return false;
    }

    // Whether the depth image's texture, sampled in its own format, reads what a texture of
    // the colour description over the same guest bytes would (MetalImageTransfer). False
    // keeps the two as separate textures.
    bool SamplesAsDepthTwin(in ImageDescription depthDescription, in ImageDescription colorDescription) => false;

    // Copies an 8-bit image over a depth image's stencil bytes into that depth texture's
    // stencil plane, on the device; the depth plane is left as it is. False when the pair is
    // not one the transfer can carry.
    bool TryEncodeStencilFromColor(IMetalSubmissionContext context,
        in ImageDescription colorDescription, nint colorTexture,
        in ImageDescription depthDescription, nint depthTexture) => false;

    // The other way: a depth texture's stencil plane into the 8-bit image over its bytes.
    bool TryEncodeColorFromStencil(IMetalSubmissionContext context,
        in ImageDescription depthDescription, nint depthTexture,
        in ImageDescription colorDescription, nint colorTexture) => false;

    // A depth-stencil image's stencil plane alone, out of the texture into the guest plane; the depth plane in guest
    // memory is not touched. False encodes nothing.
    bool EncodeStencilPlaneToGuest(IMetalSubmissionContext context, in ImageDescription description, nint texture,
        MetalGuestRange stencilDestination) => false;

    // And in: the guest stencil plane alone into the texture; the depth plane the texture holds is not touched.
    bool EncodeStencilPlaneToTexture(IMetalSubmissionContext context, in ImageDescription description,
        MetalGuestRange stencilSource, nint texture) => false;

    // Copies every slice and level of one texture into another of the same shape, on the
    // device. The two may differ in usage only.
    void EncodeWholeTextureCopy(IMetalSubmissionContext context, nint sourceTexture, nint targetTexture);

    // Where a run of an image's guest bytes may end without cutting one of its transfers
    // in half: a caller that found a window covering [start, end) asks for the end it
    // should actually use, so every subresource is either wholly inside a run or wholly
    // inside another one.
    ulong AlignRunEnd(in ImageDescription description, ulong start, ulong end);

    // Where the next run may begin, for a caller that had to step over guest bytes no
    // window covers: a transfer the step landed inside carries nothing, so the run after
    // it starts past that transfer rather than in the middle of it.
    ulong AlignRunStart(in ImageDescription description, ulong offset);
}

// What MTLTextureDescriptor fields an image needs.
internal readonly record struct MetalTextureShape(
    ulong PixelFormat,      // MTLPixelFormat
    ulong TextureType,      // MTLTextureType
    uint Width,
    uint Height,
    uint Depth,
    uint MipLevels,
    uint ArrayLength,
    uint SampleCount,
    ulong Usage,            // MTLTextureUsage
    bool Lossy = false);    // MTLTextureCompressionTypeLossy (MetalImageCache.Lossy.cs)
