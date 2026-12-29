// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Buffers;

namespace SharpEmu.Libs.Gpu.Images;

// PendingDcc holds a metadata fill seen before its color target was bound; it stays invisible
// to the metadata queries until the target classifies the address.
public enum SurfaceMetadataKind : byte
{
    PendingDcc,
    CMask,
    FMask,
    HTile,
    Dcc,
}

public sealed class SurfaceMetadata
{
    public SurfaceMetadataKind Kind;
    private uint _clearMask;
    private bool _upperSlicesClear;
    // HTile: the slices (below 32) the host rendered to since the guest last wrote the words; the depth image holds what the DB
    // would have put in them (GuestImageCache.PublishStaleHtiles). Any guest rewrite of the words ends the staleness.
    private uint _staleMask;
    private readonly HashSet<uint> _upperSliceExceptions = new();
    // Public: the image cache that writes it lives in the backend assembly (src/graphics/SharpEmu.Gpu.Vulkan).
    public uint SliceCount = 32;

    public uint ClearMask
    {
        get => _clearMask;
        set
        {
            _clearMask = value;
            _staleMask = 0;
            StencilClearMask = 0;
            FilledMask = 0;
            StoredMask = 0;
            _upperSlicesClear = value == uint.MaxValue;
            _upperSliceExceptions.Clear();
        }
    }

    public bool IsSliceClear(uint slice) => slice < 32
        ? (_clearMask & (1u << (int)slice)) != 0
        : _upperSlicesClear != _upperSliceExceptions.Contains(slice);

    public void SetSliceClear(uint slice, bool clear)
    {
        if (slice < 32)
        {
            if (clear) _staleMask &= ~(1u << (int)slice);
            if (clear) _clearMask |= 1u << (int)slice;
            else _clearMask &= ~(1u << (int)slice);
            if (clear) StoredMask &= ~(1u << (int)slice);
            else FilledMask &= ~(1u << (int)slice);
        }
        else if (clear == _upperSlicesClear)
        {
            _upperSliceExceptions.Remove(slice);
        }
        else
        {
            _upperSliceExceptions.Add(slice);
        }
    }

    // Public, as SliceCount: the Metal image cache (src/graphics/SharpEmu.Gpu.Metal, MetalImageCache.Htile.cs) keeps them too.
    public uint StaleMask => _staleMask;

    public void MarkSliceStale(uint slice)
    {
        if (slice < 32) _staleMask |= 1u << (int)slice;
    }

    public void ClearStale(uint mask) => _staleMask &= ~mask;

    // HTile: the slices (below 32) whose words the last fill left with a stencil field (bits 9:8) of 0. Where the HTile holds
    // stencil, the plane reads as the stencil clear value until a bind that uses stencil loads it. Apart from the depth half: a
    // bind that leaves stencil alone loads the depth clear only.
    public uint StencilClearMask;

    // HTile: the slices (below 32) whose pending depth clear is one the guest wrote, a fill of the words with a known clear
    // code. A slice that is only cleared because its surface registered fresh is not among them: the next bind loads it, but
    // nothing says the words read as cleared, so a sample leaves it.
    public uint FilledMask;

    // HTile: the slices (below 32) a dispatch stored data into, where it left others alone (ClearMask 0 says it of a whole
    // surface). A clear of the slice ends it.
    public uint StoredMask;

    // HTile: the bytes one slice's words take, the slices the words have from here to the end of the depth image that was bound
    // last (SliceCount and Size end at the last slice of that bind), that image and its layer slice 0 of the words belongs to.
    public ulong SliceSize;
    public uint ImageSlices;
    public ResourceSlotIdentifier Image;
    public uint ImageLayer;

    // HTile: the newest GPU write of any image when the slices of FilledMask were filled. A slice whose layer was written since
    // no longer reads as cleared.
    public long FilledSequence;

    public uint FillValue = 0xffffffff;
    public ulong FillSize;
    public ulong Size;
    public ulong RangeSize;
    public bool NativeColorClear;
    public bool Invalidated;
    // HTile: the depth clear value (DB_DEPTH_CLEAR) of the surface's last depth-target bind.
    public float DepthClearValue;
    public bool HasDepthClearValue;
    // HTile: the surface of the last depth-target bind has a stencil plane.
    public bool HasStencil;

    internal bool MaskedDepthClear;

    // HTile: what generating the words of the stale slices needs, as of the last bind that rendered to them.
    public ResourceSlotIdentifier StaleImage;
    // The StaleImage layer that holds slice 0 of these words: non-zero when the surface starts partway into a larger
    // cached array, whose layers the words' slices then follow from there.
    public uint StaleImageLayer;
    public ulong StaleSliceSize;
    public ulong StaleRangeSize;
    public float StaleDepthClear;
    public byte StaleStencilClear;
}
