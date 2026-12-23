// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// Fast clears through CMASK, the tile mask of a colour target without DCC: four bits for every 8x8 tile, zero for a tile
// that holds the clear register's colour whatever its pixels are. The guest clears such a target by zeroing the mask, and
// the colour block sets the tiles it draws to.
//
// A target that binds with a mask of zeros takes the clear colour, and its mask becomes all ones: every tile holds its
// pixels (upstream GuestImageCache.NativeColorClear, ApplyNativeColorClear). Both halves are guest-visible. Unreal reads
// the masks of its three decal buffers in a compute shader and samples a buffer only where its mask says it was drawn to,
// so a mask left at zero hides every decal, and the target loads whatever its memory held before.
//
// The mask is handled like DCC keys: a fill the host does records its value, so a lookup need not wait for it to land, and
// a clear found late, after the target was drawn to over a mask whose bytes were still unknown, is dropped.
internal sealed partial class MetalImageCache
{
    private const uint CmaskAllDrawn = 0xFFFFFFFF;

    private long _cmaskClears;
    private long _cmaskClearsDropped;
    private long _cmaskUnsettled;

    /// <summary>Layers of colour targets cleared because their CMASK was zero.</summary>
    public long TakeCmaskClears() => Interlocked.Exchange(ref _cmaskClears, 0);

    /// <summary>Clears found after the target was already drawn to, their mask then consumed without one.</summary>
    public long TakeCmaskClearsDropped() => Interlocked.Exchange(ref _cmaskClearsDropped, 0);

    /// <summary>Lookups of a layer whose mask unknown recorded work was still writing.</summary>
    public long TakeCmaskUnsettled() => Interlocked.Exchange(ref _cmaskUnsettled, 0);

    // The image is looked up and described without the mask: nothing but a target's lookup reads it, and a texture's
    // request for the same surface does not name it.
    private static bool TakeCmask(ref ImageRequest request, out MetadataDescription cmask)
    {
        cmask = request.Description.Metadata;
        if (cmask.Kind != MetadataKind.Cmask)
        {
            return false;
        }

        request.Description.Metadata = default;
        return true;
    }

    // The lock is not held: the mask is read from guest memory and written through the owner.
    private void MaterializeCmaskClear(
        ResourceSlotIdentifier imageIdentifier, in ImageRequest request, in MetadataDescription cmask, uint metadataBaseLayer)
    {
        if (LiveSwitches.CmaskClears.Value == 0)
        {
            return;
        }

        ref readonly var description = ref request.Description;
        var view = request.View;
        var layers = description.TransferLayers;
        var volume = description.IsVolume && view.Type == GpuImageViewType.Type3D;
        var first = volume ? 0u : metadataBaseLayer;
        var imageFirst = volume ? 0u : view.BaseLayer;
        var count = volume ? description.Extent.Depth : view.LayerCount;
        if (!ImageDescription.IsValidRange(cmask.Range) || layers == 0 || cmask.Range.Size % layers != 0 ||
            first >= layers || count == 0 || count > layers - first)
        {
            MetalV2Diagnostics.WarnOnce(
                "cmask-slices",
                $"a target's CMASK does not cover its view; its fast clear is ignored: address=0x{cmask.Range.Address:X16} " +
                $"size=0x{cmask.Range.Size:X} layers={layers} view={first}+{count}.");
            return;
        }

        var sliceSize = cmask.Range.Size / layers;
        long writeSequence;
        using (var held = _lock.Hold())
        {
            if (_slots.TryGet(imageIdentifier) is not { } image)
            {
                return;
            }

            writeSequence = image.GpuWriteSequence;
            // From here on a guest fill of these bytes is one of metadata: it runs on the host side with its value recorded.
            _surfaceMetadata.Remove(cmask.Range.Address);
            _adoptedDccMetadata[cmask.Range.Address] = Math.Max(
                cmask.Range.Size, _adoptedDccMetadata.TryGetValue(cmask.Range.Address, out var adopted) ? adopted : 0);
        }

        var run = default(DccClearRun);
        for (var slice = 0u; slice < count; slice++)
        {
            var address = cmask.Range.Address + sliceSize * (first + slice);
            if (!HoldsCmaskClear(imageIdentifier, address, sliceSize, writeSequence))
            {
                continue;
            }

            if (!ConsumeCmask(imageIdentifier, address, sliceSize, writeSequence))
            {
                Interlocked.Increment(ref _cmaskClearsDropped);
                continue;
            }

            Interlocked.Increment(ref _cmaskClears);
            if (run.Count != 0 && !run.Extends(imageFirst + slice, in cmask.PackedColorClear))
            {
                ClearDccRun(imageIdentifier, in view, request.ColorMetadataFormat, in run);
                run = default;
            }

            if (run.Count == 0)
            {
                run = new DccClearRun(imageFirst + slice, 0, cmask.PackedColorClear);
            }

            run.Count++;
        }

        if (run.Count != 0)
        {
            ClearDccRun(imageIdentifier, in view, request.ColorMetadataFormat, in run);
        }
    }

    // Whether every tile of one layer's mask is cleared.
    private bool HoldsCmaskClear(ResourceSlotIdentifier imageIdentifier, ulong address, ulong size, long writeSequence)
    {
        if (_owner.HasPendingGpuWrite(address, size))
        {
            using var held = _lock.Hold();
            if (TryFindRecordedDccFillLocked(address, size, out var recorded))
            {
                return recorded == 0;
            }

            // Recorded work whose stores are not a known fill writes the mask. It is read once that has landed, and the
            // clear it then holds is due only if nothing was drawn meanwhile (ConsumeCmask).
            Interlocked.Increment(ref _cmaskUnsettled);
            if (_deferredDccSlices.TryAdd((imageIdentifier, address), writeSequence))
            {
                Epochs.NoteDccChanged();
                MetalV2Diagnostics.WarnOnce(
                    $"cmask-unsettled-{address:X}",
                    $"a target binds while unrecognised GPU work writes its CMASK; its fast clear waits for it: " +
                    $"address=0x{address:X16} size=0x{size:X}.");
            }

            return false;
        }

        using (var held = _lock.Hold())
        {
            // Bytes that have landed speak for themselves.
            ForgetRecordedDccFillsLocked(address, size);
        }

        Span<byte> chunk = stackalloc byte[1024];
        // A mask in use fails on its first byte.
        var cleared = _backing.TryReadBacking(address, chunk[..1]) && chunk[0] == 0;
        for (var offset = 0UL; cleared && offset < size; offset += (ulong)chunk.Length)
        {
            var part = chunk[..(int)Math.Min(size - offset, (ulong)chunk.Length)];
            cleared = _backing.TryReadBacking(address + offset, part) && !part.ContainsAnyExcept((byte)0);
        }

        if (!cleared)
        {
            ForgetDeferredDccSlice(imageIdentifier, address);
        }

        return cleared;
    }

    // Marks every tile of a layer drawn. False when the clear came due before something that was drawn since.
    private bool ConsumeCmask(ResourceSlotIdentifier imageIdentifier, ulong address, ulong size, long writeSequence)
    {
        bool due;
        using (var held = _lock.Hold())
        {
            var deferred = _deferredDccSlices.Remove((imageIdentifier, address), out var deferredAt);
            due = !deferred || writeSequence <= deferredAt;
            _dccKeyFills.Forget(address, size);
            ReArmMaterializedDccLocked(address, size);
            // Recorded, although it is no clear: a lookup that meets the fill in flight knows the mask is consumed.
            RecordDccFillLocked(address, size, unchecked((byte)CmaskAllDrawn), record: true);
        }

        _owner.FillGuestRange(address, size, CmaskAllDrawn);
        return due;
    }
}
