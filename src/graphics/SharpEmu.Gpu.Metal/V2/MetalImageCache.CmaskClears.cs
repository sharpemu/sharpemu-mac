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
// A mask is written in GPU order and only there: recorded work still reads what it held before (the decal pass reads the
// masks the next clear zeroes), so no host shortcut writes one (OverlapsCmask). A fill recorded over a mask keeps its value
// (NoteFillRecorded), so a lookup need not wait for it to land. A mask some other work is writing is unknown until that
// lands: the first lookup of a mask waits for it, since fills made before the mask was known went unrecorded, and a later
// one reads it when it has landed and drops the clear when the layer was drawn to meanwhile.
internal sealed partial class MetalImageCache
{
    private const uint CmaskAllDrawn = 0xFFFFFFFF;

    private bool? _cmaskClearsOverride;

    /// <summary>Off, a colour target's mask is neither read nor written. A test sets it for one cache.</summary>
    internal bool CmaskClears
    {
        get => _cmaskClearsOverride ?? LiveSwitches.CmaskClears.Value != 0;
        set => _cmaskClearsOverride = value;
    }

    private long _cmaskClears;
    private long _cmaskClearsDropped;
    private long _cmaskUnsettled;
    private long _cmaskWaits;

    /// <summary>Layers of colour targets cleared because their CMASK was zero.</summary>
    public long TakeCmaskClears() => Interlocked.Exchange(ref _cmaskClears, 0);

    /// <summary>Clears found after the target was already drawn to, their mask then consumed without one.</summary>
    public long TakeCmaskClearsDropped() => Interlocked.Exchange(ref _cmaskClearsDropped, 0);

    /// <summary>Lookups of a layer whose mask unknown recorded work was still writing.</summary>
    public long TakeCmaskUnsettled() => Interlocked.Exchange(ref _cmaskUnsettled, 0);

    /// <summary>GPU waits for work that wrote a mask before any target had named it.</summary>
    public long TakeCmaskWaits() => Interlocked.Exchange(ref _cmaskWaits, 0);

    // The masks targets have named, by address, with their size. They outlive their images: a stale one only keeps later
    // fills of those bytes in GPU order. Caller holds the lock, except for the count.
    private readonly Dictionary<ulong, ulong> _cmaskRanges = new();
    private int _cmaskRangeCount;

    /// <summary>Whether the range reaches a mask some target has named.</summary>
    public bool OverlapsCmask(ulong address, ulong size)
    {
        if (Volatile.Read(ref _cmaskRangeCount) == 0)
        {
            return false;
        }

        using var held = _lock.Hold();
        return OverlapsCmaskLocked(address, size);
    }

    private bool OverlapsCmaskLocked(ulong address, ulong size)
    {
        foreach (var (start, length) in _cmaskRanges)
        {
            if (address < start + length && start < address + size)
            {
                return true;
            }
        }

        return false;
    }

    // Whether the range is a mask, or part of one: its bytes are tiles, whatever image lies over them.
    private bool IsCmaskLocked(ulong address, ulong size)
    {
        foreach (var (start, length) in _cmaskRanges)
        {
            if (address >= start && address + size <= start + length)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// A fill of guest memory was recorded as GPU work. What it leaves in a mask is known from here on; elsewhere it is a
    /// store like any other.
    /// </summary>
    public void NoteFillRecorded(ulong address, ulong size, uint value)
    {
        var code = (byte)value;
        if (Volatile.Read(ref _cmaskRangeCount) == 0 || value != code * 0x01010101u)
        {
            return;
        }

        using var held = _lock.Hold();
        foreach (var (start, length) in _cmaskRanges)
        {
            var first = Math.Max(address, start);
            var end = Math.Min(address + size, start + length);
            if (first < end)
            {
                CutRecordedDccFillsLocked(first, end - first);
                SetRecordedDccFillLocked(first, new RecordedDccFill { Size = end - first, Code = code });
                Epochs.NoteDccChanged();
            }
        }
    }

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
        if (!CmaskClears)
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
        // Each layer's own write order, before this lookup clears anything: its own clears are not draws.
        const int StackLayers = 64;
        Span<long> writes = count <= StackLayers ? stackalloc long[StackLayers] : new long[count];
        writes = writes[..(int)count];
        bool mayWait;
        using (var held = _lock.Hold())
        {
            if (_slots.TryGet(imageIdentifier) is not { } image)
            {
                return;
            }

            for (var slice = 0u; slice < count; slice++)
            {
                writes[(int)slice] = image.LayerWriteSequence(imageFirst + slice);
            }

            // From here on the bytes are known to be a mask.
            _surfaceMetadata.Remove(cmask.Range.Address);
            _adoptedDccMetadata[cmask.Range.Address] = Math.Max(
                cmask.Range.Size, _adoptedDccMetadata.TryGetValue(cmask.Range.Address, out var adopted) ? adopted : 0);
            var known = _cmaskRanges.TryGetValue(cmask.Range.Address, out var knownSize) ? knownSize : 0;
            mayWait = known < cmask.Range.Size;
            _cmaskRanges[cmask.Range.Address] = Math.Max(cmask.Range.Size, known);
            Volatile.Write(ref _cmaskRangeCount, _cmaskRanges.Count);
        }

        var run = default(DccClearRun);
        for (var slice = 0u; slice < count; slice++)
        {
            var address = cmask.Range.Address + sliceSize * (first + slice);
            var written = writes[(int)slice];
            if (!HoldsCmaskClear(imageIdentifier, address, sliceSize, written, ref mayWait))
            {
                continue;
            }

            if (!ConsumeCmask(imageIdentifier, address, sliceSize, written))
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

    // Whether every tile of one layer's mask is cleared. mayWait allows one wait for the GPU, and takes it.
    private bool HoldsCmaskClear(
        ResourceSlotIdentifier imageIdentifier, ulong address, ulong size, long layerWrites, ref bool mayWait)
    {
        if (_owner.HasPendingGpuWrite(address, size))
        {
            using (var held = _lock.Hold())
            {
                if (TryFindRecordedDccFillLocked(address, size, out var recorded))
                {
                    return recorded == 0;
                }
            }

            // Recorded work whose stores are not a known fill writes the mask.
            if (!mayWait || !WaitForCmask(address, size, ref mayWait))
            {
                // It is read once that has landed, and the clear it then holds is due only if nothing was drawn to the
                // layer meanwhile (ConsumeCmask).
                Interlocked.Increment(ref _cmaskUnsettled);
                using var held = _lock.Hold();
                if (_deferredDccSlices.TryAdd((imageIdentifier, address), layerWrites))
                {
                    Epochs.NoteDccChanged();
                    MetalV2Diagnostics.WarnOnce(
                        $"cmask-unsettled-{address:X}",
                        $"a target binds while unrecognised GPU work writes its CMASK; its fast clear waits for it: " +
                        $"address=0x{address:X16} size=0x{size:X}.");
                }

                return false;
            }
        }

        using (var held = _lock.Hold())
        {
            // Bytes that have landed speak for themselves.
            CutRecordedDccFillsLocked(address, size);
        }

        Span<byte> chunk = stackalloc byte[1024];
        // A mask in use fails on its first byte.
        var readable = _backing.TryReadBacking(address, chunk[..1]);
        var begins = readable && chunk[0] == 0;
        var cleared = begins;
        for (var offset = 0UL; cleared && offset < size; offset += (ulong)chunk.Length)
        {
            var part = chunk[..(int)Math.Min(size - offset, (ulong)chunk.Length)];
            readable = _backing.TryReadBacking(address + offset, part);
            cleared = readable && !part.ContainsAnyExcept((byte)0);
        }

        if (cleared && HasGpuModifiedImageBytes(address, size))
        {
            MetalV2Diagnostics.WarnOnce(
                $"cmask-image-{address:X}",
                $"a target's CMASK lies under an image the GPU wrote, whose bytes are not in guest memory; the fast clear those " +
                $"bytes hold is ignored: address=0x{address:X16} size=0x{size:X}.");
            return false;
        }

        if (!cleared)
        {
            ForgetDeferredDccSlice(imageIdentifier, address);
            if (!readable || begins)
            {
                MetalV2Diagnostics.WarnOnce(
                    $"cmask-partial-{address:X}",
                    $"a target's CMASK {(readable ? "holds cleared tiles beside drawn ones" : "cannot be read")}; the cleared ones " +
                    $"keep their pixels: address=0x{address:X16} size=0x{size:X}.");
            }
        }

        return cleared;
    }

    private bool WaitForCmask(ulong address, ulong size, ref bool mayWait)
    {
        mayWait = false;
        Interlocked.Increment(ref _cmaskWaits);
        return _owner.WaitForGpu() && !_owner.HasPendingGpuWrite(address, size);
    }

    // Marks every tile of a layer drawn. False when the clear came due before something that was drawn since.
    private bool ConsumeCmask(ResourceSlotIdentifier imageIdentifier, ulong address, ulong size, long layerWrites)
    {
        bool due;
        using (var held = _lock.Hold())
        {
            var deferred = _deferredDccSlices.Remove((imageIdentifier, address), out var deferredAt);
            due = !deferred || layerWrites <= deferredAt;
            _dccKeyFills.Forget(address, size);
            ReArmMaterializedDccLocked(address, size);
            // What a fill left in the layers around this one stays known.
            CutRecordedDccFillsLocked(address, size);
        }

        _owner.FillGuestRange(address, size, CmaskAllDrawn);
        return due;
    }
}
