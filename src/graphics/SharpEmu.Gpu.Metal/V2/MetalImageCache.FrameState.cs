// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.FrameState;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Gpu.Metal.V2;

// The cache's part of a saved frame state (IFrameStateBackend, docs/macos/frame-replay.md). The images themselves go through guest
// memory. What memory does not say is which of the clears its metadata still spells out were taken already: a fresh cache would take
// them a second time and wipe what was drawn since.
internal sealed partial class MetalImageCache
{
    internal static readonly string[] SavedFields =
    [
        nameof(_surfaceMetadata), nameof(_maskedHtileDepthClears), nameof(_unregisteredHtileStores), nameof(_unregisteredHtileStoreCount),
        nameof(_adoptedDccMetadata), nameof(_fullUsageImages),
    ];

    private static readonly byte[] DccClearCodes = [0x00, 0x10, 0x20, 0x40, 0x80, 0xC0];

    // Whether claims without an image were loaded (TryClaimMaterializedDccLocked).
    private bool _loadedDccClaims;

    /// <summary>After <see cref="FlushAllGpuWrites"/> landed: saves the metadata state, and names every image memory does not hold.</summary>
    internal IReadOnlyList<string> SaveFrameState(BinaryWriter writer)
    {
        using var held = _lock.Hold();
        var lost = new List<string>();
        // Slices whose keys a lookup would not clear from, by address: taken, or older than what was drawn since (DecideDccClear).
        var claims = new Dictionary<(ulong Address, byte Code), ulong>();
        void ClaimAll(ulong address, ulong size)
        {
            foreach (var code in DccClearCodes)
            {
                claims[(address, code)] = size;
            }
        }

        var sliceSizes = new Dictionary<ulong, ulong>();
        _slots.ForEach((identifier, image) =>
        {
            ref readonly var description = ref image.Description;
            if (image.IsGpuModified)
            {
                lost.Add($"image 0x{description.Data.Address:X}+0x{description.Data.Size:X} {description.Extent.Width}x{description.Extent.Height} " +
                    $"{description.PixelFormat} samples={description.Samples} tile={description.TileMode}: only its texture holds it");
            }

            var layers = description.TransferLayers;
            if (description.Metadata.Kind != MetadataKind.Dcc || layers == 0 || !ImageDescription.IsValidRange(description.Metadata.Range))
            {
                return;
            }

            var size = description.Metadata.Range.Size / layers;
            for (var layer = 0u; layer < layers && size != 0; layer++)
            {
                var address = description.Metadata.Range.Address + (size * layer);
                sliceSizes[address] = size;
                var keys = _dccKeyFills.Count == 0 ? -1 : _dccKeyFills.Newest(address, size);
                if ((keys >= 0 && image.LayerWriteSequence(layer) > keys) ||
                    (_deferredDccSlices.TryGetValue((identifier, address), out var deferral) && image.LayerWriteSequence(layer) > deferral.WriteSequence))
                {
                    ClaimAll(address, size);
                }
            }
        });

        foreach (var (_, address, code) in _materializedDccSlices)
        {
            claims[(address, code)] = sliceSizes.TryGetValue(address, out var size) ? size : 0x1000;
        }

        foreach (var (address, metadata) in _staleHtiles)
        {
            if (metadata.StaleMask != 0)
            {
                lost.Add($"HTILE 0x{address:X}: slices 0x{metadata.StaleMask:X} could not be written from their depth image");
            }
        }

        var graph = new PlainGraph();
        graph.WriteNamed(writer, this, SavedFields);
        writer.Write(claims.Count);
        foreach (var ((address, code), size) in claims)
        {
            writer.Write(address);
            writer.Write(code);
            writer.Write(size);
        }

        writer.Write(_cmaskRanges.Count);
        foreach (var (address, range) in _cmaskRanges)
        {
            writer.Write(address);
            writer.Write(range.Size);
        }

        return lost;
    }

    /// <summary>Takes a saved metadata state over, when guest memory holds the bytes that belong to it.</summary>
    internal IReadOnlyList<string> LoadFrameState(BinaryReader reader)
    {
        using var held = _lock.Hold();
        var graph = new PlainGraph()
            // They did not note whether such a store was a fill of one clear word: false, as they took it.
            .AllowShorter<UnregisteredHtileStore>(16)
            // Older builds left out the stencil half of such a clear: none is known of.
            .AllowFormer<Dictionary<ulong, (ulong Size, float Depth)>, Dictionary<ulong, (ulong Size, float Depth, bool Stencil)>>(
                static was => was.ToDictionary(static entry => entry.Key, static entry => (entry.Value.Size, entry.Value.Depth, false)));
        // Read into fields of their own first: a recording that does not fit throws before anything changed hands.
        graph.ReadNamed(reader, this, SavedFields);
        _staleHtiles.Clear();
        RebuildStaleHtileSpansLocked();
        ReArmMaterializedDccLocked(0, ulong.MaxValue);
        for (var count = reader.ReadInt32(); count > 0; count--)
        {
            var address = reader.ReadUInt64();
            var code = reader.ReadByte();
            var size = reader.ReadUInt64();
            _loadedDccClaims = true;
            if (_materializedDccSlices.Add((ResourceSlotIdentifier.Invalid, address, code)))
            {
                IndexDccClaim(address);
                WatchMetadataLocked(address, size);
            }
        }

        for (var count = reader.ReadInt32(); count > 0; count--)
        {
            NameCmaskLocked(new GuestSpan(reader.ReadUInt64(), reader.ReadUInt64()));
        }

        Epochs.NoteDccChanged();
        return graph.Notes;
    }
}
