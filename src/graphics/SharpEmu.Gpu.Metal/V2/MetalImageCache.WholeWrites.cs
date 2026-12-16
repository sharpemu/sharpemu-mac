// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

// Two notes the shared engine gives about a compute fill or bounded word copy it left to run as a dispatch (upstream
// #1210/#1240, IRenderHost.NoteWholeWrite and NoteGpuWordCopy; Vulkan: GuestImageCache.TakeImagesInsideWholeWrite and
// NoteMetadataBytesWritten).
//
// A whole write is proven to store every byte of its range, so the GPU contents of an image entirely inside the range are
// older than what the dispatch leaves there: the image stops being GPU-modified (its writeback, which the dispatch's
// storage binding would otherwise encode first, would only be overwritten) and reloads the dispatch's bytes at its next
// use. Images the range covers in part keep the binding's rule: published before the write, reloaded after it. Depth and
// stencil-carrying images are left to that rule as well (their HTile and stencil planes are not in the range's terms).
//
// A GPU word copy over HTile words makes them the guest's: a masked HTILE depth clear recorded over them no longer
// stands for them (Vulkan forgets it in NoteMetadataBytesWritten). DCC keys a GPU write lands on are re-armed by the
// storage binding's InvalidateMemoryFromGpu, as for any shader store.
internal sealed partial class MetalImageCache
{
    private long _wholeWriteTakes;

    /// <summary>Test hook: images a whole write took (stopped being GPU-modified and reload).</summary>
    internal long WholeWriteTakes => Interlocked.Read(ref _wholeWriteTakes);

    public void TakeImagesInsideWholeWrite(ulong address, ulong size)
    {
        if (!IsValidRange(address, size) || !_pageOwners.MayHaveOwners(address, size))
        {
            return;
        }

        using var held = _lock.Hold();
        foreach (var imageIdentifier in FindImagesInRange(address, size, pageOverlap: false))
        {
            if (_slots.TryGet(imageIdentifier) is not { } image || image.Description.IsDepth || image.Description.HasStencil ||
                !IsInside(image.Description.Data.Address, image.Description.Data.Size, address, size))
            {
                continue;
            }

            image.ClearGpuModified();
            _unpublishedLinearWrites.Remove(image);
            image.MarkCpuDirty(MetalImageDirtyCause.GpuWrite);
            UnwatchImage(imageIdentifier);
            _wholeWriteTakes++;
        }
    }

    public void NoteGpuWordCopy(ulong destination, ulong size)
    {
        if (size == 0 || !IsValidRange(destination, size))
        {
            return;
        }

        var dccKeys = OverlapsDccMetadata(destination, size);
        using var held = _lock.Hold();
        ForgetMaskedHtileDepthClearsLocked(destination, size);
        // Keys a word copy writes are host-written keys like a fill's (upstream NoteMetadataCopy -> NoteDccKeyFill): a
        // surface the GPU writes after the copy is newer than the clear they stand for (DecideDccClear, late rule).
        if (dccKeys)
        {
            NoteDccKeyFillLocked(destination, size);
        }
    }

    private static bool IsInside(ulong start, ulong length, ulong address, ulong size) =>
        start >= address && start - address <= size && length <= size - (start - address);
}
