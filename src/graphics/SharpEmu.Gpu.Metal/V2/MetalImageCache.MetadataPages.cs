// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;

namespace SharpEmu.Gpu.Metal.V2;

// Metadata is watched in 4 KiB units, the alignment its slices have, and a host page can hold several: an arm64 process
// protects 16 KiB at a time. A CPU store that faults needs its whole page open, but it rewrote only its own unit. Taken as
// a rewrite of the page, a label beside a target's keys had the target cleared again over what was drawn since, because the
// keys keep saying "cleared" (guest memory is never marked, see _materializedDccSlices). So what is known about the other
// watches on the page stands, and they are watched again before the next lookup reads their keys.
//
// Until that lookup a second store into the open page goes unseen. A different key shows in the bytes. The same clear key
// written by the CPU once more does not, and that clear is not made. Where a page is one unit none of this happens.
internal sealed unsafe partial class MetalImageCache
{
    private const ulong MetadataUnitBytes = 0x1000;

    // The watches a store beside them opened, by address, as they were; what lies on other pages is still watched. Under
    // the lock; the count is read without it.
    private readonly Dictionary<ulong, ulong> _openedMetadata = [];
    private int _openedMetadataCount;
    private long _metadataWatchesOpened;

    /// <summary>Metadata watches that a CPU store beside them opened since the last call.</summary>
    public long TakeMetadataWatchesOpened() => Interlocked.Exchange(ref _metadataWatchesOpened, 0);

    // What a CPU write changes, in whole units, or, unless it goes past the page protection, what it opens.
    private static (ulong Begin, ulong End) MetadataReach(ulong address, ulong size, bool exact)
    {
        var unit = exact ? MetadataUnitBytes : Math.Max(MetadataUnitBytes, TrackerLayout.PageBytes);
        return (address & ~(unit - 1), (address + size + unit - 1) & ~(unit - 1));
    }

    // Whether a CPU write has any metadata watch to end. Lock free, like MetadataWatchOverlaps.
    private bool MayReachMetadataWatch(ulong address, ulong size, bool faulted)
    {
        if (MetadataWatchOverlaps(address, size))
        {
            return true;
        }

        if (TrackerLayout.PageBytes <= MetadataUnitBytes)
        {
            return false;
        }

        var (begin, end) = MetadataReach(address, size, exact: false);
        return MetadataWatchOverlaps(begin, end - begin) && (faulted || !_guestMemory.IsBacked(address, size));
    }

    // Ends a watch that a CPU store wrote into, with everything known about its range. Caller holds the lock and publishes
    // the watches.
    private void EndMetadataWatchLocked(ulong watchBegin, ulong watchSize)
    {
        if (!_metadataWatches.Remove(watchBegin))
        {
            // Another part of an opened watch, ended with it.
            return;
        }

        _pages.RemoveWatch(watchBegin, watchSize, blockReads: false);
        var (begin, size) = TakeOpenedMetadataLocked(watchBegin, watchSize);
        ReArmMaterializedDccLocked(begin, size);
        CutRecordedDccFillsLocked(begin, size);
        if (size == watchSize)
        {
            return;
        }

        foreach (var (partBegin, partSize) in _metadataWatches)
        {
            if (partBegin >= begin && partBegin < begin + size)
            {
                _metadataWatches.Remove(partBegin);
                _pages.RemoveWatch(partBegin, partSize, blockReads: false);
            }
        }
    }

    // Takes the pages of [openBegin, openEnd) out of a watch whose own units the store did not write. Caller holds the
    // lock and publishes the watches.
    private void OpenMetadataWatchLocked(ulong watchBegin, ulong watchSize, ulong openBegin, ulong openEnd)
    {
        if (!_metadataWatches.Remove(watchBegin))
        {
            return;
        }

        // The rest is watched before the old watch goes, so it is never open.
        var watchEnd = watchBegin + watchSize;
        if (watchBegin < openBegin)
        {
            _metadataWatches[watchBegin] = openBegin - watchBegin;
            _pages.AddWatch(watchBegin, openBegin - watchBegin, blockReads: false);
        }

        if (openEnd < watchEnd)
        {
            _metadataWatches[openEnd] = watchEnd - openEnd;
            _pages.AddWatch(openEnd, watchEnd - openEnd, blockReads: false);
        }

        _pages.RemoveWatch(watchBegin, watchSize, blockReads: false);
        var (begin, size) = TakeOpenedMetadataLocked(watchBegin, watchSize);
        _openedMetadata[begin] = size;
        Volatile.Write(ref _openedMetadataCount, _openedMetadata.Count);
        Interlocked.Increment(ref _metadataWatchesOpened);
    }

    // The range together with the opened watches it meets, which are opened no longer. Caller holds the lock.
    private (ulong Begin, ulong Size) TakeOpenedMetadataLocked(ulong address, ulong size)
    {
        if (_openedMetadata.Count == 0)
        {
            return (address, size);
        }

        var begin = address;
        var end = address + size;
        foreach (var (openedBegin, openedSize) in _openedMetadata)
        {
            if (openedBegin < address + size && address < openedBegin + openedSize)
            {
                begin = Math.Min(begin, openedBegin);
                end = Math.Max(end, openedBegin + openedSize);
                _openedMetadata.Remove(openedBegin);
            }
        }

        Volatile.Write(ref _openedMetadataCount, _openedMetadata.Count);
        return (begin, end - begin);
    }

    // Before a lookup reads the keys of a surface, or trusts what is known about them.
    private void WatchOpenedMetadata(ulong address, ulong size)
    {
        if (Volatile.Read(ref _openedMetadataCount) == 0)
        {
            return;
        }

        using var held = _lock.Hold();
        WatchOpenedMetadataLocked(address, size);
    }

    private void WatchOpenedMetadataLocked(ulong address, ulong size)
    {
        if (_openedMetadata.Count == 0 || size == 0)
        {
            return;
        }

        foreach (var (openedBegin, openedSize) in _openedMetadata)
        {
            if (openedBegin < address + size && address < openedBegin + openedSize)
            {
                _openedMetadata.Remove(openedBegin);
                WatchMetadataLocked(openedBegin, openedSize);
            }
        }

        Volatile.Write(ref _openedMetadataCount, _openedMetadata.Count);
    }
}
