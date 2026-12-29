// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Written guest views: a compute dispatch's large written storage range that no window covers is bound through a guest
/// view - its pages themselves, through a mapping of their own - instead of being staged. Staging a written range copies
/// it into the ring and into a pristine twin and diffs it back after the dispatch: Black Myth: Wukong binds a 128 MiB written range over scattered
/// backing about 1.6 times a frame, some 200 MB of copies a frame.
///
/// A guest view is a second GPU address for those pages, and two buffers over the same pages are not coherent inside one
/// command buffer (MetalGuestMemory.GuestViews.cs). So a view is bound only where the command buffer being recorded has
/// not written the range yet, behind the earlier ones that do, and the command buffer is committed right after the
/// dispatch; the next one waits for it, so everything after it reads what it wrote through any address
/// (MetalRenderHost.AliasOrder.cs). Nothing commits in the middle of
/// a preparation: its images are already stamped with the open submission.
/// SHARPEMU_METAL_V2_WRITTEN_GUEST_VIEWS=0 stages such ranges again.
///
/// The same dispatch may store into a staged copy as well: a range too small for a view. Those stores go back to guest
/// memory in the command buffer this commits, right behind the dispatch. They used to wait for the preparation to end,
/// which is after the commit, so the next command buffer wrote them back - from ring memory that belonged to the one
/// before it. Once that one had completed the ring could be recycled and filled again while the writeback was still
/// queued, and the writeback then compared two pieces of unrelated data and stored them over the guest's range. One
/// title refits a skinned BVH of more than 4 MiB this way every frame (0x1E40E10481BEB9B0): the nodes through a
/// view, their child counters, which must come out of each refit as they went in, through a ring copy when they cross a
/// mapping. One bad writeback leaves the counters wrong for the rest of that BVH's life.
/// SHARPEMU_METAL_V2_VIEW_COMMIT_STORES=0 leaves them to the next command buffer again.
/// </summary>
internal sealed partial class MetalRenderHost
{
    private static readonly bool WrittenGuestViews =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_WRITTEN_GUEST_VIEWS") != "0";

    internal static readonly bool ViewCommitStoresDefault =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_VIEW_COMMIT_STORES") != "0";

    internal bool ViewCommitStores { get; set; } = ViewCommitStoresDefault;

    // The written ranges the dispatch being prepared binds through guest views.
    private readonly List<(ulong Address, ulong Size)> _writtenViewRanges = new();
    private long _writtenViewBinds;
    private long _writtenViewBindBytes;

    private bool TryBindWrittenGuestView(ulong address, ulong size, bool computeStage, out MetalGuestRange range)
    {
        range = default;
        if (!WrittenGuestViews || !computeStage || size < WholeGatherMinBytes || !_guestMemory.MayUseGuestView(size))
        {
            return false;
        }

        // Bytes the command buffer being recorded already wrote there (a dispatch, an image writeback) would not be
        // seen through the view.
        if (!_commandBuffer.IsNull && _gpuWrites.MayCover(address, size) && PendingSerialHinted(address, size) >= _submissionSerial)
        {
            return false;
        }

        if (!_guestMemory.TryResolveGuestView(address, size, out range))
        {
            return false;
        }

        OrderViewBehindWrites(address, size);
        _writtenViewRanges.Add((address, size));
        Interlocked.Increment(ref _writtenViewBinds);
        Interlocked.Add(ref _writtenViewBindBytes, (long)size);
        return true;
    }

    // Staged copies that still held the stores of the dispatch whose view committed the command buffer.
    private long _viewCommitStores;

    internal long ViewCommitStoreCount => Interlocked.Read(ref _viewCommitStores);

    // Right after a dispatch that stored through a written guest view: its command buffer is committed, so later work
    // reads its stores through any address.
    internal void CommitAfterWrittenGuestViews()
    {
        if (_writtenViewRanges.Count == 0)
        {
            return;
        }

        _writtenViewRanges.Clear();
        if (ViewCommitStores && _stagedStorageCopies is { Count: > 0 } staged)
        {
            // The dispatch is recorded: the encoder end in the flush writes its copies back.
            staged.Arm();
            if (staged.HasRecordedStores)
            {
                Interlocked.Increment(ref _viewCommitStores);
            }
        }

        _viewStoreSerial = _submissionSerial;
        FlushCommandBuffer(MetalFlushCause.Other);
    }

    private string WrittenGuestViewCounters() =>
        $"written_views={Interlocked.Read(ref _writtenViewBinds)} " +
        $"written_view_mb={Interlocked.Read(ref _writtenViewBindBytes) / (1024 * 1024)} " +
        $"view_commit_stores={Interlocked.Read(ref _viewCommitStores)}";
}
