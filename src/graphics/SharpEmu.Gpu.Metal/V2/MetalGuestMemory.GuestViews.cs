// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Guest views: no-copy buffers over a private mapping of a range's pages in guest order, for
/// ranges no window covers.
///
/// <para>
/// A window is a slice of the canonical alias, so it can hold only a range that is one run
/// of the backing. A title that maps memory a page at a time from scattered backing offsets
/// (Demon's Souls BatchMaps 64 KiB pages) makes ranges that are contiguous to the guest and
/// to the host - the backed views are mapped at their guest addresses - but not in the
/// backing, and every such binding used to be copied: into the ring per bind, or into the
/// staged-range cache, which grew to half a gigabyte. A buffer over the pages
/// mapped in guest order reads the same memory the windows map, with no copy and no page watch:
/// what the GPU reads is guest memory when the work runs, as through a window.
/// </para>
///
/// <para>
/// The buffer is not made over the guest's own mapping. Its pages are read-only while a CPU store to
/// them is watched, and a buffer made over a range with one such page is read-only for the GPU as a
/// whole, for good: every store through it was dropped, with no error. An open-world title builds the
/// BVHs it streams in on the GPU, and those of more than 4 MiB, whose passes write through a view
/// (MetalRenderHost.WrittenGuestViews.cs), kept the packed leaves of the file: rays went through the
/// largest buildings, and the light that comes in off them was missing, in most starts but not in all.
/// So the pages are mapped once more from the canonical alias, which nothing protects
/// (<see cref="MetalPrivateMapping"/>); a range that is one run of the backing is used in the alias itself.
/// </para>
///
/// <para>
/// It is a second GPU address for bytes a window also maps, and two buffers over the same
/// pages are not coherent before the command buffer that writes through one has completed (a
/// write through one is not seen by a read through the other, fence or not; see
/// MetalWindowPartition). So the host binds one for a read only when no write to its bytes has
/// been recorded in the command buffer being recorded (MetalRenderHost.StagedStorage.cs), and
/// behind the earlier command buffers that still write them (MetalRenderHost.AliasOrder.cs); a
/// write recorded after the bind is ordered after the read, and a later bind of the same bytes in
/// the same command buffer is staged instead. A dispatch's large written range may be one too
/// (MetalRenderHost.WrittenGuestViews.cs).
/// </para>
///
/// <para>
/// A view keeps the pages it was made over: measured on an M4, a buffer over a mapping that
/// was replaced afterwards still read the old pages. So a view is dropped as soon as the
/// guest unmaps any of its range (<see cref="OnGuestUnmap"/>) or maps it again
/// (<see cref="OnGuestMapped"/>), and its buffer is released
/// once the submissions that bound it have completed. No view is made over a chunk a texture holds
/// in place of the backing (single copy); the binding is then staged. Views are cached by range and reused by any
/// binding inside one, named only by the submissions that bind them, released after
/// <see cref="IdleWindowSerials"/> idle submissions, and, past a budget
/// (SHARPEMU_METAL_V2_GUEST_VIEW_MB, default 1024), least recently used first.
/// SHARPEMU_METAL_V2_GUEST_VIEWS=0 turns them off.
/// </para>
/// </summary>
internal sealed partial class MetalGuestMemory
{
    /// <summary>The smallest range bound through a view; below it a ring copy is cheaper than a buffer.</summary>
    internal const ulong GuestViewMinBytes = 256 * 1024;

    internal const ulong DefaultGuestViewBudgetBytes = 1024UL * 1024 * 1024;

    // A no-copy buffer starts and ends on a host page.
    private const ulong GuestViewPageBytes = 0x4000;

    // Views are trimmed this often, and whenever they are over budget.
    private const ulong GuestViewTrimSerials = 64;

    internal static readonly bool GuestViewsEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_GUEST_VIEWS") != "0";

    private static readonly ulong GuestViewBudgetBytes =
        ulong.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_GUEST_VIEW_MB"), out var megabytes) &&
        megabytes != 0
            ? megabytes * 1024 * 1024
            : DefaultGuestViewBudgetBytes;

    private sealed class GuestView
    {
        public ulong Start;
        public ulong End;
        public nint Buffer;
        public ulong GpuAddress;

        // The private mapping the buffer is made over, unmapped after it; 0 when it is made over the alias itself.
        public ulong Mapping;

        // The backing bytes it maps, as offsets, for the discard guard.
        public (ulong Offset, ulong Length)[] Runs = [];
        public ulong LastUseSerial;
        public bool Touched;

        public ulong Size => End - Start;
    }

    private readonly object _viewLock = new();
    private readonly Dictionary<(ulong Start, ulong End), GuestView> _views = new();
    private readonly List<GuestView> _retiredViews = new();
    private readonly List<(ulong Source, ulong Length)> _viewRuns = new();

    // The views the submission being recorded bound: worker only.
    private readonly List<GuestView> _touchedViews = new();
    private int _viewCount;
    private ulong _viewBytes;
    private ulong _viewTrimSerial;
    private long _viewsCreated;
    private long _viewsReleased;
    private long _viewBinds;
    private long _viewBindBytes;
    private long _viewInvalidations;
    private long _viewCreateFailures;
    private long _viewsUnbacked;
    private long _viewRunsMapped;
    private long _viewCreateTicks;

    /// <summary>
    /// Guest views alive and the bytes they map, created and released since startup, binds
    /// and the bytes bound through them, views dropped by an unmap, buffers the device
    /// refused, and ranges that were not wholly backed views.
    /// </summary>
    public (int Alive, ulong Bytes, long Created, long Released, long Binds, long BindBytes, long Invalidated,
        long CreateFailures, long Unbacked) GuestViewCounts
    {
        get
        {
            lock (_viewLock)
            {
                return (_views.Count, _viewBytes, _viewsCreated, _viewsReleased, Volatile.Read(ref _viewBinds),
                    Volatile.Read(ref _viewBindBytes), _viewInvalidations, _viewCreateFailures, _viewsUnbacked);
            }
        }
    }

    /// <summary>Runs of the backing the views made so far were put together from, and the time making them took.</summary>
    public (long Runs, double Milliseconds) GuestViewCreateCost =>
        (Interlocked.Read(ref _viewRunsMapped), Interlocked.Read(ref _viewCreateTicks) * 1000.0 / Stopwatch.Frequency);

    /// <summary>Dropped views whose buffers wait for a submission to complete: count, bytes, oldest serial (zero when none).</summary>
    public (int Count, ulong Bytes, ulong OldestSerial) RetiredViewCounts
    {
        get
        {
            lock (_viewLock)
            {
                ulong bytes = 0;
                var oldest = ulong.MaxValue;
                foreach (var view in _retiredViews)
                {
                    bytes += view.Size;
                    oldest = Math.Min(oldest, view.LastUseSerial);
                }

                return (_retiredViews.Count, bytes, _retiredViews.Count == 0 ? 0 : oldest);
            }
        }
    }

    /// <summary>True when the buffer is a guest view's.</summary>
    public bool IsGuestView(nint buffer)
    {
        if (buffer == 0 || Volatile.Read(ref _viewCount) == 0)
        {
            return false;
        }

        lock (_viewLock)
        {
            foreach (var view in _views.Values)
            {
                if (view.Buffer == buffer)
                {
                    return true;
                }
            }

            return false;
        }
    }

    /// <summary>Whether a range of this size is bound through a guest view at all.</summary>
    public bool MayUseGuestView(ulong size) =>
        GuestViewsEnabled && !StageEverything && size >= GuestViewMinBytes && size <= _maxWindowBytes;

    /// <summary>
    /// A binding of a range no window covers, over a mapping of its pages in guest order;
    /// false when the range is not wholly backed views or the device refuses the buffer. The
    /// caller must not bind it where the command buffer being recorded has already written the
    /// bytes, and for a write only as MetalRenderHost.WrittenGuestViews.cs does (see the type's remarks).
    /// </summary>
    public bool TryResolveGuestView(ulong gpuVa, ulong size, out MetalGuestRange range)
    {
        range = default;
        if (!MayUseGuestView(size) || gpuVa == 0 || size > ulong.MaxValue - GuestViewPageBytes - gpuVa)
        {
            return false;
        }

        var end = gpuVa + size;
        GuestView view;
        lock (_viewLock)
        {
            // Made under the lock an unmap takes, so a view is either made before the unmap
            // drops it or sees the range gone.
            if ((FindView(gpuVa, end) ?? CreateView(gpuVa, end)) is not { } found)
            {
                return false;
            }

            view = found;
            view.LastUseSerial = _submissionSerial;
            if (!view.Touched)
            {
                view.Touched = true;
                _touchedViews.Add(view);
                _residentDirty = true;
            }
        }

        Interlocked.Increment(ref _viewBinds);
        Interlocked.Add(ref _viewBindBytes, (long)size);
        var offset = gpuVa - view.Start;
        range = new MetalGuestRange(view.Buffer, offset, size, view.GpuAddress + offset);
        MetalGpuReferenceCensus.Mark(gpuVa, size);
        Trap?.NoteBinding("view", gpuVa, size, (ulong)view.Buffer, offset, range.GpuAddress);
        return true;
    }

    /// <summary>The guest unmapped a range: views over any of it go, and their buffers once the GPU is done.</summary>
    public void OnGuestUnmap(ulong address, ulong size) => DropViews(address, size);

    /// <summary>
    /// The guest mapped a range (again): a view made over what was there before goes. This comes behind the mapping and
    /// ahead of the work the guest submits next.
    /// </summary>
    public void OnGuestMapped(ulong address, ulong size) => DropViews(address, size);

    private void DropViews(ulong address, ulong size)
    {
        if (size == 0 || Volatile.Read(ref _viewCount) == 0)
        {
            return;
        }

        var end = size > ulong.MaxValue - address ? ulong.MaxValue : address + size;
        lock (_viewLock)
        {
            List<GuestView>? stale = null;
            foreach (var view in _views.Values)
            {
                if (view.Start < end && address < view.End)
                {
                    (stale ??= new List<GuestView>()).Add(view);
                }
            }

            if (stale is null)
            {
                return;
            }

            foreach (var view in stale)
            {
                RemoveViewLocked(view);
                _viewInvalidations++;
            }
        }
    }

    // Caller holds _viewLock. The smallest view holding the whole range.
    private GuestView? FindView(ulong start, ulong end)
    {
        var key = (start & ~(GuestViewPageBytes - 1), (end + GuestViewPageBytes - 1) & ~(GuestViewPageBytes - 1));
        if (_views.TryGetValue(key, out var exact))
        {
            return exact;
        }

        GuestView? best = null;
        foreach (var view in _views.Values)
        {
            if (view.Start <= start && end <= view.End && (best is null || view.Size < best.Size))
            {
                best = view;
            }
        }

        return best;
    }

    // Caller holds _viewLock.
    private GuestView? CreateView(ulong start, ulong end)
    {
        var began = Stopwatch.GetTimestamp();
        var viewStart = start & ~(GuestViewPageBytes - 1);
        var viewEnd = (end + GuestViewPageBytes - 1) & ~(GuestViewPageBytes - 1);
        var length = viewEnd - viewStart;
        if (!_backing.TryResolveBackedHostView(viewStart, length, out _) || !TryCollectViewRuns(viewStart, length))
        {
            _viewsUnbacked++;
            return null;
        }

        // One run: the alias is read-write and holds the range as it is.
        ulong mapping = 0;
        if (_viewRuns.Count > 1 && !MetalPrivateMapping.TryCreate(_viewRuns, length, out mapping))
        {
            _viewCreateFailures++;
            MetalV2Diagnostics.InfoOnce(
                "guest-view-unmapped",
                "The pages of a guest range could not be mapped side by side; the range is staged instead: " +
                $"address=0x{viewStart:X16} size=0x{length:X} runs={_viewRuns.Count}.");
            return null;
        }

        var buffer = MetalV2Native.SendNewBufferNoCopy(
            _device,
            SelNewBufferNoCopy,
            (nint)(mapping != 0 ? mapping : _viewRuns[0].Source),
            (nuint)length,
            Mtl.ResourceStorageModeShared | HazardTrackingMode,
            0);
        MetalBufferLiveness.NoteCreated(buffer);
        if (buffer == 0)
        {
            MetalPrivateMapping.Release(mapping, length);
            _viewCreateFailures++;
            MetalV2Diagnostics.InfoOnce(
                "guest-view-refused",
                "The device refused a no-copy buffer over a guest range; the range is staged instead: " +
                $"address=0x{viewStart:X16} size=0x{length:X}.");
            return null;
        }

        SetLabel(buffer, $"guest.view[0x{viewStart:X}+0x{length:X}]");
        var view = new GuestView
        {
            Start = viewStart,
            End = viewEnd,
            Buffer = buffer,
            Mapping = mapping,
            Runs = _viewRuns.ConvertAll(run => (run.Source - _aliasBase, run.Length)).ToArray(),
            GpuAddress = MetalNative.SendGpuAddress(buffer, SelGpuAddress),
        };
        _views[(viewStart, viewEnd)] = view;
        Volatile.Write(ref _viewCount, _views.Count);
        _viewBytes += length;
        _viewsCreated++;
        if (_windowsInSet)
        {
            AddResident(buffer);
            CommitResidency();
        }

        Interlocked.Add(ref _viewRunsMapped, _viewRuns.Count);
        Interlocked.Add(ref _viewCreateTicks, Stopwatch.GetTimestamp() - began);
        return view;
    }

    // Caller holds _viewLock. The runs of the backing behind a range of whole host pages, as addresses in the canonical
    // alias, into _viewRuns. False when a page has no backing, lies unaligned in it, or is held by a texture.
    private bool TryCollectViewRuns(ulong start, ulong length)
    {
        _viewRuns.Clear();
        for (ulong done = 0; done < length;)
        {
            var size = ContiguousBackedPrefix(start + done, length - done, GuestViewPageBytes);
            if (size == 0 || !_backing.TryResolveBackingAliasSpan(start + done, size, out var alias) || !InAlias(alias, size) ||
                (alias & (GuestViewPageBytes - 1)) != 0 ||
                (_singleCopy is { } singleCopy && singleCopy.AnyReleased(alias - _aliasBase, size)))
            {
                return false;
            }

            _viewRuns.Add((alias, size));
            done += size;
        }

        return _viewRuns.Count != 0;
    }

    // Whether a submission not yet completed bound a view, dropped since or not, over any of the backing bytes [offset, end).
    // The view lock is only tried, as the window lock is.
    private bool GpuMayReadThroughView(ulong offset, ulong end)
    {
        if (!Monitor.TryEnter(_viewLock, 50))
        {
            return true;
        }

        try
        {
            var completed = Volatile.Read(ref _completedSerial);
            foreach (var view in _views.Values)
            {
                if (view.LastUseSerial > completed && MapsBacking(view, offset, end))
                {
                    return true;
                }
            }

            foreach (var view in _retiredViews)
            {
                if (view.LastUseSerial > completed && MapsBacking(view, offset, end))
                {
                    return true;
                }
            }

            return false;
        }
        finally
        {
            Monitor.Exit(_viewLock);
        }
    }

    private static bool MapsBacking(GuestView view, ulong offset, ulong end)
    {
        foreach (var (start, length) in view.Runs)
        {
            if (start < end && offset < start + length)
            {
                return true;
            }
        }

        return false;
    }

    // Caller holds _viewLock. The buffer stays until the last submission that bound it completes.
    private void RemoveViewLocked(GuestView view)
    {
        if (!_views.Remove((view.Start, view.End)))
        {
            return;
        }

        Volatile.Write(ref _viewCount, _views.Count);
        _viewBytes -= view.Size;
        _retiredViews.Add(view);
        Interlocked.Add(ref _retiredBytes, (long)view.Size);
    }

    private void BeginGuestViewSubmission()
    {
        foreach (var view in _touchedViews)
        {
            view.Touched = false;
        }

        _touchedViews.Clear();
        if (Volatile.Read(ref _viewCount) == 0 && _retiredViews.Count == 0)
        {
            return;
        }

        lock (_viewLock)
        {
            if (_viewBytes > GuestViewBudgetBytes || _submissionSerial - _viewTrimSerial >= GuestViewTrimSerials)
            {
                _viewTrimSerial = _submissionSerial;
                TrimViewsLocked();
            }

            ReleaseRetiredViewsLocked();
        }
    }

    // Caller holds _viewLock. Views idle for as long as a window is kept go; past the budget,
    // the least recently used of those the GPU is done with go too.
    private void TrimViewsLocked()
    {
        List<GuestView>? done = null;
        foreach (var view in _views.Values)
        {
            if (view.LastUseSerial <= _completedSerial)
            {
                (done ??= new List<GuestView>()).Add(view);
            }
        }

        if (done is null)
        {
            return;
        }

        done.Sort(static (left, right) => left.LastUseSerial.CompareTo(right.LastUseSerial));
        foreach (var view in done)
        {
            var idle = _completedSerial - view.LastUseSerial >= IdleWindowSerials;
            if (!idle && _viewBytes <= GuestViewBudgetBytes)
            {
                break;
            }

            RemoveViewLocked(view);
        }
    }

    private void ReleaseRetiredViews()
    {
        if (_retiredViews.Count == 0)
        {
            return;
        }

        lock (_viewLock)
        {
            ReleaseRetiredViewsLocked();
        }
    }

    // Caller holds _viewLock.
    private void ReleaseRetiredViewsLocked()
    {
        for (var index = _retiredViews.Count - 1; index >= 0; index--)
        {
            var view = _retiredViews[index];
            if (view.LastUseSerial > _completedSerial)
            {
                continue;
            }

            Interlocked.Add(ref _retiredBytes, -(long)view.Size);

            if (_windowsInSet)
            {
                RemoveResident(view.Buffer);
            }

            MetalBufferLiveness.NoteRelease(view.Buffer, $"view last_used={view.LastUseSerial} completed={_completedSerial} recording={_submissionSerial}");
            MetalNative.SendVoid(view.Buffer, SelRelease);
            MetalPrivateMapping.Release(view.Mapping, view.Size);
            _viewsReleased++;
            _retiredViews.RemoveAt(index);
        }
    }

    private void DisposeGuestViews()
    {
        lock (_viewLock)
        {
            foreach (var view in _views.Values)
            {
                MetalNative.SendVoid(view.Buffer, SelRelease);
                MetalPrivateMapping.Release(view.Mapping, view.Size);
            }

            foreach (var view in _retiredViews)
            {
                MetalNative.SendVoid(view.Buffer, SelRelease);
                MetalPrivateMapping.Release(view.Mapping, view.Size);
                Interlocked.Add(ref _retiredBytes, -(long)view.Size);
            }

            _views.Clear();
            _retiredViews.Clear();
            _touchedViews.Clear();
            Volatile.Write(ref _viewCount, 0);
            _viewBytes = 0;
        }
    }
}
