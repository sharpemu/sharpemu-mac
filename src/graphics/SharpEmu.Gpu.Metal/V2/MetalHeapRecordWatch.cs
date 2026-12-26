// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Which pages of a few long-lived tables of records (the bindless heap's views) may have been written since their
/// reader last compared them, so that a table nothing wrote need not be compared at all.
/// </summary>
/// <remarks>
/// <para>A page of a view is either armed, with a write watch of the page guard on it, or it counts as written all the
/// time. The guest CPU's store to an armed page reaches <see cref="OnGuestStore"/> before it lands, which marks the page
/// and lets go of the watch. Every other writer lands through the backing, past the watch, and says so itself, as it does
/// to the image cache and the staged range cache (<see cref="OnWritten"/>): a managed write of the emulator, a host fill
/// or copy, a recorded GPU write, a store a completion lands. So a page that is armed and not marked holds the bytes it
/// held when the mark was last cleared.</para>
///
/// <para>The reader clears a mark, and arms the page, before it reads the bytes (<see cref="TakeChanged"/>): a store from
/// then on marks the page again, even one that lands while it reads. A recorded GPU write marks the page when it is
/// recorded, not when it lands: the reader takes no marks while one is on its way (its own test of the bytes'
/// owners).</para>
///
/// <para>A guest store to an armed page costs the guest a fault. A page is armed at most once a frame, and one that keeps
/// being written is left unarmed for longer each time, up to <see cref="MaxBackoff"/> frames.</para>
///
/// <para>The worker makes views and takes their marks; notices come from any thread, and take no allocation: a guest
/// store's come from its fault handler.</para>
/// </remarks>
internal sealed class MetalHeapRecordWatch(PageGuard pages)
{
    private const ulong PageBytes = TrackerLayout.PageBytes;
    internal const int MaxBackoff = 64;

    /// <summary>The records of one view, by page.</summary>
    internal sealed class View
    {
        public required ulong Address { get; init; }
        public required ulong Size { get; init; }
        public required ulong FirstPage { get; init; }
        public required Page[] Pages { get; init; }

        // Every page is armed and none is marked. Read without the lock: a notice clears it before the bytes change (a
        // guest store) or right after (any other write, which its reader's order point follows).
        internal volatile bool Untouched;
        internal bool Removed;

        public ulong FirstPageAddress => FirstPage * PageBytes;
    }

    internal struct Page
    {
        public bool Armed;
        public bool Marked;
        // A guest store took the watch, and the reader has not looked at the page since.
        public bool Faulted;
        public byte Backoff;
        public long ArmedAt;
        public long ArmFrom;
        // How often the page was marked: what a difference the marks did not name is held against (NoticesOf).
        public long Notices;
    }

    private readonly object _gate = new();
    private readonly MetalPageWatchSet _watches = new(pages);
    private View[] _views = [];
    private bool _stopped;

    /// <summary>Guest stores that took a page's watch, writes past the watch that marked a page, and pages armed.</summary>
    internal long Faults, Writes, Armed;

    internal int ViewCount => Volatile.Read(ref _views).Length;

    /// <summary>Worker: watches the records from here on; every page counts as written until it is taken.</summary>
    public View Add(ulong address, ulong size)
    {
        var first = address / PageBytes;
        var view = new View
        {
            Address = address,
            Size = size,
            FirstPage = first,
            Pages = new Page[checked((int)((address + size - 1) / PageBytes - first + 1))],
        };
        lock (_gate)
        {
            // Before any page is armed, and with a full barrier before the reader reads a byte: a writer that wrote first
            // and finds no view here wrote before that read.
            Volatile.Write(ref _views, [.. _views, view]);
        }

        Interlocked.MemoryBarrier();
        return view;
    }

    /// <summary>Worker: the view's records are no longer read, or have moved.</summary>
    public void Remove(View view)
    {
        lock (_gate)
        {
            if (view.Removed)
            {
                return;
            }

            view.Removed = true;
            view.Untouched = false;
            Volatile.Write(ref _views, Array.FindAll(_views, held => !ReferenceEquals(held, view)));
            Disarm(view, 0, view.Pages.Length);
        }
    }

    /// <summary>
    /// Worker: whether a view may have been written since its marks were last taken. False proves it was not, for bytes
    /// no recorded GPU write is on its way to.
    /// </summary>
    public static bool MayHaveChanged(View view) => !view.Untouched;

    /// <summary>
    /// Worker, before it reads the bytes: takes the marks of the view, arms the pages whose time has come, and adds the
    /// pages to compare to <paramref name="runs"/>, as runs of page positions in order. <paramref name="arm"/> is false
    /// while the page guard does not own the protection of the view's memory: then no page is armed.
    /// </summary>
    public void TakeChanged(View view, long frame, List<(int From, int To)> runs, bool arm = true)
    {
        runs.Clear();
        lock (_gate)
        {
            var untouched = !_stopped;
            var armFrom = -1;
            for (var position = 0; position < view.Pages.Length; position++)
            {
                ref var page = ref view.Pages[position];
                if (page.Armed && !page.Marked)
                {
                    Arm(view, ref armFrom, position);
                    continue;
                }

                if (runs.Count != 0 && runs[^1].To == position)
                {
                    runs[^1] = (runs[^1].From, position + 1);
                }
                else
                {
                    runs.Add((position, position + 1));
                }

                page.Marked = false;
                if (page.Armed)
                {
                    Arm(view, ref armFrom, position);
                    continue;
                }

                if (page.Faulted)
                {
                    // Written soon after it was armed: it waits twice as long as the last time.
                    page.Faulted = false;
                    page.Backoff = frame - page.ArmedAt <= 2L * page.Backoff + 1 ? (byte)Math.Clamp(page.Backoff * 2, 1, MaxBackoff) : (byte)1;
                    page.ArmFrom = frame + page.Backoff;
                }

                if (_stopped || !arm || frame < page.ArmFrom)
                {
                    untouched = false;
                    Arm(view, ref armFrom, position);
                    continue;
                }

                page.Armed = true;
                page.ArmedAt = frame;
                Armed++;
                armFrom = armFrom < 0 ? position : armFrom;
            }

            Arm(view, ref armFrom, view.Pages.Length);
            view.Untouched = untouched;
        }
    }

    // Watches the pages armed since armFrom, which end before position. The guard returns once the guest can no longer
    // store there unseen.
    private void Arm(View view, ref int armFrom, int position)
    {
        if (armFrom >= 0)
        {
            _watches.Add((view.FirstPage + (ulong)armFrom) * PageBytes, (ulong)(position - armFrom) * PageBytes);
            armFrom = -1;
        }
    }

    // Caller holds the lock. Lets go of the watches of the armed pages in [from, to).
    private void Disarm(View view, int from, int to)
    {
        for (var position = from; position < to; position++)
        {
            var start = position;
            while (position < to && view.Pages[position].Armed)
            {
                view.Pages[position].Armed = false;
                position++;
            }

            if (position != start)
            {
                _watches.Remove((view.FirstPage + (ulong)start) * PageBytes, (ulong)(position - start) * PageBytes);
            }
        }
    }

    /// <summary>
    /// A guest thread is about to store into these pages through the guest's own mapping, or their memory was mapped or
    /// unmapped: they are marked, and their watch goes so the store can land. True when a view holds one of them.
    /// </summary>
    public bool OnGuestStore(ulong address, ulong size) => Notice(address, size, disarm: true);

    /// <summary>These bytes were written past the page watch, or a GPU write to them was recorded. True when a view holds
    /// one of them.</summary>
    public bool OnWritten(ulong address, ulong size) => Notice(address, size, disarm: false);

    /// <summary>A GPU write whose destination is not known was recorded: every page may be written.</summary>
    public void OnWrittenAnywhere()
    {
        foreach (var view in Volatile.Read(ref _views))
        {
            _ = Notice(view.Address, view.Size, disarm: false);
        }
    }

    /// <summary>A GPU write that can only land inside <paramref name="reach"/> was recorded.</summary>
    public void OnWrittenWithin(MetalWriteReach reach)
    {
        foreach (var view in Volatile.Read(ref _views))
        {
            if (reach.Overlaps(view.Address, view.Address + view.Size))
            {
                _ = Notice(view.Address, view.Size, disarm: false);
            }
        }
    }

    private bool Notice(ulong address, ulong size, bool disarm)
    {
        // The bytes a writer has written are seen by whoever adds a view after this read (Add).
        Interlocked.MemoryBarrier();
        var views = Volatile.Read(ref _views);
        if (views.Length == 0 || size == 0)
        {
            return false;
        }

        var first = address / PageBytes;
        var last = (size > ulong.MaxValue - address ? ulong.MaxValue : address + size - 1) / PageBytes;
        var found = false;
        foreach (var view in views)
        {
            if (last < view.FirstPage || first >= view.FirstPage + (ulong)view.Pages.Length)
            {
                continue;
            }

            lock (_gate)
            {
                if (view.Removed)
                {
                    continue;
                }

                found = true;
                view.Untouched = false;
                var from = first <= view.FirstPage ? 0 : (int)(first - view.FirstPage);
                var to = (int)Math.Min(last - view.FirstPage + 1, (ulong)view.Pages.Length);
                for (var position = from; position < to; position++)
                {
                    ref var page = ref view.Pages[position];
                    page.Marked = true;
                    page.Notices++;
                    page.Faulted |= disarm && page.Armed;
                    Faults += disarm && page.Armed ? 1 : 0;
                    Writes += disarm ? 0 : 1;
                }

                if (disarm)
                {
                    Disarm(view, from, to);
                }
            }
        }

        return found;
    }

    /// <summary>How often the page at this position was marked so far.</summary>
    public long NoticesOf(View view, int position)
    {
        lock (_gate)
        {
            return view.Pages[position].Notices;
        }
    }

    /// <summary>Whether the page was marked since its marks were last taken.</summary>
    public bool IsMarked(View view, int position)
    {
        lock (_gate)
        {
            return view.Pages[position].Marked;
        }
    }

    /// <summary>Tests: whether a view has the page of this address armed.</summary>
    internal bool Holds(ulong address)
    {
        var page = address / PageBytes;
        lock (_gate)
        {
            return Array.Exists(_views, view => page >= view.FirstPage && page - view.FirstPage < (ulong)view.Pages.Length &&
                view.Pages[page - view.FirstPage].Armed);
        }
    }

    /// <summary>Pages of all views, and how many of them are armed.</summary>
    internal (long Pages, long Armed) Gauges()
    {
        lock (_gate)
        {
            long total = 0, armed = 0;
            foreach (var view in _views)
            {
                total += view.Pages.Length;
                foreach (ref readonly var page in view.Pages.AsSpan())
                {
                    armed += page.Armed ? 1 : 0;
                }
            }

            return (total, armed);
        }
    }

    /// <summary>Lets go of every page watch and takes no new ones (MetalImageCache.StopWatching): every page counts as
    /// written from here on.</summary>
    public void StopWatching()
    {
        lock (_gate)
        {
            _stopped = true;
            foreach (var view in _views)
            {
                view.Untouched = false;
                Disarm(view, 0, view.Pages.Length);
            }
        }
    }
}
