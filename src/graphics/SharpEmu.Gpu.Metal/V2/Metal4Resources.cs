// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>What an object is to the GPU work that names it.</summary>
internal enum Metal4ResourceKind
{
    /// <summary>An allocation that is only made resident: its address is already in memory the GPU reads.</summary>
    Resident,
    Buffer,
    Texture,
    Sampler,

    /// <summary>A pipeline, a depth-stencil state, an event: only kept alive.</summary>
    State,
}

/// <summary>
/// The objects one queue's work names. The classic API makes what an encoder binds resident and
/// keeps it alive until the command buffer completes; Metal 4 does neither. Here an object named
/// by a recording is retained, and its memory is in one residency set on the queue.
/// </summary>
/// <remarks>
/// An object stays for a while after the last recording that named it, since most are named again
/// by the next one. It goes at once when the host has dropped its own reference, so that nothing
/// is kept alive longer than the work that reads it, and so does a large allocation (a guest
/// window): everything in a queue's set is wired while the queue works, and wiring every window a
/// title has costs more than naming the few that are used again.
/// </remarks>
internal sealed unsafe class Metal4Resources
{
    // Completed recordings an object survives without being named, and objects looked at per completed recording.
    private const uint IdleRecordings = 32;
    private const int SweepLength = 64;

    /// <summary>An allocation this large leaves the set as soon as no recording names it.</summary>
    internal const nuint LargeAllocation = 32 << 20;

    // The references this class and its residency set hold.
    private const nuint OwnReferences = 2;

    private struct Entry
    {
        public nint Handle;
        public ulong Value;
        public nuint Length;
        public int Pins;
        public uint IdleSince;
        // The entry, from one, of the heap a sparse texture has its tiles in, which this one pins.
        public int Heap;
        public bool HasValue;
        public bool Resident;
    }

    private readonly object _gate = new();
    private readonly Dictionary<nint, int> _index = new();
    private readonly Stack<int> _free = new();
    private readonly nint _set;
    private Entry[] _entries = new Entry[256];
    private int _count;
    private int _hand;
    private uint _completed;
    private bool _changed;

    public Metal4Resources(nint device)
    {
        _set = MetalResidencySets.Create(device, "queue resources");
    }

    /// <summary>The set to attach to the queue.</summary>
    public nint Set => _set;

    /// <summary>Objects held now (tests).</summary>
    internal int Count
    {
        get
        {
            lock (_gate)
            {
                return _index.Count;
            }
        }
    }

    /// <summary>Whether an object is held now (tests).</summary>
    internal bool Holds(nint handle)
    {
        lock (_gate)
        {
            return _index.ContainsKey(handle);
        }
    }

    /// <summary>
    /// Names an object for a recording, which gives it back through <see cref="Release"/> once, however often it
    /// names it. Returns its entry, and what the GPU knows it by: an address or a resource ID.
    /// </summary>
    public int Acquire(nint handle, Metal4ResourceKind kind, out ulong value, out nuint length)
    {
        lock (_gate)
        {
            if (!_index.TryGetValue(handle, out var index))
            {
                index = Add(handle, kind);
            }

            ref var entry = ref _entries[index];
            entry.Pins++;
            Resolve(ref entry, kind, out value, out length);
            return index;
        }
    }

    /// <summary>What an entry the recording already named is known by as <paramref name="kind"/>.</summary>
    public void Resolve(int index, Metal4ResourceKind kind, out ulong value, out nuint length)
    {
        lock (_gate)
        {
            Resolve(ref _entries[index], kind, out value, out length);
        }
    }

    private static void Resolve(ref Entry entry, Metal4ResourceKind kind, out ulong value, out nuint length)
    {
        if (!entry.HasValue && kind is not (Metal4ResourceKind.Resident or Metal4ResourceKind.State))
        {
            entry.HasValue = true;
            if (kind == Metal4ResourceKind.Buffer)
            {
                entry.Value = MetalNative.SendGpuAddress(entry.Handle, Sel.GpuAddress);
                entry.Length = MetalV2Native.SendValue(entry.Handle, Sel.Length);
            }
            else
            {
                entry.Value = MetalNative.SendGpuResourceId(entry.Handle, Sel.GpuResourceId);
            }
        }

        value = entry.Value;
        length = entry.Length;
    }

    private int Add(nint handle, Metal4ResourceKind kind)
    {
        // The tiles of a sparse texture are resident with their heap; without it the GPU faults on them.
        var heap = 0;
        if (kind is Metal4ResourceKind.Texture or Metal4ResourceKind.Resident && MetalSparseHeap.Of(handle) is var tiles && tiles != 0)
        {
            heap = (_index.TryGetValue(tiles, out var known) ? known : Add(tiles, Metal4ResourceKind.Resident)) + 1;
            _entries[heap - 1].Pins++;
        }

        if (!_free.TryPop(out var index))
        {
            if (_count == _entries.Length)
            {
                Array.Resize(ref _entries, _count * 2);
            }

            index = _count++;
        }

        MetalNative.SendVoid(handle, Sel.Retain);
        ref var entry = ref _entries[index];
        entry = new Entry { Handle = handle, Heap = heap };
        if (kind is Metal4ResourceKind.Resident or Metal4ResourceKind.Buffer or Metal4ResourceKind.Texture)
        {
            entry.Resident = true;
            MetalNative.SendVoid(_set, Sel.AddAllocation, handle);
            _changed = true;
        }

        _index.Add(handle, index);
        return index;
    }

    /// <summary>Puts what was named since the last call into the set. Before the work that names it is committed.</summary>
    public void Publish()
    {
        lock (_gate)
        {
            PublishLocked();
        }
    }

    private void PublishLocked()
    {
        if (_changed)
        {
            _changed = false;
            MetalNative.SendVoid(_set, Sel.Commit);
        }
    }

    /// <summary>
    /// A recording's work is done, or it never became any: what it named may go. The set lets go of a large allocation at
    /// once and of the others with the next <see cref="Publish"/>: a commit of the set costs the same for one as for many.
    /// </summary>
    public void Release(ReadOnlySpan<int> entries)
    {
        lock (_gate)
        {
            _completed++;
            var large = false;
            foreach (var index in entries)
            {
                ref var entry = ref _entries[index];
                entry.Pins--;
                entry.IdleSince = _completed;
                if (entry.Pins == 0 && entry.Length >= LargeAllocation)
                {
                    large = true;
                    Evict(index);
                }
            }

            for (var looked = Math.Min(SweepLength, _count); looked > 0; looked--)
            {
                _hand = _hand + 1 < _count ? _hand + 1 : 0;
                ref var entry = ref _entries[_hand];
                if (entry.Handle != 0 && entry.Pins == 0 &&
                    (_completed - entry.IdleSince > IdleRecordings || IsDropped(in entry)))
                {
                    Evict(_hand);
                }
            }

            if (large)
            {
                PublishLocked();
            }
        }
    }

    /// <summary>Lets go of every object its owner has let go of and no recording names.</summary>
    public void ReleaseDropped()
    {
        lock (_gate)
        {
            // Twice: a heap is free to go once the texture on it is, which the set holds until its commit.
            for (var pass = 0; pass < 2; pass++)
            {
                for (var index = 0; index < _count; index++)
                {
                    ref var entry = ref _entries[index];
                    if (entry.Handle != 0 && entry.Pins == 0 && IsDropped(in entry))
                    {
                        Evict(index);
                    }
                }

                PublishLocked();
            }
        }
    }

    private static bool IsDropped(in Entry entry) =>
        MetalV2Native.SendValue(entry.Handle, Sel.RetainCount) <= (entry.Resident ? OwnReferences : OwnReferences - 1);

    private void Evict(int index)
    {
        ref var entry = ref _entries[index];
        if (entry.Resident)
        {
            MetalNative.SendVoid(_set, Sel.RemoveAllocation, entry.Handle);
            _changed = true;
        }

        if (entry.Heap != 0)
        {
            ref var heap = ref _entries[entry.Heap - 1];
            heap.Pins--;
            heap.IdleSince = _completed;
        }

        _index.Remove(entry.Handle);
        MetalNative.SendVoid(entry.Handle, Sel.Release);
        entry = default;
        _free.Push(index);
    }

    /// <summary>Lets go of everything. The queue has nothing left to run.</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            for (var index = 0; index < _count; index++)
            {
                if (_entries[index].Handle != 0)
                {
                    Evict(index);
                }
            }

            PublishLocked();
            MetalNative.SendVoid(_set, Sel.Release);
        }
    }

    private static class Sel
    {
        public static readonly nint Retain = MetalNative.Selector("retain");
        public static readonly nint Release = MetalNative.Selector("release");
        public static readonly nint RetainCount = MetalNative.Selector("retainCount");
        public static readonly nint GpuAddress = MetalNative.Selector("gpuAddress");
        public static readonly nint GpuResourceId = MetalNative.Selector("gpuResourceID");
        public static readonly nint Length = MetalNative.Selector("length");
        public static readonly nint AddAllocation = MetalNative.Selector("addAllocation:");
        public static readonly nint RemoveAllocation = MetalNative.Selector("removeAllocation:");
        public static readonly nint Commit = MetalNative.Selector("commit");
    }
}
