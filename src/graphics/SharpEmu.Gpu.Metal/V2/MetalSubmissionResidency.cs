// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Names a submission's guest windows and views once per command buffer instead of once per
/// encoder: the buffers the submission's encoders reach through addresses go into an
/// MTLResidencySet that is attached to that command buffer alone (useResidencySet:), which
/// Apple documents as making the set's allocations "available to all of that command buffer's
/// encoders" and resident "before the GPU runs the passes in the command buffer".
///
/// <para>
/// One set per command buffer in flight: a set is filled while its command buffer records,
/// committed and attached just before the command buffer commits, and emptied for reuse only
/// once that command buffer has completed (Metal does not synchronise a set's contents with
/// the GPU, so a set an in-flight command buffer uses is never changed). A set holds only what
/// its own submission named, so the bytes made resident per command buffer are those the
/// per-encoder naming made resident, not every window alive (see MetalGuestMemory's residency
/// comment for why a queue set holding every window stalls). Not thread-safe: the command
/// thread opens, fills and commits command buffers.
/// </para>
///
/// <para>
/// A different set per command buffer is free as long as little is named. Past what the machine wires at once it is not:
/// 10 GB in 300 windows, named in two sets by turns, cost every command buffer 184 ms in the kernel on an M4, and 0.01 ms in
/// one set that stays the same. The windows of device-address programs, which are that many, go into such a set
/// (<see cref="Kept"/>).
/// </para>
/// </summary>
internal sealed class MetalSubmissionResidency : IDisposable
{
    private static readonly nint SelRespondsTo = MetalNative.Selector("respondsToSelector:");
    private static readonly nint SelNewSet = MetalNative.Selector("newResidencySetWithDescriptor:error:");
    private static readonly nint SelAddAllocations = MetalNative.Selector("addAllocations:count:");
    private static readonly nint SelRemoveAll = MetalNative.Selector("removeAllAllocations");
    private static readonly nint SelCommit = MetalNative.Selector("commit");
    private static readonly nint SelUseResidencySet = MetalNative.Selector("useResidencySet:");
    private static readonly nint SelContains = MetalNative.Selector("containsAllocation:");
    private static readonly nint SelRelease = MetalNative.Selector("release");
    private static readonly nint SelAllocationCount = MetalNative.Selector("allocationCount");
    private static readonly nint SelAllocatedSize = MetalNative.Selector("allocatedSize");

    private readonly nint _device;
    private readonly List<(nint Set, ulong Serial)> _inFlight = new();
    private readonly Stack<nint> _free = new();
    private nint _current;
    private ulong _currentSerial;
    private bool _currentDirty;
    private int _currentAdds;
    private bool _disposed;

    private long _setsCreated;
    private long _adds;
    private long _addCalls;
    private long _commits;
    private long _attached;
    private long _recycled;
    private long _abandoned;

    private MetalSubmissionResidency(nint device, bool keepsDeviceAddressWindows)
    {
        _device = device;
        Kept = keepsDeviceAddressWindows ? new MetalKeptResidency(CreateSet) : null;
    }

    /// <summary>The set of the windows device-address programs name; null when they go into each command buffer's own.</summary>
    internal MetalKeptResidency? Kept { get; }

    /// <summary>Null when the device has no residency sets (macOS before 15): windows are then named per encoder.</summary>
    public static MetalSubmissionResidency? TryCreate(nint device, bool? keepsDeviceAddressWindows = null)
    {
        if (device == 0 || !MetalNative.SendBool(device, SelRespondsTo, SelNewSet))
        {
            Console.Error.WriteLine(
                "[METAL-V2][WARN] MTLResidencySet is unavailable; guest windows are named per encoder.");
            return null;
        }

        return new MetalSubmissionResidency(device, keepsDeviceAddressWindows ?? MetalKeptResidency.EnabledByDefault);
    }

    /// <summary>The set the command buffer being recorded names its windows in; zero before <see cref="Begin"/>.</summary>
    public nint Current => _current;

    /// <summary>Sets made, sets in flight with a command buffer, and sets free for reuse.</summary>
    public (long Created, int InFlight, int Free) SetCounts => (_setsCreated, _inFlight.Count, _free.Count);

    /// <summary>
    /// Starts the set of command buffer <paramref name="serial"/>. Sets whose command buffers have
    /// completed (serial at or below <paramref name="completedSerial"/>) are emptied first
    /// (<see cref="RecycleCompleted"/>).
    /// </summary>
    public void Begin(ulong serial, ulong completedSerial)
    {
        if (_current != 0)
        {
            // The previous command buffer was never attached (a path that dropped it): keep its
            // set until its serial completes, as if it had been, rather than reuse it early.
            _inFlight.Add((_current, _currentSerial));
            _current = 0;
            Interlocked.Increment(ref _abandoned);
            Kept?.Attach(0);
        }

        RecycleCompleted(completedSerial);
        _current = _free.Count != 0 ? _free.Pop() : CreateSet();
        _currentSerial = serial;
        _currentDirty = false;
        _currentAdds = 0;
    }

    /// <summary>
    /// Empties the sets whose command buffers have completed (serial at or below
    /// <paramref name="completedSerial"/>) and frees them for reuse. A set retains what it
    /// names, so a window a completed submission named is only really released once its set
    /// was emptied: call this before releasing such windows (a new submission, and every
    /// completion the memory is told of, so a host that stops submitting or is short of
    /// device memory does not keep the last sets' windows alive).
    /// </summary>
    public void RecycleCompleted(ulong completedSerial)
    {
        for (var index = _inFlight.Count - 1; index >= 0; index--)
        {
            var (set, setSerial) = _inFlight[index];
            if (setSerial > completedSerial)
            {
                continue;
            }

            MetalNative.SendVoid(set, SelRemoveAll);
            MetalNative.SendVoid(set, SelCommit);
            Interlocked.Increment(ref _commits);
            Interlocked.Increment(ref _recycled);
            _free.Push(set);
            _inFlight.RemoveAt(index);
        }

        Kept?.ReleaseCompleted(completedSerial);
    }

    /// <summary>
    /// Names the windows a device-address program reaches for every encoder of the command buffer being recorded: in the set
    /// that is kept from one command buffer to the next, or with everything else.
    /// </summary>
    public void AddDeviceAddressWindows(ReadOnlySpan<nint> buffers)
    {
        if (Kept is not { } kept)
        {
            Add(buffers);
            return;
        }

        if (!buffers.IsEmpty && _current == 0)
        {
            throw GpuFatal.Fatal("A device-address window was named for a command buffer that has no residency set.");
        }

        kept.Name(buffers, _currentSerial);
    }

    /// <summary>Names buffers for every encoder of the command buffer being recorded.</summary>
    public unsafe void Add(ReadOnlySpan<nint> buffers)
    {
        if (buffers.IsEmpty)
        {
            return;
        }

        if (_current == 0)
        {
            throw GpuFatal.Fatal("A guest window was named for a command buffer that has no residency set.");
        }

        fixed (nint* allocations = buffers)
        {
            MetalNative.SendVoid(_current, SelAddAllocations, (nint)allocations, (nint)buffers.Length);
        }

        _currentDirty = true;
        _currentAdds += buffers.Length;
        Interlocked.Add(ref _adds, buffers.Length);
        Interlocked.Increment(ref _addCalls);
    }

    /// <summary>
    /// Commits the set and attaches it to <paramref name="commandBuffer"/>, which is about to be
    /// committed; zero for a command buffer that will never be committed (its set is kept until
    /// its serial completes all the same). Returns what the attached set holds, nothing when none was.
    /// </summary>
    public (ulong Allocations, ulong Bytes) Attach(nint commandBuffer)
    {
        if (_current == 0)
        {
            return default;
        }

        if (_currentDirty)
        {
            MetalNative.SendVoid(_current, SelCommit);
            Interlocked.Increment(ref _commits);
        }

        (ulong Allocations, ulong Bytes) attached = default;
        if (commandBuffer != 0 && _currentAdds != 0)
        {
            MetalNative.SendVoid(commandBuffer, SelUseResidencySet, _current);
            attached = (MetalV2Native.SendValue64(_current, SelAllocationCount), MetalV2Native.SendValue64(_current, SelAllocatedSize));
            Interlocked.Increment(ref _attached);
        }

        if (Kept is { } kept)
        {
            var (allocations, bytes) = kept.Attach(commandBuffer);
            attached = (attached.Allocations + allocations, attached.Bytes + bytes);
        }

        _inFlight.Add((_current, _currentSerial));
        _current = 0;
        return attached;
    }

    /// <summary>Whether the set being recorded holds <paramref name="allocation"/> (tests).</summary>
    internal bool CurrentContains(nint allocation) =>
        _current != 0 && (MetalNative.SendBool(_current, SelContains, allocation) || Kept?.CurrentContains(allocation) == true);

    /// <summary>The 2 s counters, reset.</summary>
    public string TakeCounters() =>
        $"cb_sets={_setsCreated} cb_set_adds={Interlocked.Exchange(ref _adds, 0)} " +
        $"cb_set_add_calls={Interlocked.Exchange(ref _addCalls, 0)} cb_set_commits={Interlocked.Exchange(ref _commits, 0)} " +
        $"cb_sets_attached={Interlocked.Exchange(ref _attached, 0)} cb_sets_recycled={Interlocked.Exchange(ref _recycled, 0)} " +
        $"cb_sets_abandoned={Interlocked.Exchange(ref _abandoned, 0)} cb_sets_in_flight={_inFlight.Count}" +
        (Kept is { } kept ? " " + kept.TakeCounters() : string.Empty);

    private nint CreateSet()
    {
        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            var descriptor = MetalNative.Send(MetalNative.Class("MTLResidencySetDescriptor"), MetalNative.Selector("new"));
            nint error = 0;
            var set = MetalNative.Send(_device, SelNewSet, descriptor, ref error);
            MetalNative.SendVoid(descriptor, SelRelease);
            if (set == 0)
            {
                throw GpuFatal.Fatal(
                    $"A per-command-buffer residency set could not be made: {MetalNative.DescribeError(error)}.");
            }

            _setsCreated++;
            return set;
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        Kept?.Dispose();
        if (_current != 0)
        {
            MetalNative.SendVoid(_current, SelRelease);
            _current = 0;
        }

        foreach (var (set, _) in _inFlight)
        {
            MetalNative.SendVoid(set, SelRelease);
        }

        _inFlight.Clear();
        while (_free.Count != 0)
        {
            MetalNative.SendVoid(_free.Pop(), SelRelease);
        }
    }
}
