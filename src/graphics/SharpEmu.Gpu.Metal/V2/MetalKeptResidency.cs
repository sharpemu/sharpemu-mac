// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The windows device-address programs name, in one residency set that stays the same from submission to submission and stays
/// resident between them.
///
/// <para>
/// A device-address program can follow a pointer to anywhere, so its command buffer names every window the title's programs
/// have been seen to reach (MetalRenderHost.DeviceAddressReach.cs). Named in a set of that command buffer's own, the windows
/// are wired when the command buffer starts and let go when it ends. One title reaches 308 windows, 10.3 GB, with nearly every
/// command buffer, records one or two dispatches in each and waits for many of them on the CPU: a command buffer whose dispatch
/// took 0.08 ms spent 30 to 110 ms in the kernel first, two thirds of the frame.
/// </para>
///
/// <para>
/// So those windows go into a set of their own. It is attached to every command buffer that runs such a program, and
/// requestResidency keeps its windows wired from one to the next. Nothing more is wired at once than each of those command
/// buffers wires anyway; that is the difference to a queue set holding every live window (MetalGuestMemory's residency
/// comment). A set is never changed once a command buffer uses it: other windows make another set, resident before the one it
/// replaces is let go, so the windows both hold stay wired.
/// </para>
///
/// <para>
/// Wired memory is memory nothing else can have, so the windows are held only while they are in use and there is room:
/// <list type="bullet">
/// <item>not used for <see cref="IdleMilliseconds"/>, or for <see cref="IdlePerRequest"/> times what making them resident took
/// last, up to <see cref="MostIdleMilliseconds"/>: let go, by a timer, since a title that stops submitting calls nothing here.
/// Windows let go under memory pressure are compressed or swapped out, and 10 GB took 0.4 to 3 s to come back: a title that
/// compiled shaders between its command buffers, a second apart, paid that at nearly every one;</item>
/// <item>the kernel reports critical memory pressure: let go, and not held again for <see cref="PressureBackOffMilliseconds"/>;</item>
/// <item>more than half the machine's memory: not held at all.</item>
/// </list>
/// Windows that are not held are wired per command buffer, as before. SHARPEMU_METAL_V2_KEEP_DEVICE_ADDRESS_WINDOWS=0 names
/// them in each command buffer's own set again.
/// </para>
///
/// The command thread names and attaches; the timer only lets go. The lock covers both.
/// </summary>
internal sealed class MetalKeptResidency : IDisposable
{
    internal const long IdleMilliseconds = 500;
    internal const long MostIdleMilliseconds = 10_000;
    internal const int IdlePerRequest = 4;
    internal const long PressureBackOffMilliseconds = 5000;

    /// <summary>
    /// The most of these sets one command buffer has attached. Metal ends the process at the 33rd residency set of a command
    /// buffer, and the windows may change with every program a command buffer records, as while a world streams in.
    /// </summary>
    internal const int MostSetsPerCommandBuffer = 8;

    internal static readonly bool EnabledByDefault =
        SharpEmu.ShaderCompiler.PerfSwitches.Enabled("SHARPEMU_METAL_V2_KEEP_DEVICE_ADDRESS_WINDOWS");

    private static readonly nint SelAddAllocations = MetalNative.Selector("addAllocations:count:");
    private static readonly nint SelCommit = MetalNative.Selector("commit");
    private static readonly nint SelRequestResidency = MetalNative.Selector("requestResidency");
    private static readonly nint SelEndResidency = MetalNative.Selector("endResidency");
    private static readonly nint SelContains = MetalNative.Selector("containsAllocation:");
    private static readonly nint SelRelease = MetalNative.Selector("release");
    private static readonly nint SelAllocatedSize = MetalNative.Selector("allocatedSize");

    private sealed class Kept
    {
        public nint Set;
        public nint[] Buffers = [];
        public ulong Bytes;
        public ulong LastSerial;
        public bool Held;
    }

    private readonly object _gate = new();
    private readonly Func<nint> _createSet;
    private readonly List<Kept> _retired = new();
    // The sets the command buffer being recorded uses: one, or more when the windows changed while it was recorded.
    private readonly List<Kept> _current = new();
    private readonly Timer _timer;
    private Kept? _kept;
    private long _lastUse;
    private long _idleLimit = IdleMilliseconds;
    private long _notBefore = long.MinValue;
    private bool _disposed;

    private long _made;
    private long _attached;
    private long _folded;
    private long _requests;
    private double _requestMilliseconds;
    private long _idleReleases;
    private long _pressureReleases;

    public MetalKeptResidency(Func<nint> createSet)
    {
        _createSet = createSet;
        _timer = new Timer(static state => ((MetalKeptResidency)state!).LetGoWhenIdle(), this, Timeout.Infinite, Timeout.Infinite);
    }

    /// <summary>Milliseconds, monotonic (tests replace it).</summary>
    internal Func<long> Clock { get; set; } = static () => Environment.TickCount64;

    /// <summary>What a request that began at this timestamp took, in milliseconds (tests replace it).</summary>
    internal Func<long, double> RequestTime { get; set; } = static started => System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds;

    /// <summary>The kernel's memory-pressure level (tests replace it).</summary>
    internal Func<MetalMemoryPressure> Pressure { get; set; } = static () => MetalHostMemory.LastEventLevel;

    /// <summary>The most bytes held between command buffers (tests replace it).</summary>
    internal ulong MostBytes { get; set; } = MetalHostMemory.Physical / 2;

    /// <summary>Whether the windows named last are held, and how many sets wait for a command buffer to complete.</summary>
    internal (bool Held, int Retired) State
    {
        get
        {
            lock (_gate)
            {
                return (_kept is { Held: true }, _retired.Count);
            }
        }
    }

    /// <summary>Names the windows for every encoder of command buffer <paramref name="serial"/>, which is being recorded.</summary>
    public void Name(ReadOnlySpan<nint> buffers, ulong serial)
    {
        if (buffers.IsEmpty)
        {
            return;
        }

        lock (_gate)
        {
            var kept = _kept;
            if (kept is null || !buffers.SequenceEqual(kept.Buffers))
            {
                kept = Make(buffers);
            }

            kept.LastSerial = serial;
            if (!_current.Contains(kept))
            {
                _current.Add(kept);
            }

            var now = Clock();
            _lastUse = now;
            Hold(kept, now);
            if (_kept is { } replaced && !ReferenceEquals(replaced, kept))
            {
                // After the new set was made resident: the windows both hold are never let go.
                LetGo(replaced);
                _retired.Add(replaced);
            }

            _kept = kept;
        }
    }

    private unsafe Kept Make(ReadOnlySpan<nint> buffers)
    {
        var kept = new Kept { Set = _createSet(), Buffers = buffers.ToArray() };
        fixed (nint* allocations = buffers)
        {
            MetalResidencySets.Change(kept.Set, SelAddAllocations, (nint)allocations, (nint)buffers.Length);
        }

        MetalResidencySets.Change(kept.Set, SelCommit);
        kept.Bytes = MetalV2Native.SendValue64(kept.Set, SelAllocatedSize);
        _made++;
        _timer.Change(IdleMilliseconds, IdleMilliseconds);
        return kept;
    }

    private void Hold(Kept kept, long now)
    {
        if (Pressure() == MetalMemoryPressure.Critical)
        {
            _notBefore = now + PressureBackOffMilliseconds;
            if (kept.Held)
            {
                LetGo(kept);
                _pressureReleases++;
            }

            return;
        }

        if (kept.Held || now < _notBefore || kept.Bytes > MostBytes)
        {
            return;
        }

        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        MetalResidencySets.Change(kept.Set, SelRequestResidency);
        var took = RequestTime(started);
        _requestMilliseconds += took;
        _requests++;
        if (_kept is not { Held: true })
        {
            // All of them were made resident, not only those a replaced set did not hold.
            _idleLimit = (long)Math.Clamp(took * IdlePerRequest, IdleMilliseconds, MostIdleMilliseconds);
        }

        kept.Held = true;
    }

    private static void LetGo(Kept kept)
    {
        if (kept.Held)
        {
            kept.Held = false;
            MetalResidencySets.Change(kept.Set, SelEndResidency);
        }
    }

    /// <summary>
    /// Takes the sets named first out of the command buffer being recorded while it has more than
    /// <see cref="MostSetsPerCommandBuffer"/>, and gives their windows to <paramref name="add"/>, which names them for that
    /// command buffer some other way. The sets themselves live until it has completed, as any it used.
    /// </summary>
    public void TakeExcess(AddWindows add)
    {
        lock (_gate)
        {
            while (_current.Count > MostSetsPerCommandBuffer)
            {
                add(_current[0].Buffers);
                _current.RemoveAt(0);
                _folded++;
            }
        }
    }

    internal delegate void AddWindows(ReadOnlySpan<nint> buffers);

    /// <summary>
    /// Attaches what was named to the command buffer about to be committed; zero for one that will never be. Returns what the
    /// attached sets hold.
    /// </summary>
    public (ulong Allocations, ulong Bytes) Attach(MetalCommandBuffer commandBuffer)
    {
        lock (_gate)
        {
            (ulong Allocations, ulong Bytes) attached = default;
            if (!commandBuffer.IsNull)
            {
                foreach (var kept in _current)
                {
                    commandBuffer.UseResidencySet(kept.Set);
                    attached.Allocations += (ulong)kept.Buffers.Length;
                    attached.Bytes += kept.Bytes;
                    _attached++;
                }
            }

            _current.Clear();
            return attached;
        }
    }

    /// <summary>
    /// Releases the sets that were replaced or let go, once the last command buffer that used them has completed: a set retains
    /// its windows, so a window that was replaced lives on until then.
    /// </summary>
    public void ReleaseCompleted(ulong completedSerial)
    {
        lock (_gate)
        {
            for (var index = _retired.Count - 1; index >= 0; index--)
            {
                if (_retired[index] is var kept && kept.LastSerial <= completedSerial && !_current.Contains(kept))
                {
                    MetalNative.SendVoid(kept.Set, SelRelease);
                    _retired.RemoveAt(index);
                }
            }
        }
    }

    /// <summary>Lets the windows go once nothing has named them for a while (the timer; tests call it).</summary>
    internal void LetGoWhenIdle()
    {
        lock (_gate)
        {
            if (_disposed || _kept is not { } kept)
            {
                return;
            }

            var pressed = Pressure() == MetalMemoryPressure.Critical;
            if (pressed)
            {
                _notBefore = Clock() + PressureBackOffMilliseconds;
            }

            var idle = Clock() - _lastUse >= _idleLimit;
            if (kept.Held && (pressed || idle))
            {
                LetGo(kept);
                if (pressed)
                {
                    _pressureReleases++;
                }
                else
                {
                    _idleReleases++;
                }
            }

            if (idle)
            {
                // The set itself goes too: it retains windows that may have been replaced since.
                _kept = null;
                _retired.Add(kept);
                _timer.Change(Timeout.Infinite, Timeout.Infinite);
            }
        }
    }

    /// <summary>Whether a set named for the command buffer being recorded holds <paramref name="allocation"/> (tests).</summary>
    internal bool CurrentContains(nint allocation)
    {
        lock (_gate)
        {
            return _current.Exists(kept => MetalNative.SendBool(kept.Set, SelContains, allocation));
        }
    }

    /// <summary>The 2 s counters, reset but for the state.</summary>
    public string TakeCounters()
    {
        lock (_gate)
        {
            var text = string.Create(
                CultureInfo.InvariantCulture,
                $"kept_held={(_kept is { Held: true } ? 1 : 0)} kept_windows={_kept?.Buffers.Length ?? 0} kept_mb={(_kept?.Bytes ?? 0) >> 20} " +
                $"kept_sets_made={_made} kept_attached={_attached} kept_folded={_folded} kept_requests={_requests} " +
                $"kept_request_ms={_requestMilliseconds:F1} kept_idle_limit_ms={_idleLimit} " +
                $"kept_idle_releases={_idleReleases} kept_pressure_releases={_pressureReleases} kept_retired={_retired.Count}");
            _made = _attached = _folded = _requests = _idleReleases = _pressureReleases = 0;
            _requestMilliseconds = 0;
            return text;
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            _timer.Dispose();
            if (_kept is { } kept)
            {
                _retired.Add(kept);
                _kept = null;
            }

            foreach (var retired in _retired)
            {
                LetGo(retired);
                MetalNative.SendVoid(retired.Set, SelRelease);
            }

            _retired.Clear();
            _current.Clear();
        }
    }
}
