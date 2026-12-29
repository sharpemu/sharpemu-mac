// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Whether the game leaves the machine room for the background shader precompile (<see cref="MetalStaticPrecompile"/>).
/// The precompile's planned units take a performance core and power from a frame that needs both: in Demon's Souls at
/// 1080p a frame takes 68.8 ms while they wait and 75.0 ms while they do not (in-run windows, 2026-12-23), and a lower
/// QoS class did not change that. So they wait while the frame is short of room.
/// <para>
/// The measure is the GPU worker's busy time plus the GPU's, over the time that passed: past 1 the two no longer fit
/// one after the other into the frame. Games that hold 60 fps measured 0.3 to 0.75; Demon's Souls and a GPU-bound
/// title below its rate measured 1.07 to 1.25. The two limits lie between, apart from each other so that one frame
/// more or less of work does not switch it back and forth.
/// </para>
/// <para>
/// What it does not see: a game that is slow for a reason other than rendering (its own code), and the GPU time of the
/// buffers that had not quite finished when the worker looked (gpu_unsampled in the periodic line, a quarter of them in
/// Demon's Souls), so a game whose GPU work sits in one or two long buffers per frame can pass as having room. Buffers
/// that ran at the same time count twice.
/// </para>
/// <para>
/// Little rendering in a second is not yet a loading screen: a game in play that something holds up renders little as
/// well, compiles among it, and more compile threads then held it up further. An open-world title standing still went
/// from 9 to 2 frames a second that way, with nine background compiles running. What tells them apart is a frame's own
/// work, worker and GPU together: 3 to 47 ms on that title's loading screens, 51 to 315 ms in its frames in play that came
/// as rarely. So only light frames make a game idle, and a game whose frames were not is idle after a longer pause only.
/// A light game that is held up still passes for a loading screen.
/// </para>
/// The worker notes its frames; any thread asks. Without frames (a loading screen that presents nothing) there is room.
/// </summary>
internal sealed class PrecompileHeadroom(long frequency)
{
    internal const double ShortFrom = 0.95;
    internal const double RoomBelow = 0.85;

    /// <summary>
    /// Below this the game is waiting for something other than rendering, as in a loading screen: the least a title in play
    /// measured is 0.3 (above).
    /// </summary>
    internal const double IdleBelow = 0.25;

    /// <summary>The work of a frame, in seconds, from which it is one of a game in play however rarely it comes.</summary>
    internal const double PlayFrameSeconds = 0.05;

    /// <summary>After frames of a game in play, no frame for this long is a loading screen and not a freeze.</summary>
    internal const double PlayStaleSeconds = 10;

    /// <summary>One measurement covers at least this long, so a single slow frame decides nothing.</summary>
    internal const double WindowSeconds = 1;

    /// <summary>Frames older than this say nothing about now.</summary>
    internal const double StaleSeconds = 2;

    private long _start;
    private long _startFree;
    private double _startGpuMs;
    private long _last;
    private bool _short;
    private bool _idle;
    private bool _inPlay;
    private int _frames;

    public static PrecompileHeadroom Shared { get; } = new(Stopwatch.Frequency);

    /// <summary>The last measurement, for the log.</summary>
    internal double Load { get; private set; }

    /// <summary>The worker's frame boundary, with the ticks it was idle or waited for the GPU and the GPU's busy milliseconds, both since the start (MetalRenderHost.HeadroomCounters).</summary>
    public void NoteFrame(long now, long freeTicks, double gpuMs)
    {
        var gap = now - _last;
        Volatile.Write(ref _last, now);
        var elapsed = now - _start;
        // The first frame, the first after a pause in presenting, or one of a new render host, whose counters start again.
        if (_start == 0 || gap > StaleSeconds * frequency || freeTicks < _startFree || gpuMs < _startGpuMs)
        {
            Restart(now, freeTicks, gpuMs);
            Volatile.Write(ref _short, false);
            Volatile.Write(ref _idle, false);
            return;
        }

        _frames++;
        if (elapsed < WindowSeconds * frequency)
        {
            return;
        }

        var worker = Math.Max(0, 1 - (freeTicks - _startFree) / (double)elapsed);
        var gpu = (gpuMs - _startGpuMs) / 1000 * frequency / elapsed;
        Load = worker + gpu;
        Volatile.Write(ref _short, Load >= (_short ? RoomBelow : ShortFrom));
        var inPlay = Load * elapsed / frequency / _frames >= PlayFrameSeconds;
        Volatile.Write(ref _inPlay, inPlay);
        Volatile.Write(ref _idle, Load < IdleBelow && !inPlay);
        Restart(now, freeTicks, gpuMs);
    }

    /// <summary>Whether the frames of now leave no room for background compiling.</summary>
    public bool IsShort(long now) => Volatile.Read(ref _short) && now - Volatile.Read(ref _last) <= StaleSeconds * frequency;

    /// <summary>
    /// Whether the game renders next to nothing now: no frame for <see cref="StaleSeconds"/> (after frames of a game in play
    /// <see cref="PlayStaleSeconds"/>), or frames of a loading screen.
    /// </summary>
    public bool IsIdle(long now) =>
        now - Volatile.Read(ref _last) > (Volatile.Read(ref _inPlay) ? PlayStaleSeconds : StaleSeconds) * frequency || Volatile.Read(ref _idle);

    private void Restart(long now, long freeTicks, double gpuMs)
    {
        _start = now;
        _frames = 0;
        _startFree = freeTicks;
        _startGpuMs = gpuMs;
    }
}
