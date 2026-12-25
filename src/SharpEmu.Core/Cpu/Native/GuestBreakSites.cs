// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;

namespace SharpEmu.Core.Cpu.Native;

/// <summary>
/// Counts the guest's own breaks (`int 0x41`, what the SDK's assert macros end in) per place. A place is the
/// instruction and the function that called it, because a game's asserts usually share one helper. A game that skips
/// past a break now and then keeps running; one that comes back to the same break thousands of times within seconds
/// waits for something that will not happen, and is told apart here. A game that shows new frames meanwhile may only
/// check something for each of its objects, so there the limit is far higher.
/// </summary>
internal sealed class GuestBreakSites
{
    internal const int MaxTrapsPerWindow = 4096;
    internal const int MaxTrapsPerWindowWithFrames = 262_144;
    internal const int MaxSites = 256;
    internal static readonly TimeSpan Window = TimeSpan.FromSeconds(10);

    private readonly Dictionary<(ulong Rip, ulong Caller), Site> _sites = [];

    /// <param name="Count">Traps at this place so far, this one included.</param>
    /// <param name="SiteNumber">1 for the first place that trapped, 2 for the second...</param>
    /// <param name="Stuck">The place passed the limit: the trap must not be skipped.</param>
    /// <param name="Elapsed">Time since the current window of this place began.</param>
    internal readonly record struct Trap(long Count, int SiteNumber, bool Stuck, TimeSpan Elapsed);

    /// <param name="frames">Frames the game has shown so far.</param>
    internal Trap Record(ulong rip, ulong caller, long timestamp, long frames)
    {
        lock (_sites)
        {
            var key = (rip, caller);
            if (!_sites.TryGetValue(key, out var site))
            {
                // Callers that are never the same twice (a function without a frame pointer) must neither grow the
                // table for ever nor keep a stuck game below the limit.
                if (_sites.Count >= MaxSites)
                {
                    key = (rip, 0);
                }

                if (!_sites.TryGetValue(key, out site))
                {
                    _sites[key] = site = new Site { Number = _sites.Count + 1, WindowStart = timestamp, FrameStart = frames };
                }
            }

            site.Count++;
            var elapsed = Stopwatch.GetElapsedTime(site.WindowStart, timestamp);
            if (elapsed > Window && !site.Stuck)
            {
                site.WindowStart = timestamp;
                site.WindowCount = 0;
                site.FrameStart = frames;
                site.CountAtFrame = 0;
                elapsed = TimeSpan.Zero;
            }

            site.WindowCount++;
            if (frames != site.FrameStart)
            {
                site.FrameStart = frames;
                site.CountAtFrame = site.WindowCount;
            }

            site.Stuck |= site.WindowCount - site.CountAtFrame >= MaxTrapsPerWindow || site.WindowCount >= MaxTrapsPerWindowWithFrames;
            return new Trap(site.Count, site.Number, site.Stuck, elapsed);
        }
    }

    internal void Clear()
    {
        lock (_sites)
        {
            _sites.Clear();
        }
    }

    private sealed class Site
    {
        public int Number;
        public long Count;
        public long WindowStart;
        public int WindowCount;
        public long FrameStart;
        public int CountAtFrame;
        public bool Stuck;
    }
}
