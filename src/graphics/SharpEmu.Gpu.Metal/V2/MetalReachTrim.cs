// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Which of the granules that programs reading through pointers were ever seen to reach are worth keeping resident.
///
/// <para>
/// All of them used to be named, those of earlier sessions too, and a title that maps its memory in small pieces puts other
/// things into the same granules each time: one kept 8.9 GB resident of which its programs touched 2.5 GB in ten seconds and
/// 4.1 GB in eleven minutes. Resident means wired, and half of those pages held nothing but zeros that existed only because
/// they had been wired. A machine with 24 GB was left with too little for everything else and decompressed up to 590,000
/// pages a second.
/// </para>
///
/// <para>
/// A reached granule is wanted once a lookup landed in it (its runs stay flagged in the table until the first one does), for
/// as long as it is mapped. Before that it is wanted for <see cref="FreshMilliseconds"/> after it was mapped or first reached,
/// after part of it was mapped again, and after an evaluated range named it, which happens before every access of that range.
/// </para>
///
/// What is left is a first lookup, through a pointer nothing evaluated, into a granule that lay untouched for longer: it reads
/// zero, is counted and logged, and the granule is named from the next submission on. SHARPEMU_METAL_V2_DA_REACH_TRIM=verify
/// keeps everything resident and counts those lookups.
///
/// The GPU worker alone calls it.
/// </summary>
internal sealed class MetalReachTrim
{
    /// <summary>Why a granule nothing has touched yet is wanted.</summary>
    internal enum Reason
    {
        /// <summary>An evaluated range named it.</summary>
        Planned,

        /// <summary>It was mapped, or first reached.</summary>
        Mapped,

        /// <summary>Part of it was mapped again.</summary>
        Remapped,
    }

    internal const long FreshMilliseconds = 30_000;
    internal const long ExpiryMilliseconds = 5000;
    private const int Reasons = 3;

    private readonly int _granules;
    private readonly long[] _until;
    private readonly ulong[] _wantedSince;
    private readonly long[] _firstHits = new long[Reasons];
    private readonly MetalWindowSet _reached = new();
    private readonly MetalWindowSet _fresh = new();
    private readonly MetalWindowSet _candidates = new();
    private readonly MetalWindowSet _next = new();
    private long _now;
    private long _nextExpiry;
    private bool _dirty;

    /// <param name="granules">How many granules there are.</param>
    public MetalReachTrim(int granules)
    {
        _granules = granules;
        _until = new long[granules * Reasons];
        _wantedSince = new ulong[granules];
    }

    /// <summary>The reached granules a lookup landed in since they were mapped.</summary>
    public MetalWindowSet Touched { get; } = new();

    /// <summary>The granules to keep resident, as of the last <see cref="Settle"/>.</summary>
    public MetalWindowSet Wanted { get; } = new();

    /// <summary>Granules that were not wanted when their first lookup was reported.</summary>
    public long Missed { get; private set; }

    /// <summary>
    /// Granules whose first lookup may come from a submission before the one that wanted them, or from that one: a range is evaluated
    /// right before its first access, so most of these are no misses.
    /// </summary>
    public long Unsure { get; private set; }

    /// <summary>
    /// A lookup landed in the granule, in a submission after <paramref name="afterSerial"/>. True for the first one since it was
    /// mapped; <paramref name="missed"/> when the granule is not wanted. A granule that is not reached yet is not taken: it is
    /// mapped or reached first (<see cref="Settle"/>), and its next lookup reports it again.
    /// </summary>
    public bool Reported(int granule, ulong afterSerial, out bool missed)
    {
        missed = false;
        if ((uint)granule >= (uint)_granules || !_reached.Contains(granule) || !Touched.Add(granule))
        {
            return false;
        }

        _dirty = true;
        if (!Wanted.Contains(granule))
        {
            missed = true;
            Missed++;
        }
        else if (_wantedSince[granule] > afterSerial + 1)
        {
            Unsure++;
        }
        else
        {
            for (var reason = 0; reason < Reasons; reason++)
            {
                if (_until[(granule * Reasons) + reason] > _now)
                {
                    _firstHits[reason]++;
                    break;
                }
            }
        }

        return true;
    }

    /// <summary>These granules are wanted for a while, from now on.</summary>
    public void Refresh(MetalWindowSet granules, Reason reason)
    {
        foreach (var granule in granules)
        {
            Refresh(granule, reason);
        }
    }

    private void Refresh(int granule, Reason reason)
    {
        if ((uint)granule < (uint)_granules)
        {
            _until[(granule * Reasons) + (int)reason] = _now + FreshMilliseconds;
            _dirty |= _fresh.Add(granule);
        }
    }

    /// <summary>
    /// Finds the wanted granules among the reached and mapped ones for submission <paramref name="serial"/>; true when they changed.
    /// <paramref name="remapped"/>: granules part of which was mapped again since the last call.
    /// </summary>
    public bool Settle(MetalWindowSet reached, MetalWindowSet remapped, ulong serial, long now)
    {
        _now = now;
        if (!reached.SetEquals(_reached))
        {
            foreach (var granule in _reached)
            {
                if (!reached.Contains(granule))
                {
                    // What is mapped there next is something else.
                    Touched.Remove(granule);
                    _fresh.Remove(granule);
                }
            }

            foreach (var granule in reached)
            {
                if (!_reached.Contains(granule))
                {
                    Refresh(granule, Reason.Mapped);
                }
            }

            _reached.CopyFrom(reached);
            _dirty = true;
        }

        Refresh(remapped, Reason.Remapped);
        if (now >= _nextExpiry)
        {
            _nextExpiry = now + ExpiryMilliseconds;
            foreach (var granule in _fresh)
            {
                var until = _until.AsSpan(granule * Reasons, Reasons);
                if (until[0] <= now && until[1] <= now && until[2] <= now)
                {
                    _fresh.Remove(granule);
                    _dirty = true;
                }
            }
        }

        if (!_dirty)
        {
            return false;
        }

        _dirty = false;
        _candidates.CopyFrom(_fresh);
        _candidates.UnionWith(Touched);
        _next.SetIntersection(_candidates, _reached);
        if (_next.SetEquals(Wanted))
        {
            return false;
        }

        foreach (var granule in _next)
        {
            if (!Wanted.Contains(granule))
            {
                _wantedSince[granule] = serial;
            }
        }

        Wanted.CopyFrom(_next);
        return true;
    }

    /// <summary>The counters of the WAITS line: sizes now, and the first lookups of a granule since the start by what had it wanted.</summary>
    public string Describe(ulong granuleBytes)
    {
        ulong Megabytes(MetalWindowSet set) => (ulong)set.Count * granuleBytes >> 20;
        return string.Create(CultureInfo.InvariantCulture,
            $"reached_mb={Megabytes(_reached)} wanted_mb={Megabytes(Wanted)} touched_mb={Megabytes(Touched)} fresh_mb={Megabytes(_fresh)} " +
            $"first_hits_total=(planned:{_firstHits[0]},mapped:{_firstHits[1]},remapped:{_firstHits[2]},unsure:{Unsure},missed:{Missed})");
    }
}
