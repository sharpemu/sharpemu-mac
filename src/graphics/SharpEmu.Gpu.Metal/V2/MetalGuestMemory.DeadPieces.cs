// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Memory the title has given back, cut out of the windows that stay wired.
///
/// <para>
/// Every page of a window a program with pointers may reach is wired (MetalKeptResidency), also the pages no mapping covers any
/// more. One title's page pool had 4.7 GB mapped while a world was loading and 2.7 GB later: 2 GB of dead pages stayed wired in
/// windows that still held something else, and everything else on a 24 GB Mac was compressed for them. Smaller windows do not
/// help much, since a fixed edge also runs through what is in use; so a dead stretch becomes a window of its own, cut exactly at
/// its ends (<see cref="MetalWindowPartition.Relay"/>). No program's table has an entry in it, so nothing names it.
/// </para>
///
/// <para>
/// It needs no protocol for a page that is mapped again. The stretch is still a window over the guest's own memory; the next
/// table has an entry in it, or a binding resolves into it, and it is named like any window used for the first time. The cuts
/// change only as a command buffer begins, when nothing is pinned, and that command buffer waits for the earlier ones that used
/// a window that went (MetalRenderHost.AliasOrder.cs), as for any cut that moves.
/// </para>
///
/// <para>
/// A window that is cut again is wired again, so few are cut at once and not at every command buffer. SHARPEMU_METAL_V2_DEAD_PIECES=0
/// joins the windows again; "verify" checks every table against the guest's mappings.
/// </para>
/// On the worker, but for the counters.
/// </summary>
internal sealed partial class MetalGuestMemory
{
    internal const long DeadScanMilliseconds = 2000;
    internal const long RelayMilliseconds = 200;
    internal const int RelaysAtOnce = 4;

    // Granules looked at as one command buffer begins, most of which need nothing.
    internal const int LooksAtOnce = 32;

    // Each window costs a place in the residency set and in the lists that walk them: with more dead ones than this only
    // longer stretches count, and the windows of the others are joined again.
    internal const int MostDeadWindows = 3000;
    private const int ScansPerCoarsening = 30;

    private MetalDeadPieces? _deadPieces;
    private readonly List<(ulong Offset, ulong Size)> _deadScanRuns = new();
    private readonly List<(ulong Start, ulong End)> _deadScratch = new();
    private readonly Queue<int> _relayGranules = new();
    private long _nextDeadScan = long.MinValue;
    private long _nextRelay = long.MinValue;
    private ulong _deadScanSerial;
    private long _coarsenedAtScan = -ScansPerCoarsening;
    private MetalWindowSet? _reachedGranules;
    private bool _anyDead;

    private long _relays;
    private long _relayWindows;
    private long _deadBytes;
    private long _deadWindows;
    private long _deadMappedAgain;
    private long _deadUsedUnmapped;
    private long _deadTicks;

    /// <summary>Milliseconds, monotonic (tests replace it).</summary>
    internal Func<long> DeadPiecesClock { get; set; } = static () => Environment.TickCount64;

    /// <summary>Whether dead stretches are cut out (tests replace it; the live switch otherwise).</summary>
    internal Func<bool> CutsDeadPieces { get; set; } = static () => LiveSwitches.DeadPieces.Value != 0;

    // A window that is cut again while an earlier command buffer still stores through the old one needs the later one to wait:
    // without that order (SHARPEMU_METAL_V2_ALIAS_ORDER=0) it would read old bytes, so nothing is cut.
    private bool CutsDeadPiecesNow => OrdersReplacedWindows && CutsDeadPieces();

    /// <summary>How often the mappings were looked at.</summary>
    internal long DeadScans { get; private set; }

    /// <summary>Bytes of the windows cut out now, and how many there are.</summary>
    internal (long Bytes, long Windows) DeadPieceCounts => (Volatile.Read(ref _deadBytes), Volatile.Read(ref _deadWindows));

    /// <summary>
    /// Before a command buffer begins: looks at what the title has mapped, once in <see cref="DeadScanMilliseconds"/>, and notes
    /// which granules are to be cut again. <paramref name="mapped"/> are the runs of the device-address table as it is now and
    /// <paramref name="granules"/> those whose windows are held for the programs that read through it. The table is only as new
    /// as the last such program: without one since the last look (<paramref name="current"/>) it says nothing.
    /// <paramref name="reached"/> are all granules those programs are known to reach, null when every window is named anyway.
    /// </summary>
    internal void ScanDeadPieces(MetalDeviceAddressTable mapped, MetalWindowSet granules, MetalWindowSet? reached, bool current)
    {
        var now = DeadPiecesClock();
        var on = CutsDeadPiecesNow;
        if (now < _nextDeadScan || (!on && !_anyDead) || (on && !current))
        {
            return;
        }

        var started = Stopwatch.GetTimestamp();
        _nextDeadScan = now + DeadScanMilliseconds;
        DeadScans++;
        var pieces = _deadPieces ??= new MetalDeadPieces(_aliasSize);
        _deadScanRuns.Clear();
        mapped.AddBackingRuns(_deadScanRuns);
        pieces.Scan(_deadScanRuns);
        _reachedGranules = reached;
        _relayGranules.Clear();
        long bytes = 0, windows = 0;
        lock (_windowLock)
        {
            var last = -1;
            foreach (var window in _partition.Windows)
            {
                var take = window.Dead;
                if (take)
                {
                    windows++;
                    bytes += (long)window.Size;
                    // Used since the last look: a binding resolved into it, or an entry of a table named it.
                    if (on && window.LastUsedSerial > _deadScanSerial)
                    {
                        NoteDeadPieceUseLocked(pieces, window);
                    }
                }

                for (var granule = (int)(window.Start >> _granuleBits); granule <= (int)((window.End - 1) >> _granuleBits); granule++)
                {
                    if (granule > last && (take || granules.Contains(granule)))
                    {
                        _relayGranules.Enqueue(granule);
                        last = granule;
                    }
                }
            }
        }

        _deadScanSerial = _submissionSerial;
        _anyDead = windows != 0;
        if (on && windows > MostDeadWindows && DeadScans - _coarsenedAtScan >= ScansPerCoarsening)
        {
            _coarsenedAtScan = DeadScans;
            pieces.Coarsen();
            Console.Error.WriteLine(
                $"[METAL-V2][INFO] {windows} stretches of memory the title gave back are cut out of the guest windows; from now on " +
                $"only those of {pieces.Least >> 10} KB or more are.");
        }

        Volatile.Write(ref _deadBytes, bytes);
        Volatile.Write(ref _deadWindows, windows);
        Interlocked.Add(ref _deadTicks, Stopwatch.GetTimestamp() - started);
    }

    // Caller holds _windowLock. A dead window that was used: its pages are mapped again, or something reaches bytes that no
    // mapping of the table covers, which then must not be wired and let go with every command buffer.
    private void NoteDeadPieceUseLocked(MetalDeadPieces pieces, MetalWindowPartition.Window window)
    {
        pieces.Collect(window.Start, window.End, _deadScratch);
        var dead = 0UL;
        foreach (var (start, end) in _deadScratch)
        {
            dead += Math.Min(end, window.End) - Math.Max(start, window.Start);
        }

        if (dead == window.Size)
        {
            Interlocked.Increment(ref _deadUsedUnmapped);
            pieces.NoteUse(window.Start, window.Size);
        }
        else
        {
            Interlocked.Add(ref _deadMappedAgain, (long)(window.Size - dead));
        }
    }

    // Caller holds _windowLock, as a submission begins and nothing is pinned.
    private void RelayDeadPiecesLocked()
    {
        if (_relayGranules.Count == 0 || _deadPieces is not { } pieces)
        {
            return;
        }

        var now = DeadPiecesClock();
        if (now < _nextRelay)
        {
            return;
        }

        var started = Stopwatch.GetTimestamp();
        var on = CutsDeadPiecesNow;
        for (int relays = 0, looks = 0; relays < RelaysAtOnce && looks < LooksAtOnce && _relayGranules.TryDequeue(out var granule); looks++)
        {
            var start = (ulong)granule << _granuleBits;
            var end = Math.Min(start + _granuleBytes, _aliasSize);
            _deadScratch.Clear();
            if (on)
            {
                var (from, to) = (_partition.At(start).Start, _partition.At(end - 1).End);
                if (!ReachedLocked(from, to))
                {
                    continue;
                }

                pieces.Collect(from, to, _deadScratch);
            }

            if (_partition.Relay(start, end, _deadScratch, _pinnedWindows, _retiredScratch, out var replaced))
            {
                relays++;
                _anyDead |= _deadScratch.Count != 0;
                Interlocked.Increment(ref _relays);
                Interlocked.Add(ref _relayWindows, replaced);
                _nextRelay = now + RelayMilliseconds;
            }
        }

        Interlocked.Add(ref _deadTicks, Stopwatch.GetTimestamp() - started);
    }

    // Whether the programs are known to reach every granule of these bytes. A window over two granules is named for either one
    // and holds the bytes of both, so no lookup in the other was a miss and nobody learned of it; cut apart, the part in that
    // granule would be named by nothing, and the next program there would read zeros. Such a window stays whole.
    private bool ReachedLocked(ulong start, ulong end)
    {
        if (_reachedGranules is { } reached)
        {
            for (var granule = start >> _granuleBits; granule <= (end - 1) >> _granuleBits; granule++)
            {
                if (!reached.Contains((int)granule))
                {
                    return false;
                }
            }
        }

        return true;
    }

    /// <summary>
    /// "verify": every entry of the table a program is about to be given lies in a window that is named, or is flagged as not
    /// named, and its GPU address is that of the guest's own bytes for the entry's address. Looked up from the guest's mappings
    /// and the window's own buffer, not from what the table was made of. A text when it does not hold.
    /// </summary>
    internal string? CheckTable(MetalDeviceAddressTable table, MetalWindowSet namedGranules, MetalWindowSet namedWindows)
    {
        var entries = table.Entries;
        var windows = table.EntryWindows;
        var granules = table.EntryGranules;
        lock (_windowLock)
        {
            for (var index = 0; index < entries.Count; index++)
            {
                var (firstPage, pageCount, address) = entries[index];
                var guest = firstPage << DeviceAddressPaging.PageBits;
                var size = pageCount << DeviceAddressPaging.PageBits;
                if (!_backing.TryResolveBackingAliasSpan(guest, size, out var alias))
                {
                    return $"entry {index} at 0x{guest:X}+0x{size:X} is not mapped";
                }

                var window = _partition.At(alias - _aliasBase);
                if (window.Id != windows[index] || window.Buffer == 0 || alias - _aliasBase + size > window.End)
                {
                    return $"entry {index} at 0x{guest:X}+0x{size:X} is not in its window {windows[index]}: " +
                        $"{window.Id} 0x{window.Start:X}..0x{window.End:X}";
                }

                var contents = (ulong)MetalNative.Send(window.Buffer, SelContents);
                var gpu = MetalNative.SendGpuAddress(window.Buffer, SelGpuAddress);
                if (contents - _windowBase + _aliasBase + (address - gpu) != alias)
                {
                    return $"entry {index} at 0x{guest:X} names other bytes: alias=0x{alias:X} contents=0x{contents:X} " +
                        $"address=0x{address:X} buffer=0x{gpu:X}";
                }

                if (namedGranules.Contains(granules[index]) && !namedWindows.Contains(window.Id))
                {
                    return $"entry {index} at 0x{guest:X} is named, its window {window.Id} is not";
                }
            }
        }

        return null;
    }

    /// <summary>The counters of the 2 s line; all but the state are reset.</summary>
    internal string TakeDeadPieceCounters() => string.Create(
        CultureInfo.InvariantCulture,
        $" dead_pieces=[on={(CutsDeadPiecesNow ? 1 : 0)} cut_out_mb={DeadPieceCounts.Bytes >> 20} windows={DeadPieceCounts.Windows} " +
        $"relays={Interlocked.Exchange(ref _relays, 0)} replaced={Interlocked.Exchange(ref _relayWindows, 0)} " +
        $"mapped_again_mb={Interlocked.Exchange(ref _deadMappedAgain, 0) >> 20} used_unmapped={Interlocked.Exchange(ref _deadUsedUnmapped, 0)} " +
        $"ms={Interlocked.Exchange(ref _deadTicks, 0) * 1000.0 / Stopwatch.Frequency:F2}]");
}
