// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The device-address table with its fine index (<see cref="MetalDeviceAddressIndex.FineGranules"/>), kept in GPU memory
/// from one submission to the next (SHARPEMU_METAL_V2_DA_FINE_INDEX). The index is ~2 MB, too much to copy for every
/// submission, and in play nearly every submission needs the bytes of the one before.
///
/// <para>
/// While a title loads its table changes with nearly every submission. So a table is written here only once it stood for
/// <see cref="SettleSubmissions"/> submissions; until then each takes the small copy with the coarse index. That also bounds
/// the buffers by the submissions in flight.
/// </para>
///
/// <para>
/// A version is written once and never changed while a submission can read it: when the entries
/// (<see cref="MetalDeviceAddressTable.Generation"/>) or the named windows that flag them move, the next one goes into
/// another buffer, one no submission reads any more or a new one. A buffer is free once the last submission that took it
/// completed and one more began, as with the upload rings (MetalGuestMemory.HeldByNextSubmission), and
/// <see cref="HoldSince"/> extends that to the submission a draw prepared earlier is encoded in.
/// </para>
///
/// <para>
/// A buffer comes back with another table in it, so its address does not name a table; <see cref="Version"/> does.
/// </para>
/// </summary>
internal sealed class MetalDeviceAddressTableVersions(MetalGuestMemory memory) : IDisposable
{
    // Free buffers beyond these go when the next version is written.
    private const int KeptBuffers = 3;

    /// <summary>The submissions a table must stand before it is written here; none with verify, which is to see every table.</summary>
    internal const int SettleSubmissions = 2;

    // The index has one size whatever the table holds, the entries grow with what the title maps.
    private const ulong BufferStep = 256 * 1024;

    private sealed class Held
    {
        public nint Buffer;
        public nint Contents;
        public ulong GpuAddress;
        public ulong Size;
        public ulong LastUsedSerial;
    }

    private readonly List<Held> _buffers = new();
    private readonly Key _written = new();
    private readonly Key _asked = new();
    private Held? _current;
    private ulong _askedSince;
    private long _writes;
    private long _bytes;
    private long _kept;
    private long _settling;

    // What the bytes of a table depend on.
    private sealed class Key
    {
        private readonly MetalWindowSet _named = new();
        private long _generation = long.MinValue;
        private bool _flagged;

        public bool Is(long generation, MetalWindowSet? named) =>
            _generation == generation && _flagged == (named is not null) && (named is null || named.SetEquals(_named));

        public void Set(long generation, MetalWindowSet? named)
        {
            (_generation, _flagged) = (generation, named is not null);
            if (named is not null)
            {
                _named.CopyFrom(named);
            }
        }
    }

    /// <summary>Names the table <see cref="Take"/> returned last: no two tables have the same.</summary>
    public ulong Version { get; private set; }

    public int BufferCount => _buffers.Count;

    /// <summary>The last submission that reads the buffer at this GPU address (tests).</summary>
    internal ulong LastUsed(ulong gpuAddress) => _buffers.Single(held => held.GpuAddress == gpuAddress).LastUsedSerial;

    /// <summary>Where the bytes of the last table returned lie (tests).</summary>
    internal nint Contents => _current?.Contents ?? 0;

    /// <summary>
    /// The GPU address of the kept table for the submission being recorded: the last one while it still says the same, or a
    /// new version of a table that stood long enough. False while it did not: the submission needs a copy of its own.
    /// <paramref name="verify"/> looks every entry's edges up in the bytes written.
    /// </summary>
    public unsafe bool TryTake(
        MetalDeviceAddressTable table, MetalWindowSet? namedWindows, ulong submission, ulong completed, bool verify, out ulong address)
    {
        if (_current is { } current && _written.Is(table.Generation, namedWindows))
        {
            Interlocked.Increment(ref _kept);
            address = Use(current, submission);
            return true;
        }

        if (!_asked.Is(table.Generation, namedWindows))
        {
            _asked.Set(table.Generation, namedWindows);
            _askedSince = submission;
        }

        if (!verify && submission < _askedSince + SettleSubmissions)
        {
            Interlocked.Increment(ref _settling);
            address = 0;
            return false;
        }

        var size = table.FineByteSize(MetalDeviceAddressIndex.FineGranules);
        var held = Free((ulong)size, submission, completed);
        var span = new Span<byte>((void*)held.Contents, size);
        table.WriteFine(span, namedWindows, MetalDeviceAddressIndex.FineGranules);
        if (verify && MetalDeviceAddressIndex.FirstWrongLookup(span, table.Entries) is { } wrong)
        {
            throw GpuFatal.Fatal($"The device-address index finds another entry than a search of the table (SHARPEMU_METAL_V2_DA_FINE_INDEX=verify): {wrong}");
        }

        _current = held;
        _written.Set(table.Generation, namedWindows);
        Version++;
        Interlocked.Increment(ref _writes);
        Interlocked.Add(ref _bytes, size);
        address = Use(held, submission);
        return true;
    }

    /// <summary>
    /// A draw that took its table in submission <paramref name="prepared"/> or later is encoded in <paramref name="submission"/>:
    /// what those submissions took is that one's too.
    /// </summary>
    public void HoldSince(ulong prepared, ulong submission)
    {
        foreach (var held in _buffers)
        {
            if (held.LastUsedSerial >= prepared && held.LastUsedSerial < submission)
            {
                Use(held, submission);
            }
        }
    }

    /// <summary>
    /// The counters since the last call: tables written and their bytes, submissions (or tables settled again within one) that
    /// took the last one, those that took a copy because the table had just changed, and the buffers there are now.
    /// </summary>
    public string TakeCounters() => string.Create(
        CultureInfo.InvariantCulture,
        $"da_fine_index=[writes={Interlocked.Exchange(ref _writes, 0)} write_kb={Interlocked.Exchange(ref _bytes, 0) >> 10} " +
        $"kept={Interlocked.Exchange(ref _kept, 0)} settling={Interlocked.Exchange(ref _settling, 0)} buffers={_buffers.Count}]");

    /// <summary>Tables written and submissions that took the last one, since the last <see cref="TakeCounters"/> (tests).</summary>
    internal (long Writes, long Kept) Counts => (Interlocked.Read(ref _writes), Interlocked.Read(ref _kept));

    /// <summary>Releases every buffer; no submission may be running.</summary>
    public void Dispose()
    {
        foreach (var held in _buffers)
        {
            Release(held);
        }

        _buffers.Clear();
        _current = null;
    }

    private ulong Use(Held held, ulong submission)
    {
        held.LastUsedSerial = submission;
        memory.NoteKeptResident(held.Buffer);
        return held.GpuAddress;
    }

    private Held Free(ulong size, ulong submission, ulong completed)
    {
        Held? found = null;
        for (var index = 0; index < _buffers.Count; index++)
        {
            var held = _buffers[index];
            if (held.LastUsedSerial > completed || held.LastUsedSerial + 1 >= submission)
            {
                continue;
            }

            if (held.Size >= size && found is null)
            {
                found = held;
            }
            else if (held.Size < size || _buffers.Count > KeptBuffers)
            {
                _buffers.RemoveAt(index--);
                Release(held);
            }
        }

        if (found is null)
        {
            found = new Held { Size = (size + (size / 8) + BufferStep - 1) / BufferStep * BufferStep };
            found.Buffer = memory.CreateResidentSharedBuffer(found.Size, "device-address.table", out found.Contents, out found.GpuAddress);
            _buffers.Add(found);
        }

        return found;
    }

    private void Release(Held held)
    {
        if (ReferenceEquals(held, _current))
        {
            _current = null;
        }

        MetalBufferLiveness.NoteRelease(held.Buffer, $"device-address table size=0x{held.Size:X} last_used={held.LastUsedSerial}");
        memory.ReleaseMeshletBuffer(held.Buffer);
    }
}
