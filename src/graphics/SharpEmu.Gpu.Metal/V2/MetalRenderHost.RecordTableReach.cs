// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// A program whose device-descriptor stores take their V#s from a record table too large for the planner to enumerate per
// dispatch (one title: 196608 16-byte records, a bindless buffer heap describing ~37k buffers) leaves those stores
// with no evaluated range, and every later host read waited for its submission: ~380 waits per 2 s in game, and the
// prefetch could not resolve anything behind them. The stores can only land in the buffers the records describe, so their
// union - coarsened to whole MiB gaps, ~400 ranges, ~1.4 GB - is the write's reach (MetalWriteReach): a read outside it does
// not wait. Only taken when it is exact: every device-descriptor table of the program is a record table read through a
// buffer the stage binds (ShaderProgramInfo.RecordTableSources), no address handle stores unplanned, and no pending GPU
// write covers the table (its records are the ones the dispatch will read). The reach of a table is cached and kept while
// the table's bytes are unchanged; they are compared again once per guest submission or after a GPU write that may reach them. SHARPEMU_METAL_V2_RECORD_TABLE_REACH=0 leaves such stores unbounded.
internal sealed partial class MetalRenderHost
{
    private static readonly bool RecordTableReachEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_RECORD_TABLE_REACH") != "0";

    private const ulong MaxRecordTableBytes = 64UL << 20;
    private const int MaxCachedTables = 32;

    private sealed class RecordTableReachEntry
    {
        public byte[] Bytes = [];
        public MetalWriteReach Reach = null!;

        // When the bytes were last found equal to the table's: the guest submission the host was running and the GPU write
        // log's version (MetalGpuWriteRanges.WriteLogVersion).
        public ulong Submission;
        public ulong WriteLogVersion;
    }

    private readonly Dictionary<(ulong Base, ulong Size, uint Stride, long First), RecordTableReachEntry> _recordTableReaches = new();
    private byte[] _recordTableScratch = [];
    private MetalWriteReach[] _lastReachParts = [];
    private MetalWriteReach? _lastCombinedReach;
    private long _reachHits, _reachUnread, _reachBuilds, _reachRefused, _reachWrites;
    private int _reachReports;

    // The buffers of the table a build reads, tens of thousands of them, joined over gaps of up to a MiB: the reach stays a few
    // hundred ranges (worker only).
    private readonly MetalReachBuckets _described = new();

    // Dispatches whose device-descriptor tables all evaluated to empty V#s (BindDeviceAddressRanges): no write to note.
    private long _nullTableWriteDispatches;

    // The reach of the stage's unplanned device-descriptor stores, or null when it cannot be told exactly.
    internal MetalWriteReach? RecordTableReach(MetalStageBindings stage, ResourceSnapshot snapshot)
    {
        if (!RecordTableReachEnabled || stage.Program.RecordTableSources is not { Length: > 0 } sources)
        {
            return null;
        }

        var parts = new MetalWriteReach[sources.Length];
        for (var index = 0; index < sources.Length; index++)
        {
            if (ReachOfTable(snapshot, sources[index]) is not { } reach)
            {
                _reachRefused++;
                return null;
            }

            parts[index] = reach;
        }

        if (parts.All(part => ReferenceEquals(part, parts[0])))
        {
            return parts[0];
        }

        // Several tables: one combined instance while their reaches stay the same objects, so the write records merge.
        if (_lastCombinedReach is not null && _lastReachParts.Length == parts.Length &&
            _lastReachParts.Zip(parts).All(pair => ReferenceEquals(pair.First, pair.Second)))
        {
            return _lastCombinedReach;
        }

        _lastReachParts = parts;
        _lastCombinedReach = new MetalWriteReach(parts.SelectMany(part => part.Ranges));
        return _lastCombinedReach;
    }

    private MetalWriteReach? ReachOfTable(ResourceSnapshot snapshot, RecordTableSource source)
    {
        if ((uint)source.BufferIndex >= (uint)snapshot.Buffers.Length || snapshot.Buffers[source.BufferIndex] is not { Length: >= 4 } words)
        {
            return null;
        }

        var address = (words[0] | ((ulong)(words[1] & 0xFFFF) << 32)) & 0x0000_FFFF_FFFF_FFFFul;
        var stride = (words[1] >> 16) & 0x3FFFu;
        var size = stride == 0 ? (ulong)words[2] : (ulong)stride * words[2];
        var fieldEnd = (ulong)source.FirstImmediate + 16;
        if (address == 0 || size < fieldEnd || size > MaxRecordTableBytes || address > ulong.MaxValue - size)
        {
            return null;
        }

        // A pending GPU write over the table could change the records the dispatch reads after this one does.
        if (_gpuWrites.MayCover(address, size) && _gpuWrites.PendingSerial(address, size, CompletedSerial) != 0)
        {
            return null;
        }

        // Within one guest submission the records a dispatch reads were written before the guest submitted it (a CPU
        // write racing the GPU's read of the same record would race on the console too), so the bytes found equal earlier
        // in it still stand unless a GPU write - landed and retired or not - may have reached the table since.
        var key = (address, size, source.RecordStride, source.FirstImmediate);
        var submission = CommandStream.SubmissionsStarted;
        if (_recordTableReaches.TryGetValue(key, out var cached) && cached.Submission == submission &&
            !_gpuWrites.LoggedWriteSince(cached.WriteLogVersion, address, size))
        {
            // Nothing logged up to now reached the table, so the next look starts here: a submission's dispatches ask one after the
            // other, and each one went through everything logged since the first.
            cached.WriteLogVersion = _gpuWrites.WriteLogVersion;
            _reachHits++;
            _reachUnread++;
            return cached.Reach;
        }

        if (_recordTableScratch.Length < (int)size)
        {
            _recordTableScratch = new byte[size];
        }

        var bytes = _recordTableScratch.AsSpan(0, (int)size);
        if (!_memory.TryRead(address, bytes))
        {
            return null;
        }

        if (cached is not null && bytes.SequenceEqual(cached.Bytes))
        {
            cached.Submission = submission;
            cached.WriteLogVersion = _gpuWrites.WriteLogVersion;
            _reachHits++;
            return cached.Reach;
        }

        var count = (size - fieldEnd) / source.RecordStride + 1;
        var buffers = 0;
        for (var record = 0UL; record < count; record++)
        {
            if (TryDescribedBuffer(bytes, source, record, out var start, out var end))
            {
                _described.Add(start, end);
                buffers++;
            }
        }

        if (_recordTableReaches.Count >= MaxCachedTables)
        {
            _recordTableReaches.Clear();
        }

        var reach = new MetalWriteReach(_described.Take());
        // The bytes of the entry this one replaces are the same size (the key names it) and nothing else holds them: a table of
        // some MB is not allocated again each time its records change.
        var held = cached?.Bytes is { } old && old.Length == bytes.Length ? old : new byte[bytes.Length];
        bytes.CopyTo(held);
        _recordTableReaches[key] = new RecordTableReachEntry
        {
            Bytes = held, Reach = reach, Submission = submission, WriteLogVersion = _gpuWrites.WriteLogVersion,
        };
        _reachBuilds++;
        // The first of the run, not of every counter line: describing the walks sorts every buffer of the table three times.
        if (_reachReports < 4)
        {
            _reachReports++;
            Console.Error.WriteLine(
                $"[METAL-V2][RECORD-TABLE-REACH] table=0x{address:X}+0x{size:X} records={count} buffers={buffers} " +
                $"ranges={reach.Count} reach_mb={reach.Bytes >> 20}");
            // The shaders look these buffers up in the device-address table: what one lookup walks there now, and what it
            // would with a finer index (SHARPEMU_METAL_V2_DA_INDEX_GRANULES).
            var pages = new List<ulong>(buffers);
            for (var record = 0UL; record < count; record++)
            {
                if (TryDescribedBuffer(bytes, source, record, out var start, out _))
                {
                    pages.Add(start >> DeviceAddressPaging.PageBits);
                }
            }

            foreach (var granules in (ReadOnlySpan<int>)[MetalDeviceAddressIndex.MaxGranules, 1 << 16, 1 << 18])
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][DA-WALK] entries={_deviceAddressTableBuilder.Count} buffers={pages.Count} max_granules={granules} " +
                    MetalDeviceAddressIndex.DescribeWalks(_deviceAddressTableBuilder.Entries, pages, granules));
            }
        }

        return reach;
    }

    // The buffer one record's V# describes, sized as DeviceAddressRangePlanner.AddDescriptorRange sizes a table's buffers;
    // false for a null or empty one.
    private static bool TryDescribedBuffer(ReadOnlySpan<byte> table, RecordTableSource source, ulong record, out ulong start, out ulong end)
    {
        var words = table.Slice((int)(record * source.RecordStride + (ulong)source.FirstImmediate), 16);
        var w1 = BinaryPrimitives.ReadUInt32LittleEndian(words[4..]);
        start = (BinaryPrimitives.ReadUInt32LittleEndian(words) | ((ulong)(w1 & 0xFFFF) << 32)) & 0x0000_FFFF_FFFF_FFFFul;
        var records = (ulong)BinaryPrimitives.ReadUInt32LittleEndian(words[8..]);
        end = 0;
        if (start == 0 || records == 0)
        {
            return false;
        }

        if ((w1 & 0x8000_0000u) != 0 || (BinaryPrimitives.ReadUInt32LittleEndian(words[12..]) & (1u << 23)) != 0)
        {
            records = (records + 63) & ~63ul;
        }

        var size = records * Math.Max((w1 >> 16) & 0x3FFFu, 1u);
        end = start + size;
        return size <= 0x0000_FFFF_FFFF_FFFFul - start + 1;
    }

    /// <summary><see cref="NoteUnboundedGuestMemoryWrite"/> for a store that can only land inside <paramref name="reach"/>.</summary>
    private void NoteReachUnboundedGuestMemoryWrite(MetalWriteReach reach)
    {
        _imageCache.ForgetAllStandingDccClaims();
        SupersedeAllKernelCopyChecks();
        _heapRecordWatch?.OnWrittenWithin(reach);
        _gpuWrites.NoteReachUnbounded(SubmissionSerial, reach, _commandStream?.CurrentRegionVersion ?? 0);
        _cpOverlay.Clear();
        _labelOverlay.Clear();
        ForgetLabelStagedReads();
        _reachWrites++;
    }

    private string FormatRecordTableReachCounters() =>
        $" record_table_reach=(writes={Interlocked.Exchange(ref _reachWrites, 0)},hits={Interlocked.Exchange(ref _reachHits, 0)}," +
        $"unread={Interlocked.Exchange(ref _reachUnread, 0)}," +
        $"builds={Interlocked.Exchange(ref _reachBuilds, 0)},refused={Interlocked.Exchange(ref _reachRefused, 0)}," +
        $"folded={_gpuWrites.ReachesFolded}) null_table_writes={Interlocked.Exchange(ref _nullTableWriteDispatches, 0)}";
}
