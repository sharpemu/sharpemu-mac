// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Globalization;

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_TRACE_GUEST_READS=<lo>-<hi> (hex; diagnostic): every read the resource materializer makes of guest memory in
// that range, by the reader it took (word, clean word, resident bytes, word compare), with what it returned, whether a
// recorded GPU write may cover the bytes, the submission serials, the thread and whether the read was made ahead of the
// worker (concurrent assumptions). A value a draw or dispatch was resolved with that a GPU write recorded before it
// should have changed shows here as a read that neither waited nor was refused; the GPU writes recorded over the range
// are listed too ([WRITE], with the work that made them). SHARPEMU_TRACE_GUEST_READS_LIMIT caps the lines (default 4000).
internal sealed partial class MetalRenderHost
{
    private static readonly (ulong Low, ulong High) TracedReadRange = ParseTracedReadRange();
    private static readonly int TracedReadLimit =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_TRACE_GUEST_READS_LIMIT"), out var limit) && limit > 0 ? limit : 4000;
    private static int _tracedReads;

    private static (ulong Low, ulong High) ParseTracedReadRange()
    {
        var value = Environment.GetEnvironmentVariable("SHARPEMU_TRACE_GUEST_READS");
        var parts = value?.Split('-', 2);
        return parts is { Length: 2 } &&
            ulong.TryParse(parts[0].Replace("0x", "", StringComparison.OrdinalIgnoreCase), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var low) &&
            ulong.TryParse(parts[1].Replace("0x", "", StringComparison.OrdinalIgnoreCase), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var high) &&
            high > low
            ? (low, high)
            : (0, 0);
    }

    private static bool ReadTraced(ulong address, ulong size) =>
        TracedReadRange.High != 0 && address < TracedReadRange.High && address + size > TracedReadRange.Low &&
        Volatile.Read(ref _tracedReads) < TracedReadLimit;

    private void TraceGuestRead(string reader, ulong address, int size, bool read, ReadOnlySpan<byte> bytes)
    {
        if (Interlocked.Increment(ref _tracedReads) > TracedReadLimit)
        {
            return;
        }

        var words = new System.Text.StringBuilder();
        for (var offset = 0; offset + sizeof(uint) <= Math.Min(bytes.Length, 32); offset += sizeof(uint))
        {
            words.Append(CultureInfo.InvariantCulture, $"{BinaryPrimitives.ReadUInt32LittleEndian(bytes[offset..]):X8} ");
        }

        Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"[METAL-V2][READ] {reader} addr=0x{address:X} size=0x{size:X} ok={read} may_cover={_gpuWrites.MayCover(address, (ulong)Math.Max(size, 1))} " +
            $"recorded={SubmissionSerial} completed={CompletedSerial} ahead={_concurrentAssumptions is not null} " +
            $"worker={_relay.IsGpuQueueThread} thread={Environment.CurrentManagedThreadId} value=[{words.ToString().TrimEnd()}]"));
    }

    // The GPU writes recorded over the range, with the work that made them, to set against the reads.
    private void TraceRecordedWrite(ulong address, ulong size, MetalGpuWriteOrigin origin, ulong serial)
    {
        if (Interlocked.Increment(ref _tracedReads) > TracedReadLimit)
        {
            return;
        }

        var producer = origin is MetalGpuWriteOrigin.Fill or MetalGpuWriteOrigin.Copy or MetalGpuWriteOrigin.ImageWriteback
            ? LastTransferDescription
            : LastWorkDescription;
        Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"[METAL-V2][WRITE] {MetalGpuWriteOrigins.Names[(int)origin]} addr=0x{address:X} size=0x{size:X} serial={serial} " +
            $"completed={CompletedSerial} thread={Environment.CurrentManagedThreadId} by=[{producer}]"));
    }

    public bool TryReadGuestWord(ulong address, out uint word)
    {
        var read = TryReadGuestWordCore(address, out word);
        if (ReadTraced(address, sizeof(uint)))
        {
            Span<byte> bytes = stackalloc byte[sizeof(uint)];
            BinaryPrimitives.WriteUInt32LittleEndian(bytes, word);
            TraceGuestRead("word", address, sizeof(uint), read, bytes);
        }

        return read;
    }

    public bool TryReadCleanGuestWord(ulong address, out uint word)
    {
        var read = TryReadCleanGuestWordCore(address, out word);
        if (ReadTraced(address, sizeof(uint)))
        {
            Span<byte> bytes = stackalloc byte[sizeof(uint)];
            BinaryPrimitives.WriteUInt32LittleEndian(bytes, word);
            TraceGuestRead("clean", address, sizeof(uint), read, bytes);
        }

        return read;
    }

    public bool TryReadResidentGuestBytes(ulong address, Span<byte> destination, bool clean)
    {
        var read = TryReadResidentGuestBytesCore(address, destination, clean);
        if (ReadTraced(address, (ulong)destination.Length))
        {
            TraceGuestRead(clean ? "resident-clean" : "resident", address, destination.Length, read, destination);
        }

        return read;
    }

    public bool TryCompareGuestWords(ReadOnlySpan<ulong> addresses, ReadOnlySpan<int> lengths, ReadOnlySpan<byte> recorded)
    {
        var same = TryCompareGuestWordsCore(addresses, lengths, recorded);
        if (TracedReadRange.High != 0)
        {
            var offset = 0;
            for (var index = 0; index < addresses.Length && index < lengths.Length; index++)
            {
                var length = Math.Max(lengths[index], 0);
                if (ReadTraced(addresses[index], (ulong)length) && offset + length <= recorded.Length)
                {
                    TraceGuestRead("compare", addresses[index], length, same, recorded.Slice(offset, length));
                }

                offset += length;
            }
        }

        return same;
    }
}
