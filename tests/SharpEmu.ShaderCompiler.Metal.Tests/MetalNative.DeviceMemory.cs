// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>A table the host binds for one pointer field of the argument buffer (the
/// device-address ranges, the fault bitmap): its buffer, the count the paired word field
/// holds, the buffers it points into, which have to be resident too, and where in its buffer it starts.</summary>
internal sealed record DeviceTable(DescriptorBindingKind Kind, nint Buffer, uint Count, IReadOnlyList<nint> Residents,
    ulong Offset = 0);

internal static partial class MetalNative
{
    private static DeviceTable? FindTable(IReadOnlyList<DeviceTable>? tables, DescriptorBindingKind kind) =>
        tables?.FirstOrDefault(table => table.Kind == kind);

    /// <summary>The address-range table and fault bitmap mapping one guest range onto a
    /// shared buffer holding <paramref name="guestBytes"/>, as the v2 host builds them
    /// (Gen5AddressRange: first page, page count, host pointer; 16 KB pages).
    /// <paramref name="trailingRanges"/> one-page entries on the pages after the guest
    /// range follow it, so the guest range is the first of that many more entries. The buffer
    /// goes on past the guest range with words no walk returns, for a load that strays there.</summary>
    public static (IReadOnlyList<DeviceTable> Tables, nint Faults) CreateGuestMapping(
        ulong guestBase, byte[] guestBytes, uint faultWords, uint trailingRanges = 0, bool indexed = false, int? countedPage = null)
    {
        var pageBytes = 1ul << DeviceAddressPaging.PageBits;
        if (guestBase % pageBytes != 0 || (ulong)guestBytes.Length % pageBytes != 0)
            throw new ArgumentException("the guest range has to cover whole pages");

        var padded = new byte[guestBytes.Length + (8 * (int)pageBytes)];
        padded.AsSpan(guestBytes.Length).Fill(0xBA);
        guestBytes.CopyTo(padded, 0);
        var memory = SharedBuffer(padded);
        var gpuAddress = SendULong(memory, Selector("gpuAddress"));
        var firstPage = guestBase >> DeviceAddressPaging.PageBits;
        var pageCount = (ulong)guestBytes.Length / pageBytes;
        var table = new byte[24 * (trailingRanges + 1)];
        BinaryPrimitives.WriteUInt64LittleEndian(table, firstPage);
        BinaryPrimitives.WriteUInt64LittleEndian(table.AsSpan(8), pageCount);
        BinaryPrimitives.WriteUInt64LittleEndian(table.AsSpan(16), gpuAddress);
        for (var index = 1u; index <= trailingRanges; index++)
        {
            var entry = table.AsSpan((int)(index * 24));
            BinaryPrimitives.WriteUInt64LittleEndian(entry, firstPage + pageCount + index);
            BinaryPrimitives.WriteUInt64LittleEndian(entry[8..], 1);
            BinaryPrimitives.WriteUInt64LittleEndian(entry[16..], gpuAddress);
        }

        var count = trailingRanges + 1;
        if (indexed)
        {
            var entries = new List<(ulong FirstPage, ulong PageCount, ulong Base)>();
            for (var index = 0; index < count; index++)
            {
                entries.Add((BinaryPrimitives.ReadUInt64LittleEndian(table.AsSpan(index * 24)), 0, 0));
            }

            var words = SharpEmu.Gpu.Metal.V2.MetalDeviceAddressIndex.Build(entries);
            Array.Resize(ref table, table.Length + words.Length * sizeof(uint));
            MemoryMarshal.AsBytes(words.AsSpan()).CopyTo(table.AsSpan((int)count * 24));
            count |= SharpEmu.Gpu.Metal.V2.MetalDeviceAddressIndex.IndexedFlag;
        }

        // The flat table in front of the ranges and its leaves behind them, as MetalFlatAddressTable writes them. This harness
        // wants the faults of unmapped pages, which the host never asks for: such a page is reported by its bit.
        var layoutBytes = DeviceAddressFlatLayout.LeafBytes;
        var reported = ((faultWords * 32) + DeviceAddressFlatLayout.LeafPages - 1) >> DeviceAddressFlatLayout.LeafPageBits;
        var entryCount = trailingRanges + 1;
        var lastPage = firstPage + pageCount + trailingRanges;
        var granules = Enumerable.Range(0, (int)reported).Select(static granule => (ulong)granule)
            .Union(Enumerable.Range((int)(firstPage >> DeviceAddressFlatLayout.LeafPageBits),
                (int)((lastPage >> DeviceAddressFlatLayout.LeafPageBits) - (firstPage >> DeviceAddressFlatLayout.LeafPageBits)) + 1)
                .Select(static granule => (ulong)granule)).ToArray();
        var leavesAt = DeviceAddressFlatLayout.TopBytes + ((table.Length + layoutBytes - 1) / layoutBytes * layoutBytes);
        var whole = new byte[leavesAt + ((granules.Length + 1) * layoutBytes)];
        table.CopyTo(whole, DeviceAddressFlatLayout.TopBytes);
        var top = MemoryMarshal.Cast<byte, uint>(whole.AsSpan(0, DeviceAddressFlatLayout.TopBytes));
        top.Fill((uint)leavesAt / sizeof(uint));
        for (var slot = 1; slot <= granules.Length; slot++)
        {
            var granule = granules[slot - 1];
            var at = leavesAt + (slot * layoutBytes);
            top[(int)granule] = (uint)at / sizeof(uint);
            var leaf = MemoryMarshal.Cast<byte, uint>(whole.AsSpan(at, layoutBytes));
            var start = granule << DeviceAddressFlatLayout.LeafPageBits;
            if (start < faultWords * 32ul)
            {
                DeviceAddressFlatLayout.Fill(leaf, granule, start, Math.Min((ulong)DeviceAddressFlatLayout.LeafPages, (faultWords * 32ul) - start),
                    null, (uint)start | DeviceAddressFlatLayout.NoteUncounted, 1);
            }

            for (var index = 0; index < entryCount; index++)
            {
                var entry = table.AsSpan(index * 24);
                DeviceAddressFlatLayout.Fill(leaf, granule, BinaryPrimitives.ReadUInt64LittleEndian(entry),
                    BinaryPrimitives.ReadUInt64LittleEndian(entry[8..]),
                    BinaryPrimitives.ReadUInt64LittleEndian(entry[16..]) >> DeviceAddressPaging.PageBits, null, 0);
            }

            if (countedPage is { } counted && (firstPage + (ulong)counted) >> DeviceAddressFlatLayout.LeafPageBits == granule)
            {
                // A mapped page whose accesses the host has reported: each sets the page's bit and adds one to word 0.
                DeviceAddressFlatLayout.Fill(leaf, granule, firstPage + (ulong)counted, 1,
                    (gpuAddress >> DeviceAddressPaging.PageBits) + (ulong)counted, (uint)firstPage + (uint)counted, 0);
            }
        }

        if ((gpuAddress & DeviceAddressPaging.PageOffsetMask) != 0)
            throw new InvalidOperationException($"the guest buffer does not start on a page: 0x{gpuAddress:X}");
        var ranges = SharedBuffer(whole);
        var faults = SharedBuffer(new byte[faultWords * sizeof(uint)]);
        return (
            [
                new DeviceTable(DescriptorBindingKind.DeviceAddressPageTable, ranges, count, [memory], DeviceAddressFlatLayout.TopBytes),
                new DeviceTable(DescriptorBindingKind.FaultBuffer, faults, faultWords, []),
            ],
            faults);
    }

    /// <summary>A shared buffer holding <paramref name="contents"/> bound for one table kind
    /// (the global data share, say) with <paramref name="count"/> in its word field.</summary>
    public static DeviceTable CreateTable(DescriptorBindingKind kind, byte[] contents, uint count) =>
        new(kind, SharedBuffer(contents), count, []);

    /// <summary>
    /// Runs a kernel over a guest mapping: the address of its ranges in buffer 0, their count, the fault words and how many,
    /// <paramref name="input"/> in 6 (4 is <see cref="Gen5MslArgumentLayout.GroupBaseBufferIndex"/>) and <paramref name="output"/>, returned as the kernel leaves it, in 5.
    /// </summary>
    public static byte[] RunAddressKernel(
        string source, string entryPoint, IReadOnlyList<DeviceTable> mapping, uint faultWords, byte[] input, byte[] output, uint threads)
    {
        if (!TryCompileLibrary(source, out var library, out var error))
            throw new InvalidOperationException(error);

        using var lease = Lease(library);
        var (table, faults) = (mapping[0], mapping[1]);
        var results = SharedBuffer(output);
        var made = new[]
        {
            SharedBuffer(BitConverter.GetBytes(SendULong(table.Buffer, Selector("gpuAddress")) + table.Offset)),
            SharedBuffer(BitConverter.GetBytes(table.Count)), SharedBuffer(BitConverter.GetBytes(faultWords)), SharedBuffer(input), results,
        };
        try
        {
            return RunKernel(library, entryPoint,
                [(made[0], 0), (made[1], 1), (faults.Buffer, 2), (made[2], 3), (made[3], 6), (results, 5)],
                [table.Buffer, .. table.Residents], threads, results, output.Length, out var written, out error)
                ? written : throw new InvalidOperationException(error);
        }
        finally
        {
            foreach (var buffer in made)
                SendVoid(buffer, Selector("release"));
        }
    }

    /// <summary>
    /// Marks the first range of <see cref="CreateGuestMapping"/>, in the ranges and in the flat table: as memory in granule
    /// <paramref name="number"/> that no submission names, or as released memory from backing page <paramref name="number"/> on,
    /// whose pages have their bits in <paramref name="bitmapWords"/> of the fault words from <paramref name="bitmapWord"/> on.
    /// </summary>
    public static void FlagFirstRange(
        IReadOnlyList<DeviceTable> mapping, ulong guestBase, ulong guestBytes, bool released, uint number, uint bitmapWord, uint bitmapWords)
    {
        const int unnamedGranulesWord = 8;
        var (table, faults) = (mapping[0], mapping[1]);
        WriteWord(table.Buffer, (int)(table.Offset / sizeof(uint)) + 3, (released ? 1u << 30 : 1u << 31) | number);
        WriteWord(faults.Buffer, 2, bitmapWord);
        WriteWord(faults.Buffer, 3, bitmapWords);
        unsafe
        {
            var flat = (uint*)Send(table.Buffer, Selector("contents"));
            var first = guestBase >> DeviceAddressPaging.PageBits;
            for (var page = 0u; page < guestBytes >> DeviceAddressPaging.PageBits; page++)
            {
                var slot = flat[(first + page) >> DeviceAddressFlatLayout.LeafPageBits] + (uint)((first + page) % DeviceAddressFlatLayout.LeafPages);
                flat[slot] = DeviceAddressFlatLayout.ReportedFlag | (released ? 0 : flat[slot]);
                flat[slot + DeviceAddressFlatLayout.LeafPages] = released
                    ? ((bitmapWord * 32) + number + page) | DeviceAddressFlatLayout.NoteReleased
                    : (unnamedGranulesWord * 32) + number;
            }
        }
    }

    public static void WriteWord(nint buffer, int index, uint value) =>
        Marshal.WriteInt32(Send(buffer, Selector("contents")), index * sizeof(uint), unchecked((int)value));

    public static uint[] ReadWords(nint buffer, int count)
    {
        var contents = Send(buffer, Selector("contents"));
        var words = new int[count];
        Marshal.Copy(contents, words, 0, count);
        return Array.ConvertAll(words, static word => unchecked((uint)word));
    }
}
