// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

/// <summary>
/// The flat device-address table (SHARPEMU_MSL_FLAT_ADDRESSES), which translates a guest address with two loads and no
/// search (address_flat_prelude.msl). It lies in front of the sorted ranges the address-table field points to, so a program
/// finds both by one pointer.
/// <para>
/// The top has one word for each 32 MiB of guest addresses up to 1 TiB (the console's application area ends at
/// 0xFC_0000_0000) and one for everything past it: how many words from the top's start on the leaf of those 32 MiB lies. Areas
/// with nothing mapped share an empty leaf. A leaf has one word a page: the page of GPU memory, 0 where nothing is mapped, with
/// <see cref="ReportedFlag"/> where accesses are to be reported. The leaf's second half says how for those pages, and for the
/// other mapped ones how many pages of their run are left, this one included (address_region_flat_prelude.msl).
/// </para>
/// </summary>
public static class DeviceAddressFlatLayout
{
    /// <summary>Guest pages a leaf covers, as a power of two.</summary>
    public const int LeafPageBits = 11;
    public const int LeafPages = 1 << LeafPageBits;

    /// <summary>A page word and a note for each page.</summary>
    public const int LeafWords = 2 * LeafPages;
    public const int LeafBytes = LeafWords * sizeof(uint);

    public const int GranuleShift = LeafPageBits + DeviceAddressPaging.PageBits;

    /// <summary>The leaves a guest address can name; the word after them is what every higher address reads.</summary>
    public const int Granules = 1 << (40 - GranuleShift);
    public const ulong EndPage = (ulong)Granules << LeafPageBits;

    /// <summary>Words from the top's start to the ranges: the top, padded to 64 bytes.</summary>
    public const int TopWords = Granules + 16;
    public const int TopBytes = TopWords * sizeof(uint);

    public const uint ReportedFlag = 0x8000_0000u;

    /// <summary>GPU pages a page word can name: a GPU address of 45 bits.</summary>
    public const ulong MaxGpuPage = ReportedFlag - 1;

    /// <summary>A note's bit in the feedback words.</summary>
    public const uint MaxNoteBit = 0x3FFF_FFFFu;

    /// <summary>The access counts as one to released memory (feedback word 1), not as one to unnamed memory (word 0).</summary>
    public const uint NoteReleased = 0x4000_0000u;

    /// <summary>The access sets its bit and is not counted.</summary>
    public const uint NoteUncounted = 0x8000_0000u;

    /// <summary>
    /// Writes the pages of one run that lie in a granule into its leaf. <paramref name="gpuPage"/> is the first page's, or
    /// null where an access gives nothing. <paramref name="note"/> is null where nothing is reported; otherwise the first
    /// page's note, which stays the same for the run or moves by <paramref name="noteStep"/> a page.
    /// </summary>
    public static void Fill(Span<uint> leaf, ulong granule, ulong firstPage, ulong pageCount, ulong? gpuPage, uint? note, uint noteStep)
    {
        var granuleStart = granule << LeafPageBits;
        var start = Math.Max(firstPage, granuleStart);
        var end = Math.Min(firstPage + pageCount, granuleStart + LeafPages);
        for (var page = start; page < end; page++)
        {
            var at = (int)(page - granuleStart);
            var into = page - firstPage;
            var word = gpuPage is { } target ? (uint)(target + into) : 0u;
            leaf[at] = note is null ? word : word | ReportedFlag;
            leaf[LeafPages + at] = note is { } first ? first + ((uint)into * noteStep) : (uint)Math.Min(pageCount - into, uint.MaxValue);
        }
    }
}
