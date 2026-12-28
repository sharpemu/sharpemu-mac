// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The "[MEM] reach" line (SHARPEMU_LOG_MEMORY=1): what lies in the windows kept resident for programs that read through
/// pointers. Every page of them is wired, so a page the title has not mapped (any more) or never wrote takes memory for
/// nothing. pieces_mb and used_pieces_mb say what windows of 32, 16, 8, 4 and 2 MB would hold that have a mapped page, and one
/// that is not all zero.
/// </summary>
internal sealed class MetalReachCensus
{
    internal const ulong PageBytes = 0x4000;
    private static readonly int[] PieceMegabytes = [32, 16, 8, 4, 2];

    /// <summary>The windows, as offsets into the backing and sizes. They do not overlap.</summary>
    public List<(ulong Offset, ulong Size)> Windows { get; } = [];

    /// <summary>The backing of the title's mappings; bytes mapped twice are here twice.</summary>
    public List<(ulong Offset, ulong Size)> Mapped { get; } = [];

    /// <summary>Pages of the windows, those of them mapped, and those of these that hold only zeros.</summary>
    internal readonly record struct Pages(long Windows, long Mapped, long Zero, long[] Pieces, long[] UsedPieces);

    internal unsafe Pages Measure(ulong aliasBase, ulong aliasBytes)
    {
        var mapped = new bool[(aliasBytes + PageBytes - 1) / PageBytes];
        foreach (var (offset, size) in Mapped)
        {
            var end = Math.Min((offset + size + PageBytes - 1) / PageBytes, (ulong)mapped.Length);
            for (var page = offset / PageBytes; page < end; page++)
            {
                mapped[page] = true;
            }
        }

        long windowPages = 0, mappedPages = 0, zeroPages = 0;
        var pieces = Array.ConvertAll(PieceMegabytes, _ => new HashSet<ulong>());
        var usedPieces = Array.ConvertAll(PieceMegabytes, _ => new HashSet<ulong>());
        foreach (var (offset, size) in Windows)
        {
            var end = Math.Min((offset + size) / PageBytes, (ulong)mapped.Length);
            for (var page = offset / PageBytes; page < end; page++)
            {
                windowPages++;
                if (!mapped[page])
                {
                    continue;
                }

                mappedPages++;
                var bytes = (int)Math.Min(PageBytes, aliasBytes - (page * PageBytes));
                var zero = new ReadOnlySpan<byte>((void*)(aliasBase + (page * PageBytes)), bytes).IndexOfAnyExcept((byte)0) < 0;
                zeroPages += zero ? 1 : 0;
                for (var index = 0; index < PieceMegabytes.Length; index++)
                {
                    var piece = page / ((ulong)PieceMegabytes[index] << 20 >> 14);
                    pieces[index].Add(piece);
                    if (!zero)
                    {
                        usedPieces[index].Add(piece);
                    }
                }
            }
        }

        return new Pages(windowPages, mappedPages, zeroPages, Megabytes(pieces), Megabytes(usedPieces));
    }

    private static long[] Megabytes(HashSet<ulong>[] pieces) =>
        [.. pieces.Select((set, index) => (long)set.Count * PieceMegabytes[index])];

    public string Describe(ulong aliasBase, ulong aliasBytes)
    {
        var pages = Measure(aliasBase, aliasBytes);
        static long Mb(long count) => count * (long)PageBytes >> 20;
        return new StringBuilder().Append(CultureInfo.InvariantCulture,
            $"windows={Windows.Count} windows_mb={Mb(pages.Windows)} mapped_mb={Mb(pages.Mapped)} " +
            $"unmapped_mb={Mb(pages.Windows - pages.Mapped)} zero_mb={Mb(pages.Zero)} " +
            $"pieces_mb=[{string.Join(',', pages.Pieces)}] used_pieces_mb=[{string.Join(',', pages.UsedPieces)}]").ToString();
    }
}
