// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using SharpEmu.Logging;

namespace SharpEmu.HLE.GuestMemory;

/// <summary>A run of backing bytes and what the guest allocators say it is (direct memory of a type, free, flexible).</summary>
public readonly record struct GuestBackingRegion(ulong Start, ulong Length, string Kind);

/// <summary>
/// Diagnostic (SHARPEMU_GUEST_RESIDENCY_CENSUS=1 with SHARPEMU_LOG_MEMORY=1): where the pages of the
/// guest backing are, by what owns their bytes. Each report asks the kernel which pages of the
/// canonical alias are resident, compressed or have no page at all (one mincore per slice: it
/// reads no page and faults none in; it sees the object's pages through any mapping, the GPU
/// host's included), and sorts them by the region the guest's allocators put them in
/// (<see cref="SetRegionProvider"/>) and by whether a guest view maps their chunk. With
/// SHARPEMU_GUEST_RESIDENCY_ZERO_STRIDE=N (default 16, 0 off) every N-th RESIDENT page is read
/// and counted when all zero; pages that are compressed or absent are never read, so the census
/// faults nothing in. A "[MEM] guest-residency" line per report, in MiB.
/// <para>
/// This process reads its own mapping of the backing only: never another process's memory
/// (remapping the guest's pages into a tool panicked the kernel, 2026-12-21).
/// </para>
/// </summary>
public static unsafe class GuestBackingResidencyCensus
{
    /// <summary>Page dispositions <see cref="Tally"/> takes.</summary>
    public const byte Absent = 0;
    public const byte Resident = 1;
    public const byte Compressed = 2;

    public static readonly bool Enabled =
        MemoryTelemetry.Enabled && Environment.GetEnvironmentVariable("SHARPEMU_GUEST_RESIDENCY_CENSUS") == "1";

    private static readonly int ZeroStride =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_GUEST_RESIDENCY_ZERO_STRIDE"), NumberStyles.None,
            CultureInfo.InvariantCulture, out var stride) ? stride : 16;

    private static Func<IReadOnlyList<GuestBackingRegion>>? _regions;
    private static int _registered;

    /// <summary>
    /// The guest allocators' view of the backing (the kernel: direct allocations by type, free
    /// direct memory, flexible memory used and free). Registers the report the first time.
    /// </summary>
    public static void SetRegionProvider(Func<IReadOnlyList<GuestBackingRegion>> regions)
    {
        Volatile.Write(ref _regions, regions);
        if (Enabled && Interlocked.Exchange(ref _registered, 1) == 0)
        {
            MemoryTelemetry.Register("guest-residency", Describe);
        }
    }

    /// <summary>One bucket: a region kind and whether a guest view maps the chunk.</summary>
    public sealed class Bucket
    {
        public ulong Bytes;
        public ulong Resident;
        public ulong Compressed;
        public ulong Absent;
        public ulong ZeroSampled;
        public ulong ZeroFound;

        /// <summary>The resident bytes estimated all zero from the sample.</summary>
        public ulong ResidentZeroEstimate => ZeroSampled == 0 ? 0 : (ulong)((double)Resident * ZeroFound / ZeroSampled);
    }

    /// <summary>Asks for the dispositions of the pages of backing bytes [offset, offset + size).</summary>
    public delegate bool ResidencyQuery(ulong offset, ulong size, Span<byte> pages);

    /// <summary>
    /// Sorts the pages of a backing of <paramref name="size"/> bytes by region kind and mapping:
    /// bucket "kind/mapped" or "kind/unmapped" ("other" for bytes no region names). Every
    /// <paramref name="zeroStride"/>-th resident page of a bucket is handed to
    /// <paramref name="isZero"/> (null when it could not be read).
    /// </summary>
    public static SortedDictionary<string, Bucket> Tally(
        ulong size,
        ulong pageBytes,
        ulong chunkBytes,
        IReadOnlyList<GuestBackingRegion> regions,
        ResidencyQuery query,
        Func<ulong, bool> mapped,
        Func<ulong, ulong, bool?> isZero,
        int zeroStride,
        ulong sliceBytes = 64UL << 20)
    {
        ArgumentOutOfRangeException.ThrowIfZero(pageBytes);
        var buckets = new SortedDictionary<string, Bucket>(StringComparer.Ordinal);
        var sorted = regions.Where(region => region.Length != 0 && region.Start < size).OrderBy(region => region.Start).ToList();
        sliceBytes = Math.Max(pageBytes, sliceBytes / pageBytes * pageBytes);
        var vector = new byte[sliceBytes / pageBytes];
        var regionIndex = 0;
        var sampleCounter = new Dictionary<Bucket, int>();
        (int, bool) cachedKey = default;
        Bucket? cachedBucket = null;
        for (ulong slice = 0; slice < size; slice += sliceBytes)
        {
            var length = Math.Min(sliceBytes, size - slice);
            var pages = (int)((length + pageBytes - 1) / pageBytes);
            var span = vector.AsSpan(0, pages);
            if (!query(slice, length, span))
            {
                continue;
            }

            for (var index = 0; index < pages; index++)
            {
                var offset = slice + (ulong)index * pageBytes;
                var bytes = Math.Min(pageBytes, size - offset);
                while (regionIndex < sorted.Count && sorted[regionIndex].Start + sorted[regionIndex].Length <= offset)
                {
                    regionIndex++;
                }

                var inRegion = regionIndex < sorted.Count && sorted[regionIndex].Start <= offset;
                var isMapped = chunkBytes != 0 && mapped(offset);
                var keyIndex = (inRegion ? regionIndex : -1, isMapped);
                if (cachedBucket is null || keyIndex != cachedKey)
                {
                    var kind = inRegion ? sorted[regionIndex].Kind : "other";
                    var key = isMapped ? kind + "/mapped" : kind + "/unmapped";
                    if (!buckets.TryGetValue(key, out cachedBucket))
                    {
                        cachedBucket = new Bucket();
                        buckets.Add(key, cachedBucket);
                    }

                    cachedKey = keyIndex;
                }

                var bucket = cachedBucket!;
                bucket.Bytes += bytes;
                switch (span[index])
                {
                    case Resident:
                        bucket.Resident += bytes;
                        if (zeroStride > 0)
                        {
                            sampleCounter.TryGetValue(bucket, out var count);
                            if (count % zeroStride == 0 && isZero(offset, bytes) is { } zero)
                            {
                                bucket.ZeroSampled += bytes;
                                if (zero)
                                {
                                    bucket.ZeroFound += bytes;
                                }
                            }

                            sampleCounter[bucket] = count + 1;
                        }

                        break;
                    case Compressed:
                        bucket.Compressed += bytes;
                        break;
                    default:
                        bucket.Absent += bytes;
                        break;
                }
            }
        }

        return buckets;
    }

    /// <summary>The report line for a tally.</summary>
    public static string Format(SortedDictionary<string, Bucket> buckets, long elapsedMilliseconds)
    {
        const double Mb = 1048576.0;
        var culture = CultureInfo.InvariantCulture;
        var line = new StringBuilder();
        line.Append(culture, $"ms={elapsedMilliseconds}");
        foreach (var (key, bucket) in buckets)
        {
            line.Append(culture,
                $" {key}={{mb={bucket.Bytes / Mb:F0} res={bucket.Resident / Mb:F0} compr={bucket.Compressed / Mb:F0} " +
                $"absent={bucket.Absent / Mb:F0} res_zero~={bucket.ResidentZeroEstimate / Mb:F0} " +
                $"zero_sampled={bucket.ZeroSampled / Mb:F0}}}");
        }

        return line.ToString();
    }

    private static string Describe()
    {
        if (GuestBackingForensics.Views is not { } views || Volatile.Read(ref _regions) is not { } provider)
        {
            return "no backing";
        }

        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var regions = provider();
        var buckets = Tally(
            views.Size,
            (ulong)Environment.SystemPageSize,
            views.ChunkBytes,
            regions,
            views.TryQueryAliasResidency,
            offset => views.ChunkViewCount((int)(offset / views.ChunkBytes)) > 0,
            views.TryIsAliasZero,
            ZeroStride);
        return Format(buckets, (long)System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds);
    }
}

public sealed unsafe partial class SharedBackingViews
{
    private const byte MincoreInCore = 0x1;
    private const byte MincorePagedOut = 0x20;

    [DllImport("libc", EntryPoint = "mincore", SetLastError = true)]
    private static extern int MinCore(nint address, nuint length, byte* vector);

    /// <summary>
    /// The dispositions of the pages of backing bytes [offset, offset + size) through the
    /// canonical alias (<see cref="GuestBackingResidencyCensus"/>'s codes): one mincore, which
    /// reads no page. False when the backing is gone or the query failed.
    /// </summary>
    internal bool TryQueryAliasResidency(ulong offset, ulong size, Span<byte> pages)
    {
        if (!OperatingSystem.IsMacOS() || size == 0 || offset >= Size || !TryEnterLifetimeAccess())
        {
            return false;
        }

        try
        {
            fixed (byte* vector = pages)
            {
                if (MinCore((nint)(AliasBase + offset), (nuint)Math.Min(size, Size - offset), vector) != 0)
                {
                    return false;
                }
            }

            for (var index = 0; index < pages.Length; index++)
            {
                var disposition = pages[index];
                pages[index] = (disposition & MincoreInCore) != 0 ? GuestBackingResidencyCensus.Resident
                    : (disposition & MincorePagedOut) != 0 ? GuestBackingResidencyCensus.Compressed
                    : GuestBackingResidencyCensus.Absent;
            }

            return true;
        }
        finally { ExitLifetimeAccess(); }
    }

    /// <summary>
    /// Whether the backing bytes [offset, offset + size) of a page the census just saw resident
    /// are all zero, read through the canonical alias (null: the backing is going). Only resident
    /// pages are asked about, so this faults nothing in but a page compressed since.
    /// </summary>
    internal bool? TryIsAliasZero(ulong offset, ulong size)
    {
        if (size == 0 || size > int.MaxValue || offset >= Size || !TryEnterLifetimeAccess())
        {
            return null;
        }

        try
        {
            var bytes = new ReadOnlySpan<byte>((void*)(AliasBase + offset), (int)Math.Min(size, Size - offset));
            return !bytes.ContainsAnyExcept((byte)0);
        }
        finally { ExitLifetimeAccess(); }
    }
}
