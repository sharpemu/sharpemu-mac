// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO.Pipes;
using System.Text.RegularExpressions;
using Microsoft.Win32.SafeHandles;
using SharpEmu.HLE.FileSystem;
using SharpEmu.HLE.FileSystem.Pkg;
using Xunit;

namespace SharpEmu.Libs.Tests.FileSystem;

// The cache of package bytes on another drive. Synthetic data only; everything lives in one temporary folder per test.
[Collection(Ps5PackageBlocksCollection.Name)]
public sealed class PackageBlockCacheTests : IDisposable
{
    private const int Segment = 512 << 10;

    private readonly string _root = Path.Combine(Path.GetTempPath(), $"sharpemu-pkgcache-{Guid.NewGuid():N}");
    private readonly ConcurrentQueue<string> _log = new();
    private readonly System.Random _random = new(4711);

    public PackageBlockCacheTests() => Directory.CreateDirectory(_root);

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private string CacheFolder => Path.Combine(_root, "cache");

    private string PackagePath => Path.Combine(_root, "drive", "game.pkg");

    private PackageBlockCache NewCache(long cap = 64L << 20, Func<PackageBlockStore.Options, PackageBlockStore.Options>? change = null, bool changeTimes = false)
    {
        var options = new PackageBlockStore.Options
        {
            Directory = CacheFolder,
            CapBytes = cap,
            SegmentBytes = Segment,
            // The volume of the build machine may be fuller than the default allows.
            FreeBytes = static _ => long.MaxValue,
            Log = _log.Enqueue,
        };
        // The folder "drive" stands for another drive. Without change times a test can put other bytes under the same identity.
        return new PackageBlockCache(
            change?.Invoke(options) ?? options, static path => path.Contains("drive") ? "slow" : "fast", changeTimes ? null : static _ => 0);
    }

    private byte[] WritePackageFile(int length)
    {
        var bytes = new byte[length];
        _random.NextBytes(bytes);
        WritePackage(bytes);
        return bytes;
    }

    private void WritePackage(byte[] bytes)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(PackagePath)!);
        File.WriteAllBytes(PackagePath, bytes);
    }

    private PackageSource OpenRaw(PackageBlockCache cache)
    {
        var source = new PackageSource(PackagePath);
        source.UseCache(cache, PackagePath);
        return source;
    }

    private static void ReadAndCheck(PackageSource source, byte[] file, long offset, int length)
    {
        var bytes = new byte[length];
        source.ReadExactAt(bytes, offset);
        Assert.True(bytes.AsSpan().SequenceEqual(file.AsSpan((int)offset, length)), $"{length} bytes at 0x{offset:X}");
    }

    // Reads the file once from its start in ranges of up to 100 KB, and returns the ranges.
    private List<(int Offset, int Length)> ReadAll(PackageSource source, byte[] file)
    {
        var random = new System.Random(5);
        var ranges = new List<(int Offset, int Length)>();
        for (var at = 0; at < file.Length;)
        {
            var length = Math.Min(random.Next(1, 100_000), file.Length - at);
            ReadAndCheck(source, file, at, length);
            ranges.Add((at, length));
            at += length;
        }

        return ranges;
    }

    // Fills the cache with the whole file and closes it.
    private (byte[] File, List<(int Offset, int Length)> Ranges) Fill(int length = 3 << 20)
    {
        var file = WritePackageFile(length);
        var cache = NewCache();
        using var source = OpenRaw(cache);
        var ranges = ReadAll(source, file);
        cache.OpenStore!.Flush();
        Assert.Equal(file.Length, cache.OpenStore.Totals.StoredBytes);
        return (file, ranges);
    }

    private string[] CacheFiles(string extension) => [.. Directory.GetFiles(CacheFolder, "*" + extension).Order()];

    private long CacheBytes() => Directory.GetFiles(CacheFolder).Sum(static path => new FileInfo(path).Length);

    private static void FlipBit(string path, long offset, int bit = 3)
    {
        using var file = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.ReadWrite);
        file.Position = offset;
        var value = file.ReadByte();
        file.Position = offset;
        file.WriteByte((byte)(value ^ (1 << bit)));
    }

    // Changes every byte between the two ends the identity covers, and nothing a look at the file shows: whoever still reads
    // the old bytes has them from the cache.
    private void RuinPackageMiddle(int length)
    {
        var written = File.GetLastWriteTimeUtc(PackagePath);
        using (var file = File.OpenWrite(PackagePath))
        {
            file.Position = 64 << 10;
            file.Write(new byte[length - (128 << 10)]);
        }

        File.SetLastWriteTimeUtc(PackagePath, written);
    }

    [Fact]
    public void RandomReadsOfAPackageGiveTheSameBytesWithTheCacheAndTheSecondSessionReadsThemThere()
    {
        var sample = Ps5PackageBlockTests.BuildSample();
        WritePackage(sample.Package);
        long storedFirst = 0;
        for (var session = 0; session < 3; session++)
        {
            var cache = NewCache();
            // One decoded block at most, so that reads go down to the file again and again, in halves and wholes.
            using var plain = Ps5PackageSource.Open(PackagePath, 1, readAhead: 0);
            using var cached = Ps5PackageSource.Open(PackagePath, 1, readAhead: 0, cache: cache);
            var node = plain.LookUp("data.bin");
            var random = new System.Random(session);
            for (var round = 0; round < 400; round++)
            {
                var offset = random.Next(sample.Data.Length);
                var length = random.Next(1, Math.Min(300_000, sample.Data.Length - offset) + 1);
                var expected = new byte[length];
                var actual = new byte[length];
                Assert.Equal(length, plain.Read(node, (ulong)offset, expected));
                Assert.Equal(length, cached.Read(node, (ulong)offset, actual));
                Assert.True(expected.AsSpan().SequenceEqual(actual), $"{length} bytes at 0x{offset:X}, session {session}");
                Assert.True(expected.AsSpan().SequenceEqual(sample.Data.AsSpan(offset, length)));
            }

            cache.OpenStore!.Flush();
            var totals = cache.OpenStore.Totals;
            Assert.True(totals.Hits > 0);
            Assert.Equal(0, totals.BadChecksums);
            if (session == 0)
            {
                storedFirst = totals.StoredBytes;
                Assert.True(storedFirst > 0);
            }
            else
            {
                Assert.Equal((0, 0), (totals.Misses, totals.StoredBytes));
            }
        }
    }

    [Fact]
    public void TheSecondSessionDoesNotReadTheFile()
    {
        var (file, ranges) = Fill();
        RuinPackageMiddle(file.Length);
        var cache = NewCache();
        using var source = OpenRaw(cache);
        foreach (var (offset, length) in ranges)
        {
            ReadAndCheck(source, file, offset, length);
        }

        Assert.Equal((ranges.Count, 0, file.Length), (cache.OpenStore!.Totals.Hits, cache.OpenStore.Totals.Misses, cache.OpenStore.Totals.HitBytes));
        // Any other range too: across entries, and inside one.
        for (var round = 0; round < 300; round++)
        {
            var offset = _random.Next(file.Length);
            ReadAndCheck(source, file, offset, _random.Next(1, Math.Min(400_000, file.Length - offset) + 1));
        }

        Assert.Equal((0, 0), (cache.OpenStore.Totals.Misses, cache.OpenStore.Totals.BadChecksums));
    }

    [Fact]
    public void ARangeTheCacheHoldsInPartIsCompletedFromTheFile()
    {
        var file = WritePackageFile(1 << 20);
        var cache = NewCache();
        using var source = OpenRaw(cache);
        ReadAndCheck(source, file, 200_000, 50_000);
        cache.OpenStore!.Flush();
        ReadAndCheck(source, file, 200_000, 90_000);
        cache.OpenStore.Flush();
        Assert.Equal((0, 2, 50_000, 90_000), (cache.OpenStore.Totals.Hits, cache.OpenStore.Totals.Misses, cache.OpenStore.Totals.HitBytes, cache.OpenStore.Totals.StoredBytes));
        ReadAndCheck(source, file, 200_000, 90_000);
        ReadAndCheck(source, file, 240_000, 20_000);
        Assert.Equal(2, cache.OpenStore.Totals.Hits);
    }

    [Theory]
    [InlineData("size")]
    [InlineData("time")]
    [InlineData("header")]
    [InlineData("end")]
    public void AChangedPackageDoesNotHit(string what)
    {
        var (file, ranges) = Fill();
        var written = File.GetLastWriteTimeUtc(PackagePath);
        // The new file differs everywhere, so old bytes would show.
        var changed = (byte[])file.Clone();
        _random.NextBytes(changed.AsSpan(64 << 10, changed.Length - (128 << 10)));
        switch (what)
        {
            case "size":
                changed = [.. changed.AsSpan(0, 64 << 10), .. new byte[1], .. changed.AsSpan(64 << 10)];
                break;
            case "time":
                written = written.AddSeconds(2);
                break;
            case "header":
                changed[100] ^= 1;
                break;
            case "end":
                changed[^100] ^= 1;
                break;
        }

        File.WriteAllBytes(PackagePath, changed);
        File.SetLastWriteTimeUtc(PackagePath, written);
        var cache = NewCache();
        using var source = OpenRaw(cache);
        foreach (var (offset, length) in ranges)
        {
            ReadAndCheck(source, changed, offset, length);
        }

        Assert.Equal((0, ranges.Count), (cache.OpenStore!.Totals.Hits, cache.OpenStore.Totals.Misses));
    }

    [Fact]
    public void AFlippedBitInTheDataIsFoundAndTheBytesReadAgain()
    {
        var (file, ranges) = Fill();
        // One in each data file, at a place of its own.
        var damaged = CacheFiles(".seg");
        Assert.True(damaged.Length > 3);
        foreach (var path in damaged)
        {
            FlipBit(path, _random.NextInt64(new FileInfo(path).Length), _random.Next(8));
        }

        var cache = NewCache();
        using (var source = OpenRaw(cache))
        {
            foreach (var (offset, length) in ranges)
            {
                ReadAndCheck(source, file, offset, length);
            }

            var store = cache.OpenStore!;
            store.Flush();
            Assert.Equal((damaged.Length, damaged.Length), (store.Totals.BadChecksums, store.Totals.Misses));
            Assert.Single(_log, static line => line.Contains("are damaged"));
            Assert.True(store.Totals.StoredBytes > 0);
        }

        // The good copies are found before the damaged ones, which are still in the files.
        using var again = OpenRaw(cache);
        foreach (var (offset, length) in ranges)
        {
            ReadAndCheck(again, file, offset, length);
        }

        Assert.Equal((ranges.Count, 0), (cache.OpenStore!.Totals.Hits, cache.OpenStore.Totals.BadChecksums));
    }

    [Fact]
    public void BytesOfAnotherPlaceDoNotPassForTheRightOnes()
    {
        var file = WritePackageFile(1 << 20);
        var cache = NewCache();
        using (var source = OpenRaw(cache))
        {
            ReadAndCheck(source, file, 100_000, 5000);
            ReadAndCheck(source, file, 300_000, 5000);
            cache.OpenStore!.Flush();
        }

        // Two whole ranges change places.
        var path = Assert.Single(CacheFiles(".seg"));
        var data = File.ReadAllBytes(path);
        File.WriteAllBytes(path, [.. data[5000..], .. data[..5000]]);
        using var second = OpenRaw(cache);
        ReadAndCheck(second, file, 100_000, 5000);
        ReadAndCheck(second, file, 300_000, 5000);
        Assert.Equal(2, cache.OpenStore!.Totals.BadChecksums);

        // The same bytes under another package's name.
        var bytes = file.AsSpan(0, 100);
        Assert.NotEqual(PackageBlockStore.DataChecksum(1, 8, bytes), PackageBlockStore.DataChecksum(2, 8, bytes));
        Assert.NotEqual(PackageBlockStore.DataChecksum(1, 8, bytes), PackageBlockStore.DataChecksum(1, 9, bytes));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(20)]
    [InlineData(47)]
    [InlineData(48)]
    [InlineData(1000)]
    public void ATornIndexLosesOnlyItsEnd(int cut)
    {
        var (file, ranges) = Fill();
        var index = CacheFiles(".idx")[^1];
        var length = new FileInfo(index).Length;
        using (var stream = File.OpenWrite(index))
        {
            stream.SetLength(length - Math.Min(cut, length - 1));
        }

        CheckAfterDamage(file, ranges, minimumHits: ranges.Count - (int)(length / 48));
    }

    // What a crash leaves when the last writes reached the drive only in part, and zeros or nothing where the rest should be.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATornDataFileLosesOnlyItsEnd(bool zeros)
    {
        var (file, ranges) = Fill();
        foreach (var path in CacheFiles(".seg"))
        {
            using var stream = File.OpenWrite(path);
            var length = stream.Length;
            stream.SetLength(length - Math.Min(length, 120_000));
            if (zeros)
            {
                stream.SetLength(length);
            }
        }

        CheckAfterDamage(file, ranges, minimumHits: 1);
    }

    // Every field of an index entry, its checksum included.
    [Fact]
    public void AFlippedBitInTheIndexDropsThatEntry()
    {
        var (file, ranges) = Fill();
        var index = CacheFiles(".idx")[0];
        var original = Directory.GetFiles(CacheFolder).ToDictionary(static path => path, File.ReadAllBytes);
        for (var at = 0; at < PackageBlockStore.IndexEntryBytes; at++)
        {
            Directory.Delete(CacheFolder, recursive: true);
            Directory.CreateDirectory(CacheFolder);
            foreach (var (path, bytes) in original)
            {
                File.WriteAllBytes(path, bytes);
            }

            FlipBit(index, PackageBlockStore.IndexEntryBytes + at, at % 8);
            var cache = NewCache();
            using var source = OpenRaw(cache);
            Assert.Equal(1, cache.OpenStore!.Totals.BadChecksums);
            foreach (var (offset, length) in ranges.Take(4))
            {
                ReadAndCheck(source, file, offset, length);
            }

            Assert.Equal((3, 1), (cache.OpenStore.Totals.Hits, cache.OpenStore.Totals.Misses));
        }
    }

    private void CheckAfterDamage(byte[] file, List<(int Offset, int Length)> ranges, int minimumHits)
    {
        // Three sessions: the first finds the damage and fills the gaps, behind the place where the last write was torn.
        for (var session = 0; session < 3; session++)
        {
            var cache = NewCache();
            using var source = OpenRaw(cache);
            foreach (var (offset, length) in ranges)
            {
                ReadAndCheck(source, file, offset, length);
            }

            cache.OpenStore!.Flush();
            var totals = cache.OpenStore.Totals;
            if (session == 0)
            {
                Assert.InRange(totals.Hits, minimumHits, ranges.Count - 1);
                Assert.True(totals.StoredBytes > 0);
            }
            else
            {
                Assert.Equal((ranges.Count, 0), (totals.Hits, totals.Misses));
            }
        }
    }

    // The folder as a process that was killed leaves it: nobody closed anything.
    [Fact]
    public void AFolderNobodyClosedOpens()
    {
        var file = WritePackageFile(3 << 20);
        var cache = NewCache();
        using var source = OpenRaw(cache);
        var ranges = ReadAll(source, file);
        cache.OpenStore!.Flush();

        var copy = Path.Combine(_root, "copy");
        Directory.CreateDirectory(copy);
        foreach (var path in Directory.GetFiles(CacheFolder).Where(static path => Path.GetFileName(path) != "lock"))
        {
            File.Copy(path, Path.Combine(copy, Path.GetFileName(path)));
        }

        // Halves of segments that were being made or removed, and files that are none of the cache's.
        File.WriteAllBytes(Path.Combine(copy, "00000900.seg"), new byte[100]);
        File.WriteAllBytes(Path.Combine(copy, "00000901.idx"), new byte[48]);
        File.WriteAllBytes(Path.Combine(copy, "holiday.seg"), new byte[100]);
        var second = NewCache(change: options => options with { Directory = copy });
        using var again = OpenRaw(second);
        foreach (var (offset, length) in ranges)
        {
            ReadAndCheck(again, file, offset, length);
        }

        Assert.Equal((ranges.Count, 0), (second.OpenStore!.Totals.Hits, second.OpenStore.Totals.Misses));
        Assert.False(File.Exists(Path.Combine(copy, "00000900.seg")));
        Assert.False(File.Exists(Path.Combine(copy, "00000901.idx")));
        Assert.True(File.Exists(Path.Combine(copy, "holiday.seg")));
    }

    [Fact]
    public void TheCapHoldsAndTheSegmentUnusedForTheLongestGoes()
    {
        const long Cap = 4 * Segment;
        var file = WritePackageFile(6 << 20);
        var cache = NewCache(Cap);
        using (var source = OpenRaw(cache))
        {
            for (var at = 0; at < file.Length; at += 50_000)
            {
                ReadAndCheck(source, file, at, Math.Min(50_000, file.Length - at));
                cache.OpenStore!.Flush();
                Assert.InRange(CacheBytes(), 1, Cap);
                Assert.Equal(CacheBytes(), cache.OpenStore.TotalBytes);
                // The first range stays in use, so its segment stays although it is the oldest.
                ReadAndCheck(source, file, 0, 50_000);
            }

            var totals = cache.OpenStore!.Totals;
            Assert.Equal(file.Length, totals.StoredBytes);
            Assert.InRange(totals.EvictedBytes, file.Length - Cap, file.Length);
            Assert.InRange(CacheFiles(".seg").Length, 2, 5);
        }

        // The order outlives the session, and a smaller cap is met when the folder opens.
        var smaller = NewCache(2 * Segment);
        using var next = OpenRaw(smaller);
        Assert.InRange(CacheBytes(), 1, 2 * Segment);
        var hits = smaller.OpenStore!.Totals.Hits;
        ReadAndCheck(next, file, 0, 50_000);
        Assert.Equal(hits + 1, smaller.OpenStore.Totals.Hits);
        ReadAndCheck(next, file, file.Length / 2, 50_000);
        Assert.Equal(hits + 1, smaller.OpenStore.Totals.Hits);
    }

    [Fact]
    public void LittleFreeSpaceStopsTheGrowthOnceAndLoudly()
    {
        var free = 41L << 30;
        var file = WritePackageFile(100 << 20);
        var cache = NewCache(256L << 20, options => options with { SegmentBytes = 16 << 20, FreeBytes = _ => Volatile.Read(ref free) });
        using (var source = OpenRaw(cache))
        {
            ReadAndCheck(source, file, 0, 200_000);
            cache.OpenStore!.Flush();
            Volatile.Write(ref free, 39L << 30);
            for (var at = 0; at < file.Length; at += 1 << 20)
            {
                ReadAndCheck(source, file, at, 1 << 20);
                cache.OpenStore.Flush();
            }

            // It looks again every 64 MB.
            Assert.InRange(CacheBytes(), 60L << 20, 70L << 20);
            Assert.True(cache.OpenStore.Totals.DroppedWrites > 0);
            Assert.Contains("only 39.0 GB are free", Assert.Single(_log, static line => line.Contains("stops growing")));
            var hits = cache.OpenStore.Totals.Hits;
            ReadAndCheck(source, file, 0, 1 << 20);
            Assert.Equal(hits + 1, cache.OpenStore.Totals.Hits);
        }

        // A session that starts with too little stores nothing at all.
        var size = CacheBytes();
        using var next = OpenRaw(cache);
        ReadAndCheck(next, file, 0, 1 << 20);
        ReadAndCheck(next, file, 90 << 20, 1 << 20);
        cache.OpenStore!.Flush();
        Assert.Equal((1, 0), (cache.OpenStore.Totals.Hits, cache.OpenStore.Totals.StoredBytes));
        Assert.Equal(size, CacheBytes());
        Assert.Equal(2, _log.Count(static line => line.Contains("stops growing")));
    }

    [Fact]
    public void AWriteThatFailsStopsTheGrowthAndNotTheReads()
    {
        var file = WritePackageFile(1 << 20);
        var cache = NewCache(change: static options => options with { FreeBytes = static _ => throw new IOException("gone") });
        using var source = OpenRaw(cache);
        ReadAll(source, file);
        cache.OpenStore!.Flush();
        ReadAll(source, file);
        Assert.Equal(0, cache.OpenStore.Totals.StoredBytes);
        Assert.Contains("gone", Assert.Single(_log, static line => line.Contains("stops growing")));
    }

    // The writer stands still: the reads go on, and what the queue cannot take is dropped.
    [Fact]
    public void AFullQueueDropsWritesInsteadOfHoldingReads()
    {
        using var gate = new ManualResetEventSlim();
        var file = WritePackageFile(2 << 20);
        var cache = NewCache(change: options => options with
        {
            QueueBytes = 300_000,
            FreeBytes = _ =>
            {
                gate.Wait();
                return long.MaxValue;
            },
        });
        using var source = OpenRaw(cache);
        for (var at = 0; at < file.Length; at += 1 << 16)
        {
            ReadAndCheck(source, file, at, 1 << 16);
        }

        Assert.Equal((0, 28), (cache.OpenStore!.Totals.StoredBytes, cache.OpenStore.Totals.DroppedWrites));
        gate.Set();
        cache.OpenStore.Flush();
        Assert.Equal(4 << 16, cache.OpenStore.Totals.StoredBytes);
        ReadAndCheck(source, file, 0, 4 << 16);
        Assert.Equal(1, cache.OpenStore.Totals.Hits);
    }

    // The tables of a large package come in reads far longer than the queue, at every start.
    [Fact]
    public void ALongReadIsKeptWhole()
    {
        var file = WritePackageFile(8 << 20);
        var cache = NewCache(change: static options => options with { QueueBytes = 300_000 });
        using var source = OpenRaw(cache);
        ReadAndCheck(source, file, 0, file.Length);
        cache.OpenStore!.Flush();
        Assert.Equal((file.Length, 0), (cache.OpenStore.Totals.StoredBytes, cache.OpenStore.Totals.DroppedWrites));
        ReadAndCheck(source, file, 0, file.Length);
        Assert.Equal(1, cache.OpenStore.Totals.Hits);
    }

    // Many readers of one package, with a cache that holds all of it or evicts all the time.
    [Theory]
    [InlineData(64L << 20)]
    [InlineData(2L * Segment)]
    public void ManyThreadsReadTheRightBytes(long cap)
    {
        var file = WritePackageFile(5 << 20);
        for (var session = 0; session < 2; session++)
        {
            var cache = NewCache(cap);
            using var source = OpenRaw(cache);
            Parallel.For(0, 12, new ParallelOptions { MaxDegreeOfParallelism = 12 }, worker =>
            {
                var random = new System.Random(worker);
                for (var round = 0; round < 400; round++)
                {
                    // Few distinct places, so that many reads want the same ones.
                    var offset = random.Next(file.Length >> 14) << 14;
                    ReadAndCheck(source, file, offset, random.Next(1, Math.Min(150_000, file.Length - offset) + 1));
                }
            });
            cache.OpenStore!.Flush();
            Assert.Equal(0, cache.OpenStore.Totals.BadChecksums);
            Assert.True(cache.OpenStore.Totals.Hits > 0);
            Assert.InRange(CacheBytes(), 1, cap);
        }
    }

    [Fact]
    public void WhileAnotherProcessHoldsTheFolderThePackageIsReadWithoutTheCache()
    {
        const string Perl = "/usr/bin/perl";
        if (!File.Exists(Perl))
        {
            return;
        }

        var file = WritePackageFile(1 << 20);
        Directory.CreateDirectory(CacheFolder);
        var start = new ProcessStartInfo(Perl) { RedirectStandardInput = true, RedirectStandardOutput = true };
        foreach (var argument in new[] { "-e", "open(F, '>>', $ARGV[0]) and flock(F, 2) and syswrite(STDOUT, \"locked\\n\"); <STDIN>;", Path.Combine(CacheFolder, "lock") })
        {
            start.ArgumentList.Add(argument);
        }

        using (var other = Process.Start(start)!)
        {
            Assert.Equal("locked", other.StandardOutput.ReadLine());
            var refused = NewCache();
            using var source = OpenRaw(refused);
            Assert.Null(refused.OpenStore);
            Assert.Contains("in use by another process", Assert.Single(_log));
            ReadAll(source, file);
            other.StandardInput.Close();
            other.WaitForExit();
        }

        var cache = NewCache();
        using var later = OpenRaw(cache);
        Assert.NotNull(cache.OpenStore);
    }

    [Fact]
    public void ASecondUserOfTheFolderRunsWithoutTheCache()
    {
        var file = WritePackageFile(1 << 20);
        var cache = NewCache();
        var other = NewCache();
        using (var source = OpenRaw(cache))
        {
            using var second = OpenRaw(other);
            Assert.Null(other.OpenStore);
            Assert.Contains("in use by another process", Assert.Single(_log, static line => line.Contains("[WARN]")));
            ReadAll(source, file);
            ReadAll(second, file);
            // It said so once, and does not try again.
            using var third = OpenRaw(other);
            Assert.Single(_log, static line => line.Contains("[WARN]"));
        }

        using var later = OpenRaw(NewCache());
        ReadAll(later, file);
        Assert.Single(_log, static line => line.Contains("[WARN]"));
    }

    // A game, its patch and its add-ons share the folder; it closes with the last of them.
    [Fact]
    public void PackagesOpenedTogetherShareTheCache()
    {
        var file = WritePackageFile(1 << 20);
        var otherPath = Path.Combine(_root, "drive", "other.pkg");
        var otherFile = file.Reverse().ToArray();
        File.WriteAllBytes(otherPath, otherFile);
        var cache = NewCache();
        var source = OpenRaw(cache);
        using (var other = new PackageSource(otherPath))
        {
            other.UseCache(cache, otherPath);
            ReadAll(source, file);
            source.Dispose();
            source.Dispose();
            Assert.NotNull(cache.OpenStore);
            var ranges = ReadAll(other, otherFile);
            cache.OpenStore.Flush();
            Assert.Equal((0, 2 * file.Length), (cache.OpenStore.Totals.Hits, cache.OpenStore.Totals.StoredBytes));
            foreach (var (offset, length) in ranges)
            {
                ReadAndCheck(other, otherFile, offset, length);
            }

            Assert.Equal(ranges.Count, cache.OpenStore.Totals.Hits);
        }

        Assert.Null(cache.OpenStore);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("0")]
    [InlineData("-5")]
    [InlineData("5000")]
    [InlineData("nan")]
    [InlineData("many")]
    public void WithoutASizeThereIsNoCache(string? setting)
    {
        Assert.Null(PackageBlockCache.FromSetting(setting, CacheFolder, _log.Enqueue));
        Assert.Equal(setting is null or "" or "0" ? 0 : 1, _log.Count);
        Assert.False(Directory.Exists(CacheFolder));
    }

    [Fact]
    public void ASizeAloneCreatesNothingAndAPackageOnTheSameVolumeStaysOut()
    {
        var cache = PackageBlockCache.FromSetting("40", CacheFolder, _log.Enqueue);
        Assert.NotNull(cache);
        Assert.Empty(_log);
        var file = WritePackageFile(1 << 20);
        using var source = OpenRaw(cache);
        ReadAll(source, file);
        Assert.Contains("is on the volume of the cache", Assert.Single(_log));
        Assert.Null(cache.OpenStore);
        Assert.False(Directory.Exists(CacheFolder));
    }

    [Fact]
    public void VolumesAreToldApart()
    {
        Assert.NotNull(HostVolumes.Of(_root));
        Assert.Equal(HostVolumes.Of(_root), HostVolumes.Of(Path.Combine(_root, "not", "there")));
        if (OperatingSystem.IsMacOS())
        {
            Assert.NotEqual(HostVolumes.Of(_root), HostVolumes.Of("/dev"));
        }
    }

    [Fact]
    public void TheLogTellsWhatTheCacheDoes()
    {
        var file = WritePackageFile(1 << 20);
        var cache = NewCache(change: static options => options with { ReportInterval = TimeSpan.FromMilliseconds(20) });
        using (var source = OpenRaw(cache))
        {
            ReadAndCheck(source, file, 0, 1 << 20);
            cache.OpenStore!.Flush();
            Assert.True(SpinWait.SpinUntil(() => _log.Any(static line => line.Contains(" hits=0 misses=1 ")), TimeSpan.FromSeconds(20)));
            // Nothing happens: nothing is logged.
            Thread.Sleep(500);
            var lines = _log.Count;
            Thread.Sleep(200);
            Assert.Equal(lines, _log.Count);
            ReadAndCheck(source, file, 0, 1 << 20);
        }

        const string Numbers = " hits=1 misses=1 hit_mb=1.0 stored_mb=1.0 dropped_writes=0 evicted_mb=0.0 bad_checksums=0 wrong=0 size_mb=1";
        Assert.Equal("[PKG][CACHE] total" + Numbers, _log.Last());
        Assert.All(_log.Skip(1), static line => Assert.Matches(new Regex(@"^\[PKG\]\[CACHE\]( total)? hits=\d+ misses=\d+ hit_mb="), line));
    }

    // Through the door the runtime uses, for both kinds of package.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AMountedPackageIsReadThroughTheCache(bool ps4)
    {
        WritePackage(ps4 ? PkgZarConverterTests.BuildPs4() : Ps5PackageBlockTests.BuildSample().Package);
        Dictionary<string, byte[]> expected;
        using (var plain = App0SourceFactory.Open(PackagePath))
        {
            expected = ReadTree(plain);
        }

        var cache = NewCache();
        for (var session = 0; session < 2; session++)
        {
            using var source = App0SourceFactory.OpenPatched(PackagePath, out _, cache);
            var actual = ReadTree(source);
            Assert.Equal(expected.Keys.Order(), actual.Keys.Order());
            Assert.All(expected, pair => Assert.True(pair.Value.AsSpan().SequenceEqual(actual[pair.Key]), pair.Key));
            cache.OpenStore!.Flush();
            Assert.Equal(session == 0, cache.OpenStore.Totals.StoredBytes > 0);
            Assert.Equal(session == 0, cache.OpenStore.Totals.Misses > 0);
        }
    }

    // A damaged copy of a package leaves its bytes in the cache, tables included. The good copy that takes its place, with the
    // write time of the first as cp -p and Finder leave it, has a later change time and starts anew.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AGoodCopyInPlaceOfADamagedOneIsReadRight(bool ps4)
    {
        var good = ps4 ? PkgZarConverterTests.BuildPs4() : Ps5PackageBlockTests.BuildSample().Package;
        var expected = TreeOf(good);
        const int Ends = 64 << 10;
        const int Steps = 12;
        var step = (good.Length - 2 * Ends) / Steps;
        var wrong = 0;
        for (var i = 0; i < Steps; i++)
        {
            var damaged = (byte[])good.Clone();
            damaged.AsSpan(Ends + i * step, step).Clear();
            WriteDated(damaged);
            wrong += TryReadTree(NewCache(changeTimes: true), expected, out _) is null ? 0 : 1;
            WriteDated(good);
            Assert.Null(TryReadTree(NewCache(changeTimes: true), expected, out _));
        }

        Assert.True(wrong > Steps / 2, $"{wrong} of {Steps} damaged copies were noticed");
    }

    // The same without a change time to tell them apart: what does not decode is read again from the package, at once, and the
    // sessions after that find the right bytes. Not all damage shows that way: Kraken decodes a changed literal, and a block
    // stored as it is decodes always. So the test looks for places where it does.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void WhatTheCacheHoldsAndDoesNotDecodeIsReadAgain(bool ps4)
    {
        var good = ps4 ? PkgZarConverterTests.BuildPs4() : Ps5PackageBlockTests.BuildSample().Package;
        var expected = TreeOf(good);
        var tried = 0;
        for (var at = 64 << 10; at < good.Length - (68 << 10) && tried < 6; at += 4096)
        {
            var damaged = (byte[])good.Clone();
            damaged.AsSpan(at, 4096).Clear();
            WriteDated(damaged);
            if (TryReadTree(null, expected, out _) is not InvalidDataException)
            {
                continue;
            }

            tried++;
            CheckHealing(good, damaged, expected);
            Directory.Delete(CacheFolder, recursive: true);
        }

        Assert.True(tried > 0, "no damage was noticed");
    }

    private void CheckHealing(byte[] good, byte[] damaged, Dictionary<string, byte[]> expected)
    {
        WriteDated(damaged);
        Assert.IsType<InvalidDataException>(TryReadTree(NewCache(), expected, out _));
        WriteDated(good);
        Assert.Null(TryReadTree(NewCache(), expected, out var healing));
        Assert.True(healing.WrongRanges > 0);
        Assert.Null(TryReadTree(NewCache(), expected, out var after));
        // Misses there may be: a wrong range goes as a whole, with bytes nobody has read again.
        Assert.Equal(0, after.WrongRanges);
    }

    [Fact]
    public void TablesTheCacheHoldsWrongAreReadAgain()
    {
        var good = Ps5PackageBlockTests.BuildSample().Package;
        var expected = TreeOf(good);
        // The start is part of the identity; so the wrong bytes are put into the cache, under the name the good file has.
        WriteDated(good);
        var cache = NewCache();
        using (var raw = OpenRaw(cache))
        {
            var name = cache.OpenStore!.Package(raw.Identity(static _ => 0));
            cache.OpenStore.Store(name, 0, new byte[16 << 10]);
            cache.OpenStore.Flush();
        }

        Assert.Null(TryReadTree(NewCache(), expected, out var healing));
        Assert.True(healing.WrongRanges > 0);
        Assert.Null(TryReadTree(NewCache(), expected, out var after));
        Assert.Equal((0, 0), (after.WrongRanges, after.Misses));
    }

    [Fact]
    public void DroppedRangesStayAwayAndTheirNeighboursStay()
    {
        PackageBlockStore Open() => PackageBlockStore.TryOpen(new PackageBlockStore.Options
        {
            Directory = CacheFolder,
            CapBytes = 64L << 20,
            SegmentBytes = Segment,
            FreeBytes = static _ => long.MaxValue,
            Log = _log.Enqueue,
        })!;
        var bytes = new byte[300_000];
        _random.NextBytes(bytes);
        bool Holds(PackageBlockStore store, int from, int length)
        {
            var read = new byte[length];
            return store.Read(store.Package(7), from, read) == length && read.AsSpan().SequenceEqual(bytes.AsSpan(from, length));
        }

        using (var store = Open())
        {
            var package = store.Package(7);
            // [0, 100,000), [100,000, 200,000), [200,000, 300,000), one over the first two, and another package's.
            for (var at = 0; at < bytes.Length; at += 100_000)
            {
                store.Store(package, at, bytes.AsSpan(at, 100_000));
            }

            store.Flush();
            store.Store(package, 50_000, bytes.AsSpan(50_000, 100_001));
            store.Store(store.Package(8), 100_000, bytes.AsSpan(100_000, 100_000));
            store.Drop(package, 199_999, 1);
            store.Drop(package, 100_000, 1);
            store.Flush();
            Assert.Equal(2, store.Totals.WrongRanges);
        }

        using (var store = Open())
        {
            Assert.True(Holds(store, 0, 100_000));
            Assert.True(Holds(store, 200_000, 100_000));
            Assert.Equal(0, store.Read(store.Package(7), 100_000, new byte[10]));
            Assert.Equal(100_000, store.Read(store.Package(8), 100_000, new byte[100_000]));
            // What is stored after a drop stays.
            store.Drop(store.Package(7), 100_000, 100_000);
            store.Store(store.Package(7), 100_000, bytes.AsSpan(100_000, 100_000));
            store.Flush();
            Assert.True(Holds(store, 100_000, 100_000));
        }

        // The two dropped first are still in the index and are dropped once more here: that must not bring them back.
        using (var store = Open())
        {
            Assert.True(Holds(store, 0, 300_000));
            store.Drop(store.Package(7), 100_000, 100_000);
            store.Flush();
        }

        using (var store = Open())
        {
            Assert.Equal(0, store.Read(store.Package(7), 100_000, new byte[10]));
        }
    }

    // .NET reads a handle whose pread fails with ENXIO (a drive that is gone) or ESPIPE with read(), which ignores the offset. A
    // pipe is the one of the two a test can have.
    [Fact]
    public void AReadThatTheFileCannotPlaceFails()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        using var pipe = new AnonymousPipeServerStream(PipeDirection.In);
        using var writer = new AnonymousPipeClientStream(PipeDirection.Out, pipe.ClientSafePipeHandle);
        writer.Write(new byte[4096]);
        using var source = new PackageSource(new SafeFileHandle(pipe.SafePipeHandle.DangerousGetHandle(), ownsHandle: false), 1 << 20);
        Assert.Throws<IOException>(() => source.ReadBytes(1024, 4096));
    }

    private Dictionary<string, byte[]> TreeOf(byte[] package)
    {
        WriteDated(package);
        using var source = App0SourceFactory.Open(PackagePath);
        return ReadTree(source);
    }

    // The package, always with the same write time.
    private void WriteDated(byte[] bytes)
    {
        WritePackage(bytes);
        File.SetLastWriteTimeUtc(PackagePath, new DateTime(2025, 1, 1, 0, 0, 0, DateTimeKind.Utc));
    }

    // Reads the mounted package through the cache. Null when everything is right.
    private Exception? TryReadTree(PackageBlockCache? cache, Dictionary<string, byte[]> expected, out PackageBlockStore.Counters totals)
    {
        totals = default;
        try
        {
            using var source = App0SourceFactory.OpenPatched(PackagePath, out _, cache);
            var store = cache?.OpenStore;
            try
            {
                var actual = ReadTree(source);
                Assert.Equal(expected.Keys.Order(), actual.Keys.Order());
                return expected.All(pair => pair.Value.AsSpan().SequenceEqual(actual[pair.Key])) ? null : new Exception("wrong bytes");
            }
            finally
            {
                store?.Flush();
                totals = store?.Totals ?? default;
            }
        }
        catch (InvalidDataException exception)
        {
            return exception;
        }
    }

    private static Dictionary<string, byte[]> ReadTree(IApp0Source source)
    {
        var tree = new Dictionary<string, byte[]>();
        void Walk(string prefix)
        {
            foreach (var entry in source.GetEntries(source.LookUp(prefix)))
            {
                var path = prefix.Length == 0 ? entry.Name : prefix + "/" + entry.Name;
                if (entry.IsDirectory)
                {
                    Walk(path);
                    continue;
                }

                var bytes = new byte[entry.Size];
                Assert.Equal(bytes.Length, source.Read(source.LookUp(path), 0, bytes));
                tree[path] = bytes;
            }
        }

        Walk(string.Empty);
        return tree;
    }
}
