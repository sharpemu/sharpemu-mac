// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.FileSystem.Pkg;
using Xunit;

namespace SharpEmu.Libs.Tests.FileSystem;

// Tests that count the blocks a package source decodes: they share a live switch (PackageHalfBlocks), which one of them
// changes.
[CollectionDefinition(Name)]
public sealed class Ps5PackageBlocksCollection
{
    public const string Name = "Ps5PackageBlocks";
}

// Blocks of a PS5 package, and the reads that need only the first half of one. Synthetic data only.
[Collection(Ps5PackageBlocksCollection.Name)]
public sealed class Ps5PackageBlockTests
{
    private const int Half = 0x20000;

    internal sealed record Sample(byte[] Package, byte[] Data, List<PkgZarConverterTests.StoredBlock> Blocks);

    // One file of six blocks: five of two chunks whose second one goes on from the first, and one stored raw.
    internal static Sample BuildSample(bool breakSecondChunks = false)
    {
        var random = new System.Random(77);
        var data = new List<byte>();
        var blocks = new List<PkgZarConverterTests.StoredBlock>();
        for (var i = 0; i < 6; i++)
        {
            if (i == 3)
            {
                var raw = new byte[2 * Half];
                random.NextBytes(raw);
                data.AddRange(raw);
                blocks.Add(new PkgZarConverterTests.StoredBlock(raw, 1, 0));
                continue;
            }

            var block = new List<byte>();
            var first = Chunk(random, block, seed: true, delta: i % 2 == 0);
            var second = Chunk(random, block, seed: false, delta: i % 2 != 0);
            if (breakSecondChunks)
            {
                // An entropy type the decoder does not have.
                second[0] = 0x10;
            }

            data.AddRange(block);
            // Bits 1 and 5: LZ chunks. Bits 0 and 4: literals are differences to the last match. Bit 6, a restart, stays clear.
            var flags = 0x02u | 0x20u | (i % 2 == 0 ? 0x01u : 0u) | (i % 2 != 0 ? 0x10u : 0u);
            blocks.Add(new PkgZarConverterTests.StoredBlock([.. first, .. second], (uint)first.Length, flags));
        }

        var next = 0;
        var package = PkgZarConverterTests.BuildPs5([("data.bin", data.ToArray())], scramble: false,
            block => block.Length == 2 * Half ? blocks[next++] : null);
        Assert.Equal(6, next);
        return new Sample(package, data.ToArray(), blocks);
    }

    // Appends 128 KiB to the block and returns them as an LZ chunk: every match goes eight bytes back, the offset a chunk
    // starts with, so the first one of a second chunk copies from the first chunk.
    private static byte[] Chunk(System.Random random, List<byte> block, bool seed, bool delta)
    {
        var end = block.Count + Half;
        List<byte> payload = [], literals = [], commands = [], lengths = [];
        if (seed)
        {
            var bytes = new byte[8];
            random.NextBytes(bytes);
            payload.AddRange(bytes);
            block.AddRange(bytes);
        }

        void Literals(int count)
        {
            for (var i = 0; i < count; i++)
            {
                var literal = (byte)random.Next(256);
                literals.Add(literal);
                block.Add((byte)(literal + (delta ? block[^8] : 0)));
            }
        }

        while (block.Count + 300 < end)
        {
            var run = random.Next(3) == 0 ? random.Next(3, 60) : random.Next(3);
            var match = random.Next(2) == 0 ? random.Next(17, 200) : random.Next(2, 17);
            commands.Add((byte)(Math.Min(run, 3) | (Math.Min(match - 2, 15) << 2)));
            if (run > 2)
            {
                lengths.Add((byte)(run - 3));
            }

            if (match > 16)
            {
                lengths.Add((byte)(match - 17));
            }

            Literals(run);
            for (var i = 0; i < match; i++)
            {
                block.Add(block[^8]);
            }
        }

        Literals(end - block.Count);
        foreach (var stream in new[] { literals, commands, [], lengths })
        {
            payload.AddRange([(byte)(stream.Count >> 16), (byte)(stream.Count >> 8), (byte)stream.Count]);
            payload.AddRange(stream);
        }

        payload.Add(0x80);
        return [.. payload];
    }

    private static void WithSample(Sample sample, Action<Ps5PackageSource, int> action, long cacheBytes = 256L << 20)
    {
        var path = Path.Combine(Path.GetTempPath(), $"sharpemu-blocks-{Guid.NewGuid():N}.pkg");
        File.WriteAllBytes(path, sample.Package);
        try
        {
            using var source = Ps5PackageSource.Open(path, cacheBytes, readAhead: 0);
            var node = source.LookUp("data.bin");
            Assert.Equal((ulong)sample.Data.Length, source.GetFileSize(node));
            action(source, node);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static void ReadAndCheck(Ps5PackageSource source, int node, Sample sample, int offset, int length)
    {
        var bytes = new byte[length];
        Assert.Equal(length, source.Read(node, (ulong)offset, bytes));
        Assert.True(sample.Data.AsSpan(offset, length).SequenceEqual(bytes), $"{length} bytes at 0x{offset:X}");
    }

    [Fact]
    public void AReadInTheFirstHalfOfABlockLoadsOnlyThatHalf()
    {
        var sample = BuildSample();
        WithSample(sample, (source, node) =>
        {
            for (var i = 0; i < 6; i++)
            {
                var (decoded, stored) = (source.DecodedBytes, source.StoredBytes);
                var firstStored = i == 3 ? Half : (int)sample.Blocks[i].FirstChunk;
                var at = i * 2 * Half;
                ReadAndCheck(source, node, sample, at + 1000, 5000);
                ReadAndCheck(source, node, sample, at + Half - 100, 100);
                Assert.Equal(decoded + Half, source.DecodedBytes);
                Assert.Equal(stored + firstStored, source.StoredBytes);

                // The rest goes on from there: nothing is loaded or decoded twice.
                ReadAndCheck(source, node, sample, at + Half - 100, 101);
                ReadAndCheck(source, node, sample, at, 2 * Half);
                Assert.Equal(decoded + 2 * Half, source.DecodedBytes);
                Assert.Equal(stored + sample.Blocks[i].Bytes.Length, source.StoredBytes);
            }

            Assert.Equal(6, source.BuffersMade);
        });
    }

    [Fact]
    public void BlocksAskedForAheadStopAtTheHalfTheReadEndsIn()
    {
        var sample = BuildSample();
        WithSample(sample, (source, node) =>
        {
            // From the middle of block 0 into the first half of block 1.
            source.Prefetch(node, Half, (ulong)(Half + 5000));
            var expected = 3 * Half;
            Assert.True(SpinWait.SpinUntil(() => source.DecodedBytes == expected, TimeSpan.FromSeconds(20)));
            ReadAndCheck(source, node, sample, Half, Half + 5000);
            Assert.Equal(expected, source.DecodedBytes);

            // A later request for more of the block brings the rest.
            source.Prefetch(node, 2 * Half, (ulong)(Half + 1));
            Assert.True(SpinWait.SpinUntil(() => source.DecodedBytes == expected + Half, TimeSpan.FromSeconds(20)));
            ReadAndCheck(source, node, sample, 2 * Half, 2 * Half);
            Assert.Equal(expected + Half, source.DecodedBytes);
        });
    }

    [Fact]
    public void TheSwitchTurnsHalfBlocksOff()
    {
        var before = LiveSwitches.PackageHalfBlocks.Value;
        LiveSwitches.PackageHalfBlocks.SetNow(0);
        try
        {
            var sample = BuildSample();
            WithSample(sample, (source, node) =>
            {
                ReadAndCheck(source, node, sample, 1000, 5000);
                Assert.Equal(2 * Half, source.DecodedBytes);
            });
        }
        finally
        {
            LiveSwitches.PackageHalfBlocks.SetNow(before);
        }
    }

    // A broken second half fails the reads that need it, each time, and no others.
    [Fact]
    public void ABrokenSecondHalfFailsOnlyTheReadsThatNeedIt()
    {
        var sample = BuildSample(breakSecondChunks: true);
        WithSample(sample, (source, node) =>
        {
            for (var round = 0; round < 3; round++)
            {
                ReadAndCheck(source, node, sample, 500, 3000);
                Assert.Throws<InvalidDataException>(() => source.Read(node, Half, new byte[10]));
                Assert.Throws<InvalidDataException>(() => source.Read(node, 500, new byte[2 * Half - 500]));
            }
        });
    }

    // Readers and decodes ahead of the same blocks at once, with a cache that holds all of them, two, or one: a block may be
    // evicted between its halves, and while somebody still copies from it.
    [Theory]
    [InlineData(256L << 20)]
    [InlineData(4L * Half)]
    [InlineData(1L)]
    public void HalvesDecodedByManyThreadsHoldTheRightBytes(long cacheBytes)
    {
        var sample = BuildSample();
        WithSample(sample, (source, node) =>
        {
            var failures = new ConcurrentQueue<string>();
            Parallel.For(0, 8, new ParallelOptions { MaxDegreeOfParallelism = 8 }, worker =>
            {
                var random = new System.Random(worker);
                for (var round = 0; round < 250; round++)
                {
                    var offset = random.Next(sample.Data.Length);
                    var length = random.Next(1, Math.Min(round % 10 == 0 ? 3 * Half : 40_000, sample.Data.Length - offset) + 1);
                    if (random.Next(2) == 0)
                    {
                        source.Prefetch(node, (ulong)offset, (ulong)length);
                    }

                    var bytes = new byte[length];
                    if (source.Read(node, (ulong)offset, bytes) != length || !bytes.AsSpan().SequenceEqual(sample.Data.AsSpan(offset, length)))
                    {
                        failures.Enqueue($"{length} bytes at 0x{offset:X}");
                    }
                }
            });
            Assert.Empty(failures);
        }, cacheBytes);
    }
}
