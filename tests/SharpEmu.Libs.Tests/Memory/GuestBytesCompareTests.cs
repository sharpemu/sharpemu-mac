// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using SharpEmu.HLE.GuestMemory;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Libs.Tests.Memory;

public sealed class GuestBytesCompareTests
{
    private const int Page = 4096;
    private readonly ITestOutputHelper _output;

    public GuestBytesCompareTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void EqualRangesCompareEqualAtEveryLengthAndAlignment()
    {
        var left = Pattern(4 * Page + 192, seed: 7);
        var right = left.ToArray();
        foreach (var length in Lengths())
        {
            for (var offset = 0; offset < 64; offset += offset < 17 ? 1 : 15)
            {
                if (offset + length > left.Length)
                {
                    continue;
                }

                Assert.True(
                    GuestBytesCompare.Equal(left.AsSpan(offset, length), right.AsSpan(offset, length)),
                    $"length {length} offset {offset}");
            }
        }
    }

    [Fact]
    public void ZeroLengthIsEqualAndDifferentLengthsAreNot()
    {
        Assert.True(GuestBytesCompare.Equal([], []));
        Assert.True(GuestBytesCompare.Equal(ReadOnlySpan<byte>.Empty, new byte[4].AsSpan(2, 0)));
        Assert.False(GuestBytesCompare.Equal(new byte[Page], new byte[Page + 1]));
        Assert.False(GuestBytesCompare.Equal(new byte[3], new byte[2]));
    }

    // One flipped byte at every position class: first byte, last byte, both sides of each block test and of each
    // 64-byte run, every byte of the overlapping tail, each side of a 4 KiB boundary, with both spans unaligned.
    [Fact]
    public void AnySingleDifferenceIsFound()
    {
        var left = Pattern(4 * Page + 192, seed: 11);
        foreach (var length in Lengths().Where(length => length > 0))
        {
            foreach (var offset in new[] { 0, 1, 3, 8, 15, 33 })
            {
                if (offset + length > left.Length)
                {
                    continue;
                }

                foreach (var position in Positions(length))
                {
                    var right = left.ToArray();
                    right[offset + position] ^= (byte)(1 << (position & 7));
                    Assert.False(
                        GuestBytesCompare.Equal(left.AsSpan(offset, length), right.AsSpan(offset, length)),
                        $"length {length} offset {offset} position {position}");
                }
            }
        }
    }

    [Fact]
    public void MatchesSequenceEqualOnRandomRanges()
    {
        var random = new System.Random(0x5EED);
        var left = Pattern(5 * Page, seed: 3);
        for (var trial = 0; trial < 20_000; trial++)
        {
            var length = random.Next(4) switch
            {
                0 => random.Next(0, 300),
                1 => random.Next(0, 2 * Page + 130),
                _ => random.Next(0, 4 * Page + 1),
            };
            var leftOffset = random.Next(0, left.Length - length + 1);
            var rightOffset = random.Next(0, 64);
            var right = new byte[length + 64];
            left.AsSpan(leftOffset, length).CopyTo(right.AsSpan(rightOffset));
            var differences = random.Next(3);
            for (var index = 0; index < differences && length > 0; index++)
            {
                right[rightOffset + random.Next(length)] ^= (byte)random.Next(1, 256);
            }

            var x = left.AsSpan(leftOffset, length);
            var y = right.AsSpan(rightOffset, length);
            Assert.Equal(x.SequenceEqual(y), GuestBytesCompare.Equal(x, y));
            Assert.Equal(y.SequenceEqual(x), GuestBytesCompare.Equal(y, x));
        }
    }

    /// <summary>
    /// Microseconds per compare, GuestBytesCompare against SequenceEqual, at 64 B, 4 KiB, 1 MiB and 3 MiB, for equal
    /// data and a difference in the first cache line. Skipped (passes) unless SHARPEMU_COMPARE_BENCH=1; run it in the
    /// x64 process (Rosetta 2) with DOTNET_TieredCompilation=0, as the guest process pays it there.
    /// </summary>
    [Fact]
    public void Benchmark_ReportsMicrosecondsPerCompare()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_COMPARE_BENCH") != "1")
        {
            return;
        }

        _output.WriteLine(
            $"arch={RuntimeInformation.ProcessArchitecture} vector128={Vector128.IsHardwareAccelerated} " +
            $"vector256={Vector256.IsHardwareAccelerated}");
        foreach (var size in new[] { 64, 128, 256, 512, 1024, Page, 64 * 1024, 1 << 20, 3 << 20 })
        {
            var left = Pattern(size, seed: 5);
            var equal = left.ToArray();
            var early = left.ToArray();
            early[17] ^= 0x40;
            foreach (var (name, right) in new[] { ("equal", equal), ("diff@17", early) })
            {
                // Alternate the two kernels in rounds so machine load moves both alike; report the median round.
                var rounds = new List<(double Plain, double Fast)>();
                // About 8 MiB of compared bytes per round, at least 100,000 compares for the early exits.
                var iterations = name == "equal" ? Math.Max(1, (8 << 20) / size) : 100_000;
                for (var round = 0; round < 15; round++)
                {
                    var plain = Time(() => left.AsSpan().SequenceEqual(right), iterations);
                    var fast = Time(() => GuestBytesCompare.Equal(left, right), iterations);
                    if (round >= 3)
                    {
                        rounds.Add((plain, fast));
                    }
                }

                var plainUs = Median(rounds.Select(round => round.Plain));
                var fastUs = Median(rounds.Select(round => round.Fast));
                _output.WriteLine(
                    $"{size,8} B {name,-8}: SequenceEqual {plainUs,10:F4} us, GuestBytesCompare {fastUs,10:F4} us " +
                    $"({plainUs / fastUs:F2}x)");
            }
        }
    }

    private static double Time(Func<bool> compare, int iterations)
    {
        var sink = 0;
        var start = Stopwatch.GetTimestamp();
        for (var index = 0; index < iterations; index++)
        {
            sink += compare() ? 1 : 0;
        }

        var us = Stopwatch.GetElapsedTime(start).TotalMicroseconds / iterations;
        GC.KeepAlive(sink);
        return us;
    }

    private static double Median(IEnumerable<double> values)
    {
        var sorted = values.OrderBy(value => value).ToArray();
        return sorted[sorted.Length / 2];
    }

    private static IEnumerable<int> Lengths()
    {
        for (var length = 0; length <= 300; length++)
        {
            yield return length;
        }

        foreach (var near in new[] { 511, 512, 513, Page - 65, Page - 64, Page - 1, Page, Page + 1, Page + 63,
                     Page + 64, Page + 65, Page + 127, Page + 191, Page + 255, Page + 256, 2 * Page - 1, 2 * Page,
                     2 * Page + 77, 3 * Page + 255, 3 * Page + 256, 4 * Page, 4 * Page + 129 })
        {
            yield return near;
        }
    }

    private static IEnumerable<int> Positions(int length)
    {
        var positions = new SortedSet<int> { 0, length - 1, length / 2 };
        foreach (var edge in new[] { 63, 64, 65, 127, 128, 255, 256, Page - 1, Page, Page + 63, Page + 64, 2 * Page - 1,
                     2 * Page, 2 * Page + 64, 3 * Page + 64 })
        {
            positions.Add(edge);
        }

        // Every byte of the overlapping tail run and the run before it.
        for (var position = Math.Max(0, length - 130); position < length; position++)
        {
            positions.Add(position);
        }

        return positions.Where(position => position >= 0 && position < length);
    }

    private static byte[] Pattern(int length, int seed)
    {
        var bytes = new byte[length];
        new System.Random(seed).NextBytes(bytes);
        return bytes;
    }
}
