// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The worker's copy line (MetalRenderHost.WorkerCopyLines): inside a word-read scope, the words of a line a pending copy
/// writes are read from its source once and served from there, giving what each word's own read through the copy gives;
/// any later recorded write, a later copy over the line or a source that is not final takes the words back to their own
/// read.
/// </summary>
public sealed unsafe partial class MetalClearFoldingTests
{
    private const ulong LineSource = GuestBase + 0x50000;
    private const ulong LineDestination = GuestBase + 0x51000;
    private const ulong LinePeriod = 12;
    private const ulong LineWords = 200;

    private static void RecordLineCopy(Rig rig, ulong destination = LineDestination, ulong source = LineSource, ulong period = LinePeriod,
        ulong words = LineWords, uint seed = 0xB000)
    {
        var host = rig.Host;
        for (var word = 0UL; word < period; word++)
        {
            rig.WriteBacking32(source + word * sizeof(uint), seed + (uint)word);
        }

        Assert.False(host.TryCopyWordsOnHost(destination, source, period, words));
        host.NoteGuestMemoryWrite(destination, words * sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
    }

    // Every word of the copy's destination, read in one scope, in an order that crosses lines.
    private static uint[] ReadDestinationInScope(MetalRenderHost host, ulong destination = LineDestination, ulong words = LineWords)
    {
        var read = new uint[words];
        host.BeginGuestWordReads();
        try
        {
            for (var index = 0UL; index < words; index++)
            {
                var word = (index * 7) % words;
                Assert.True(host.TryReadGuestWord(destination + word * sizeof(uint), out read[word]));
            }
        }
        finally
        {
            host.EndGuestWordReads();
        }

        return read;
    }

    private static uint[] Expected(ulong period = LinePeriod, ulong words = LineWords, uint seed = 0xB000) =>
        Enumerable.Range(0, (int)words).Select(word => seed + (uint)((ulong)word % period)).ToArray();

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(0)]
    public void TheWordsAPendingCopyWritesAreServedFromItsSourceOncePerLine(int modeValue)
    {
        var mode = (MetalRenderHost.WorkerCopyLineMode)modeValue;
        if (!RequireDevice()) return;
        var saved = MetalRenderHost.WorkerCopyLines;
        MetalRenderHost.WorkerCopyLines = mode;
        try
        {
            using var rig = new Rig(Device.Value);
            var host = rig.Host;
            RecordLineCopy(rig);
            var serial = host.SubmissionSerial;

            Assert.Equal(Expected(), ReadDestinationInScope(host));
            var (hits, fills, empty, verified) = host.CopyLineCounters;
            var (reads, _, _, _) = host.CopyReadCounters;
            if (mode == MetalRenderHost.WorkerCopyLineMode.Off)
            {
                Assert.Equal((0L, 0L), (hits, fills));
                Assert.Equal((long)LineWords, reads);
            }
            else
            {
                // 800 bytes from 0x51000: four lines, one fill each, every word from its line.
                Assert.Equal(4L, fills);
                Assert.Equal(0L, empty);
                Assert.Equal((long)LineWords, hits);
                // Under verify each served word is read through the copy again.
                Assert.Equal(mode == MetalRenderHost.WorkerCopyLineMode.Verify ? hits : 0, reads);
                Assert.Equal(mode == MetalRenderHost.WorkerCopyLineMode.Verify ? hits : 0, verified);
            }

            // Nothing was committed or waited for.
            Assert.Equal(serial, host.SubmissionSerial);
            Assert.True(host.CompletedSerial < serial);
        }
        finally
        {
            MetalRenderHost.WorkerCopyLines = saved;
        }
    }

    // A write recorded after the copy over part of a line: the line is dropped (the record version moved), and the word
    // the write covers is read as its own read gives it, after waiting; the words outside it still read the copy.
    [Fact]
    public void AWriteRecordedAfterTheCopyDropsTheLine()
    {
        if (!RequireDevice()) return;
        var saved = MetalRenderHost.WorkerCopyLines;
        MetalRenderHost.WorkerCopyLines = MetalRenderHost.WorkerCopyLineMode.Verify;
        try
        {
            using var rig = new Rig(Device.Value);
            var host = rig.Host;
            RecordLineCopy(rig);
            host.BeginGuestWordReads();
            try
            {
                Assert.True(host.TryReadGuestWord(LineDestination + 4, out var first));
                Assert.Equal(0xB001u, first);
                Assert.True(host.TryReadGuestWord(LineDestination + 8, out var second));
                Assert.Equal(0xB002u, second);
                Assert.Equal(2L, host.CopyLineCounters.Hits);

                host.NoteGuestMemoryWrite(LineDestination + 0x10, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
                // The line is filled again from the records as they now stand: the later write is the latest over the
                // range, so nothing is served from a line, and the word waits as before.
                Assert.True(host.TryReadGuestWord(LineDestination + 0x20, out var waited));
                Assert.Equal(0x11111111u, waited);
                Assert.Equal(2L, host.CopyLineCounters.Hits);
                Assert.Equal(1L, host.CopyLineCounters.Empty);
            }
            finally
            {
                host.EndGuestWordReads();
            }

        }
        finally
        {
            MetalRenderHost.WorkerCopyLines = saved;
        }
    }

    // A later copy whose destination meets the line takes the line back to the per-word reads, which answer each word from
    // the newest copy over it; a copy whose source is itself the destination of an earlier pending copy (a chain, which
    // the per-word read resolves through that copy) is left to the per-word reads too.
    [Fact]
    public void ALaterCopyOverTheLineOrAChainedSourceIsLeftToEachWordsOwnRead()
    {
        if (!RequireDevice()) return;
        var saved = MetalRenderHost.WorkerCopyLines;
        MetalRenderHost.WorkerCopyLines = MetalRenderHost.WorkerCopyLineMode.Verify;
        try
        {
            // The copy from 0x51040, then a later one into 0x51080..0x510A0, inside it: the line from 0x51000 is refused and
            // its words take their own reads, here and with the line off.
            uint[] ReadOverlapped(MetalRenderHost.WorkerCopyLineMode mode, out (long Hits, long Fills, long Empty, long Verified) counters)
            {
                MetalRenderHost.WorkerCopyLines = mode;
                using var rig = new Rig(Device.Value);
                var host = rig.Host;
                RecordLineCopy(rig, LineDestination + 0x40, LineSource, LinePeriod, LineWords);
                RecordLineCopy(rig, LineDestination + 0x80, LineSource + 0x100, 4, 8, 0xC000);
                var read = ReadDestinationInScope(host, LineDestination + 0x40, LineWords);
                counters = host.CopyLineCounters;
                return read;
            }

            var reference = ReadOverlapped(MetalRenderHost.WorkerCopyLineMode.Off, out _);
            Assert.Equal(reference, ReadOverlapped(MetalRenderHost.WorkerCopyLineMode.Verify, out var overlapped));
            Assert.True(overlapped.Empty >= 1);
            Assert.Equal(overlapped.Hits, overlapped.Verified);

            using (var rig = new Rig(Device.Value))
            {
                var host = rig.Host;
                // An earlier copy writes the source of the later one.
                RecordLineCopy(rig, LineSource, LineSource + 0x2000, LinePeriod, LinePeriod, 0xE000);
                RecordLineCopy(rig);
                Assert.Equal(Expected(seed: 0xE000), ReadDestinationInScope(host));
                Assert.Equal(0L, host.CopyLineCounters.Hits);
                Assert.Equal(4L, host.CopyLineCounters.Empty);
                Assert.Equal((long)LineWords, host.CopyReadCounters.Reads);
            }
        }
        finally
        {
            MetalRenderHost.WorkerCopyLines = saved;
        }
    }

    /// <summary>
    /// SHARPEMU_BENCH_COPY_LINE_READS=&lt;passes&gt; times the worker's read of a 3 KB table a pending copy writes (Demon's
    /// Souls' copy kernel 0x2A12B35175B11703 table), word by word in one scope, over 250 live write records and 100 other
    /// pending copies, with the copy line off and on.
    /// </summary>
    [Fact]
    public void WorkerCopyLineReadCost()
    {
        if (!int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_BENCH_COPY_LINE_READS"), out var passes) || passes <= 0)
        {
            return;
        }

        if (!RequireDevice()) return;
        var saved = MetalRenderHost.WorkerCopyLines;
        try
        {
            using var rig = new Rig(Device.Value);
            var host = rig.Host;
            for (var record = 0UL; record < 250; record++)
            {
                host.NoteGuestMemoryWrite(GuestBase + 0x100000 + record * 0x100, 0x40, MetalGpuWriteOrigin.StorageBuffer);
            }

            for (var copy = 0UL; copy < 100; copy++)
            {
                RecordLineCopy(rig, GuestBase + 0x200000 + copy * 0x400, GuestBase + 0x300000 + copy * 0x100, 16, 64, 0xD000);
            }

            const ulong TableWords = 768;
            RecordLineCopy(rig, LineDestination, LineSource, 192, TableWords);
            foreach (var mode in new[] { MetalRenderHost.WorkerCopyLineMode.Off, MetalRenderHost.WorkerCopyLineMode.On,
                         MetalRenderHost.WorkerCopyLineMode.Off, MetalRenderHost.WorkerCopyLineMode.On })
            {
                MetalRenderHost.WorkerCopyLines = mode;
                for (var warm = 0; warm < 20; warm++)
                {
                    ReadDestinationInScope(host, LineDestination, TableWords);
                }

                var stopwatch = Stopwatch.StartNew();
                for (var pass = 0; pass < passes; pass++)
                {
                    ReadDestinationInScope(host, LineDestination, TableWords);
                }

                stopwatch.Stop();
                var perWord = stopwatch.Elapsed.TotalMilliseconds * 1_000_000 / passes / TableWords;
                output.WriteLine($"copy_lines={mode}: {perWord:F1} ns per word, {perWord * 4300 / 1000:F1} us per 4,300 words");
            }
        }
        finally
        {
            MetalRenderHost.WorkerCopyLines = saved;
        }
    }
}
