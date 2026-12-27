// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A program resolved ahead of the worker is taken when the GPU writes recorded since touch only parts of a page, or of a
/// line, it did not read (SHARPEMU_TAKE_EXACT_READS, MetalRenderHost.TakeReads.cs), and never when one touches what it read.
/// </summary>
public sealed unsafe partial class MetalClearFoldingTests
{
    private sealed class TakeReadsScope : IDisposable
    {
        private readonly int _saved = LiveSwitches.TakeExactReads.Value;

        public TakeReadsScope(int value) => LiveSwitches.TakeExactReads.SetNow(value);

        public void Dispose() => LiveSwitches.TakeExactReads.SetNow(_saved);
    }

    private static object Resolve(MetalRenderHost host, Action read)
    {
        var concurrent = (IConcurrentResolveHost)host;
        concurrent.BeginConcurrentResolve();
        try
        {
            read();
        }
        catch
        {
            concurrent.ReleaseAssumptions(concurrent.EndConcurrentResolve());
            throw;
        }

        return concurrent.EndConcurrentResolve();
    }

    private static bool TakenAfterWrite(MetalRenderHost host, object assumptions, ulong address, ulong size, bool retired = false)
    {
        host.NoteGuestMemoryWrite(address, size, MetalGpuWriteOrigin.StorageBuffer);
        if (retired) ((MetalGpuWriteRanges)GpuWritesOfHost.GetValue(host)!).Clear(ulong.MaxValue);
        var concurrent = (IConcurrentResolveHost)host;
        var taken = concurrent.IsStillCurrentAcrossDispatches(assumptions);
        Assert.Equal(taken, concurrent.StillHoldsUncounted(assumptions));
        concurrent.ReleaseAssumptions(assumptions);
        return taken;
    }

    // The two reads a draw answered from a shape makes of its vertex tables (VertexInputResolver.ReadResidentLayout): refused
    // while a store into either is pending, and one recorded after them refuses the take, pending or landed.
    [Theory]
    [InlineData(0x404UL, false)]
    [InlineData(0x2000CUL, false)]
    [InlineData(0x600UL, true)]
    public void AStoreIntoAVertexTableRefusesItsReadOrTheTake(ulong offset, bool beside)
    {
        if (!RequireDevice()) return;
        using var scope = new TakeReadsScope(1);
        static bool ReadTables(MetalRenderHost host)
        {
            Span<byte> attributes = stackalloc byte[8], buffers = stackalloc byte[32];
            return host.TryReadResidentGuestBytes(LevelBase + 0x400, attributes, clean: false) &&
                host.TryReadResidentGuestBytes(LevelBase + 0x20000, buffers, clean: false);
        }

        foreach (var retired in new[] { false, true })
        {
            using var rig = new Rig(Device.Value);
            FillLevels(rig);
            var assumptions = Resolve(rig.Host, () => Assert.True(ReadTables(rig.Host)));
            Assert.Equal(beside, TakenAfterWrite(rig.Host, assumptions, LevelBase + offset, sizeof(uint), retired));
            if (!retired)
            {
                Assert.Equal(beside, ReadTables(rig.Host));
                ((IConcurrentResolveHost)rig.Host).ReleaseAssumptions(Resolve(rig.Host, () => Assert.Equal(beside, ReadTables(rig.Host))));
            }
        }
    }

    // A word at +4 of a clean page, and one at +0x84 served from the line read with a word before it. The write is a store
    // beside them in the page (taken only with the switch on), over them, or beside them in the 64 bytes a part stands for.
    [Theory]
    [InlineData(1, 0x40UL, 0x40UL, true)]
    [InlineData(2, 0x40UL, 0x40UL, true)]
    [InlineData(0, 0x40UL, 0x40UL, false)]
    [InlineData(1, 0xC0UL, 0xF40UL, true)]
    [InlineData(1, 0x4UL, 4UL, false)]
    [InlineData(1, 0x84UL, 4UL, false)]
    [InlineData(1, 0xBCUL, 4UL, false)]
    [InlineData(1, 0x0UL, 0x1000UL, false)]
    public void AWriteBesideWhatWasReadOfAPageLeavesTheTake(int mode, ulong offset, ulong size, bool taken)
    {
        if (!RequireDevice()) return;
        using var scope = new TakeReadsScope(mode);
        foreach (var retired in new[] { false, true })
        {
            using var rig = new Rig(Device.Value);
            WriteKernelSource(rig);
            var assumptions = Resolve(rig.Host, () =>
            {
                Assert.True(rig.Host.TryReadGuestWord(KernelSource + 4, out _));
                Assert.True(rig.Host.TryReadGuestWord(KernelSource + 0x80, out _));
                Assert.True(rig.Host.TryReadGuestWord(KernelSource + 0x84, out _));
            });
            Assert.Equal(taken, TakenAfterWrite(rig.Host, assumptions, KernelSource + offset, size, retired));
            // Only a take that needed the finer test is resolved again under =verify.
            Assert.Equal(mode == 2, ((IConcurrentResolveHost)rig.Host).TakeVerifies(assumptions));
        }
    }

    // In a page a pending write owns a part of, the lines are what is answered: a word of a line read, a store beside it.
    [Theory]
    [InlineData(0x908UL, true)]
    [InlineData(0x904UL, false)]
    [InlineData(0x90CUL, false)]
    [InlineData(0x910UL, true)]
    public void AWriteBesideWhatWasReadOfALineLeavesTheTake(ulong offset, bool taken)
    {
        if (!RequireDevice()) return;
        using var scope = new TakeReadsScope(1);
        using var rig = new Rig(Device.Value);
        rig.Host.ConcurrentOwnedLines = true;
        WriteOwnedPage(rig);
        var assumptions = Resolve(rig.Host, () =>
        {
            Assert.True(rig.Host.TryReadGuestWord(OwnedPage + 0x904, out _));
            Assert.True(rig.Host.TryReadGuestWord(OwnedPage + 0x90C, out _));
        });
        Assert.Equal(taken, TakenAfterWrite(rig.Host, assumptions, OwnedPage + offset, 4));
    }

    // Another owner than a GPU write (a command-processor write not landed yet) makes the whole page owned: the re-test of
    // the answers finds it, and then asks for the parts read.
    [Theory]
    [InlineData(1, 0x100UL, true)]
    [InlineData(0, 0x100UL, false)]
    [InlineData(1, 0x0UL, false)]
    public void AnOwnerBesideWhatWasReadLeavesTheTake(int mode, ulong offset, bool taken)
    {
        if (!RequireDevice()) return;
        using var scope = new TakeReadsScope(mode);
        using var rig = new Rig(Device.Value);
        WriteKernelSource(rig);
        var assumptions = Resolve(rig.Host, () => Assert.True(rig.Host.TryReadGuestWord(KernelSource + 4, out _)));
        rig.Host.RecordCommandProcessorWrite(KernelSource + offset, new byte[8], "beside");
        var concurrent = (IConcurrentResolveHost)rig.Host;
        Assert.Equal(taken, concurrent.IsStillCurrentAcrossDispatches(assumptions));
        concurrent.ReleaseAssumptions(assumptions);
    }

    // Words read through a pending copy take their bytes from its source, the later ones from the line filled with the first:
    // a store over any of those source words refuses the take, one beside them in the source's page does not.
    [Theory]
    [InlineData(0x4UL, false)]
    [InlineData(0x8UL, false)]
    [InlineData(0x80UL, true)]
    public void AWriteOverTheSourceOfACopyReadThroughRefusesTheTake(ulong offset, bool taken)
    {
        if (!RequireDevice()) return;
        using var scope = new TakeReadsScope(1);
        using var rig = new Rig(Device.Value);
        rig.Host.ConcurrentCopyReads = true;
        WriteKernelSource(rig);
        Assert.False(rig.Host.TryCopyWordsOnHost(KernelDestination, KernelSource, KernelPeriod, KernelWords));
        rig.Host.NoteGuestMemoryWrite(KernelDestination, KernelWords * sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
        rig.Host.ResetBindings();
        var assumptions = Resolve(rig.Host, () =>
        {
            Assert.True(rig.Host.TryReadGuestWord(KernelDestination + 4, out _));
            Assert.True(rig.Host.TryReadGuestWord(KernelDestination + 8, out var second));
            Assert.Equal(rig.ReadBacking32(KernelSource + 8), second);
        });
        Assert.Equal(taken, TakenAfterWrite(rig.Host, assumptions, KernelSource + offset, 4));
    }

    // Reads of every kind over two pages, one with a line a write owns, in random order, then one random write: a take never
    // stands over a byte that was read, and always when no part holding such a byte (64 bytes of a page, a word of a line)
    // is touched. More pages and lines than the rings hold, so that some are tested, and noted, twice.
    [Fact]
    public void ATakeStandsExactlyWhenTheWriteMissesThePartsRead()
    {
        if (!RequireDevice()) return;
        using var scope = new TakeReadsScope(1);
        var random = new Random(20261225);
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.ConcurrentOwnedLines = true;
        const ulong region = GuestBase + 0x60000;
        const int pages = 12;
        var stood = 0;
        var refusedBeside = 0;
        for (var round = 0; round < 400; round++)
        {
            ((MetalGpuWriteRanges)GpuWritesOfHost.GetValue(host)!).Clear(ulong.MaxValue);
            // One page in three has a pending write in its last line: its other lines are answered line by line.
            var ownedFrom = random.Next(3);
            for (var page = ownedFrom; page < pages; page += 3)
            {
                host.NoteGuestMemoryWrite(region + ((ulong)page * 0x1000) + 0xF00, 0x100, MetalGpuWriteOrigin.StorageBuffer);
            }

            var read = new bool[pages * 0x1000];
            var assumptions = Resolve(host, () =>
            {
                for (var index = random.Next(1, 30); index > 0; index--)
                {
                    var length = random.Next(4) switch { 0 => 4, 1 => 4, 2 => random.Next(1, 64) * 4, _ => 256 };
                    var at = (random.Next(pages) * 0x1000) + (random.Next((0xF00 - length + 4) / 4) * 4);
                    if (length == 256 && random.Next(2) == 0) at &= ~0xFF;
                    if (length != 4)
                    {
                        Assert.True(host.TryReadResidentGuestBytes(region + (ulong)at, new byte[length], clean: false));
                        read.AsSpan(at, length).Fill(true);
                        continue;
                    }

                    // A few words of one line: the later ones come from the line read with the first.
                    for (var words = random.Next(1, 6); words > 0; words--)
                    {
                        Assert.True(host.TryReadGuestWord(region + (ulong)at, out _));
                        read.AsSpan(at, 4).Fill(true);
                        at = (at & ~0xFF) + (random.Next(64) * 4);
                    }
                }
            });
            var size = random.Next(1, 48) * 4;
            var start = random.Next((read.Length - size) / 4) * 4;
            var over = read.AsSpan(start, size).Contains(true);
            var parts = read.AsSpan(start & ~63, ((start + size + 63) & ~63) - (start & ~63)).Contains(true);
            var taken = TakenAfterWrite(host, assumptions, region + (ulong)start, (ulong)size);
            if (over) Assert.False(taken, $"round {round}: taken over a read of 0x{start:X}+0x{size:X}");
            if (!parts) Assert.True(taken, $"round {round}: refused beside every read of 0x{start:X}+0x{size:X}");
            if (taken) stood++;
            else if (!over) refusedBeside++;
        }

        output.WriteLine($"stood={stood} refused beside={refusedBeside} {host.TakeExactReadCounters()}");
        Assert.InRange(stood, 100, 399);
    }
}
