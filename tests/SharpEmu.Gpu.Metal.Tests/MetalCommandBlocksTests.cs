// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The write of a program that binds a whole arena is left out over the running submission's command memory once the program is
/// trusted, for every query of the write records, and the blocks it was left out over are compared when it completes
/// (MetalCommandBlocks, SHARPEMU_METAL_V2_COMMANDS_APART).
/// </summary>
public sealed class MetalCommandBlocksTests
{
    private const ulong Arena = 0x10_0000_0000;
    private const ulong ArenaBytes = 8 << 20;
    private const ulong Commands = Arena + (3ul << MetalCommandBlocks.Shift) + 0x80;
    private const ulong Table = Commands + 0xC80;
    private const ulong Elsewhere = Arena + (20ul << MetalCommandBlocks.Shift);
    private const ulong Writer = 0xE4;
    private const ulong Other = 0xF5;
    private readonly byte[] _memory = new byte[ArenaBytes];
    private readonly MetalCommandBlocks _blocks;
    private readonly MetalGpuWriteRanges _ranges;
    private ulong _completed;
    private ulong _serial = 10;

    public MetalCommandBlocksTests()
    {
        _blocks = new MetalCommandBlocks((address, bytes) =>
        {
            if (address < Arena || address + (ulong)bytes.Length > Arena + ArenaBytes) return false;
            _memory.AsSpan((int)(address - Arena), bytes.Length).CopyTo(bytes);
            return true;
        }) { ProofsNeeded = 2 };
        _ranges = new MetalGpuWriteRanges { CommandBlocks = _blocks, KeepsWholeBindingsApart = true, KeepsCommandsApart = true };
    }

    private ref byte At(ulong address) => ref _memory[address - Arena];

    // The GPU is done with everything up to the serial.
    private void Complete(ulong serial)
    {
        _completed = serial;
        if (_blocks.Check(() => _completed) is { } refused) _ranges.ForgetApart(refused);
    }

    private ulong Note(ulong writer, ulong? serial = null)
    {
        _ranges.Writer = writer;
        _ranges.Note(Arena, ArenaBytes, serial ?? ++_serial);
        _ranges.Writer = 0;
        return serial ?? _serial;
    }

    // As a wait does it: the block is watched, the write lands, the block is compared.
    private void Wait(ulong writer, Action? lands = null)
    {
        var serial = Note(writer);
        Assert.Equal(serial, _ranges.PendingSerial(Table, 64, _completed, MetalHostRead.Commands));
        List<(ulong Writer, ulong Bytes, ulong Serial)> listed = [];
        Assert.True(_ranges.TryListWholeBindings(Table, 64, _completed, listed));
        foreach (var write in listed) Assert.True(_blocks.Watch(Table, Table + 64, write.Writer, write.Serial, _completed));
        lands?.Invoke();
        Complete(serial);
    }

    private void Trust(ulong writer)
    {
        _blocks.Enter(0, 1, Commands, 0x4000);
        Wait(writer);
        Assert.False(_blocks.IsTrusted(writer));
        Wait(writer);
        Assert.True(_blocks.IsTrusted(writer));
    }

    // Every query, on both kinds of thread: for the reads that wait, and for whoever asks for another reason, who hears of every write.
    private void AssertPending(ulong expected, ulong address, ulong size)
    {
        // First: it lets go of what has completed.
        AssertPending(_ranges, _ranges.PendingKnownWrite(address, size, _completed).Serial, address, size, MetalHostRead.None);
        AssertPending(_ranges, expected, address, size, MetalHostRead.Commands);
        AssertPending(_ranges, expected, address, size, MetalHostRead.Program);
        // Again, past what the last ones have left in the memo.
        AssertPending(_ranges, _ranges.PendingKnownWrite(address, size, _completed).Serial, address, size, MetalHostRead.None);
    }

    private void AssertPending(MetalGpuWriteRanges ranges, ulong expected, ulong address, ulong size, MetalHostRead read)
    {
        Assert.Equal(expected, ranges.PendingSerial(address, size, _completed, read));
        Assert.True(ranges.TryPendingSerialSnapshot(address, size, _completed, out var snapshot, read: read));
        Assert.Equal(expected, snapshot);
        Assert.True(ranges.TryPendingWordMask(address & ~255ul, _completed, out var mask, out _, read));
        Assert.Equal(expected != 0, mask != 0);
        Assert.True(ranges.TryLatestSequenceSnapshot(address, size, out var latest, read));
        Assert.Equal(expected != 0, latest != 0);
        Assert.Equal(expected != 0, ranges.LatestSequence(address, size, read) != 0);
        if (read == MetalHostRead.None)
        {
            var slices = new bool[2];
            Assert.Equal(expected != 0, ranges.MarkPending(address, size / 2, _completed, slices));
        }
    }

    [Fact]
    public void ATrustedWriterIsLeftOutOverCommandsAndNowhereElse()
    {
        Trust(Writer);
        var serial = Note(Writer);
        AssertPending(0, Table, 64);
        AssertPending(serial, Elsewhere, 64);
        // A range that leaves the commands on either side.
        var edge = (Commands & ~(MetalCommandBlocks.BlockBytes - 1ul)) + MetalCommandBlocks.BlockBytes;
        Assert.Equal(serial, _ranges.PendingSerial(edge - 32, 64, _completed, MetalHostRead.Commands));
        // The record itself is there for whoever has to know all of it.
        Assert.Equal(serial, _ranges.PendingKnownWrite(Table, 64, _completed).Serial);
        Assert.True(_ranges.WrittenSince(Table, 64, serial));
        Complete(serial);
        Assert.Equal((3L, 0L, 0L, 0L), _blocks.Checked);
        Assert.True(_blocks.IsTrusted(Writer));
    }

    [Fact]
    public void ASecondWriterIsWaitedForUntilItIsTrustedToo()
    {
        Trust(Writer);
        var first = Note(Writer);
        var second = Note(Other);
        AssertPending(second, Table, 64);
        Complete(first);
        AssertPending(second, Table, 64);
        Complete(second);
        AssertPending(0, Table, 64);
    }

    [Fact]
    public void AWriterThatChangesTheCommandsWhileItIsWaitedForIsNeverTrusted()
    {
        _blocks.Enter(0, 1, Commands, 0x4000);
        Wait(Writer, () => At(Table + 63) = 1);
        Assert.Equal((0L, 1L, 0L, 0L), _blocks.Checked);
        for (var pass = 0; pass < 4; pass++) Wait(Writer);
        Assert.False(_blocks.IsTrusted(Writer));
    }

    // The guest may go on writing behind what it has submitted: it proves nothing, and harms nothing that was read.
    [Fact]
    public void AChangeWhereNothingWasReadStopsAProofAndNoTrust()
    {
        _blocks.Enter(0, 1, Commands, 0x4000);
        Wait(Writer);
        Wait(Writer, () => At(Table + 0x9000) = 1);
        Wait(Writer);
        Assert.False(_blocks.IsTrusted(Writer));
        Wait(Writer);
        Assert.True(_blocks.IsTrusted(Writer));
        var serial = Note(Writer);
        AssertPending(0, Table, 64);
        At(Table + 0x9000) = 2;
        Complete(serial);
        Assert.Equal((5L, 0L, 0L, 0L), _blocks.Checked);
        Assert.True(_blocks.IsTrusted(Writer));
        // The same place once it was asked about, by a range that begins in the line before.
        serial = Note(Writer);
        AssertPending(0, Table + 0x9000 - 0x100, 0x140);
        At(Table + 0x9000) = 3;
        Complete(serial);
        Assert.Equal((5L, 1L, 0L, 0L), _blocks.Checked);
        Assert.False(_blocks.IsTrusted(Writer));
    }

    // The guest writes its next command buffer right behind the one that was read, into the same line.
    [Fact]
    public void AChangeInTheLineOfAWordThatWasReadTakesNoTrust()
    {
        Trust(Writer);
        var serial = Note(Writer);
        Assert.True(_ranges.TryPendingSerialSnapshot(Table, 64, _completed, out var pending, read: MetalHostRead.Commands));
        Assert.Equal(0ul, pending);
        At(Table - 1) = 1;
        At(Table + 64) = 1;
        Complete(serial);
        Assert.Equal((3L, 0L, 0L, 0L), _blocks.Checked);
        Assert.Equal(0, _blocks.ChangedAround);
        Assert.True(_blocks.IsTrusted(Writer));
        // The last byte of what was read, with others changed in front of it that were not.
        serial = Note(Writer);
        Assert.True(_ranges.TryPendingSerialSnapshot(Table, 64, _completed, out _, read: MetalHostRead.Commands));
        At(Table - 1) = 2;
        At(Table + 63) = 2;
        Complete(serial);
        Assert.Equal((3L, 1L, 0L, 0L), _blocks.Checked);
        Assert.False(_blocks.IsTrusted(Writer));
    }

    // An answer for a whole line does not say which of its words are read: the writer proves itself again, by twice the waits.
    [Fact]
    public void AChangeInALineAskedAboutWholeTakesTheTrustUntilItIsProvenByMoreWaits()
    {
        Trust(Writer);
        for (var (needed, times) = (4, 1); times <= 3; needed *= 2, times++)
        {
            var serial = Note(Writer);
            Assert.True(_ranges.TryPendingWordMask(Table & ~255ul, _completed, out var mask, out _, MetalHostRead.Commands));
            Assert.Equal(0ul, mask);
            At(Table + 0x40)++;
            Complete(serial);
            Assert.Equal(times, _blocks.ChangedAround);
            Assert.Equal(0, _blocks.Checked.Changed);
            for (var wait = 0; wait < needed; wait++)
            {
                Assert.False(_blocks.IsTrusted(Writer));
                Wait(Writer);
            }

            Assert.True(_blocks.IsTrusted(Writer));
        }

        // A word that was read is still another matter, whatever else was asked about its line.
        var last = Note(Writer);
        AssertPending(0, Table, 64);
        At(Table + 4)++;
        Complete(last);
        Assert.Equal(1, _blocks.Checked.Changed);
        for (var wait = 0; wait < 64; wait++) Wait(Writer);
        Assert.False(_blocks.IsTrusted(Writer));
    }

    [Fact]
    public void ATrustedWriterThatStoresIntoTheCommandsIsWaitedForFromThenOn()
    {
        Trust(Writer);
        var serial = Note(Writer);
        AssertPending(0, Table, 64);
        // Another one of it, recorded before the first has landed.
        var next = Note(Writer);
        At(Table + 8) = 0x77;
        Complete(serial);
        // The block was watched for the first alone.
        Assert.Equal((2L, 1L, 0L, 0L), _blocks.Checked);
        Assert.False(_blocks.IsTrusted(Writer));
        AssertPending(next, Table, 64);
        Complete(next);
        Wait(Writer);
        Wait(Writer);
        Wait(Writer);
        Assert.False(_blocks.IsTrusted(Writer));
    }

    // The second is recorded behind the copy, trusted, and nobody asked for it: it can have made the difference as well.
    [Fact]
    public void AWriterRecordedBehindTheCopyIsSuspectedToo()
    {
        Trust(Writer);
        Wait(Other);
        Wait(Other);
        Assert.True(_blocks.IsTrusted(Other));
        var serial = Note(Writer);
        AssertPending(0, Table, 64);
        _ = Note(Other, serial);
        At(Table) = 0x77;
        Complete(serial);
        Assert.False(_blocks.IsTrusted(Writer));
        Assert.False(_blocks.IsTrusted(Other));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AWriteWithItsOwnRangeExplainsADifferenceAndIsStillWaitedFor(bool label)
    {
        Trust(Writer);
        var serial = Note(Writer);
        AssertPending(0, Table, 64);
        _ranges.Note(Table + 0x100, 8, serial, label ? MetalGpuWriteOrigin.EndOfPipeLabel : MetalGpuWriteOrigin.StorageBuffer);
        AssertPending(serial, Table + 0x100, 8);
        // One the host makes.
        _blocks.NoteWrite(Table + 0x200, Table + 0x204, 0);
        for (var at = 0ul; at < 8; at++) At(Table + 0x100 + at) = 0x5A;
        for (var at = 0ul; at < 4; at++) At(Table + 0x200 + at) = 0x5B;
        Complete(serial);
        Assert.Equal((3L, 0L, 0L, 0L), _blocks.Checked);
        // The same bytes behind it are explained by nothing.
        serial = Note(Writer);
        AssertPending(0, Table + 0x100, 64);
        At(Table + 0x100) = 0x5C;
        Complete(serial);
        Assert.Equal((3L, 1L, 0L, 0L), _blocks.Checked);
    }

    // It is recorded, and pending, before the write that is left out: the copy is made in front of it.
    [Fact]
    public void AWritePendingWhenTheCopyIsMadeExplainsADifference()
    {
        Trust(Writer);
        var serial = ++_serial;
        _ranges.Note(Table + 0x100, 4, serial);
        Note(Writer, serial);
        AssertPending(0, Table, 64);
        // The line the other write is in, and not that write.
        Assert.Equal(0ul, _ranges.PendingSerial(Table + 0x108, 64, _completed, MetalHostRead.Commands));
        At(Table + 0x100) = 1;
        Complete(serial);
        Assert.Equal((3L, 0L, 0L, 0L), _blocks.Checked);
    }

    [Fact]
    public void ADifferenceThatMayBeTheGuestsTakesTheTrustUntilItIsProvenAgain()
    {
        Trust(Writer);
        var serial = Note(Writer);
        AssertPending(0, Table, 64);
        Assert.True(_blocks.Leave(0, 1, serial));
        _ranges.ForgetApart();
        // The submission has completed: the memory is the guest's.
        At(Table) = 0x33;
        Complete(serial);
        Assert.Equal((2L, 0L, 0L, 1L), _blocks.Checked);
        Assert.False(_blocks.IsTrusted(Writer));
        _blocks.Enter(0, 2, Commands, 0x4000);
        // By twice the waits.
        for (var wait = 1; wait <= 4; wait++)
        {
            Wait(Writer);
            Assert.Equal(wait == 4, _blocks.IsTrusted(Writer));
        }

        // Unchanged after its end proves nothing, and takes nothing.
        serial = Note(Writer);
        AssertPending(0, Table, 64);
        _ = _blocks.Leave(0, 2, serial);
        Complete(serial);
        Assert.Equal((6L, 0L, 1L, 1L), _blocks.Checked);
        Assert.True(_blocks.IsTrusted(Writer));
    }

    [Fact]
    public void TheMemoryCountsAgainOnceTheLastSubmissionInItHasEnded()
    {
        Trust(Writer);
        _blocks.Enter(0, 2, Commands + 0x4000, 0x1000);
        var serial = Note(Writer);
        AssertPending(0, Table, 64);
        Assert.False(_blocks.Leave(0, 1, serial));
        AssertPending(0, Table, 64);
        // A later submission of the queue ends the ones before it.
        Assert.True(_blocks.Leave(0, 3, serial));
        _ranges.ForgetApart();
        AssertPending(serial, Table, 64);
        Assert.Equal(0, _blocks.Count);
    }

    [Fact]
    public void ABufferOverSeveralBlocksHoldsAllOfThem()
    {
        _blocks.Enter(0, 1, Commands, 2 * MetalCommandBlocks.BlockBytes);
        Assert.Equal(3, _blocks.Count);
        Assert.True(_blocks.Holds(Commands, Commands + (2 * MetalCommandBlocks.BlockBytes)));
        Assert.False(_blocks.Holds(Commands - 0x100, Commands));
        // Entered again by every slice, and by a call into the same memory.
        _blocks.Enter(0, 1, Commands, 2 * MetalCommandBlocks.BlockBytes);
        _blocks.Enter(0, 1, Commands + 0x100, 0x100);
        Assert.True(_blocks.Leave(0, 1, 5));
        Assert.Equal(0, _blocks.Count);
    }

    [Fact]
    public void WithoutTheSwitchATrustedWriterCounts()
    {
        Trust(Writer);
        _ranges.KeepsCommandsApart = false;
        AssertPending(Note(Writer), Table, 64);
    }

    [Fact]
    public void ARecordThatTookAnotherWriteInCounts()
    {
        Trust(Writer);
        _ranges.KeepsWholeBindingsApart = false;
        var serial = Note(Writer);
        AssertPending(0, Table, 64);
        _ranges.Note(Elsewhere, 64, serial);
        AssertPending(serial, Table, 64);
    }

    // Readers on other threads while writes are recorded, land and are compared: none reads a block that no copy is kept of.
    [Fact]
    public async Task ReadersOnOtherThreadsAreCoveredByACopy()
    {
        Trust(Writer);
        using var stop = new CancellationTokenSource();
        long left = 0;
        var readers = Enumerable.Range(0, 3).Select(_ => Task.Run(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                GcSafePoint.Poll();
                if (_ranges.TryPendingSerialSnapshot(Table, 64, Volatile.Read(ref _completed), out var pending, read: MetalHostRead.Commands) && pending == 0)
                    Interlocked.Increment(ref left);
            }
        })).ToArray();
        // On a machine with few cores 2,000 passes can be over before a reader had its turn.
        var clock = System.Diagnostics.Stopwatch.StartNew();
        for (var pass = 0; pass < 2000 || (Interlocked.Read(ref left) == 0 && clock.Elapsed < TimeSpan.FromSeconds(30)); pass++)
        {
            var serial = Note(Writer);
            Assert.Equal(0ul, _ranges.PendingSerial(Table, 64, _completed, MetalHostRead.Commands));
            Complete(serial);
        }

        stop.Cancel();
        await Task.WhenAll(readers);
        Complete(_serial);
        Assert.NotEqual(0, left);
        Assert.Equal(0, _blocks.Checked.Changed);
        Assert.InRange(_blocks.Checked.Same, 2002, long.MaxValue);
        Assert.True(_blocks.IsTrusted(Writer));
    }

    // Two of them over one arena, as the host has them: each with its own memory, and with trust of its own.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TrustOverOneMemoryIsNoneOverTheOther(bool constants)
    {
        var other = new MetalCommandBlocks((address, bytes) => { bytes.AsSpan().Clear(); return true; }) { ProofsNeeded = 1 };
        var ranges = new MetalGpuWriteRanges
        {
            CommandBlocks = constants ? other : _blocks, ConstantBlocks = constants ? _blocks : other,
            KeepsWholeBindingsApart = true, KeepsCommandsApart = true, KeepsConstantsApart = true,
        };
        other.Enter(0, 1, Elsewhere, 0x4000);
        _blocks.Enter(0, 1, Commands, 0x4000);
        // The program proves itself over the second memory alone.
        Assert.True(other.Watch(Elsewhere, Elsewhere + 64, Writer, 1, 0));
        _ = other.Check(() => 1);
        Assert.Equal((true, false), (other.IsTrusted(Writer), _blocks.IsTrusted(Writer)));

        ranges.Writer = Writer;
        ranges.Note(Arena, ArenaBytes, 5);
        ranges.Writer = 0;
        var (itsReads, others) = constants ? (MetalHostRead.Commands, MetalHostRead.Constants) : (MetalHostRead.Constants, MetalHostRead.Commands);
        Assert.Equal(0ul, ranges.PendingSerial(Elsewhere, 64, 1, itsReads));
        Assert.Equal(5ul, ranges.PendingSerial(Elsewhere, 64, 1, others));
        Assert.Equal(5ul, ranges.PendingSerial(Elsewhere, 64, 1));
        Assert.Equal(5ul, ranges.PendingSerial(Table, 64, 1, MetalHostRead.Program));

        // What is taken back over one memory leaves the other as it is.
        ranges.ForgetApart([Writer], constants: constants);
        Assert.Equal(0ul, ranges.PendingSerial(Elsewhere, 64, 1, itsReads));
        ranges.ForgetApart([Writer], constants: !constants);
        Assert.Equal(5ul, ranges.PendingSerial(Elsewhere, 64, 1, itsReads));
    }

    // As constants are read: every block for itself. The program leaves the first and the third alone and stores into the second
    // each time, where no read has waited. Nobody has waited for the fourth.
    [Fact]
    public void ATrustedWriterIsLeftOutOverComparedBlocksAlone()
    {
        const ulong block = MetalCommandBlocks.BlockBytes;
        var blocks = Constants();
        var ranges = new MetalGpuWriteRanges { ConstantBlocks = blocks, KeepsWholeBindingsApart = true, KeepsConstantsApart = true };
        blocks.Enter(0, 1, Elsewhere, 4 * block);
        ulong Write()
        {
            ranges.Writer = Writer;
            ranges.Note(Arena, ArenaBytes, ++_serial);
            ranges.Writer = 0;
            return _serial;
        }

        void Done(ulong serial)
        {
            _completed = serial;
            if (blocks.Check(() => _completed) is { } refused) ranges.ForgetApart(refused, constants: true);
        }

        for (var wait = 0; wait < 2; wait++)
        {
            var waited = Write();
            Assert.Equal(waited, ranges.PendingSerial(Elsewhere, 64, _completed, MetalHostRead.Program));
            Assert.True(blocks.Watch(Elsewhere, Elsewhere + 64, Writer, waited, _completed, waits: true));
            blocks.WatchAhead(Elsewhere + block, Writer, waited, _completed);
            blocks.WatchAhead(Elsewhere + (2 * block), Writer, waited, _completed);
            At(Elsewhere + block + 0x100)++;
            Done(waited);
        }

        Assert.True(blocks.IsTrusted(Writer));
        // A block nobody read is no proof, and a store there no reason to doubt the program over the others.
        Assert.Equal((2L, 0L, 0L, 0L), blocks.Checked);
        Assert.Equal((4L, 0L), blocks.CheckedApart);
        var serial = Write();
        AssertPending(ranges, 0, Elsewhere, 64, MetalHostRead.Program);
        AssertPending(ranges, serial, Elsewhere + block, 64, MetalHostRead.Program);
        AssertPending(ranges, 0, Elsewhere + (2 * block), 64, MetalHostRead.Program);
        AssertPending(ranges, serial, Elsewhere + (3 * block), 64, MetalHostRead.Program);
        AssertPending(ranges, serial, Elsewhere, 64, MetalHostRead.Commands);
        AssertPending(ranges, serial, Elsewhere, 64, MetalHostRead.None);

        // It stores into the first beside what was read, with another write behind it already asked about: trusted as before, and
        // the page has to be compared again.
        At(Elsewhere + 0x8000)++;
        var next = Write();
        Assert.Equal(0ul, ranges.PendingSerial(Elsewhere, 64, _completed, MetalHostRead.Program));
        Done(serial);
        Assert.Equal(0ul, ranges.PendingSerial(Elsewhere, 64, _completed, MetalHostRead.Program));
        Done(next);
        Assert.True(blocks.IsTrusted(Writer));
        var last = Write();
        Assert.Equal(last, ranges.PendingSerial(Elsewhere + 0x8000, 64, _completed, MetalHostRead.Program));
        Assert.Equal(0ul, ranges.PendingSerial(Elsewhere, 64, _completed, MetalHostRead.Program));
        Assert.Equal(0ul, ranges.PendingSerial(Elsewhere + (2 * block), 64, _completed, MetalHostRead.Program));
    }

    private MetalCommandBlocks Constants() => new((address, bytes) =>
    {
        _memory.AsSpan((int)(address - Arena), bytes.Length).CopyTo(bytes);
        return true;
    }) { ProofsNeeded = 2, ComparedBlocksOnly = true };

    private const ulong Page = 4096;

    // Constants at the start of the block, records the program fills in elsewhere in it.
    private sealed class ConstantArena
    {
        private readonly MetalCommandBlocksTests _test;

        public ConstantArena(MetalCommandBlocksTests test)
        {
            _test = test;
            Blocks = test.Constants();
            Ranges = new MetalGpuWriteRanges { ConstantBlocks = Blocks, KeepsWholeBindingsApart = true, KeepsConstantsApart = true };
            Blocks.Enter(0, 1, Elsewhere, MetalCommandBlocks.BlockBytes);
        }

        public MetalCommandBlocks Blocks { get; }

        public MetalGpuWriteRanges Ranges { get; }

        // The programs whose write each wait is for, all in one submission.
        public ulong[] Writers { get; init; } = [Writer];

        public ulong Write()
        {
            _test._serial++;
            foreach (var writer in Writers)
            {
                Ranges.Writer = writer;
                Ranges.Note(Arena, ArenaBytes, _test._serial);
            }

            Ranges.Writer = 0;
            return _test._serial;
        }

        public void Done(ulong serial)
        {
            _test._completed = serial;
            if (Blocks.Check(() => _test._completed) is { } refused) Ranges.ForgetApart(refused, constants: true);
        }

        public ulong Pending(ulong at, ulong size = 16, MetalHostRead read = MetalHostRead.Program) =>
            Ranges.PendingSerial(Elsewhere + at, size, _test._completed, read);

        // A wait for the word at `read`, while the program stores where it is told.
        public void Wait(ulong read, params ulong[] stores)
        {
            var serial = Write();
            Assert.Equal(serial, Pending(read));
            foreach (var writer in Writers)
            {
                Assert.True(Blocks.Watch(Elsewhere + read, Elsewhere + read + 16, writer, serial, _test._completed, waits: true));
            }

            foreach (var at in stores) _test.At(Elsewhere + at)++;
            Done(serial);
        }
    }

    // Every wait sees records made in two pages of the block, each time in another place. The page the constants are in counts, those
    // do not, and neither does any page before it was compared.
    [Fact]
    public void ARecordMadeInAnotherPageLeavesTheConstantsOfTheBlock()
    {
        var arena = new ConstantArena(this);
        arena.Wait(0x40, 5 * Page, 6 * Page);
        Assert.False(arena.Blocks.IsTrusted(Writer));
        arena.Wait(0x40, (5 * Page) + 0x40, (6 * Page) + 0x20);
        Assert.True(arena.Blocks.IsTrusted(Writer));
        Assert.Equal((2L, 0L, 0L, 0L), arena.Blocks.Checked);
        var serial = arena.Write();
        AssertPending(arena.Ranges, 0, Elsewhere, 64, MetalHostRead.Program);
        AssertPending(arena.Ranges, 0, Elsewhere + (31 * Page), 64, MetalHostRead.Program);
        AssertPending(arena.Ranges, serial, Elsewhere + (5 * Page), 64, MetalHostRead.Program);
        AssertPending(arena.Ranges, serial, Elsewhere + (6 * Page) + 0x800, 64, MetalHostRead.Program);
        // Over the end of one that counts into one that does not, and the other way round.
        Assert.Equal((serial, serial), (arena.Pending((5 * Page) - 64, 128), arena.Pending((7 * Page) - 64, 128)));
        AssertPending(arena.Ranges, 0, Elsewhere + (7 * Page), 64, MetalHostRead.Program);
        // Whoever reads for another reason hears of it everywhere.
        AssertPending(arena.Ranges, serial, Elsewhere, 64, MetalHostRead.Commands);
        AssertPending(arena.Ranges, serial, Elsewhere, 64, MetalHostRead.None);
    }

    // The record of a later frame is made in a page that counted, where nobody had read: from then on it is waited for, until it
    // was compared again as often as a new one. The other pages go on counting.
    [Fact]
    public void APageThatChangedIsWaitedForUntilItWasComparedAgain()
    {
        var arena = new ConstantArena(this);
        arena.Wait(0x40);
        arena.Wait(0x40);
        var serial = arena.Write();
        Assert.Equal((0ul, 0ul), (arena.Pending(0x40), arena.Pending(9 * Page)));
        arena.Done(serial);
        serial = arena.Write();
        Assert.Equal(0ul, arena.Pending(0x40));
        At(Elsewhere + (9 * Page) + 0x100)++;
        var next = arena.Write();
        arena.Done(serial);
        Assert.Equal((0ul, next), (arena.Pending(0x40), arena.Pending(9 * Page)));
        arena.Done(next);
        Assert.True(arena.Blocks.IsTrusted(Writer));
        arena.Wait(9 * Page);
        _ = arena.Write();
        Assert.Equal(0ul, arena.Pending(9 * Page));
        Assert.Equal(0L, arena.Blocks.Checked.Changed);
    }

    // The page of the constants itself never counts, however often the words that were read stay the same. The others of the block do.
    [Fact]
    public void ARecordMadeInThePageOfTheConstantsIsNoProofForThatPage()
    {
        var arena = new ConstantArena(this);
        for (var wait = 0ul; wait < 6; wait++) arena.Wait(0x40, 0x400 + (wait * 0x40));
        Assert.Equal("proving", arena.Blocks.WhyWaited(Writer, Elsewhere + 0x40, Elsewhere + 0x50));
        // Once in between starts the proofs again.
        arena.Wait(0x40);
        arena.Wait(0x40, 0x800);
        arena.Wait(0x40);
        arena.Wait(0x40);
        _ = arena.Write();
        Assert.Equal((0ul, 0ul), (arena.Pending(0x40), arena.Pending(20 * Page)));
        Assert.Equal(0L, arena.Blocks.Checked.Changed);
    }

    // It is trusted, the page counts, and then it stores into a word that was read without a wait. Nobody else can have done it.
    [Theory]
    [InlineData(16)]
    [InlineData(256)]
    public void AChangedConstantRefusesTheProgramInEveryPageOfTheBlock(int size)
    {
        var arena = new ConstantArena(this);
        arena.Wait(0x40, 5 * Page);
        arena.Wait(0x40, 5 * Page);
        var serial = arena.Write();
        Assert.Equal(0ul, arena.Pending(0x100, (ulong)size));
        At(Elsewhere + 0x10C)++;
        arena.Done(serial);
        Assert.Equal(1L, arena.Blocks.Checked.Changed);
        serial = arena.Write();
        Assert.Equal((serial, serial), (arena.Pending(0x100), arena.Pending(20 * Page)));
        Assert.Equal("place", arena.Blocks.WhyWaited(Writer, Elsewhere + 0x100, Elsewhere + 0x110));
        arena.Done(serial);
        for (var wait = 0; wait < 6; wait++) arena.Wait(0x40);
    }

    private static readonly ulong[] Seven = [0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7];

    private const ulong OtherBlock = 4 * (ulong)MetalCommandBlocks.BlockBytes;

    private ConstantArena TwoBlocks()
    {
        var arena = new ConstantArena(this) { Writers = Seven };
        arena.Blocks.Enter(0, 1, Elsewhere + OtherBlock, 64);
        for (var wait = 0; wait < 2; wait++)
        {
            arena.Wait(0x40);
            arena.Wait(OtherBlock + 0x40);
        }

        return arena;
    }

    // A word that was read without a wait changes behind seven programs that are always there together, in one serial. None can be
    // told from the others. Each is waited for in all of that block for twice as long as before, and then no more. The other block
    // has nothing to do with it.
    [Fact]
    public void AChangeOfManySuspectsHasThemProvenAgainInThatBlockAlone()
    {
        var arena = TwoBlocks();
        var serial = arena.Write();
        Assert.Equal((0ul, 0ul), (arena.Pending(0x40), arena.Pending(OtherBlock + 0x40)));
        At(Elsewhere + 0x44)++;
        // Recorded before the change was seen: an answer about it anywhere is taken back.
        var next = arena.Write();
        arena.Done(serial);
        Assert.Equal((next, next), (arena.Pending(0x40), arena.Pending(OtherBlock + 0x40)));
        arena.Done(next);
        Assert.All(Seven, writer => Assert.Equal($"{writer:X16}:trusted*1", arena.Blocks.Describe(writer)));
        for (var wait = 0; wait < 4; wait++)
        {
            var asked = arena.Write();
            Assert.Equal((0ul, asked), (arena.Pending(OtherBlock + 0x40), arena.Pending(20 * Page)));
            Assert.Equal("proving", arena.Blocks.WhyWaited(Seven[0], Elsewhere + 0x40, Elsewhere + 0x50));
            arena.Done(asked);
            arena.Wait(0x40);
        }

        _ = arena.Write();
        Assert.Equal((0ul, 0ul), (arena.Pending(0x40), arena.Pending(20 * Page)));
        Assert.Equal((1L, 0L), (arena.Blocks.Checked.Changed, arena.Blocks.ChangedAround));
    }

    // A buffer the programs fill in, read now and then: the third change has its block waited for from then on. The constants of the
    // frame lie in another, and are never waited for because of it.
    [Fact]
    public void ABlockThatKeepsChangingIsWaitedForForGoodAndNoOther()
    {
        var arena = TwoBlocks();
        // The first behind a read that did not wait, the others while the block is being proven again.
        var serial = arena.Write();
        Assert.Equal(0ul, arena.Pending(0x40));
        At(Elsewhere + 0x44)++;
        arena.Done(serial);
        for (var strike = 1; strike < MetalCommandBlocks.MaxPlaceStrikes; strike++)
        {
            Assert.Equal("proving", arena.Blocks.WhyWaited(Seven[0], Elsewhere + 0x40, Elsewhere + 0x50));
            arena.Wait(0x40, 0x44);
        }

        Assert.All(Seven, writer => Assert.Equal($"{writer:X16}:trusted*3", arena.Blocks.Describe(writer)));
        for (var wait = 0; wait < 200; wait++) arena.Wait(0x40);
        Assert.Equal("place", arena.Blocks.WhyWaited(Seven[0], Elsewhere + 0x40, Elsewhere + 0x50));
        _ = arena.Write();
        Assert.Equal(0ul, arena.Pending(OtherBlock + 0x40));
    }

    // Constants in two blocks change behind the same serial: that is one reason to doubt the programs, not two.
    [Fact]
    public void TwoBlocksThatChangeAtOnceAreOneStrike()
    {
        var arena = TwoBlocks();
        var serial = arena.Write();
        Assert.Equal((0ul, 0ul), (arena.Pending(0x40), arena.Pending(OtherBlock)));
        At(Elsewhere + 0x44)++;
        At(Elsewhere + OtherBlock)++;
        arena.Done(serial);
        Assert.Equal(2L, arena.Blocks.Checked.Changed);
        Assert.All(Seven, writer => Assert.Equal($"{writer:X16}:trusted*1", arena.Blocks.Describe(writer)));
        serial = arena.Write();
        Assert.Equal((serial, serial), (arena.Pending(0x40), arena.Pending(OtherBlock)));
    }

    // One of them makes constants in one block after the other: it is a suspect every time, and refused everywhere at last. So are
    // those that are always there with it.
    [Fact]
    public void AProgramThatIsASuspectTooOftenIsRefusedEverywhere()
    {
        var arena = new ConstantArena(this) { Writers = Seven };
        arena.Blocks.Enter(0, 1, Elsewhere, 8 * (ulong)MetalCommandBlocks.BlockBytes);
        for (var strike = 0; strike < MetalCommandBlocks.MaxStrikes; strike++)
        {
            Assert.DoesNotContain("refused", arena.Blocks.Describe(Seven[0]));
            var block = (ulong)(strike / 2) * MetalCommandBlocks.BlockBytes;
            arena.Wait(block + 0x40, block + 0x44);
        }

        Assert.All(Seven, writer => Assert.Equal($"{writer:X16}:refused*16", arena.Blocks.Describe(writer)));
        for (var wait = 0; wait < 200; wait++) arena.Wait(0x40);
        Assert.All(Seven, writer => Assert.False(arena.Blocks.IsTrusted(writer)));
        Assert.Equal("refused", arena.Blocks.WhyWaited(Seven[0], Elsewhere + 0x40, Elsewhere + 0x50));
    }

    // Nobody else can have done it: once is enough in that block. It fills in records there, which makes it no writer of the
    // constants in the next one: there it is compared like any other, before and after.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ASingleSuspectIsRefusedAtOnceInThatBlockAlone(bool provenBefore)
    {
        var arena = new ConstantArena(this);
        arena.Blocks.Enter(0, 1, Elsewhere + OtherBlock, 64);
        for (var wait = 0; provenBefore && wait < 2; wait++) arena.Wait(OtherBlock + 0x40);
        arena.Wait(0x40, 0x44);
        Assert.DoesNotContain("refused", arena.Blocks.Describe(Writer));
        for (var wait = 0; wait < 40; wait++) arena.Wait(0x40);
        Assert.Equal("place", arena.Blocks.WhyWaited(Writer, Elsewhere + 0x40, Elsewhere + 0x50));
        for (var wait = 0; !provenBefore && wait < 2; wait++) arena.Wait(OtherBlock + 0x40);
        var serial = arena.Write();
        Assert.Equal((serial, 0ul), (arena.Pending(0x40), arena.Pending(OtherBlock + 0x40)));
        Assert.Contains("places_refused=1", arena.Blocks.TakeCounters());
    }

    // It does make constants wherever it is, in one block after the other: everywhere before long, though each of them saw it once.
    [Fact]
    public void ASingleSuspectInEveryBlockIsRefusedEverywhere()
    {
        var arena = new ConstantArena(this);
        arena.Blocks.Enter(0, 1, Elsewhere, (MetalCommandBlocks.MaxSoleBlocks + 1) * (ulong)MetalCommandBlocks.BlockBytes);
        for (var strike = 0ul; strike < MetalCommandBlocks.MaxSoleBlocks; strike++)
        {
            Assert.DoesNotContain("refused", arena.Blocks.Describe(Writer));
            arena.Wait((strike * MetalCommandBlocks.BlockBytes) + 0x40, (strike * MetalCommandBlocks.BlockBytes) + 0x44);
        }

        Assert.Contains($":refused*{MetalCommandBlocks.MaxSoleBlocks}", arena.Blocks.Describe(Writer));
        Assert.False(arena.Blocks.IsTrusted(Writer));
    }

    // The buffer it fills in changes again and again: that is one block, however often.
    [Fact]
    public void ASingleSuspectInOneBlockIsNotRefusedEverywhere()
    {
        var arena = new ConstantArena(this);
        for (var strike = 0; strike < MetalCommandBlocks.MaxSoleBlocks * 2; strike++) arena.Wait(0x40, 0x44);
        Assert.DoesNotContain("refused", arena.Blocks.Describe(Writer));
    }

    // The submission has ended when the change is seen, so the guest may have made it: the block is proven again by twice the waits,
    // each time, and nobody is refused for it.
    [Fact]
    public void AnUnclearChangeOfAConstantDoublesTheProofsOfItsBlock()
    {
        var arena = TwoBlocks();
        var submission = 1ul;
        for (var round = 1; round <= MetalCommandBlocks.MaxPlaceStrikes + 1; round++)
        {
            var serial = arena.Write();
            Assert.Equal(0ul, arena.Pending(0x40));
            _ = arena.Blocks.Leave(0, submission, serial);
            At(Elsewhere + 0x44)++;
            arena.Done(serial);
            Assert.Equal((0L, (long)round), (arena.Blocks.Checked.Changed, arena.Blocks.Checked.Unclear));
            arena.Blocks.Enter(0, ++submission, Elsewhere, 64);
            arena.Blocks.Enter(0, submission, Elsewhere + OtherBlock, 64);
            for (var wait = 0; wait < 2 << round; wait++) arena.Wait(0x40);
        }

        _ = arena.Write();
        Assert.Equal((0ul, 0ul), (arena.Pending(0x40), arena.Pending(OtherBlock + 0x40)));
    }

    // Only the words of a read are the read's: a record the program makes beside them, in their line, where nobody read, takes the
    // page until it was compared again, and no trust.
    [Fact]
    public void AStoreBesideTheWordsThatWereReadTakesThePageAlone()
    {
        var arena = new ConstantArena(this);
        arena.Wait(0x40);
        arena.Wait(0x40);
        var serial = arena.Write();
        Assert.Equal(0ul, arena.Pending(0x100, 4));
        At(Elsewhere + 0x120)++;
        arena.Done(serial);
        Assert.Equal(0L, arena.Blocks.Checked.Changed);
        Assert.True(arena.Blocks.IsTrusted(Writer));
        serial = arena.Write();
        Assert.Equal((serial, 0ul), (arena.Pending(0x100, 4), arena.Pending(9 * Page, 4)));
    }

    // Resolvers ask while the worker compares. The page is compared, and has changed, between a resolver's look at whether it
    // counts and its copy of the block: the next write is not left out over it.
    [Fact]
    public void APageThatChangesWhileItIsAskedAboutIsWaitedFor()
    {
        Action? between = null;
        var blocks = new MetalCommandBlocks((address, bytes) =>
        {
            _memory.AsSpan((int)(address - Arena), bytes.Length).CopyTo(bytes);
            return true;
        })
        {
            ProofsNeeded = 1,
            ComparedBlocksOnly = true,
            BeforeCopy = () => Interlocked.Exchange(ref between, null)?.Invoke(),
        };
        blocks.Enter(0, 1, Elsewhere, MetalCommandBlocks.BlockBytes);
        bool Watch(ulong at, ulong serial, ulong completed, bool waits = false) =>
            blocks.Watch(Elsewhere + at, Elsewhere + at + 16, Writer, serial, completed, waits);

        Assert.True(Watch(0x40, 1, 0, waits: true));
        At(Elsewhere + (5 * Page))++;
        _ = blocks.Check(static () => 1);
        Assert.False(Watch(5 * Page, 2, 1));
        Assert.True(Watch(9 * Page, 2, 1));

        At(Elsewhere + (9 * Page) + 0x100)++;
        HashSet<ulong>? lost = null;
        between = () => lost = blocks.Check(static () => 2);
        Assert.False(Watch(9 * Page, 3, 1));
        Assert.NotNull(lost);
        Assert.False(Watch(9 * Page, 3, 2));
    }

    // The memory was gone for one comparison: nothing counts there until it was compared again.
    [Fact]
    public void ABlockThatCouldNotBeReadLosesItsPages()
    {
        var readable = true;
        var blocks = new MetalCommandBlocks((_, bytes) => { bytes.AsSpan().Clear(); return readable; }) { ProofsNeeded = 1, ComparedBlocksOnly = true };
        blocks.Enter(0, 1, Elsewhere, 64);
        Assert.True(blocks.Watch(Elsewhere, Elsewhere + 64, Writer, 1, 0, waits: true));
        Assert.Null(blocks.Check(() => 1));
        Assert.True(blocks.Watch(Elsewhere, Elsewhere + 64, Writer, 2, 1));
        readable = false;
        Assert.NotNull(blocks.Check(() => 2));
        readable = true;
        Assert.False(blocks.Watch(Elsewhere, Elsewhere + 64, Writer, 3, 2));
    }

    // A difference, and each time the submission has ended when it is seen: nothing tells the program from the guest. It is
    // waited for twice as long each time, and refused as soon as one of those waits sees it store there.
    [Fact]
    public void AnUnclearWriterIsProvenByTwiceTheWaitsEachTime()
    {
        Trust(Writer);
        var submission = 1ul;
        for (var round = 1; round <= 3; round++)
        {
            var serial = Note(Writer);
            Assert.Equal(0ul, _ranges.PendingSerial(Table, 64, _completed, MetalHostRead.Commands));
            _ = _blocks.Leave(0, submission, serial);
            At(Table + 4)++;
            Complete(serial);
            Assert.Equal((0L, (long)round), (_blocks.Checked.Changed, _blocks.Checked.Unclear));
            Assert.False(_blocks.IsTrusted(Writer));
            _blocks.Enter(0, ++submission, Commands, 0x4000);
            for (var wait = 1; round < 3 && wait <= 2 << round; wait++)
            {
                Wait(Writer);
                Assert.Equal(wait == 2 << round, _blocks.IsTrusted(Writer));
            }
        }

        Wait(Writer, () => At(Table + 4)++);
        Assert.Equal(1, _blocks.Checked.Changed);
        for (var wait = 0; wait < 40; wait++) Wait(Writer);
        Assert.False(_blocks.IsTrusted(Writer));
    }

    // The guest has taken the memory away when the block is to be compared.
    [Fact]
    public void ABlockThatCannotBeReadIsNoProof()
    {
        var readable = true;
        var blocks = new MetalCommandBlocks((_, bytes) => { bytes.AsSpan().Clear(); return readable; }) { ProofsNeeded = 1 };
        blocks.Enter(0, 1, Commands, 0x4000);
        Assert.True(blocks.Watch(Table, Table + 64, Writer, 1, 0));
        readable = false;
        Assert.Null(blocks.Check(() => 1));
        Assert.False(blocks.IsTrusted(Writer));
        Assert.Equal((0L, 0L, 0L, 0L), blocks.Checked);
        Assert.Equal((0L, 1L), blocks.CheckedApart);
        readable = true;
        Assert.True(blocks.Watch(Table, Table + 64, Writer, 2, 1));
        Assert.Null(blocks.Check(() => 2));
        Assert.True(blocks.IsTrusted(Writer));
    }
}
