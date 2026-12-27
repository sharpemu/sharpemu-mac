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
        for (var pass = 0; pass < 2000; pass++)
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
        // the block has to be compared again.
        At(Elsewhere + 0x8000)++;
        var next = Write();
        Assert.Equal(0ul, ranges.PendingSerial(Elsewhere, 64, _completed, MetalHostRead.Program));
        Done(serial);
        Assert.Equal(0ul, ranges.PendingSerial(Elsewhere, 64, _completed, MetalHostRead.Program));
        Done(next);
        Assert.True(blocks.IsTrusted(Writer));
        var last = Write();
        Assert.Equal(last, ranges.PendingSerial(Elsewhere, 64, _completed, MetalHostRead.Program));
        Assert.Equal(0ul, ranges.PendingSerial(Elsewhere + (2 * block), 64, _completed, MetalHostRead.Program));
    }

    private MetalCommandBlocks Constants() => new((address, bytes) =>
    {
        _memory.AsSpan((int)(address - Arena), bytes.Length).CopyTo(bytes);
        return true;
    }) { ProofsNeeded = 2, ComparedBlocksOnly = true };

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
