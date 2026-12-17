// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// Owed command-processor stores (WRITE_DATA the CPU lands when its submission completes) against an unbounded GPU writer,
// a failed submission, a posted word copy between two stores, and two stores over one word.
public sealed partial class CompletionLandedWriteSceneTests
{
    // An owed store over part of a posted copy's source, then the copy, then an owed store over part of the copy's
    // destination: upstream writes all three at their packets, so the destination is [o0, A1, A2, B].
    [Fact]
    public void AnOwedStoreAPostedCopyAndASecondOwedStoreLandInGuestOrder()
    {
        var saved = MetalRenderHost.PostedWordCopyHostStore;
        MetalRenderHost.PostedWordCopyHostStore = true;
        try
        {
            using var rig = CreateRig(gpuLabels: false);
            if (rig is null) return;
            var host = rig.Host;
            var source = rig.Memory.Allocate(16);
            var destination = rig.Memory.Allocate(64);
            rig.Memory.Write<uint>(source, [0xAAAA0000, 0xAAAA0001, 0xAAAA0002, 0xAAAA0003]);
            rig.Memory.Write(destination, new byte[64]);
            rig.Drain();
            bool posted;
            uint[] whileOwed;
            using (var hold = new LandingHold(host))
            {
                OpenBuffer(rig);
                host.RecordCommandProcessorWrite(source + 4, MemoryMarshal.AsBytes(new uint[] { 0x11111111, 0x22222222 }.AsSpan()), "WRITE_DATA");
                posted = PostWordCopy(host, destination, source, 4, 4);
                OpenBuffer(rig);
                host.RecordCommandProcessorWrite(destination + 12, BitConverter.GetBytes(0xBBBBBBBBu), "WRITE_DATA");
                var overlay = new byte[16];
                host.TryReadGuest(destination, overlay);
                whileOwed = Words32(overlay);
                hold.Release();
                rig.Drain();
            }

            var final = Words32(rig.Memory.ReadRaw(destination, 16));
            Output.WriteLine($"posted={posted} whileOwed=[{string.Join(",", whileOwed.Select(w => w.ToString("X8")))}] " +
                $"final=[{string.Join(",", final.Select(w => w.ToString("X8")))}]");
            uint[] expected = [0xAAAA0000, 0x11111111, 0x22222222, 0xBBBBBBBB];
            Assert.True(posted, "the posted copy was refused");
            Assert.Equal(expected, whileOwed);
            Assert.Equal(expected, final);
            Assert.Empty(rig.Fatals);
        }
        finally
        {
            MetalRenderHost.PostedWordCopyHostStore = saved;
        }
    }

    // Two owed stores over one word: a reader on another thread sees the later one while both are owed and after the
    // first has landed, and the later one is what memory keeps.
    [Fact]
    public void AReaderWhileTwoStoresAreOwedOverOneWordSeesTheLater()
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var word = rig.Memory.Allocate(64);
        rig.Memory.Write<uint>(word, [0x0BAD0BAD]);
        rig.Drain();
        using var first = new ManualResetEventSlim();
        using var rest = new ManualResetEventSlim();
        var landings = 0;
        host.CompletionStoreLandingForTest = () =>
        {
            if (Interlocked.Increment(ref landings) == 1) first.Wait(10_000); else rest.Wait(10_000);
        };
        uint whileBoth, afterFirst;
        try
        {
            OpenBuffer(rig);
            host.RecordCommandProcessorWrite(word, BitConverter.GetBytes(0xAAAAAAAAu), "WRITE_DATA");
            OpenBuffer(rig);
            host.RecordCommandProcessorWrite(word, BitConverter.GetBytes(0xBBBBBBBBu), "WRITE_DATA");
            var bytes = new byte[4];
            Assert.True(Task.Run(() => host.TryReadGuest(word, bytes)).Wait(5000));
            whileBoth = BitConverter.ToUInt32(bytes);
            first.Set();
            var deadline = Environment.TickCount64 + 2000;
            while (Words32(rig.Memory.ReadRaw(word, 4))[0] != 0xAAAAAAAAu && Environment.TickCount64 < deadline) Thread.Sleep(1);
            Assert.True(Task.Run(() => host.TryReadGuest(word, bytes)).Wait(5000));
            afterFirst = BitConverter.ToUInt32(bytes);
        }
        finally
        {
            first.Set();
            rest.Set();
            rig.Drain();
            host.CompletionStoreLandingForTest = null;
        }

        Output.WriteLine($"whileBoth=0x{whileBoth:X8} afterFirst=0x{afterFirst:X8}");
        Assert.Equal(0xBBBBBBBBu, whileBoth);
        Assert.Equal(0xBBBBBBBBu, afterFirst);
        Assert.Equal(0xBBBBBBBBu, Words32(rig.Memory.ReadRaw(word, 4))[0]);
        Assert.Empty(rig.Fatals);
    }

    // An unbounded GPU write (a shader storing through the page table with no known range) cleared the overlay, the
    // owed store's held entry with it, while the store had not landed: a poll then read the bytes from before the
    // WRITE_DATA. The unbounded writer now lands every owed store first (it must end up on top of them), so none is
    // held when the overlay is cleared.
    [Fact]
    public void APollAfterAnUnboundedWriteSeesTheOwedStore()
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var label = rig.Memory.Allocate(64);
        rig.Memory.Write<uint>(label, [1u]);
        rig.Drain();
        uint read, landedBeforeWriter;
        int heldAfter;
        using (var hold = new LandingHold(host))
        {
            OpenBuffer(rig);
            host.RecordCommandProcessorWrite(label, BitConverter.GetBytes(0u), "WRITE_DATA");
            OpenBuffer(rig);
            host.NoteUnboundedGuestMemoryWrite();
            landedBeforeWriter = Words32(rig.Memory.ReadRaw(label, 4))[0];
            heldAfter = host.HeldOverlayEntriesForTest;
            var bytes = new byte[4];
            host.TryReadGuestWaitOperand(label, bytes, commitPendingWrite: true);
            read = BitConverter.ToUInt32(bytes);
            hold.Release();
            rig.Drain();
            Assert.Equal(0, hold.TimedOut);
        }

        Output.WriteLine($"poll=0x{read:X8} memoryAfterWriter=0x{landedBeforeWriter:X8} held={heldAfter}");
        Assert.True(read == 0u, $"a poll after WRITE_DATA 0 and an unbounded write read 0x{read:X8}");
        Assert.True(landedBeforeWriter == 0u, $"the unbounded writer was recorded before the owed store landed: 0x{landedBeforeWriter:X8}");
        Assert.Equal(0, heldAfter);
        Assert.Empty(rig.Fatals);
    }

    // Store A (submission S1, which succeeded) and store B (S2, which failed) into one word. The completion thread was
    // writing A when the worker found S2 failed: the worker skipped A as claimed, wrote B and went on, and A's write then
    // landed over B. A failed submission's completion work now runs on the completion thread, after S1's. S2 is a buffer
    // the GPU discarded (the failure injection: never committed, never signalled), and the test stands in for its
    // completion handler (RecordFinished), the one way a failure reaches the completion queue.
    [Fact]
    public void AFailedSubmissionsStoreLandsAfterAnEarlierStoreStillLanding()
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var queue = host.Completions;
        var word = rig.Memory.Allocate(64);
        var destination = rig.Memory.Allocate(64);
        var scratch = rig.Memory.Allocate(256, 256);
        rig.Memory.Write<uint>(word, [0x0BAD0BAD]);
        rig.Memory.Write(destination, new byte[64]);
        rig.Memory.Write(scratch, new byte[256]);
        rig.Drain();
        var savedErrors = host.ErrorLines;
        host.ErrorLines = new StringWriter();
        using var landingA = new ManualResetEventSlim();
        using var releaseA = new ManualResetEventSlim();
        using var committed = new ManualResetEventSlim();
        var landings = 0;
        host.CompletionStoreLandingForTest = () =>
        {
            if (Interlocked.Increment(ref landings) == 1)
            {
                landingA.Set();
                releaseA.Wait(10_000);
            }
        };
        bool readerReturnedWhileALanding;
        Task? reader = null;
        try
        {
            OpenBuffer(rig);
            host.RecordCommandProcessorWrite(word, BitConverter.GetBytes(0xAAAAAAAAu), "WRITE_DATA");
            host.FlushCommandBuffer();
            Assert.True(landingA.Wait(5000), "store A's landing did not start");
            // GPU work of its own, so that B rides a later submission than A (with nothing recorded since the commit, a
            // completion rides the committed one: a label cannot open one while a store is owed).
            host.FillGuestMemory(scratch, 256, 0x5EED5EEDu, allowHost: false);
            var failing = host.SubmissionSerial;
            Assert.Equal(failing, host.LastWorkSerial);
            host.SubmissionFailureInjection = serial =>
            {
                if (serial != failing) return 0;
                committed.Set();
                return MetalCompletionQueue.OutOfMemoryErrorCode;
            };
            host.RecordCommandProcessorWrite(word, BitConverter.GetBytes(0xBBBBBBBBu), "WRITE_DATA");
            reader = Task.Run(() => host.CopyGuestMemory(destination, word, 4));
            Assert.True(committed.Wait(5000), "the failing submission was not committed");
            Task.Run(() => queue.RecordFinished(failing, MetalCompletionQueue.OutOfMemoryErrorCode, "injected: out of memory")).Wait();
            readerReturnedWhileALanding = reader.Wait(1000);
            releaseA.Set();
            Assert.True(reader.Wait(10_000), "the reader of the failed submission's store did not return");
        }
        finally
        {
            releaseA.Set();
            host.SubmissionFailureInjection = null;
            if (LetGoOfAStuckReader(host, reader))
            {
                rig.Drain();
            }

            host.CompletionStoreLandingForTest = null;
            host.ErrorLines = savedErrors;
        }

        var final = Words32(rig.Memory.ReadRaw(word, 4))[0];
        var copied = Words32(rig.Memory.ReadRaw(destination, 4))[0];
        Output.WriteLine($"final=0x{final:X8} copied=0x{copied:X8} readerReturnedWhileALanding={readerReturnedWhileALanding}");
        Assert.True(final == 0xBBBBBBBBu, $"the older store landed over the failed submission's later one: 0x{final:X8}");
        Assert.Equal(0xBBBBBBBBu, copied);
        Assert.False(readerReturnedWhileALanding, "the reader went on while an older store into its bytes was still landing");
        Assert.Empty(rig.Fatals);
    }

    // The two failed-submission designs joined: the out-of-memory recovery's per-serial outcome, which the completion
    // handler sets (RecordFinished), is what releases the failed serial to the completion queue (ReleaseFailedThrough).
    // S2 runs out of memory while it carries an owed command-processor store B over the word S1's store A is still
    // landing into, and an end-of-pipe label. Nothing signals S2 again, and the reader of B is the worker. B lands after
    // A, S2's label after S1's work, the reader returns, and the worker counts the failure and runs its recovery once.
    // Without the link from the handler's outcome to the release, the reader waits for good.
    [Fact]
    public void AnOutOfMemoryFailureBehindALandingStoreLandsItsStoreAndLabelInSerialOrderAndRecoversOnce()
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var queue = host.Completions;
        var word = rig.Memory.Allocate(64);
        var label = rig.Memory.Allocate(64);
        var destination = rig.Memory.Allocate(64);
        var scratch = rig.Memory.Allocate(256, 256);
        rig.Memory.Write<uint>(word, [0x0BAD0BAD]);
        rig.Memory.Write(label, new byte[64]);
        rig.Memory.Write(destination, new byte[64]);
        rig.Memory.Write(scratch, new byte[256]);
        rig.Drain();
        var savedErrors = host.ErrorLines;
        var errors = new StringWriter();
        host.ErrorLines = errors;
        using var landingA = new ManualResetEventSlim();
        using var releaseA = new ManualResetEventSlim();
        using var committed = new ManualResetEventSlim();
        var landings = 0;
        host.CompletionStoreLandingForTest = () =>
        {
            if (Interlocked.Increment(ref landings) == 1)
            {
                landingA.Set();
                releaseA.Wait(10_000);
            }
        };
        var oomBefore = host.OutOfMemoryFailures;
        var failedBefore = queue.FailedSubmissions;
        _ = host.TakeFailedSubmissionStores();
        ulong failing = 0;
        bool readerReturnedWhileALanding;
        ulong labelWhileALanding;
        var readerReturned = false;
        Task? reader = null;
        try
        {
            OpenBuffer(rig);
            host.RecordCommandProcessorWrite(word, BitConverter.GetBytes(0xAAAAAAAAu), "WRITE_DATA");
            host.FlushCommandBuffer();
            Assert.True(landingA.Wait(5000), "store A's landing did not start");
            host.FillGuestMemory(scratch, 256, 0x5EED5EEDu, allowHost: false);
            failing = host.SubmissionSerial;
            Assert.Equal(failing, host.LastWorkSerial);
            host.SubmissionFailureInjection = serial =>
            {
                if (serial != failing) return 0;
                committed.Set();
                return MetalCompletionQueue.OutOfMemoryErrorCode;
            };
            host.RecordCommandProcessorWrite(word, BitConverter.GetBytes(0xBBBBBBBBu), "WRITE_DATA");
            host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write32, 1, label, 0x5EC0DD02));
            reader = Task.Run(() => host.CopyGuestMemory(destination, word, 4));
            Assert.True(committed.Wait(5000), "the failing submission was not committed");
            // The handler's thread, as Metal runs it: the outcome is all the test gives.
            Task.Run(() => queue.RecordFinished(failing, MetalCompletionQueue.OutOfMemoryErrorCode, "injected: out of memory")).Wait();
            readerReturnedWhileALanding = reader.Wait(1000);
            labelWhileALanding = Words32(rig.Memory.ReadRaw(label, 4))[0];
            releaseA.Set();
            readerReturned = reader.Wait(10_000);
            Assert.True(readerReturned, "the reader of the failed submission's store did not return");
            // The worker takes the failure at its next step: counted, reported, memory released after it.
            host.PollGpuCompletions();
            host.PollGpuCompletions();
        }
        finally
        {
            releaseA.Set();
            host.SubmissionFailureInjection = null;
            if (LetGoOfAStuckReader(host, reader) && readerReturned)
            {
                rig.Drain();
            }

            host.CompletionStoreLandingForTest = null;
            host.ErrorLines = savedErrors;
        }

        var final = Words32(rig.Memory.ReadRaw(word, 4))[0];
        var copied = Words32(rig.Memory.ReadRaw(destination, 4))[0];
        var landedLabel = Words32(rig.Memory.ReadRaw(label, 4))[0];
        var stores = host.TakeFailedSubmissionStores();
        Output.WriteLine(
            $"failing={failing} final=0x{final:X8} copied=0x{copied:X8} label=0x{landedLabel:X8} " +
            $"labelWhileALanding=0x{labelWhileALanding:X8} readerReturnedWhileALanding={readerReturnedWhileALanding} " +
            $"stores={stores} oom={host.OutOfMemoryFailures - oomBefore} completed={host.CompletedSerial} errors={errors}");
        Assert.True(final == 0xBBBBBBBBu, $"the older store landed over the failed submission's later one: 0x{final:X8}");
        Assert.Equal(0xBBBBBBBBu, copied);
        Assert.False(readerReturnedWhileALanding, "the reader went on while an older store into its bytes was still landing");
        Assert.True(labelWhileALanding == 0, $"the failed submission's label landed before the earlier submission's work: 0x{labelWhileALanding:X8}");
        Assert.Equal(0x5EC0DD02u, landedLabel);
        Assert.Equal(1L, stores);
        Assert.Contains("A submission that carries command-processor stores failed", errors.ToString());
        Assert.Equal(1L, host.OutOfMemoryFailures - oomBefore);
        Assert.Equal(1L, queue.FailedSubmissions - failedBefore);
        Assert.True(host.CompletedSerial >= failing, $"completed={host.CompletedSerial} failing={failing}");
        Assert.Empty(rig.Fatals);
    }

    // A row that failed with its reader still waiting for a serial nothing will release: the reader is let go (the waits
    // are cancelled, then resumed) before the host is disposed under it. False when the reader had to be let go.
    internal static bool LetGoOfAStuckReader(MetalRenderHost host, Task? reader)
    {
        if (reader is null || reader.IsCompleted)
        {
            return true;
        }

        host.Completions.CancelWaits();
        try
        {
            reader.Wait(10_000);
        }
        catch (AggregateException)
        {
        }
        finally
        {
            host.Completions.ResumeWaits();
        }

        return false;
    }
}
