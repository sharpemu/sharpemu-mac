// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// Readers and writers of a command-processor store the host lands when its submission completes, which no record-time
// wait covers: the posted word copy (source and destination), a look-ahead resolution on another thread, a wait packet's
// poll, and a reader waiting on a store whose submission failed. Each scene opens a command buffer first, so the store
// rides a real submission, and holds the store's landing (the completion thread lagging) until a reader waits for it.
public sealed partial class CompletionLandedWriteSceneTests
{
    private static uint[] Words32(byte[] bytes) =>
        Enumerable.Range(0, bytes.Length / 4).Select(word => BitConverter.ToUInt32(bytes, word * 4)).ToArray();

    // A GPU-copied write opens a command buffer; the host-path store recorded next commits it at its packet.
    private static void OpenBuffer(SceneRig rig)
    {
        rig.Host.GpuTimedLabels = true;
        rig.Host.RecordCommandProcessorWrite(rig.Memory.Allocate(64), BitConverter.GetBytes(0x5EED5EEDu), "open");
        rig.Host.GpuTimedLabels = false;
    }

    // Holds the store's landing until a reader waits for it (or 10 s pass, counted).
    private sealed class LandingHold : IDisposable
    {
        private readonly MetalRenderHost _host;
        private readonly ManualResetEventSlim _release = new();
        private int _timedOut;

        public LandingHold(MetalRenderHost host)
        {
            _host = host;
            host.CompletionStoreWaitForTest = _release.Set;
            host.CompletionStoreLandingForTest = () =>
            {
                if (!_release.Wait(10_000))
                {
                    Interlocked.Increment(ref _timedOut);
                }
            };
        }

        public int TimedOut => Volatile.Read(ref _timedOut);

        public void Release() => _release.Set();

        public void Dispose()
        {
            _release.Set();
            _host.CompletionStoreLandingForTest = null;
            _host.CompletionStoreWaitForTest = null;
        }
    }

    private static bool PostWordCopy(MetalRenderHost host, ulong destination, ulong source, ulong sourceWords, ulong words)
    {
        var deadline = Environment.TickCount64 + 3000;
        while (Environment.TickCount64 < deadline)
        {
            if (((IRenderHost)host).TryPostWordCopy(destination, source, sourceWords, words))
            {
                return true;
            }

            Thread.Sleep(2);
        }

        return false;
    }

    // The default (host-store) posted word copy read its source with _memory.TryRead once the GPU had finished the store's
    // submission, before the completion thread landed the store: the destination kept the old words for good.
    [Fact]
    public void APostedWordCopyReadsTheStoreOwedOverItsSource()
    {
        var saved = MetalRenderHost.PostedWordCopyHostStore;
        MetalRenderHost.PostedWordCopyHostStore = true;
        try
        {
            using var rig = CreateRig(gpuLabels: false);
            if (rig is null) return;
            var host = rig.Host;
            var source = rig.Memory.Allocate(16);
            var destination = rig.Memory.Allocate(1024 * 4);
            uint[] old = [0xAAAA0001, 0xAAAA0002, 0xAAAA0003, 0xAAAA0004];
            uint[] written = [0x11111111, 0x22222222, 0x33333333, 0x44444444];
            rig.Memory.Write<uint>(source, old);
            rig.Memory.Write(destination, new byte[1024 * 4]);
            rig.Drain();
            bool posted;
            using (var hold = new LandingHold(host))
            {
                OpenBuffer(rig);
                host.RecordCommandProcessorWrite(source, MemoryMarshal.AsBytes(written.AsSpan()), "WRITE_DATA");
                posted = PostWordCopy(host, destination, source, 4, 1024);
                var now = Words32(rig.Memory.ReadRaw(destination, 16));
                Output.WriteLine($"posted={posted} hostStores={host.PostedWordCopyHostStores} destination[0]=0x{now[0]:X8}");
                hold.Release();
                rig.Drain();
                Assert.Equal(0, hold.TimedOut);
            }

            var final = Words32(rig.Memory.ReadRaw(destination, 1024 * 4));
            // Without the landing before the source check, the copy is refused rather than reading stale words: the
            // owed store's held overlay entry over the source refuses it (IsCopySourceFinal) for as long as the store is
            // owed, so no scene can make it read the source before the store; the refusal is what this row sees then.
            Assert.True(posted, "the posted copy was refused: the store owed over its source did not land before the source check");
            for (var word = 0; word < 1024; word++)
            {
                Assert.True(written[word % 4] == final[word],
                    $"the posted copy read its source before the owed store: destination[{word}]=0x{final[word]:X8}");
            }

            Assert.Empty(rig.Fatals);
        }
        finally
        {
            MetalRenderHost.PostedWordCopyHostStore = saved;
        }
    }

    // The thread counts of an indirect dispatch are read on the GPU where it sits in the stream, by the guard it shares or by
    // a conversion of its own: a store the host still owes them has to land first, as for counts in groups.
    [Theory]
    [InlineData(0x21u, true)]
    [InlineData(0x21u, false)]
    [InlineData(0x1u, true)]
    public void AnIndirectDispatchReadsTheCountsTheHostStillOwes(uint initiator, bool guarded)
    {
        var saved = LiveSwitches.OverlapThreadDispatch.Value;
        try
        {
            LiveSwitches.OverlapThreadDispatch.SetNow(guarded ? 1 : 0);
            using var rig = CreateRig(gpuLabels: false);
            if (rig is null) return;
            const uint threads = 64;
            var counts = rig.Memory.Allocate(16);
            var output = rig.Memory.Allocate(threads * 8, 256);
            rig.Memory.Write<uint>(counts, [0, 1, 1]);
            rig.Memory.Write<uint>(output, Enumerable.Repeat(0xFFFFFFFFu, (int)threads * 2).ToArray());
            rig.Drain();
            using (var hold = new LandingHold(rig.Host))
            {
                OpenBuffer(rig);
                rig.Host.RecordCommandProcessorWrite(counts, BitConverter.GetBytes(initiator == 1 ? 1u : threads), "WRITE_DATA");
                var pm4 = rig.ComputeSetup(new ScenePm4(), ComputeScenePrograms.MultiDimX,
                    [.. Descriptors.Buffer(output, 8, threads, 20), threads, 1u, threads, 1u, 1u], threads);
                pm4.DispatchIndirect(counts, initiator);
                rig.Submit(pm4);
                Assert.Equal(0, hold.TimedOut);
            }

            Assert.Empty(rig.Fatals);
            Assert.Equal((int)threads, Words32(rig.Memory.ReadRaw(output, (int)threads * 8)).Where((word, index) => index % 2 == 0 && word != 0xFFFFFFFF).Count());
        }
        finally
        {
            LiveSwitches.OverlapThreadDispatch.SetNow(saved);
        }
    }

    // An owed store into the destination landed after the host-stored copy and overwrote the copy, which the guest made
    // later.
    [Fact]
    public void APostedWordCopyLandsAfterTheStoreOwedOverItsDestination()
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
            uint[] copied = [0x11111111, 0x22222222, 0x33333333, 0x44444444];
            rig.Memory.Write<uint>(source, copied);
            rig.Memory.Write(destination, new byte[64]);
            rig.Drain();
            bool posted;
            using (var hold = new LandingHold(host))
            {
                OpenBuffer(rig);
                host.RecordCommandProcessorWrite(destination, BitConverter.GetBytes(0xDEAD0001u), "WRITE_DATA");
                posted = PostWordCopy(host, destination, source, 4, 4);
                hold.Release();
                rig.Drain();
                Assert.Equal(0, hold.TimedOut);
            }

            var final = Words32(rig.Memory.ReadRaw(destination, 16));
            Output.WriteLine($"posted={posted} destination[0]=0x{final[0]:X8}");
            Assert.True(posted, "the posted copy was refused");
            Assert.True(final.SequenceEqual(copied),
                $"the owed store into the destination landed over the later copy: destination[0]=0x{final[0]:X8}");
            Assert.Empty(rig.Fatals);
        }
        finally
        {
            MetalRenderHost.PostedWordCopyHostStore = saved;
        }
    }

    // A look-ahead resolution (ParallelProgramPrefetch's thread) while the store is owed read the old bytes, and its take
    // accepted them. It now reads the bytes as written or is abandoned (the worker redoes it).
    [Fact]
    public void AResolvingThreadSeesTheOwedStore()
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var table = rig.Memory.Allocate(64);
        rig.Memory.Write<uint>(table, [0x0BAD0BAD, 0x0BAD0BAD]);
        rig.Drain();
        object? assumptions = null;
        uint word = 0, bytesWord = 0;
        Exception? thrown = null;
        bool current, after;
        var concurrent = (IConcurrentResolveHost)host;
        using (var hold = new LandingHold(host))
        {
            OpenBuffer(rig);
            host.RecordCommandProcessorWrite(table, BitConverter.GetBytes(0xC0FFEE11u), "WRITE_DATA");
            var thread = new Thread(() =>
            {
                concurrent.BeginConcurrentResolve();
                try
                {
                    var bytes = new byte[4];
                    host.TryReadGuest(table, bytes);
                    bytesWord = BitConverter.ToUInt32(bytes);
                    host.TryReadGuestWord(table, out word);
                }
                catch (Exception exception)
                {
                    thrown = exception;
                }
                finally
                {
                    assumptions = concurrent.EndConcurrentResolve();
                }
            });
            thread.Start();
            thread.Join();
            current = concurrent.IsStillCurrent(assumptions!);
            Output.WriteLine($"resolver bytes=0x{bytesWord:X8} word=0x{word:X8} thrown={thrown?.GetType().Name} stillCurrent={current}");
            hold.Release();
            rig.Drain();
            after = concurrent.IsStillCurrent(assumptions!);
        }

        concurrent.ReleaseAssumptions(assumptions!);
        Assert.True(bytesWord == 0xC0FFEE11u, $"a resolving thread's byte read missed the owed store: 0x{bytesWord:X8}");
        Assert.True(thrown is SharpEmu.Libs.Gpu.Scheduling.GpuFatal.AbandonedWorkException || word == 0xC0FFEE11u,
            $"a resolution read the word from before an owed store and stands: word=0x{word:X8} thrown={thrown}");
        Assert.True(thrown is not null || (current && after), "a resolution that read the store's bytes was refused");
        Assert.Empty(rig.Fatals);
    }

    // A look-ahead resolution that read the bytes before the store's packet was recorded is refused at its take, before
    // and after the store lands (upstream writes the bytes at the packet, ahead of the draw the resolution is for).
    [Fact]
    public void AResolutionThatReadTheBytesBeforeTheOwedStoreIsRefused()
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var table = rig.Memory.Allocate(64);
        rig.Memory.Write<uint>(table, [0x0BAD0BAD, 0x0BAD0BAD]);
        rig.Drain();
        var concurrent = (IConcurrentResolveHost)host;
        object? assumptions = null;
        uint word = 0;
        using var hold = new LandingHold(host);
        // The buffer opens before the resolution begins, so only the store itself can refuse it.
        OpenBuffer(rig);
        var thread = new Thread(() =>
        {
            concurrent.BeginConcurrentResolve();
            try
            {
                host.TryReadGuestWord(table, out word);
            }
            finally
            {
                assumptions = concurrent.EndConcurrentResolve();
            }
        });
        thread.Start();
        thread.Join();
        host.RecordCommandProcessorWrite(table, BitConverter.GetBytes(0xC0FFEE11u), "WRITE_DATA");
        var owed = concurrent.IsStillCurrent(assumptions!);
        hold.Release();
        rig.Drain();
        var landed = concurrent.IsStillCurrent(assumptions!);

        concurrent.ReleaseAssumptions(assumptions!);
        Output.WriteLine($"word=0x{word:X8} currentWhileOwed={owed} currentAfterLanding={landed}");
        Assert.Equal(0x0BAD0BADu, word);
        Assert.False(owed, "a resolution that read the bytes before the store stands while it is owed");
        Assert.False(landed, "a resolution that read the bytes before the store stands after it landed");
        Assert.Empty(rig.Fatals);
    }

    // A WAIT_REG_MEM poll after WRITE_DATA 0 read the 1 from before the store, so a wait for 1 passed.
    [Fact]
    public void APollSeesTheOwedStore()
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var label = rig.Memory.Allocate(64);
        rig.Memory.Write<uint>(label, [1u]);
        rig.Drain();
        uint polled, read;
        bool finished;
        using (var hold = new LandingHold(host))
        {
            OpenBuffer(rig);
            host.RecordCommandProcessorWrite(label, BitConverter.GetBytes(0u), "WRITE_DATA");
            var bytes = new byte[4];
            host.TryReadGuestWaitOperand(label, bytes, commitPendingWrite: true);
            polled = BitConverter.ToUInt32(bytes);
            var plain = new byte[4];
            var readTask = Task.Run(() => host.TryReadGuest(label, plain));
            finished = readTask.Wait(5000);
            read = finished ? BitConverter.ToUInt32(plain) : 0xFFFFFFFF;
            Output.WriteLine($"poll=0x{polled:X8} plainReadOtherThread=0x{read:X8} finished={finished}");
            hold.Release();
            rig.Drain();
        }

        Assert.True(polled == 0u, $"a poll after WRITE_DATA 0 read 0x{polled:X8}");
        Assert.True(finished && read == 0u, $"a read from another thread after WRITE_DATA 0 read 0x{read:X8}");
        Assert.Equal(0u, Words32(rig.Memory.ReadRaw(label, 4))[0]);
        Assert.Empty(rig.Fatals);
    }

    // A parse-time host write, a DMA copy and a fill after an owed store into their destination: the store landed after
    // them and overwrote the newer bytes.
    [Theory]
    [InlineData("host write")]
    [InlineData("dma copy")]
    [InlineData("fill")]
    public void AWriteAfterTheOwedStoreOverItsBytesWins(string writer)
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var destination = rig.Memory.Allocate(256, 0x100);
        var source = rig.Memory.Allocate(256, 0x100);
        rig.Memory.Write(destination, new byte[256]);
        rig.Memory.Write<uint>(source, Enumerable.Repeat(0x77777777u, 64).ToArray());
        rig.Drain();
        using (var hold = new LandingHold(host))
        {
            OpenBuffer(rig);
            host.RecordCommandProcessorWrite(destination, BitConverter.GetBytes(0xDEAD0001u), "WRITE_DATA");
            switch (writer)
            {
                case "host write":
                    Assert.True(host.TryWriteGuest(destination, BitConverter.GetBytes(0x77777777u)));
                    break;
                case "dma copy":
                    host.CopyGuestMemory(destination, source, 4);
                    break;
                default:
                    host.FillGuestMemory(destination, 4, 0x77777777u);
                    break;
            }

            hold.Release();
            rig.Drain();
            Assert.Equal(0, hold.TimedOut);
        }

        var final = Words32(rig.Memory.ReadRaw(destination, 4))[0];
        Output.WriteLine($"{writer}: destination[0]=0x{final:X8}");
        Assert.True(final == 0x77777777u, $"the owed store landed over the later {writer}: 0x{final:X8}");
        Assert.Empty(rig.Fatals);
    }

    // A reader that waits for a store whose submission failed: nothing signals that serial again until the worker - the
    // waiter - submits, so the wait lasted until shutdown. The worker now releases the failed submission's completion
    // work to the completion queue, which lands the store. The buffer is one the GPU discarded (the failure injection), and
    // the test stands in for its completion handler (RecordFinished), which releases the serial.
    [Fact]
    public void AReaderOfAStoreWhoseSubmissionFailedDoesNotWaitForever()
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var label = rig.Memory.Allocate(64);
        var destination = rig.Memory.Allocate(64);
        rig.Memory.Write(label, new byte[64]);
        rig.Memory.Write(destination, new byte[64]);
        rig.Drain();
        var errors = new StringWriter();
        var savedErrors = host.ErrorLines;
        host.ErrorLines = errors;
        long elapsed;
        using var committed = new ManualResetEventSlim();
        var readerReturned = false;
        Task? reader = null;
        try
        {
            OpenBuffer(rig);
            var failing = host.SubmissionSerial;
            host.SubmissionFailureInjection = serial =>
            {
                if (serial != failing) return 0;
                committed.Set();
                return MetalCompletionQueue.OutOfMemoryErrorCode;
            };
            host.RecordCommandProcessorWrite(label, BitConverter.GetBytes(0xFA11ED01u), "WRITE_DATA");
            var started = Environment.TickCount64;
            reader = Task.Run(() => host.CopyGuestMemory(destination, label, 4));
            Assert.True(committed.Wait(5000), "the failing submission was not committed");
            Task.Run(() => host.Completions.RecordFinished(
                failing, MetalCompletionQueue.OutOfMemoryErrorCode, "injected: out of memory")).Wait();
            readerReturned = reader.Wait(10_000);
            elapsed = Environment.TickCount64 - started;
            Assert.True(readerReturned, "the reader did not return once the failure was recorded");
        }
        finally
        {
            host.SubmissionFailureInjection = null;
            if (LetGoOfAStuckReader(host, reader) && readerReturned)
            {
                rig.Drain();
            }

            host.ErrorLines = savedErrors;
        }

        var copied = Words32(rig.Memory.ReadRaw(destination, 4))[0];
        var stores = host.TakeFailedSubmissionStores();
        Output.WriteLine($"elapsed={elapsed}ms copied=0x{copied:X8} stores={stores} errors={errors}");
        Assert.True(elapsed < 5000, $"the reader waited {elapsed} ms for a store whose submission failed");
        Assert.Equal(0xFA11ED01u, copied);
        Assert.Equal(1L, stores);
        Assert.Contains("A submission that carries command-processor stores failed", errors.ToString());
        Assert.Equal(0xFA11ED01u, Words32(rig.Memory.ReadRaw(label, 4))[0]);
        Assert.Empty(rig.Fatals);
    }

    // The stop comes while a reader waits for a store the host lands at completion, with the completion thread holding the
    // landing. The presenter cancels the worker's waits, and the wait returns with the store unlanded. Every record-time
    // reader orders itself after the owed stores this way (OrderAfterCompletionStores) and then reads guest memory; the
    // wait used to log an order failure and return as if the store had landed, so the reader read the bytes from before
    // it (zero here). Now it is refused (UnlandedReadException): the reader never reads, and once the hold lets go the
    // store still lands.
    [Fact]
    public void AReaderWaitingForAStoreLandedAtCompletionWhenTheStopComesIsRefused()
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var label = rig.Memory.Allocate(64);
        rig.Memory.Write(label, new byte[64]);
        rig.Drain();
        var errors = new StringWriter();
        var savedErrors = host.ErrorLines;
        host.ErrorLines = errors;
        var refusedBefore = host.UnlandedReadsRefused;
        _ = host.TakeCompletionStoreOrderFailures();
        using var readerWaits = new ManualResetEventSlim();
        using var letLand = new ManualResetEventSlim();
        var heldLanding = 0;
        host.CompletionStoreWaitForTest = readerWaits.Set;
        host.CompletionStoreLandingForTest = () =>
        {
            Interlocked.Increment(ref heldLanding);
            letLand.Wait(20_000);
        };
        Exception? failure = null;
        uint? seen = null;
        var cancelled = false;
        Thread? reader = null;
        try
        {
            OpenBuffer(rig);
            host.RecordCommandProcessorWrite(label, BitConverter.GetBytes(0x5A5A0001u), "WRITE_DATA");
            reader = new Thread(() =>
            {
                try
                {
                    ((IMetalImageCacheOwner)host).LandCompletionStores(label, 4);
                    seen = Words32(rig.Memory.ReadRaw(label, 4))[0];
                }
                catch (Exception exception)
                {
                    failure = exception;
                }
            }) { IsBackground = true, Name = "owed-store reader" };
            reader.Start();
            Assert.True(readerWaits.Wait(5_000), "the reader did not wait for the owed store");
            // Blocked: the completion thread holds the store's landing.
            Assert.False(reader.Join(300), $"the reader returned while the store's landing was held: seen={seen} failure={failure}");

            host.Completions.CancelWaits();
            cancelled = true;
            Assert.True(reader.Join(10_000), "the reader did not return after the stop cancelled its wait");
        }
        finally
        {
            if (cancelled)
            {
                host.Completions.ResumeWaits();
            }

            letLand.Set();
            host.CompletionStoreLandingForTest = null;
            host.CompletionStoreWaitForTest = null;
            host.ErrorLines = savedErrors;
        }

        rig.Drain();
        var landed = Words32(rig.Memory.ReadRaw(label, 4))[0];
        Output.WriteLine(
            $"seen={seen:X8} failure={failure?.GetType().Name}: {failure?.Message} label=0x{landed:X8} " +
            $"held={heldLanding} errors={errors}");
        Assert.True(seen is null, $"the reader went on and read 0x{seen:X8}, the bytes from before the owed store");
        Assert.IsType<SharpEmu.Libs.Gpu.Scheduling.UnlandedReadException>(failure);
        Assert.Equal(refusedBefore + 1, host.UnlandedReadsRefused);
        Assert.Equal(0L, host.TakeCompletionStoreOrderFailures());
        Assert.True(heldLanding >= 1, "the store's landing was never held");
        Assert.Equal(0x5A5A0001u, landed);
        Assert.Empty(rig.Fatals);
    }

    // The hull of the owed stores shrank only when the worker pruned the list, so while a far-apart store stayed owed every
    // read between them went to the worker for nothing. It is measured again when a store lands.
    [Fact]
    public void TheOwedStoreHullShrinksWhenAStoreLands()
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var first = rig.Memory.Allocate(64);
        var second = rig.Memory.Allocate(0x10000, 0x10000);
        rig.Memory.Write(first, new byte[64]);
        rig.Memory.Write(second, new byte[64]);
        rig.Drain();
        using var releaseFirst = new ManualResetEventSlim();
        using var releaseRest = new ManualResetEventSlim();
        var landings = 0;
        host.CompletionStoreLandingForTest = () =>
        {
            if (Interlocked.Increment(ref landings) == 1)
            {
                releaseFirst.Wait(10_000);
            }
            else
            {
                releaseRest.Wait(10_000);
            }
        };
        (ulong Low, ulong High) owed, afterFirst;
        try
        {
            OpenBuffer(rig);
            host.RecordCommandProcessorWrite(first, BitConverter.GetBytes(0x0000F157u), "WRITE_DATA");
            host.RecordCommandProcessorWrite(second, BitConverter.GetBytes(0x5EC0u), "WRITE_DATA");
            owed = host.CompletionStoreHullForTest;
            releaseFirst.Set();
            var deadline = Environment.TickCount64 + 2000;
            do
            {
                Thread.Sleep(2);
                afterFirst = host.CompletionStoreHullForTest;
            }
            while (afterFirst.Low <= first && Environment.TickCount64 < deadline);
        }
        finally
        {
            releaseFirst.Set();
            releaseRest.Set();
            rig.Drain();
            host.CompletionStoreLandingForTest = null;
        }

        Output.WriteLine($"first=0x{first:X} second=0x{second:X} owed=[0x{owed.Low:X},0x{owed.High:X}) " +
            $"afterFirst=[0x{afterFirst.Low:X},0x{afterFirst.High:X})");
        Assert.Equal(first, owed.Low);
        Assert.True(afterFirst.Low > first, "the hull still starts at a store that landed");
        Assert.Equal(0x0000F157u, Words32(rig.Memory.ReadRaw(first, 4))[0]);
        Assert.Equal(0x5EC0u, Words32(rig.Memory.ReadRaw(second, 4))[0]);
        Assert.Empty(rig.Fatals);
    }
}
