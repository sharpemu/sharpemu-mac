// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Acm;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Libs.Tests.Audio;

/// <summary>
/// The reverb jobs of a started batch run on their own thread (<see cref="AcmReverbBatches"/>) and write the bytes they
/// wrote when the job call ran them.
/// </summary>
[Collection(AcmStateCollection.Name)]
public sealed class AcmReverbBatchTests : IDisposable
{
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(20);

    private const int Fault = (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
    private const int Invalid = (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;

    private readonly ITestOutputHelper _output;
    private readonly int _switch = LiveSwitches.AcmReverbThread.Value;

    public AcmReverbBatchTests(ITestOutputHelper output)
    {
        _output = output;
        AcmExports.ResetForTests();
        LiveSwitches.AcmReverbThread.SetNow(1);
    }

    public void Dispose()
    {
        LiveSwitches.AcmReverbThread.SetNow(_switch);
        AcmExports.ResetForTests();
    }

    /// <summary>A reverb and the batch a title builds for it, in the reverb's memory.</summary>
    private sealed class Voice
    {
        private readonly ulong _commandBytes;
        private readonly ulong _infoPointer;
        private readonly ulong _handle;
        private readonly ulong _commands;

        public Voice(
            int seed, uint context, int blockSize = 64, int partitions = 5, int channels = 1, int filters = 2,
            ulong commandBytes = 0x2000, ulong? commands = null)
        {
            Job = new AcmReverbJob(
                seed, blockSize, partitions, channels, AcmConvolution.FormatHalf,
                [new AcmReverbOutputSpec(filters, partitions, AcmConvolution.FormatHalf, Gain: 0.7f, GainTable: true)],
                baseAddress: 0x2_0000_0000UL + ((ulong)seed << 32));
            AcmContext = context;
            Info = Job.Memory.Allocate(24);
            _infoPointer = Job.Memory.Allocate(8);
            _handle = Job.Memory.Allocate(8);
            _commandBytes = commandBytes;
            _commands = commands ?? Job.Memory.Allocate((int)commandBytes);
            Write(_infoPointer, Info);
            Rewind();
        }

        public AcmReverbJob Job { get; }

        public uint AcmContext { get; set; }

        public ulong Info { get; }

        public ulong Built => Read(Info + 8);

        public void Rewind(ulong built = 0)
        {
            Write(Info, _commands);
            Write(Info + 8, built);
            Write(Info + 16, _commandBytes);
        }

        public int Add() => Job.Run(batchInfo: Info);

        public uint Start(bool single = false, uint infos = 1)
        {
            var ctx = Job.Context;
            ctx[CpuRegister.Rdi] = AcmContext;
            ctx[CpuRegister.Rsi] = single ? _commands : infos;
            ctx[CpuRegister.Rdx] = single ? Built : _infoPointer;
            ctx[CpuRegister.Rcx] = 0;
            ctx[CpuRegister.R8] = _handle;
            Assert.Equal(0, single ? AcmExports.AcmBatchStartBuffer(ctx) : AcmExports.AcmBatchStartBuffers(ctx));
            var handle = (uint)Read(_handle);
            // The handles count up over both arms of a comparison: keep them out of the memory it compares.
            Write(_handle, 0);
            Rewind();
            return handle;
        }

        public int Wait(uint handle)
        {
            var ctx = Job.Context;
            ctx[CpuRegister.Rdi] = AcmContext;
            ctx[CpuRegister.Rsi] = handle;
            ctx[CpuRegister.Rdx] = 0;
            return AcmExports.AcmBatchWait(ctx);
        }

        public byte[] Snapshot() => (byte[])Job.Memory.Storage.Clone();

        private ulong Read(ulong address)
        {
            Span<byte> bytes = stackalloc byte[8];
            Assert.True(Job.Memory.TryRead(address, bytes));
            return BinaryPrimitives.ReadUInt64LittleEndian(bytes);
        }

        private void Write(ulong address, ulong value)
        {
            Span<byte> bytes = stackalloc byte[8];
            BinaryPrimitives.WriteUInt64LittleEndian(bytes, value);
            Assert.True(Job.Memory.TryWrite(address, bytes));
        }
    }

    private static uint CreateContext()
    {
        var memory = new AcmArrayMemory(0x1000, 0x100);
        var ctx = new CpuContext(memory, Generation.Gen5);
        ctx[CpuRegister.Rdi] = 0x1000;
        Assert.Equal(0, AcmExports.AcmContextCreate(ctx));
        return BinaryPrimitives.ReadUInt32LittleEndian(memory.Storage);
    }

    private static void InCall(Action body)
    {
        LiveSwitches.AcmReverbThread.SetNow(0);
        try
        {
            body();
        }
        finally
        {
            LiveSwitches.AcmReverbThread.SetNow(1);
        }
    }

    public static TheoryData<int, bool, bool> Shapes()
    {
        var data = new TheoryData<int, bool, bool>();
        for (var seed = 1; seed <= 6; seed++)
        {
            data.Add(seed, false, false);
            data.Add(seed, true, false);
            data.Add(seed, true, true);
        }

        return data;
    }

    // Block after block as FMOD does it: wait for the last block's batch, then build and start this one's. The job runs under
    // the control of the thread that called it, here the console's flush-to-zero and, for the difference a wrong rounding
    // makes, rounding down.
    [Theory]
    [MemberData(nameof(Shapes))]
    public void ABatchWritesWhatTheJobCallWrote(int seed, bool guestControl, bool roundDown)
    {
        var context = CreateContext();
        var channels = seed % 3 == 0 ? 2 : 1;
        var filters = channels == 2 ? 2 : new[] { 1, 2, 4 }[seed % 3];
        var inCall = new Voice(seed, context, 1 << (4 + seed), seed + 1, channels, filters);
        var batched = new Voice(seed, context, 1 << (4 + seed), seed + 1, channels, filters);
        Assert.Equal(inCall.Job.Memory.Storage, batched.Job.Memory.Storage);
        uint last = 0;
        for (var block = 0; block < (2 * seed) + 6; block++)
        {
            if (last != 0)
            {
                Assert.Equal(0, batched.Wait(last));
                Assert.Equal(inCall.Job.Memory.Storage, batched.Job.Memory.Storage);
            }

            inCall.Job.NextInput(silent: block % 5 == 4);
            batched.Job.NextInput(silent: block % 5 == 4);
            using (guestControl ? GuestFloatingPointControl.Enter(roundDown) : null)
            {
                InCall(() =>
                {
                    Assert.Equal(0, inCall.Add());
                    inCall.Start();
                });
                Assert.Equal(0, batched.Add());
                Assert.Equal(AcmReverbBatches.PacketBytes, batched.Built);
                last = batched.Start(single: block % 2 == 1);
            }
        }

        Assert.Equal(0, batched.Wait(last));
        Assert.Equal(inCall.Job.Memory.Storage, batched.Job.Memory.Storage);
    }

    [Fact]
    public void AJobWaitsForItsBatchToStartAndThenNeedsNoWait()
    {
        var voice = new Voice(3, CreateContext());
        voice.Job.NextInput();
        var before = voice.Snapshot();
        Assert.Equal(0, voice.Add());
        voice.Rewind();
        Assert.Equal(before, voice.Job.Memory.Storage);
        voice.Rewind(AcmReverbBatches.PacketBytes);
        var handle = voice.Start();

        // The ring position is the last thing a job writes.
        var finished = new Voice(3, voice.AcmContext);
        finished.Job.NextInput();
        InCall(() => Assert.Equal(0, finished.Add()));
        finished.Rewind();
        Assert.True(SpinWait.SpinUntil(() => finished.Job.Memory.Storage.AsSpan().SequenceEqual(voice.Job.Memory.Storage), Patience));
        Assert.Equal(0, voice.Wait(handle));
        Assert.Equal(0, voice.Wait(handle));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void TheStartCallsWithoutAHandleRunWhatWasBuilt(int call)
    {
        var context = CreateContext();
        var inCall = new Voice(4, context);
        var batched = new Voice(4, context);
        inCall.Job.NextInput();
        batched.Job.NextInput();
        InCall(() => Assert.Equal(0, inCall.Add()));
        Assert.Equal(0, batched.Add());
        Assert.NotEqual(inCall.Job.Memory.Storage, batched.Job.Memory.Storage);
        Func<CpuContext, int> start = call switch
        {
            0 => AcmExports.AcmBatchStart,
            1 => AcmExports.AcmBatchStartMultiple,
            _ => AcmExports.AcmBatchProcess,
        };
        Assert.Equal(0, start(batched.Job.Context));
        Assert.Equal(inCall.Job.Memory.Storage, batched.Job.Memory.Storage);
    }

    [Fact]
    public void ABatchBuiltAgainRunsOnlyWhatItHoldsNow()
    {
        var context = CreateContext();
        var inCall = new Voice(5, context);
        var batched = new Voice(5, context);
        inCall.Job.NextInput();
        batched.Job.NextInput();
        InCall(() =>
        {
            Assert.Equal(0, inCall.Add());
            Assert.Equal(0, inCall.Add());
        });
        inCall.Rewind();
        for (var built = 0; built < 3; built++)
        {
            batched.Rewind();
            Assert.Equal(0, batched.Add());
            Assert.Equal(0, batched.Add());
        }

        Assert.Equal(0, batched.Wait(batched.Start()));
        Assert.Equal(inCall.Job.Memory.Storage, batched.Job.Memory.Storage);
    }

    [Fact]
    public void AJobWithNoPacketToFindItByRunsInTheCall()
    {
        var context = CreateContext();
        var inCall = new Voice(6, context);
        var full = new Voice(6, context);
        inCall.Job.NextInput();
        full.Job.NextInput();
        inCall.Rewind(0x2000);
        full.Rewind(0x2000);
        InCall(() => Assert.Equal(0, inCall.Add()));
        Assert.Equal(0, full.Add());
        Assert.Equal(inCall.Job.Memory.Storage, full.Job.Memory.Storage);
    }

    [Fact]
    public void AFaultOfTheJobIsTheWaitsResultAndABadArgumentTheCalls()
    {
        var voice = new Voice(7, CreateContext());
        voice.Job.NextInput();
        Assert.Equal(0, voice.Add());
        voice.Job.LoseFilter(0, 1);
        var failed = voice.Start();
        Assert.Equal(Fault, voice.Wait(failed));
        Assert.Equal(Fault, voice.Wait(failed));

        // The same fault when the job runs in the call, and an argument the call can check.
        InCall(() => Assert.Equal(Fault, voice.Add()));
        Assert.Equal(0ul, voice.Built);
        Assert.Equal(Invalid, voice.Job.Run(ctx =>
        {
            ctx[CpuRegister.Rcx] = 0;
            return AcmExports.AcmConvReverbSharedInput(ctx);
        }, voice.Info));
        Assert.Equal(0ul, voice.Built);
    }

    // One title starts each batch it builds with a count of 0 and the address of its info, then waits for it and reads
    // the outputs.
    [Fact]
    public void AStartWithACountOfZeroAndAnInfoStartsThatBatch()
    {
        var context = CreateContext();
        var inCall = new Voice(12, context);
        var batched = new Voice(12, context);
        inCall.Job.NextInput();
        batched.Job.NextInput();
        InCall(() => Assert.Equal(0, inCall.Add()));
        inCall.Rewind();
        Assert.Equal(0, batched.Add());
        Assert.Equal(0, batched.Wait(batched.Start(infos: 0)));
        Assert.Equal(inCall.Job.Memory.Storage, batched.Job.Memory.Storage);
    }

    // A mono job's batch in a buffer of just its size, 776 bytes, as that title gives it: the job waits for its start,
    // and the batches of two reverbs whose buffers lie 776 bytes apart do not take each other's place.
    [Fact]
    public void AJobInABufferOfJustItsSizeRunsWithItsBatch()
    {
        const ulong MonoBatchBytes = 776;
        const ulong Commands = 0x7_0000_0000;
        var context = CreateContext();
        var inCall = new Voice[2];
        var batched = new Voice[2];
        for (var voice = 0; voice < 2; voice++)
        {
            var commands = Commands + ((ulong)voice * MonoBatchBytes);
            inCall[voice] = new Voice(14 + voice, context, filters: 1, commandBytes: MonoBatchBytes, commands: commands);
            batched[voice] = new Voice(14 + voice, context, filters: 1, commandBytes: MonoBatchBytes, commands: commands);
            inCall[voice].Job.NextInput();
            batched[voice].Job.NextInput();
            InCall(() => Assert.Equal(0, inCall[voice].Add()));
            Assert.Equal(MonoBatchBytes, inCall[voice].Built);
            inCall[voice].Rewind();
        }

        for (var voice = 0; voice < 2; voice++)
        {
            var before = batched[voice].Snapshot();
            Assert.Equal(0, batched[voice].Add());
            Assert.Equal(MonoBatchBytes, batched[voice].Built);
            batched[voice].Rewind();
            Assert.Equal(before, batched[voice].Job.Memory.Storage);
            batched[voice].Rewind(MonoBatchBytes);
        }

        for (var voice = 0; voice < 2; voice++)
        {
            Assert.Equal(0, batched[voice].Wait(batched[voice].Start(infos: 0)));
            Assert.Equal(inCall[voice].Job.Memory.Storage, batched[voice].Job.Memory.Storage);
        }
    }

    /// <summary>
    /// What a mixer thread spends on its reverbs per block of 256 samples at 48 kHz, in real time (SHARPEMU_ACM_BENCH=1):
    /// 24 mono reverbs, each waited for and started again once per block, with the jobs in the call and on their thread.
    /// </summary>
    [Fact]
    public void Benchmark_ReportsMixerTimePerBlock()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_ACM_BENCH") != "1")
        {
            return;
        }

        const int Voices = 24;
        var context = CreateContext();
        var voices = Enumerable.Range(1, Voices)
            .Select(seed => new Voice(seed, context, 256, 386, filters: 1, commandBytes: 776)).ToArray();
        foreach (var voice in voices)
        {
            voice.Job.Memory.XorCompare = true;
        }

        var handles = new uint[Voices];
        var period = Stopwatch.Frequency * 256 / 48000;
        foreach (var worker in new[] { 0, 1, 1, 0 })
        {
            LiveSwitches.AcmReverbThread.SetNow(worker);
            var wall = new List<double>();
            var process = Process.GetCurrentProcess();
            var processCpu = TimeSpan.Zero;
            var mixerCpu = 0L;
            var next = Stopwatch.GetTimestamp();
            var start = next;
            const int WarmUp = 200;
            for (var block = 0; block < WarmUp + 700; block++)
            {
                if (block == WarmUp)
                {
                    process.Refresh();
                    processCpu = process.TotalProcessorTime;
                    mixerCpu = AcmReverbStats.ThreadCpuNanoseconds();
                    start = Stopwatch.GetTimestamp();
                }

                foreach (var voice in voices)
                {
                    voice.Job.NextInput();
                }

                var began = Stopwatch.GetTimestamp();
                for (var index = 0; index < Voices; index++)
                {
                    if (handles[index] != 0)
                    {
                        Assert.Equal(0, voices[index].Wait(handles[index]));
                    }

                    Assert.Equal(0, voices[index].Add());
                    handles[index] = voices[index].Start(infos: 0);
                }

                if (block >= WarmUp)
                {
                    wall.Add(Stopwatch.GetElapsedTime(began).TotalMilliseconds);
                }

                next = Math.Max(next + period, Stopwatch.GetTimestamp() - period);
                var idle = next - Stopwatch.GetTimestamp();
                if (idle > 0)
                {
                    Thread.Sleep(TimeSpan.FromSeconds(idle / (double)Stopwatch.Frequency));
                }
            }

            var seconds = Stopwatch.GetElapsedTime(start).TotalSeconds;
            process.Refresh();
            wall.Sort();
            _output.WriteLine(
                $"thread={worker} mixer ms/block median={wall[wall.Count / 2]:F2} p99={wall[wall.Count * 99 / 100]:F2} " +
                $"max={wall[^1]:F2} of 5.33; blocks/s={wall.Count / seconds:F0}; cpu ms/block (inputs included) " +
                $"mixer={(AcmReverbStats.ThreadCpuNanoseconds() - mixerCpu) / 1e6 / wall.Count:F2} " +
                $"process={(process.TotalProcessorTime - processCpu).TotalMilliseconds / wall.Count:F2}");
        }
    }

    [Fact]
    public void DestroyingAContextFinishesItsBatches()
    {
        var context = CreateContext();
        var inCall = new Voice(8, context);
        var batched = new Voice(8, context);
        inCall.Job.NextInput();
        batched.Job.NextInput();
        InCall(() => Assert.Equal(0, inCall.Add()));
        inCall.Rewind();
        Assert.Equal(0, batched.Add());
        batched.Start();
        batched.Job.Context[CpuRegister.Rdi] = context;
        Assert.Equal(0, AcmExports.AcmContextDestroy(batched.Job.Context));
        Assert.Equal(inCall.Job.Memory.Storage, batched.Job.Memory.Storage);
    }

    // Eight job workers mixing one reverb each through one ACM context, as Demon's Souls does.
    [Fact]
    public void ManyThreadsOnOneContextEachGetTheirOwnResult()
    {
        const int threads = 8;
        const int blocks = 40;
        var context = CreateContext();
        var expected = Enumerable.Range(20, threads).Select(seed => new Voice(seed, context)).ToArray();
        InCall(() =>
        {
            foreach (var voice in expected)
            {
                for (var block = 0; block < blocks; block++)
                {
                    voice.Job.NextInput();
                    Assert.Equal(0, voice.Add());
                    voice.Rewind();
                }
            }
        });
        var actual = Enumerable.Range(20, threads).Select(seed => new Voice(seed, context)).ToArray();
        Parallel.ForEach(actual, new ParallelOptions { MaxDegreeOfParallelism = threads }, voice =>
        {
            uint last = 0;
            for (var block = 0; block < blocks; block++)
            {
                if (last != 0)
                {
                    Assert.Equal(0, voice.Wait(last));
                }

                voice.Job.NextInput();
                Assert.Equal(0, voice.Add());
                last = voice.Start();
            }

            Assert.Equal(0, voice.Wait(last));
        });
        for (var index = 0; index < threads; index++)
        {
            Assert.Equal(expected[index].Job.Memory.Storage, actual[index].Job.Memory.Storage);
        }
    }

    // Without a worker the waits do all the running, which shows what a wait has to run first.
    [Fact]
    public void AWaitRunsTheEarlierBatchesItSharesMemoryWithAndNoOthers()
    {
        var ran = new List<uint>();
        var names = new Dictionary<AcmReverbRequest, uint>();
        var batches = new AcmReverbBatches((_, request) =>
        {
            ran.Add(names[request]);
            return OrbisGen2Result.ORBIS_GEN2_OK;
        }, useWorker: false);
        var first = new Voice(1, 1).Job;
        var other = new Voice(2, 1).Job;
        void Start(uint handle, AcmReverbJob job)
        {
            var request = job.Request();
            names.Add(request, handle);
            batches.Start(job.Context, handle, 1, [request]);
        }

        Start(1, first);
        Start(2, other);
        Start(3, first);
        Start(4, other);
        Start(5, first);
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, batches.Wait(3));
        Assert.Equal([1u, 3u], ran);
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, batches.Wait(1));
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, batches.Wait(4));
        Assert.Equal([1u, 3u, 2u, 4u], ran);
        batches.CompleteContext(2);
        Assert.Equal(4, ran.Count);
        batches.CompleteContext(1);
        Assert.Equal([1u, 3u, 2u, 4u, 5u], ran);
    }

    [Fact]
    public void JobsShareMemoryWhenOneWritesWhatTheOtherTouches()
    {
        var job = new AcmReverbJob(1, 64, 3, 1, AcmConvolution.FormatHalf, [new AcmReverbOutputSpec(2, 3, AcmConvolution.FormatHalf)]);
        var ranges = AcmReverbRange.Of(job.Memory, [job.Request()])!;
        // The descriptor with the ring position, the ring, and an output and a tail per channel; the input and two filters.
        Assert.Equal([0x28ul, 768, 256, 256, 256, 256], ranges.Where(range => range.Written).Select(range => range.End - range.Start));
        Assert.Equal([256ul, 768, 768], ranges.Where(range => !range.Written).Select(range => range.End - range.Start));

        var output = ranges.Last(range => range.Written);
        var filter = ranges.Last(range => !range.Written);
        Assert.True(AcmReverbRange.Share(ranges, [new AcmReverbRange(output.End - 1, output.End + 1, false)]));
        Assert.False(AcmReverbRange.Share(ranges, [new AcmReverbRange(output.End, output.End + 1, true)]));
        Assert.False(AcmReverbRange.Share(ranges, [filter]));
        Assert.True(AcmReverbRange.Share(ranges, [filter with { Written = true }]));

        // What cannot be read is taken to share with everything.
        job.LoseFilter(0, 1);
        Assert.Null(AcmReverbRange.Of(job.Memory, [job.Request()]));
        Assert.True(AcmReverbRange.Share(null, []));
    }

    [Fact]
    public void AWaitDoesNotStandBehindAnotherReverbsJob()
    {
        using var begun = new ManualResetEventSlim(false);
        using var release = new ManualResetEventSlim(false);
        var slow = new Voice(1, 1).Job;
        var quick = new Voice(2, 1).Job;
        var slowRequest = slow.Request();
        var batches = new AcmReverbBatches((_, request) =>
        {
            if (ReferenceEquals(request, slowRequest))
            {
                begun.Set();
                Assert.True(release.Wait(Patience));
            }

            return OrbisGen2Result.ORBIS_GEN2_OK;
        });
        batches.Start(slow.Context, 1, 1, [slowRequest]);
        Assert.True(begun.Wait(Patience));
        batches.Start(quick.Context, 2, 1, [quick.Request()]);
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, batches.Wait(2));

        // The one that runs is waited for, by a teardown too.
        var teardown = Task.Run(batches.Abandon);
        Assert.False(teardown.Wait(50));
        release.Set();
        Assert.True(teardown.Wait(Patience));
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, batches.Wait(1));
    }

    [Fact]
    public void ATeardownDropsWhatHasNotBegun()
    {
        var ran = 0;
        var batches = new AcmReverbBatches((_, _) =>
        {
            ran++;
            return OrbisGen2Result.ORBIS_GEN2_OK;
        }, useWorker: false);
        var job = new Voice(1, 1).Job;
        Assert.True(batches.TryStage(0x5000, job.Request()));
        batches.Start(job.Context, 1, 1, [job.Request()]);
        batches.Start(job.Context, 2, 1, [job.Request()]);
        batches.Abandon();
        Assert.False(batches.HasStaged);
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, batches.Wait(2));
        Assert.Equal(0, ran);
    }

    [Fact]
    public void AJobThatThrowsFailsItsBatchAndLeavesTheThreadsControlAlone()
    {
        var batches = new AcmReverbBatches((_, _) => throw new InvalidOperationException("test"), useWorker: false);
        var job = new Voice(1, 1).Job;
        AcmReverbRequest request;
        using (GuestFloatingPointControl.Enter())
        {
            request = job.Request();
        }

        Assert.False(GuestFloatingPointControl.SubnormalsReadAsZero());
        batches.Start(job.Context, 1, 1, [request]);
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT, batches.Wait(1));
        Assert.False(GuestFloatingPointControl.SubnormalsReadAsZero());
    }

    [Fact]
    public void JobsThatAreNeverStartedAreRefusedPastALimit()
    {
        var batches = new AcmReverbBatches((_, _) => OrbisGen2Result.ORBIS_GEN2_OK, useWorker: false);
        var request = new Voice(1, 1).Job.Request();
        for (var index = 0; index < AcmReverbBatches.MaxStaged; index++)
        {
            Assert.True(batches.TryStage((ulong)(index + 1) * AcmReverbBatches.PacketBytes, request));
        }

        Assert.False(batches.TryStage(0x1000_0000, request));
        // One built over an old packet takes its place.
        Assert.True(batches.TryStage(AcmReverbBatches.PacketBytes, request));
        Assert.Single(batches.Take([(AcmReverbBatches.PacketBytes, 2 * AcmReverbBatches.PacketBytes)]));
    }

    // The second job finds no room for a packet and runs in its call, after the first one of the same reverb, which is only
    // staged. Each has another gain (the call reads the gains: titles keep them on the stack), so the order shows.
    [Fact]
    public void AJobThatRunsInTheCallRunsAfterTheStagedOnesItSharesMemoryWith()
    {
        var context = CreateContext();
        var inCall = new Voice(6, context);
        var batched = new Voice(6, context);
        void Add(Voice voice)
        {
            voice.Job.NextInput();
            voice.Rewind(0x2000 - 1024);
            Assert.Equal(0, voice.Add());
            Assert.Equal(0x2000UL, voice.Built);
            var gains = MemoryMarshal.Cast<byte, float>(voice.Job.Memory.Storage.AsSpan());
            Assert.Equal(1, gains.Count(0.7f));
            gains[gains.IndexOf(0.7f)] = 0.3f;
            Assert.Equal(0, voice.Add());
        }

        InCall(() =>
        {
            Add(inCall);
            inCall.Start();
        });
        Add(batched);
        Assert.Equal(0, batched.Wait(batched.Start()));
        Assert.Equal(inCall.Job.Memory.Storage, batched.Job.Memory.Storage);
    }

    // Without a worker nothing but the call runs the jobs before it, which shows which ones it takes and in what order.
    [Fact]
    public void AJobThatRunsInTheCallTakesWhatWasMadeBeforeItAndNothingElse()
    {
        var ran = new List<string>();
        var names = new Dictionary<AcmReverbRequest, string>();
        var batches = new AcmReverbBatches((_, request) =>
        {
            ran.Add(names[request]);
            return names[request] == "staged 1" ? OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT : OrbisGen2Result.ORBIS_GEN2_OK;
        }, useWorker: false);
        var job = new Voice(1, 1).Job;
        var other = new Voice(2, 1).Job;
        var context = new CpuContext(new BothMemories(job.Memory, other.Memory), Generation.Gen5);
        AcmReverbRequest Named(AcmReverbJob from, string name)
        {
            var request = from.Request();
            names.Add(request, name);
            return request;
        }

        batches.Start(context, 1, 1, [Named(job, "started")]);
        batches.Start(context, 2, 1, [Named(other, "other started")]);
        Assert.True(batches.TryStage(0x1000, Named(job, "staged 1")));
        Assert.True(batches.TryStage(0x2000, Named(other, "other staged")));
        Assert.True(batches.TryStage(0x3000, Named(job, "staged 2")));
        batches.CompleteBefore(context, Named(job, "call"));
        Assert.Equal(["started", "staged 1", "staged 2"], ran);
        batches.CompleteBefore(context, Named(job, "next call"));
        Assert.Equal(3, ran.Count);

        // Their own batch reports what they returned and does not run them again.
        batches.Start(context, 3, 1, batches.Take([(0x1000, 0x4000)]));
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT, batches.Wait(3));
        Assert.Equal(["started", "staged 1", "staged 2", "other started", "other staged"], ran);
    }

    // The guest's one memory, of which each job's is a part.
    private sealed class BothMemories(ICpuMemory first, ICpuMemory second) : ICpuMemory
    {
        public bool TryRead(ulong virtualAddress, Span<byte> destination) =>
            first.TryRead(virtualAddress, destination) || second.TryRead(virtualAddress, destination);

        public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source) =>
            first.TryWrite(virtualAddress, source) || second.TryWrite(virtualAddress, source);
    }

    [Fact]
    public void ABatchWaitsForTheCallThatRunsOneOfItsJobs()
    {
        using var begun = new ManualResetEventSlim(false);
        using var release = new ManualResetEventSlim(false);
        var ran = 0;
        var batches = new AcmReverbBatches((_, _) =>
        {
            Interlocked.Increment(ref ran);
            begun.Set();
            Assert.True(release.Wait(Patience));
            return OrbisGen2Result.ORBIS_GEN2_OK;
        });
        var job = new Voice(1, 1).Job;
        Assert.True(batches.TryStage(0x1000, job.Request()));
        var call = Task.Run(() => batches.CompleteBefore(job.Context, job.Request()));
        Assert.True(begun.Wait(Patience));
        batches.Start(job.Context, 1, 1, batches.Take([(0x1000, 0x2000)]));
        var wait = Task.Run(() => batches.Wait(1));
        Assert.False(wait.Wait(50));
        release.Set();
        Assert.True(Task.WaitAll([call, wait], Patience));
        Assert.Equal(1, ran);
    }

    /// <summary>
    /// What a mixer thread spends on reverbs per block, in the call and on the reverb thread, at Demon's Souls' job shapes
    /// and rate: SHARPEMU_ACM_BENCH=1, in the x64 process for what the game pays. Six voices on four threads, one block
    /// every 21.3 ms; each voice waits for its last batch, builds the next one and starts it.
    /// </summary>
    [Fact]
    public void Benchmark_GuestTimePerBlock()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_ACM_BENCH") != "1")
        {
            return;
        }

        const int threads = 4;
        const int voices = 6;
        const int warmup = 100;
        const int blocks = 240;
        var context = CreateContext();
        foreach (var on in new[] { 0, 1, 1, 0 })
        {
            LiveSwitches.AcmReverbThread.SetNow(on);
            var all = Enumerable.Range(1, voices).Select(seed => new Voice(seed, context, 1024, 248)).ToArray();
            var times = new ConcurrentBag<double>();
            var workers = Enumerable.Range(0, threads).Select(thread => new Thread(() =>
            {
                var mine = all.Where((_, index) => index % threads == thread).ToArray();
                var last = new uint[mine.Length];
                var start = Stopwatch.GetTimestamp();
                for (var block = 0; block < warmup + blocks; block++)
                {
                    var due = TimeSpan.FromMilliseconds(block * 1024 / 48.0) - Stopwatch.GetElapsedTime(start);
                    if (due > TimeSpan.Zero)
                    {
                        Thread.Sleep(due);
                    }

                    for (var index = 0; index < mine.Length; index++)
                    {
                        var begin = Stopwatch.GetTimestamp();
                        if (last[index] != 0)
                        {
                            Assert.Equal(0, mine[index].Wait(last[index]));
                        }

                        var waited = Stopwatch.GetElapsedTime(begin);
                        mine[index].Job.NextInput();
                        begin = Stopwatch.GetTimestamp();
                        Assert.Equal(0, mine[index].Add());
                        last[index] = mine[index].Start();
                        if (block >= warmup)
                        {
                            times.Add((waited + Stopwatch.GetElapsedTime(begin)).TotalMilliseconds);
                        }
                    }
                }
            })).ToArray();
            Array.ForEach(workers, worker => worker.Start());
            Array.ForEach(workers, worker => worker.Join());
            var sorted = times.Order().ToArray();
            _output.WriteLine(
                $"thread={on}: guest ms per voice and block: mean {sorted.Average():F3}, median {sorted[sorted.Length / 2]:F3}, " +
                $"p99 {sorted[(int)(sorted.Length * 0.99)]:F3}, max {sorted[^1]:F3}");
        }
    }
}
