// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Collections.Concurrent;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.Host;

namespace SharpEmu.Libs.Acm;

/// <summary>
/// Runs the reverb jobs of a started ACM batch on a thread of their own, as the console's audio coprocessor does, instead
/// of inside the guest's job call (SHARPEMU_ACM_REVERB_THREAD). A job call only stages its request under the address of its
/// command packet; the start call takes the packets it names; the wait runs what the worker has not begun and then
/// returns. FMOD's convolution reverb starts one block's batch and waits for it when it mixes the next block, so the
/// job runs beside the game's job worker.
///
/// Results are those of the job call: a job runs under the floating-point control of the thread that made it, and after
/// every earlier batch whose memory it shares (the next block of the same reverb reads the ring the last one wrote).
/// Batches that share nothing run at the same time, so a title that mixes on many threads with one context is not
/// serialised. A job that has to run in its call runs after the staged and the started ones whose memory it shares.
/// </summary>
internal sealed class AcmReverbBatches
{
    /// <summary>
    /// The most bytes a reverb job takes in its batch's command buffer. Its real size follows its channels, and a title
    /// that knows it gives a mono job's batch a buffer of 776 bytes: a job at the end of a buffer takes what is left.
    /// </summary>
    public const ulong PacketBytes = 1024;

    // Staged jobs no start call has named, and batches started but not finished. A title that goes past either keeps today's
    // behaviour: the job runs in the call, or the start runs the oldest batch.
    internal const int MaxStaged = 1024;
    private const int MaxRunning = 256;

    // Failed batches whose result a wait may still ask for.
    private const int MaxFailures = 256;

    private readonly object _gate = new();
    private readonly List<StagedJob> _staged = [];
    private readonly SortedDictionary<uint, Batch> _running = [];
    private readonly SortedDictionary<uint, OrbisGen2Result> _failures = [];
    private readonly Func<CpuContext, AcmReverbRequest, OrbisGen2Result> _run;
    private readonly BlockingCollection<Batch>? _queue;
    private bool _workerStarted;
    private int _stagedCount;
    private int _runningCount;
    private int _faultsReported;
    private int _stagedLimitReported;

    /// <param name="run">Runs one job.</param>
    /// <param name="useWorker">False leaves every batch to the thread that waits for it (tests).</param>
    public AcmReverbBatches(Func<CpuContext, AcmReverbRequest, OrbisGen2Result> run, bool useWorker = true)
    {
        _run = run;
        _queue = useWorker ? new BlockingCollection<Batch>(new ConcurrentQueue<Batch>()) : null;
    }

    private sealed record StagedJob(ulong Packet, ulong Bytes, AcmReverbRequest Request);

    internal sealed class Batch(uint handle, uint context, ICpuMemory memory, Generation generation, List<AcmReverbRequest> jobs)
    {
        public readonly uint Handle = handle;
        public readonly uint Context = context;
        public readonly ICpuMemory Memory = memory;
        public readonly Generation Generation = generation;
        public readonly List<AcmReverbRequest> Jobs = jobs;
        public readonly ManualResetEventSlim Done = new(false);

        /// <summary>What the jobs read and write; null when a descriptor could not be read (then it shares with all).</summary>
        public List<AcmReverbRange>? Ranges;

        /// <summary>Earlier batches that share memory with this one and had not finished when it started.</summary>
        public Batch[] After = [];
        public OrbisGen2Result Result = OrbisGen2Result.ORBIS_GEN2_OK;
        public int Claimed;
    }

    /// <summary>
    /// Keeps a job until the batch that holds its packet starts. False when it has to run in the call: there is no packet to
    /// find it by, or too many staged jobs were never started. The packet's bytes end where its command buffer does, so a
    /// batch in the memory right behind it is another one.
    /// </summary>
    public bool TryStage(ulong packet, AcmReverbRequest request, ulong bytes = PacketBytes)
    {
        lock (_gate)
        {
            // A title that builds its batch again, or another one in the same memory, has overwritten the packets there.
            _staged.RemoveAll(staged => staged.Packet < packet + bytes && packet < staged.Packet + staged.Bytes);
            if (_staged.Count < MaxStaged)
            {
                _staged.Add(new StagedJob(packet, bytes, request));
                Volatile.Write(ref _stagedCount, _staged.Count);
                return true;
            }

            Volatile.Write(ref _stagedCount, _staged.Count);
        }

        if (Interlocked.Exchange(ref _stagedLimitReported, 1) == 0)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] acm.reverb: {MaxStaged} jobs were built into batches no known call has started; " +
                "further ones run in the job call.");
        }

        return false;
    }

    /// <summary>Whether any job waits for its batch to start: without one a start call has nothing to look for.</summary>
    public bool HasStaged => Volatile.Read(ref _stagedCount) != 0;

    /// <summary>Takes the staged jobs whose packets lie in the command ranges, in the order they were built.</summary>
    public List<AcmReverbRequest> Take(ReadOnlySpan<(ulong Start, ulong End)> commands)
    {
        var taken = new List<AcmReverbRequest>();
        lock (_gate)
        {
            foreach (var (start, end) in commands)
            {
                for (var index = 0; index < _staged.Count; index++)
                {
                    if (_staged[index].Packet >= start && _staged[index].Packet < end)
                    {
                        taken.Add(_staged[index].Request);
                        _staged.RemoveAt(index--);
                    }
                }
            }

            Volatile.Write(ref _stagedCount, _staged.Count);
        }

        return taken;
    }

    /// <summary>
    /// Runs every staged job on this thread. For the start calls whose arguments are not known: the jobs must not be lost,
    /// and in the job call they would have run even earlier.
    /// </summary>
    public void RunStaged(CpuContext ctx)
    {
        if (!HasStaged)
        {
            return;
        }

        var jobs = Take([(0, ulong.MaxValue)]);
        if (jobs.Count != 0)
        {
            Complete(Add(ctx, 0, 0, jobs));
        }
    }

    /// <summary>
    /// A job is about to run in its call: the jobs made before it that share its memory, staged or started, run first, as
    /// they did when each ran in its own call. A staged one runs with those staged before it that it shares memory with in
    /// turn, in the order they were built; it stays staged, and its batch reports its result without running it again.
    /// </summary>
    public void CompleteBefore(CpuContext ctx, AcmReverbRequest request)
    {
        if (!IsIdle)
        {
            CompleteBefore(ctx, AcmReverbRange.Of(CpuGpuMemoryView.Resolve(ctx.Memory), [request]));
        }
    }

    /// <summary>Whether no job is staged or started: then nothing has to run before a job in its call.</summary>
    public bool IsIdle => !HasStaged && Volatile.Read(ref _runningCount) == 0;

    /// <summary>The same for a job of another kind, by the memory it touches (null when that is not known).</summary>
    public void CompleteBefore(CpuContext ctx, List<AcmReverbRange>? ranges)
    {
        if (IsIdle)
        {
            return;
        }

        var memory = CpuGpuMemoryView.Resolve(ctx.Memory);
        List<AcmReverbRequest> staged;
        Batch[] running;
        lock (_gate)
        {
            staged = _staged.Where(static job => job.Request.Early is null).Select(static job => job.Request).ToList();
            running = [.. _running.Values.Where(batch => AcmReverbRange.Share(batch.Ranges, ranges))];
        }

        // Backwards: a job is needed by the call, or by a later staged one that is.
        var needed = ranges;
        var first = new List<AcmReverbRequest>();
        for (var index = staged.Count - 1; index >= 0; index--)
        {
            var touched = AcmReverbRange.Of(memory, [staged[index]]);
            if (AcmReverbRange.Share(touched, needed))
            {
                first.Insert(0, staged[index]);
                needed = needed is null || touched is null ? null : [.. needed, .. touched];
            }
        }

        if (first.Count != 0 && AddEarly(ctx, first) is { } early)
        {
            Complete(early);
        }

        foreach (var batch in running)
        {
            Complete(batch);
        }
    }

    /// <summary>Starts a batch: its jobs run on the worker, or in the wait if that comes first.</summary>
    public void Start(CpuContext ctx, uint handle, uint context, List<AcmReverbRequest> jobs)
    {
        if (jobs.Count == 0)
        {
            return;
        }

        var batch = Add(ctx, handle, context, jobs);
        if (_queue is not null)
        {
            StartWorker();
            _queue.Add(batch);
        }

        while (Oldest(MaxRunning) is { } oldest)
        {
            Complete(oldest);
        }
    }

    /// <summary>
    /// Returns once the batch has run, with its first job's error if one failed. It never reports a batch as still running,
    /// whatever the timeout: FMOD polls with none and drops the block when the batch is not ready, which cannot happen
    /// when the job runs in its call.
    /// </summary>
    public OrbisGen2Result Wait(uint handle)
    {
        Batch? batch;
        lock (_gate)
        {
            if (!_running.TryGetValue(handle, out batch))
            {
                return _failures.GetValueOrDefault(handle, OrbisGen2Result.ORBIS_GEN2_OK);
            }
        }

        var start = AcmReverbStats.Mark();
        Complete(batch);
        AcmReverbStats.WaitedForBatch(start);
        return batch.Result;
    }

    /// <summary>Runs or waits for every started batch of a context: the title may free its memory after this.</summary>
    public void CompleteContext(uint context)
    {
        Batch[] batches;
        lock (_gate)
        {
            batches = [.. _running.Values.Where(batch => batch.Context == context)];
        }

        foreach (var batch in batches)
        {
            Complete(batch);
        }
    }

    /// <summary>
    /// Drops what has not begun and waits for what has. After this no job touches guest memory, so it can be unmapped; the
    /// guest's threads must have stopped.
    /// </summary>
    public void Abandon()
    {
        Batch[] batches;
        lock (_gate)
        {
            _staged.Clear();
            Volatile.Write(ref _stagedCount, 0);
            batches = [.. _running.Values];
        }

        foreach (var batch in batches)
        {
            if (Interlocked.Exchange(ref batch.Claimed, 1) == 0)
            {
                Finish(batch);
            }
            else
            {
                batch.Done.Wait();
            }
        }

        lock (_gate)
        {
            _failures.Clear();
        }
    }

    private Batch? Oldest(int limit)
    {
        lock (_gate)
        {
            return _running.Count > limit ? _running.First().Value : null;
        }
    }

    // A batch without a handle of the staged jobs that have not run yet; null when another thread has taken them all.
    private Batch? AddEarly(CpuContext ctx, List<AcmReverbRequest> jobs)
    {
        var batch = Add(ctx, 0, 0, jobs, early: true);
        return batch.Jobs.Count != 0 ? batch : null;
    }

    private Batch Add(CpuContext ctx, uint handle, uint context, List<AcmReverbRequest> jobs, bool early = false)
    {
        // The guest thread's memory view records its last failed access; the job must not write there from another thread.
        var memory = CpuGpuMemoryView.Resolve(ctx.Memory);
        var batch = new Batch(handle, context, memory, ctx.TargetGeneration, jobs)
        {
            Ranges = AcmReverbRange.Of(memory, jobs),
        };
        lock (_gate)
        {
            if (early)
            {
                // A job another thread has started or run since is no longer this one's to run.
                jobs.RemoveAll(job => job.Early is not null || !_staged.Exists(staged => ReferenceEquals(staged.Request, job)));
                foreach (var job in jobs)
                {
                    job.Early = batch;
                }
            }

            batch.After =
            [
                .. _running.Values.Where(other => AcmReverbRange.Share(other.Ranges, batch.Ranges)),
                .. jobs.Select(static job => job.Early).OfType<Batch>().Where(other => other != batch).Distinct(),
            ];
            if (handle != 0)
            {
                _running.Add(handle, batch);
                Volatile.Write(ref _runningCount, _running.Count);
            }
        }

        return batch;
    }

    // Runs the batch here, after the earlier ones it depends on, unless another thread has begun it; then waits for that
    // thread. A thread begins a batch only once everything before it is done, so nobody waits while holding one. True when
    // it ran here.
    private bool Complete(Batch batch)
    {
        foreach (var earlier in batch.After)
        {
            Complete(earlier);
        }

        if (Interlocked.Exchange(ref batch.Claimed, 1) == 0)
        {
            Run(batch);
            return true;
        }

        batch.Done.Wait();
        return false;
    }

    private void Run(Batch batch)
    {
        var own = HostFloatingPointControl.Capture();
        try
        {
            var context = new CpuContext(batch.Memory, batch.Generation);
            foreach (var job in batch.Jobs)
            {
                OrbisGen2Result result;
                if (job.Early is { } early && early != batch)
                {
                    result = job.EarlyResult;
                }
                else
                {
                    job.Control.ApplyMasked();
                    result = _run(context, job);
                    job.EarlyResult = result;
                }

                if (result != OrbisGen2Result.ORBIS_GEN2_OK && batch.Result == OrbisGen2Result.ORBIS_GEN2_OK)
                {
                    batch.Result = result;
                }
            }
        }
        catch (Exception exception)
        {
            batch.Result = OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            ReportFault(batch, $"{exception.GetType().Name}: {exception.Message}");
        }
        finally
        {
            own.Apply();
            Finish(batch);
        }
    }

    private void Finish(Batch batch)
    {
        lock (_gate)
        {
            _running.Remove(batch.Handle);
            Volatile.Write(ref _runningCount, _running.Count);
            if (batch.Result != OrbisGen2Result.ORBIS_GEN2_OK && batch.Handle != 0)
            {
                _failures[batch.Handle] = batch.Result;
                if (_failures.Count > MaxFailures)
                {
                    _failures.Remove(_failures.First().Key);
                }
            }
        }

        batch.After = [];
        batch.Done.Set();
        if (batch.Result != OrbisGen2Result.ORBIS_GEN2_OK)
        {
            ReportFault(batch, batch.Result.ToString());
        }
    }

    private void ReportFault(Batch batch, string reason)
    {
        if (Interlocked.Increment(ref _faultsReported) <= 8)
        {
            Console.Error.WriteLine($"[LOADER][WARN] acm.reverb: batch {batch.Handle} of context {batch.Context} failed: {reason}");
        }
    }

    private void StartWorker()
    {
        if (Volatile.Read(ref _workerStarted))
        {
            return;
        }

        lock (_gate)
        {
            if (_workerStarted)
            {
                return;
            }

            // Audio with a deadline of one mixer block. The class can only be given at creation on macOS.
            if (HostQosThread.TryStart("SharpEmu ACM", HostThreadQos.UserInteractive, 1024 * 1024, RunWorker, out var error) is null)
            {
                Console.Error.WriteLine(
                    $"[LOADER][WARN] acm.reverb: no worker with a QoS class (errno {error}); it runs at the default class.");
                new Thread(RunWorker, 1024 * 1024) { IsBackground = true, Name = "SharpEmu ACM" }.Start();
            }

            Volatile.Write(ref _workerStarted, true);
        }
    }

    private void RunWorker()
    {
        SharpEmu.HLE.Host.HostLaneReservation.ApplyToGuestThread();
        foreach (var batch in _queue!.GetConsumingEnumerable())
        {
            if (Volatile.Read(ref batch.Claimed) == 0 && Complete(batch))
            {
                AcmReverbStats.RanOnWorker(batch.Jobs.Count);
            }
        }
    }
}

/// <summary>Guest bytes a reverb job reads or writes.</summary>
internal readonly record struct AcmReverbRange(ulong Start, ulong End, bool Written)
{
    /// <summary>
    /// The samples, spectra, tails and ring position the jobs touch, or null when a descriptor cannot be read. The tables of
    /// pointers are left out: only the title writes those.
    /// </summary>
    public static List<AcmReverbRange>? Of(ICpuMemory memory, List<AcmReverbRequest> jobs)
    {
        var ranges = new List<AcmReverbRange>();
        foreach (var job in jobs)
        {
            if (!TryAdd(memory, job, ranges))
            {
                return null;
            }
        }

        return ranges;
    }

    /// <summary>Whether one of them writes what the other touches; an unknown set shares with every other.</summary>
    public static bool Share(List<AcmReverbRange>? first, List<AcmReverbRange>? second)
    {
        if (first is null || second is null)
        {
            return true;
        }

        foreach (var one in first)
        {
            foreach (var other in second)
            {
                if ((one.Written || other.Written) && one.Start < other.End && other.Start < one.End)
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static bool TryAdd(ICpuMemory memory, AcmReverbRequest job, List<AcmReverbRange> ranges)
    {
        Span<byte> input = stackalloc byte[0x28];
        Span<byte> impulse = stackalloc byte[0x20];
        Span<byte> output = stackalloc byte[0x18];
        if (AcmExports.ReadReverbInput(memory, job.InputAddress, input) != OrbisGen2Result.ORBIS_GEN2_OK)
        {
            return false;
        }

        var blockSize = BinaryPrimitives.ReadUInt32LittleEndian(input);
        var partitions = BinaryPrimitives.ReadUInt32LittleEndian(input[4..]);
        var channels = BinaryPrimitives.ReadUInt32LittleEndian(input[8..]);
        var format = BinaryPrimitives.ReadUInt32LittleEndian(input[12..]);
        var histories = BinaryPrimitives.ReadUInt64LittleEndian(input[0x18..]);
        var blocks = BinaryPrimitives.ReadUInt64LittleEndian(input[0x20..]);
        var blockBytes = (ulong)blockSize * sizeof(float);
        Add(ranges, job.InputAddress, 0x28, written: true);
        for (var channel = 0u; channel < channels; channel++)
        {
            if (!TryReadPointer(memory, histories, channel, out var entry) || !TryReadPointer(memory, entry, 0, out var ring) ||
                !TryReadPointer(memory, blocks, channel, out var block))
            {
                return false;
            }

            Add(ranges, ring, (ulong)partitions * blockSize * (uint)AcmConvolution.BinBytes(format), written: true);
            Add(ranges, block, blockBytes, written: false);
        }

        for (var index = 0; index < job.OutputCount; index++)
        {
            if (AcmExports.ReadReverbOutput(memory, job, index, blockSize, channels, impulse, output) !=
                OrbisGen2Result.ORBIS_GEN2_OK)
            {
                return false;
            }

            var impulseChannels = BinaryPrimitives.ReadUInt32LittleEndian(impulse[8..]);
            var filters = BinaryPrimitives.ReadUInt64LittleEndian(impulse[0x18..]);
            // At most this much: a filter with a table of partition sizes is packed and shorter.
            var filterBytes = (ulong)BinaryPrimitives.ReadUInt32LittleEndian(impulse[4..]) * blockSize *
                (uint)AcmConvolution.BinBytes(BinaryPrimitives.ReadUInt32LittleEndian(impulse[12..]));
            for (var channel = 0u; channel < impulseChannels; channel++)
            {
                if (!TryReadPointer(memory, filters, channel, out var entry) || !TryReadPointer(memory, entry, 0, out var filter))
                {
                    return false;
                }

                Add(ranges, filter, filterBytes, written: false);
            }

            var outputChannels = BinaryPrimitives.ReadUInt32LittleEndian(output[4..]);
            var tails = BinaryPrimitives.ReadUInt64LittleEndian(output[8..]);
            var outputs = BinaryPrimitives.ReadUInt64LittleEndian(output[0x10..]);
            for (var channel = 0u; channel < outputChannels; channel++)
            {
                if (!TryReadPointer(memory, tails, channel, out var tail) || !TryReadPointer(memory, outputs, channel, out var block))
                {
                    return false;
                }

                Add(ranges, tail, blockBytes, written: true);
                Add(ranges, block, blockBytes, written: true);
            }
        }

        return true;
    }

    private static void Add(List<AcmReverbRange> ranges, ulong start, ulong bytes, bool written) =>
        ranges.Add(new AcmReverbRange(start, start > ulong.MaxValue - bytes ? ulong.MaxValue : start + bytes, written));

    private static bool TryReadPointer(ICpuMemory memory, ulong table, uint index, out ulong pointer)
    {
        Span<byte> bytes = stackalloc byte[sizeof(ulong)];
        pointer = 0;
        if (table == 0 || !memory.TryRead(table + ((ulong)index * sizeof(ulong)), bytes))
        {
            return false;
        }

        pointer = BinaryPrimitives.ReadUInt64LittleEndian(bytes);
        return pointer != 0;
    }
}
