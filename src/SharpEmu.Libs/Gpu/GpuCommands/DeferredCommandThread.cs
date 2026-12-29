// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Host;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.GpuCommands;

// The Vulkan presenter's command thread (VulkanVideoPresenter.CommandThread) for any backend: the
// command stream is interpreted on this thread and its draws, dispatches, stores and callbacks run
// on the backend's own worker in stream order, with ParallelProgramPrefetch resolving draws'
// programs ahead on a third. Work in progress for Metal V2; the Vulkan presenter still uses its
// own copy.
// The command stream is interpreted on its own thread, which hands its work to the render thread
// in stream order. Draws, dispatches, barriers, completions and the interpreter's own stores are
// queued; a callback that returns a result waits for the render thread to run everything before it.
public sealed partial class DeferredCommandThread : AgcExports.IDeferredWorkSink
{
    // The thread runs this far ahead of the render thread at most: enough to keep it busy, and
    // no more, since a GPU round trip (a readback, a label wait) waits for everything queued.
    // Measured in Astro Bot: 4096 items halved the frame rate of a crowd scene, 16 starved the
    // render thread, 32 to 64 kept it busy. SHARPEMU_DEFERRED_QUEUE_DEPTH sets it for comparisons: a power
    // of two from 16 to 4096 (the recycling ring masks with it), rounded up.
    private static readonly int MaxOutstanding = ReadQueueDepth();

    private static int ReadQueueDepth()
    {
        if (!int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_DEFERRED_QUEUE_DEPTH"), out var depth))
        {
            return 64;
        }

        return (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Clamp(depth, 16, 4096));
    }

    private enum Kind : byte
    {
        Deferred,
        Call,
        Write,
        // A slice's prologue (BeginSlice), posted in front of the slice's first item.
        SlicePrologue,
    }

    private sealed class Item
    {
        public Kind Kind;
        public bool IsDraw;
        // A dispatch (EnqueueDeferredDispatch): it leaves DispatchGate where it is. OwnsLastJob: the job submitted just
        // before it is its own, which it does not wait for before it runs.
        public bool IsDispatch;
        public bool OwnsLastJob;
        // Orders GPU commands and changes nothing a program resolution reads: the draws after it
        // resolve without waiting for it, as they do behind a draw.
        public bool Ungated;
        // A look over the queue is done with this draw or dispatch (VisitQueuedWork). The consumer's alone.
        public bool LookedAhead;
        public AgcExports.DeferredWork? Work;
        public Action? Action;
        public ulong Address;
        public byte[]? Data;
        // The guest range a queued fill or copy writes; zero for other items.
        public ulong RangeSize;
        // Resolution jobs submitted before this non-draw item; they finish before it runs.
        public long JobsBefore;
        // A range item that stores this word over its whole range (PostFill).
        public bool IsFill;
        public uint FillValue;
        // A range item whose bytes the stream knows when it queues it: a command-processor write
        // (PostWrite) or a run of equal qwords at a stride (PostQwords). Reads of them need not drain.
        public byte[]? RangeBytes;
        public bool IsQwords;
        public ulong QwordValue;
        public ulong QwordStride;
        // An end-of-pipe label: the GPU writes it once the work before it retires, so a read on the
        // stream's thread finds the bytes as they are until then (PostLabel).
        public bool IsLabel;
        // What kind of item this is, for the draws its gate holds (ParallelProgramPrefetch.NoteGateItem).
        public ParallelProgramPrefetch.GateItemKind GateKind;
        public bool Sync;
        // A SlicePrologue's queue (its submission id is in Address).
        public int SliceQueue;
        // The item's place in the queue among the indexed ones (DeferredCommandThread.PageIndex).
        public long PostOrder;
        public volatile bool Done;
        public Exception? Failure;
    }

    private readonly CommandStreamQueue _queue;
    private readonly ICpuMemory _memory;
    private readonly Action<AgcExports.DeferredWork> _runDeferred;
    private readonly ParallelProgramPrefetch? _prefetch;
    // Wakes the thread that runs the queued items (the backend's render or GPU worker thread).
    private readonly Action _wakeConsumer;
    private readonly Thread _thread;
    private readonly bool _useHostQos;
    private SharpEmu.HLE.Host.HostHelperThread? _helperThread;
    /// <summary>The producer thread's name (and its HostThreadLifetime kind).</summary>
    public const string ThreadName = "SharpEmu command stream";

    private int _producerThreadId;
    private int _started;
    // The item the consumer runs, for a stall report (DescribeState). Written by the consumer alone; an item is recycled
    // after it ran, so a report may name the next one.
    private Item? _executing;
    private readonly object _lock = new();
    private List<Item> _incoming = new();
    private List<Item> _draining = new();
    private int _drainIndex;
    private int _outstanding;
    // The guest's work (IsGuestWork) ever queued and ever run: the first is written under _lock, the second by the consumer
    // alone. An item is counted as queued before the consumer can take it.
    private long _guestWorkQueued;
    private long _guestWorkRan;
    // What the producer sleeps on: room in the queue, or its synchronous item.
    private volatile bool _waitingForSpace;
    private volatile bool _waitingForSync;
    // The position the producer sleeps on (WaitForPosition); long.MaxValue while it does not.
    private long _waitedPosition = long.MaxValue;
    // The items ever queued, counted under _lock as they join the queue, and ever run, written by the consumer alone.
    private long _queuedPosition;
    private long _ranPosition;
    // _queuedPosition once the last item that MayStoreAnywhere had joined, and what that item is.
    private long _storePosition;
    private StoreSource _storeSource;
    private volatile bool _consumerIdle;
    private volatile bool _stopping;
    private volatile Exception? _failure;
    private long _enqueuedNonDraw;
    private long _executedNonDraw;

    // The interpreter's stores the render thread has not applied yet, oldest first; reads on
    // this thread see them over guest memory.
    private readonly object _writeLock = new();
    private readonly Queue<Item> _pendingWrites = new();
    private volatile int _pendingWriteCount;

    // The destinations of queued fills and copies; a read on this thread that overlaps one waits
    // for the render thread to run it.
    private readonly List<Item> _pendingRanges = new();
    private volatile int _pendingRangeCount;
    // The ungated items of _pendingRanges, copied on every change under _writeLock, so the resolving
    // thread asks PendingRangeHolds without the lock: it asks for every word and page a resolution
    // reads, and the lock it shared with the command and worker threads cost Demon's Souls about
    // 7 ms a frame in contention. A snapshot only ever holds items queued before the job that reads
    // it, or items already written (a recycled one at worst answers held: the resolution abandons).
    private Item[] _ungatedRanges = [];

    private static readonly long RetryTicks = CommandStreamQueue.AllBlockedRetryMilliseconds * Stopwatch.Frequency / 1000L;

    public DeferredCommandThread(
        CommandStreamQueue queue,
        ICpuMemory memory,
        Action<AgcExports.DeferredWork> runDeferred,
        ParallelProgramPrefetch? prefetch,
        Action wakeConsumer,
        bool useHostQos = false,
        bool? recycleAsyncItems = null)
    {
        _wakeConsumer = wakeConsumer;
        _queue = queue;
        _memory = memory;
        _runDeferred = runDeferred;
        _prefetch = prefetch;
        _useHostQos = useHostQos;
        if (recycleAsyncItems ?? RecycleAsyncItemsEnabled)
            _recycledItems = new Item?[MaxOutstanding];
        _thread = new Thread(SharpEmu.HLE.Host.HostThreadLifetime.Tracked(ThreadName, Run).Invoke) { IsBackground = true, Name = ThreadName };
    }

    public void Start()
    {
        if (Interlocked.Exchange(ref _started, 1) != 0)
            throw new ThreadStateException("The command thread has already started.");
        if (_useHostQos)
            _helperThread = SharpEmu.HLE.Host.HostHelperThread.Start(ThreadName, 16 * 1024 * 1024, Run);
        else
            _thread.Start();
    }

    /// <summary>Whether the producer was created with its requested native QoS class.</summary>
    public bool HasHostQos => _helperThread?.HasQos == true;

    // The producer's side since the last TakeCounters: synchronous calls, their wait, the wait for
    // room in the queue, and the items handed over.
    private long _syncRuns;
    private long _syncWaitTicks;
    private long _spaceWaitTicks;
    private long _itemsEnqueued;

    public (long SyncRuns, double SyncWaitMs, double SpaceWaitMs, long Items) TakeCounters() =>
        (Interlocked.Exchange(ref _syncRuns, 0),
            Interlocked.Exchange(ref _syncWaitTicks, 0) * 1000.0 / Stopwatch.Frequency,
            Interlocked.Exchange(ref _spaceWaitTicks, 0) * 1000.0 / Stopwatch.Frequency,
            Interlocked.Exchange(ref _itemsEnqueued, 0));

    /// <summary>
    /// Called on the command stream thread when nothing in the queue can run and it is about to wait:
    /// the backend may need to submit what it recorded so the work the stream waits on can land.
    /// </summary>
    public Action? ProducerIdle { get; set; }

    public bool IsProducerThread => Environment.CurrentManagedThreadId == Volatile.Read(ref _producerThreadId);

    // What the command stream thread is doing, for the guest frame pacer (upstream's CommandThread states).
    internal const int ProducerBusy = 0;
    internal const int ProducerIdleState = 1;
    internal const int ProducerBlockedState = 2;
    internal const int ProducerSpaceWait = 3;
    internal const int ProducerRunWait = 4;
    private volatile int _producerState = ProducerIdleState;

    internal int ProducerState => _producerState;

    /// <summary>
    /// Interpreting, or waiting on the consumer for room or a synchronous call: the stream is still producing its frame
    /// (<c>GuestFramePacer</c>).
    /// </summary>
    public bool Producing => _producerState is ProducerBusy or ProducerSpaceWait or ProducerRunWait;

    /// <summary>
    /// Guest work the stream queued has not run yet: the consumer is in it or has it before it. It runs whatever the guest
    /// does, so the frame it belongs to is still being made although the stream is through with it (BeginDeepQueue lets
    /// the stream queue a whole frame while the consumer waits for a pipeline). Host calls do not count: a blocked stream
    /// posts them for ever.
    /// </summary>
    public bool GuestWorkQueued =>
        Volatile.Read(ref _guestWorkRan) != Volatile.Read(ref _guestWorkQueued) && _failure is null;

    /// <summary>For a stall report, from any thread and without a lock: what the stream and its consumer are doing.</summary>
    public string DescribeState()
    {
        var stream = _producerState switch
        {
            ProducerBusy => "interpreting",
            ProducerIdleState => "idle",
            ProducerBlockedState => "blocked",
            ProducerSpaceWait => "waiting for queue room",
            ProducerRunWait => "waiting for a call to the worker",
            var other => $"state {other}",
        };
        var executing = _executing is { } item
            ? item.Kind switch
            {
                Kind.Deferred => item.Work?.GetType().Name ?? "deferred",
                Kind.Write => "write",
                Kind.SlicePrologue => $"slice prologue queue={item.SliceQueue}",
                _ => $"call {item.Action?.Method.DeclaringType?.Name}.{item.Action?.Method.Name}",
            }
            : "none";
        return $"stream=[{stream}] queued_items={Volatile.Read(ref _outstanding)} executing=[{executing}]" +
            (_failure is { } failure ? $" failed=[{failure.GetType().Name}: {failure.Message}]" : string.Empty);
    }

    /// <summary>Every queue waits on a label (the GPU's work, if any, is what the stream waits for).</summary>
    public bool Blocked => _producerState == ProducerBlockedState;

    public long Gate => _enqueuedNonDraw;

    // _enqueuedNonDraw as of the last gated non-draw item that was not a dispatch, nor a collector call the resolutions
    // look ahead of (ParallelProgramPrefetch.LooksAheadOfCollects; AgcExports.IDeferredWorkSink.DispatchGate).
    private long _dispatchGate;

    public long DispatchGate => _dispatchGate;

    public long EnqueueDeferredDispatch(AgcExports.DeferredWork work, bool hasJob)
    {
        var item = RentAsyncItem(Kind.Deferred);
        item.Work = work;
        item.IsDraw = false;
        item.IsDispatch = true;
        item.OwnsLastJob = hasJob;
        Enqueue(item);
        return 0;
    }

    // SHARPEMU_CTHREAD_ITEM_SITES=1: the non-draw items by kind and source, in the PERF line.
    private static readonly bool CountItemSites =
        Environment.GetEnvironmentVariable("SHARPEMU_CTHREAD_ITEM_SITES") == "1";

    private readonly Dictionary<string, long> _itemSites = new();

    private void NoteItemSite(Item item)
    {
        var name = item.Kind switch
        {
            Kind.Deferred => item.Work?.GetType().Name ?? "deferred",
            Kind.Write => "write",
            Kind.SlicePrologue => "slice_prologue",
            _ => (item.Sync ? "run:" : item.RangeSize != 0 ? "range:" : item.Ungated ? "ordering:" : "post:") + (item.Action?.Method.Name ?? "?"),
        };
        lock (_itemSites)
        {
            System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(_itemSites, name, out _)++;
        }
    }

    public string TakeItemSites()
    {
        if (!CountItemSites)
        {
            return string.Empty;
        }

        lock (_itemSites)
        {
            var top = string.Join(",", _itemSites.Where(pair => !pair.Key.StartsWith("drain:")).OrderByDescending(pair => pair.Value).Take(12).Select(pair => $"{pair.Key}={pair.Value}"));
            var drains = string.Join(",", _itemSites.Where(pair => pair.Key.StartsWith("drain:")).OrderByDescending(pair => pair.Value).Take(8).Select(pair => $"{pair.Key}={pair.Value}"));
            _itemSites.Clear();
            return $" items_by=({top}) drains_by=({drains})";
        }
    }

    public bool HasWork => Volatile.Read(ref _outstanding) != 0 || _failure is not null;

    // Read by the render loop before it waits, so a queued item wakes it. ParkConsumer sets it with the fence a park
    // needs; a consumer that sets it by hand must order its own check after the store.
    public bool ConsumerIdle
    {
        set => _consumerIdle = value;
    }

    // ---- the consumer's park ----
    //
    // The consumer announces it is about to sleep (_consumerIdle), then checks for work; the producer counts its item,
    // then reads the flag and wakes it (Enqueue). That is a store-then-load on each side, which only a full fence
    // orders: without one the consumer's check can be satisfied before its flag is visible, the producer reads the flag
    // as clear and skips the wake, and the consumer sleeps through a queued item until its timeout (100 ms for the GPU
    // worker). The producer's fence is the Interlocked increment of _outstanding; this is the consumer's.

    private long _parks;
    private long _parkTimeoutsWithWork;

    /// <summary>
    /// Parks the consumer until an item is queued, <paramref name="wake"/> is set by someone else, or the timeout.
    /// Returns whether work was there (or the wake came) before the timeout.
    /// </summary>
    public bool ParkConsumer(WaitHandle wake, int milliseconds)
    {
        var traced = FrameTrace.Begin();
        try
        {
            return ParkConsumerCore(wake, milliseconds);
        }
        finally
        {
            FrameTrace.Wait(FrameTraceWait.WorkerIdle, traced, (ulong)_ranPosition + 1);
        }
    }

    private bool ParkConsumerCore(WaitHandle wake, int milliseconds)
    {
        Interlocked.Increment(ref _parks);
        _consumerIdle = true;
        // The store above must be visible before the load in HasWork (see above).
        Interlocked.MemoryBarrier();
        try
        {
            if (HasWork)
            {
                return true;
            }

            if (wake.WaitOne(milliseconds))
            {
                return true;
            }

            // A timeout with an item queued is a wake that was lost (or one that came at the deadline): counted, so a
            // run shows whether it happens.
            if (HasWork)
            {
                Interlocked.Increment(ref _parkTimeoutsWithWork);
            }

            return false;
        }
        finally
        {
            _consumerIdle = false;
        }
    }

    /// <summary>Parks, and timeouts that found an item queued, since the last take.</summary>
    public (long Parks, long TimeoutsWithWork) TakeParkCounters() =>
        (Interlocked.Exchange(ref _parks, 0), Interlocked.Exchange(ref _parkTimeoutsWithWork, 0));

    public bool IsAlive => _helperThread is { } helper ? !helper.Join(TimeSpan.Zero) : _thread.IsAlive;

    // The producer side, on the command stream thread.

    // Items are not numbered: the whole draws and dispatches this thread runs resolve where they
    // run, so no pending-write sequence waits on them.
    public long EnqueueDeferred(AgcExports.DeferredWork work, bool isDraw)
    {
        var item = RentAsyncItem(Kind.Deferred);
        item.Work = work;
        item.IsDraw = isDraw;
        Enqueue(item);
        return 0;
    }

    public void Post(Action action) => Post(action, ParallelProgramPrefetch.GateItemKind.Call);

    // A host call of a known kind (an interrupt, a commit), for the gate counters.
    public void Post(Action action, ParallelProgramPrefetch.GateItemKind kind)
    {
        var item = RentAsyncItem(Kind.Call);
        item.Action = action;
        item.GateKind = kind;
        Enqueue(item);
    }

    // A host call that only orders GPU commands (a barrier, a pass end): the resolutions of the
    // draws after it are not held for it.
    public void PostOrdering(Action action)
    {
        var item = RentAsyncItem(Kind.Call);
        item.Action = action;
        item.Ungated = true;
        Enqueue(item);
    }

    /// <summary>What the last item that may store anywhere was (<see cref="StorePosition"/>).</summary>
    public enum StoreSource : byte
    {
        None,
        Dispatch,
        Draw,
        // A host call that names no range.
        Call,
    }

    /// <summary>
    /// The queue up to and with the last item that may store in guest memory at an address the queue does not know. Once
    /// <see cref="WaitForPosition"/> returned for it, what is still queued stores nothing a read can miss but in the ranges
    /// <see cref="HoldsNamedStore"/> tells (and in the images the draws target). The producer thread.
    /// </summary>
    public long StorePosition => Volatile.Read(ref _storePosition);

    // AgcExports.IDeferredWorkSink.CountsItems.
    public bool CountsItems => true;

    public long QueuedItems => Volatile.Read(ref _queuedPosition);

    public long RanItems => Volatile.Read(ref _ranPosition);

    public StoreSource LastStoreSource => _storeSource;

    /// <summary>The items queued and not run yet, in all and behind a position (for the reports).</summary>
    public (long All, long Behind) Queued(long position)
    {
        var queued = Volatile.Read(ref _queuedPosition);
        var ran = Volatile.Read(ref _ranPosition);
        return (Math.Max(queued - ran, 0), Math.Max(queued - Math.Max(position, ran), 0));
    }

    // Whether an item may store where nothing it carries says: a dispatch, a draw whose programs are not known to store
    // nothing (AgcExports.DeferredWork.StoresNoGuestMemory), a host call that only runs an action. A write, a fill, a copy
    // and a label name their range, and an ungated call without one only orders GPU commands (PostOrdering).
    private static StoreSource MayStoreAnywhere(Item item) => item.Kind switch
    {
        Kind.Write or Kind.SlicePrologue => StoreSource.None,
        Kind.Deferred => item.Work is { StoresNoGuestMemory: true } ? StoreSource.None : item.IsDraw ? StoreSource.Draw : StoreSource.Dispatch,
        _ => item.RangeSize != 0 || item.Ungated ? StoreSource.None : StoreSource.Call,
    };

    /// <summary>
    /// Whether a queued item that names its range (a store, a fill, a copy, a label) still has to write bytes in this one.
    /// <see cref="HoldsPendingRange"/> leaves out the stores and the labels, which its callers read around.
    /// </summary>
    public bool HoldsNamedStore(ulong address, ulong size)
    {
        if ((_pendingRangeCount == 0 && _pendingWriteCount == 0) || size == 0)
        {
            return false;
        }

        // The page index knows no labels (IsIndexed), so the ranges are walked.
        lock (_writeLock)
        {
            foreach (var pending in _pendingRanges)
            {
                if (address < pending.Address + pending.RangeSize && pending.Address < address + size)
                {
                    return true;
                }
            }

            return OverlapsQueuedStoreLocked(null, address, size);
        }
    }

    // The first items up to a position run before this returns; those queued after it may still be waiting to run. Nothing is
    // queued for it, so it holds no resolution of the draws behind it either. The producer thread. Returns whether it waited.
    public bool WaitForPosition(long position)
    {
        if (Volatile.Read(ref _ranPosition) >= position)
        {
            return false;
        }

        Interlocked.Increment(ref _syncRuns);
        var previous = _producerState;
        _producerState = ProducerRunWait;
        var started = Stopwatch.GetTimestamp();
        var traced = FrameTrace.On ? started : 0;
        try
        {
            if (_consumerIdle)
            {
                _wakeConsumer();
            }

            var spin = new PauseSpin(rounds: 100);
            while (Volatile.Read(ref _ranPosition) < position && spin.Next())
            {
            }

            if (Volatile.Read(ref _ranPosition) < position)
            {
                lock (_lock)
                {
                    for (;;)
                    {
                        // As WaitFor: the flag, a full fence, then the check; the consumer checks the other way round.
                        Volatile.Write(ref _waitedPosition, position);
                        Interlocked.MemoryBarrier();
                        if (Volatile.Read(ref _ranPosition) >= position || _failure is not null)
                        {
                            break;
                        }

                        Monitor.Wait(_lock, 10);
                    }

                    Volatile.Write(ref _waitedPosition, long.MaxValue);
                }
            }

            if (Volatile.Read(ref _ranPosition) < position)
            {
                ThrowIfFailed();
            }
        }
        finally
        {
            _producerState = previous;
            Interlocked.Add(ref _syncWaitTicks, Stopwatch.GetTimestamp() - started);
            FrameTrace.Wait(FrameTraceWait.StreamPosition, traced, (ulong)position);
        }

        return true;
    }

    // Every queued item runs before this returns (ICommandStreamHost.SettleDeferredWork on the Metal host).
    public void RunQueued() => Run(static () => { });

    public void Run(Action action)
    {
        var item = new Item { Kind = Kind.Call, Action = action, Sync = true, GateKind = ParallelProgramPrefetch.GateItemKind.Wait };
        Interlocked.Increment(ref _syncRuns);
        var producer = IsProducerThread;
        var previous = _producerState;
        if (producer)
        {
            _producerState = ProducerRunWait;
        }

        try
        {
            Enqueue(item);
            var position = Volatile.Read(ref _queuedPosition);
            var started = Stopwatch.GetTimestamp();
            var traced = FrameTrace.On ? started : 0;
            WaitFor(item);
            Interlocked.Add(ref _syncWaitTicks, Stopwatch.GetTimestamp() - started);
            FrameTrace.Wait(FrameTraceWait.StreamPosition, traced, (ulong)position);
        }
        finally
        {
            if (producer)
            {
                _producerState = previous;
            }
        }
    }

    public T Run<T>(Func<T> function)
    {
        T result = default!;
        Run(() => { result = function(); });
        return result;
    }

    public void PostWrite(ulong address, ReadOnlySpan<byte> data) => PostOwnedWrite(address, data.ToArray());

    // A store whose bytes the caller hands over: they are queued as they are, not copied again.
    public void PostOwnedWrite(ulong address, byte[] data)
    {
        var item = RentAsyncItem(Kind.Write);
        item.Address = address;
        item.Data = data;
        item.GateKind = ParallelProgramPrefetch.GateItemKind.CommandProcessorWrite;
        lock (_writeLock)
        {
            _pendingWrites.Enqueue(item);
            _pendingWriteCount = _pendingWrites.Count;
            IndexPending(item, add: true);
        }

        Enqueue(item);
    }

    // A fill or copy the render thread runs in order; reads of its destination wait for it.
    // An ungated one writes nothing but its range: the draws after it resolve their programs
    // without waiting for it, and a resolution that reads the range while it is still queued is
    // abandoned instead (PendingRangeHolds).
    public void PostRange(Action action, ulong address, ulong size, bool ungated = false)
    {
        var item = RentAsyncItem(Kind.Call);
        item.Action = action;
        item.Address = address;
        item.RangeSize = size;
        item.Ungated = ungated && size != 0;
        item.JobsBefore = _prefetch?.Submitted ?? 0;
        item.GateKind = ParallelProgramPrefetch.GateItemKind.Range;
        if (size != 0)
        {
            lock (_writeLock)
            {
                _pendingRanges.Add(item);
                _pendingRangeCount = _pendingRanges.Count;
                PublishUngatedRange(item, add: true);
                IndexPending(item, add: true);
            }
        }

        Enqueue(item);
    }

    // An end-of-pipe label write: it holds the range only for the program resolutions after it
    // (PendingRangeHolds); the stream's own reads do not wait for it, as the label lands later.
    public void PostLabel(Action action, ulong address, ulong size, bool ungated = false)
    {
        var item = RentAsyncItem(Kind.Call);
        item.IsLabel = size != 0;
        item.GateKind = ParallelProgramPrefetch.GateItemKind.Label;
        item.Action = action;
        item.Address = address;
        item.RangeSize = size;
        item.Ungated = ungated && size != 0;
        item.JobsBefore = _prefetch?.Submitted ?? 0;
        if (size != 0)
        {
            lock (_writeLock)
            {
                _pendingRanges.Add(item);
                _pendingRangeCount = _pendingRanges.Count;
                PublishUngatedRange(item, add: true);
                IndexPending(item, add: true);
            }
        }

        Enqueue(item);
    }

    // A fill the worker stages as a command-processor write of one repeated word: a read of bytes it
    // covers, with nothing queued after it over them, is answered from the word without waiting.
    public void PostFill(Action action, ulong address, ulong size, uint value, bool ungated = false)
    {
        var item = RentAsyncItem(Kind.Call);
        item.IsFill = size != 0;
        item.GateKind = ParallelProgramPrefetch.GateItemKind.Range;
        item.FillValue = value;
        item.Action = action;
        item.Address = address;
        item.RangeSize = size;
        item.Ungated = ungated && size != 0;
        item.JobsBefore = _prefetch?.Submitted ?? 0;
        if (size != 0)
        {
            lock (_writeLock)
            {
                _pendingRanges.Add(item);
                _pendingRangeCount = _pendingRanges.Count;
                PublishUngatedRange(item, add: true);
                IndexPending(item, add: true);
            }
        }

        Enqueue(item);
    }

    // A command-processor write of known bytes: like PostRange, but a read of bytes it covers, with
    // nothing queued after it over them, is answered from the bytes without draining the queue.
    public void PostWrite(Action action, ulong address, byte[] bytes, bool ungated = false)
    {
        PostKnownRange(action, address, (ulong)bytes.Length, ungated, bytes, qwords: false, 0, 0);
    }

    // Equal qwords every strideBytes from address (count of them), known when queued.
    public void PostQwords(Action action, ulong address, ulong size, ulong value, ulong strideBytes, bool ungated = false)
    {
        PostKnownRange(action, address, size, ungated, null, qwords: strideBytes >= sizeof(ulong), value, strideBytes);
    }

    private void PostKnownRange(Action action, ulong address, ulong size, bool ungated, byte[]? bytes, bool qwords, ulong value, ulong stride)
    {
        var item = RentAsyncItem(Kind.Call);
        item.Action = action;
        item.Address = address;
        item.RangeSize = size;
        item.Ungated = ungated && size != 0;
        item.JobsBefore = _prefetch?.Submitted ?? 0;
        item.GateKind = ParallelProgramPrefetch.GateItemKind.CommandProcessorWrite;
        if (KnownRangeReads)
        {
            item.RangeBytes = bytes;
            item.IsQwords = qwords;
            item.QwordValue = value;
            item.QwordStride = stride;
        }

        if (size != 0)
        {
            lock (_writeLock)
            {
                _pendingRanges.Add(item);
                _pendingRangeCount = _pendingRanges.Count;
                PublishUngatedRange(item, add: true);
                IndexPending(item, add: true);
            }
        }

        Enqueue(item);
    }

    // SHARPEMU_CTHREAD_KNOWN_RANGE_READS=0: a read over a queued command-processor write drains the
    // queue again. Demon's Souls polls words its compute queues just wrote some 240 times a frame,
    // and each drain held the stream until the render thread had run everything queued (~25 ms a frame).
    private static readonly bool KnownRangeReads =
        Environment.GetEnvironmentVariable("SHARPEMU_CTHREAD_KNOWN_RANGE_READS") != "0";

    // The byte the item stores at address, when the stream knows it.
    private static bool TryKnownByte(Item item, ulong address, out byte value)
    {
        value = 0;
        var offset = address - item.Address;
        if (item.IsFill)
        {
            value = (byte)(item.FillValue >> (int)(offset % sizeof(uint) * 8));
            return true;
        }

        if (item.RangeBytes is { } bytes)
        {
            if (offset >= (ulong)bytes.Length)
            {
                return false;
            }

            value = bytes[(int)offset];
            return true;
        }

        if (item.IsQwords)
        {
            var within = offset % item.QwordStride;
            if (within >= sizeof(ulong))
            {
                return false;
            }

            value = (byte)(item.QwordValue >> (int)(within * 8));
            return true;
        }

        return false;
    }

    /// <summary>
    /// The bytes as the stream wrote them when the last queued range item over them is a fill or a
    /// write of known bytes (PostWrite, PostQwords) that covers them all and no queued store overlaps them; false otherwise. Command stream thread.
    /// </summary>
    public bool TryReadQueuedFill(ulong address, Span<byte> destination)
    {
        if (Volatile.Read(ref _pendingRangeCount) == 0 || destination.IsEmpty)
        {
            return false;
        }

        var size = (ulong)destination.Length;
        if (!MayHavePendingItem(address, size))
        {
            return false;
        }

        lock (_writeLock)
        {
            var onPage = PendingOnPage(address, size);
            Item? last = null;
            foreach (var pending in onPage ?? _pendingRanges)
            {
                if (pending.Kind != Kind.Write && !pending.IsLabel && address < pending.Address + pending.RangeSize &&
                    pending.Address < address + size)
                {
                    last = pending;
                }
            }

            if (onPage is not null)
            {
                // A wide item queued after the page's last one decides the bytes instead.
                foreach (var pending in _widePending)
                {
                    if (pending.Kind != Kind.Write && address < pending.Address + pending.RangeSize &&
                        pending.Address < address + size && (last is null || pending.PostOrder > last.PostOrder))
                    {
                        last = pending;
                    }
                }
            }

            if (last is null || address < last.Address || address + size > last.Address + last.RangeSize ||
                !(last.IsFill || last.RangeBytes is not null || last.IsQwords))
            {
                return false;
            }

            if (OverlapsQueuedStoreLocked(onPage, address, size))
            {
                return false;
            }

            // The last item over the bytes stores every one of them, so it alone decides them; a byte
            // between its strided qwords is some earlier item's, and the read drains as before.
            for (var index = 0; index < destination.Length; index++)
            {
                if (!TryKnownByte(last, address + (ulong)index, out destination[index]))
                {
                    return false;
                }
            }

            return true;
        }
    }

    // Whether a queued fill or copy still has to write bytes in this range (what WaitForPendingRange waits for), without
    // waiting. The producer thread.
    public bool HoldsPendingRange(ulong address, ulong size) => _pendingRangeCount != 0 && OverlapsPendingRange(address, size);

    // Runs every queued item when one of them is a fill or copy into this range.
    public void WaitForPendingRange(ulong address, ulong size)
    {
        if (_pendingRangeCount != 0 && OverlapsPendingRange(address, size))
        {
            if (CountItemSites)
            {
                NoteDrainSite(address, size);
            }

            Run(static () => { });
        }
    }

    /// <summary>
    /// Whether an ungated range item queued before resolution job <paramref name="job"/> (its index
    /// among the submitted jobs) still has to write bytes in the range. Any thread.
    /// </summary>
    public bool PendingRangeHolds(long job, ulong address, ulong size)
    {
        foreach (var pending in Volatile.Read(ref _ungatedRanges))
        {
            if (pending.JobsBefore <= job &&
                address < pending.Address + pending.RangeSize && pending.Address < address + size)
            {
                return true;
            }
        }

        // An item of this list may have run and been emptied for its next use since: then its bytes are there, and the
        // caller's read of them has to come after the fields read here.
        Volatile.ReadBarrier();
        return false;
    }

    /// <summary>
    /// Whether any item queued before resolution job <paramref name="job"/> that names its range (a store, a fill, a copy, a
    /// label), gated or not, still has to write bytes in this one: what a look past the job's gate must not read
    /// (ParallelProgramPrefetch.ResolvePastGate). Any thread.
    /// </summary>
    public bool NamedStoreHolds(long job, ulong address, ulong size)
    {
        if ((_pendingRangeCount == 0 && _pendingWriteCount == 0) || size == 0)
        {
            return false;
        }

        lock (_writeLock)
        {
            foreach (var pending in _pendingRanges)
            {
                if (pending.JobsBefore <= job && address < pending.Address + pending.RangeSize && pending.Address < address + size)
                {
                    return true;
                }
            }

            foreach (var pending in _pendingWrites)
            {
                if (pending.JobsBefore <= job && address < pending.Address + (ulong)pending.Data!.Length && pending.Address < address + size)
                {
                    return true;
                }
            }
        }

        return false;
    }

    // Under _writeLock.
    private void PublishUngatedRange(Item item, bool add)
    {
        if (!item.Ungated)
        {
            return;
        }

        var current = _ungatedRanges;
        if (add)
        {
            var grown = new Item[current.Length + 1];
            current.CopyTo(grown, 0);
            grown[^1] = item;
            Volatile.Write(ref _ungatedRanges, grown);
            return;
        }

        var index = Array.IndexOf(current, item);
        if (index < 0)
        {
            return;
        }

        if (current.Length == 1)
        {
            Volatile.Write(ref _ungatedRanges, []);
            return;
        }

        var shrunk = new Item[current.Length - 1];
        Array.Copy(current, 0, shrunk, 0, index);
        Array.Copy(current, index + 1, shrunk, index, current.Length - index - 1);
        Volatile.Write(ref _ungatedRanges, shrunk);
    }

    // Which read drained the queue, and which queued item held the bytes (SHARPEMU_CTHREAD_ITEM_SITES=1).
    private void NoteDrainSite(ulong address, ulong size)
    {
        var holder = "?";
        lock (_writeLock)
        {
            foreach (var pending in _pendingRanges)
            {
                if (!pending.IsLabel && address < pending.Address + pending.RangeSize && pending.Address < address + size)
                {
                    holder = $"{pending.Action?.Method.Name ?? "?"}:fill={pending.IsFill}:+{pending.RangeSize}";
                }
            }
        }

        var frames = new System.Diagnostics.StackTrace(2, false).GetFrames();
        var callers = string.Join("<", frames.Take(4).Select(frame => frame.GetMethod()?.Name ?? "?"));
        var name = $"drain:{callers}@{holder}/{size}";
        lock (_itemSites)
        {
            System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(_itemSites, name, out _)++;
        }
    }

    private bool OverlapsPendingRange(ulong address, ulong size)
    {
        if (!MayHavePendingItem(address, size))
        {
            return false;
        }

        lock (_writeLock)
        {
            var onPage = PendingOnPage(address, size);
            foreach (var pending in onPage ?? _pendingRanges)
            {
                if (pending.Kind != Kind.Write && !pending.IsLabel && address < pending.Address + pending.RangeSize &&
                    pending.Address < address + size)
                {
                    return true;
                }
            }

            if (onPage is not null)
            {
                foreach (var pending in _widePending)
                {
                    if (pending.Kind != Kind.Write && address < pending.Address + pending.RangeSize && pending.Address < address + size)
                    {
                        return true;
                    }
                }
            }

            return false;
        }
    }

    // Under _writeLock: whether a queued store overlaps the range; onPage is PendingOnPage's answer.
    private bool OverlapsQueuedStoreLocked(List<Item>? onPage, ulong address, ulong size)
    {
        if (_pendingWrites.Count == 0)
        {
            return false;
        }

        if (onPage is not null)
        {
            foreach (var write in onPage)
            {
                if (write.Kind == Kind.Write && address < write.Address + (ulong)write.Data!.Length && write.Address < address + size)
                {
                    return true;
                }
            }

            foreach (var write in _widePending)
            {
                if (write.Kind == Kind.Write && address < write.Address + (ulong)write.Data!.Length && write.Address < address + size)
                {
                    return true;
                }
            }

            return false;
        }

        foreach (var write in _pendingWrites)
        {
            if (address < write.Address + (ulong)write.Data!.Length && write.Address < address + size)
            {
                return true;
            }
        }

        return false;
    }

    // Guest memory as the stream sees it: with its own stores applied, queued or not.
    public bool ReadOverlay(ulong address, Span<byte> destination)
    {
        WaitForPendingRange(address, (ulong)destination.Length);
        // No queued store on the read's pages: memory is what the stream wrote, read without the lock.
        if (_pendingWriteCount == 0 || !MayHavePendingItem(address, (ulong)destination.Length))
        {
            return _memory.TryRead(address, destination);
        }

        lock (_writeLock)
        {
            if (!_memory.TryRead(address, destination))
            {
                return false;
            }

            var end = address + (ulong)destination.Length;
            var onPage = PendingOnPage(address, (ulong)destination.Length);
            if (onPage is null || _widePendingCount != 0)
            {
                // Every queued store, oldest first: a wide one interleaves with the page's in queue order.
                foreach (var write in _pendingWrites)
                {
                    ApplyQueuedStore(write, address, end, destination);
                }

                return true;
            }

            foreach (var write in onPage)
            {
                if (write.Kind == Kind.Write)
                {
                    ApplyQueuedStore(write, address, end, destination);
                }
            }

            return true;
        }
    }

    private static void ApplyQueuedStore(Item write, ulong address, ulong end, Span<byte> destination)
    {
        var writeEnd = write.Address + (ulong)write.Data!.Length;
        if (write.Address >= end || writeEnd <= address)
        {
            return;
        }

        var start = Math.Max(address, write.Address);
        var stop = Math.Min(end, writeEnd);
        write.Data.AsSpan((int)(start - write.Address), (int)(stop - start))
            .CopyTo(destination[(int)(start - address)..]);
    }

    // SHARPEMU_CT_ITEM_KINDS=1 (diagnostic): every two seconds, the non-draw items the stream handed over, by kind and
    // by the deferred work's type or the posted action's method.
    private static readonly bool TraceItemKinds = Environment.GetEnvironmentVariable("SHARPEMU_CT_ITEM_KINDS") == "1";
    private readonly Dictionary<string, int> _itemKinds = new(StringComparer.Ordinal);
    private long _itemKindsReported;

    private void NoteItemKind(Item item)
    {
        var key = item.Kind switch
        {
            Kind.Deferred => $"deferred:{item.Work?.GetType().Name}",
            Kind.Call => $"call:{item.Action?.Method.DeclaringType?.Name}.{item.Action?.Method.Name}{(item.RangeSize != 0 ? ":range" : string.Empty)}",
            _ => $"write:{item.Data?.Length}",
        };
        _itemKinds[key] = _itemKinds.GetValueOrDefault(key) + 1;
        var now = Stopwatch.GetTimestamp();
        if (now - _itemKindsReported < 2 * Stopwatch.Frequency)
        {
            return;
        }

        _itemKindsReported = now;
        Console.Error.WriteLine("[GPU][CT-ITEMS] " + string.Join(" ",
            _itemKinds.OrderByDescending(static pair => pair.Value).Take(12).Select(static pair => $"{pair.Key}={pair.Value}")));
        _itemKinds.Clear();
    }

    // A gated item the draws and dispatches after it resolve ahead of (DispatchGate).
    private bool LookedOver(Item item) =>
        item.IsDispatch || (item.GateKind == ParallelProgramPrefetch.GateItemKind.Collect && _prefetch is { LooksAheadOfCollects: true });

    private void Enqueue(Item item)
    {
        ThrowIfFailed();
        if (_slicePrologueOwed && IsProducerThread)
        {
            EnqueueSlicePrologue();
        }

        _postSequence++;
        if (!item.IsDraw && !item.Ungated)
        {
            item.JobsBefore = (_prefetch?.Submitted ?? 0) - (item.OwnsLastJob ? 1 : 0);
            _enqueuedNonDraw++;
            if (!LookedOver(item))
            {
                _dispatchGate = _enqueuedNonDraw;
            }

            _prefetch?.NoteGateItem(_enqueuedNonDraw, GateKindOf(item));

            if (TraceItemKinds)
            {
                NoteItemKind(item);
            }
        }

        if (CountItemSites && !item.IsDraw)
        {
            NoteItemSite(item);
        }

        Interlocked.Increment(ref _itemsEnqueued);
        if (Volatile.Read(ref _outstanding) >= _depth)
        {
            var started = Stopwatch.GetTimestamp();
            var producer = IsProducerThread;
            var previous = _producerState;
            if (producer)
            {
                _producerState = ProducerSpaceWait;
            }

            var traced = FrameTrace.On ? started : 0;
            try
            {
                WaitForSpace();
            }
            finally
            {
                if (producer)
                {
                    _producerState = previous;
                }
            }

            Interlocked.Add(ref _spaceWaitTicks, Stopwatch.GetTimestamp() - started);
            FrameTrace.Wait(FrameTraceWait.StreamSpace, traced, (ulong)Math.Max(_queuedPosition - _depth / 2 + 1, 0));
        }

        long position;
        lock (_lock)
        {
            if (IsGuestWork(item))
            {
                _guestWorkQueued++;
            }

            _incoming.Add(item);
            position = _queuedPosition + 1;
            Volatile.Write(ref _queuedPosition, position);
            if (MayStoreAnywhere(item) is not StoreSource.None and var source)
            {
                _storeSource = source;
                Volatile.Write(ref _storePosition, _queuedPosition);
            }
        }

        if (FrameTrace.On && IsProducerThread)
        {
            FrameTrace.Stream.Queue(position, _prefetch?.Submitted ?? 0);
        }

        Interlocked.Increment(ref _outstanding);
        if (_consumerIdle || item.Sync)
        {
            _wakeConsumer();
        }
    }

    private static ParallelProgramPrefetch.GateItemKind GateKindOf(Item item) => item.Kind switch
    {
        Kind.Write => ParallelProgramPrefetch.GateItemKind.CommandProcessorWrite,
        Kind.Deferred => item.IsDispatch ? ParallelProgramPrefetch.GateItemKind.Dispatch : ParallelProgramPrefetch.GateItemKind.Other,
        _ => item.GateKind == ParallelProgramPrefetch.GateItemKind.None ? ParallelProgramPrefetch.GateItemKind.Other : item.GateKind,
    };

    private void WaitForSpace()
    {
        // The frame waits for the render thread to catch up, as it waits for a pipeline compile (upstream's
        // Vulkan CommandThread.WaitForSpace scope): a scene that creates and uploads thousands of images keeps it.
        using var stall = SharpEmu.HLE.HostCompileStall.Shared.BeginWorkerWait();
        lock (_lock)
        {
            // The flag is set before the check: the render thread reads it after it changes what is checked.
            for (;;)
            {
                _waitingForSpace = true;
                Interlocked.MemoryBarrier();
                if (Volatile.Read(ref _outstanding) < _depth / 2 || _failure is not null)
                {
                    break;
                }

                Monitor.Wait(_lock, 10);
            }

            _waitingForSpace = false;
        }

        ThrowIfFailed();
    }

    private void WaitFor(Item item)
    {
        var spin = new PauseSpin(rounds: 100);
        while (!item.Done && spin.Next())
        {
        }

        if (!item.Done)
        {
            lock (_lock)
            {
                for (;;)
                {
                    _waitingForSync = true;
                    Interlocked.MemoryBarrier();
                    if (item.Done || _failure is not null)
                    {
                        break;
                    }

                    Monitor.Wait(_lock, 10);
                }

                _waitingForSync = false;
            }
        }

        if (item.Failure is { } failure)
        {
            throw WrapFailure("A command stream callback failed on the render thread.", failure);
        }

        if (!item.Done)
        {
            ThrowIfFailed();
        }
    }

    // The consumer side, on the render thread. Runs queued items until the deadline or until
    // none is left; returns how many ran.
    public int RunBatch(long deadline, int maxItems, Action betweenItems)
    {
        if (_drainIndex == _draining.Count)
        {
            _draining.Clear();
            _drainIndex = 0;
            lock (_lock)
            {
                (_incoming, _draining) = (_draining, _incoming);
            }

            if (_draining.Count == 0)
            {
                ThrowIfFailed();
                return 0;
            }
        }

        var ran = 0;
        _consumerThreadId = Environment.CurrentManagedThreadId;
        while (_drainIndex < _draining.Count)
        {
            var item = _draining[_drainIndex];
            _draining[_drainIndex++] = null!;
            _executing = item;
            if (FrameTrace.On)
            {
                FrameTrace.Worker.Begin(item.IsDispatch ? (byte)1 : item.IsDraw ? (byte)2 : (byte)3, _ranPosition + 1, _executedNonDraw);
            }

            Execute(item);
            _executing = null;
            if (IsGuestWork(item))
            {
                _queue.Progress.Advance();
                Volatile.Write(ref _guestWorkRan, _guestWorkRan + 1);
            }

            ran++;
            Volatile.Write(ref _ranPosition, _ranPosition + 1);
            var outstanding = Interlocked.Decrement(ref _outstanding);
            // One pulse per wait: the producer sets its flag again if it keeps waiting.
            var wakeForSync = item.Sync && _waitingForSync;
            var wakeForSpace = _waitingForSpace && outstanding < _depth / 2;
            var wakeForPosition = Volatile.Read(ref _waitedPosition) <= _ranPosition;
            if (wakeForSync || wakeForSpace || wakeForPosition)
            {
                if (wakeForPosition)
                {
                    Volatile.Write(ref _waitedPosition, long.MaxValue);
                }

                if (wakeForSync)
                {
                    _waitingForSync = false;
                }

                if (wakeForSpace)
                {
                    _waitingForSpace = false;
                }

                lock (_lock)
                {
                    Monitor.PulseAll(_lock);
                }
            }

            // Execute has removed pending write/range references, and the consumer has finished
            // reading the item. Synchronous callers still own their result, so never recycle them.
            if (!item.Sync)
                RecycleAsyncItem(item);

            betweenItems();
            if (ran >= maxItems || ((ran & 31) == 0 && Stopwatch.GetTimestamp() >= deadline))
            {
                break;
            }
        }

        if (FrameTrace.On)
        {
            FrameTrace.Worker.End(_executedNonDraw);
        }

        return ran;
    }

    // What the stall watchdog counts as the GPU side getting on (GuestGpuProgress), and the frame pacer as a frame still
    // being made while it is queued (GuestWorkQueued): the guest's draws, dispatches, writes, copies and labels. A plain
    // call is not one: a stream blocked on a label that never comes posts them for ever (the commit before each wait, the
    // submission it re-enters every retry interval), each with its slice's prologue in front.
    private static bool IsGuestWork(Item item) => item.Kind switch
    {
        Kind.Call => item.RangeSize != 0,
        Kind.SlicePrologue => false,
        _ => true,
    };

    private void Execute(Item item)
    {
        if (item.IsDraw)
        {
            _runDeferred(item.Work!);
            return;
        }

        if (SharpEmu.HLE.Diagnostics.DiagDelay.WorkerItem)
        {
            SharpEmu.HLE.Diagnostics.DiagDelay.Hit(SharpEmu.HLE.Diagnostics.DelaySite.WorkerItem);
        }

        // A write still waits for the resolutions before it: they read the bytes as they were.
        if (!item.Ungated || item.RangeSize != 0)
        {
            _prefetch?.WaitFinished(item.JobsBefore);
        }

        // Nor does one of the draws after an item that holds them read while it runs: a look past its gate ends first.
        if (!item.Ungated && !LookedOver(item))
        {
            _prefetch?.WaitForLookPastGate();
        }

        try
        {
            switch (item.Kind)
            {
                case Kind.Deferred:
                    _runDeferred(item.Work!);
                    break;
                case Kind.Call:
                    item.Action!();
                    break;
                case Kind.Write:
                    ApplyWrite(item);
                    break;
                case Kind.SlicePrologue:
                    _slicePrologue!(item.SliceQueue, item.Address);
                    break;
            }
        }
        catch (Exception exception) when (item.Sync)
        {
            item.Failure = exception;
        }
        catch (Exception exception)
        {
            _failure ??= exception;
            throw;
        }
        finally
        {
            if (!item.Ungated)
            {
                _executedNonDraw++;
            }

            if (item.RangeSize != 0)
            {
                lock (_writeLock)
                {
                    _pendingRanges.Remove(item);
                    _pendingRangeCount = _pendingRanges.Count;
                    PublishUngatedRange(item, add: false);
                    IndexPending(item, add: false);
                }
            }

            if (!item.Ungated)
            {
                _prefetch?.AdvanceGate(_executedNonDraw);
            }

            if (item.Sync)
            {
                item.Done = true;
            }
        }
    }

    private void ApplyWrite(Item item)
    {
        lock (_writeLock)
        {
            var written = _memory.TryWrite(item.Address, item.Data);
            if (!ReferenceEquals(_pendingWrites.Peek(), item))
            {
                throw GpuFatal.Fatal("The command stream stores ran out of order.");
            }

            _pendingWrites.Dequeue();
            _pendingWriteCount = _pendingWrites.Count;
            IndexPending(item, add: false);
            if (!written)
            {
                throw GpuFatal.Fatal(
                    $"The command stream cannot write guest memory: address=0x{item.Address:X16} size={item.Data!.Length}.");
            }
        }
    }

    public void ThrowIfFailed()
    {
        if (_failure is { } failure)
        {
            throw WrapFailure("The command stream thread failed.", failure);
        }
    }

    // A failure handed across threads. A read the stopping GPU host refused stays an UnlandedReadException: wrapped in an
    // InvalidOperationException it would match the filters that take that type for a rejected shader or plan
    // (ShaderProgramCache) and let the slice go on, each later read refused again, instead of ending it.
    internal static Exception WrapFailure(string message, Exception failure) =>
        UnlandedReadException.IsStop(failure)
            ? new UnlandedReadException(message, failure)
            : new InvalidOperationException(message, failure);

    // Ends the thread after its current slice; the render thread keeps running its items
    // meanwhile, since the slice may wait for one. A thread still running after the bound is
    // reported and left (it stops at its next slice): a shutdown never waits for it forever.
    // Returns whether the thread has ended (true when it never started): only then may its owner
    // release what it uses. Called on the command thread itself, it neither waits for itself nor
    // runs the items (they are the consumer's): the thread is told to stop, leaves at its next look
    // at the flag once this call has returned, and Stop answers false, so the owner keeps what the
    // thread still uses on its way out.
    public bool Stop(Action runItems)
    {
        _stopping = true;
        _queue.Wake();
        // The producer may be parked for room or for a synchronous item: the items it waits on run below.
        lock (_lock) Monitor.PulseAll(_lock);
        if (Volatile.Read(ref _started) == 0)
        {
            runItems();
            return true;
        }

        if (IsProducerThread)
        {
            return false;
        }

        // An item that fails does not end the wait: the thread still has to end before its owner releases
        // what it uses. The first failure is thrown once it has (or once it was reported).
        Exception? failure = null;
        var deadline = Stopwatch.GetTimestamp() + 5 * Stopwatch.Frequency;
        while (IsAlive && Stopwatch.GetTimestamp() < deadline)
        {
            RunItems();
            if (_helperThread is { } helper) helper.Join(TimeSpan.FromMilliseconds(1));
            else _thread.Join(1);
        }

        RunItems();
        if (IsAlive && Interlocked.Exchange(ref _stopReported, 1) == 0)
        {
            Console.Error.WriteLine($"[GPU][WARN] The thread \"{ThreadName}\" did not end within 5000 ms of its owner's shutdown; it is left running.");
        }

        if (failure is not null)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(failure);
        }

        return !IsAlive;

        void RunItems()
        {
            try
            {
                runItems();
            }
            catch (Exception exception)
            {
                failure ??= exception;
            }
        }
    }

    private int _stopReported;

    private void Run()
    {
        // A native helper can enter before Start has returned its wrapper. Publish
        // identity from the body, rather than depending on that wrapper assignment.
        Volatile.Write(ref _producerThreadId, Environment.CurrentManagedThreadId);
        try
        {
            var lastProgress = Stopwatch.GetTimestamp();
            while (!_stopping)
            {
                _producerState = ProducerBusy;
                if (SharpEmu.HLE.Diagnostics.DiagDelay.Pm4)
                {
                    SharpEmu.HLE.Diagnostics.DiagDelay.Hit(SharpEmu.HLE.Diagnostics.DelaySite.Pm4);
                }

                var result = _queue.ProcessOne();
                if (FrameTrace.On)
                {
                    FrameTrace.Stream.Flush();
                }

                switch (result)
                {
                    case SliceResult.NoWork:
                        _producerState = ProducerIdleState;
                        ProducerIdle?.Invoke();
                        var traced = FrameTrace.Begin();
                        _ = _queue.WaitForWork(8);
                        FrameTrace.Wait(FrameTraceWait.StreamNoWork, traced);
                        break;
                    case SliceResult.AllBlocked:
                        _producerState = ProducerBlockedState;
                        ProducerIdle?.Invoke();
                        WaitBlocked(ref lastProgress);
                        break;
                    case SliceResult.BlockedWithoutProgress:
                        if (!_queue.HasUnblockedPending)
                        {
                            _producerState = ProducerBlockedState;
                            ProducerIdle?.Invoke();
                            WaitBlocked(ref lastProgress);
                        }

                        break;
                    default:
                        lastProgress = Stopwatch.GetTimestamp();
                        break;
                }
            }
        }
        catch (Exception exception)
        {
            _failure ??= exception;
            _wakeConsumer();
        }
        finally
        {
            // A stopped or failed stream produces nothing: the frame pacer must not hold the clock for it.
            _producerState = ProducerIdleState;
        }
    }

    // Blocked heads retry when a GPU completion or a presentation unblocks them, or every
    // retry interval without progress.
    private void WaitBlocked(ref long lastProgress)
    {
        var remaining = RetryTicks - (Stopwatch.GetTimestamp() - lastProgress);
        if (remaining <= 0)
        {
            _queue.RetryBlocked();
            lastProgress = Stopwatch.GetTimestamp();
            return;
        }

        var traced = FrameTrace.Begin();
        _ = _queue.WaitForRetryInterval((int)Math.Max(1, remaining * 1000 / Stopwatch.Frequency));
        FrameTrace.Wait(FrameTraceWait.StreamBlocked, traced);
    }
}
