// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;

namespace SharpEmu.HLE.Diagnostics;

/// <summary>Where a live switch's new value takes effect (<see cref="LiveSwitch"/>).</summary>
public enum LiveOwner
{
    /// <summary>
    /// The GPU worker, at its frame boundary: a flip published (<see cref="LiveAb.WorkerFrame"/>), after the frame's
    /// command buffer went out and before the next item. The process whose worker commits the value acknowledges it.
    /// </summary>
    Worker,

    /// <summary>At once, on the controller's thread: a value no cache or state depends on (the delay probe).</summary>
    Immediate,
}

/// <summary>
/// A switch whose value can change while the game runs (docs/macos/configuration.md, "Live switches"). Its initial
/// value is read from the environment as the static switch was. A new value is requested by the live controller
/// (<see cref="LiveAb"/>) and committed by the owner (<see cref="LiveOwner"/>) at a safe point; on commit the owner's
/// subscribers run on that thread and reset whatever depends on the switch. Code reads either <see cref="Value"/>
/// (one volatile load) or a field of its own that a subscriber writes at the safe point (one load).
/// </summary>
public sealed class LiveSwitch
{
    private readonly Func<string, int?> _parseLive;
    private readonly Func<int, string> _format;
    private readonly object _gate = new();
    private readonly List<(WeakReference? Target, Action<object?, int> Apply)> _subscribers = [];
    private volatile int _value;
    private int _pending;
    private int _hasPending;
    private long _pendingWindow;
    private long _pendingSince;

    internal LiveSwitch(string name, LiveOwner owner, string allowed, int initial, Func<string, int?> parseLive,
        Func<int, string> format)
    {
        Name = name;
        Owner = owner;
        Allowed = allowed;
        Initial = initial;
        _value = initial;
        _parseLive = parseLive;
        _format = format;
    }

    public string Name { get; }

    public LiveOwner Owner { get; }

    /// <summary>The values a schedule or a <c>set</c> command may give, for messages.</summary>
    public string Allowed { get; }

    /// <summary>The value at start (the environment's).</summary>
    public int Initial { get; }

    /// <summary>The committed value: one volatile load.</summary>
    public int Value => _value;

    public string Text => _format(_value);

    public string Format(int value) => _format(value);

    /// <summary>The value <paramref name="text"/> names, or null when it is not one of <see cref="Allowed"/>.</summary>
    public int? Parse(string text) => _parseLive(text.Trim());

    internal bool HasPending => Volatile.Read(ref _hasPending) != 0;

    /// <summary>
    /// Runs <paramref name="apply"/> with the new value on the owner's thread at every commit, while
    /// <paramref name="target"/> lives (held weakly: render hosts come and go in tests).
    /// </summary>
    public void Subscribe<T>(T target, Action<T, int> apply) where T : class
    {
        ArgumentNullException.ThrowIfNull(target);
        ArgumentNullException.ThrowIfNull(apply);
        lock (_gate)
        {
            _subscribers.RemoveAll(entry => entry.Target is { IsAlive: false });
            _subscribers.Add((new WeakReference(target), (held, value) => apply((T)held!, value)));
        }
    }

    /// <summary>Runs <paramref name="apply"/> with the new value on the owner's thread at every commit.</summary>
    public void Subscribe(Action<int> apply)
    {
        ArgumentNullException.ThrowIfNull(apply);
        lock (_gate)
        {
            _subscribers.Add((null, (_, value) => apply(value)));
        }
    }

    /// <summary>Asks the owner to take <paramref name="value"/> at its next safe point (for window <paramref name="window"/>).</summary>
    internal void Request(int value, long window, long now)
    {
        lock (_gate)
        {
            _pending = value;
            _pendingWindow = window;
            _pendingSince = now;
            Volatile.Write(ref _hasPending, 1);
        }
    }

    /// <summary>The owner's safe point: commits a requested value and runs the subscribers on this thread.</summary>
    internal bool TryCommit(out int previous, out int value, out long window, out long requestedAt)
    {
        previous = value = 0;
        window = requestedAt = 0;
        if (Volatile.Read(ref _hasPending) == 0)
        {
            return false;
        }

        (WeakReference? Target, Action<object?, int> Apply)[] subscribers;
        lock (_gate)
        {
            if (_hasPending == 0)
            {
                return false;
            }

            _hasPending = 0;
            previous = _value;
            value = _pending;
            window = _pendingWindow;
            requestedAt = _pendingSince;
            _value = value;
            subscribers = [.. _subscribers];
        }

        // The same value again (B then B in A B B A) resets nothing: only a change can leave state behind.
        if (previous != value)
        {
            Notify(subscribers, value);
        }

        return true;
    }

    /// <summary>Sets the value at once on the calling thread, which must be the owner's (tests, and Immediate switches).</summary>
    public void SetNow(int value)
    {
        (WeakReference? Target, Action<object?, int> Apply)[] subscribers;
        int previous;
        lock (_gate)
        {
            _hasPending = 0;
            previous = _value;
            _value = value;
            subscribers = [.. _subscribers];
        }

        if (previous != value)
        {
            Notify(subscribers, value);
        }
    }

    private static void Notify((WeakReference? Target, Action<object?, int> Apply)[] subscribers, int value)
    {
        foreach (var (target, apply) in subscribers)
        {
            if (target is null)
            {
                apply(null, value);
            }
            else if (target.Target is { } held)
            {
                apply(held, value);
            }
        }
    }
}

/// <summary>
/// Every live switch (<see cref="LiveSwitch"/>), so a schedule can be checked at start in a process that never loads
/// the code that reads the switch. Switches that change shader translation or a disk cache key are never live
/// (<see cref="NeverLive"/>).
/// </summary>
public static class LiveSwitches
{
    private static readonly List<LiveSwitch> _all = [];

    // SHARPEMU_METAL_V2_ENCODER_BARRIER: 0 = none, fence (default, 1), event (MetalRenderHost.EncoderOrderingMode order).
    public static readonly LiveSwitch EncoderBarrier = Add(new LiveSwitch("SHARPEMU_METAL_V2_ENCODER_BARRIER", LiveOwner.Worker,
        "0|1|fence|event",
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_ENCODER_BARRIER") switch
        {
            "0" => 0,
            "event" => 2,
            _ => 1,
        },
        static text => text.ToLowerInvariant() switch
        {
            "0" or "none" => 0,
            "1" or "fence" => 1,
            "event" => 2,
            _ => null,
        },
        static value => value switch { 0 => "0", 2 => "event", _ => "fence" }));

    // An indexed indirect draw whose record is final is issued with its counts (RenderRecorder.TakeFinalRecord).
    public static readonly LiveSwitch DirectFinalRecords = Add(Flag("SHARPEMU_DIRECT_FINAL_RECORDS"));

    // A draw under the previous draw's register snapshot repeats its bound state (DrawRepeat.RepeatMode order).
    public static readonly LiveSwitch DrawRepeat = Add(new LiveSwitch("SHARPEMU_DRAW_REPEAT", LiveOwner.Worker, "0|1|verify|census",
        ParseDrawRepeatEnvironment(Environment.GetEnvironmentVariable("SHARPEMU_DRAW_REPEAT")),
        static text => text.ToLowerInvariant() switch
        {
            "0" or "off" => 0,
            "1" or "on" => 1,
            "verify" => 2,
            "census" => 3,
            _ => null,
        },
        static value => value switch { 1 => "1", 2 => "verify", 3 => "census", _ => "0" }));

    // A guest flush behind own-pixel image stores leaves the render pass open (RenderRecorder.HeldReleases). Read when a
    // pass gets its first deferred store: a pass that is open at the change keeps what it began with.
    public static readonly LiveSwitch HoldOwnPixelReleases = Add(Flag("SHARPEMU_HOLD_OWN_PIXEL_RELEASES"));

    // An indirect draw ends a pass with deferred image stores only when its record may lie in the bytes they went to
    // (RenderRecorder.FragmentWritesMayCover). Read when a draw's stores are deferred.
    public static readonly LiveSwitch ArgumentsBesideImageStores = Add(Flag("SHARPEMU_ARGUMENTS_BESIDE_IMAGE_STORES"));

    // A guest flush or invalidate orders the shader stores of the open render pass: it ends a pass with deferred fragment
    // stores (unless HoldOwnPixelReleases holds it) and records a barrier for vertex stores. Read at each flush.
    public static readonly LiveSwitch FlushOrdersStores = Add(Flag("SHARPEMU_FLUSH_ORDERS_STORES"));

    // The command thread submits no resolution for a draw it expects to repeat (AgcExports.DeferWholeDraw).
    public static readonly LiveSwitch DrawRepeatWithoutJobs = Add(Flag("SHARPEMU_DRAW_REPEAT_WITHOUT_JOBS"));

    // A draw that differs from the one before it in the user data alone is encoded from that one's template, with the stages
    // whose buffers or table differ bound again (DrawDelta.DeltaMode order).
    public static readonly LiveSwitch DrawDelta = Add(Verified("SHARPEMU_DRAW_DELTA"));

    // Draws whose programs read guest memory through device addresses, and store nothing, are replayed, kept as recipes and
    // drawn as deltas with their ranges bound again (RenderRecorder.PointerReads). Read on the GPU worker at each draw: what a
    // draw sealed under one value is refused under the other.
    public static readonly LiveSwitch DrawReplayPointerReads = Add(Verified("SHARPEMU_DRAW_REPLAY_POINTER_READS"));

    // A draw without an index buffer, wherever its counts are, repeats and is drawn as a delta as an indexed one does (DrawRepeat,
    // DrawDelta). Read on the GPU worker at each draw.
    public static readonly LiveSwitch DrawDeltaNonIndexed = Add(Verified("SHARPEMU_DRAW_DELTA_NON_INDEXED"));

    // Diagnostic: counts what each compute dispatch is against the dispatch replay, in the worker's report line
    // (RenderRecorder.DispatchCensus). It hashes every dispatch's snapshot words, so it is off unless asked for.
    public static readonly LiveSwitch DispatchCensus = Add(Flag("SHARPEMU_DISPATCH_CENSUS", unset: 0));

    // Whether a program resolution made ahead of its draw or dispatch still stands at its take. Both are read on the
    // worker alone, at the take or while a dispatch is consumed: what the resolving thread records does not depend on them.
    public static readonly LiveSwitch TakeOwnedShortcut = Add(Verified("SHARPEMU_TAKE_OWNED_SHORTCUT"));

    public static readonly LiveSwitch PrefetchExactClears = Add(Verified("SHARPEMU_PREFETCH_EXACT_CLEARS"));

    // A non-indexed indirect draw that starts again with its counts read on the CPU keeps the programs resolved for it
    // (RenderExecutor.ProgramCarry).
    public static readonly LiveSwitch CarryAutoDrawPrograms = Add(Verified("SHARPEMU_CARRY_AUTO_DRAW_PROGRAMS"));

    // Such a draw whose counts are final and zero resolves no programs (RenderExecutor.EmptyDraws). Read by the GPU worker
    // and by the resolving threads: either may still see the old value for a draw the other one treats by the new one.
    public static readonly LiveSwitch SkipEmptyDraws = Add(Verified("SHARPEMU_SKIP_EMPTY_DRAWS"));

    // A dispatch whose kept program holds or only needs new user data is answered without the pipeline cache's shared
    // lock (ShaderPipelineCache.TryGetComputeProgramUnshared). Read by the GPU worker and by the resolving threads; both
    // ways stand beside each other, so either may see the old value for a job.
    public static readonly LiveSwitch ResolveUnsharedCompute = Add(Flag("SHARPEMU_RESOLVE_UNSHARED_COMPUTE"));

    // A draw the resolve memo has not seen takes the programs of an earlier draw with its registers and materializes them for
    // its own user data (ShaderPipelineCache.ResolveShapes). Read by the GPU worker and by the resolving threads at each draw;
    // what is kept stays valid either way.
    public static readonly LiveSwitch ResolveShapes = Add(Verified("SHARPEMU_RESOLVE_SHAPES"));

    // A draw answered from the resolve memo or from its registers' shape records no read proof
    // that nothing will take (ShaderPipelineCache.TryTakeResolveShape, ResourceMaterializer.RecordsRebuild). Read by the GPU
    // worker and by the resolving threads at each draw; what is kept stays valid either way.
    public static readonly LiveSwitch ResolveLeanTakes = Add(Verified("SHARPEMU_RESOLVE_LEAN_TAKES"));

    // A read-only binding answered from an earlier one does not ask again whether an image owns its pages while no image was
    // added (MetalRenderHost.ReadBindingMemoRanges.cs).
    public static readonly LiveSwitch ReadBindingOwnerStamp = Add(Flag("SHARPEMU_METAL_V2_READ_BINDING_OWNER_STAMP"));

    // A draw that tests or writes depth and stencil another way than the draw before it, in the same pass and with the same
    // targets, keeps their images and views (RenderRecorder.TargetReuse.cs).
    public static readonly LiveSwitch KeepTargetsAcrossDepthState = Add(Verified("SHARPEMU_KEEP_TARGETS_ACROSS_DEPTH_STATE"));

    // The draw behind one whose fragment stores wait for the end of the pass keeps its targets, when the stores cannot reach
    // their bytes (RenderRecorder.TargetReuse.cs).
    public static readonly LiveSwitch KeepTargetsBehindStores = Add(Verified("SHARPEMU_KEEP_TARGETS_BEHIND_STORES"));

    // The pipeline of a draw is answered from the registers and handles its lookup reads, compared as words, before the full
    // description is built and hashed (PipelineMemo).
    public static readonly LiveSwitch PipelineMemo = Add(Verified("SHARPEMU_PIPELINE_MEMO"));

    // What the GPU worker resolved against the guest's mapping is not resolved again while that mapping stands: the alias of
    // a read-only binding answered from an earlier one, and that a range is mapped whole (MetalRenderHost.MappingStamp.cs).
    public static readonly LiveSwitch MappingStamp = Add(Verified("SHARPEMU_METAL_V2_MAPPING_STAMP"));

    // A draw that differs from the draw job before it in the user data alone takes that job's programs and resolves only what
    // the words reach (ResolveDelta). Read by the command thread when it submits the job and by the resolving threads.
    public static readonly LiveSwitch ResolveDelta = Add(Verified("SHARPEMU_RESOLVE_DELTA"));

    // A draw whose take refused its job's programs is resolved on the worker from those programs instead of as any other
    // (ParallelProgramPrefetch.TakeRepair). Read by the worker alone, at the refusal.
    public static readonly LiveSwitch TakeRepair = Add(Verified("SHARPEMU_TAKE_REPAIR"));

    // A non-indexed indirect draw is the delta of the one before it although each reads its counts from its own record, and
    // a draw whose job found that it draws nothing leaves its base to the draw after it
    // (ParallelProgramPrefetch.ResolveDelta.cs). Read by the command thread when it submits a draw's job and by the resolving
    // threads at the job of a draw that draws nothing: after a change to 0 such a job ends the chain although the draw after
    // it was marked, and that draw is resolved in full; the marks made under 0 hold under 1 as they are.
    public static readonly LiveSwitch ResolveDeltaRecords = Add(Flag("SHARPEMU_RESOLVE_DELTA_RECORDS"));

    // Memory the title has given back is cut out of the guest windows that stay wired (MetalGuestMemory.DeadPieces.cs). Read as a
    // command buffer begins; the windows follow within seconds, a few at a time.
    public static readonly LiveSwitch DeadPieces = Add(Verified("SHARPEMU_METAL_V2_DEAD_PIECES"));

    // The device-address table has a fine index and is kept from one submission to the next
    // (MetalDeviceAddressTableVersions). Read once per command buffer, as its table is settled.
    public static readonly LiveSwitch DeviceAddressFineIndex = Add(Verified("SHARPEMU_METAL_V2_DA_FINE_INDEX"));

    // Guest memory that programs reading through pointers were seen to reach stays resident only while a range evaluated for one
    // of them names it (MetalDeviceAddressReach.Retire), not for the life of the title.
    public static readonly LiveSwitch DeviceAddressRecentReach = Add(Verified("SHARPEMU_METAL_V2_DA_REACH_RECENT"));

    // Under memory pressure a full collection runs in the background earlier than the runtime's own (ManagedHeapRelief.WantsSweep).
    public static readonly LiveSwitch HeapSweep = Add(Flag("SHARPEMU_HEAP_SWEEP"));

    // Under memory pressure the managed heap is compacted while a frame stands still for long, once it is well above what is
    // live (ManagedHeapRelief.LongStall). Read at each look at the pressure.
    public static readonly LiveSwitch HeapReliefStalls = Add(Flag("SHARPEMU_HEAP_RELIEF_STALLS"));

    // A materialization no cache keeps takes its specialization from an earlier one of the same descriptor words
    // (ResourceMaterializer.MaterializeUnkept). This switch and the next two are read by the resolving threads too; each
    // materialization reads its own value and leaves nothing that depends on it.
    public static readonly LiveSwitch SpecializationMemoUnkept = Add(Verified("SHARPEMU_SPECIALIZATION_MEMO_UNKEPT"));

    // A materialization records what it read (ResourceMaterializer.ReadProofs) only for a plan whose snapshots are asked
    // whether they are still current.
    public static readonly LiveSwitch ReadProofOnDemand = Add(Flag("SHARPEMU_RESOURCE_READ_PROOF_ON_DEMAND"));

    // The objects a materialization is done with when it returns are used again by the next one of its thread.
    public static readonly LiveSwitch MaterializationScratch = Add(Flag("SHARPEMU_MATERIALIZATION_SCRATCH"));

    // The command thread uses the wrappers, jobs and register snapshots of work that has run again (StreamObjects).
    public static readonly LiveSwitch StreamObjectReuse = Add(Verified("SHARPEMU_STREAM_OBJECT_REUSE"));

    // A program that reads the bindless heap evaluates its heap V#s with its other descriptors and takes the fast path
    // (ResourceMaterializer.CanMaterializeFast). Read by the resolving threads at each materialization; a snapshot made
    // either way stays valid.
    public static readonly LiveSwitch FastHeapPrograms = Add(Flag("SHARPEMU_RESOURCE_FAST_HEAP_PROGRAMS"));

    // A resolving thread reads the descriptor runs of a level in one call (MetalRenderHost.LevelReads.cs, TryRuns). Read
    // there at each level: what a resolution notes about its reads is the same either way.
    public static readonly LiveSwitch ResolveRunReads = Add(Flag("SHARPEMU_METAL_V2_RESOLVE_RUN_READS"));

    // The binding packet pool holds what a full command queue has in flight, not 512 (MetalRenderHost.BindingPackets.cs).
    public static readonly LiveSwitch DeepPacketPool = Add(Flag("SHARPEMU_METAL_V2_PACKET_POOL_DEEP"));

    // A called command buffer waits for the queued work that may have stored into it, not for all that is queued
    // (MetalRenderHost.CommandThread.cs, TryReadCalledCommands). Read by the command thread. Off unless asked for: what it
    // saves is not measured yet (call_reads on the PERF line tells it with the switch off).
    public static readonly LiveSwitch CallReadPosition = Add(Verified("SHARPEMU_METAL_V2_CALL_READ_POSITION", unset: 0));

    // Which calls the stream reads behind the work before them (GpuCommandInterpreter.CallReads.cs). Read by the command thread.
    public static readonly LiveSwitch CallReadBehind = Add(new LiveSwitch("SHARPEMU_CALL_READ_BEHIND", LiveOwner.Worker, "any|parser|verify|all",
        ParseCallReadBehindEnvironment(Environment.GetEnvironmentVariable("SHARPEMU_CALL_READ_BEHIND")), ParseCallReadBehind,
        static value => value switch { 0 => "any", 1 => "parser", 2 => "verify", _ => "all" }));

    // A program resolved ahead is taken when the GPU writes recorded since touch only parts of a page (or line) it did not
    // read (MetalRenderHost.TakeReads.cs). What was read is noted whatever the switch says.
    public static readonly LiveSwitch TakeExactReads = Add(Verified("SHARPEMU_TAKE_EXACT_READS"));

    // A program that binds a whole arena as writable is not waited for where the running submission's commands are, once it was
    // seen to leave them alone (MetalCommandBlocks). Read by the command thread as it enters a buffer and by the worker.
    public static readonly LiveSwitch CommandsApart = Add(Verified("SHARPEMU_METAL_V2_COMMANDS_APART"));

    // The same for the constants a program's resources are resolved from, elsewhere in the arena (MetalRenderHost.ConstantBlocks.cs):
    // 0 off, 1 those of draws, 2 those of dispatches too, 3 wait for all of them and compare. Read by the worker.
    public static readonly LiveSwitch ConstantsApart = Add(Count("SHARPEMU_METAL_V2_CONSTANTS_APART", unset: 1, most: 3));

    // A storage buffer a program only stores into at constant offsets is recorded as written there, not whole
    // (MetalRenderHost.FixedStores.cs). Read by the worker as it binds the buffer.
    public static readonly LiveSwitch FixedStoreRecords = Add(Flag("SHARPEMU_METAL_V2_FIXED_STORE_RECORDS"));

    // Reports which programs were resolved again after a refused take, and what refused it (MetalRenderHost.TakeReads.cs).
    public static readonly LiveSwitch TakeRefusals = Add(Flag("SHARPEMU_METAL_V2_TAKE_REFUSALS", unset: 0));

    // The open command buffer is committed once the GPU has run dry (MetalRenderHost.CommitIfGpuDry).
    public static readonly LiveSwitch CommitWhenGpuDry = Add(Flag("SHARPEMU_METAL_V2_COMMIT_WHEN_GPU_DRY"));

    // What the open command buffer must hold for that: draws and dispatches, and microseconds of recording
    // (MetalRenderHost.GpuDryVerdictFor).
    public static readonly LiveSwitch GpuDryMinCommands = Add(Bar("SHARPEMU_METAL_V2_GPU_DRY_MIN_COMMANDS", unset: 64));
    public static readonly LiveSwitch GpuDryMinMicroseconds = Add(Bar("SHARPEMU_METAL_V2_GPU_DRY_MIN_US", unset: 500));

    // A buffer the guest has flushed goes to a GPU that has run dry without waiting out the coalescing time limit
    // (MetalRenderHost.WantedCommitGoesToDryGpu): 0 off, 1 with a draw or dispatch in it, 2 always.
    public static readonly LiveSwitch CommitWantedWhenGpuDry = Add(Count("SHARPEMU_METAL_V2_COMMIT_WANTED_WHEN_GPU_DRY", unset: 1, most: 2));

    // While a present is queued on the GPU each guest submission with labels gets a command buffer of its own, so its
    // labels land with it and not with the submissions gathered after it (MetalRenderHost.AfterPresent.cs).
    public static readonly LiveSwitch SubmissionBuffersAfterPresent = Add(Flag("SHARPEMU_METAL_V2_SUBMISSION_BUFFERS_AFTER_PRESENT"));

    // A write fence after every guest submission that wrote memory, or only where a read has waited before
    // (MetalRenderHost.WriteFences.cs).
    public static readonly LiveSwitch EagerWriteFences = Add(Flag("SHARPEMU_METAL_V2_EAGER_WRITE_FENCES"));

    // A draw counts into the LOD counter its texture names now, not when its cached descriptors were built
    // (MetalRenderHost.LodStatistics.cs).
    public static readonly LiveSwitch LodCurrentIds = Add(Flag("SHARPEMU_METAL_V2_LOD_CURRENT_IDS"));

    // Occlusion counts are added up from the guest's first use of a counter on (MetalRenderHost.Occlusion.cs).
    public static readonly LiveSwitch OcclusionSumsOnUse = Add(Flag("SHARPEMU_METAL_V2_OCCLUSION_SUMS_ON_USE"));

    // How many images over the same bytes a memoised texture binding may stand beside before it is looked up in full each time
    // (MetalImageCache.TryStampTextureLocked).
    public static readonly LiveSwitch MemoMaxAliases = Add(Count("SHARPEMU_METAL_V2_MEMO_MAX_ALIASES", unset: 1024, most: 65536));

    // A sampled binding whose T# names no memory takes the one-texel image of its shape from a table
    // (MetalRenderHost.NullTextures.cs).
    public static readonly LiveSwitch NullTextures = Add(Verified("SHARPEMU_METAL_V2_NULL_TEXTURES"));

    // A sampled binding with DCC metadata is memoised like any other, its metadata scanned at each use
    // (MetalImageCache.ScanMemoisedDcc); off looks it up in full each time.
    public static readonly LiveSwitch DccTextureMemo = Add(Flag("SHARPEMU_METAL_V2_DCC_TEXTURE_MEMO"));

    // A DCC clear to ones reaches a surface of an integer format too (MetalImageCache.DccFixedClears.cs); off leaves such a
    // surface as its memory was.
    public static readonly LiveSwitch DccIntegerClears = Add(Flag("SHARPEMU_METAL_V2_DCC_INTEGER_CLEARS"));

    // Who makes the worker's encoder calls: 0 the worker as it goes, 1 the worker from a ring at each commit, 2 a thread of
    // their own from the ring (MetalEncodeRing). Taken where the next command buffer opens.
    public static readonly LiveSwitch EncodeThread = Add(Count("SHARPEMU_METAL_V2_ENCODE_THREAD", unset: 2, most: 2));

    // How many threads help the worker compare a large texture heap with what it last saw of it (MetalRenderHost.HeapCompare.cs);
    // 0: none.
    public static readonly LiveSwitch HeapCompareThreads = Add(Count("SHARPEMU_METAL_V2_HEAP_COMPARE_THREADS", unset: 2, most: 4));

    // How many threads build the meshlets of a large index range, the worker included (MeshletChunkBuilder); 1: the worker alone.
    public static readonly LiveSwitch MeshletBuildThreads = Add(Count("SHARPEMU_METAL_MESHLET_BUILD_THREADS", unset: 3, most: 5, least: 1));

    // The heap textures some pass writes are not named to each encoder again while the encoder fence orders them
    // (MetalRenderHost.HeapOrderedByFence).
    public static readonly LiveSwitch HeapFenceOrdered = Add(Flag("SHARPEMU_METAL_V2_HEAP_FENCE_ORDERED"));

    // A GPU-written image publishes only what the loss of part of it needs (MetalImageCache.ReplacedRuns.cs).
    public static readonly LiveSwitch ReplacedRuns = Add(Flag("SHARPEMU_METAL_V2_REPLACED_RUNS"));

    // A guest store into a big array image, or an unmap of some of its layers, costs those layers and not the array
    // (MetalImageCache.Layers.cs).
    public static readonly LiveSwitch LayerTracking = Add(Flag("SHARPEMU_METAL_V2_LAYER_TRACKING"));

    // A write over part of an image laid out differently does not take that image's bytes
    // (MetalImageCache.AliasNoise.cs).
    public static readonly LiveSwitch AliasNoiseRuns = Add(Flag("SHARPEMU_METAL_V2_ALIAS_NOISE_RUNS"));

    // The corners of a full-screen draw whose program fetches them are read before its pass, so that the pass need not
    // load a target the draw overwrites (MetalRenderHost.UpcomingPositions.cs).
    public static readonly LiveSwitch FetchedPositions = Add(Flag("SHARPEMU_METAL_V2_FETCHED_POSITIONS"));

    // A colour target whose tile mask is zero takes its clear colour (MetalImageCache.CmaskClears.cs).
    public static readonly LiveSwitch CmaskClears = Add(Flag("SHARPEMU_METAL_V2_CMASK_CLEARS"));

    // A compute shader that stores one depth in every texel of a depth texture's colour twin is a clear of the depth
    // texture (MetalImageCache.ImageFills).
    public static readonly LiveSwitch ImageFills = Add(Flag("SHARPEMU_METAL_V2_IMAGE_FILLS"));

    // A run a GPU-written image gave up and reloaded is not its own to settle again (MetalImageCache.ReloadedRuns).
    public static readonly LiveSwitch AliasReloadedRuns = Add(Flag("SHARPEMU_METAL_V2_ALIAS_RELOADED_RUNS"));

    // Built buffer-word variants are drawn and dispatched with, or left aside for the generic pipeline: the same result
    // either way, so what the variants save can be measured within one run (MetalRenderHost.BufferWordVariants).
    public static readonly LiveSwitch BufferWordVariants = Add(Flag("SHARPEMU_METAL_V2_BUFFER_WORD_VARIANTS"));

    // Scheduling of the threads a frame waits on (HostFrameThreads; FrameThreadPolicy order).
    public static readonly LiveSwitch FrameThreadPolicy = Add(new LiveSwitch("SHARPEMU_FRAME_THREAD_POLICY", LiveOwner.Immediate,
        "realtime|timeshare",
        ParseFrameThreadPolicyEnvironment(Environment.GetEnvironmentVariable("SHARPEMU_FRAME_THREAD_POLICY")),
        // A thread that left its QoS class cannot return to it, so qos is a value at start only.
        static text => text.ToLowerInvariant() switch
        {
            "realtime" => 1,
            "timeshare" => 2,
            _ => null,
        },
        static value => value switch { 1 => "realtime", 2 => "timeshare", _ => "qos" }));

    // The background shader precompile's planned units wait while the frame has no room for them (MetalStaticPrecompile).
    public static readonly LiveSwitch PrecompileYield = Add(Flag("SHARPEMU_SHADER_PRECOMPILE_YIELD"));

    // Dispatches with no wait between them share a buffer without an order (DispatchChain.KeepsOverlap).
    public static readonly LiveSwitch OverlapBuffersApart = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_BUFFERS_APART"));

    // A marked dispatch is ordered after the ones before it where they meet or may meet (DispatchChain.KeepsOverlap); off trusts the mark.
    public static readonly LiveSwitch OverlapHazards = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_HAZARDS"));

    // Under OverlapBuffersApart, dispatches of different programs that meet as writer and reader keep their order.
    public static readonly LiveSwitch OverlapProgramOrder = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_PROGRAM_ORDER"));

    // A dispatch with no wait before it runs beside earlier ones of its own program, whatever they share or hide.
    public static readonly LiveSwitch OverlapSameProgram = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_SAME_PROGRAM"));

    // A dispatch is ordered against writes anywhere a pointer with an unproven offset can reach, not only in the 16 MiB
    // the planner gives it (DispatchChain.KeepsOverlap).
    public static readonly LiveSwitch OverlapPointerWindow = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_POINTER_WINDOW"));

    // A read of a place the recorder does not know (the bindless heap's textures, a buffer behind a pointer nothing bounds) is
    // ordered only against writes it can meet, not against every other dispatch (DispatchChain.KeepsOverlap).
    public static readonly LiveSwitch OverlapHeap = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_HEAP"));

    // Under OverlapHeap, the pointers and V#s a dispatch loads from lists in guest memory are followed on the CPU, and what
    // they name is compared like its other reads (DispatchChain.FollowedReads.cs). Verify orders as without it and counts.
    public static readonly LiveSwitch OverlapFollowedReads = Add(Verified("SHARPEMU_DISPATCH_OVERLAP_FOLLOW"));

    // Dispatches whose only use of the global data share is to append to its counters meet there as atomics on a buffer do, and
    // stay beside each other for it (DispatchChain.Collect).
    public static readonly LiveSwitch OverlapAppends = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_APPENDS"));

    // Under OverlapHeap, dispatches that write one and the same set of images and buffers run beside each other, whatever they
    // may read (DispatchChain.OutputsHash).
    public static readonly LiveSwitch OverlapSameOutputs = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_SAME_OUTPUTS", unset: 0));

    // Indirect dispatches that take their counts from one table and write one and the same set of arrays and images are
    // alternatives of one step (one program per material) and run beside each other, whatever they may read
    // (DispatchChain.StepOutputs).
    public static readonly LiveSwitch OverlapIndirectStep = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_INDIRECT_STEP"));

    // Such a step's programs are not ordered for the unproven part of a pointer's reach either (OverlapPointerWindow), where it
    // meets only what the step writes: it is the read of an unknown place they are allowed.
    public static readonly LiveSwitch OverlapStepWindows = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_STEP_WINDOWS"));

    // The programs of such a step may read the images they write, if every one of them reads the same of them: each updates the
    // pixels of its own work items (DispatchChain.ImageCause). Two dispatches of one program are ordered for those reads all the
    // same. Without it every program is.
    public static readonly LiveSwitch OverlapStepInPlace = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_STEP_IN_PLACE"));

    // An indirect dispatch whose counts are in threads is placed by the stream's mark and the checks of every other dispatch, and
    // its counts are converted in the guard pass it may share (MetalRenderHost.EncodeDispatchGuard). Without it each has a
    // conversion pass of its own between two barriers, so none runs beside another.
    public static readonly LiveSwitch OverlapThreadDispatch = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_THREADS"));

    // An indirect dispatch the stream orders shares the guard recorded before it while nothing wrote its counts since
    // (MetalRenderHost.EncodeDispatchGuard).
    public static readonly LiveSwitch DispatchGuardsKept = Add(Flag("SHARPEMU_METAL_V2_DISPATCH_GUARDS_KEPT"));

    // Dispatches that read and write one and the same large buffer span run beside each other (DispatchChain.ArenaBytes).
    public static readonly LiveSwitch OverlapSharedArena = Add(Flag("SHARPEMU_DISPATCH_OVERLAP_SHARED_ARENA", unset: 0));

    // A draw with other buffers or another table than the sealed one replays with them bound again (MetalRenderHost.Replay.cs).
    public static readonly LiveSwitch DrawBufferReplay = Add(Flag("SHARPEMU_METAL_V2_DRAW_BUFFER_REPLAY"));

    // A draw that repeats an earlier one's programs, images and samplers binds what was prepared for that one
    // (DrawRecipes.RecipeMode order). Upstream's switch for its direct draws, which read it at start only.
    public static readonly LiveSwitch DirectDraws = Add(Verified("SHARPEMU_DIRECT_DRAWS"));

    // Whether a mesh draw whose counts the GPU writes may run cached meshlets (MetalRenderHost.IndirectMeshlets.cs).
    public static readonly LiveSwitch IndirectMeshlets = Add(Flag("SHARPEMU_METAL_V2_INDIRECT_MESHLETS"));

    // The launch of a mesh draw or rectangle list whose counts the GPU writes is written inside the draw's render pass, not in a
    // compute encoder ahead of it (MetalRenderHost.LaunchInPass.cs).
    public static readonly LiveSwitch LaunchInPass = Add(Flag("SHARPEMU_METAL_V2_LAUNCH_IN_PASS"));

    // Small instances of a primitive-shader draw share one mesh threadgroup (Gen5MslMeshLaunch.InstancesPerSubgroup). Upstream's
    // switch for its Vulkan mesh draws (MeshInstancePacking), which read it at start only.
    public static readonly LiveSwitch PackMeshInstances = Add(Flag("SHARPEMU_PACK_MESH_INSTANCES"));

    // A dispatch whose record counts the GPU loads is bounded by a proof that takes the reciprocal the translators emit
    // (DeviceRecordCountPlan.RefinedReciprocal).
    public static readonly LiveSwitch DeviceCountRefinedReciprocal = Add(Flag("SHARPEMU_DEVICE_COUNT_REFINED_RECIPROCAL"));

    // A host read of what a command-processor copy still has to write takes the copy's bytes (MetalRenderHost.CopyReads.cs).
    public static readonly LiveSwitch CaptureCopies = Add(Flag("SHARPEMU_METAL_V2_CAPTURE_COPIES"));

    // Whether a dispatch waits for the GPU before the host reads its constants from its own command memory, when all that is
    // pending over them is some program's arena-wide binding (MetalRenderHost.ConstantReads.cs): 0 waits, 1 reads them as they
    // are and has the GPU check them before the dispatch, audit waits and counts how often the wait changed the bytes.
    public static readonly LiveSwitch ConstantReads = Add(new LiveSwitch("SHARPEMU_METAL_V2_CONSTANT_READS", LiveOwner.Worker, "0|1|audit",
        ParseConstantReadsEnvironment(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_CONSTANT_READS")),
        ParseConstantReads, static value => value switch { 0 => "0", 2 => "audit", _ => "1" }));

    // GPU time of every encoder, one line each (MetalRenderHost.PassProfile.cs): on for a few seconds of a long run.
    public static readonly LiveSwitch ProfilePasses = Add(Flag("SHARPEMU_METAL_V2_PROFILE_PASSES", unset: 0));

    // Each new value other than 0 searches guest memory once for people drawn upside down (GuestPoseScan).
    public static readonly LiveSwitch PoseScan = Add(new LiveSwitch("SHARPEMU_POSE_SCAN", LiveOwner.Immediate, "0..99",
        ParsePoseScanEnvironment(Environment.GetEnvironmentVariable("SHARPEMU_POSE_SCAN")),
        static text => ParseCount(text, 99), static value => value.ToString(CultureInfo.InvariantCulture)));

    // Each higher value records what every thread did or waited for over that many frames, once (FrameTrace).
    public static readonly LiveSwitch FrameTraceFrames = Add(new LiveSwitch(FrameTrace.Variable, LiveOwner.Immediate, "0..1000",
        ParseFrameTraceEnvironment(Environment.GetEnvironmentVariable(FrameTrace.Variable)),
        static text => ParseCount(text, 1000), static value => value.ToString(CultureInfo.InvariantCulture)));

    public const string FrameRecordVariable = "SHARPEMU_FRAME_RECORD";

    // Each value other than 0 records that many frames, once (docs/macos/frame-replay.md).
    public static readonly LiveSwitch FrameRecord = Add(new LiveSwitch(FrameRecordVariable, LiveOwner.Immediate, "0..16",
        ParseFrameRecordEnvironment(Environment.GetEnvironmentVariable(FrameRecordVariable)),
        static text => ParseCount(text, 16), static value => value.ToString(CultureInfo.InvariantCulture)));

    // How often the performance overlay redraws its live values (OverlayHost.TargetHz).
    public static readonly LiveSwitch OverlayHz = Add(new LiveSwitch("SHARPEMU_OVERLAY_HZ", LiveOwner.Immediate, "1..60",
        ParseOverlayHzEnvironment(Environment.GetEnvironmentVariable("SHARPEMU_OVERLAY_HZ")),
        ParseOverlayHz, static value => value.ToString(CultureInfo.InvariantCulture)));

    // A thread that waits for another's result spins with pauses instead of yields before it parks; 2: an idle one too (Host.PauseSpin).
    public static readonly LiveSwitch PauseSpin = Add(new LiveSwitch("SHARPEMU_PAUSE_SPIN", LiveOwner.Immediate, "0..2",
        ParseCountEnvironment("SHARPEMU_PAUSE_SPIN", Environment.GetEnvironmentVariable("SHARPEMU_PAUSE_SPIN"), unset: 1, most: 2),
        static text => ParseCount(text, 2), static value => value.ToString(CultureInfo.InvariantCulture)));

    // Guest code is compared with a kept copy where it lies, without the memory's gate (PhysicalVirtualMemory.TryCompare).
    public static readonly LiveSwitch CompareInPlace = Add(new LiveSwitch("SHARPEMU_COMPARE_IN_PLACE", LiveOwner.Immediate, "0|1",
        ParseFlagEnvironment("SHARPEMU_COMPARE_IN_PLACE", Environment.GetEnvironmentVariable("SHARPEMU_COMPARE_IN_PLACE")),
        ParseFlag, static value => value != 0 ? "1" : "0"));

    // The ACM reverb runs beside the guest thread that starts its batch instead of in the job call (AcmReverbBatches).
    public static readonly LiveSwitch AcmReverbThread = Add(new LiveSwitch("SHARPEMU_ACM_REVERB_THREAD", LiveOwner.Immediate, "0|1",
        ParseFlagEnvironment("SHARPEMU_ACM_REVERB_THREAD", Environment.GetEnvironmentVariable("SHARPEMU_ACM_REVERB_THREAD")),
        ParseFlag, static value => value != 0 ? "1" : "0"));

    // A read that ends in the first half of a package block loads and decodes only that half (Ps5PackageSource).
    public static readonly LiveSwitch PackageHalfBlocks = Add(new LiveSwitch("SHARPEMU_PKG_HALF_BLOCKS", LiveOwner.Immediate, "0|1",
        ParseFlagEnvironment("SHARPEMU_PKG_HALF_BLOCKS", Environment.GetEnvironmentVariable("SHARPEMU_PKG_HALF_BLOCKS")),
        ParseFlag, static value => value != 0 ? "1" : "0"));

    // The kernel APR queues take their place in the order of the mapping engine's buffers (AmprExports.SubmissionOrder).
    public static readonly LiveSwitch AprMappingOrder = Add(new LiveSwitch("SHARPEMU_APR_MAPPING_ORDER", LiveOwner.Immediate, "0|1",
        ParseFlagEnvironment("SHARPEMU_APR_MAPPING_ORDER", Environment.GetEnvironmentVariable("SHARPEMU_APR_MAPPING_ORDER")),
        ParseFlag, static value => value != 0 ? "1" : "0"));

    // Over how many reverb jobs the check of a cached filter or history ring against the guest's bytes is spread
    // (AcmSpectrumCache.StillHolds); 1 compares every byte the job uses, each time.
    public static readonly LiveSwitch AcmReverbCheckBlocks = Add(new LiveSwitch("SHARPEMU_ACM_REVERB_CHECK_BLOCKS", LiveOwner.Immediate, "1..32",
        ParseAcmCheckBlocksEnvironment(Environment.GetEnvironmentVariable("SHARPEMU_ACM_REVERB_CHECK_BLOCKS")),
        ParseAcmCheckBlocks, static value => value.ToString(CultureInfo.InvariantCulture)));

    /// <summary>The delay probe's sites (<see cref="DiagDelay"/>), named delay.&lt;site&gt;; values in microseconds.</summary>
    public static readonly LiveSwitch[] Delays = CreateDelays();

    /// <summary>Switches a schedule must never flip, and why.</summary>
    public static readonly IReadOnlyDictionary<string, string> NeverLive = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["SHARPEMU_METAL_V2_BUFFER_WORD_CONSTANTS"] = "it changes the MSL and the shader and pipeline cache keys",
        ["SHARPEMU_METAL_V2_BUFFER_WORD_MESH"] = "it selects pipeline variants by buffer words (a pipeline cache key)",
        ["SHARPEMU_METAL_V2_BUFFER_WORD_COMPUTE"] = "it selects pipeline variants by buffer words (a pipeline cache key)",
    };

    public static IReadOnlyList<LiveSwitch> All => _all;

    /// <summary>The live switch named <paramref name="name"/>, or null.</summary>
    public static LiveSwitch? Find(string name)
    {
        foreach (var candidate in _all)
        {
            if (string.Equals(candidate.Name, name, StringComparison.Ordinal))
            {
                return candidate;
            }
        }

        return null;
    }

    /// <summary>Why <paramref name="name"/> cannot be scheduled: unknown, or not live.</summary>
    public static string Refusal(string name) =>
        NeverLive.TryGetValue(name, out var why)
            ? $"{name} must not change while the game runs: {why}."
            : $"{name} is not a live switch (a switch the code reads once at start, or a misspelling). " +
              $"Live switches: {string.Join(", ", _all.Select(entry => entry.Name))}.";

    public static int ParseDrawRepeatEnvironment(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        "0" or "off" => 0,
        null or "" or "1" or "on" => 1,
        "verify" => 2,
        "census" => 3,
        _ => throw new InvalidOperationException($"SHARPEMU_DRAW_REPEAT={value} is not 0, 1, verify or census."),
    };

    public static int ParseFrameThreadPolicyEnvironment(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        "0" or "qos" => 0,
        null or "" or "1" or "realtime" => 1,
        "timeshare" => 2,
        _ => throw new InvalidOperationException($"SHARPEMU_FRAME_THREAD_POLICY={value} is not qos, realtime or timeshare."),
    };

    /// <summary>The start value of the overlay's redraw rate: 10 when unset, refused when not 1 to 60.</summary>
    internal static int ParseOverlayHzEnvironment(string? value) =>
        string.IsNullOrWhiteSpace(value) ? 10
        : ParseOverlayHz(value.Trim()) ?? throw new InvalidOperationException($"SHARPEMU_OVERLAY_HZ={value} is not 1 to 60.");

    private static int? ParseOverlayHz(string text) =>
        int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out var value) && value is >= 1 and <= 60 ? value : null;

    internal static int ParseAcmCheckBlocksEnvironment(string? value) =>
        string.IsNullOrWhiteSpace(value) ? 1
        : ParseAcmCheckBlocks(value.Trim()) ?? throw new InvalidOperationException($"SHARPEMU_ACM_REVERB_CHECK_BLOCKS={value} is not 1 to 32.");

    private static int? ParseAcmCheckBlocks(string text) =>
        int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out var value) && value is >= 1 and <= 32 ? value : null;

    /// <summary>The start value of a limit in whole numbers: <paramref name="unset"/> when unset or not 1 to 100000.</summary>
    internal static int ParseBarEnvironment(string? value, int unset) => ParseBar(value?.Trim() ?? string.Empty) ?? unset;

    private static int? ParseBar(string text) =>
        int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out var value) && value is >= 1 and <= 100_000 ? value : null;

    private static LiveSwitch Bar(string name, int unset) => new(name, LiveOwner.Worker, "1..100000",
        ParseBarEnvironment(Environment.GetEnvironmentVariable(name), unset),
        ParseBar, static value => value.ToString(CultureInfo.InvariantCulture));

    private static LiveSwitch Count(string name, int unset, int most, int least = 0) => new(name, LiveOwner.Worker, $"{least}..{most}",
        ParseCountEnvironment(name, Environment.GetEnvironmentVariable(name), unset, most, least),
        text => ParseCount(text, most, least), static value => value.ToString(CultureInfo.InvariantCulture));

    /// <summary>The start value of a count from <paramref name="least"/> to <paramref name="most"/>: refused when it is none.</summary>
    internal static int ParseCountEnvironment(string name, string? value, int unset, int most, int least = 0) =>
        string.IsNullOrWhiteSpace(value) ? unset
        : ParseCount(value, most, least) ?? throw new InvalidOperationException($"{name}={value} is not a number from {least} to {most}.");

    /// <summary>The start value of the pose scan is always 0: a scan at launch would find nothing, so asking for one is refused.</summary>
    internal static int ParsePoseScanEnvironment(string? value) =>
        string.IsNullOrWhiteSpace(value) || value.Trim() == "0" ? 0
        : throw new InvalidOperationException(
            $"SHARPEMU_POSE_SCAN={value} does nothing at start: give it while the game runs, through SHARPEMU_LIVE_CONTROL.");

    /// <summary>The start value of the frame trace is always 0: at launch it would record the loading screen, so asking for it is refused.</summary>
    internal static int ParseFrameTraceEnvironment(string? value) =>
        string.IsNullOrWhiteSpace(value) || value.Trim() == "0" ? 0
        : throw new InvalidOperationException(
            $"{FrameTrace.Variable}={value} does nothing at start: give it while the game runs, through SHARPEMU_LIVE_CONTROL.");

    /// <summary>The same for the frame recorder.</summary>
    internal static int ParseFrameRecordEnvironment(string? value) =>
        string.IsNullOrWhiteSpace(value) || value.Trim() == "0" ? 0
        : throw new InvalidOperationException(
            $"{FrameRecordVariable}={value} does nothing at start: give it while the game runs, through SHARPEMU_LIVE_CONTROL.");

    private static int? ParseCount(string text, int most, int least = 0) =>
        int.TryParse(text.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out var value) && value >= least && value <= most ? value : null;

    /// <summary>The start value of a switch that is on unless turned off, or off unless turned on: refused when neither.</summary>
    internal static int ParseFlagEnvironment(string name, string? value, int unset = 1) =>
        string.IsNullOrWhiteSpace(value) ? unset
        : ParseFlag(value.Trim()) ?? throw new InvalidOperationException($"{name}={value} is not 0 or 1.");

    private static int? ParseFlag(string text) => text.ToLowerInvariant() switch
    {
        "0" or "off" => 0,
        "1" or "on" => 1,
        _ => null,
    };

    private static LiveSwitch Flag(string name, int unset = 1) => new(name, LiveOwner.Worker, "0|1",
        ParseFlagEnvironment(name, Environment.GetEnvironmentVariable(name), unset),
        ParseFlag,
        static value => value != 0 ? "1" : "0");

    /// <summary>
    /// The start value of a switch that is on, off or checks itself: on when unset, or verify under SHARPEMU_PERF_VERIFY=1;
    /// refused when none of them.
    /// </summary>
    internal static int ParseConstantReadsEnvironment(string? value) =>
        string.IsNullOrWhiteSpace(value) ? 1
        : ParseConstantReads(value.Trim()) ?? throw new InvalidOperationException($"SHARPEMU_METAL_V2_CONSTANT_READS={value} is not 0, 1 or audit.");

    internal static int? ParseConstantReads(string text) => text.ToLowerInvariant() switch
    {
        "0" => 0,
        "1" => 1,
        "audit" => 2,
        _ => null,
    };

    /// <summary>The start value of SHARPEMU_CALL_READ_BEHIND: any when unset; refused when it is none of them.</summary>
    internal static int ParseCallReadBehindEnvironment(string? value) =>
        string.IsNullOrWhiteSpace(value) ? 0
        : ParseCallReadBehind(value.Trim()) ?? throw new InvalidOperationException($"SHARPEMU_CALL_READ_BEHIND={value} is not any, parser, verify or all.");

    private static int? ParseCallReadBehind(string text) => text.ToLowerInvariant() switch
    {
        "any" => 0,
        "parser" => 1,
        "verify" => 2,
        "all" => 3,
        _ => null,
    };

    internal static int ParseVerifiedEnvironment(string name, string? value, bool verifiesByDefault, int unset = 1) =>
        string.IsNullOrWhiteSpace(value) ? (verifiesByDefault ? 2 : unset)
        : ParseVerified(value.Trim()) ?? throw new InvalidOperationException($"{name}={value} is not 0, 1 or verify.");

    private static int? ParseVerified(string text) => text.ToLowerInvariant() is "verify" ? 2 : ParseFlag(text);

    private static LiveSwitch Verified(string name, int unset = 1) => new(name, LiveOwner.Worker, "0|1|verify",
        ParseVerifiedEnvironment(name, Environment.GetEnvironmentVariable(name), Environment.GetEnvironmentVariable("SHARPEMU_PERF_VERIFY") == "1", unset),
        ParseVerified,
        static value => value switch { 0 => "0", 2 => "verify", _ => "1" });

    private static LiveSwitch Add(LiveSwitch entry)
    {
        _all.Add(entry);
        return entry;
    }

    private static LiveSwitch[] CreateDelays()
    {
        var delays = new LiveSwitch[(int)DelaySite.Count];
        for (var site = 0; site < delays.Length; site++)
        {
            delays[site] = Add(new LiveSwitch("delay." + DiagDelay.SiteName((DelaySite)site), LiveOwner.Immediate,
                "microseconds, 0 to 100000 (fractions allowed)",
                DiagDelay.InitialNanoseconds((DelaySite)site),
                static text => DiagDelay.TryParseMicroseconds(text, out var nanoseconds) ? nanoseconds : null,
                static value => DiagDelay.FormatMicroseconds(value)));
        }

        return delays;
    }
}
