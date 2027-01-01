// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.DsTrace;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The Metal v2 render host: one object behind the three shared contracts the
/// engine drives it with — <see cref="IRenderHost"/> (RenderExecutor),
/// <see cref="IShaderPipelineHost"/> (ShaderPipelineCache) and, in
/// MetalCommandStream.cs, <c>ICommandStreamHost</c> (CommandStreamQueue). The
/// command translation layer requires one object for all three, which is why this
/// type spans those files, exactly as the Vulkan <c>Presenter</c> does.
///
/// Everything records on the GPU worker thread straight into the current
/// MTLCommandBuffer. Metal binds resources per encoder while the shared executor
/// records them before the render pass opens, so the host buffers the pending draw
/// state in fixed fields and applies it to the encoder at draw time. No hot path
/// allocates.
/// </summary>
internal sealed partial class MetalRenderHost :
    IRenderHost, IShaderPipelineHost, IMetalImageCacheOwner, IMetalSubmissionContext, IImageFormatSupport, IDisposable
{
    private const uint MaxFramebufferDimension = 16384;

    private readonly MetalGraphicsBindingMemo _graphicsBindings = new();
    private readonly long[] _graphicsBindingAttempts = new long[3];
    private readonly long[] _graphicsBindingSkipped = new long[3];
    private bool _graphicsBindingReuseEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_GRAPHICS_BINDING_REUSE") != "0";

    internal bool GraphicsBindingReuseEnabled
    {
        get => _graphicsBindingReuseEnabled;
        set
        {
            if (_graphicsBindingReuseEnabled == value) return;
            _graphicsBindingReuseEnabled = value;
            _graphicsBindings.Reset();
        }
    }

    internal long GraphicsBindingAttempts => _graphicsBindingAttempts.Sum();
    internal long GraphicsBindingSkipped => _graphicsBindingSkipped.Sum();

    internal (long Attempted, long Skipped) GraphicsBindingCounters(MetalGraphicsBindingStage stage) =>
        (_graphicsBindingAttempts[(int)stage], _graphicsBindingSkipped[(int)stage]);

    private string FormatGraphicsBindingCounters() =>
        $"graphics_bind=[cumulative=1 enabled={GraphicsBindingReuseEnabled} attempted={GraphicsBindingAttempts} skipped={GraphicsBindingSkipped} " +
        $"vertex={_graphicsBindingAttempts[0]}/{_graphicsBindingSkipped[0]} mesh={_graphicsBindingAttempts[1]}/{_graphicsBindingSkipped[1]} " +
        $"fragment={_graphicsBindingAttempts[2]}/{_graphicsBindingSkipped[2]}]";

    private static readonly nint SelSignaledValue = MetalNative.Selector("signaledValue");
    private static readonly nint SelNewSharedEvent = MetalNative.Selector("newSharedEvent");
    private const nint DispatchTypeConcurrent = 1;
    private static readonly nint SelSetLabel = MetalNative.Selector("setLabel:");
    private static readonly nint SelRelease = MetalNative.Selector("release");
    private static readonly nint SelRetain = MetalNative.Selector("retain");

    private readonly nint _device;
    private readonly MetalQueue _queue;
    private readonly nint _sharedEvent;
    private readonly ICpuMemory _memory;
    private readonly IGuestBackedSpace _backing;
    private readonly MetalGuestMemory _guestMemory;
    private readonly MetalImageCache _imageCache;
    private readonly MetalSingleCopy? _singleCopy;
    private readonly IMetalImageTransfer _transfer;
    private readonly MetalGpuWorkerRelay _relay;
    private readonly MetalCompletionQueue _completions;
    // SHARPEMU_FRAME_OVERLAP_PROBE=1 only (unguarded measurement probe).
    private readonly SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe? _overlapProbe;

    private MetalCommandBuffer _commandBuffer;
    private MetalCommandBuffer _previousCommandBuffer;
    private ulong _previousSerial;
    // Published before commit: an upper bound on any value the completion event
    // can reach. A recorded but unsubmitted command buffer cannot advance it.
    private ulong _submittedSerial;
    private long _failedSubmissions;
    private double _gpuBusySeconds;
    private long _gpuBusySamples;
    private ulong _submissionSerial;
    private ulong _nextSerial;
    private long _recordedCommands;
    // The guest byte ranges recorded work may still be writing, with the submission
    // serial that finishes each. A CPU read waits only when it overlaps one whose
    // serial has not completed, and then only for that serial.
    private readonly MetalGpuWriteRanges _gpuWrites;

    // SHARPEMU_METAL_V2_GUARD_WRITES=1 only: checks that every declared GPU-side write
    // leaves the bytes either side of its range alone.
    private readonly MetalGuestWriteGuard? _guard;

    // SHARPEMU_TRAP_SLOT only: watches the trapped blocks across each submission, for a
    // GPU store that lands where no declared range said it would.
    private readonly MetalSlotTrap? _slotTrap;
    // Without ranges every write is "somewhere in guest memory", which is what the
    // first version of this host did; kept for A/B measurement.
    private static readonly bool ConservativeReads =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_CONSERVATIVE_READS") == "1";

    // Waits in -[MTLCommandBuffer waitUntilCompleted] instead of on the shared event
    // the submission signals. Measured slower on this host: the driver still took
    // 100 ms and more to schedule the submission, and the fps halved, so the host
    // waits on the event and this is kept only for comparison.
    private static readonly bool WaitOnCommandBuffer =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_WAIT_ON_COMMAND_BUFFER") == "1";
    private long _drawCount;
    private long _drawTicks;
    private long _pipelineCreations;
    // How long the driver spent turning functions into GPU binaries, on this thread.
    private long _pipelineTicks;

    // How long the MSL front end spent turning sources into libraries.
    private long _libraryTicks;

    // How long the GPU worker waited for libraries still compiling on the module pool.
    private long _libraryWaitTicks;
    // The split of _libraryWaitTicks: waits on a compile the prewarm had in the driver, and
    // misses that compiled while prewarm compiles were in it; how many waits, and how many
    // modules the worker compiled itself instead of waiting for the pool.
    private long _libraryWaitPrewarmTicks;
    private long _libraryWaitContendedTicks;
    private long _libraryWaits;
    private long _libraryInlineCompiles;
    private long _shaderCompilations;
    private long _flushes;
    private long _gpuWaits;
    private long _partialWaits;
    private long _gpuWaitTicks;
    private long _idleTicks;
    private long _statsTimestamp;
    private bool _disposed;

    public MetalRenderHost(
        nint device,
        MetalQueue queue,
        ICpuMemory memory,
        IGuestBackedSpace backing,
        PageGuard pages,
        MetalGpuWorkerRelay relay)
    {
        _device = device;
        _queue = queue;
        _memory = memory;
        _commandBlocks = CreateCommandBlocks();
        _constantBlocks = CreateConstantBlocks();
        _gpuWrites = new MetalGpuWriteRanges { CommandBlocks = _commandBlocks, ConstantBlocks = _constantBlocks };
        SharpEmu.HLE.GuestPeek.Start(memory);
        _labelBaselineReader = memory.TryRead;
        _backing = backing;
        _relay = relay;
        InitializeLive();
        PerVertexPixelInputsSupported = SupportsApple10Features(device);
        DepthBoundsTestSupported = SupportsApple10Features(device);
        PixelSubgroupArithmetic = PixelSubgroupArithmeticRequested && GraphicsSubgroupOperationsEnabled &&
            SupportsSimdgroupReductions(device);
        GuestPixelFormats.NarrowSrgbFormats = SupportsNarrowSrgb(device);
        _sharedEvent = MetalNative.Send(device, SelNewSharedEvent);
        if (_sharedEvent == 0)
        {
            throw GpuFatal.Fatal("Metal v2 needs an MTLSharedEvent for submission completion.");
        }

        _guard = MetalGuestWriteGuard.Enabled ? new MetalGuestWriteGuard(memory) : null;
        _slotTrap = MetalSlotTrap.Enabled ? new MetalSlotTrap(memory) : null;
        _guestMemory = new MetalGuestMemory(device, backing, memory) { Trap = _slotTrap };
        if (_slotTrap is not null)
        {
            _slotTrap.Memory = _guestMemory;
        }
        _guestMemory.AttachToQueue(queue);
        _transfer = new MetalImageTransfer(device);
        _imageCache = new MetalImageCache(this, _transfer, _guestMemory, pages, backing);
        if (MetalSingleCopy.Enabled && MetalSingleCopy.CanServe(_guestMemory, backing))
        {
            _singleCopy = new MetalSingleCopy(device, _guestMemory, backing, pages, () => CompletedSerial);
            _imageCache.SingleCopy = _singleCopy;
        }
        // SHARPEMU_DIAG_FRAME_OVERLAP=1: single-copy holds the one read-watch bit, so the diagnostic then arms writes only.
        SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Attach(pages, readWatchesShared: _singleCopy is not null);
        if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
        {
            SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.SetReader((address, destination) => _guestMemory.TryPeek(address, destination));
        }
        if (MetalStagedRangeCache.Enabled)
        {
            _stagedRanges = new MetalStagedRangeCache(
                new MetalStagedRangeBackend(_guestMemory, pages), MetalStagedRangeCache.ConfiguredBudgetBytes);
            _imageCache.StagedRanges = _stagedRanges;
        }
        _completions = new MetalCompletionQueue(_sharedEvent)
        {
            // A failure the handler records while the worker is parked: the worker acts on it now,
            // since a guest waiting on the failed submission's label never submits again.
            FailureRecorded = WakeForFailure,
            WaitStalled = serial => ReportInFlight($"The worker has waited long for the GPU to reach serial {serial}."),
        };
        InitAliasOrder();
        if (GateHoistProbe)
        {
            InitGateHoist(device);
        }
        if (SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled)
        {
            Console.Error.WriteLine("[METAL-V2][OVERLAP-PROBE][WARN] " + SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.WarningLine);
            _overlapProbe = new SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe(
                (serial, action) => _completions.Enqueue(serial, action), () => CompletedSerial);
            SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Active = _overlapProbe;
        }
        RegisterMemoryTelemetry();
    }

    public MetalGuestMemory GuestMemory => _guestMemory;

    public MetalImageCache ImageCache => _imageCache;

    public MetalCompletionQueue Completions => _completions;

    public MetalGpuWorkerRelay Relay => _relay;

    nint IMetalSubmissionContext.Device => _device;

    nint IMetalImageCacheOwner.Device => _device;

    bool IMetalImageCacheOwner.UsesMetal4 => _queue.IsMetal4;

    ulong IMetalImageCacheOwner.CurrentSerial => SubmissionSerial;

    public MetalCommandBuffer CommandBuffer => EnsureCommandBuffer();

    /// <summary>
    /// The serial of the newest committed command buffer. Unlike <see cref="SubmissionSerial"/> it opens none, so a
    /// caller that only counts commits (the leak tests) does not create work, or an autoreleased buffer, by asking.
    /// </summary>
    internal ulong CommittedSerial => Volatile.Read(ref _submittedSerial);

    public ulong SubmissionSerial
    {
        get
        {
            _ = EnsureCommandBuffer();
            return _submissionSerial;
        }
    }

    public ulong CompletedSerial => ReadCompletedSerial(SerialHintEnabled);

    internal ulong ReadCompletedSerial(bool useCompletedSnapshot)
    {
        if (useCompletedSnapshot && _completions is { } completions)
        {
            var submitted = Volatile.Read(ref _submittedSerial);
            var known = completions.CompletedHint;
            // The hint is a lower bound on the event. Once it reaches the upper
            // bound as well, another native read cannot discover more completed
            // work. Pending submissions still query the live event as before.
            if (known >= submitted)
                return known;
        }

        // A failed submission never signals: it counts as done once those before it are.
        var signaled = MetalV2Native.SendValue64(_sharedEvent, SelSignaledValue);
        var completed = _completions is { } queue ? queue.ResolveSignaled(signaled) : signaled;
        _completions?.NoteSignaled(completed);
        return completed;
    }

    public RenderHostLimits Limits { get; } =
        new(MaxFramebufferDimension, MaxFramebufferDimension, MaxFramebufferDimension, MaxFramebufferDimension);

    public IImageFormatSupport FormatSupport => this;

    // The pixel-output side asks the same colour-attachment question as the attachments (upstream's
    // ShaderPipelineCache.ResolveBoundTargets PackedColorTarget.TrySelect), so both agree on slots and export mappings.
    public IImageFormatSupport ColorTargetFormatSupport => this;

    public uint MaxPushDescriptors => 0;

    // Each stage has its own argument buffer, so compute and graphics stages share one per-stage budget
    // (MetalStableImageLimits). The prewarm answers the same (MetalShaderPrewarm.ComputeImageLimits).
    public SharpEmu.ShaderCompiler.Resources.StableImageDescriptorLimits ComputeImageDescriptorLimits =>
        MetalStableImageLimits.Of(_device);

    public SharpEmu.ShaderCompiler.Resources.StableImageDescriptorLimits GraphicsImageDescriptorLimits =>
        MetalStableImageLimits.Of(_device);

    // Metal threadgroups are always 32-wide on Apple silicon; a wave64 compute
    // program is emitted as two wave32 halves by the translator.
    public bool ComputeWave64Supported => false;

    // Pixel shaders run each guest wave32 on one 32-wide fragment SIMD-group, with real
    // ballots, shuffles and quad lanes (see Gen5MslTranslator.HasRealWaveLanes); vertex
    // functions have no documented SIMD-group support and stay single-lane in the
    // translator either way. SHARPEMU_GRAPHICS_SUBGROUPS=0 forces the single-lane model
    // for pixel shaders too, the same switch the Vulkan backend reads.
    public bool GraphicsSubgroupOperationsEnabled { get; } =
        Environment.GetEnvironmentVariable("SHARPEMU_GRAPHICS_SUBGROUPS") != "0";

    // Metal has no 64-bit atomics on threadgroup memory: MSL's atomic_ulong only offers
    // atomic_min/max_explicit on device memory (newer GPU families), with no add, or, exchange or
    // compare-exchange in any address space, so a threadgroup ulong atomic does not compile.
    // A lock cannot stand in for it either: a 64-bit LDS read would have to take the same
    // per-address lock to never see a half-updated pair. The translator instead runs
    // DS_ADD_U64 / DS_OR_B64 as 32-bit atomics on each dword (folding the low dword's carry
    // into the high one), whose final value is exact; only a concurrent read can observe
    // the pair torn. The SPIR-V translator emits that same pair even when this is true.
    public bool SharedInt64AtomicsEnabled => PrewarmSharedInt64Atomics;

    // Every guest library is compiled with fast math off (MetalNative.ApplyMslCompileOptions),
    // and Metal's precise math keeps F32 signed zero, infinity and NaN.
    public bool ShaderSignedZeroInfNanPreserveFloat32Supported => PrewarmSignedZeroInfNanPreserve;

    // The compile flags above, for the shader prewarm, which compiles before the host
    // exists and has to build the same MSL the running title will. Exec-guard elision
    // keeps the interface default.
    internal const bool PrewarmSharedInt64Atomics = false;
    internal const bool PrewarmSignedZeroInfNanPreserve = true;
    internal const bool PrewarmExecGuardElision = true;
    internal const bool PrewarmRuntimeImageSwizzles = true;

    // An argument buffer of tier 2 (every Apple GPU: MTLDevice.argumentBuffersSupport) indexes its texture arrays with a
    // value that differs between lanes, so the translator may read an indirect candidate's texture through one runtime
    // element instead of one case per candidate (Gen5MslTranslator.Resources.cs, TryGroupImageCandidates; checked on an
    // M4 by MetalNonUniformTextureIndexTests). The prewarm asks the same answer of the system device.
    internal static bool PrewarmNonUniformSampledImageIndexing => ArgumentBuffersTier2.Value;

    private static readonly Lazy<bool> ArgumentBuffersTier2 = new(static () =>
    {
        var device = MetalNative.MTLCreateSystemDefaultDevice();
        // MTLArgumentBuffersTier2 = 1.
        return device != 0 && MetalV2Native.SendValue(device, MetalNative.Selector("argumentBuffersSupport")) >= 1;
    });

    public bool NonUniformSampledImageIndexingEnabled => PrewarmNonUniformSampledImageIndexing;

    public ShaderPrewarmList? ShaderPrewarm => MetalShaderPrewarm.List;
    public GraphicsPrewarmList? GraphicsPrewarm => MetalShaderPrewarm.Graphics;

    // Every Metal device has eight [[clip_distance]] planes, so the translator can spend
    // one on culling primitives with a zero position like the guest does.
    public bool ClipDistanceEnabled => true;

    // Tessellated draws are emulated (hull kernel + post-tessellation vertex function), never native stages.
    public bool TessellationStagesSupported => false;

    // A vertex function has [[base_vertex]] and [[base_instance]] on every Apple GPU, so the
    // translator counts the guest's vertex and instance indices from the draw's base and stores
    // the base an indirect packet names in user data there (ShaderCompileRequest.BaseVertexUserData,
    // StartInstanceUserData), which the command processor then leaves unwritten.
    // SHARPEMU_METAL_DRAW_PARAMETERS=0 keeps Metal's ids (which include both bases) and stores
    // neither, as before.
    public bool ShaderDrawParametersSupported => DrawParameters;

    internal static readonly bool DrawParameters =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_DRAW_PARAMETERS") != "0";

    // The translator reads a storage image's store channel map from shader data, which the
    // descriptor path writes from the bound T# (WriteStageShaderData), so one module serves every
    // destination select. SHARPEMU_RUNTIME_IMAGE_SWIZZLE=0 bakes the select into the module again
    // (ShaderProgramCache applies the switch on top of this answer).
    public bool RuntimeImageSwizzlesSupported => PrewarmRuntimeImageSwizzles;

    // A pass without attachments takes its sample count from the descriptor (ConfigureAttachmentlessPass): any the device has.
    public GpuSampleCount NoAttachmentSampleCounts => _noAttachmentSampleCounts != 0
        ? _noAttachmentSampleCounts
        : _noAttachmentSampleCounts = FindSampleCounts(_device);

    private GpuSampleCount _noAttachmentSampleCounts;

    private static GpuSampleCount FindSampleCounts(nint device)
    {
        var supports = MetalNative.Selector("supportsTextureSampleCount:");
        var counts = GpuSampleCount.Count1Bit;
        foreach (var (samples, flag) in (ReadOnlySpan<(int, GpuSampleCount)>)
            [(2, GpuSampleCount.Count2Bit), (4, GpuSampleCount.Count4Bit), (8, GpuSampleCount.Count8Bit)])
        {
            counts |= MetalNative.SendBool(device, supports, samples) ? flag : 0;
        }

        return counts;
    }

    // A pixel shader's wave32 row scan read at lane 15 or 31 becomes a SIMD-group reduction over the row
    // (Gen5MslTranslator.WaveReductions): a fragment simdgroup can hold only some of the guest wave's lanes, and a
    // row with none of them read another row's scan. The translator emits simd_sum/min/max/and/or/xor, which MSL
    // offers fragment functions from Metal 2.1 (MSL spec 6.10.2) and the feature set tables list as "SIMD-scoped
    // reduction operations" for Apple7 and later; pixel shaders have real lanes only with graphics subgroups on.
    // SHARPEMU_METAL_PIXEL_SUBGROUP_ARITHMETIC=0 keeps the scan's own lane reads.
    public bool PixelSubgroupArithmetic { get; }

    internal static readonly bool PixelSubgroupArithmeticRequested =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_PIXEL_SUBGROUP_ARITHMETIC") != "0";

    private const nint GpuFamilyApple7 = 1007;

    private static bool SupportsSimdgroupReductions(nint device)
    {
        var supportsFamily = MetalNative.Selector("supportsFamily:");
        return MetalNative.SendBool(device, MetalNative.Selector("respondsToSelector:"), supportsFamily) &&
            MetalNative.SendBool(device, supportsFamily, GpuFamilyApple7);
    }

    // Per-vertex pixel inputs are MSL 4.0's metal::vertex_value (macOS 26). The feature set
    // tables list "pre-raster per-vertex values" for Apple10 (M5) only; an M4 compiles the
    // source but get() returns garbage, so nothing older may claim it.
    public bool PerVertexPixelInputsSupported { get; }

    // The encoder's depth bounds test (setDepthTestMinBound:maxBound:, macOS 26) is listed
    // for Apple10 only. An M4 (Apple9) driver answers respondsToSelector: yes but its
    // implementation is a trap (brk #1), so the family decides, not the selector.
    public bool DepthBoundsTestSupported { get; }

    // The bounds are encoder state a draw sets from the dynamic state (ApplyDepthBounds), never
    // part of a pipeline state, so they stay out of the pipeline key.
    public bool DepthBoundsInPipelineState => false;

    private const nint GpuFamilyApple10 = 1010;

    // R8Unorm_sRGB and RG8Unorm_sRGB exist on Apple GPUs only (MTLGPUFamilyApple1 and later).
    private const nint GpuFamilyApple1 = 1001;

    private static bool SupportsNarrowSrgb(nint device)
    {
        var supportsFamily = MetalNative.Selector("supportsFamily:");
        return MetalNative.SendBool(device, MetalNative.Selector("respondsToSelector:"), supportsFamily) &&
            MetalNative.SendBool(device, supportsFamily, GpuFamilyApple1);
    }

    private static bool SupportsApple10Features(nint device)
    {
        var supportsFamily = MetalNative.Selector("supportsFamily:");
        return OperatingSystem.IsMacOSVersionAtLeast(26) &&
            MetalNative.SendBool(device, MetalNative.Selector("respondsToSelector:"), supportsFamily) &&
            MetalNative.SendBool(device, supportsFamily, GpuFamilyApple10);
    }

    public bool IsRecording => !_disposed && !EnsureCommandBuffer().IsNull;

    /// <summary>The command buffer being recorded; one is opened on demand.</summary>
    // The open buffer is the common case, asked for several times a draw: it stays a field read the
    // caller inlines. The opening path sends messages, and a method that holds a native call sets up
    // its call frame on every entry, taken or not.
    private MetalCommandBuffer EnsureCommandBuffer() => !_commandBuffer.IsNull ? _commandBuffer : OpenCommandBuffer();

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private MetalCommandBuffer OpenCommandBuffer()
    {
        if (GateHoistProbe)
        {
            BeginGateHoistBuffer(_nextSerial + 1);
        }

        _commandBuffer = NewCommandBuffer();
        MetalMemoryTelemetry.CommandBuffers.Add();
        if (_commandBuffer.IsNull)
        {
            throw GpuFatal.Fatal("A Metal command buffer could not be created.");
        }

        // Retain it: the queue hands back an autoreleased buffer, and the buffer stays open
        // across worker passes (a coalesced flush) while each pass drains its own pool.
        // Released once, when the in-flight ring is done with it (or in Dispose).
        _commandBuffer.Retain();
        _submissionSerial = ++_nextSerial;
        _transferTexturesInBuffer.Clear();
        var completed = CompletedSerial;
        NoteDeadPieces();
        _guestMemory.BeginSubmission(_submissionSerial, completed);
        _guestMemory.AttachSubmissionResidencyAhead(_commandBuffer);
        OrderBehindReplacedWindows();
        // Staging slabs idle for a while are released or made purgeable here too, not only
        // when a transfer asks for one: a load that stops transferring keeps submitting.
        StagingTiler?.TrimStaging(completed);
        // So are the shader modules and pipeline states past their bound (ShaderCache).
        MaybeTrimShaderCache(completed);
        RetireUploadPreludes(completed);
        CheckCommandBlocks();
        // Memory held for submissions the GPU has not finished stays under its budget: past it
        // the worker waits for the GPU here, before recording more.
        BoundDeferredMemory();
        // Every watch whose submission the GPU has finished is checked here, on the one
        // thread that records them, rather than from the completion handler.
        _guard?.Verify(completed);
        _slotTrap?.Verify(completed);
        // The CPU trap releases a page to let a faulting store land; this is the steady
        // point at which it is taken back.
        SharpEmu.HLE.GpuMemory.GuestSlotTrap.Rearm();
        _commandBufferOpened = CACurrentMediaTime();
        return _commandBuffer;
    }

    // Stores a recorded dispatch made into a staged copy of the bytes count too: they reach guest memory only when the
    // open encoder ends (EncodeStagedStores), so a window view bound by the next dispatch of the same encoder read the
    // bytes from before them.
    bool IMetalImageCacheOwner.HeldWritesTouch(ulong address, ulong size) =>
        (_deferredLabelCopies.Count != 0 && DeferredLabelCopiesTouch(address, size)) || DeferredFillsOver(address, size) ||
        (_stagedStorageCopies is { Count: > 0 } staged && staged.HasRecordedStoresOver(address, size));

    private long _windowViewOrderFailures;
    private int _windowViewOrderFailureLogged;

    /// <summary>Window views bound over a held GPU write that did not land ahead of the bind.</summary>
    internal long TakeWindowViewOrderFailures() => Interlocked.Exchange(ref _windowViewOrderFailures, 0);

    void IMetalImageCacheOwner.NoteWindowViewOverHeldWrite(ulong address, ulong size)
    {
        Interlocked.Increment(ref _windowViewOrderFailures);
        if (Interlocked.Exchange(ref _windowViewOrderFailureLogged, 1) == 0)
        {
            ErrorLines.WriteLine(
                $"[METAL-V2][ERROR] A texture that reads guest memory in place was bound before a held GPU write into its " +
                $"bytes landed, so it reads the bytes from before the write: range=0x{address:X16}+0x{size:X} " +
                $"held_copies={_deferredLabelCopies.Count} held_fills={_deferredFills.Count} serial={_submissionSerial}. " +
                $"Later ones are counted only (TakeWindowViewOrderFailures).");
        }
    }

    /// <summary>Test seam: every transient ring as if full, so the next reservation wraps (MetalGuestMemory.FillRingsForTest).</summary>
    internal void FillTransientRingsForTest() => _guestMemory.FillRingsForTest();

    // Everything the cache and the transfers encode needs the encoders closed first.
    void IMetalImageCacheOwner.LandHeldCopies(ulong address, ulong size)
    {
        OrderAfterDeferredCopies(address, size, LabelLandCause.Image);
        OrderAfterStagedStores(address, size);
    }

    void IMetalImageCacheOwner.NoteUploadFromGuest(ulong address, ulong size) => NoteUploadOverCompletionStores(address, size);

    void IMetalImageCacheOwner.NoteWritebackRecorded(ulong address, ulong size, ulong serial) =>
        NoteWritebackOverCompletionStores(address, size, serial);

    IMetalSubmissionContext IMetalImageCacheOwner.BeginTransfer(MetalTransferCause cause) =>
        BeginTransferTouching(cause, 0, 0);

    IMetalSubmissionContext IMetalImageCacheOwner.BeginTransfer(
        MetalTransferCause cause, nint texture, nint otherTexture) =>
        BeginTransferTouching(cause, texture, otherTexture);

    private IMetalSubmissionContext BeginTransferTouching(MetalTransferCause cause, nint texture, nint otherTexture)
    {
        _transferCauses[(int)cause]++;
        if (PassProfileEnabled)
        {
            _ppTransferCause = $"transfer:{cause}";
            // A new transfer: the encoders it opens are named for its cause until it labels them.
            _ppUnlabelled.Clear();
            _ppEncoderCause = PassProfileCauseNames[(int)cause];
        }

        if (_preparation is null)
        {
            // Between packets the open pass is all a commit costs. Inside a preparation
            // the images already acquired are stamped with this serial, so the bound
            // waits for the next preparation to begin.
            CommitIfTransientOverBudget();
        }

        _ = EnsureCommandBuffer();
        NoteRecordedWork();
        NoteTransferTextures(texture, otherTexture);
        _transferInSharedEncoder = false;
        if (TransfersShareCompute && !_computeEncoder.IsNull && texture != 0 && otherTexture == 0 &&
            cause is (MetalTransferCause.Upload or MetalTransferCause.Writeback) && !PendingClearTouches(texture))
        {
            // The open compute encoder stays open: a transfer the tiler encodes as nothing
            // but dispatches records them into it (TryShareComputeEncoder), and one that
            // needs an encoder of its own ends it first (ReleaseSharedEncoder), as a
            // transfer, exactly where this used to. A clear of the texture still waiting
            // would have to land first, which takes a pass, so that case ends it here.
            _transferSharesCompute = true;
            _sharingTransferCause = cause;
            NoteProfileTransfer();
            return this;
        }

        EndEncoders(PassEndCause.Transfer);
        _encodersInBuffer++;
        // A transfer that reads or writes a texture has to see the clears that were
        // asked for before it - but only the clears of that texture: any other one keeps
        // waiting for the pass that can absorb it as its load action. A transfer that
        // does not say which textures it touches drains them all.
        //
        // A fill, a copy of guest memory and a label copy touch no texture at all. A
        // clear changes nothing but its texture, so guest memory can only see one
        // through the writeback of that texture, which is a transfer that names it: the
        // copy writes back the images over its source first, and an image over its
        // destination is uploaded again, by a transfer that names it, before it is used.
        if (cause is MetalTransferCause.GuestFill or MetalTransferCause.EndOfPipeLabel or
            MetalTransferCause.GuestCopy)
        {
        }
        else if (texture == 0 && otherTexture == 0)
        {
            LandAllKeptColors(KeptLanding.Transfer);
            MaterializePendingClears();
        }
        else
        {
            LandKeptColorsOf(texture, cause == MetalTransferCause.ColorClear ? KeptLanding.Clear : KeptLanding.Transfer);
            LandKeptColorsOf(otherTexture, KeptLanding.Transfer);
            MaterializePendingClearsOf([texture, otherTexture]);
        }

        NoteProfileTransfer();
        return this;
    }

    /// <summary>
    /// Whether an image upload or writeback recorded while a compute encoder is open may
    /// record its tiler dispatches into that encoder (SHARPEMU_METAL_V2_TRANSFER_IN_ENCODER).
    /// </summary>
    internal bool TransfersShareCompute { get; set; } = MetalV2Diagnostics.TransferInEncoder;

    // The transfer begun last left the open compute encoder to be shared, and has not
    // ended it yet.
    private bool _transferSharesCompute;
    private MetalTransferCause _sharingTransferCause;

    // The transfer begun last recorded its dispatches into the shared encoder and did not
    // open one of its own afterwards: it belongs to that pass, not between passes.
    private bool _transferInSharedEncoder;

    // Transfers recorded into an open compute encoder instead of ending it.
    private long _transfersInEncoder;

    internal long TransfersInEncoder => Interlocked.Read(ref _transfersInEncoder);

    MetalEncoder IMetalSubmissionContext.TryShareComputeEncoder(ulong guestAddress, ulong size)
    {
        if (!_transferSharesCompute || _computeEncoder.IsNull)
        {
            return default;
        }

        // What lands when the encoder ends - a deferred command-processor write, a staged
        // store written back - lands after everything recorded into it. A transfer over
        // those bytes has to see them land first (an upload) or land after them (a
        // writeback), so it gets an encoder of its own after the boundary instead.
        if (DeferredLabelCopiesTouch(guestAddress, size) ||
            (_stagedStorageCopies is { Count: > 0 } staged && staged.HasRecordedStoresOver(guestAddress, size)))
        {
            if (DeferredLabelCopiesTouch(guestAddress, size))
            {
                RequestLabelLanding(LabelLandCause.Transfer);
            }

            ((IMetalSubmissionContext)this).ReleaseSharedEncoder();
            return default;
        }

        // A serial compute encoder already runs its dispatches in order; the barrier says
        // so for the guest windows and textures whichever way they are tracked.
        _computeEncoder.MemoryBarrier(Mtl.BarrierScopeBuffers | Mtl.BarrierScopeTextures);
        _transferInSharedEncoder = true;
        return _computeEncoder;
    }

    void IMetalSubmissionContext.EndSharedCompute()
    {
        if (_computeEncoder.IsNull)
        {
            return;
        }

        _computeEncoder.MemoryBarrier(Mtl.BarrierScopeBuffers | Mtl.BarrierScopeTextures);
        // The tiler bound its own pipeline; the next dispatch binds the guest's again.
        // Its buffers are bound per dispatch already (ApplyStageBindings).
        _boundComputePipeline = 0;
        Interlocked.Increment(ref _transfersInEncoder);
        if (PassProfileEnabled)
        {
            PassProfileNoteWork(_sharingTransferCause.ToString(), "transfer");
        }
    }

    void IMetalSubmissionContext.ReleaseSharedEncoder()
    {
        if (!_transferSharesCompute)
        {
            return;
        }

        _transferSharesCompute = false;
        _transferInSharedEncoder = false;
        EndEncoders(PassEndCause.Transfer);
        _encodersInBuffer++;
    }

    // The newest submission that has GPU work in it. An end-of-pipe completion only
    // has to wait for the GPU while this is ahead of what the GPU has finished.
    private ulong _lastWorkSerial;

    /// <summary>Marks the submission being recorded as carrying GPU work.</summary>
    public void NoteRecordedWork() => _lastWorkSerial = _submissionSerial;

    /// <summary>The newest submission that carries GPU work.</summary>
    public ulong LastWorkSerial => _lastWorkSerial;

    // Why an open render pass was ended from outside the draw stream, for the TBDR
    // line: a pass that ends early stores and reloads every attachment, and which of
    // these ended it is the first thing that says whether the split can be avoided.
    private enum PassEndCause
    {
        Transfer,
        Flush,
        Present,
        Other,
        // A PSSR dispatch: MetalFX encodes on the command buffer, outside any encoder.
        SuperResolution,
    }

    // The causes' names as the pass profile and union-pass notes take them, made once instead of twice per encoder end.
    private static readonly string[] PassEndCauseNames =
        Enum.GetValues<PassEndCause>().Select(cause => cause.ToString().ToLowerInvariant()).ToArray();

    /// <summary>Why a command buffer was committed (the flush_by field of the PERF line).</summary>
    internal enum MetalFlushCause : byte
    {
        Stream,          // the command stream asked, once per guest submission that made progress
        Labels,          // the worker parked with label bytes owed to a polling guest
        Completion,      // an end-of-pipe completion needed its submission committed
        Present,         // a flip
        Budget,          // 2048 recorded commands
        WaitGpu,         // a host wait for the GPU
        WaitUncommitted, // a wait targeted the submission being recorded
        Poll,            // a guest poll with a pending write
        Transient,       // transient staging over budget
        GpuDry,          // the GPU finished everything committed and the open buffer held enough to split
        Other,
    }

    /// <summary>Ends whatever encoder is open; the next record opens the one it needs.</summary>
    private void EndEncoders(PassEndCause cause)
    {
        _transferSharesCompute = false;
        if (!_renderEncoder.IsNull)
        {
            PassProfileNoteEnd(cause == PassEndCause.Transfer ? _ppTransferCause : PassEndCauseNames[(int)cause]);
            switch (cause)
            {
                case PassEndCause.Transfer: _passEndTransfer++; break;
                case PassEndCause.Flush: _passEndFlush++; NotePassEndFlush(); break;
                case PassEndCause.Present: _passEndPresent++; break;
                default: _passEndOther++; break;
            }

            EndRendering();
            _encodersInBuffer++;
        }

        if (!_computeEncoder.IsNull)
        {
            _encodersInBuffer++;
            PassProfileNoteEnd(cause == PassEndCause.Transfer ? _ppTransferCause : PassEndCauseNames[(int)cause]);
            EndAndReleaseEncoder(_computeEncoder, render: false);
            _computeEncoder = default;
            _boundComputePipeline = 0;
            PassProfileClose();
            SnapshotComputeStorage();
        }

        EncodeStagedStores();
        EncodeDeferredLabelCopies();
    }

    /// <summary>Signals the shared event, commits, and opens no new command buffer.</summary>
    public ulong FlushCommandBuffer() => FlushCommandBuffer(PassEndCause.Flush, MetalFlushCause.Other);

    /// <summary>Commits the command buffer being recorded, naming why for the PERF line.</summary>
    public ulong FlushCommandBuffer(MetalFlushCause why) => FlushCommandBuffer(PassEndCause.Flush, why);

    private ulong FlushCommandBuffer(PassEndCause cause) =>
        FlushCommandBuffer(
            cause,
            cause switch
            {
                PassEndCause.Present => MetalFlushCause.Present,
                PassEndCause.Transfer => MetalFlushCause.Transient,
                _ => MetalFlushCause.Other,
            });

    // Why command buffers were committed. A commit drains the GPU pipeline and leaves it
    // idle until the next one is committed, so the count per cause is the first thing
    // that says which commits a frame could do without.
    private readonly long[] _flushCauses = new long[(int)MetalFlushCause.Other + 1];

    // Render, compute and transfer encoders recorded into the open command buffer; one of
    // the limits on how long a coalesced Stream flush keeps it open.
    private int _encodersInBuffer;

    private long _flushesBesideTheWorker;

    /// <summary>Flushes made by another thread while the worker was there to record.</summary>
    internal long FlushesBesideTheWorker => Interlocked.Read(ref _flushesBesideTheWorker);

    // Only the worker records and commits. Another thread that does ends the process sooner or later, in a Metal check that
    // names neither thread ("commit command buffer with uncommitted encoder"), so the first one says who it was.
    private void NoteFlushBesideTheWorker(MetalFlushCause why)
    {
        if (Interlocked.Increment(ref _flushesBesideTheWorker) == 1)
        {
            Console.Error.WriteLine($"[METAL-V2][ERROR] A thread other than the GPU worker commits the worker's command buffer: " +
                $"thread={Thread.CurrentThread.Name} why={FlushReasonName(why)}\n{Environment.StackTrace}");
        }
    }

    private ulong FlushCommandBuffer(PassEndCause cause, MetalFlushCause why)
    {
        using var flushScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandFlush);
        if (_relay.IsBesideTheWorker)
        {
            NoteFlushBesideTheWorker(why);
        }

        // An upload left for a pass is made before the buffer it belongs in is committed.
        _imageCache.DrainDeferredRefreshes();
        if (SharpEmu.HLE.GpuWriteRing.Enabled && !_commandBuffer.IsNull)
        {
            var landing = _submissionSerial;
            _completions.Enqueue(landing, () => SharpEmu.HLE.GpuWriteRing.NoteCompleted(landing));
        }

        var reason = why == MetalFlushCause.Stream && _streamCommitReason is { } streamReason
            ? streamReason
            : FlushReasonName(why);
        _streamCommitReason = null;
        if (cause == PassEndCause.Present && (_keptColors.Count != 0 || _mixedKept != 0))
        {
            // Also where the last pass is committed already: what is shown may be one of its targets.
            EndEncoders(cause);
            LandAllKeptColors(KeptLanding.Flip);
        }

        if (_commandBuffer.IsNull)
        {
            return _nextSerial;
        }

        var traced = SharpEmu.HLE.Diagnostics.FrameTrace.Begin();
        _flushCauses[(int)why]++;
        _commitCause = why;
        NotePreparationCommit(why);
        RequestLabelLanding(LabelLandCause.Commit);
        _passEndFlushReason = reason;
        EndEncoders(cause);
        _passEndFlushReason = null;
        EncodePendingOcclusionReductions();
        MaterializePendingClears();
        _stagedStorageCopies?.EndSubmission();
        // Compared here as well as when a command buffer opens: a run that ends between
        // the two sees every snapshot it took go unchecked, which is how the one report
        // this watch exists for was lost twice.
        _slotTrap?.Verify(CompletedSerial);
        var serial = _submissionSerial;
        // Test seam: the command buffer stands for one the GPU discarded (out of memory): it is
        // never committed, signals nothing, and its handler reports the failure.
        var discarded = SubmissionFailureInjection?.Invoke(serial) ?? 0;
        if (discarded == 0)
        {
            SignalAliasOrder(_commandBuffer, serial);
            _commandBuffer.SignalEvent(_openOnHoist ? _hoistEvent : _sharedEvent, serial);
        }

        var htileSlices = TakeHtileGenerationsOf(serial);
        if (discarded != 0)
        {
            _completions.Track(default, serial, htileSlices);
        }
        else if (_completions.WantsCompletionHandler)
        {
            // A buffer the gate-hoist probe opened on its own event carries the handler too: its
            // status is known only from it, and a failed one's labels are written like any other's.
            // The handler is a global block with no state: it wakes whoever waits on the shared
            // event, which the signal above has already advanced, and reads the buffer's status,
            // so a failed submission is known even when the in-flight ring never samples it.
            _completions.Track(_commandBuffer, serial, htileSlices);
            _commandBuffer.SignalCompletion();
        }
        else
        {
            KeepUntrackedHtileGenerations(serial, htileSlices);
        }

        _slotTrap?.OnCommit(serial);
        PassProfileCommit(serial, cause == PassEndCause.Present);
        OcclusionAuditCommit(serial);
        if (cause == PassEndCause.Present)
        {
            _imageCache.MarkFrame();
        }

        NoteCommandBufferForTelemetry();
        MetalMemoryTelemetry.Commits.Add();
        Volatile.Write(ref _submittedSerial, serial);
        if (why == MetalFlushCause.Present)
        {
            NotePresentCommit(serial);
        }

        var residency = _guestMemory.AttachSubmissionResidency(discarded == 0 ? _commandBuffer : default);
        if (discarded == 0)
        {
            if (!_openOnHoist)
            {
                TrackSubmission(_commandBuffer, serial, residency);
            }

            Volatile.Read(ref _filler)?.StandAside(serial);
            _commandBuffer.Commit();
        }

        MetalFrameTrace.Commit(serial, reason, traced == 0 ? string.Empty : LastWorkDescription, traced);
        if (GateHoistProbe)
        {
            AfterGateHoistCommit(serial, cause == PassEndCause.Present);
        }

        if (DsTrace.Gpu && DsTrace.Armed)
        {
            DsTrace.Emit(DsEv.MCOMMIT, serial, (ulong)cause, _pendingLabelWrites,
                SharpEmu.Libs.Gpu.GpuCommands.CommandStreamQueue.DsCurrentSubmissionId);
        }
        // A discarded buffer (the failure injection) is never committed: waiting until it is
        // scheduled would park the nudge thread for good, and the host's dispose with it.
        if (discarded == 0 && _pendingLabelWrites != 0 && ScheduleLabelSubmissions &&
            System.Diagnostics.Stopwatch.GetTimestamp() - _lastCommitTimestamp > QuietQueueTicks)
        {
            // A queue that commits a hundred buffers in two seconds waits hundreds of
            // milliseconds for the driver to pick one up, which nothing noticed while the
            // host published labels itself. Now a guest thread is spinning on bytes this
            // submission writes, and Quake's engine gives up and aborts after half a
            // second of them. Waiting until it is scheduled makes the driver take it now;
            // it is not waiting for the GPU, which is the whole point of writing the label
            // on the GPU in the first place.
            //
            // Only on a queue that has gone quiet, which is the state the driver dawdles
            // in: Quake commits one buffer every twenty milliseconds at its intro and
            // waits, while Superliminal commits one every two or three and needs no
            // prompting at all. Prompting on every label-carrying commit put Superliminal
            // into long stalls instead, because the wait is then pure latency on the
            // worker.
            //
            // The wait itself happens on a thread of its own: it returns only once the
            // kernel has fed the whole buffer to the GPU, which for Silent Hill's frames
            // is most of their GPU time, and the worker waiting for it stopped recording
            // for that long every frame.
            (_scheduleNudge ??= new MetalScheduleNudge()).Nudge(_commandBuffer);
            Interlocked.Increment(ref _scheduledLabelSubmissions);
        }

        _previousCommitTime = CACurrentMediaTime();
        _lastCommitTimestamp = System.Diagnostics.Stopwatch.GetTimestamp();
        // A command buffer that fails never signals its serial, and the completion
        // queue would then wait out its timeout on every submission behind it, so
        // every submission's status is read once it has finished.
        DrainFinishedSubmissions();
        ReportStepCaps();
        ReportCallFaults();
        RetainInFlight(_commandBuffer, serial);
        // The host's own reference on the buffer it just committed, for the wait that reads
        // its timing after this flush (or after a later call that flushed nothing). The
        // in-flight ring releases its reference once the GPU is done with the buffer, and
        // this thread's pool drops the autoreleased one, so a bare pointer kept here
        // would dangle by then.
        _commandBuffer.Retain();
        if (!_previousCommandBuffer.IsNull)
        {
            _previousCommandBuffer.Release();
        }

        _previousCommandBuffer = _commandBuffer;
        _previousSerial = serial;
        _commandBuffer = default;
        _recordedCommands = 0;
        _gpuDryRecordSince = 0;
        // Whatever cause committed it, a deferred Stream flush is now satisfied.
        _encodersInBuffer = 0;
        _commitWantedSince = 0;
        ResetSubmissionCount();
        // Every label this submission carried is now on its way to the guest window.
        _pendingLabelWrites = 0;
        _lazyLabelRanges.Clear();
        Interlocked.Increment(ref _flushes);
        _completions.Publish(serial);
        if (SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled)
        {
            // SHARPEMU_FRAME_OVERLAP_PROBE=1 (unguarded): what this buffer carries may land now.
            _overlapProbe!.OnCommit(serial);
        }

        return serial;
    }

    // MTLCommandBufferStatus.
    private const nuint CommandBufferStatusCompleted = 4;
    private const nuint CommandBufferStatusError = 5;

    [System.Runtime.InteropServices.DllImport("/System/Library/Frameworks/QuartzCore.framework/QuartzCore")]
    private static extern double CACurrentMediaTime();

    private int _slowWaitReports;
    private double _previousCommitTime;
    private ulong _lastReadAddress;
    private ulong _lastReadSize;
    private readonly long[] _waitsByReason = new long[MetalWaitReasons.Count];
    private readonly long[] _waitTicksByReason = new long[MetalWaitReasons.Count];

    // Committed submissions whose GPU time has not been read yet. Sampling only the
    // one buffer that happened to be finished at the next flush missed almost every
    // submission while any were in flight, which is why a title whose GPU was busy
    // for a hundred milliseconds a frame could report gpu_busy_ms=0.0 and look as
    // though it were waiting on nothing.
    private const int MaxInFlightSubmissions = 64;

    private readonly MetalCommandBuffer[] _inFlightBuffers = new MetalCommandBuffer[MaxInFlightSubmissions];
    private readonly ulong[] _inFlightSerials = new ulong[MaxInFlightSubmissions];
    private readonly double[] _inFlightCommitTimes = new double[MaxInFlightSubmissions];
    private readonly string?[] _inFlightDescs = new string?[MaxInFlightSubmissions];
    private int _inFlightHead;
    private int _inFlightCount;
    private long _unsampledSubmissions;
    private ulong _notifiedCompletedSerial;

    private void RetainInFlight(MetalCommandBuffer buffer, ulong serial)
    {
        if (_inFlightCount == MaxInFlightSubmissions)
        {
            // The oldest has not finished and the ring is full: let it go unsampled
            // rather than block the worker on it.
            var oldest = _inFlightBuffers[_inFlightHead];
            // Never sampled: without the handler its outcome stays unknown (counted as unsampled), as do its HTile slices.
            NoteUntrackedHtileGenerationsSampled(_inFlightSerials[_inFlightHead], failed: false);
            _inFlightHead = (_inFlightHead + 1) % MaxInFlightSubmissions;
            _inFlightCount--;
            _unsampledSubmissions++;
            if (PassProfileEnabled)
            {
                oldest.WaitUntilCompleted();
            }

            OcclusionAuditResolve(_inFlightSerials[(_inFlightHead + MaxInFlightSubmissions - 1) % MaxInFlightSubmissions], false);
            PassProfileResolve(
                _inFlightSerials[(_inFlightHead + MaxInFlightSubmissions - 1) % MaxInFlightSubmissions],
                PassProfileEnabled,
                0);
            if (DsTrace.Gpu && DsTrace.Armed)
            {
                DsKeepLate(oldest, _inFlightSerials[(_inFlightHead + MaxInFlightSubmissions - 1) % MaxInFlightSubmissions]);
            }

            oldest.Release();
        }

        var slot = (_inFlightHead + _inFlightCount) % MaxInFlightSubmissions;
        _inFlightBuffers[slot] = buffer;
        _inFlightSerials[slot] = serial;
        _inFlightCommitTimes[slot] = _previousCommitTime;
        _inFlightIdleTimes[slot] = TakeGpuIdleTimes();
        if (WaitBacklog)
        {
            _inFlightDescs[slot] = $"{_flushCauses[(int)MetalFlushCause.Stream]}/{LastWorkDescription}";
        }

        _inFlightCount++;
    }

    // The still-held command buffer a committed serial was recorded into, for the timing a
    // wait reports; zero once the ring has let it go.
    private MetalCommandBuffer InFlightBufferFor(ulong serial, out double commitTime)
    {
        for (var index = 0; index < _inFlightCount; index++)
        {
            var slot = (_inFlightHead + index) % MaxInFlightSubmissions;
            if (_inFlightSerials[slot] == serial)
            {
                commitTime = _inFlightCommitTimes[slot];
                return _inFlightBuffers[slot];
            }
        }

        commitTime = 0;
        return default;
    }

    /// <summary>
    /// The seconds between two of Metal's command buffer times, which count from the host's boot. Metal has reported a
    /// finished buffer with an end but no start (0): that is no interval, and taken as one it is the host's uptime (135,583 s
    /// within one measured second, Demon's Souls 2026-12-23).
    /// </summary>
    internal static double ExecutionSeconds(double start, double end) => start > 0 && end > start ? end - start : 0;

    /// <summary>The milliseconds from one of Metal's times to another for a log line, n/a when Metal has not given one of them (0).</summary>
    internal static string SpanMs(double from, double to) =>
        from > 0 && to > 0 ? ((to - from) * 1000.0).ToString("F2", System.Globalization.CultureInfo.InvariantCulture) : "n/a";

    /// <summary>
    /// Commits, waits for the GPU to finish everything committed, and returns the GPU time
    /// the finished submissions took since the last call (the synthetic pass benchmark).
    /// </summary>
    internal double TakeGpuBusySecondsWhenIdle()
    {
        FlushAndWaitForGpu();
        DrainFinishedSubmissions();
        var seconds = _gpuBusySeconds;
        _gpuBusySeconds = 0;
        _gpuBusySamples = 0;
        return seconds;
    }

    // On the handler's thread: wakes the worker wherever it parks. A host without a command
    // stream (the device tests) has no stream park to end.
    private void WakeForFailure()
    {
        Volatile.Read(ref _commandStream)?.Wake();
        WakeWorker();
    }

    /// <summary>Reads and releases every submission the GPU has finished.</summary>
    private void DrainFinishedSubmissions()
    {
        // Idle: nothing in flight and everything committed notified. A failure the handler
        // recorded after that, and the labels of a submission whose handler had not run yet,
        // still have to be settled here: the guest may wait on them without submitting again.
        if (_inFlightCount == 0 && _notifiedCompletedSerial >= _nextSerial &&
            _labelReplays.Count == 0 && !_completions.HasFailuresToTake)
        {
            return;
        }

        var completed = CompletedSerial;
        ActOnSubmissionFailures(completed);
        if (completed > _notifiedCompletedSerial)
        {
            _notifiedCompletedSerial = completed;
            NotifyGpuCompleted(completed);
        }

        while (_inFlightCount > 0 && _inFlightSerials[_inFlightHead] <= completed)
        {
            var buffer = _inFlightBuffers[_inFlightHead];
            var serial = _inFlightSerials[_inFlightHead];
            var idleTimes = _inFlightIdleTimes[_inFlightHead];
            _inFlightBuffers[_inFlightHead] = default;
            _inFlightHead = (_inFlightHead + 1) % MaxInFlightSubmissions;
            _inFlightCount--;
            SampleSubmission(buffer, serial, in idleTimes);
            buffer.Release();
        }
    }

    private void SampleSubmission(MetalCommandBuffer buffer, ulong serial, in GpuIdleTimes idleTimes)
    {
        if (DsTrace.Gpu && _dsLateCount != 0)
        {
            DsRecheckLate();
        }

        var status = buffer.Status();
        if ((PassProfileEnabled || OcclusionAuditEnabled) && status != CommandBufferStatusCompleted && status != CommandBufferStatusError)
        {
            // Its serial is signalled from inside it, so it is all but finished; the pass
            // profile needs its timestamps, which are readable only once it has completed.
            buffer.WaitUntilCompleted();
            status = buffer.Status();
        }
        if (_completions.WantsCompletionHandler)
        {
            // The handler read this buffer's status: its failure, if any, was counted, reported
            // and its labels written by ActOnSubmissionFailures.
            if (status == CommandBufferStatusError)
            {
                OcclusionAuditResolve(serial, false);
                PassProfileResolve(serial, false, 0);
                return;
            }
        }
        else
        {
            SettleLabelReplays(serial, failed: status == CommandBufferStatusError);
            NoteUntrackedHtileGenerationsSampled(serial, failed: status == CommandBufferStatusError);
        }

        if (status == CommandBufferStatusError)
        {
            // Without the handler this sampling stands in for it: the failure goes the handler's one way
            // (MetalCompletionQueue.RecordFinished), which releases the serial's completion work and hands the
            // failure to ActOnSubmissionFailures (counted, reported, out-of-memory recovery).
            var error = buffer.Error();
            var code = buffer.ErrorCode();
            _completions.RecordFinished(
                serial, code == 0 ? -1 : code, $"{MetalNative.DescribeError(error)}{DescribeEncoderStatus(error)}");
            OcclusionAuditResolve(serial, false);
            PassProfileResolve(serial, false, 0);
            return;
        }

        if (status != CommandBufferStatusCompleted)
        {
            _unsampledSubmissions++;
            OcclusionAuditResolve(serial, false);
            PassProfileResolve(serial, false, 0);
            if (DsTrace.Gpu && DsTrace.Armed)
            {
                DsKeepLate(buffer, serial);
            }

            return;
        }

        // The GPU's own execution time, which separates "the GPU is saturated" from
        // "the completion took a long time to reach this thread", and the driver's
        // scheduling gap before it.
        var gpuStart = buffer.GpuStartTime();
        var gpuEnd = buffer.GpuEndTime();
        var gpuSeconds = ExecutionSeconds(gpuStart, gpuEnd);
        NoteGpuIdle(in idleTimes, gpuStart, gpuEnd);
        if (gpuSeconds > 0)
        {
            _gpuBusySeconds += gpuSeconds;
            _gpuBusySamples++;
            SharpEmu.HLE.GpuMemory.FrameRecordHooks.GpuDone?.Invoke(serial, gpuStart, gpuEnd);
            // The window title's GPU percentage: the overlay unions these intervals, so buffers
            // that overlapped are not counted twice (the sum above does count them twice).
            SharpEmu.Libs.VideoOut.PerfOverlay.RecordGpuBusy(gpuStart, gpuEnd);
        }
        else if (gpuStart <= 0)
        {
            // Finished, but without its times: counted with those that had not finished.
            _unsampledSubmissions++;
        }

        OcclusionAuditResolve(serial, true);
        PassProfileResolve(serial, true, gpuSeconds);

        var kernelStart = buffer.KernelStartTime();
        var kernelEnd = buffer.KernelEndTime();
        if (DsTrace.Gpu && DsTrace.Armed)
        {
            DsEmitGpuTimes(serial, kernelStart, kernelEnd, gpuStart, gpuEnd, late: 0);
        }

        _kernelSeconds += ExecutionSeconds(kernelStart, kernelEnd);

        if (gpuStart > kernelEnd && gpuStart - kernelEnd < 10.0)
        {
            _scheduleGapSeconds += gpuStart - kernelEnd;
        }
    }

    private double _kernelSeconds;
    private double _scheduleGapSeconds;

    // DSTRACE §4.7 MGPU: submissions that had not completed when sampled. Each is retained
    // here and re-checked at every later sample until it completes, then emitted with
    // late=1 and released. Bounded: past the cap a submission is emitted as late=2
    // (never sampled, no times) and not retained. Worker thread only, like the ring above.
    private const int DsLateCapacity = 128;
    private MetalCommandBuffer[]? _dsLateBuffers;
    private ulong[]? _dsLateSerials;
    private int _dsLateCount;
    private long _dsLateOverflows;

    private void DsKeepLate(MetalCommandBuffer buffer, ulong serial)
    {
        _dsLateBuffers ??= new MetalCommandBuffer[DsLateCapacity];
        _dsLateSerials ??= new ulong[DsLateCapacity];
        if (_dsLateCount == DsLateCapacity)
        {
            if (_dsLateOverflows++ == 0)
            {
                Console.Error.WriteLine(
                    $"[DSTRACE][WARN] MGPU late list full ({DsLateCapacity}); further unfinished submissions are emitted as late=2.");
            }

            DsTrace.Emit(DsEv.MGPU, serial, 0, 0, 0, 0, 2);
            return;
        }

        buffer.Retain();
        _dsLateBuffers[_dsLateCount] = buffer;
        _dsLateSerials[_dsLateCount] = serial;
        _dsLateCount++;
    }

    private void DsRecheckLate()
    {
        var buffers = _dsLateBuffers!;
        var serials = _dsLateSerials!;
        for (var index = _dsLateCount - 1; index >= 0; index--)
        {
            var buffer = buffers[index];
            var status = buffer.Status();
            if (status != CommandBufferStatusCompleted && status != CommandBufferStatusError)
            {
                continue;
            }

            if (status == CommandBufferStatusCompleted)
            {
                DsEmitGpuTimes(
                    serials[index],
                    buffer.KernelStartTime(),
                    buffer.KernelEndTime(),
                    buffer.GpuStartTime(),
                    buffer.GpuEndTime(),
                    late: 1);
            }
            else
            {
                DsTrace.Emit(DsEv.MGPU, serials[index], 0, 0, 0, 0, 2);
            }

            buffer.Release();
            _dsLateCount--;
            buffers[index] = buffers[_dsLateCount];
            serials[index] = serials[_dsLateCount];
            buffers[_dsLateCount] = default;
        }
    }

    private void DsReleaseLate()
    {
        for (var index = 0; index < _dsLateCount; index++)
        {
            _dsLateBuffers![index].Release();
            _dsLateBuffers[index] = default;
        }

        _dsLateCount = 0;
        if (_dsLateOverflows != 0)
        {
            Console.Error.WriteLine($"[DSTRACE] MGPU late list overflowed {_dsLateOverflows} times.");
        }
    }

    // Metal reports these in seconds on the host media clock; the record carries ns.
    private static void DsEmitGpuTimes(
        ulong serial, double kernelStart, double kernelEnd, double gpuStart, double gpuEnd, ulong late)
    {
        static ulong Ns(double seconds) => seconds > 0 ? (ulong)(seconds * 1e9) : 0;
        DsTrace.Emit(DsEv.MGPU, serial, Ns(kernelStart), Ns(kernelEnd), Ns(gpuStart), Ns(gpuEnd), late);
    }

    private void ReleaseInFlightSubmissions()
    {
        if (DsTrace.Gpu)
        {
            DsReleaseLate();
        }

        while (_inFlightCount > 0)
        {
            var buffer = _inFlightBuffers[_inFlightHead];
            _inFlightBuffers[_inFlightHead] = default;
            _inFlightHead = (_inFlightHead + 1) % MaxInFlightSubmissions;
            _inFlightCount--;
            buffer.Release();
        }
    }

    /// <summary>Commits the current command buffer and waits for the GPU to finish it.</summary>
    public void FlushAndWaitForGpu() => FlushAndWaitForGpu(MetalWaitReason.Other);

    /// <summary>
    /// Commits the current command buffer and waits for the GPU to finish it. The
    /// reason is counted, because the only way to remove a host wait is to know which
    /// packet asked for it.
    /// </summary>
    public void FlushAndWaitForGpu(MetalWaitReason reason) => _ = FlushAndWaitForGpuLanded(reason);

    /// <summary>
    /// <see cref="FlushAndWaitForGpu(MetalWaitReason)"/>, answering whether the GPU finished the submission: false when the
    /// wait returned before it did or before its completion work ran (the presenter cancelled the waits to stop the worker,
    /// or the teardown ran out of time).
    /// </summary>
    private bool FlushAndWaitForGpuLanded(MetalWaitReason reason)
    {
        // Charged to a phase of its own, so the phase that asked (a resource walk reading
        // bytes the GPU wrote, say) does not report the GPU's time as its own work.
        using var waitProfile = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandGpuWait);
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var serial = FlushCommandBuffer(MetalFlushCause.WaitGpu);
        var waited = _previousCommandBuffer;
        var committedAt = System.Diagnostics.Stopwatch.GetTimestamp();
        if (!waited.IsNull && WaitOnCommandBuffer)
        {
            // Wait on the command buffer the driver knows about rather than on the
            // shared event it signals. Measured on this host, a committed submission
            // sat 160 to 250 ms between -commit and the driver scheduling it
            // (`commit_to_kernel_ms`) while the GPU then ran it in ten microseconds:
            // nothing on our queue was pushing the submission out. Asking the driver
            // to wait for that command buffer makes it flush and schedule it now.
            waited.WaitUntilCompleted();
        }

        var profile = _completions.WaitFor(serial);
        ReportWait(serial, started, committedAt, waited, _previousCommitTime, in profile, reason, partial: false);
        // What the GPU really completed, not what was asked: a wait the presenter cancelled, or
        // one a teardown ran out of time on, returns before the GPU got there, and what the
        // unfinished submissions use must not go.
        var completed = CompletedSerial;
        if (completed >= serial)
        {
            _guestMemory.NoteCompleted(serial);
            _gpuWrites.Clear(serial);
            RetirePendingCopies(serial);
            _cpOverlay.Retire(serial);
            _labelOverlay.Retire(serial);
        }
        else
        {
            _guestMemory.NoteCompleted(completed);
            _gpuWrites.Retire(completed);
            RetirePendingCopies(completed);
            _cpOverlay.Retire(completed);
            _labelOverlay.Retire(completed);
        }

        InvalidateWordLines();
        return completed >= serial && !profile.CutShort;
    }

    /// <summary>
    /// The worker's teardown: commits what is open and waits for the GPU to finish everything,
    /// then shuts the image cache down. The presenter cancels the waits to make the worker see
    /// the stop; inside this they wait for real, all of them together for at most
    /// <paramref name="timeoutMilliseconds"/>. A GPU that never finishes is reported, and what
    /// it may still use (the image cache, retired windows, views, rings) is left alive rather
    /// than freed under it. Returns whether the GPU finished.
    /// </summary>
    internal bool DrainForShutdown(int timeoutMilliseconds)
    {
        ImageCache.StopWatching();
        using var teardown = _completions.BeginTeardown(timeoutMilliseconds);
        FlushAndWaitForGpu();
        var committed = _previousSerial;
        // The image cache's write-backs record work of their own, and a write-back's transfer can
        // commit the buffer it found over the staging budget (CommitIfTransientOverBudget) without
        // waiting for it; the last write-backs stay in the buffer being recorded. So the cache's
        // question is answered by committing what is open and waiting for everything committed,
        // not by reading the event right after such a commit: that reported a GPU that "did not
        // finish" one serial short, and leaked, while the GPU was still running the commit. A
        // deadline the waits run into leaves the images alive like the rest, and is told below.
        if (CompletedSerial >= committed && ImageCache.Shutdown(GpuFinishedWriteBacks))
        {
            return true;
        }

        Console.Error.WriteLine(
            $"[METAL-V2][ERROR] The GPU did not finish within {timeoutMilliseconds} ms of the worker's stop: " +
            $"committed={_previousSerial} completed={CompletedSerial} pending={_completions.PendingCount}. " +
            "What it may still use is left alive (leaked), not freed under it.");
        return false;

        // Serials complete in order, so the wait for the newest covers every commit the
        // write-backs made. It says no when the teardown's deadline passed, and when the
        // completion queue is stopping or has work left; each leaves the cache alive.
        bool GpuFinishedWriteBacks() =>
            FlushAndWaitForGpuLanded(MetalWaitReason.Other) && CompletedSerial >= _previousSerial;
    }

    /// <summary>
    /// Waits for one submission that is already committed, leaving what is being
    /// recorded open. A command-processor read of bytes an earlier submission wrote
    /// needs that submission and nothing else, and on a tile-based GPU committing the
    /// open pass instead would store and reload the whole framebuffer.
    /// </summary>
    /// <returns>
    /// Whether the GPU finished the serial and its completion work ran: false when the wait returned before (a stop).
    /// </returns>
    private bool WaitForCommittedSerial(ulong serial, MetalWaitReason reason)
    {
        if (serial > _previousSerial)
        {
            // Nothing has committed this serial, so nothing will ever signal it: waiting
            // would park the worker on work only the worker can submit. Commit it first.
            MetalV2Diagnostics.WarnOnce("wait-uncommitted",
                $"A wait targeted a submission that was not committed yet; committing it first: serial={serial} " +
                $"committed={_previousSerial} recording={_submissionSerial} reason={reason}.");
            FlushCommandBuffer(MetalFlushCause.WaitUncommitted);
        }

        using var waitProfile = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.CommandGpuWait);
        var started = System.Diagnostics.Stopwatch.GetTimestamp();
        var profile = _completions.WaitFor(serial);
        if (DsTrace.Gpu && DsTrace.Armed)
        {
            // DSTRACE §4.7 RRW: a partial wait for one committed submission. The read
            // address is known only for ReadRange (WaitForGuestBytes recorded it).
            DsTrace.Emit(DsEv.RRW, serial, _previousSerial, CompletedSerial,
                (ulong)DsTrace.TicksToNs(System.Diagnostics.Stopwatch.GetTimestamp() - started),
                (ulong)reason, reason == MetalWaitReason.ReadRange ? _lastReadAddress : 0);
        }

        // The buffer the wait was for, so the report can say what the GPU spent on it.
        var buffer = InFlightBufferFor(serial, out var commitTime);
        ReportWait(serial, started, started, buffer, commitTime, in profile, reason, partial: true);
        // What the GPU really completed, not the serial asked for: a cancelled wait returns
        // before the GPU got there, and what the unfinished submissions use must stay.
        var completed = CompletedSerial;
        _guestMemory.NoteCompleted(completed);
        _gpuWrites.Retire(completed);
        RetirePendingCopies(completed);
        _cpOverlay.Retire(completed);
        _labelOverlay.Retire(completed);
        InvalidateWordLines();
        Interlocked.Increment(ref _partialWaits);
        return completed >= serial && !profile.CutShort;
    }

    private void ReportWait(
        ulong serial,
        long started,
        long committedAt,
        MetalCommandBuffer waited,
        double commitTime,
        in MetalCompletionWait profile,
        MetalWaitReason reason,
        bool partial)
    {
        var finished = System.Diagnostics.Stopwatch.GetTimestamp();
        _hostWaitEnded = CACurrentMediaTime();
        Interlocked.Increment(ref _gpuWaits);
        Interlocked.Add(ref _gpuWaitTicks, finished - started);
        MetalFrameTrace.HostWait(serial, committedAt, in profile, reason, _lastReadAddress);
        _waitsByReason[(int)reason]++;
        _waitTicksByReason[(int)reason] += finished - started;
        if (reason == MetalWaitReason.ReadRange && _gpuWrites.LastMatch.Origin == MetalGpuWriteOrigin.Unbounded)
        {
            // Whether a GPU store could reach the bytes at all under the guest's protections (diagnostic count).
            if (SharpEmu.Libs.Kernel.KernelMemoryCompatExports.MayGpuWrite(_lastReadAddress, Math.Max(_lastReadSize, 1)))
            {
                _unboundedWaitsGpuWritable++;
            }
            else
            {
                _unboundedWaitsGpuReadOnly++;
            }
        }

        if (WaitOrigins && reason == MetalWaitReason.ReadRange)
        {
            var match = _gpuWrites.LastMatch;
            var key = match.Origin == MetalGpuWriteOrigin.Unbounded
                ? $"Unbounded(0x{_unboundedProducer:X16})"
                : match.Origin.ToString();
            // A stage with no program: its resources from before are compared with memory.
            key += $"<-{SharpEmu.HLE.GuestMemory.GuestReadContext.ShaderStage ?? SharpEmu.HLE.GuestMemory.GuestReadContext.KeptStage}:0x{SharpEmu.ShaderCompiler.Resources.MaterializingShader.Hash:X16}" +
                $"@{StreamRingName}{(_dispatchResolver != 0 ? "/dispatch" : string.Empty)}/{_constantRefusal}";
            var origin = _waitOrigins.GetValueOrDefault(key);
            _waitOrigins[key] = (origin.Count + 1, origin.Ticks + finished - started, origin.Changed);
            _waitOrigin = key;
            if (WaitStacks)
            {
                NoteWaitStack(finished - started);
            }
        }

        var frequency = System.Diagnostics.Stopwatch.Frequency;
        if (finished - started <= frequency / 50 || _slowWaitReports >= 4)
        {
            return;
        }

        // A slow host wait: separate the GPU's own execution from the scheduling
        // latency before it and from the time the completion took to reach us.
        _slowWaitReports++;
        var now = CACurrentMediaTime();
        var line = new System.Text.StringBuilder(512);
        line.Append($"[METAL-V2][SLOW-WAIT] serial={serial} reason={reason} partial={(partial ? 1 : 0)} ring={StreamRingName} queue={_streamQueue} ");
        if (reason == MetalWaitReason.ReadRange)
        {
            // What was read, and the write it waited for. Another wait reason has no read of
            // its own, and these fields would be left over from the last one that did.
            line.Append($"read=0x{_lastReadAddress:X16}+0x{_lastReadSize:X} ")
                .Append($"range=0x{_gpuWrites.LastMatch.Start:X16}..0x{_gpuWrites.LastMatch.End:X16} ")
                .Append($"range_from={_gpuWrites.LastMatch.Origin} range_serial={_gpuWrites.LastMatch.Serial} ");
        }

        line.Append($"total_ms={(finished - started) * 1000.0 / frequency:F1} ")
            .Append($"flush_ms={(committedAt - started) * 1000.0 / frequency:F1} ")
            .Append($"signal_ms={profile.SignalTicks * 1000.0 / frequency:F1} ")
            .Append($"drain_ms={profile.DrainTicks * 1000.0 / frequency:F1} ");
        if (waited.IsNull)
        {
            // The ring no longer holds the buffer, so there is no timing to read; zero
            // timestamps against a media-clock commit time would print as hours.
            line.Append("commit_to_kernel_ms=n/a kernel_to_gpu_ms=n/a gpu_exec_ms=n/a gpu_end_age_ms=n/a ")
                .Append("gpu_start_age_ms=n/a kernel_ms=n/a kernel_end_age_ms=n/a");
        }
        else
        {
            var gpuStart = waited.GpuStartTime();
            var gpuEnd = waited.GpuEndTime();
            var kernelStart = waited.KernelStartTime();
            var kernelEnd = waited.KernelEndTime();
            // commit → the driver starting on it → the GPU starting on it: a long
            // commit-to-kernel gap is host or driver scheduling, not GPU work.
            line.Append($"commit_to_kernel_ms={SpanMs(commitTime, kernelStart)} ")
                .Append($"kernel_to_gpu_ms={SpanMs(kernelEnd, gpuStart)} ")
                .Append($"gpu_exec_ms={SpanMs(gpuStart, gpuEnd)} gpu_end_age_ms={SpanMs(gpuEnd, now)} ")
                .Append($"gpu_start_age_ms={SpanMs(gpuStart, now)} ")
                .Append($"kernel_ms={SpanMs(kernelStart, kernelEnd)} ")
                .Append($"kernel_end_age_ms={SpanMs(kernelEnd, now)}");
        }

        line.Append($" last={LastWorkDescription}");
        if (WaitBacklog && !waited.IsNull)
        {
            // Every submission still held up to the waited one, oldest first: when it committed
            // and ran, relative to the waited buffer's commit, and the last work recorded into it.
            line.Append(" backlog=[");
            for (var index = 0; index < _inFlightCount; index++)
            {
                var slot = (_inFlightHead + index) % MaxInFlightSubmissions;
                if (_inFlightSerials[slot] > serial) break;
                var buffer = _inFlightBuffers[slot];
                var start = buffer.GpuStartTime();
                var end = buffer.GpuEndTime();
                line.Append($"{_inFlightSerials[slot]}@c{(_inFlightCommitTimes[slot] - commitTime) * 1000.0:F0}:s{SpanMs(commitTime, start)}-e{SpanMs(commitTime, end)}({SpanMs(start, end)}ms {_inFlightDescs[slot]}) ");
            }

            line.Append(']');
        }

        if (WaitBacklog && reason == MetalWaitReason.ReadRange)
        {
            line.Append($" reader=0x{SharpEmu.ShaderCompiler.Resources.MaterializingShader.Hash:X16} writers=[");
            var found = 0;
            for (var back = 1; back <= _recentWriters.Length && found < 3; back++)
            {
                var w = _recentWriters[(_recentWriterNext - back + _recentWriters.Length) % _recentWriters.Length];
                if (w.Desc is null || w.Start > _lastReadAddress || w.End <= _lastReadAddress) continue;
                // The write as it was recorded, from the word that was read.
                line.Append($"serial={w.Serial}:[-0x{_lastReadAddress - w.Start:X}..+0x{w.End - _lastReadAddress:X}):{w.Desc}; ");
                found++;
            }

            line.Append(']');
        }

        if (MetalV2Diagnostics.WaitTrace)
        {
            line.Append($" reader=0x{SharpEmu.ShaderCompiler.Resources.MaterializingShader.Hash:X16}");
        }

        if (MetalV2Diagnostics.WaitStack)
        {
            // The emulator frames that asked for the read, innermost first.
            line.Append(" stack=");
            var frames = new System.Diagnostics.StackTrace(1, false).GetFrames();
            var shown = 0;
            foreach (var frame in frames)
            {
                var method = frame.GetMethod();
                var type = method?.DeclaringType?.FullName;
                if (method is null || type is null || !type.StartsWith("SharpEmu.", StringComparison.Ordinal))
                {
                    continue;
                }

                line.Append(shown++ == 0 ? string.Empty : "<").Append(type[(type.LastIndexOf('.') + 1)..]).Append('.').Append(method.Name);
                if (shown == 14)
                {
                    break;
                }
            }
        }

        Console.Error.WriteLine(line.ToString());
    }

    /// <summary>Counts the time the worker spent with nothing runnable.</summary>
    public void NoteIdle(long ticks) => Interlocked.Add(ref _idleTicks, ticks);

    // A queue that has been idle schedules its next submission late. Measured on this
    // host: titles that commit two thousand buffers per two seconds see their
    // submissions start within a millisecond of the commit, while titles that commit
    // a hundred wait three hundred milliseconds and more for the driver to pick one
    // up (commit_to_kernel_ms), with the GPU running them in microseconds and only
    // one guest window resident. The presenter's own queue is busy throughout, so it
    // is the guest queue that goes cold, not the device.
    //
    // The worker commits an empty command buffer while it has nothing else to do, so
    // the queue it will submit the next frame on is never cold. The buffer carries no
    // work, no event signal and no completion handler.
    //
    // Off by default: measured on Octopath it fired only thirteen times per two
    // seconds, because the worker reaches its idle path at the blocked-retry interval
    // rather than every two milliseconds, and the completion latency did not move.
    // The switch keeps the experiment runnable without carrying it on every title.
    private static readonly bool KeepQueueWarm =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_KEEP_QUEUE_WARM") == "1";

    private const long KeepWarmIntervalMicroseconds = 2000;

    private long _lastCommitTimestamp;
    private long _keepWarmSubmissions;

    /// <summary>
    /// Reads whatever the GPU has finished and tells the command stream, so a wait on
    /// bytes the GPU wrote is retried as soon as the write lands rather than at the
    /// blocked-retry interval. The worker calls it before it parks.
    /// </summary>
    public void PollGpuCompletions()
    {
        DrainFinishedSubmissions();
        _encodeRing?.BeforePark();
    }

    /// <summary>Commits an empty command buffer when the queue has gone quiet.</summary>
    public void KeepQueueWarmIfIdle()
    {
        if (!KeepQueueWarm || !_commandBuffer.IsNull)
        {
            return;
        }

        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        var interval = KeepWarmIntervalMicroseconds * System.Diagnostics.Stopwatch.Frequency / 1_000_000;
        if (_lastCommitTimestamp != 0 && now - _lastCommitTimestamp < interval)
        {
            return;
        }

        _lastCommitTimestamp = now;
        var buffer = NewCommandBuffer(extra: true);
        if (buffer.IsNull)
        {
            return;
        }

        MetalMemoryTelemetry.CommandBuffers.Add();
        MetalMemoryTelemetry.Commits.Add();
        _commandBufferSlots.Track(buffer, _nextSerial, MetalCommandBufferKind.KeepWarm);
        buffer.Commit();
        _keepWarmSubmissions++;
    }

    /// <summary>
    /// Recorded work stores into this guest range; <paramref name="exact"/> keeps the write apart from those that touch it
    /// (<see cref="MetalGpuWriteRanges.Note"/>).
    /// </summary>
    public void NoteGuestMemoryWrite(ulong address, ulong size, MetalGpuWriteOrigin origin, bool exact = false)
    {
        // A command-processor transfer encoded now (COPY_DATA, DMA_DATA, a fill, a GDS or statistics copy into guest
        // memory) is a store a later label must not reach the CPU ahead of (CpuOrderedLabels). Shader stores keep the
        // label's cache action; held copies are tracked where they land (NoteHeldCopyWrite).
        if (origin is MetalGpuWriteOrigin.Fill or MetalGpuWriteOrigin.Copy)
        {
            _storesAwaitCpuBarrier = true;
        }

        NoteHeldCopyWrite(address, size, origin, exact);
    }

    // NoteGuestMemoryWrite for a copy recorded into the held list (or landed with it): the landing sets the CPU-order
    // flag for it, in stream order with the labels of its batch.
    private void NoteHeldCopyWrite(ulong address, ulong size, MetalGpuWriteOrigin origin, bool exact = false)
    {
        NoteCapCaptureWrite(address, size, origin);
        // Recorded after any pending command-processor bytes there, so it is what a read
        // of them has to see from now on, whenever it lands.
        using (var overlayScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.WriteNoteOverlays))
        {
            _cpOverlay.ForgetRecordedWrite(address, size);
            _labelOverlay.ForgetRecordedWrite(address, size);
        }

        NoteGuestMemoryWriteBeyondOverlays(address, size, origin, exact);
    }

    /// <summary>
    /// <see cref="NoteGuestMemoryWrite"/> without the two overlays, for a caller that has forgotten the
    /// bytes it wrote itself and notes a run that also spans bytes it did not write.
    /// </summary>
    public void NoteGuestMemoryWriteBeyondOverlays(ulong address, ulong size, MetalGpuWriteOrigin origin, bool exact = false)
    {
        using (var stagedScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.WriteNoteStaged))
        {
            _stagedStorageCopies?.Forget(address, size);
            _stagedRanges?.OnGpuWrite(address, size, origin);
            NoteLabelStagedReadsWrite(address, size);
        }

        if (origin is MetalGpuWriteOrigin.Fill or MetalGpuWriteOrigin.Copy or MetalGpuWriteOrigin.EndOfPipeLabel)
        {
            NoteHeapStreamWrite(address, size);
        }

        if (SharpEmu.HLE.GpuWriteRing.Enabled)
        {
            // Producer strings by reference: the transfer's label, or the draw/dispatch's kind and label.
            var transfer = origin is MetalGpuWriteOrigin.Fill or MetalGpuWriteOrigin.Copy or MetalGpuWriteOrigin.ImageWriteback;
            if (_ringValue is { } value && size <= sizeof(ulong))
            {
                SharpEmu.HLE.GpuWriteRing.RecordValue(
                    address, size, SubmissionSerial, MetalGpuWriteOrigins.RingKinds[(int)origin],
                    transfer ? _lastTransferLabel : _lastWorkKind, transfer ? null : _lastWorkLabel, value);
            }
            else
            {
                SharpEmu.HLE.GpuWriteRing.Record(
                    address, size, SubmissionSerial, MetalGpuWriteOrigins.RingKinds[(int)origin],
                    transfer ? _lastTransferLabel : _lastWorkKind, transfer ? null : _lastWorkLabel);
            }
        }

        if (_guard is not null && size != 0)
        {
            // A fill, copy or writeback has just been encoded, so the last transfer label
            // is its own; a shader store names the draw or dispatch that bound it.
            var producer = origin is MetalGpuWriteOrigin.Fill or MetalGpuWriteOrigin.Copy
                    or MetalGpuWriteOrigin.ImageWriteback
                ? $"{MetalGpuWriteOrigins.Names[(int)origin]} [{LastTransferDescription}]"
                : $"{MetalGpuWriteOrigins.Names[(int)origin]} [{LastWorkDescription}]";
            _guard.Capture(address, size, SubmissionSerial, producer);
        }

        if (ConservativeReads)
        {
            SupersedeAllKernelCopyChecks();
            _gpuWrites.NoteUnbounded(SubmissionSerial, _commandStream?.CurrentRegionVersion ?? 0);
            _cpOverlay.Clear();
            _labelOverlay.Clear();
            return;
        }

        using var rangesScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.WriteNoteRanges);
        var serial = SubmissionSerial;
        if (WaitBacklog)
        {
            _recentWriters[_recentWriterNext] = (address, address + size, serial, $"{origin} {LastWorkDescription}");
            _recentWriterNext = (_recentWriterNext + 1) % _recentWriters.Length;
        }

        var sequence = _gpuWrites.Note(address, size, serial, origin, exact);
        if (ReadTraced(address, Math.Max(size, 1)))
        {
            TraceRecordedWrite(address, size, origin, serial);
        }

        NotePendingCopyDestination(address, size, origin, serial, sequence);
        NoteKernelCopyCheckWrite(address, size, origin, serial, sequence);
        NoteFencedWrite(address, size);
    }

    // SHARPEMU_METAL_V2_WAIT_ORIGINS=1: every host read that waited, counted by the write record
    // it waited for (an unbounded one by the program that made it) and the program whose
    // resources were being read (0: a command-processor read), printed with each PERF window.
    private static readonly bool WaitOrigins =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_WAIT_ORIGINS") == "1";

    // SHARPEMU_METAL_V2_WAIT_BACKLOG=1 (diagnostic) lists, on each SLOW-WAIT, the submissions queued ahead of the waited one.
    private static readonly bool WaitBacklog =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_WAIT_BACKLOG") == "1";

    // Best effort: the newest noted writes (WAIT_BACKLOG only), searched for one covering a slow read's address.
    // A wait can be for a write this ring no longer holds or never saw by address, which prints as writers=[].
    private readonly (ulong Start, ulong End, ulong Serial, string Desc)[] _recentWriters = new (ulong, ulong, ulong, string)[WaitBacklog ? 1 << 19 : 0];
    // The next slot to write, always within the ring.
    private int _recentWriterNext;

    // By the write that was waited for, who read, and why the read was not made ahead of it (ConstantRefusal).
    private readonly Dictionary<string, (int Count, long Ticks, int Changed)> _waitOrigins = new(StringComparer.Ordinal);
    private string? _waitOrigin;

    // SHARPEMU_LOG_WAIT_STACKS=1 (with WAIT_ORIGINS, diagnostic): every read-range wait also counted by the managed
    // callers that made the read (the first frames past the read plumbing), with the time it waited; printed with
    // each PERF window as [METAL-V2][WAIT-STACKS]. A stack is captured per wait, so only for diagnosis.
    private static readonly bool WaitStacks =
        Environment.GetEnvironmentVariable("SHARPEMU_LOG_WAIT_STACKS") == "1";

    private readonly Dictionary<string, (int Count, long Ticks)> _waitStacks = new(StringComparer.Ordinal);

    private void NoteWaitStack(long ticks)
    {
        var trace = new System.Diagnostics.StackTrace(2, false);
        var parts = new List<string>(5);
        for (var index = 0; index < trace.FrameCount && parts.Count < 5; index++)
        {
            var method = trace.GetFrame(index)?.GetMethod();
            if (method is null)
            {
                continue;
            }

            var name = method.Name;
            if (parts.Count == 0 && (name.Contains("Wait", StringComparison.Ordinal) ||
                name.Contains("TryReadGuest", StringComparison.Ordinal) || name.StartsWith("Read", StringComparison.Ordinal) ||
                name.Contains("Partial", StringComparison.Ordinal)))
            {
                continue;
            }

            parts.Add($"{method.DeclaringType?.Name}.{name}");
        }

        var key = string.Join('>', parts);
        var current = _waitStacks.GetValueOrDefault(key);
        _waitStacks[key] = (current.Count + 1, current.Ticks + ticks);
    }

    private void PrintWaitStacks()
    {
        if (_waitStacks.Count == 0)
        {
            return;
        }

        var frequency = (double)System.Diagnostics.Stopwatch.Frequency;
        Console.Error.WriteLine($"[METAL-V2][WAIT-BYTES] changed={_waitBytesChanged} same={_waitBytesSame} records=[" +
            string.Join(' ', _waitRecordSizes.OrderByDescending(static pair => pair.Value.Same + pair.Value.Changed).Take(10)
                .Select(static pair => $"{pair.Key}={pair.Value.Same}/{pair.Value.Changed}")) + "]");
        _waitBytesChanged = 0;
        _waitBytesSame = 0;
        _waitRecordSizes.Clear();
        Console.Error.WriteLine("[METAL-V2][WAIT-STACKS] " + string.Join(" | ",
            _waitStacks.OrderByDescending(static pair => pair.Value.Ticks).Take(8)
                .Select(pair => string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"{pair.Value.Count}x/{pair.Value.Ticks * 1000 / frequency:F0}ms {pair.Key}"))));
        _waitStacks.Clear();
    }

    private ulong _unboundedProducer;
    private long _unboundedWaitsGpuWritable, _unboundedWaitsGpuReadOnly;

    private string TakeProtectedReads()
    {
        var reads = _gpuWrites.ProtectedReads;
        _gpuWrites.ProtectedReads = 0;
        return reads.ToString(System.Globalization.CultureInfo.InvariantCulture);
    }

    private static string FormatBackingKept()
    {
        var (releases, clears, bytes) = SharpEmu.HLE.GuestMemory.GuestBackingDiscardGuard.TakeKept();
        return $" backing_kept=(releases={releases},clears={clears},mb={bytes >> 20})";
    }

    /// <summary>Test probe: held overlay entries (owed command-processor stores memory does not hold yet).</summary>
    internal int HeldOverlayEntriesForTest => _cpOverlay.HeldCount;

    /// <summary>
    /// Recorded work stores into guest memory without a known destination. Only the
    /// paths that genuinely cannot name their range use this: it makes every later
    /// read of any address wait for the submission.
    /// </summary>
    public void NoteUnboundedGuestMemoryWrite()
    {
        // A command-processor store owed before this write lands first: the write may cover its bytes and must end up on
        // top, and the overlay keeps a held entry through the clear below, which would otherwise answer the store's bytes
        // over the shader's. The bind's caller has landed them before the preparation (LandOwedStoresBeforePreparation),
        // so there this is the one read of the pending count.
        LandAllCompletionStores();
        // The store may reach DCC metadata without re-arming a claim there.
        _imageCache.ForgetAllStandingDccClaims();
        SupersedeAllKernelCopyChecks();
        _gpuWrites.NoteUnbounded(SubmissionSerial, _commandStream?.CurrentRegionVersion ?? 0);
        _cpOverlay.Clear();
        _labelOverlay.Clear();
        ForgetLabelStagedReads();
    }

    bool IMetalImageCacheOwner.WaitForGpu() => FlushAndWaitForGpuLanded(MetalWaitReason.ImageCache);

    // The image cache asks per DCC slice per lookup, thousands of times a frame: the completed
    // serial's message send (CompletedSerial) made this 8% of Black Myth: Wukong's GPU worker, so
    // the hint answers first and the send only confirms a range something still covers.
    bool IMetalImageCacheOwner.HasPendingGpuWrite(ulong address, ulong size) =>
        _gpuWrites.MayCover(address, size) && PendingSerialHinted(address, size) != 0;

    // The same for every slice of a DCC scan in one walk of the records: Black Myth: Wukong's
    // 64-plane volumes asked once per plane, each asking walking every record twice (hint, then
    // send), 5% of its GPU worker. A slice the hint finds settled is settled, so the exact serial
    // is read only when the hint leaves something pending over the whole range.
    bool IMetalImageCacheOwner.MarkPendingGpuWrites(ulong address, ulong sliceSize, Span<bool> pending)
    {
        pending.Clear();
        var count = (ulong)pending.Length;
        if (sliceSize == 0 || count == 0)
        {
            return false;
        }

        if (sliceSize > (ulong.MaxValue - address) / count)
        {
            var wraps = false;
            for (var slice = 0; slice < pending.Length; slice++)
            {
                pending[slice] = ((IMetalImageCacheOwner)this).HasPendingGpuWrite(address + sliceSize * (ulong)slice, sliceSize);
                wraps |= pending[slice];
            }

            return wraps;
        }

        var size = sliceSize * count;
        if (!_gpuWrites.MayCover(address, size) ||
            (SerialHintEnabled && _gpuWrites.PendingSerial(address, size, CompletedSerialHint) == 0))
        {
            return false;
        }

        return _gpuWrites.MarkPending(address, sliceSize, CompletedSerial, pending);
    }

    // A guest thread waiting for a recorded writeback (MetalImageCache.WritebackFence.cs). The
    // GPU finishes a committed submission without the guest's help, so the one thing the wait
    // needs from the worker is the commit, asked for through the relay; it holds no lock the
    // worker takes, and the worker itself never waits here.
    bool IMetalImageCacheOwner.WaitForSubmissionOffWorker(ulong serial, int timeoutMilliseconds)
    {
        if (CompletedSerial >= serial)
        {
            return true;
        }

        if (_relay.IsGpuQueueThread)
        {
            return false;
        }

        if (serial >= Volatile.Read(ref _submissionSerial))
        {
            RequestCommitThrough(serial);
        }

        return _completions.WaitForSignalled(serial, timeoutMilliseconds);
    }

    bool IMetalImageCacheOwner.TryRunOnWorker(Action work) => !_relay.IsGpuQueueThread && _relay.TryPost(work);

    bool IMetalImageCacheOwner.IsWorkerThread => _relay.IsGpuQueueThread;

    bool IMetalImageCacheOwner.IsCompletionThread => _completions.IsCompletionThread;

    bool IMetalImageCacheOwner.CompletionWaitsEnded => _completions.WaitsCancelled || _completions.IsStopping;

    void IMetalImageCacheOwner.CommitRecorded()
    {
        if (!_commandBuffer.IsNull)
        {
            FlushCommandBuffer(MetalFlushCause.WaitUncommitted);
        }
    }

    private ulong _commitRequestedSerial;

    // One relay command per serial however many stores wait for it. A request that lost the exchange to one for an
    // older serial asks again: that one's commit does not cover it.
    private void RequestCommitThrough(ulong serial)
    {
        var requested = Volatile.Read(ref _commitRequestedSerial);
        while (requested < serial)
        {
            var seen = Interlocked.CompareExchange(ref _commitRequestedSerial, serial, requested);
            if (seen == requested)
            {
                _ = _relay.TryPost(_serviceCommitRequest ??= ServiceCommitRequest);
                return;
            }

            requested = seen;
        }
    }

    private Action? _serviceCommitRequest;

    // On the worker where it may commit: as a relay command between packets, and while it waits for a compile
    // (AwaitServingStores), which takes no relay command and can last seconds. The open buffer goes out when a thread
    // waits for its serial.
    private void ServiceCommitRequest()
    {
        if (!_commandBuffer.IsNull && _submissionSerial <= Volatile.Read(ref _commitRequestedSerial))
        {
            FlushCommandBuffer(MetalFlushCause.WaitUncommitted);
        }
    }

    void IMetalImageCacheOwner.FillGuestRange(ulong address, ulong size, uint value) =>
        FillGuestMemory(address, size, value, allowHost: false);

    void IMetalImageCacheOwner.NoteGuestWrite(ulong address, ulong size) =>
        NoteGuestMemoryWrite(address, size, MetalGpuWriteOrigin.ImageWriteback);

    // A fill or copy the host can do itself is one no GPU-owned image covers and no
    // recorded store is still writing. Doing it on the GPU instead is what makes the
    // command processor's own poll of the dword it just wrote wait for a whole
    // submission: measured on Quake, a four-byte fill followed by a WAIT_REG_MEM on
    // it cost 20 to 65 ms of host wait each, 150 times per two seconds.
    //
    // A packet-sized range stays on the host even while a command buffer is being
    // recorded. The command processor runs ahead of the GPU by design and the
    // interpreter already publishes its own label writes straight into guest memory,
    // so a dword of command memory is never what a recorded shader is reading.
    private const ulong MaxHostFillBytes = 64 * 1024;
    private const ulong MaxRecordingHostFillBytes = 4096;

    private static readonly bool HostFillsDisabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HOST_FILLS") == "0";

    private static readonly bool ClearFillsDisabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_CLEAR_FILLS") == "0";

    private bool CanWriteGuestOnHost(ulong address, ulong size)
    {
        var limit = _recordedCommands == 0 ? MaxHostFillBytes : MaxRecordingHostFillBytes;
        return !HostFillsDisabled && size <= limit &&
            // The GPU path writes through the window, which is mapped whatever the
            // guest's own protections say; the host path goes through guest memory and
            // would quietly write only the mapped prefix.
            _memory.CanRead(address, size) &&
            !_imageCache.HasGpuModifiedImageBytes(address, size) &&
            _gpuWrites.PendingSerial(address, size, CompletedSerial) == 0;
    }

    private bool TryFillGuestMemoryOnHost(ulong address, ulong size, uint value)
    {
        // Recorded work may still read a colour target's mask as it was before this fill (MetalImageCache.CmaskClears.cs).
        if (!CanWriteGuestOnHost(address, size) || _imageCache.OverlapsCmask(address, size))
        {
            return false;
        }

        WriteGuestPattern(address, size, value);
        SupersedeKernelCopyChecks(address, size);
        _cpOverlay.Forget(address, size);
        _labelOverlay.Forget(address, size);
        _imageCache.InvalidateMemory(address, size);
        _stagedStorageCopies?.Forget(address, size);
        _stagedRanges?.OnHostWrite(address, size);
        Interlocked.Increment(ref _hostFills);
        return true;
    }

    private long _hostFills;
    private long _gpuFills;
    private long _absorbedFills;
    private long _hostCopies;

    /// <summary>Fills a guest range with a repeating dword through its window.</summary>
    /// <remarks>
    /// <paramref name="allowHost"/> false leaves out the host fast path, which writes the
    /// bytes as parsed: a command-processor fill has to land in record order with labels.
    /// </remarks>
    public void FillGuestMemory(ulong address, ulong size, uint value, bool allowHost = true)
    {
        NoteWriteProvenance(address, size, value, 2);
        if (size == 0)
        {
            return;
        }

        // A command-processor store the CPU lands at completion, owed over these bytes, lands before the fill writes them.
        OrderAfterCompletionStores(address, size);

        if (allowHost && TryFillGuestMemoryOnHost(address, size, value))
        {
            return;
        }

        // A fill whose range is exactly one cached image is that image being cleared.
        // Writing its guest bytes instead costs the writeback of whatever the GPU had
        // put there, a retile of the fill and then a detile back into the texture on
        // the next bind — measured on Quake's menu as two of each per frame.
        if (!ClearFillsDisabled && _imageCache.TryClearImageFromBuffer(address, size, value))
        {
            Interlocked.Increment(ref _absorbedFills);
            return;
        }

        // Not backed: the managed path writes it, which is what a non-backed range
        // means on this backend (device-local allocations are all backed).
        if (!TryResolveFillPieces(address, size))
        {
            FillWithoutWindows(address, size, value, allowHost);
            return;
        }

        if (MetalImageCache.TransferTraceActive)
        {
            MetalImageCache.TraceTransferLine($"fill 0x{address:X}+0x{size:X} value=0x{value:X}");
        }

        // A stencil plane a pass still owes guest memory goes out before the fill (MetalImageCache.StencilPlaneWrites.cs).
        _imageCache.PublishUnderGpuWrite(address, size);
        // A label held for the commit over these bytes lands first, so the fill overwrites it in stream order.
        OrderAfterDeferredCopies(address, size, LabelLandCause.Transfer);
        if (!FillPiecesHold(address, size))
        {
            FillWithoutWindows(address, size, value, allowHost);
            return;
        }

        if (TryDeferFillToPassEnd(address, size, value) || TryFillInComputeEncoder(address, size, value))
        {
            NoteFillRecorded(address, size, value, allowHost);
            return;
        }

        var context = ((IMetalImageCacheOwner)this).BeginTransfer(MetalTransferCause.GuestFill);
        // The transfer commits what was recorded before it when that passed the staging budget.
        if (!FillPiecesHold(address, size))
        {
            FillWithoutWindows(address, size, value, allowHost);
            return;
        }

        var encoder = PassProfileEnabled
            ? PassProfileOpenEncoder(context.CommandBuffer, MetalProfiledEncoder.Blit, "GuestFill")
            : context.CommandBuffer.BlitEncoder();
        MetalMemoryTelemetry.BlitEncoders.Add();
        if (encoder.IsNull)
        {
            throw GpuFatal.Fatal("A Metal blit encoder could not be created for a guest fill.");
        }

        WaitForPreviousEncoder(encoder, render: false);
        try
        {
            foreach (var piece in _fillPieces)
            {
                if (piece.Range.IsValid)
                {
                    EncodeBlitFill(encoder, piece.Range.Buffer, piece.Range.Offset, piece.Range.Size, value);
                }
            }
        }
        finally
        {
            UpdateEncoderFence(encoder, render: false);
            encoder.EndEncoding();
        }

        if (((IMetalSubmissionContext)this).WantsEncodedLabels)
        {
            ((IMetalSubmissionContext)this).ProfileEncoded($"fill bytes=0x{size:X}");
        }

        NoteFillRecorded(address, size, value, allowHost);
    }

    // A fill of size bytes at buffer + offset, in an open blit encoder.
    private void EncodeBlitFill(MetalEncoder encoder, nint buffer, ulong offset, ulong size, uint value)
    {
        var bytes = (byte)value;
        if (value == bytes * 0x01010101u)
        {
            encoder.FillBuffer(
                buffer,
                new NsRange { Location = (nuint)offset, Length = (nuint)size },
                bytes);
            return;
        }

        // A non-uniform dword needs a pattern source; one ring page is enough
        // and the blit repeats it across the destination.
        var pattern = _guestMemory.Allocate(Math.Min(size, 64 * 1024), 256, out var span);
        var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(span);
        words.Fill(value);
        for (var written = 0UL; written < size;)
        {
            var chunk = Math.Min(pattern.Size, size - written);
            encoder.CopyBuffer(
                pattern.Buffer,
                (nuint)pattern.Offset,
                buffer,
                (nuint)(offset + written),
                (nuint)chunk);
            written += chunk;
        }
    }

    private void WriteGuestPattern(ulong address, ulong size, uint value)
    {
        _meshletCache?.OnHostWrite(address, size);
        SharpEmu.HLE.GpuWriteRing.Record(address, size, SubmissionSerial, "host-fill", "fill pattern");
        if (_guard is null)
        {
            WriteGuestPatternCore(address, size, value);
            return;
        }

        var watch = _guard.Begin(address, size, $"host-fill value=0x{value:X8}");
        try
        {
            WriteGuestPatternCore(address, size, value);
        }
        finally
        {
            _guard.End(watch);
        }
    }

    private void WriteGuestPatternCore(ulong address, ulong size, uint value)
    {
        Span<byte> chunk = stackalloc byte[4096];
        var words = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(chunk);
        words.Fill(value);
        for (var written = 0UL; written < size;)
        {
            var count = (int)Math.Min((ulong)chunk.Length, size - written);
            if (!StoreGuest(address + written, chunk[..count]))
            {
                break;
            }

            written += (ulong)count;
        }
    }

    /// <summary>Copies guest bytes on the GPU through the windows.</summary>
    /// <remarks>
    /// <paramref name="allowHost"/> false leaves out the host fast path, which copies the
    /// bytes as parsed: a command-processor copy has to land in record order with labels.
    /// </remarks>
    public void CopyGuestMemory(ulong destination, ulong source, ulong size, bool allowHost = true)
    {
        NoteWriteProvenance(destination, size, source, 3);
        if (size == 0)
        {
            return;
        }

        // A command-processor store the CPU lands at completion is in the source before any path below reads it, and one
        // owed over the destination lands before the copy writes it, not over the copy afterwards.
        OrderAfterCompletionStores(source, size);
        OrderAfterCompletionStores(destination, size);

        if (SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled && _overlapProbe!.Owes(source, size))
        {
            // SHARPEMU_FRAME_OVERLAP_PROBE=1: the source is a publication still queued, so the copy is one
            // too, made behind it in stream order. It runs on the completion thread, so it copies raw guest
            // memory (what the publication before it wrote) and touches nothing the worker owns.
            _overlapProbe.NoteQueuedCopy();
            QueueCompletion(() =>
            {
                CopyQueuedPublication(destination, source, size);
                _imageCache.InvalidateMemory(destination, size);
            }, probeRange: (destination, (int)Math.Min(size, int.MaxValue)));
            return;
        }

        if (!TryResolveCopyPieces(destination, source, size))
        {
            CopyWithoutWindows(destination, source, size, allowHost);
            return;
        }

        // A packet-sized copy the host can do itself costs nothing and records no GPU
        // write, so the poll that usually follows it does not wait for a submission.
        // Not when recorded work still writes the source: the host would have to read it,
        // which waits for that work (a DMA of a count or a query result the GPU produced).
        if (allowHost && CanWriteGuestOnHost(destination, size) && !HostCopyWouldWait(source, size) &&
            !_imageCache.OverlapsCmask(destination, size))
        {
            CopyGuestBytesOnHost(destination, source, size);
            _imageCache.InvalidateMemory(destination, size);
            _stagedStorageCopies?.Forget(destination, size);
            _stagedRanges?.OnHostWrite(destination, size);
            Interlocked.Increment(ref _hostCopies);
            return;
        }

        if (SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled &&
            (_imageCache.HasGpuModifiedImageBytes(source, size) || PendingSerialHinted(source, size) != 0))
        {
            // SHARPEMU_FRAME_OVERLAP_PROBE=1: the GPU still produces what this copy reads.
            _overlapProbe!.Refuse(SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapRefusal.CopyFromGpu, source);
        }

        FlushGpuWrites(source, size, MetalWritebackCause.GuestCopy);
        _imageCache.PublishUnderGpuWrite(destination, size);
        // A label held for the commit over the source or the destination lands first, as a boundary used to land it.
        OrderAfterDeferredCopies(source, size, LabelLandCause.Transfer);
        OrderAfterDeferredCopies(destination, size, LabelLandCause.Transfer);
        if (!CopyPiecesHold(destination, source, size))
        {
            CopyWithoutWindows(destination, source, size, allowHost);
            return;
        }

        // Whatever writes the source is recorded by now, so its bytes are the ones the copy will read, or are not known yet.
        var captured = CaptureCopySource(destination, source, size);
        if (TryCopyInComputeEncoder(destination, source, size))
        {
            NoteCopyRecorded(destination, size, in captured);
            return;
        }

        var context = ((IMetalImageCacheOwner)this).BeginTransfer(MetalTransferCause.GuestCopy);
        // The transfer commits what was recorded before it when that passed the staging budget.
        if (!CopyPiecesHold(destination, source, size))
        {
            CopyWithoutWindows(destination, source, size, allowHost);
            return;
        }

        var encoder = PassProfileEnabled
            ? PassProfileOpenEncoder(context.CommandBuffer, MetalProfiledEncoder.Blit, "GuestCopy")
            : context.CommandBuffer.BlitEncoder();
        MetalMemoryTelemetry.BlitEncoders.Add();
        if (encoder.IsNull)
        {
            throw GpuFatal.Fatal("A Metal blit encoder could not be created for a guest copy.");
        }

        WaitForPreviousEncoder(encoder, render: false);
        try
        {
            foreach (var piece in _copyPieces)
            {
                encoder.CopyBuffer(
                    piece.Origin.Buffer,
                    (nuint)piece.Origin.Offset,
                    piece.Target.Buffer,
                    (nuint)piece.Target.Offset,
                    (nuint)piece.Size);
            }
        }
        finally
        {
            UpdateEncoderFence(encoder, render: false);
            encoder.EndEncoding();
        }

        if (context.WantsEncodedLabels)
        {
            context.ProfileEncoded($"copy bytes=0x{size:X}");
        }

        NoteCopyRecorded(destination, size, in captured);
    }

    // SHARPEMU_METAL_V2_HOST_COPY_PENDING_SOURCE=1 copies on the host even when recorded work
    // still writes the source, which waits for that work, as before.
    private static readonly bool HostCopyOfPendingSource =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_HOST_COPY_PENDING_SOURCE") == "1";

    private long _hostCopiesDeclined;

    // Whether reading the source of a copy on the host would wait for the GPU. The blit that runs
    // instead reads it where the copy sits in the stream, after the work that writes it, which is
    // the order the guest asked for; the destination it writes is a recorded write like any other.
    private bool HostCopyWouldWait(ulong source, ulong size)
    {
        if (HostCopyOfPendingSource ||
            (!_gpuWrites.MayCover(source, size) && !_imageCache.MayOwn(source, size)))
        {
            return false;
        }

        var wait = _imageCache.HasGpuModifiedImageBytes(source, size) || PendingSerialHinted(source, size) != 0;
        if (wait)
        {
            Interlocked.Increment(ref _hostCopiesDeclined);
        }

        return wait;
    }

    private void CopyGuestBytesOnHost(ulong destination, ulong source, ulong size)
    {
        _meshletCache?.OnHostWrite(destination, size);
        SupersedeKernelCopyChecks(destination, size);
        _cpOverlay.Forget(destination, size);
        _labelOverlay.Forget(destination, size);
        SharpEmu.HLE.GpuWriteRing.Record(destination, size, SubmissionSerial, "host-copy",
            SharpEmu.HLE.GpuWriteRing.Enabled ? $"from=0x{source:X16}" : null);
        if (_guard is null)
        {
            CopyGuestBytesOnHostCore(destination, source, size);
            return;
        }

        var watch = _guard.Begin(destination, size, $"host-copy from=0x{source:X16}");
        try
        {
            CopyGuestBytesOnHostCore(destination, source, size);
        }
        finally
        {
            _guard.End(watch);
        }
    }

    // SHARPEMU_FRAME_OVERLAP_PROBE=1 only: a copy of a queued publication, from the completion thread.
    private void CopyQueuedPublication(ulong destination, ulong source, ulong size)
    {
        var buffer = System.Buffers.ArrayPool<byte>.Shared.Rent((int)Math.Min(size, 64 * 1024));
        try
        {
            for (var copied = 0UL; copied < size;)
            {
                var count = (int)Math.Min((ulong)buffer.Length, size - copied);
                var span = buffer.AsSpan(0, count);
                if (!_memory.TryRead(source + copied, span) || !StoreGuest(destination + copied, span))
                {
                    MetalV2Diagnostics.WarnOnce("overlap-probe-copy",
                        $"[OVERLAP-PROBE] a queued copy could not copy guest memory: destination=0x{destination:X16} " +
                        $"source=0x{source:X16} size=0x{size:X}.");
                    break;
                }

                copied += (ulong)count;
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private void CopyGuestBytesOnHostCore(ulong destination, ulong source, ulong size)
    {
        var buffer = System.Buffers.ArrayPool<byte>.Shared.Rent((int)Math.Min(size, 64 * 1024));
        try
        {
            for (var copied = 0UL; copied < size;)
            {
                var count = (int)Math.Min((ulong)buffer.Length, size - copied);
                var span = buffer.AsSpan(0, count);
                if (!TryReadGuest(source + copied, span) || !StoreGuest(destination + copied, span))
                {
                    break;
                }

                copied += (ulong)count;
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    /// <summary>Publishes every GPU-owned image byte in the range into guest memory.</summary>
    public void FlushGpuWrites(ulong address, ulong size, MetalWritebackCause cause, bool written = false) =>
        _imageCache.FlushGpuWrites(address, size, cause, written);

    public void RunPendingOperations() => _relay.RunPendingCommands();

    public void SetDebugInformation(
        RecordedOperation operation,
        ulong submitId,
        uint argument0,
        uint argument1,
        uint argument2,
        uint argument3,
        ulong argument4)
    {
        if (!MetalV2Diagnostics.Verbose)
        {
            return;
        }

        MetalV2Diagnostics.Trace(
            $"{operation} submit={submitId} args=({argument0},{argument1},{argument2},{argument3}) address=0x{argument4:X16}");
    }

    public string DescribeGuestRead(ulong address, ulong size) => _memory.DescribeReadRange(address, size);

    public bool TryReadGuest(ulong address, Span<byte> destination) => ReadGuest(address, destination, wait: true);

    /// <summary>
    /// <see cref="TryReadGuest"/> without its waits for the GPU: the same bytes, or false where it would have waited.
    /// </summary>
    public bool TryReadGuestIfLanded(ulong address, Span<byte> destination) => ReadGuest(address, destination, wait: false);

    private bool ReadGuest(ulong address, Span<byte> destination, bool wait)
    {
        if (destination.IsEmpty)
        {
            return true;
        }

        if (OnCommandThread)
        {
            return ReadOnCommandThread(address, destination, wait);
        }

        // A parse-time read (a packet operand, the words a recognised fill or copy kernel is decoded from) comes after a
        // command-processor store into its bytes that the host lands at completion (CompletionLandedWriteSceneTests.AWordCopy...).
        // The wait commits and waits on the worker only; another thread's read (a flip, a test) reads memory as it is.
        if (_relay.IsGpuQueueThread)
        {
            if (!wait && Volatile.Read(ref _imageCache.PendingCompletionStores) != 0 && CompletionStoresMayOverlap(address, (ulong)destination.Length))
            {
                return false;
            }

            OrderAfterCompletionStores(address, (ulong)destination.Length);
        }

        // A read of bytes an image the GPU drew into owns comes after the draws deferred before it.
        // Command memory is read packet by packet, so the rest is not drained for: a deferred draw
        // records no write anywhere else that the read would wait for (an operand read drains).
        if (_translation is { HasPendingDraws: true } && _imageCache.MayOwn(address, (ulong)destination.Length) &&
            _imageCache.HasGpuModifiedImageBytes(address, (ulong)destination.Length))
        {
            DrainDraws();
        }

        if (_cpOverlay.Count != 0)
        {
            // Bytes a command-processor write still owes are read as written, the way the
            // command processor reads its own writes: no wait for the GPU, which for a
            // write still waiting for the open pass to end would be a wait on itself.
            switch (OverlayCoverage(address, (ulong)destination.Length))
            {
                case MetalOverlayCoverage.Full:
                    _cpOverlay.Apply(address, destination);
                    Interlocked.Increment(ref _overlayReads);
                    NotePendingAnswer(address, destination.Length);
                    return true;
                case MetalOverlayCoverage.Partial:
                    if (!TryReadGuestCore(address, destination, wait))
                    {
                        return false;
                    }

                    _cpOverlay.Apply(address, destination);
                    Interlocked.Increment(ref _overlayReads);
                    NotePendingAnswer(address, destination.Length);
                    return true;
            }
        }

        return TryReadGuestCore(address, destination, wait);
    }

    private long _overlayReads;
    private Func<ulong>? _completedSerialReader;

    /// <summary>Parse-time reads answered from pending command-processor bytes.</summary>
    public long TakeOverlayReads() => Interlocked.Exchange(ref _overlayReads, 0);

    // How much of a range pending command-processor bytes answer for. An image the GPU has
    // drawn into since owns its bytes, and only its writeback can say what they are.
    private MetalOverlayCoverage OverlayCoverage(ulong address, ulong size)
    {
        var coverage = OverlayCoverageHinted(address, size);
        if (coverage == MetalOverlayCoverage.Full &&
            _imageCache.MayOwn(address, size) && _imageCache.HasGpuModifiedImageBytes(address, size))
        {
            return MetalOverlayCoverage.Partial;
        }

        return coverage;
    }

    private bool TryReadGuestCore(ulong address, Span<byte> destination, bool wait = true)
    {
        // Guest memory is the GPU's memory, so a read only has to wait for work that
        // may still be writing these bytes: an image that owns them, or a recorded
        // store into them. Without that test every command-memory read would stall.
        var size = (ulong)destination.Length;
        // The command stream reads a packet out of guest memory for every packet it
        // runs, and almost none of them land anywhere the GPU has written. Two
        // comparisons answer that, and skipping the full test keeps a message send
        // and two range scans off the per-packet path.
        if (!_gpuWrites.MayCover(address, size) && !_imageCache.MayOwn(address, size) && !_imageCache.HasStaleHtile(address, size))
        {
            return _memory.TryRead(address, destination);
        }

        if (TryReadThroughPendingCopy(address, destination))
        {
            NotePendingAnswer(address, destination.Length);
            return true;
        }

        if (!wait && OwesGuestBytes(address, size))
        {
            return false;
        }

        if (SharpEmu.HLE.Diagnostics.LiveSwitches.ConstantReads.Value == ConstantReadsAheadMode && TryReadConstantsAhead(address, destination))
        {
            return true;
        }

        WaitForGuestBytes(address, size);
        return _memory.TryRead(address, destination);
    }

    // Whether WaitForGuestBytes would wait, by the tests it makes.
    private bool OwesGuestBytes(ulong address, ulong size) =>
        _imageCache.HasGpuModifiedImageBytes(address, size) || _imageCache.HasStaleHtile(address, size) || PendingSerialHinted(address, size, HostRead) != 0;

    public void SynchronizeShaderCode(ulong address, ulong size)
    {
        if (_concurrentAssumptions is { } assumptions)
        {
            SynchronizeShaderCodeConcurrent(address, size, assumptions);
            return;
        }

        if (size != 0 && (_gpuWrites.MayCover(address, size) || _imageCache.MayOwn(address, size)))
        {
            WaitForGuestBytes(address, size);
        }
    }

    // SHARPEMU_METAL_V2_SPECULATIVE_WAITS=1 lets work done ahead of need (the pipeline look-ahead's
    // program preparation, GpuFatal.IsSpeculative) wait for the GPU like the stream does.
    private static readonly bool SpeculativeWaits =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_SPECULATIVE_WAITS") == "1";

    private long _speculativeWaitsAbandoned;

    // Work done ahead of need reads registers and memory the stream has not reached: bytes the GPU
    // is still writing there may not even be the ones the stream will read, and the stream reads
    // them itself when it gets there. So that work is abandoned (as a fatal condition in it is)
    // instead of the worker waiting for the GPU on its behalf. Nothing has been recorded or waited
    // for when this throws, so the stream's own read later sees exactly what it saw before.
    private void AbandonSpeculativeWait(ulong address, ulong size)
    {
        if (SpeculativeWaits || !SharpEmu.Libs.Gpu.Scheduling.GpuFatal.IsSpeculative)
        {
            return;
        }

        Interlocked.Increment(ref _speculativeWaitsAbandoned);
        throw new SharpEmu.Libs.Gpu.Scheduling.GpuFatal.AbandonedWorkException(
            $"A read ahead of the stream would wait for the GPU: address=0x{address:X16} size=0x{size:X}.");
    }

    // Lands every recorded write into the range: an image's writeback, or a store or copy. A read may stop at a write
    // fence inside the submission. wholeSubmission waits it out: a store the CPU makes over the bytes next must also stay
    // behind what a failed submission's completion writes again (MetalRenderHost.LabelReplay.cs).
    private void WaitForGuestBytes(ulong address, ulong size, bool wholeSubmission = false)
    {
        _lastReadAddress = address;
        _lastReadSize = size;
        // HTile words of rendered depth are generated on the GPU before they are read (MetalImageCache.Htile.cs).
        if (_imageCache.HasGpuModifiedImageBytes(address, size) || _imageCache.HasStaleHtile(address, size))
        {
            AbandonSpeculativeWait(address, size);
            NoteHostReadWait(address, size, image: true);
            // The writeback is recorded into the buffer being built, so this one has
            // to be committed before the bytes can be read.
            FlushGpuWrites(address, size, MetalWritebackCause.HostRead);
            if (!FlushAndWaitForGpuLanded(MetalWaitReason.ReadImage))
            {
                throw RefuseUnlandedRead(address, size, _previousSerial, "an image's writeback");
            }

            return;
        }

        // The serial hint first: reading the completed serial is a message send, and almost every
        // read here (register tables, operands) finds nothing pending at all.
        var pending = PendingSerialHinted(address, size, wholeSubmission ? MetalHostRead.Commands : HostRead);
        if (pending != 0)
        {
            AbandonSpeculativeWait(address, size);
            // Constants of the program being resolved, in memory only programs known to leave it alone could have stored to.
            var constantBlock = !wholeSubmission && EnterConstantBlock(address, size);
            if (constantBlock && (pending = PendingSerialHinted(address, size, MetalHostRead.Program)) == 0)
            {
                _constantReadsApart++;
                return;
            }

            if (size <= SmallReadWaitBytes || WaitOrigins)
            {
                ReportSmallReadWaitSite(address, size);
            }

            NoteObservedRead(address, size);
            NoteHostReadWait(address, size, image: false);
            // SHARPEMU_LOG_WAIT_STACKS: the bytes as they were before the wait, to tell after it whether the write it
            // waited for changed them (racy by nature: the GPU may already have stored them; a diagnostic only).
            Span<byte> before = WaitStacks && size is > 0 and <= 256 ? stackalloc byte[(int)size] : default;
            var haveBefore = !before.IsEmpty && _memory.TryRead(address, before);
            var match = _gpuWrites.LastMatch;
            var constants = !wholeSubmission && BeginConstantReadAudit(address, size);
            var commands = WatchCommandWait(address, size) | (constantBlock && WatchConstantWait(address, size));
            var behindApart = _gpuWrites.HasApart(CompletedSerial) ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
            if (wholeSubmission || !TryWaitForWriteFence(address, size, pending))
            {
                var landed = !_commandBuffer.IsNull && pending >= _submissionSerial
                    ? FlushAndWaitForGpuLanded(MetalWaitReason.ReadRange)
                    : WaitForCommittedSerial(pending, MetalWaitReason.ReadRange);
                if (!landed)
                {
                    throw RefuseUnlandedRead(address, size, pending, "a recorded write");
                }
            }

            if (constants)
            {
                AuditConstantRead(address, size);
            }

            if (commands)
            {
                CheckCommandBlocks();
            }

            if (behindApart != 0)
            {
                NoteWaitBehindApart(address, size, behindApart);
            }

            ReportCapsAfterWait();
            if (haveBefore)
            {
                NoteWaitChange(address, before, match);
            }
        }
    }

    private long _unlandedReadsRefused;

    /// <summary>Reads refused because the wait for the write they needed returned before the GPU made it (a stop).</summary>
    internal long UnlandedReadsRefused => Interlocked.Read(ref _unlandedReadsRefused);

    // A read waited for bytes the GPU still owes and the wait returned before the GPU wrote them: the host is stopping (the
    // presenter cancelled the worker's waits, or the teardown ran out of time; nothing else cuts a wait short). Memory as it
    // is holds the bytes from before the write, so the read is refused rather than answered with them: the slice that
    // asked ends here (the stopping worker ends it anyway), and nothing it would have recorded or stored from those bytes
    // happens. Counted, and the first per host is a line.
    private SharpEmu.Libs.Gpu.Scheduling.UnlandedReadException RefuseUnlandedRead(ulong address, ulong size, ulong serial, string owed) =>
        RefuseUnlanded(
            $"A read of guest bytes {owed} still owes was refused: the wait for it returned before the GPU wrote them " +
            $"(the GPU host is stopping): read=0x{address:X16}+0x{size:X} serial={serial} completed={CompletedSerial} " +
            $"cancelled={_completions.WaitsCancelled}.");

    // The same for a wait that everything after it takes as the GPU having finished (SynchronizeGpu: the data share read
    // after it, a label published after the work it reports).
    // what: the host state the GPU had not finished either (an occlusion counter bank or batch), named in the line.
    private SharpEmu.Libs.Gpu.Scheduling.UnlandedReadException RefuseUnlandedSynchronize(MetalWaitReason reason, string? what = null) =>
        RefuseUnlanded(
            $"A wait for the GPU to finish its work was cut short (the GPU host is stopping), and what follows it would " +
            $"act on bytes the GPU has not written: reason={reason}{(what is null ? "" : " for=" + what)} " +
            $"committed={_previousSerial} completed={CompletedSerial} cancelled={_completions.WaitsCancelled}.");

    private SharpEmu.Libs.Gpu.Scheduling.UnlandedReadException RefuseUnlanded(string message)
    {
        if (Interlocked.Increment(ref _unlandedReadsRefused) == 1)
        {
            Console.Error.WriteLine($"[METAL-V2][INFO] {message} Later ones are counted only (UnlandedReadsRefused).");
        }

        return new SharpEmu.Libs.Gpu.Scheduling.UnlandedReadException(message);
    }

    // SHARPEMU_LOG_WAIT_STACKS: read-range waits by whether the waited-for write changed the bytes, and by the size of the
    // write record that made the read wait (log2 bytes), printed with [METAL-V2][WAIT-STACKS].
    private long _waitBytesChanged, _waitBytesSame;
    private readonly Dictionary<string, (int Same, int Changed)> _waitRecordSizes = new(StringComparer.Ordinal);

    private void NoteWaitChange(ulong address, ReadOnlySpan<byte> before, (ulong Start, ulong End, ulong Serial, MetalGpuWriteOrigin Origin) match)
    {
        Span<byte> after = stackalloc byte[before.Length];
        if (!_memory.TryRead(address, after))
        {
            return;
        }

        var changed = !before.SequenceEqual(after);
        if (changed)
        {
            _waitBytesChanged++;
            if (_waitOrigin is { } waited && _waitOrigins.TryGetValue(waited, out var origin))
            {
                _waitOrigins[waited] = origin with { Changed = origin.Changed + 1 };
            }
        }
        else
        {
            _waitBytesSame++;
        }

        var span = match.End > match.Start ? match.End - match.Start : 0;
        var key = $"{match.Origin}:2^{(span == 0 ? 0 : 63 - System.Numerics.BitOperations.LeadingZeroCount(span))}";
        var current = _waitRecordSizes.GetValueOrDefault(key);
        _waitRecordSizes[key] = changed ? (current.Same, current.Changed + 1) : (current.Same + 1, current.Changed);
    }

    // Diagnostics (SHARPEMU_PREFETCH_DRAW_LOOKAHEAD=census): the last host reads that waited, an image's writeback
    // (image) or a recorded write landing (range), with when; DescribeGuestRangeForDiagnostics names those over a range.
    private readonly (ulong Address, ulong Size, bool Image, long At)[] _hostReadWaits = new (ulong, ulong, bool, long)[64];
    private int _hostReadWaitNext;

    private void NoteHostReadWait(ulong address, ulong size, bool image)
    {
        if (SharpEmu.Libs.Gpu.Rendering.ParallelProgramPrefetch.DrawLookahead !=
            SharpEmu.Libs.Gpu.Rendering.ParallelProgramPrefetch.DrawLookaheadMode.Census)
        {
            return;
        }

        lock (_hostReadWaits)
        {
            _hostReadWaits[_hostReadWaitNext++ & (_hostReadWaits.Length - 1)] =
                (address, size, image, System.Diagnostics.Stopwatch.GetTimestamp());
        }
    }

    public string DescribeGuestRangeForDiagnostics(ulong address, ulong size)
    {
        Span<byte> backing = stackalloc byte[sizeof(uint)];
        var raw = _backing.TryReadBacking(address, backing)
            ? System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(backing).ToString("X8", System.Globalization.CultureInfo.InvariantCulture)
            : "unreadable";
        var waits = new List<string>();
        var now = System.Diagnostics.Stopwatch.GetTimestamp();
        lock (_hostReadWaits)
        {
            foreach (var wait in _hostReadWaits)
            {
                if (wait.Size != 0 && wait.Address < address + size && address < wait.Address + wait.Size)
                {
                    waits.Add(FormattableString.Invariant(
                        $"{(wait.Image ? "image" : "range")}@0x{wait.Address:X}+0x{wait.Size:X} {(now - wait.At) * 1_000_000 / System.Diagnostics.Stopwatch.Frequency}us_ago"));
                }
            }
        }

        var owner = ConcurrentOwnerForDiagnostics(address, size);
        Func<ulong> serial = SignaledSerial;
        return $"owner={owner} queued={PendingCommandWriteHoldsForDiagnostics(address, size)} " +
            FormattableString.Invariant($"gpu_write_pending={IsGpuWritePendingForDiagnostics(address, size)} ") +
            FormattableString.Invariant($"cp_cover={(_cpOverlay.Count == 0 ? "-" : _cpOverlay.Coverage(address, size, serial).ToString())} ") +
            FormattableString.Invariant($"label_cover={(_labelOverlay.Count == 0 ? "-" : _labelOverlay.Coverage(address, size, serial).ToString())} ") +
            FormattableString.Invariant($"backing_w0={raw} gpu_writes_may_cover={_gpuWrites.MayCover(address, size)} ") +
            FormattableString.Invariant($"cp_overlay={_cpOverlay.Count} label_overlay={_labelOverlay.Count} ") +
            $"images=[{_imageCache.DescribeRangeOwners(address, size)}] host_read_waits=[{string.Join(" | ", waits)}]";
    }

    // A read this small that waits for the GPU is a command-processor operand (an indirect
    // draw's arguments, a count, a predicate) rather than data; each distinct reader is
    // named once, with its callers, so the stall can be traced to the packet that asked.
    // With SHARPEMU_METAL_V2_WAIT_ORIGINS=1 the readers of data are named as well.
    private const ulong SmallReadWaitBytes = 0x14;
    private const int MaxSmallReadWaitSites = 64;
    private const int SmallReadWaitCallers = 10;
    private readonly HashSet<string> _smallReadWaitSites = new(StringComparer.Ordinal);

    // The programs whose reads were looked at, and how many of the stream's own were. Looking up the callers costs more than most
    // of these reads wait (a write fence may have passed already), and one program's resolution always reads the same way.
    private readonly HashSet<ulong> _smallReadWaitPrograms = [];
    private long _smallReadWaitsOfStream;

    internal bool LooksAtSmallReadWait()
    {
        var program = SharpEmu.ShaderCompiler.Resources.MaterializingShader.Hash;
        return program != 0 ? _smallReadWaitPrograms.Add(program) : ++_smallReadWaitsOfStream <= 256 || _smallReadWaitsOfStream % 64 == 0;
    }

    private void ReportSmallReadWaitSite(ulong address, ulong size)
    {
        if (_smallReadWaitSites.Count >= MaxSmallReadWaitSites || !LooksAtSmallReadWait())
        {
            return;
        }

        // The first frame past this host's and the interpreter's read helpers says who read, the next ones for what. They
        // stand in one line: a stack trace under it was taken for an exception.
        var site = string.Empty;
        var callers = new System.Text.StringBuilder();
        var named = 0;
        foreach (var frame in new System.Diagnostics.StackTrace(1, false).GetFrames())
        {
            var method = frame.GetMethod();
            var type = method?.DeclaringType;
            if (method is null || type is null || (named == 0 &&
                (type == typeof(MetalRenderHost) ||
                 method.Name.StartsWith("Read", StringComparison.Ordinal) ||
                 method.Name.StartsWith("TryRead", StringComparison.Ordinal))))
            {
                continue;
            }

            if (named == 0)
            {
                site = $"{type.FullName}.{method.Name}";
                if (_smallReadWaitSites.Contains(site))
                {
                    return;
                }
            }

            callers.Append(named == 0 ? string.Empty : " < ").Append(type.Name).Append('.').Append(method.Name);
            if (++named == SmallReadWaitCallers)
            {
                break;
            }
        }

        if (!_smallReadWaitSites.Add(site))
        {
            return;
        }

        Console.Error.WriteLine(
            $"[METAL-V2][INFO] A guest read waited for the GPU to write its bytes (named once per reader): " +
            $"read=0x{address:X16}+0x{size:X} by={callers}.");
    }

    /// <summary>
    /// Reads the bytes a wait packet polls without waiting for the GPU to write them.
    /// </summary>
    /// <remarks>
    /// An end-of-pipe label the GPU writes is a recorded write like any other, so an
    /// ordinary read of it waits for the submission: on Superliminal that was eight hundred
    /// waits and a second of worker time per two-second window, because the command
    /// processor polls the labels it just queued. The hardware's command processor does not
    /// wait either — it reads memory, and the value arrives when the GPU gets there. What
    /// the host must do is commit the work that will write the bytes, so that the poll has
    /// something to wait for; the compare then suspends the submission, and the completion
    /// of that submission wakes it.
    /// </remarks>
    // SHARPEMU_METAL_V2_POLL_WITHOUT_WAIT=0 makes a poll an ordinary read again, which
    // waits for the GPU on the worker thread. For telling the two apart when a title
    // misbehaves.
    private static readonly bool PollWithoutWaiting =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_POLL_WITHOUT_WAIT") != "0";

    // SHARPEMU_METAL_V2_POLL_TRACE=1 names every address a wait packet polls and what it
    // found there, which is the other half of the end-of-pipe trace.
    private static readonly bool PollTrace =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_POLL_TRACE") == "1";

    public bool TryReadGuestWaitOperand(ulong address, Span<byte> destination, bool commitPendingWrite)
    {
        if (destination.IsEmpty)
        {
            return true;
        }

        if (OnCommandThread)
        {
            return ReadWaitOperandOnCommandThread(address, destination, commitPendingWrite);
        }

        // A label queued behind deferred draws is the one bytes a poll may wait for; anything
        // else polled is read with them still queued.
        if (!QueuedWorkLeaves(address, (ulong)destination.Length))
        {
            DrainDraws();
        }

        if (!PollWithoutWaiting)
        {
            return TryReadGuest(address, destination);
        }

        if (_cpOverlay.Count != 0 && OverlayCoverage(address, (ulong)destination.Length) == MetalOverlayCoverage.Full)
        {
            // The poll reads bytes this host has yet to land as written: nothing to commit.
            _cpOverlay.Apply(address, destination);
            Interlocked.Increment(ref _overlayReads);
            NotePendingAnswer(address, destination.Length);
            return true;
        }

        if (PollTrace)
        {
            var read = _memory.TryRead(address, destination);
            var polled = destination.Length >= sizeof(ulong)
                ? System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(destination)
                : System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(destination);
            Console.Error.WriteLine(
                $"[METAL-V2][POLL] address=0x{address:X16} bytes={destination.Length} value=0x{polled:X} " +
                $"pending={_gpuWrites.PendingSerial(address, (ulong)destination.Length, CompletedSerial)} " +
                $"submission={_submissionSerial} completed={CompletedSerial} read={read}");
        }

        var size = (ulong)destination.Length;
        if (_imageCache.MayOwn(address, size) && _imageCache.HasGpuModifiedImageBytes(address, size))
        {
            // An image owns these bytes, and its writeback has to be read back through the
            // ordinary path before anything can be said about them.
            return TryReadGuest(address, destination);
        }

        if (commitPendingWrite && !_commandBuffer.IsNull &&
            ((_gpuWrites.MayCover(address, size) &&
              _gpuWrites.PendingSerial(address, size, CompletedSerial) >= _submissionSerial) ||
             (_lazyLabelRanges.Count != 0 && CoversLazyLabel(address, size))))
        {
            // The write is still in the buffer being recorded: commit it, do not wait. The
            // commit is per poll, which is the cost of this design — deferring it to the
            // worker's next park was measured slower, because the park follows immediately
            // anyway and the extra scheduler turn only adds latency to the wake.
            Interlocked.Increment(ref _pollFlushes);
            FlushCommandBuffer(MetalFlushCause.Poll);
        }

        if (!_memory.TryRead(address, destination))
        {
            return false;
        }

        // Part of the range may still be owed by a command-processor write.
        ApplyPendingCommandProcessorBytes(address, destination);
        return true;
    }

    /// <summary>
    /// A command-processor operand (a predicate, a COND_EXEC or COND_WRITE compare, a
    /// branch compare, an index-attributes record) that recorded work still owes: the work
    /// is committed and a wake is queued for its completion, and the interpreter parks the
    /// submission on the bytes instead of this thread waiting for the GPU.
    /// </summary>
    /// <remarks>
    /// Bytes an image owns are not answered here: their writeback is a read-back the
    /// ordinary read path performs, and it is the only path that knows how.
    /// </remarks>
    public bool CommitPendingOperandWrite(ulong address, ulong size)
    {
        if (OnCommandThread)
        {
            var committed = false;
            RunTagged(() => committed = CommitPendingOperandWrite(address, size));
            return committed;
        }

        DrainDraws();
        if (size == 0 || !PollWithoutWaiting)
        {
            return false;
        }

        if (_cpOverlay.Count != 0 && OverlayCoverage(address, size) == MetalOverlayCoverage.Full)
        {
            return false;
        }

        if (_imageCache.MayOwn(address, size) && _imageCache.HasGpuModifiedImageBytes(address, size))
        {
            return false;
        }

        var serial = _gpuWrites.MayCover(address, size) ? _gpuWrites.PendingSerial(address, size, CompletedSerial) : 0;
        var lazy = _lazyLabelRanges.Count != 0 && CoversLazyLabel(address, size);
        if (serial == 0 && !lazy)
        {
            return false;
        }

        // A lazy label rides the buffer being recorded, so it lands with that serial.
        var wake = lazy ? Math.Max(serial, _submissionSerial) : serial;
        if (!_commandBuffer.IsNull && wake >= _submissionSerial)
        {
            Interlocked.Increment(ref _pollFlushes);
            FlushCommandBuffer(MetalFlushCause.Poll);
        }

        QueueOperandWake(wake);
        return true;
    }

    /// <summary>
    /// A COND_EXEC flag a recorded shader still owes, taken as zero (ConditionalExecuteSpeculation):
    /// only bytes the GPU writes through a storage binding, not ones a command-processor write, a
    /// label or an image owns; they are checked when the work that writes them completes.
    /// </summary>
    public bool TryTakeOwedOperandAsZero(ulong address, ulong size)
    {
        if (OnCommandThread)
        {
            var taken = false;
            RunTagged(() => taken = TryTakeOwedOperandAsZero(address, size));
            return taken;
        }

        DrainDraws();
        if (size is 0 or > sizeof(ulong) || !PollWithoutWaiting ||
            (_cpOverlay.Count != 0 && OverlayCoverage(address, size) != MetalOverlayCoverage.None) ||
            (_lazyLabelRanges.Count != 0 && CoversLazyLabel(address, size)) ||
            (_imageCache.MayOwn(address, size) && _imageCache.HasGpuModifiedImageBytes(address, size)))
        {
            return false;
        }

        var serial = _gpuWrites.MayCover(address, size) ? _gpuWrites.PendingSerial(address, size, CompletedSerial) : 0;
        if (serial == 0)
        {
            return false;
        }

        _completions.Enqueue(serial, () =>
        {
            Span<byte> bytes = stackalloc byte[sizeof(ulong)];
            var value = _memory.TryRead(address, bytes[..(int)size])
                ? System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(bytes)
                : 0u;
            SharpEmu.Libs.Gpu.GpuCommands.ConditionalExecuteSpeculation.Verify(address, value);
        });
        return true;
    }

    // The completion that lands an operand is the only thing that knows it has; the worker
    // reports completions when it next flushes, which is never while every head is parked.
    private void QueueOperandWake(ulong serial)
    {
        if (serial == 0 || _operandWakeSerial >= serial)
        {
            return;
        }

        _operandWakeSerial = serial;
        _completions.Enqueue(serial, () => _commandStream?.NotifyCompletedGpuTick(serial));
    }

    private ulong _operandWakeSerial;
    private long _pollFlushes;
    private long _scheduledLabelSubmissions;
    private long _transientCommits;

    // What the budget commits found lent, rings and staging apart, since the last report.
    private long _transientCommitRingBytes;
    private long _transientCommitStagingBytes;

    // The shared memory a submission borrows while it is recorded - the upload rings
    // that carry a range no window serves, a staged storage copy or a transient
    // binding, and the staging a transfer detiles or writes back through - returns to
    // its pool only when that command buffer has completed. A buffer that keeps
    // recording therefore holds every ring and slab it touched, and each pool grows by
    // one more. Silent Hill's loading moves a gigabyte a second through the rings and
    // reloads 4K surfaces that alias each other on every use; while every poll
    // committed the buffer, the rings and slabs returned within a few draws, and once
    // polls stopped committing one command buffer took the ring pool from 128 MB to
    // 9.9 GB in eight seconds (310 rings) before the memory limit ended the run.
    // Committing at a budget hands the GPU the work early, which is all a commit is:
    // copies and detiles of this size take the GPU well under a millisecond, and the
    // pools then see their memory back. The budget is a handful of the largest
    // surfaces, because every commit costs the open pass a store and a reload of its
    // attachments. It scales with the machine's memory - 1/64 of it, between 256 MB and 1 GB,
    // two budgets at most in flight - because a small one is a commit storm of its own: Black
    // Myth: Wukong stages ~4.5 GB of scattered storage buffers per 2 s window, and at 256 MB
    // it committed ~50 times a window, ending the open pass each time and waiting for the GPU
    // on the throttle below for 13% of the worker's time. At 1 GB (64 GB of memory) it commits
    // once in 80 s: in-game 5.9 -> 7.1 fps, the cinematic's army 4.3 -> 5.6, the ring pool's peak
    // 1.15 -> 1.44 GB. SHARPEMU_METAL_V2_TRANSIENT_COMMIT_MB overrides it, for measuring.
    private const ulong MinimumTransientCommitBytes = 256UL * 1024 * 1024;
    private const ulong MaximumTransientCommitBytes = 1024UL * 1024 * 1024;

    internal static ulong DefaultTransientCommitBytes(ulong physicalBytes) =>
        Math.Clamp(physicalBytes / 64, MinimumTransientCommitBytes, MaximumTransientCommitBytes);

    internal ulong TransientCommitBytes { get; set; } =
        ulong.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_TRANSIENT_COMMIT_MB"), out var megabytes) &&
        megabytes != 0
            ? megabytes * 1024 * 1024
            : DefaultTransientCommitBytes(MetalHostMemory.Physical);

    /// <summary>The staging pool the transfers draw on; tests lend from it directly.</summary>
    internal MetalTiler? StagingTiler => (_transfer as MetalImageTransfer)?.Tiler;

    /// <summary>The ring and staging memory the pools have lent to the submission being recorded.</summary>
    internal ulong RecordingTransientBytes
    {
        get
        {
            if (_commandBuffer.IsNull)
            {
                return 0;
            }

            var staging = _transfer is MetalImageTransfer { Tiler: var tiler } && tiler.RecordingSerial == _submissionSerial
                ? tiler.RecordingBytes
                : 0;
            return staging + _guestMemory.RecordingBytes;
        }
    }

    /// <summary>Commits the recording command buffer when the memory lent to it passed the budget.</summary>
    private void CommitIfTransientOverBudget()
    {
        if (_commandBuffer.IsNull || RecordingTransientBytes < TransientCommitBytes)
        {
            return;
        }

        Interlocked.Increment(ref _transientCommits);
        var ringBytes = _guestMemory.RecordingBytes;
        Interlocked.Add(ref _transientCommitRingBytes, (long)ringBytes);
        Interlocked.Add(ref _transientCommitStagingBytes, (long)(RecordingTransientBytes - ringBytes));
        var committed = FlushCommandBuffer(PassEndCause.Transfer);
        // A commit hands the memory back only once the GPU has run the buffer, and
        // nothing else stopped the worker from recording the next budget meanwhile. In
        // Silent Hill's first level the GPU ran seconds behind while 4K surfaces were
        // reloaded on every use: 81 budget commits in under eight seconds, one completion,
        // and the staging pool went from 0.2 to 6.5 GB, past any memory limit. So at most
        // two budgets are in flight: before recording a third, the worker waits for the
        // GPU to finish the commit before this one, which keeps the GPU fed with the one
        // just committed.
        var previous = _previousTransientCommitSerial;
        _previousTransientCommitSerial = committed;
        if (previous != 0 && CompletedSerial < previous)
        {
            WaitForCommittedSerial(previous, MetalWaitReason.Other);
        }
    }

    private ulong _previousTransientCommitSerial;

    private string StagedRangeCounters()
    {
        if (_stagedRanges is not { } cache)
        {
            return string.Empty;
        }

        var c = cache.TakeCounters();
        var g = cache.Gauges();
        return $" staged_hits={c.Hits} staged_misses={c.Misses} staged_bytes={c.Bytes} " +
            $"staged_invalid_fault={c.Fault} staged_invalid_precise={c.Precise} staged_invalid_host={c.Host} " +
            $"staged_invalid_gpu={c.Gpu} staged_invalid_unmap={c.Unmap} staged_evictions={c.Evictions} " +
            $"staged_cache_mb={cache.CacheBytes / (1024 * 1024)} staged_entries={g.Entries} staged_watched={g.Watched} " +
            $"staged_dirty={g.Dirty} staged_stale={g.Stale} staged_unwatched_current={g.UnwatchedCurrent} " +
            $"staged_verify_checks={c.VerifyChecks} staged_verify_mismatches={c.VerifyMismatches}";
    }

    /// <summary>Commits the transient budget asked for so rings and slabs could return.</summary>
    public long TakeTransientCommits() => Interlocked.Exchange(ref _transientCommits, 0);

    // SHARPEMU_METAL_V2_SCHEDULE_LABELS=0 leaves a label-carrying submission to the
    // driver's own pace, which is what every title did before labels were honest.
    private static readonly bool ScheduleLabelSubmissions =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_SCHEDULE_LABELS") != "0";

    // How long since the previous commit makes this queue a quiet one.
    private static readonly long QuietQueueTicks = System.Diagnostics.Stopwatch.Frequency / 250;

    // Started by the first nudge: most titles never need one.
    private MetalScheduleNudge? _scheduleNudge;

    /// <summary>Label submissions the driver was asked to schedule at once.</summary>
    public long TakeScheduledLabelSubmissions() => Interlocked.Exchange(ref _scheduledLabelSubmissions, 0);

    /// <summary>Commits a wait packet asked for so the bytes it polls can change.</summary>
    public long TakePollFlushes() => Interlocked.Exchange(ref _pollFlushes, 0);

    // The part of the range that is mapped from its start; an unmapped start is fatal
    // because the executor cannot bind it.
    public ulong ClampMappedSize(ulong address, ulong size)
    {
        return TryClampMappedSize(address, size, out var mapped)
            ? mapped
            : throw Fatal($"The buffer range starts in unmapped memory: address=0x{address:X16} size=0x{size:X16}.");
    }

    // ClampMappedSize for a range that may start in unmapped memory: false then, and for a range that is none. The range
    // is asked about once, whichever answer it gets.
    private bool TryClampMappedSize(ulong address, ulong size, out ulong mapped)
    {
        using var phaseScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.MappedSizeClamp);
        mapped = 0;
        if (address == 0 || size == 0 || size > ulong.MaxValue - address)
        {
            return false;
        }

        if (IsMappedWhole(address, size))
        {
            mapped = NoteReplayClamp(address, size, size);
            return true;
        }

        if (!_memory.CanRead(address, 1))
        {
            return false;
        }

        mapped = NoteReplayClamp(address, size, MappedPrefix(address, size));
        return true;
    }

    // An index range is asked about before the draw binds anything, so it takes no part in the replay capture, and one that
    // starts in unmapped memory fetches nothing instead of ending the session.
    public ulong ClampMappedIndexSize(ulong address, ulong size)
    {
        if (address == 0 || size == 0 || size > ulong.MaxValue - address)
        {
            return 0;
        }

        return IsMappedWhole(address, size) ? size : _memory.CanRead(address, 1) ? MappedPrefix(address, size) : 0;
    }

    // The mapped bytes from an address that is mapped, of a range that is not mapped whole.
    private ulong MappedPrefix(ulong address, ulong size)
    {
        var clamped = 1UL;
        var rejected = size;
        while (rejected - clamped > 1)
        {
            var candidate = clamped + ((rejected - clamped) / 2);
            if (_memory.CanRead(address, candidate))
            {
                clamped = candidate;
            }
            else
            {
                rejected = candidate;
            }
        }

        return clamped;
    }

    public BufferBinding NullBuffer => new((ulong)_guestMemory.NullBuffer, 0);

    // SHARPEMU_TRACE_RING_BINDINGS=<lo>-<hi> (hex, diagnostic): each buffer binding over that range after flip 300, with
    // the host buffer and offset it resolved to and whether that is guest memory in place, for telling whether a
    // writer and a later reader of the same guest bytes in one command buffer see one copy.
    private static readonly (ulong Low, ulong High) TracedRingRange = ParseTracedRingRange(
        Environment.GetEnvironmentVariable("SHARPEMU_TRACE_RING_BINDINGS"));
    private int _tracedRingBindings;

    private static (ulong, ulong) ParseTracedRingRange(string? text)
    {
        var parts = (text ?? string.Empty).Split('-');
        return parts.Length == 2 &&
            ulong.TryParse(parts[0], System.Globalization.NumberStyles.HexNumber, null, out var low) &&
            ulong.TryParse(parts[1], System.Globalization.NumberStyles.HexNumber, null, out var high)
            ? (low, high)
            : (0, 0);
    }

    private void TraceRingBinding(ulong address, ulong size, bool isWritten, MetalGuestRange range)
    {
        if (TracedRingRange.High == 0 || _flips < 300 || address >= TracedRingRange.High || address + size <= TracedRingRange.Low ||
            _tracedRingBindings++ > 4000)
            return;
        Console.Error.WriteLine(
            $"[METAL-V2][RING-BINDING] flip={_flips} serial={SubmissionSerial} {(isWritten ? "write" : "read")} addr=0x{address:X} size=0x{size:X} " +
            $"buffer=0x{(ulong)range.Buffer:X} offset=0x{range.Offset:X} inplace={_guestMemory.IsInPlace(range)}");
    }

    public BufferBinding ObtainBuffer(ulong address, ulong size, bool isWritten)
    {
        // A read the binding before it answered, while that answer stands (MetalRenderHost.ReadBindingMemo.cs).
        if (!isWritten && TryReadBindingMemo(address, size, computeStage: false, out var memo))
        {
            if (ReadBindingMemoVerify)
            {
                VerifyReadBinding(address, size, computeStage: false, MetalWritebackCause.BufferBinding, memo);
            }

            return NoteReplayObtain(address, size, isWritten, new BufferBinding((ulong)memo.Buffer, memo.Offset));
        }

        var memoStamp = !isWritten && ReadBindingMemoEnabled ? ReadBindingStamp() : default;
        // A buffer binding sees guest memory, so any image that owns these bytes
        // publishes them first; a written binding also invalidates those images.
        OrderAfterCompletionStores(address, size);
        var flushFoundImage = _imageCache.FlushGpuWrites(address, size, MetalWritebackCause.BufferBinding, isWritten);
        // A read takes the storage path: its window, a guest view, or a staged copy that
        // holds the GPU's writes still in flight in this command buffer - whole, however
        // large, up to the largest window.
        var inPlaceAlias = 0UL;
        MetalWindowPartition.Window? inPlaceWindow = null;
        _storageBindHash = 0;
        var range = isWritten
            ? _guestMemory.Resolve(address, size, whole: true)
            : ResolveStorageBuffer(address, size, written: false, computeStage: false, out inPlaceAlias, out inPlaceWindow);

        if (!range.IsValid)
        {
            return NoteReplayObtain(address, size, isWritten, NullBuffer);
        }

        if (!isWritten && ReadBindingMemoEnabled)
        {
            StoreReadBinding(address, size, computeStage: false, memoStamp, flushFoundImage, inPlaceAlias, inPlaceWindow, range);
        }

        TraceRingBinding(address, size, isWritten, range);
        _slotTrap?.NoteBinding(
            isWritten ? "binding(write)" : "binding(read)",
            address, size, (ulong)range.Buffer, range.Offset, range.GpuAddress);
        if (isWritten)
        {
            _imageCache.InvalidateMemoryFromGpu(address, size);
            NoteGuestMemoryWrite(address, size, MetalGpuWriteOrigin.WrittenBinding);
        }

        return NoteReplayObtain(address, size, isWritten, new BufferBinding((ulong)range.Buffer, range.Offset));
    }

    public BufferBinding UploadTransient(ReadOnlySpan<byte> data, uint alignment)
    {
        var range = _guestMemory.Allocate((ulong)data.Length, Math.Max(alignment, 16), out var span);
        data.CopyTo(span);
        return new BufferBinding((ulong)range.Buffer, range.Offset);
    }

    public bool TryGetImageFormatProperties(
        GpuFormat format,
        GpuImageType type,
        GpuImageTiling tiling,
        GpuImageUsage usage,
        GpuImageCreateFlags flags,
        out GpuImageFormatProperties properties)
    {
        _ = type;
        _ = tiling;
        _ = usage;
        _ = flags;
        properties = new GpuImageFormatProperties
        {
            MaxExtent = new GpuExtent3D(MaxFramebufferDimension, MaxFramebufferDimension, 2048),
            MaxMipLevels = ImageDescription.MaxLevels,
            MaxArrayLayers = 2048,
            SampleCounts = GpuSampleCount.Count1Bit | GpuSampleCount.Count2Bit | GpuSampleCount.Count4Bit |
                GpuSampleCount.Count8Bit,
            MaxResourceSize = 1UL << 32,
        };
        return MetalV2Formats.IsSupported(format);
    }

    public (long Draws, double DrawMs, long Pipelines, long ShaderCompilations) ReadAndResetPerfCounters()
    {
        var draws = Interlocked.Exchange(ref _drawCount, 0);
        // The live totals (LiveCounters) count these draws too: the periodic line no longer sees them.
        Interlocked.Add(ref _liveDrawsReadElsewhere, draws);
        var ticks = Interlocked.Exchange(ref _drawTicks, 0);
        var pipelines = Interlocked.Exchange(ref _pipelineCreations, 0);
        var compilations = Interlocked.Exchange(ref _shaderCompilations, 0);
        return (draws, ticks * 1000.0 / System.Diagnostics.Stopwatch.Frequency, pipelines, compilations);
    }

    public void CountShaderCompilation() => Interlocked.Increment(ref _shaderCompilations);

    /// <summary>
    /// One periodic line of host counters. The compact form is always printed; the
    /// render-pass breakdown and the completion timings that found the residency-set
    /// stall follow it under SHARPEMU_METAL_V2_TRACE=1.
    /// </summary>
    public void ReportCounters() => ReportCounters(now: false);

    /// <summary><see cref="ReportCounters()"/>, without waiting for its two seconds to pass when <paramref name="now"/> is
    /// set: a bench reads the counters of exactly the frames it measured. Worker thread only.</summary>
    internal void ReportCounters(bool now)
    {
        var time = System.Diagnostics.Stopwatch.GetTimestamp();
        if (_statsTimestamp == 0)
        {
            _statsTimestamp = time;
            return;
        }

        if (!now && time - _statsTimestamp < 2 * System.Diagnostics.Stopwatch.Frequency)
        {
            return;
        }

        var seconds = (time - _statsTimestamp) / (double)System.Diagnostics.Stopwatch.Frequency;
        _statsTimestamp = time;
        // Read every submission that has finished since the last report, so the GPU
        // time below covers them all and not only the one that happened to be done.
        DrainFinishedSubmissions();
        var draws = Interlocked.Exchange(ref _drawCount, 0);
        var drawTicks = Interlocked.Exchange(ref _drawTicks, 0);
        var flushes = Interlocked.Exchange(ref _flushes, 0);
        var flushBy = string.Join(' ', Enum.GetValues<MetalFlushCause>()
            .Select(why => $"{why.ToString().ToLowerInvariant()}={Interlocked.Exchange(ref _flushCauses[(int)why], 0)}"));
        var passes = Interlocked.Exchange(ref _renderPasses, 0);
        var gpuBusyMs = _gpuBusySeconds * 1000.0;
        var gpuBusySamples = _gpuBusySamples;
        var kernelMs = _kernelSeconds * 1000.0;
        var scheduleMs = _scheduleGapSeconds * 1000.0;
        var unsampled = _unsampledSubmissions;
        _gpuBusySeconds = 0;
        _gpuBusySamples = 0;
        _kernelSeconds = 0;
        _scheduleGapSeconds = 0;
        _unsampledSubmissions = 0;
        var waits = Interlocked.Exchange(ref _gpuWaits, 0);
        var partial = Interlocked.Exchange(ref _partialWaits, 0);
        var waitTicks = Interlocked.Exchange(ref _gpuWaitTicks, 0);
        var idleTicks = Interlocked.Exchange(ref _idleTicks, 0);
        NoteLiveCounters(draws, idleTicks, waitTicks, gpuBusyMs);

        var pipelines = Interlocked.Exchange(ref _pipelineCreations, 0);
        var pipelineMs = Interlocked.Exchange(ref _pipelineTicks, 0) * 1000.0 /
            System.Diagnostics.Stopwatch.Frequency;
        var compiles = TakeCompilerCounters();
        var libraryWaitTicks = Interlocked.Exchange(ref _libraryWaitTicks, 0);
        var libraryWaitPrewarmTicks = Interlocked.Exchange(ref _libraryWaitPrewarmTicks, 0);
        var scheduler = MetalCompileScheduler.Shared.TakeCounters();
        var failed = Interlocked.Exchange(ref _failedSubmissions, 0);
        var (completions, completionMs) = TakeCompletionLatency();
        var (created, uploads, writebacks, evictions) = _imageCache.Counters;
        var culture = System.Globalization.CultureInfo.InvariantCulture;
        var frequency = System.Diagnostics.Stopwatch.Frequency;
        var (loadsElided, loadElidedBytes) = TakeElidedLoads();
        var (positionsFetched, positionsUnknown) = TakeFetchedPositions();
        var (refreshesSkipped, refreshSkippedBytes) = _imageCache.TakeSkippedRefreshes();
        var (pageWatches, pageWatchPeak) = _imageCache.TakePageWatchCounters();
        Console.Error.WriteLine(
            $"[METAL-V2][PERF] seconds={seconds.ToString("F2", culture)} submissions={_submissionsStarted} " +
            // Colour loads a full-screen first draw made dead (MetalPassLoads).
            $"load_elided={loadsElided} load_elided_mb={(loadElidedBytes / (1024.0 * 1024.0)).ToString("F1", culture)} " +
            // Full-screen candidates whose corners were read from guest memory first, and those that could not be.
            $"positions_fetched={positionsFetched} positions_unknown={positionsUnknown} " +
            // Uploads of CPU-written targets a pass cleared or overwrote whole (DeferredRefresh).
            $"refresh_skipped={refreshesSkipped} refresh_skipped_mb={(refreshSkippedBytes / (1024.0 * 1024.0)).ToString("F1", culture)} " +
            // Slices are what the queue actually ran: a submission that suspends is
            // re-queued and re-run, so slices far above guest submissions is retry churn,
            // not the guest sending more work.
            $"guest_submissions={CommandStream.SubmissionsStarted} slices={CommandStream.SlicesRun} " +
            $"ring_follows={SharpEmu.Libs.Gpu.GpuCommands.GpuStreamDiagnostics.RingFollows} ring_suspends={SharpEmu.Libs.Gpu.GpuCommands.GpuStreamDiagnostics.RingSuspends} " +
            (SharpEmu.Libs.Gpu.GpuCommands.GpuStreamDiagnostics.DcbHashEnabled
                ? $"dcbhash_checks={SharpEmu.Libs.Gpu.GpuCommands.GpuStreamDiagnostics.HashChecks} dcbhash_mismatches={SharpEmu.Libs.Gpu.GpuCommands.GpuStreamDiagnostics.HashMismatches} "
                : string.Empty) +
            SharpEmu.HLE.Diagnostics.DiagDelay.FormatCounters(_delayReport) +
            $"draws={draws} passes={passes} mixed_depth_passes={TakeMixedDepthPasses()} mixed_depth_kept={TakeMixedDepthKept()} mixed_depth_fills={TakeMixedDepthFills()} {TakeMixedColorReport()} {TakeKeptColorReport()} flushes={flushes} flush_by=[{flushBy}] flush_deferred={TakeDeferredStreamFlushes()} stream_by=[{TakeStreamCommitReasons()}] slice_flushes_uncounted={TakeSliceFlushesNotCounted()} empty_slice_flushes={Interlocked.Exchange(ref _emptySliceFlushes, 0)} label_events={FormatLabelEventCounts()} " +
            // Page-guard write watches held, and the most one page reached (the guard fails past 127).
            $"page_watches={pageWatches} page_watch_peak={pageWatchPeak} " +
            $"draw_ms={(drawTicks * 1000.0 / frequency).ToString("F1", culture)} " +
            $"gpu_busy_ms={gpuBusyMs.ToString("F1", culture)} " +
            $"gpu_n={gpuBusySamples} gpu_unsampled={unsampled} " +
            $"kernel_ms={kernelMs.ToString("F1", culture)} " +
            $"schedule_ms={scheduleMs.ToString("F1", culture)} " +
            $"completions={completions} completion_ms={completionMs.ToString("F1", culture)} " +
            $"host_waits={waits} partial_waits={partial} " +
            $"host_wait_ms={(waitTicks * 1000.0 / frequency).ToString("F1", culture)} " +
            $"idle_ms={(idleTicks * 1000.0 / frequency).ToString("F0", culture)} pipelines={pipelines} " +
            $"pipeline_ms={pipelineMs.ToString("F1", culture)} " +
            $"library_ms={(Interlocked.Exchange(ref _libraryTicks, 0) * 1000.0 / frequency).ToString("F1", culture)} " +
            $"library_wait_ms={(libraryWaitTicks * 1000.0 / frequency).ToString("F1", culture)} " +
            // What the worker blocked on: a runtime miss's own compile, a compile the prewarm
            // had in the driver for the same source, and of the misses, those that compiled
            // beside prewarm compiles; how many waits and how many it compiled itself.
            $"library_wait_miss_ms={((libraryWaitTicks - libraryWaitPrewarmTicks) * 1000.0 / frequency).ToString("F1", culture)} " +
            $"library_wait_prewarm_ms={(libraryWaitPrewarmTicks * 1000.0 / frequency).ToString("F1", culture)} " +
            $"library_wait_contended_ms={(Interlocked.Exchange(ref _libraryWaitContendedTicks, 0) * 1000.0 / frequency).ToString("F1", culture)} " +
            $"library_waits={Interlocked.Exchange(ref _libraryWaits, 0)} library_inline={Interlocked.Exchange(ref _libraryInlineCompiles, 0)} " +
            // Prewarm threads held back for the game, compiles the starvation limit let
            // through, and prewarm compiles in the driver now.
            $"prewarm_held_ms={scheduler.HeldMilliseconds.ToString("F0", culture)} prewarm_trickle={scheduler.Trickled} " +
            $"prewarm_inflight={MetalCompileScheduler.Shared.PrewarmInFlight} " +
            $"compiles={compiles.Started}/{compiles.Finished} compile_waits={compiles.Deduped} " +
            $"compile_ms={compiles.Milliseconds.ToString("F1", culture)} compiling={PipelinesCompiling} " +
            // Descriptors the binary archive refused since the start (each logged once as
            // "could not be archived"): a field Metal validates there but not at creation.
            $"archive_refused={MetalBinaryArchive.AddsRefused} " +
            // Segment writes the archiver failed whole, by how they were saved, and what was not.
            $"segments_rewritten_fresh={MetalBinaryArchive.CurrentSegmentRecovery.RewrittenFresh} " +
            $"segments_written_in_pieces={MetalBinaryArchive.CurrentSegmentRecovery.WrittenInPieces} " +
            $"segments_lost={MetalBinaryArchive.CurrentSegmentRecovery.SegmentsLost} " +
            $"pipelines_lost={MetalBinaryArchive.CurrentSegmentRecovery.PipelinesLost} " +
            // Draws left out while their pipeline compiled, pipelines the worker waited for
            // (a miss it compiled itself, or a draw that could not be left out), and compiles
            // queued or running on the compiler threads now.
            $"draws_skipped_compiling={Interlocked.Exchange(ref _drawsSkippedCompiling, 0)} " +
            // Calls that returned at once because their caller's linked program lacked the callee (MarkedCalls), and
            // calls no link resolved at all.
            $"call_marks={TakeMarkedCalls()} unlinked_calls={UnlinkedCalls} " +
            $"leave_out=[{FormatLeaveOutCounters()}] " +
            // Heap records marked, resolved and why the rest read null; the record scan; views grown on demand.
            $"{TakeHeapReport()} " +
            // Pipelines specialized for a draw's buffer words, and the draws on them (FormatBufferWordCounters).
            $"buffer_words=[{FormatBufferWordCounters()}] " +
            $"geometry_primitive_id_pipelines={GeometryPrimitiveIdPipelines} " +
            $"buffer_words_compute=[{FormatBufferWordComputeCounters()}] " +
            $"pipeline_waits_blocking={Interlocked.Exchange(ref _pipelineWaitsBlocking, 0)} " +
            // How long the worker waited for pipelines, graphics and compute (library_wait_ms is the same for libraries),
            // and the pipelines of queued draws it started meanwhile (MetalRenderHost.PipelinesAhead).
            $"pipeline_wait_ms={TakePipelineWaitMilliseconds().ToString("F1", culture)} " +
            // Those waits by what was waited for (PipelineWaitSplit).
            $"pipeline_wait_by=[{_pipelineWaitsBy.Take()}] " +
            $"pipelines_ahead=[{FormatPipelinesAheadCounters()}] " +
            $"async_compiles_inflight={PipelinesCompiling} " +
            // Garbage collections in the window and what they paused (MetalRenderHost.GcCounters.cs).
            $"gc=[{FormatGcCounters()}] " +
            // Keeping the bindless heap's views current (MetalRenderHost.BindlessHeap.cs, MakeHeapRegionCurrent).
            $"heap_views=[{FormatHeapPassCounters()}] " +
            // Read-aheads of the dispatches after one waiting on its pipeline, the dispatches
            // whose pipelines they asked for, and their time on the worker.
            $"lookahead=[{FormatLookaheadCounters()}] " +
            // Programs resolved ahead of their draws (ParallelResolve): resolved, abandoned, taken,
            // refused when taken, and how long the worker waited for them.
            $"prefetch=[{FormatPrefetchCounters()}] " +
            // The command thread's synchronous calls and their wait, its wait for room in the queue, and its items.
            $"cthread=[{FormatCommandThreadCounters()}] " +
            // Draws whose shared depth clamp reached outside [0, 1], which Metal cannot honour (SetDynamicState), and
            // the refusals of the new shared render state Metal lacks so far (MetalRenderHost.Unported.cs).
            $"unhonoured_depth_clamps={UnhonouredDepthClamps} {FormatUnportedCounters()} " +
            (NativeOcclusionEnabled ? $"occlusion=[dumps={_oqDumps} reductions={_oqReductions} buffers={_oqBatches.Count} budget_waits={_oqBudgetWaits} unused_passes={_oqUnusedPasses} initialized_slots={_oqInitializedSlots}] " : string.Empty) +
            // Sampled bindings the texture memo answered, those whose stamp failed between the preparation
            // and the bind, lookups made in full, results memoised, and entries held.
            $"texture_memo=({TakeTextureMemoCounters()}) {FormatGraphicsBindingCounters()} " +
            // Read-only bindings answered from the one before (hits), looked up and not (misses), kept, and checked
            // against the full path under =verify; then how often a draw's binding inputs repeat (bind_shape).
            $"{TakeReadBindingCounters()} " +
            // Modules and pipeline states resident against made, and what the bound released.
            $"{DescribeShaderCache()} " +
            $"images={_imageCache.ImageCount} image_mb={_imageCache.TotalUsedMemory / (1024 * 1024)} " +
            // Shared (CPU-visible) memory the transfer staging and the upload rings hold.
            $"{DescribeStagingWindow()} " +
            // The device's whole allocation by class, the in-flight bound and GPU memory failures.
            $"{DescribeGpuMemoryWindow()} " +
            // The worker's waits for a free command buffer: cb_limit (MetalRenderHost.CommandBufferLimit.cs).
            $"{DescribeCommandBufferWindow()} " +
            // The encoder calls recorded and played (SHARPEMU_METAL_V2_ENCODE_THREAD, MetalRenderHost.EncodeRing.cs).
            DescribeEncodeWindow() +
            $"sampled_dcc_clears={_imageCache.TakeSampledDccClears()} " +
            $"dcc_repeats_skipped={_imageCache.TakeDccRepeatsSkipped()} dcc_run_marker_hits={_imageCache.TakeDccRunMarkerHits()} " +
            $"dcc_slices_coalesced={_imageCache.TakeDccSlicesCoalesced()} " +
            $"dcc_clears_dropped={_imageCache.TakeDccClearsDropped()} dcc_clears_refused={_imageCache.TakeDccClearsRefused()} dcc_late_skipped={_imageCache.TakeDccLateClearsSkipped()} dcc_block_expansions={_imageCache.TakeDccBlockExpansions()} " +
            $"cmask_clears={_imageCache.TakeCmaskClears()} cmask_dropped={_imageCache.TakeCmaskClearsDropped()} " +
            $"cmask_unsettled={_imageCache.TakeCmaskUnsettled()} cmask_waits={_imageCache.TakeCmaskWaits()} " +
            // Watches on fast-clear keys that a CPU store beside them opened (host pages wider than 4 KiB).
            $"metadata_watches_opened={_imageCache.TakeMetadataWatchesOpened()} " +
            $"depth_clear_loads_ro={_imageCache.TakeReadOnlyDepthClearLoads()} stencil_planes_moved={_imageCache.TakeMovedStencilPlanes()} " +
            // Shaders whose control flow the structured emitter could express, against
            // the ones that fell back to the PC dispatcher: a dispatcher shader keeps the
            // whole guest register file live across its loop, so a rising count here is
            // the first thing to look at when GPU time will not come down.
            $"msl_structured={ShaderCompiler.Metal.Gen5MslTranslator.Statistics.ControlFlowForms.Structured} " +
            $"msl_dispatcher={ShaderCompiler.Metal.Gen5MslTranslator.Statistics.ControlFlowForms.Dispatcher} " +
            $"uploads={uploads} writebacks={writebacks} evictions={evictions} failed={failed} " +
            (_meshletCache?.TakeCounters() ?? "meshlet_draws=0") + " " + TakeIndirectCounters() + " " +
            // Counts and indices read on the CPU for last-provoking / point-mode draws, and the reads that drained the queue.
            TakeRewriteCounters());
        if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.TakeWindowLine() is { } overlapLine)
        {
            Console.Error.WriteLine(overlapLine);
        }

        if (SharpEmu.Libs.Gpu.GpuCommands.FrameOverlapProbe.Enabled)
        {
            Console.Error.WriteLine(_overlapProbe!.TakeWindowLine() + $" pending_labels={_commandStream?.PendingLabelCount ?? 0}");
        }

        _slowWaitReports = 0;
        ResetSlowCompletionReports();
        PrintConstantReads();
        PrintCommandBlocks();
        PrintConstantBlocks();
        if (WaitOrigins && _waitOrigins.Count != 0)
        {
            Console.Error.WriteLine("[METAL-V2][WAIT-ORIGINS] " + string.Join(' ',
                _waitOrigins.OrderByDescending(static pair => pair.Value.Ticks).Take(12).Select(static pair => string.Create(
                    System.Globalization.CultureInfo.InvariantCulture,
                    $"{pair.Key}={pair.Value.Count}/{pair.Value.Ticks * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F1}ms/{pair.Value.Changed}"))));
            _waitOrigins.Clear();
            _waitOrigin = null;
            PrintWaitStacks();
        }
        var reasons = new System.Text.StringBuilder();
        for (var index = 0; index < MetalWaitReasons.Count; index++)
        {
            var count = _waitsByReason[index];
            if (count == 0)
            {
                continue;
            }

            var ticks = _waitTicksByReason[index];
            _waitsByReason[index] = 0;
            _waitTicksByReason[index] = 0;
            reasons.Append(' ').Append(MetalWaitReasons.Names[index]).Append('=').Append(count)
                .Append('/').Append((ticks * 1000.0 / frequency).ToString("F0", culture)).Append("ms");
        }

        for (var index = 0; index < MetalGpuWriteOrigins.Count; index++)
        {
            var records = _gpuWrites.RecordsFrom((MetalGpuWriteOrigin)index);
            if (records != 0)
            {
                reasons.Append(' ').Append(MetalGpuWriteOrigins.Names[index]).Append("_records=").Append(records);
            }
        }

        var labels = TakeLabelCounters();
        var cpWrites = TakeCommandProcessorWriteCounters();
        var clocks = TakeClockLabelCounters();
        reasons.Append(" host_fills=").Append(Interlocked.Exchange(ref _hostFills, 0))
            .Append(" gpu_fills=").Append(Interlocked.Exchange(ref _gpuFills, 0))
            .Append(" fills_in_encoder=").Append(Interlocked.Exchange(ref _fillsInEncoder, 0))
            .Append(" gpu_gds=").Append(TakeGpuGdsTransfers())
            .Append(" cleared_fills=").Append(Interlocked.Exchange(ref _absorbedFills, 0))
            .Append(" host_copies=").Append(Interlocked.Exchange(ref _hostCopies, 0))
            .Append(" host_copies_declined=").Append(Interlocked.Exchange(ref _hostCopiesDeclined, 0))
            .Append(" scattered_copies=").Append(Interlocked.Exchange(ref _scatteredCopies, 0))
            .Append(" scattered_fills=").Append(Interlocked.Exchange(ref _scatteredFills, 0))
            .Append(" speculative_waits_abandoned=").Append(Interlocked.Exchange(ref _speculativeWaitsAbandoned, 0))
            .Append(TakeCopyReadCounters())
            .Append(" inline_eop=").Append(TakeInlineCompletions())
            .Append(" gpu_labels=").Append(labels.GpuTimed)
            .Append(" host_labels=").Append(labels.WithoutWindow)
            .Append(" ordered_labels=").Append(TakeOrderedHostLabels())
            .Append(" clock_labels=").Append(clocks.Completion)
            .Append(" clock_forced=").Append(clocks.Forced)
            .Append(" lazy_labels=").Append(TakeLazyLabelCompletions())
            .Append(" gpu_cp_writes=").Append(cpWrites.GpuTimed)
            .Append(" host_cp_writes=").Append(cpWrites.Host)
            .Append(" cp_overlay_reads=").Append(TakeOverlayReads())
            .Append(CompletionStoreCounterText())
            .Append(EncodedAfterCommitText())
            .Append(' ').Append(_flatAddressTable?.TakeCounters() ?? _deviceAddressTableVersions?.TakeCounters() ?? "da_fine_index=[off]")
            .Append(" label_overlay_hits=").Append(TakeLabelOverlayHits())
            .Append(TakeLabelReaderCounters())
            .Append(SharpEmu.ShaderCompiler.WorkerScratch.TakeCounters())
            .Append(" cp_overlay=").Append(_cpOverlay.Count)
            .Append(TakeWordLineCounters())
            .Append(TakeLevelReadCounters())
            .Append(SharpEmu.ShaderCompiler.Resources.DeviceRecordCountPlan.TakeCounters())
            .Append(SharpEmu.ShaderCompiler.Resources.DeviceBindingPlan.TakeCounters())
            .Append(TakeResidentCompareCounters())
            .Append(" poll_flushes=").Append(TakePollFlushes())
            .Append(" transient_commits=").Append(TakeTransientCommits())
            .Append(" transient_ring_mb=").Append(Interlocked.Exchange(ref _transientCommitRingBytes, 0) / (1024 * 1024))
            .Append(" transient_staging_mb=").Append(Interlocked.Exchange(ref _transientCommitStagingBytes, 0) / (1024 * 1024))
            .Append(" scheduled_labels=").Append(TakeScheduledLabelSubmissions())
            .Append(" keep_warm=").Append(Interlocked.Exchange(ref _keepWarmSubmissions, 0))
            .Append(" label_barriers=").Append(TakeLabelBarriers())
            .Append(TakeLabelLandingCounters())
            .Append(" encoder_barriers=").Append(TakeEncoderBarriers())
            .Append(" residency_skipped=").Append(TakeSkippedResidencyCalls())
            .Append(TakeResidencyNameCounters())
            .Append(" device_address_writes=").Append(DeviceAddressWrites)
            // Backing chunks a release or clear did not empty because pending GPU work may read them (GuestBackingDiscardGuard).
            .Append(FormatBackingKept())
            .Append(FormatRecordTableReachCounters())
            .Append(FormatFixedStoreCounters())
            // Reads that waited for an unbounded write, by whether the guest's protections let a GPU store reach them.
            .Append(" unbounded_read_waits=(gpu_writable=").Append(Interlocked.Exchange(ref _unboundedWaitsGpuWritable, 0))
            .Append(",gpu_readonly=").Append(Interlocked.Exchange(ref _unboundedWaitsGpuReadOnly, 0)).Append(')')
            .Append(" protected_reads=").Append(TakeProtectedReads())
            .Append(TakeDeviceAddressReachCounters())
            .Append(" data_slots_device=").Append(SharpEmu.ShaderCompiler.Resources.DeviceDataLoads.LearnedSlots)
            .Append(" data_replans=").Append(SharpEmu.ShaderCompiler.Resources.DeviceDataLoads.Replans)
            .Append(" resident=").Append(_guestMemory.ResidentBuffers.Length)
            .Append(" windows_touched=").Append(_guestMemory.TouchedWindows.Count)
            .Append(" window_memo_hits=").Append(_guestMemory.WindowMemoCounts.Hits)
            .Append(" window_memo_misses=").Append(_guestMemory.WindowMemoCounts.Misses)
            .Append(TakeWriteFenceCounters());
        Console.Error.WriteLine($"[METAL-V2][WAITS]{reasons}");
        var bindless = TakeBindlessCost();
        if (bindless.Tables != 0)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][BINDLESS] ms={bindless.Elapsed.TotalMilliseconds:F1} tables={bindless.Tables} " +
                $"descriptors={bindless.Descriptors} lookups={bindless.Lookups} image_set={_imageCache.ImageSetVersion} " +
                $"new_tables={BindlessNewTables} full={BindlessFullResolves} partial={BindlessPartialResolves} " +
                $"wide={BindlessWideChanges} invalid={BindlessInvalidEntries} declared={BindlessDeclaredTextures} resident={BindlessResidentTextures} " +
                $"table_memo_hits={BindlessTableMemoHits} memo_miss=[unset={BindlessMemoMissUnset} deferred={BindlessMemoMissDeferred} " +
                $"binding={BindlessMemoMissBinding} image_set={BindlessMemoMissImageSet}] " +
                $"memo_hits={SharpEmu.ShaderCompiler.Resources.ResourceMaterializer.BindlessMemoHits} memo_changed={SharpEmu.ShaderCompiler.Resources.ResourceMaterializer.BindlessMemoChanged} " +
                $"memo_absent={SharpEmu.ShaderCompiler.Resources.ResourceMaterializer.BindlessMemoAbsent} memo_unread={SharpEmu.ShaderCompiler.Resources.ResourceMaterializer.BindlessMemoUnread} " +
                $"memo_class={SharpEmu.ShaderCompiler.Resources.ResourceMaterializer.BindlessMemoClassHits} " +
                $"lookup_memo=[hits={BindlessLookupMemoHits} stale={BindlessLookupMemoStale} misses={BindlessLookupMemoMisses}] " +
                $"incremental_skipped={BindlessIncrementalSkipped}");
        }

        WriteCopyReadTraces();
        _imageCache.WriteUploadTrace();
        var causes = _imageCache.TakeTransferCauses();
        var subRange = _imageCache.TakePartialTransfers();
        var aliases = _imageCache.AliasCounters;
        var lockedCpuWrites = _imageCache.TakeLockedCpuWrites();
        Console.Error.WriteLine(
            $"[METAL-V2][CHURN] up_new={causes.Created} up_cpu={causes.CpuWrite} up_gpu={causes.GpuWrite} " +
            $"up_other={causes.Invalidated} up_alias={causes.Alias} " +
            $"wb_bind={causes.Binding} wb_store={causes.Storage} " +
            $"wb_read={causes.HostRead} wb_copy={causes.GuestCopy} wb_overlap={causes.Overlap} " +
            $"wb_release={causes.Release} wb_drain={causes.Drain}{ReleaseCauses()}{_imageCache.TakeWritebackFenceCounters()} " +
            $"alias_kept={aliases.Kept} alias_published={aliases.Published} alias_narrow={aliases.Narrow} " +
            $"alias_read_skip={aliases.ReadsSkipped} " +
            $"alias_fallback={_imageCache.TakeAliasFallbacks()} " +
            $"linear_views={_imageCache.LinearViewCount} linear_view_promotions={_imageCache.TakeLinearViewPromotions()} " +
            $"usage_promotions={_imageCache.TakeUsagePromotions()} " +
            $"views_past_container={_imageCache.TakeViewsPastContainer()} views_below_placement={_imageCache.TakeViewsBelowPlacement()} " +
            $"alias_on_device={_imageCache.TakeDeviceAliasPublishes()} " +
            $"stencil_planes={_imageCache.TakeStencilPlanePublishes()} stencil_device={_imageCache.TakeStencilDeviceHandOvers()} stencil_to_color={_imageCache.TakeStencilColorCopies()} stencil_twin={_imageCache.TakeStencilTwinText()}{_imageCache.TakeStencilAloneCounters()}{_imageCache.TakeDepthPlaneIdleCounters()} " +
            $"alias_reused={_imageCache.TakeDeviceAliasReuses()} alias_syncs_skipped={_imageCache.TakeAliasSyncsSkipped()} untested_depth_writes={TakeUntestedDepthWrites()} " +
            $"part_up={subRange.Uploads} part_up_mb={subRange.UploadBytes / (1024 * 1024)} " +
            $"part_wb={subRange.Writebacks} part_wb_mb={subRange.WritebackBytes / (1024 * 1024)} " +
            $"write_ranges={_gpuWrites.Count} write_records={_gpuWrites.Recorded} " +
            $"write_folds={_gpuWrites.Folds} handler_wakeups={_completions.HandlerWakeups} " +
            $"rings={_guestMemory.RingCount} rings_freed={_guestMemory.RingsReleased} " +
            $"ring_mb={_guestMemory.RingFallbackBytes / (1024 * 1024)} " +
            // CPU writes that waited on the image cache lock: an image may own the page,
            // or the write reached watched DCC metadata. Of the owner ones, those that found
            // an image over their bytes and those that found none.
            $"cpu_write_locked={lockedCpuWrites.Owner}/{lockedCpuWrites.Metadata} " +
            $"cpu_write_owner_found={lockedCpuWrites.OwnerFound}/{lockedCpuWrites.OwnerNone}{StagedRangeCounters()}{GuestViewCounters()}" +
            TakeKernelFillCounters());
        if (_imageCache.TakeLossyCensus() is { } lossy)
        {
            Console.Error.WriteLine(lossy);
        }

        // On a tile-based GPU the attachments are the bandwidth: a pass loads every
        // one it does not clear and stores every one it keeps, so this says what the
        // passes cost in memory traffic and which splits are paying for it. Printed
        // unconditionally because it is the one number that tells whether a pass
        // split matters, and two seconds apart it costs nothing.
        var (loadBytes, storeBytes, clearedBytes, discardedBytes, emptyPasses, returnedPasses) =
            TakeAttachmentBandwidth();
        var (endClearCount, endTargetCount, endTransferCount, endComputeCount, endFlushCount, endPresentCount,
            endOtherCount, targetlessCount) = TakePassBreakdown();
        var (clearPasses, clearDepthPasses, clearPixels) = TakeClearPasses();
        var (foldedClears, encodedClears) = TakeClearFolding();
        var (depthJoins, depthJoinsSampled, depthJoinsCopies) = TakeDepthOnlyJoins();
        var (subsetJoins, subsetJoinsSampled) = TakeSubsetJoins();
        var aliasClasses = _imageCache.TakeAliasClassText();
        if (aliasClasses.Length != 0)
        {
            Console.Error.Write(aliasClasses);
        }

        Console.Error.WriteLine(
            $"[METAL-V2][TBDR] passes={passes} empty={emptyPasses} returned={returnedPasses} " +
            _imageCache.TakeAliasTransitionText() + " " +
            $"load_mb={(loadBytes / (1024.0 * 1024.0)).ToString("F1", culture)} " +
            $"store_mb={((storeBytes - discardedBytes) / (1024.0 * 1024.0)).ToString("F1", culture)} " +
            $"discarded_mb={(discardedBytes / (1024.0 * 1024.0)).ToString("F1", culture)} " +
            $"cleared_mb={(clearedBytes / (1024.0 * 1024.0)).ToString("F1", culture)} " +
            $"end_clear={endClearCount} end_target={endTargetCount} end_transfer={endTransferCount} " +
            $"end_compute={endComputeCount} end_flush={endFlushCount} end_flush_by=[{TakePassEndFlushReasons()}] end_present={endPresentCount} " +
            $"end_other={endOtherCount} end_indirect={TakeIndirectPassEnds()} {TakeExecutorPassEnds()} targetless={targetlessCount} " +
            $"clears=[{TakeClearArrivals()}] clear_passes={clearPasses} " +
            $"clear_depth={clearDepthPasses} clear_mpx={(clearPixels / 1e6).ToString("F1", culture)} " +
            $"labels_deferred={TakeDeferredLabelWrites()} label_lookup=[{TakeDeferredLabelLookupStats()}] clears_folded={foldedClears} depth_clears_folded={TakeFoldedDepthClears()} " +
            $"clears_encoded={encodedClears} depth_joins={depthJoins} depth_join_sampled={depthJoinsSampled} depth_join_copies={depthJoinsCopies} " +
            $"subset_joins={subsetJoins} subset_join_sampled={subsetJoinsSampled}{TakeSubsetRefusals()} " +
            $"join_device_ranges=[{FormatDeviceRangeJoinChecks()}] " +
            $"{TakeUnionPassText()} flush_hold=[{FormatHeldCommits()}] {FormatGpuDryCommits()} {FormatGpuIdle()} {FormatDeferredFills()} " +
            $"transfers=[{TakeTransferCauses()}] {TakePreludeText()}" +
            (CopiesShareCompute ? $" copies_in_encoder={_copiesInEncoder}" : "") +
            $" alias_writes_discarded={_imageCache.TakeAliasWritesDiscarded()} " +
            SharpEmu.Libs.Gpu.Rendering.RenderRecorderStatistics.TakeInPlaceReport() + " " + TakeReplayHostReport() + " " +
            TakeIndexedRunReport() + TakeSuperResolutionReport());
        if (_guard is not null)
        {
            Console.Error.WriteLine($"[METAL-V2][GUARD] {_guard.Report()}");
        }

        if (_slotTrap is not null)
        {
            _slotTrap.Verify(CompletedSerial);
            Console.Error.WriteLine(
                $"[METAL-V2][SLOT-TRAP] mismatches={_slotTrap.Mismatches} dropped={_slotTrap.Dropped}");
        }

        ReportStalledHeads();
        if (QueueHeadsLogged)
        {
            Console.Error.WriteLine($"[METAL-V2][HEADS]{CommandStream.DescribeHeads()}");
        }

        if (!MetalV2Diagnostics.Verbose)
        {
            return;
        }

        var (eventReady, eventWaited, eventWaitMs, eventWakeMs) = _completions.TakeWaitProfile();
        var blocked = CommandStream.SnapshotBlocked();
        Console.Error.WriteLine(
            $"[METAL-V2][TRACE] created={created} " +

            $"gpu_busy_n={gpuBusySamples} event_ready={eventReady} event_waited={eventWaited} " +
            $"event_wait_ms={eventWaitMs.ToString("F1", culture)} " +
            $"event_wake_ms={eventWakeMs.ToString("F1", culture)} " +
            $"slices={CommandStream.SlicesRun} blocked={blocked.Outstanding} " +
            $"blocked_wait=0x{blocked.SampleWaitAddress:X16} " +
            $"ring_fallbacks={_guestMemory.RingFallbacks} ring_mb={_guestMemory.RingFallbackBytes / (1024 * 1024)} " +
            $"oversized_in_place={_guestMemory.OversizedInPlace}");
    }

    private string ReleaseCauses()
    {
        var builder = new System.Text.StringBuilder();
        _imageCache.AppendReleaseCauses(builder);
        return builder.ToString();
    }

    // Diagnostic: SHARPEMU_QUEUE_HEADS=1 prints every queue's head with the periodic report.
    private static readonly bool QueueHeadsLogged = Environment.GetEnvironmentVariable("SHARPEMU_QUEUE_HEADS") == "1";

    // A head parked on one packet for seconds is a deadlock in the making; name the packet
    // and what it waits for once, with the words it compares, so the log says why.
    private void ReportStalledHeads()
    {
        // A compile the stream may be held behind for half a minute names itself every 30 s while it runs.
        if (_compiler is { } inFlight && inFlight.OldestInFlightMilliseconds() >= 30000 &&
            System.Diagnostics.Stopwatch.GetElapsedTime(_lastCompilingReport).TotalSeconds >= 30)
        {
            _lastCompilingReport = System.Diagnostics.Stopwatch.GetTimestamp();
            Console.Error.WriteLine($"[METAL-V2][COMPILING] {inFlight.DescribeInFlight(6)}");
        }

        var stalls = CommandStream.TakeNewStalls(3000);
        if (stalls.Count == 0)
        {
            return;
        }

        Span<uint> packet = stackalloc uint[8];
        Span<uint> watched = stackalloc uint[2];
        foreach (var (queueId, submissionId, kind, packetAddress, wait, milliseconds) in stalls)
        {
            packet.Clear();
            _ = _memory.TryRead(packetAddress, System.Runtime.InteropServices.MemoryMarshal.AsBytes(packet));
            var waited = "";
            if (wait.Kind == SharpEmu.Libs.Gpu.GpuCommands.CommandWaitKind.GuestMemory && wait.Address != 0)
            {
                watched.Clear();
                _ = _memory.TryRead(wait.Address, System.Runtime.InteropServices.MemoryMarshal.AsBytes(watched));
                waited = $" value=0x{watched[1]:X8}{watched[0]:X8} gpu_pending={_gpuWrites.MayCover(wait.Address, wait.Size)}";
            }

            if (wait.Kind == SharpEmu.Libs.Gpu.GpuCommands.CommandWaitKind.Pipeline && _compiler is { } compiler)
            {
                waited = $" compiling=[{compiler.DescribeInFlight()}]";
            }

            if (wait.Kind == SharpEmu.Libs.Gpu.GpuCommands.CommandWaitKind.GuestMemory && wait.Address != 0)
            {
                var now = System.Diagnostics.Stopwatch.GetTimestamp();
                foreach (var entry in SharpEmu.Libs.Gpu.GpuCommands.CommandProcessorWriteHistory.Find(wait.Address, wait.Size))
                {
                    Console.Error.WriteLine(
                        $"[METAL-V2][STALL]   written queue={entry.QueueId} kind={entry.Kind} deferred={entry.Deferred} " +
                        $"address=0x{entry.Address:X16} size={entry.Size} value=0x{entry.Value:X} " +
                        $"ms_ago={(now - entry.Ticks) * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F0}");
                }
            }

            Console.Error.WriteLine(
                $"[METAL-V2][STALL] queue={queueId} submission={submissionId} kind={kind} ms={milliseconds:F0} " +
                $"packet=0x{packetAddress:X16} words=[{packet[0]:X8} {packet[1]:X8} {packet[2]:X8} {packet[3]:X8} " +
                $"{packet[4]:X8} {packet[5]:X8} {packet[6]:X8} {packet[7]:X8}] wait={wait.Kind} " +
                $"address=0x{wait.Address:X16} size=0x{wait.Size:X} handle={wait.Handle} index={wait.Index}{waited}");
            if (StallPacketDump && _dumpedStallSubmissions.Add((queueId, submissionId)) &&
                CommandStream.TryGetSubmissionRange(queueId, submissionId, out var start, out var dwords))
            {
                DumpStalledSubmission(queueId, start, dwords, packetAddress);
            }
        }

        if (StallPacketDump)
        {
            Console.Error.WriteLine($"[METAL-V2][STALL] heads:{CommandStream.DescribeHeads()}");
            // Every blocked head's submission, once: a head that keeps moving between waits never counts as
            // stalled, yet it may be the one the others wait for.
            foreach (var (queueId, submissionId, packetAddress) in CommandStream.BlockedHeads())
            {
                if (_dumpedStallSubmissions.Add((queueId, submissionId)) &&
                    CommandStream.TryGetSubmissionRange(queueId, submissionId, out var start, out var dwords))
                {
                    DumpStalledSubmission(queueId, start, dwords, packetAddress);
                }
            }
        }
    }

    private readonly HashSet<(int, ulong)> _dumpedStallSubmissions = new();
    private long _lastCompilingReport;

    // Diagnostic: SHARPEMU_STALL_PACKETS=1 lists a stalled submission's PM4 packets (offset, header, payload words) with
    // the stall's packet marked, so a deadlock shows what the queue did before the wait and would do after it.
    private static readonly bool StallPacketDump = Environment.GetEnvironmentVariable("SHARPEMU_STALL_PACKETS") == "1";

    private void DumpStalledSubmission(int queueId, ulong start, uint dwords, ulong stalledPacket)
    {
        var count = (int)Math.Min(dwords, 16384u);
        var words = new uint[count];
        if (!_memory.TryRead(start, System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan())))
        {
            Console.Error.WriteLine($"[METAL-V2][STALL-PKT] q{queueId} start=0x{start:X16} dwords={dwords} unreadable");
            return;
        }

        Console.Error.WriteLine($"[METAL-V2][STALL-PKT] q{queueId} start=0x{start:X16} dwords={dwords}");
        var printed = 0;
        for (var offset = 0; offset < count && printed < 400;)
        {
            var header = words[offset];
            var type = header >> 30;
            var length = type == 3 ? (int)((header >> 16) & 0x3FFF) + 2 : 1;
            var address = start + (ulong)offset * 4;
            var payload = string.Join(' ', words.Skip(offset + 1).Take(Math.Min(length - 1, 10)).Select(static word => word.ToString("X8")));
            Console.Error.WriteLine(
                $"[METAL-V2][STALL-PKT] q{queueId} +0x{offset * 4:X4}{(address == stalledPacket ? " <==" : "")} " +
                $"hdr={header:X8} op=0x{(header >> 8) & 0xFF:X2} n={length} [{payload}]");
            printed++;
            offset += Math.Max(length, 1);
        }
    }

    public Exception Fatal(string message) => GpuFatal.Fatal(message);

    private int _disposeStarted;

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposeStarted, 1) != 0)
        {
            return;
        }

        // The threads this host started end before anything they use is released. A host disposed without the
        // presenter's shutdown (the scene tests make and drop hundreds) left its command thread and the
        // translation's program resolvers parked for good: the stream stops as the presenter stops it, then the
        // resolvers, which the command thread's items wait on, then the frame pacer, which polls the shared event.
        // The stream stops before the host counts as disposed: the items it already handed over still record
        // (IsRecording is false once disposed, and a draw then has no command buffer).
        //
        // A thread that does not end within its bound is reported and left running, and what it can still read is then
        // kept (leaked) instead of released, with one warning naming both (KeptOnDispose):
        //   command stream thread: the translation (and so its resolvers), the image cache, the guest memory mappings,
        //     the pipelines and the shared event (its reads of command memory and waits: ReadOnCommandThread,
        //     ReadWaitOperandOnCommandThread, SignaledSerial); the rest it reaches only through the worker's items.
        //   program resolvers (and the translation's other pools): the pipelines, the image cache, the guest memory
        //     mappings and the shared event (ConcurrentResolve).
        //   frame pacer: the shared event (GpuWorkOutstanding).
        //   completion queues: the shared event (not retained by the queue) and everything released after them, since
        //     completion work is host work of any kind.
        //   pipeline compiler and buffer-word variant builders: the pipelines (DisposePipelines).
        //   encoder ring: nothing (what was recorded has been played, by this thread if need be).
        //   schedule nudge: nothing (it retains the command buffers it waits on).
        bool streamEnded;
        try
        {
            using var pool = MetalAutoreleasePool.Enter();
            streamEnded = ShutdownCommandStream();
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"[METAL-V2][WARN] The command stream could not stop: {exception.Message}");
            streamEnded = CommandThreadEnded;
        }

        _disposed = true;
        Interlocked.Exchange(ref _filler, null)?.Dispose();
        // A command thread that did not end still produces into the translation: it keeps it (and its resolvers).
        var resolversEnded = streamEnded && (_translation?.Stop() ?? true);
        var pacerEnded = (Interlocked.Exchange(ref _framePacer, null)?.Stop() ?? true) && !_framePacerLeft;
        ThreadsStoppedForTests?.Invoke();
        var left = new List<string>();
        if (!streamEnded) left.Add(SharpEmu.Libs.Gpu.GpuCommands.DeferredCommandThread.ThreadName);
        if (!resolversEnded) left.Add(SharpEmu.Libs.Gpu.Rendering.ParallelProgramPrefetch.ThreadName);
        if (!pacerEnded) left.Add(SharpEmu.Libs.VideoOut.GuestFramePacer.ThreadName);
        try
        {
            EndEncoders(PassEndCause.Other);
            MaterializePendingClears();
            if (!_commandBuffer.IsNull)
            {
                _guestMemory.AttachSubmissionResidency(_commandBuffer);
                _commandBuffer.Commit();
                _commandBuffer.WaitUntilCompleted();
                _commandBuffer.Release();
                _commandBuffer = default;
            }

            if (!_previousCommandBuffer.IsNull)
            {
                _previousCommandBuffer.Release();
                _previousCommandBuffer = default;
            }

            // A nudge thread left running touches only the command buffers it retained: nothing is kept for it.
            _ = _scheduleNudge?.Stop();
            // Committed ahead of the buffer just waited for, so finished with it.
            RetireUploadPreludes(CompletedSerial, all: true);
            ReleaseInFlightSubmissions();
            _commandBufferSlots.ReleaseAll();
            ReportStepCaps();
            ReportCallFaults(shutdown: true);
            DisposeStepReport();
            DisposeShaderCalls();
            DisposeSuperResolution();
            ReleaseBlankFlipTexture();
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"[METAL-V2][WARN] The render host could not drain on shutdown: {exception.Message}");
        }

        // Everything recorded is in Metal before the objects it names go. A player that does not end has nothing left to play.
        if (!StopEncodeRing()) left.Add(MetalEncodeRing.ThreadName);

        // The completion queues stop before anything their work may touch is released.
        var completionsEnded = _completions.Stop() & (_hoistCompletions?.Stop() ?? true);
        if (!completionsEnded) left.Add(MetalCompletionQueue.ThreadName);
        var keepAll = !completionsEnded;
        var keepResolved = keepAll || !streamEnded || !resolversEnded;
        var keepEvent = keepResolved || !pacerEnded;
        var kept = new List<string>();
        if (keepAll)
        {
            // The compile threads still end (bounded) before the host gives up on releasing.
            _ = DisposePipelines(keep: true);
            kept.Add("label barrier events, occlusion, label scatter, thread dispatch, LDS slots, fill words, write fences, host movie, " +
                "bindless heap and images, pipelines, image cache, guest memory mappings, staged ranges, transfer, shared event");
            KeptOnDispose = kept;
            ReportKept(left, kept);
            return;
        }

        foreach (var retired in _retiredLabelBarrierEvents)
        {
            MetalNative.SendVoid(retired.Event, SelRelease);
        }

        _retiredLabelBarrierEvents.Clear();
        ReleaseLabelEventPool();
        if (_labelBarrierEvent != 0)
        {
            MetalNative.SendVoid(_labelBarrierEvent, SelRelease);
            _labelBarrierEvent = 0;
        }

        if (_deviceBarrierEvent != 0)
        {
            MetalNative.SendVoid(_deviceBarrierEvent, SelRelease);
            _deviceBarrierEvent = 0;
        }

        DisposeNativeOcclusion();
        DisposeLabelScatter();
        DisposeThreadDispatch();
        DisposeLdsSpill();
        DisposeIndirectGuard();
        DisposeInPassLaunches();
        DisposeRefusedGroups();
        DisposeWaitingGroups();
        DisposeFillWords();
        DisposeOcclusionAudit();
        DisposeWriteFences();
        DisposeConstantReads();
        _workerCrew.Dispose();
        DisposeHostMovie();
        ForgetKeptColors();
        DisposeBindlessHeap();
        DisposeBindlessImages();
        if (!DisposePipelines(keep: keepResolved))
        {
            kept.Add("pipelines");
        }

        if (keepResolved)
        {
            kept.Add("image cache, guest memory mappings, staged ranges, transfer");
        }
        else
        {
            (_transfer as IDisposable)?.Dispose();
            // The guest has gone: released chunks are not restored on the way out.
            _imageCache.SingleCopy = null;
            _singleCopy?.Dispose();
            _imageCache.Dispose();
            _stagedRanges?.Dispose();
            DisposeIndirectMeshlets();
            _deviceAddressTableVersions?.Dispose();
            _flatAddressTable?.Dispose();
            _guestMemory.Dispose();
        }

        if (keepEvent)
        {
            kept.Add("shared event");
        }
        else if (_sharedEvent != 0)
        {
            MetalNative.SendVoid(_sharedEvent, SelRelease);
            DisposeAliasOrder();
        }

        KeptOnDispose = kept;
        ReportKept(left, kept);
    }

    /// <summary>Tests: runs in Dispose right after the command thread, the resolvers and the frame pacer were stopped.</summary>
    internal Action? ThreadsStoppedForTests { get; set; }

    /// <summary>What Dispose did not release because a thread left running may still read it (empty normally).</summary>
    internal IReadOnlyList<string> KeptOnDispose { get; private set; } = [];

    private static void ReportKept(List<string> left, List<string> kept)
    {
        if (kept.Count != 0)
        {
            Console.Error.WriteLine(
                $"[METAL-V2][WARN] The render host left threads running at shutdown ({string.Join(", ", left)}); what they may still read is not released: {string.Join("; ", kept)}.");
        }
    }

    private void SetLabel(nint resource, string label)
    {
        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            MetalNative.SendVoid(resource, SelSetLabel, MetalNative.NsString(label));
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }
}
