// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Libs.VideoOut;

/// <summary>
/// Self-time accounting for the render thread, enabled with
/// SHARPEMU_PROFILE_RENDER=1 or the unified performance profile. The existing
/// videoout counters report how much work was done (draws, pipelines, SPIR-V)
/// but not where the render thread's second went, which is the number that
/// decides whether a low frame rate is the emulator recording commands, the
/// GPU executing them, or neither.
///
/// Scopes nest: entering a phase suspends the enclosing one and resumes it on
/// dispose, so a <see cref="Phase.QueueSubmit"/> inside
/// <see cref="Phase.Flush"/> is never counted twice.
///
/// Backend contract: the phases a graphics backend package measures, plus the
/// report provider seam, are public here; everything the shared engine charges
/// for itself stays internal.
/// </summary>
public static class RenderPhaseProfile
{
    // Backend-owned cache counters append themselves to the per-window report. The shared
    // profile cannot name them: the resource caches they measure live in the graphics backend
    // package, which the shared engine does not reference.
    private static readonly List<Func<string>> ReportProviders = [];

    /// <summary>
    /// Appends a backend-owned counter block to the per-window report.
    /// </summary>
    /// <remarks>
    /// Backend contract: the resource caches these counters measure live in the
    /// graphics backend package, which the shared engine does not reference, so
    /// the backend hands in the formatter instead.
    /// </remarks>
    public static void RegisterReportProvider(Func<string> provider)
    {
        ArgumentNullException.ThrowIfNull(provider);
        lock (ReportProviders)
        {
            if (!ReportProviders.Contains(provider))
            {
                ReportProviders.Add(provider);
            }
        }
    }

    /// <summary>The render-thread phases the profile charges time to.</summary>
    public enum Phase
    {
        /// <summary>Outside any measured phase — loop overhead.</summary>
        Unattributed = 0,
        /// <summary>Parked because no command stream or newer flip exists.</summary>
        Idle,
        IdleBlockedCommands,
        IdlePendingPresentation,
        IdleNoQueuedWork,
        WindowEventPolling,
        WindowEventHandling,
        /// <summary>Blocked on the frame slot's fence: the GPU is behind.</summary>
        FrameSlotWait,
        /// <summary>Reaping completed guest submissions (fence polls).</summary>
        Collect,
        /// <summary>Selecting the presentation to show this iteration.</summary>
        TakePresentation,
        /// <summary>Running one slice of the guest command stream.</summary>
        CommandStream,
        CommandMemorySync,
        CommandMemoryRead,
        CommandGpuWait,
        CommandMemoryTransfer,
        CommandEndOfPipe,
        CommandDrawTranslation,
        CommandDispatchTranslation,
        GeometrySnapshotValidation,
        CommandDrawStateCreation,
        VertexProgramSetup,
        VertexProgramEvaluation,
        VertexMetadataResolution,
        PixelProgramSetup,
        PixelProgramEvaluation,
        GraphicsProgramCache,
        GraphicsBindingDescription,
        StageResourceDescription,
        ResourceSnapshotCreation,
        VertexInputDescription,
        DrawTargetResolution,
        DrawAttachmentPreparation,
        DrawDynamicStatePreparation,
        DrawDynamicStateRecording,
        DrawRenderingSetup,
        DrawExecutor,
        DrawProgramResolution,
        DrawResourcePreparation,
        DrawVertexBufferAcquisition,
        DrawIndexBufferAcquisition,
        BufferMappedRangeValidation,
        BufferAcquisitionChecks,
        BufferCacheLookup,
        BufferDirtySynchronization,
        BufferDirtySyncWritten,
        BufferDirtySyncTexel,
        BufferDirtySyncUpload,
        BufferStreamUpload,
        BufferStagingUpload,
        DrawVertexShaderSetup,
        DrawVertexEvaluation,
        DrawBindingAssembly,
        ProgramPreparation,
        // The part of program preparation that holds the pipeline cache's own lock.
        ProgramPrepareLocked,
        ProgramSourceRead,
        VertexInputResolution,
        PixelInputResolution,
        ProgramCacheLookup,
        ProgramPermutationLookup,
        ProgramResourceAssembly,
        ResourceMaterialization,
        ProgramCompile,
        PipelineCreation,
        DescriptorPreparation,
        DescriptorCommit,
        Draw,
        /// <summary>Closing and submitting the batched guest command buffer.</summary>
        Flush,
        /// <summary>vkQueueSubmit itself.</summary>
        QueueSubmit,
        /// <summary>vkAcquireNextImageKHR.</summary>
        Acquire,
        /// <summary>Recording + submitting the presentation command buffer.</summary>
        Present,
        /// <summary>vkQueuePresentKHR.</summary>
        QueuePresent,
        BufferFaults,
        ImageReadback,
        ImageCollect,
        BufferCollect,
        ImageLookup,
        ImageAcquire,
        ImageCreate,
        ImageDelete,
        ImageRefresh,
        ImageUpload,
        ImageDownload,
        ImageOverlap,
        ImageTracking,
        ImageTiling,
        ImageTransitions,
        DrawResources,
        BufferResources,
        DescriptorSetup,
        PipelineSetup,
        GraphicsPipelineDriver,
        ComputePipelineDriver,
        DrawRecording,
        ResourceDestroy,
        ImageVersions,
        QueueRelay,
        WindowLoop,
        WindowEvents,
        CursorUpdate,
        GamepadPoll,
        WindowState,
        WindowDelay,
        QueueContext,
        PresentationPreparation,
        GpuCompletionWait,
        SubmissionCapacity,
        CompletedSubmissionCleanup,
        MovieFramePolling,
        ProgramPrefetchWait,
        ProgramPrefetchValidation,
        ProgramPrefetchOrderWait,
        ProgramPrefetchDrainWait,
        ProgramPrefetchPauseWait,
        ProgramSynchronousResolution,
        GraphicsResolveLockWait,
        ComputeResolveLockWait,
        ProgramSharedGateWait,
        PipelineSharedGateWait,
        DeferredDrawTranslation,
        DeferredDispatchTranslation,
        ComputePipelineWait,
        ProgramDecode,
        ProgramPlanning,
        ProgramLayoutRequest,
        ProgramTranslation,
        DccClearScan,
        GuestWindowResolve,
        CommandProcessorWrite,
        OcclusionDump,
        ShaderHeaderLookup,
        ImageViewLookup,
        GraphicsStateApply,
        ArgumentBufferWrite,
        ResourceBinding,
        RenderPassBegin,
        PendingGpuWriteQuery,
        DccRearm,
        GpuWriteFlush,
        MappedSizeClamp,
        StorageBufferResolve,
        StorageDeferredLabels,
        StorageSharedLookup,
        StorageStoreOrder,
        // The command stream's own time on the Metal worker, split by what it was doing.
        // Exclusive: nested scopes (draw translation, waits, label encoding) are carved out.
        CommandPacketRead,
        CommandRegisterWrite,
        CommandDrawEntry,
        CommandFlush,
        CommandLabelEncode,
        CommandCpBookkeeping,
        // Parts of MetalRenderHost.BindResources (ResourceBinding keeps what is left).
        BindingImageResolve,
        BindingTextureAcquire,
        BindingBufferCheck,
        BindingWrittenBuffer,
        BindingWrittenInvalidate,
        BindingWrittenNote,
        WriteNoteOverlays,
        WriteNoteStaged,
        WriteNoteRanges,
        BindingReport,
        BindingDeviceAddresses,
        // Upstream's: Vulkan command recording, dispatch runs, and the packet handler's and
        // command-space waits' own time.
        VulkanCommands,
        DispatchConsume,
        DispatchPipeline,
        CommandPacketHandler,
        CommandSpaceWait,
        // Parts of RecordDrawCommands (DrawResourcePreparation keeps what is left): the checks before the
        // preparation opens (leave-out decision, program waits, owed stores), the host's preparation open and close,
        // and the draw replay (the engine's comparison and emission; DrawReplayHost is the host's own check and bind).
        DrawReplayPrelude,
        DrawPreparationBegin,
        DrawPreparationEnd,
        DrawReplay,
        DrawReplayHost,
        // A draw encoded again from the previous draw's template (DrawRepeat), checks included.
        DrawRepeat,
        Count,
    }

    public static readonly bool Enabled =
        string.Equals(
            Environment.GetEnvironmentVariable("SHARPEMU_PROFILE_RENDER"),
            "1",
            StringComparison.Ordinal) ||
        string.Equals(
            Environment.GetEnvironmentVariable("SHARPEMU_PROFILE_PERFORMANCE"),
            "1",
            StringComparison.Ordinal);

    // SHARPEMU_PROFILE_SLOW_FRAME_MS=<n> (with the profile on): a frame whose flip comes n ms or
    // more after the previous one prints its own phase breakdown at once, so a hitch can be told
    // apart - the render thread busy (and where), or idle waiting for the guest.
    private static readonly long SlowFrameTicks =
        double.TryParse(
            Environment.GetEnvironmentVariable("SHARPEMU_PROFILE_SLOW_FRAME_MS"),
            System.Globalization.CultureInfo.InvariantCulture,
            out var slowMilliseconds) && slowMilliseconds > 0
            ? (long)(slowMilliseconds * Stopwatch.Frequency / 1000.0)
            : 0;

    // The performance overlay turns measurement on at run time while a widget shows the
    // render-thread breakdown, without the env-var reports: phases are then charged per frame and
    // handed to OverlayTelemetry. Plain fields; a frame of staleness is harmless.
    private static bool _overlayPhases;
    private static bool _overlayTimeline;

    /// <summary>True while scopes are charged: the env-var profile or the overlay's live capture.</summary>
    internal static bool Measuring => Enabled || _overlayPhases;

    internal static void SetOverlayCapture(bool phases, bool timeline)
    {
        timeline &= phases;
        if (phases == _overlayPhasesWanted && timeline == _overlayTimelineWanted)
        {
            // The overlay states its demand again with every snapshot it takes. What it wants has not changed, so
            // the render thread's sampling stands: resuming the capture here put every frame back under the clock
            // (a paused capture lasted only until the overlay's next snapshot, a few milliseconds).
            return;
        }

        _overlayPhasesWanted = phases;
        _overlayTimelineWanted = timeline;
        _overlaySkip = 0;
        if (phases)
        {
            // Nothing read the clock while the capture was off: the first frame is charged from here.
            Volatile.Write(ref _overlayCaptureStart, Stopwatch.GetTimestamp());
        }

        _overlayTimeline = timeline;
        _overlayPhases = phases;
    }

    // The overlay's capture runs on one presented frame in OverlayPhaseSample: charging every scope reads the
    // clock twice, a few hundred times a draw, and timing every frame cost Grand Theft Auto V's render thread
    // about a quarter of its draw rate (6.3 vs 5.0 us a draw) whenever a breakdown widget was on screen. The
    // overlay shows the last sampled frame's render breakdown for the frames between (OverlayTelemetry).
    // SHARPEMU_OVERLAY_PHASE_SAMPLE=1 captures every frame, as before.
    internal static readonly int OverlayPhaseSample =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_OVERLAY_PHASE_SAMPLE"), out var sample)
            ? Math.Clamp(sample, 1, 64)
            : 4;

    // A captured frame also has to be this long after the last one began. At a low frame rate one frame in four is
    // still several a second, and each costs the render thread: Demon's Souls at 12 fps drew every fourth frame about
    // 5 ms slower (80 against 85 ms), a visible beat in the frame pacing for a breakdown nobody reads that often.
    // SHARPEMU_OVERLAY_PHASE_MIN_MS=0 samples by frame count alone.
    internal static long OverlayPhaseMinTicks { get; set; } =
        (int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_OVERLAY_PHASE_MIN_MS"), out var minMs)
            ? Math.Clamp(minMs, 0, 10_000)
            : 4000) * Stopwatch.Frequency / 1000;

    // And at most one part in this many of the time is captured: a captured frame of an open-world title with 3,300 draws
    // costs about a fifth more, and at 4.5 fps a second is five frames, so one frame in five was timed. A slow game's
    // breakdown is refreshed less often than every four seconds instead, but at least every ten: a captured frame that sat
    // in a loading screen for seconds must not freeze it for minutes.
    internal static int OverlayPhaseTimeShare { get; set; } = 80;
    private static readonly long OverlayPhaseLongestWait = 10 * Stopwatch.Frequency;

    /// <summary>The ticks from the begin of one captured frame, which took this long, to the begin of the next one.</summary>
    internal static long OverlayPhaseInterval(long capturedTicks) =>
        OverlayPhaseMinTicks == 0 ? 0 : Math.Max(OverlayPhaseMinTicks, Math.Min(OverlayPhaseLongestWait, capturedTicks * OverlayPhaseTimeShare));

    private static bool _overlayPhasesWanted;
    private static bool _overlayTimelineWanted;
    // Render thread: presented frames left before the next captured one.
    private static int _overlaySkip;
    // When the capture last resumed; a charge never reaches back past it (the paused frames read no clock).
    private static long _overlayCaptureStart;
    // Render thread: how long the last captured frame took.
    private static long _overlayCaptureTicks;

    /// <summary>The overlay wants the render breakdown but captures it on sampled frames only.</summary>
    internal static bool OverlayPhasesSampled => _overlayPhasesWanted && OverlayPhaseSample > 1 && !Enabled;

    [ThreadStatic] private static Overlay.RenderSegmentBuffer? _overlaySegments;

    internal static readonly bool FrameTraceEnabled =
        Enabled &&
        (SlowFrameTicks > 0 || string.Equals(
            Environment.GetEnvironmentVariable("SHARPEMU_PROFILE_PERFORMANCE_FRAME_TRACE"),
            "1",
            StringComparison.Ordinal));

    private static readonly double _reportSeconds =
        double.TryParse(
            Environment.GetEnvironmentVariable("SHARPEMU_PROFILE_RENDER_REPORT_S"),
            System.Globalization.CultureInfo.InvariantCulture,
            out var seconds) && seconds > 0
            ? seconds
            : 5.0;

    private static readonly long[] _ticks = new long[(int)Phase.Count];
    private static readonly long[] _entries = new long[(int)Phase.Count];
    private static long _frames;
    private const int FrameTraceCapacity = 4096;
    private static long[] _framePhaseTicks => FrameTraceStorage.PhaseTicks;
    private static long[] _frameTrace => FrameTraceStorage.Records;
    private static class FrameTraceStorage
    {
        internal static readonly long[] PhaseTicks = new long[(int)Phase.Count];
        internal static readonly long[] Records = new long[FrameTraceCapacity * ((int)Phase.Count + 4)];
    }
    private static long _frameTraceCount;
    private static long _previousFrameTimestamp;
    private static long _lastSubmissionTimestamp;
    private static long _submissionCount;

    /// <summary>Marks the arrival of a guest submission in the current frame trace row.</summary>
    /// <remarks>Backend contract: only the backend sees the submission arrive.</remarks>
    public static void RecordSubmissionArrival()
    {
        if (!FrameTraceEnabled) return;
        Interlocked.Exchange(ref _lastSubmissionTimestamp, Stopwatch.GetTimestamp());
        Interlocked.Increment(ref _submissionCount);
    }

    // Keep recent presentation intervals in memory; format them only after the window stops.
    /// <summary>Flushes the per-frame trace rows collected since the last call.</summary>
    /// <remarks>Backend contract: the backend decides where a frame ends.</remarks>
    public static void WriteFrameTrace()
    {
        if (!FrameTraceEnabled) return;
        var stride = (int)Phase.Count + 4;
        var first = Math.Max(0, _frameTraceCount - FrameTraceCapacity);
        Console.Error.WriteLine($"[PERF][FRAME_TRACE] frequency={Stopwatch.Frequency} retained={_frameTraceCount - first} overwritten={first}");
        for (var sequence = first; sequence < _frameTraceCount; sequence++)
        {
            var offset = (int)(sequence % FrameTraceCapacity) * stride;
            var parts = new List<string>();
            for (var phase = 0; phase < (int)Phase.Count; phase++)
            {
                var ticks = _frameTrace[offset + 4 + phase];
                if (ticks != 0) parts.Add($"{(Phase)phase}={ticks * 1000.0 / Stopwatch.Frequency:F3}");
            }
            Console.Error.WriteLine($"[PERF][FRAME] sequence={sequence} timestamp={_frameTrace[offset]} gap_ms={_frameTrace[offset + 1] * 1000.0 / Stopwatch.Frequency:F3} last_submission={_frameTrace[offset + 2]} submissions_total={_frameTrace[offset + 3]} {string.Join(" ", parts)}");
        }
        _frameTraceCount = 0;
        _previousFrameTimestamp = 0;
    }
    internal enum CommandReadKind { Header, Payload, RegisterTable, Operand32, Operand64, Other, Block, Count }
    private static readonly long[] _commandReadCalls = new long[(int)CommandReadKind.Count];
    private static readonly long[] _commandReadBytes = new long[(int)CommandReadKind.Count];

    private static long _cleanReadHits;
    private static long _cleanReadMisses;

    internal static void RecordCleanRead(bool hit)
    {
        if (!Enabled)
        {
            return;
        }

        if (hit)
        {
            _cleanReadHits++;
        }
        else
        {
            _cleanReadMisses++;
        }
    }

    internal static void RecordCommandRead(CommandReadKind kind, int bytes)
    {
        if (!Enabled || _scopeDepth == 0)
        {
            return;
        }

        _commandReadCalls[(int)kind]++;
        _commandReadBytes[(int)kind] += bytes;
    }
    /// <summary>Whether <see cref="RecordImageUpload"/> would record anything.</summary>
    /// <remarks>
    /// Backend contract: lets a backend skip gathering upload timings when the
    /// profile is off or the call is not on the render thread.
    /// </remarks>
    public static bool ImageUploadDetailsEnabled => Enabled && _scopeDepth > 0;

    private readonly record struct ImageUploadKey(ulong Address, uint Width, uint Height, uint Depth,
        uint Layers, uint Levels, uint Format, uint TileMode, string Reason,
        string UploadPath, ulong WriteAddress, ulong WriteSize);

    internal sealed class ImageUploadStatistics
    {
        public long Count;
        public ulong SourceBytes;
        public long WatchTicks;
        public long SourceTicks;
        public long RecordTicks;

        public void Add(ulong sourceBytes, long watchTicks, long sourceTicks, long recordTicks)
        {
            Count++;
            SourceBytes += sourceBytes;
            WatchTicks += watchTicks;
            SourceTicks += sourceTicks;
            RecordTicks += recordTicks;
        }
    }

    private static readonly Dictionary<ImageUploadKey, ImageUploadStatistics> _imageUploads = new();
    private static ImageUploadStatistics _otherImageUploads = new();

    /// <summary>Records the cost of one guest image upload, grouped by image.</summary>
    /// <remarks>Backend contract: the backend owns the image cache that performs the upload.</remarks>
    public static void RecordImageUpload(in SharpEmu.Libs.Gpu.Images.ImageDescription description,
        string reason, long watchTicks, long sourceTicks, long recordTicks,
        string uploadPath = "unknown", ulong writeAddress = 0, ulong writeSize = 0)
    {
        if (!ImageUploadDetailsEnabled)
        {
            return;
        }

        var key = new ImageUploadKey(description.Data.Address, description.Extent.Width,
            description.Extent.Height, description.Extent.Depth, description.Resources.Layers,
            description.Resources.Levels, (uint)description.PixelFormat, (uint)description.TileMode, reason,
            uploadPath, writeAddress, writeSize);
        if (!_imageUploads.TryGetValue(key, out var statistics))
        {
            // Bound diagnostic memory when a frame creates many distinct images.
            if (_imageUploads.Count >= 256)
            {
                _otherImageUploads.Add(description.Data.Size, watchTicks, sourceTicks, recordTicks);
                return;
            }

            statistics = new ImageUploadStatistics();
            _imageUploads.Add(key, statistics);
        }

        statistics.Add(description.Data.Size, watchTicks, sourceTicks, recordTicks);
    }

    private static string FormatImageUploadStatistics(ImageUploadStatistics statistics) =>
        $"uploads={statistics.Count} source_bytes={statistics.SourceBytes} " +
        $"watch_ms={statistics.WatchTicks * 1000.0 / Stopwatch.Frequency:F2} " +
        $"source_ms={statistics.SourceTicks * 1000.0 / Stopwatch.Frequency:F2} " +
        $"record_ms={statistics.RecordTicks * 1000.0 / Stopwatch.Frequency:F2}";

    private static void ReportImageUploads()
    {
        var ranked = _imageUploads.OrderByDescending(static pair =>
            pair.Value.WatchTicks + pair.Value.SourceTicks + pair.Value.RecordTicks).ToArray();
        foreach (var (key, statistics) in ranked.Take(8))
        {
            Console.Error.WriteLine($"[PERF][IMAGE_UPLOAD] address=0x{key.Address:X16} " +
                $"size={key.Width}x{key.Height}x{key.Depth} layers={key.Layers} levels={key.Levels} " +
                $"format={key.Format} tile={key.TileMode} reason={key.Reason} path={key.UploadPath} " +
                $"write_address=0x{key.WriteAddress:X16} write_bytes={key.WriteSize} {FormatImageUploadStatistics(statistics)}");
        }

        foreach (var (_, statistics) in ranked.Skip(8))
        {
            _otherImageUploads.Count += statistics.Count;
            _otherImageUploads.SourceBytes += statistics.SourceBytes;
            _otherImageUploads.WatchTicks += statistics.WatchTicks;
            _otherImageUploads.SourceTicks += statistics.SourceTicks;
            _otherImageUploads.RecordTicks += statistics.RecordTicks;
        }

        if (_otherImageUploads.Count > 0)
        {
            Console.Error.WriteLine($"[PERF][IMAGE_UPLOAD] other=1 {FormatImageUploadStatistics(_otherImageUploads)}");
        }

        _imageUploads.Clear();
        _otherImageUploads = new ImageUploadStatistics();
    }
    private static long _windowStart = Stopwatch.GetTimestamp();
    // The render loop is single-threaded, so plain fields are enough and keep
    // the per-scope cost to two timestamp reads.
    [ThreadStatic] private static Phase _current;
    [ThreadStatic] private static long _lastTimestamp;
    [ThreadStatic] private static int _scopeDepth;
    [ThreadStatic] private static ThreadCounter[]? _threadTicks;
    [ThreadStatic] private static ThreadCounter[]? _threadEntries;

    private static class ResolveCounters
    {
        internal static readonly ThreadCounter[] Ticks = Enumerable.Range(0, (int)Phase.Count).Select(static _ => new ThreadCounter()).ToArray();
        internal static readonly ThreadCounter[] Entries = Enumerable.Range(0, (int)Phase.Count).Select(static _ => new ThreadCounter()).ToArray();
    }

    internal static void AttachResolveWorker()
    {
        if (!Enabled)
        {
            return;
        }

        _threadTicks = ResolveCounters.Ticks;
        _threadEntries = ResolveCounters.Entries;
        _current = Phase.IdleNoQueuedWork;
        _lastTimestamp = Stopwatch.GetTimestamp();
        _scopeDepth = 1;
    }

    internal static void ReportResolveWorker(double seconds, long frames)
    {
        var parts = new List<string>();
        for (var index = 0; index < (int)Phase.Count; index++)
        {
            var ticks = ResolveCounters.Ticks[index].Take();
            var entries = ResolveCounters.Entries[index].Take();
            if (ticks > 0)
            {
                parts.Add(FormattableString.Invariant($"{(Phase)index}={ticks * 1000.0 / Stopwatch.Frequency:F2}ms/n{entries}"));
            }
        }

        Console.Error.WriteLine(FormattableString.Invariant($"[PERF][RESOLVE_MS] window_s={seconds:F1} frames={frames} ") + string.Join(" ", parts));
    }

    /// <summary>The scope returned by <see cref="Measure"/>; disposing it charges the elapsed time.</summary>
    public readonly ref struct Scope
    {
        private readonly Phase _previous;
        private readonly bool _active;

        internal Scope(Phase previous)
        {
            _previous = previous;
            _active = true;
        }

        public void Dispose()
        {
            if (!_active)
            {
                return;
            }

            Charge(_previous);
            _scopeDepth--;
        }

        // Switch sequential work in this scope. Nested scopes must finish first.
        public void SwitchPhase(Phase phase)
        {
            if (!_active)
            {
                return;
            }

            Charge(phase);
            if (_threadEntries is { } threadEntries)
            {
                threadEntries[(int)phase].Increment();
            }
            else
            {
                _entries[(int)phase]++;
            }
        }
    }

    public static Scope Measure(Phase phase)
    {
        if (!Enabled && !_overlayPhases)
        {
            return default;
        }

        var previous = Charge(phase);
        _scopeDepth++;
        if (_threadEntries is { } threadEntries)
        {
            threadEntries[(int)phase].Increment();
        }
        else
        {
            _entries[(int)phase]++;
        }

        return new Scope(previous);
    }

    // Cache calls on other threads must not enter the render-thread counters.
    // Check the switch first to avoid thread-local storage allocation when profiling is disabled.
    /// <summary>
    /// Like <see cref="Measure"/>, but only inside an enclosing scope, so cache
    /// work on other threads does not enter the render-thread counters.
    /// </summary>
    /// <remarks>Backend contract: the measurement entry point backends use.</remarks>
    public static Scope MeasureDetail(Phase phase) =>
        (Enabled || _overlayPhases) && _scopeDepth > 0 ? Measure(phase) : default;

    internal static bool DetailMeasurementsEnabled => Enabled && _scopeDepth > 0;

    /// <summary>The ticks charged to a phase in the current report window; for tests.</summary>
    internal static long PhaseTicks(Phase phase) => Volatile.Read(ref _ticks[(int)phase]);

    /// <summary>
    /// Closes out the running phase and switches to <paramref name="next"/>,
    /// returning the phase that was running.
    /// </summary>
    private static Phase Charge(Phase next)
    {
        var now = Stopwatch.GetTimestamp();
        var previous = _current;
        if (_lastTimestamp != 0 && _lastTimestamp < _overlayCaptureStart)
        {
            _lastTimestamp = _overlayCaptureStart;
        }

        if (_lastTimestamp != 0)
        {
            if (_threadTicks is { } threadTicks)
            {
                threadTicks[(int)previous].Add(now - _lastTimestamp);
            }
            else
            {
                _ticks[(int)previous] += now - _lastTimestamp;
            }

            if ((FrameTraceEnabled || _overlayPhases) && _threadTicks is null)
            {
                _framePhaseTicks[(int)previous] += now - _lastTimestamp;
            }

            if (_overlayTimeline && _threadTicks is null)
            {
                (_overlaySegments ??= new Overlay.RenderSegmentBuffer()).Append((int)previous, _lastTimestamp, now);
            }
        }

        _lastTimestamp = now;
        _current = next;
        return previous;
    }

    /// <summary>
    /// Drives the report from the render thread without counting a frame.
    /// </summary>
    /// <remarks>
    /// A title that presents nothing is the one whose breakdown is wanted most — where the
    /// thread's second goes is the whole question when no frame comes out — and a report
    /// driven only by presented frames never runs there. Callers pass through the same
    /// window check, so this costs a timestamp per call.
    /// </remarks>
    public static void RecordProgress()
    {
        if (!Enabled) return;
        ReportIfWindowElapsed();
    }

    /// <summary>Called once per presented frame; also drives the report.</summary>
    public static void RecordFrame()
    {
        if (Overlay.OverlayTelemetry.Active)
        {
            RecordOverlayFrame();
        }

        if (!Enabled)
        {
            return;
        }

        _frames++;
        Charge(_current);
        var now = Stopwatch.GetTimestamp();
        if (FrameTraceEnabled)
        {
            var traceOffset = (int)(_frameTraceCount % FrameTraceCapacity) * ((int)Phase.Count + 4);
            _frameTrace[traceOffset] = now;
            _frameTrace[traceOffset + 1] = _previousFrameTimestamp == 0 ? 0 : now - _previousFrameTimestamp;
            _frameTrace[traceOffset + 2] = Interlocked.Read(ref _lastSubmissionTimestamp);
            _frameTrace[traceOffset + 3] = Interlocked.Read(ref _submissionCount);
            if (SlowFrameTicks > 0 && _previousFrameTimestamp != 0 && now - _previousFrameTimestamp >= SlowFrameTicks)
            {
                WriteSlowFrame(now - _previousFrameTimestamp);
            }

            Array.Copy(_framePhaseTicks, 0, _frameTrace, traceOffset + 4, (int)Phase.Count);
            Array.Clear(_framePhaseTicks);
            _previousFrameTimestamp = now;
            _frameTraceCount++;
        }

        ReportWindow(now);
    }

    // Hands the frame's phase totals and timeline to the overlay. With the env-var frame trace
    // on, that trace owns (and clears) the per-frame totals; otherwise they are cleared here.
    private static void RecordOverlayFrame()
    {
        var now = Stopwatch.GetTimestamp();
        if (_overlayPhases)
        {
            Charge(_current);
            Overlay.OverlayTelemetry.EndRenderFrame(now, _framePhaseTicks, _overlaySegments);
            if (!FrameTraceEnabled)
            {
                Array.Clear(_framePhaseTicks);
            }

            if (OverlayPhasesSampled)
            {
                // Pause for the frames until the next sample (scopes opened before keep closing normally).
                _overlaySkip = OverlayPhaseSample - 1;
                _overlayCaptureTicks = now - Volatile.Read(ref _overlayCaptureStart);
                _overlayTimeline = false;
                _overlayPhases = false;
            }
        }
        else
        {
            Overlay.OverlayTelemetry.EndRenderFrame(now, null, null);
            _overlaySegments?.Clear();
            if (_overlayPhasesWanted && --_overlaySkip <= 0 &&
                now - Volatile.Read(ref _overlayCaptureStart) >= OverlayPhaseInterval(_overlayCaptureTicks))
            {
                // The next frame is captured from here.
                Array.Clear(_framePhaseTicks);
                Volatile.Write(ref _overlayCaptureStart, now);
                _overlayTimeline = _overlayTimelineWanted;
                _overlayPhases = true;
            }
        }
    }

    private static void WriteSlowFrame(long gapTicks)
    {
        var phases = Enumerable.Range(0, (int)Phase.Count)
            .Where(phase => _framePhaseTicks[phase] > 0)
            .OrderByDescending(phase => _framePhaseTicks[phase])
            .Take(12)
            .Select(phase => $"{(Phase)phase}={_framePhaseTicks[phase] * 1000.0 / Stopwatch.Frequency:F1}");
        Console.Error.WriteLine(
            $"[PERF][SLOW_FRAME] unix_ms={DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()} " +
            $"gap_ms={gapTicks * 1000.0 / Stopwatch.Frequency:F1} {string.Join(" ", phases)}");
    }

    private static void ReportIfWindowElapsed()
    {
        Charge(_current);
        ReportWindow(Stopwatch.GetTimestamp());
    }

    private static void ReportWindow(long now)
    {
        var elapsedTicks = now - _windowStart;
        if (elapsedTicks < _reportSeconds * Stopwatch.Frequency)
        {
            return;
        }

        _windowStart = now;
        var seconds = elapsedTicks / (double)Stopwatch.Frequency;
        var frames = _frames;
        _frames = 0;

        var parts = new List<(Phase Phase, double Percent, long Entries, double Milliseconds)>((int)Phase.Count);
        var accounted = 0L;
        for (var index = 0; index < (int)Phase.Count; index++)
        {
            var phaseTicks = _ticks[index];
            _ticks[index] = 0;
            var entries = _entries[index];
            _entries[index] = 0;
            accounted += phaseTicks;
            if (phaseTicks <= 0)
            {
                continue;
            }

            parts.Add(((Phase)index, phaseTicks * 100.0 / elapsedTicks, entries,
                phaseTicks * 1000.0 / Stopwatch.Frequency));
        }

        parts.Sort(static (left, right) => right.Percent.CompareTo(left.Percent));
        Console.Error.WriteLine(
            $"[PERF][RENDER] {seconds:F1}s fps={frames / seconds:F1} " +
            $"covered={accounted * 100.0 / elapsedTicks:F0}% " +
            string.Join(
                " ",
                parts.Select(part =>
                    $"{part.Phase}={part.Percent:F1}%" +
                    (part.Entries > 0 ? $"/n{part.Entries}" : string.Empty))));

        Console.Error.WriteLine(
            $"[PERF][RENDER_MS] window_s={seconds:F1} frames={frames} " +
            string.Join(" ", parts.Select(part => $"{part.Phase}={part.Milliseconds:F2}ms/n{part.Entries}")));

        GpuWaitSiteProfile.Report();
        ComputeCompileProfile.Report();
        SharpEmu.Libs.Diagnostics.SubmitSiteTally.Report();
        SharpEmu.Libs.Diagnostics.PromotionSiteTally.Report();
        ReportImageUploads();
        BufferUploadProfile.Report();
        if (SharpEmu.Libs.Gpu.Rendering.TessellationProfile.TakeReport() is { } tessellationReport)
        {
            Console.Error.WriteLine(tessellationReport);
        }
        Console.Error.WriteLine(BufferUploadProfile.TakeTotalsReport());
        Console.Error.WriteLine(BufferUploadProfile.TakeDirtyTrackingReport());
        Console.Error.WriteLine(BufferUploadProfile.TakeSyncPointReport());
        Console.Error.WriteLine("[PERF][MATERIALIZE] " + SharpEmu.ShaderCompiler.Resources.MaterializationTally.TakeReport());
        Console.Error.WriteLine(SharpEmu.ShaderCompiler.Resources.ResourceMaterializationCache.TakeReport());
        Console.Error.WriteLine(SharpEmu.ShaderCompiler.Resources.ResourcePlanBuildCounters.TakeReport());
        Console.Error.WriteLine(SharpEmu.ShaderCompiler.Resources.ResourceMaterializationCache.TakeOutcomeReport());
        Console.Error.WriteLine(SharpEmu.Libs.Gpu.Rendering.PendingGpuWrites.TakeReport());
        Console.Error.WriteLine(SharpEmu.Libs.Diagnostics.CommandThreadTally.TakeReport());
        if (SharpEmu.Libs.Ampr.AmprExports.TakeIoReport() is { } amprReport)
        {
            Console.Error.WriteLine(amprReport);
        }
        if (SharpEmu.Libs.Gpu.Pipelines.UnavailableProgramTally.TakeReport() is { } unavailableReport)
        {
            Console.Error.WriteLine(unavailableReport);
        }
        Console.Error.WriteLine(SharpEmu.Libs.Diagnostics.DispatchRunTally.TakeReport());
        Console.Error.WriteLine(SharpEmu.Libs.Agc.AgcExports.TakeResolvePoolReport());
        SharpEmu.Libs.Agc.DcbParseProfile.TryReport();
        Console.Error.WriteLine(SharpEmu.Libs.Diagnostics.PacketHandlerTally.TakeReport());
        Console.Error.WriteLine(SharpEmu.Libs.Gpu.Pipelines.ComputeTickets.TakeReport());
        Console.Error.WriteLine(SharpEmu.Libs.Gpu.Pipelines.ShaderPipelineCache.TakeKeptProgramsReport());
        Console.Error.WriteLine(FormattableString.Invariant(
            $"[PERF][FAST_PATHS] zero_group_skips={Interlocked.Exchange(ref SharpEmu.Libs.Gpu.Rendering.RenderExecutor.ZeroGroupSkips, 0)}"));
        Console.Error.WriteLine(SharpEmu.Libs.Gpu.Pipelines.ShaderPipelineCache.TakeCpuKernelReport());
        Console.Error.WriteLine(SharpEmu.Libs.Gpu.GpuCommands.GpuCommandInterpreter.TakePredicationReport());
        Console.Error.WriteLine(SharpEmu.HLE.Host.HostPreciseClock.TakeMachSleepReport());
        ReportResolveWorker(seconds, frames);
        // The graphics backend's own counters (buffer and image caches, barriers, slices, the
        // relay): the shared engine does not reference that package.
        foreach (var provider in ReportProviders)
        {
            var report = provider();
            if (!string.IsNullOrEmpty(report))
            {
                Console.Error.WriteLine(report);
            }
        }
        SharpEmu.ShaderCompiler.Resources.ResourceMaterializationProfile.WriteReport();
        DescriptorStallProfile.WriteReport();
        SharpEmu.Libs.Diagnostics.AgcRegisterPacketProfile.WriteReport();
        SharpEmu.HLE.GpuMemory.GpuMemoryAccessProfile.WriteReport();
        WindowPollProfile.Report();
        SharpEmu.HLE.GuestMemory.GuestMemoryProfile.WriteReport();
        var commandReads = new List<string>();
        for (var index = 0; index < (int)CommandReadKind.Count; index++)
        {
            if (_commandReadCalls[index] != 0)
            {
                commandReads.Add($"{(CommandReadKind)index}={_commandReadCalls[index]}/bytes{_commandReadBytes[index]}");
            }
            _commandReadCalls[index] = 0;
            _commandReadBytes[index] = 0;
        }
        if (commandReads.Count != 0)
        {
            Console.Error.WriteLine($"[PERF][COMMAND_READS] window_s={seconds:F1} {string.Join(" ", commandReads)} " +
                FormattableString.Invariant($"clean_hits={Interlocked.Exchange(ref _cleanReadHits, 0)} clean_misses={Interlocked.Exchange(ref _cleanReadMisses, 0)}"));
        }
    }

}
