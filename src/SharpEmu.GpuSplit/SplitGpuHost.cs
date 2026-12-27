// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Text;
using SharpEmu.GpuRemote;
using SharpEmu.HLE;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Overlay;
using SharpEmu.Libs.Pad;
using SharpEmu.Libs.Psml;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Libs.VideoOut.Upscaling;
using SharpEmu.ShaderCompiler;

using SharpEmu.Libs.SystemUi;

namespace SharpEmu.GpuSplit;

/// <summary>What the GPU process's composition root gives <see cref="SplitGpuHost"/>.</summary>
[SupportedOSPlatform("macos")]
public sealed record SplitGpuHostOptions
{
    /// <summary>Maps the guest memory the guest process serves under a service name.</summary>
    /// <summary>Maps the guest memory served under a name, with the guest allocator arena at an address (0: none).</summary>
    public Func<string, ulong, SplitGuestMemory> ConnectGuestMemory { get; init; } =
        static (name, arenaAddress) => SplitGuestMemory.Connect(name, arenaAddress);

    /// <summary>
    /// Composes the real backend once guest memory is in place (the Metal backend, its window
    /// options from <see cref="SplitGpuEnvironment.VideoOptions"/>) and returns it.
    /// </summary>
    public required Func<SplitGpuEnvironment, IGuestGpuBackend> ComposeBackend { get; init; }

    /// <summary>Applies window options the guest process sends after the start.</summary>
    public Action<HostVideoOptions>? ConfigureVideo { get; init; }

    /// <summary>Answers whether the presenter drives HDR output.</summary>
    public Func<bool>? QueryHdrOutputSupport { get; init; }

    /// <summary>
    /// Installs the process-wide seams: <see cref="GuestGpuMemoryHook"/>,
    /// <see cref="VideoOutBackendServices.Bridge"/> and <see cref="EndOfPipeEvents.Redirect"/>.
    /// Off only in tests that run both processes' halves in one.
    /// </summary>
    public bool InstallGlobals { get; init; } = true;

    /// <summary>How often the window's input (<see cref="HostWindowInput"/>) is checked for changes; zero sends none.</summary>
    public TimeSpan InputPollInterval { get; init; } = TimeSpan.FromMilliseconds(4);

    /// <summary>
    /// The input thread waits for a change instead of polling every <see cref="InputPollInterval"/>
    /// (which then only spaces consecutive messages). SHARPEMU_SPLIT_INPUT_POLL=1 turns it off.
    /// </summary>
    public bool InputWakeOnChange { get; init; } =
        Environment.GetEnvironmentVariable("SHARPEMU_SPLIT_INPUT_POLL") != "1";
}

/// <summary>What the backend is composed over in the GPU process.</summary>
public sealed record SplitGpuEnvironment(GuestGpuMemory Memory, ICpuMemory AddressSpace, HostVideoOptions? VideoOptions);

/// <summary>
/// Process B of the split (docs/macos/split-protocol.md): turns what the guest process sends into
/// calls of the real GPU backend, and the backend's calls into the guest's state into messages
/// back. Installed as the <see cref="GpuProcessClient.Service"/> of the GPU host.
/// </summary>
/// <remarks>
/// <para><b>Start.</b> The guest process's first split record (<see cref="GpuRemoteMessage.SplitStart"/>)
/// names its guest memory; this connects it (<see cref="SplitGuestMemory"/>), builds the address
/// space and the GPU memory manager over it, installs the seams, composes the backend and answers
/// <see cref="GpuRemoteMessage.SplitReady"/>.</para>
///
/// <para><b>Threads and the rule that keeps them apart.</b> Records arrive on the client's ring
/// thread in ring order; calls on its call threads. The ring thread never waits for the guest
/// process: a guest thread holding the video-out lock may be blocked writing into a full ring,
/// and a call into the guest from here would need that lock. So what the ring thread runs that
/// would ask the guest - the backend's title id, HDR state and GPU name - is answered from copies
/// or sent one way (<see cref="RemoteVideoOutBridge"/>), and a flip refused here is reported as a
/// record. Calls that must come after the guest's earlier records (a frame boundary, a bracket, a
/// managed write) wait until the ring thread has handled as many records as the guest had
/// written; the guest's write faults never wait for the ring.</para>
///
/// <para><b>Page protections.</b> Every protection the page guard derives is sent to the guest
/// process, numbered (<see cref="IProtectionRequests"/>), and acknowledged through
/// <see cref="SplitSharedState.ProtectApplied"/>. Every call that changes watches waits for its
/// protections before it answers - a fault waits for the ones that let its retry pass, a span
/// change for the ones over memory the guest is about to unmap or remap - so the guest never acts
/// on a page whose protection is still on its way.</para>
/// </remarks>
[SupportedOSPlatform("macos")]
public sealed class SplitGpuHost : IGpuHostService, IProtectionRequests, IDisposable
{
    private const long ProtectTimeoutNanoseconds = 30_000_000_000;
    // A reverse call is never retried (a flip reservation must not happen twice) and an abandoned
    // one is dropped unserved, so it waits as long as the guest's own long calls do.
    private const long ReverseTimeoutNanoseconds = 600_000_000_000;

    // Under the guest process's 10-minute call timeout, so B answers (or gives up) first and a
    // bracket or unregistration is never left behind a call the guest abandoned.
    private static readonly TimeSpan LongWait = TimeSpan.FromMinutes(9);

    // How long a CPU write announced by the guest holds a call thread while a writeback under it is in flight; the guest
    // announces it again after that. Bounded because the worker may be parked in a bracket, where it commits nothing,
    // until another call ends the bracket: writes waiting without a bound could hold every call thread by then.
    private const int CpuWriteWaitMilliseconds = 1000;
    private static readonly TimeSpan BracketWorkWait = TimeSpan.FromMinutes(9);
    private const int MaxReports = 16;

    [ThreadStatic]
    private static bool t_onRingThread;

    private readonly GpuRemoteChannel _channel;
    private readonly SplitWriter _writer;

    /// <summary>The B → A ring's writer (tests).</summary>
    internal SplitWriter Writer => _writer;
    private readonly SplitGpuHostOptions _options;
    private SplitSharedState? _state;
    private readonly object _barrierGate = new();
    private readonly ConcurrentDictionary<ulong, WorkerBracket> _brackets = new();
    // Frame boundaries the ring thread queued, by A's ticket, until A's wait call takes them.
    private readonly ConcurrentDictionary<ulong, (IdleOutcome Outcome, Func<IdleOutcome>? Wait)> _frameBoundaries = new();
    private SplitGuestMemory? _guestMemory;
    private RemoteGuestAddressSpace? _space;
    private GuestGpuMemory? _memory;
    private IGuestGpuBackend? _backend;
    private RemoteVideoOutBridge? _bridge;
    private volatile bool _ready;
    private volatile bool _stopping;
    private ulong _handled;
    // What this GPU host was given and what it reported back, for the summary line at exit.
    private long _submissions;
    private long _flipRequests;
    private long _flipsRefused;
    private readonly long[] _flipEventsSent = new long[8];
    private int _barrierWaiters;
    private ulong _protectSequence;
    private long _nextBracket;
    private int _reports;
    private SharpEmu.HLE.Host.HostHelperThread? _inputThread;
    private Thread? _progressThread;
    private readonly ManualResetEventSlim _progressStop = new();
    private byte[]? _frame;

    // The root buffer of the submission whose SubmitCommandBytes pieces are arriving (rented; the submission returns it).
    private byte[]? _commandCopy;
    private ulong _commandCopySubmission;
    private uint _commandCopyTotal;
    private uint _commandCopyReceived;
    private uint _frameWidth;
    private uint _frameHeight;
    private uint _frameReceived;
    private bool _globalsInstalled;
    // Set with the globals, read by the message loop.
    private GpuWriteReachCache? _writeReach;

    public SplitGpuHost(GpuRemoteChannel channel, object outboundLock, SplitGpuHostOptions options)
    {
        ArgumentNullException.ThrowIfNull(channel);
        ArgumentNullException.ThrowIfNull(options);
        _channel = channel;
        _writer = new SplitWriter(channel, channel.Outbound, outboundLock);
        TransportStats.Role = "B";
        TransportStats.Extra = static () => (TransportPathStats.TakeSummary() + " " + WorkerBracket.TakeParkSummary()).Trim();
        TransportStats.Start();
        _options = options;
        GuestOverlayLayers = new RemoteOverlayLayers(Report);
        SystemUiWindowSink = new SplitSystemUiWindow(_writer, Report);
        InputWindowSink = new SplitInputWindow(_writer, Report);
    }

    /// <summary>The window's immersive mouse and controller sink here (protocol 21).</summary>
    internal SplitInputWindow InputWindowSink { get; }

    /// <summary>The window's system UI sink here: its keys and state go to the guest process's menu (protocol 20).</summary>
    internal SplitSystemUiWindow SystemUiWindowSink { get; }

    /// <summary>The overlay layers the guest process painted, for the presenter here.</summary>
    internal RemoteOverlayLayers GuestOverlayLayers { get; }

    /// <summary>True once the start succeeded and the backend is composed.</summary>
    public bool IsReady => _ready;

    /// <summary>Split records handled so far.</summary>
    public ulong HandledRecords => Volatile.Read(ref _handled);

    /// <summary>
    /// One line for the end of the GPU process: the graphics and compute submissions and the video-out flips the guest
    /// process sent, and what came of each flip as reported back to it (presented, discarded, cancelled, refused). Every
    /// accepted flip ends in exactly one of presented, discarded or cancelled, so after a clean run
    /// <c>flips = flips_refused + flips_presented + flips_discarded + flips_cancelled</c>.
    /// </summary>
    public string Summary =>
        $"[GPU-SPLIT] GPU host summary records={HandledRecords} " +
        $"submissions={Interlocked.Read(ref _submissions)} flips={Interlocked.Read(ref _flipRequests)} " +
        $"flips_refused={Interlocked.Read(ref _flipsRefused)} " +
        $"flips_presented={FlipEventsSent(GpuSplitFlipEvent.Presented)} " +
        $"flips_discarded={FlipEventsSent(GpuSplitFlipEvent.Discarded)} " +
        $"flips_cancelled={FlipEventsSent(GpuSplitFlipEvent.Cancelled)} " +
        $"flips_completed_on_gpu={FlipEventsSent(GpuSplitFlipEvent.CompleteOnGpu)}";

    private long FlipEventsSent(GpuSplitFlipEvent kind) =>
        (uint)kind < (uint)_flipEventsSent.Length ? Interlocked.Read(ref _flipEventsSent[(uint)kind]) : 0;

    public GuestGpuMemory? Memory => _memory;

    internal RemoteGuestAddressSpace? AddressSpace => _space;

    internal RemoteVideoOutBridge? VideoOut => _bridge;

    internal SplitGuestMemory? GuestMemory => _guestMemory;

    /// <summary>True on the thread that drains the guest process's ring (see the type remarks).</summary>
    internal static bool OnRingThread => t_onRingThread;

    // ---- records (ring thread) ----

    public void HandleRecord(uint type, ReadOnlySpan<byte> payload)
    {
        t_onRingThread = true;
        var traced = SharpEmu.HLE.Diagnostics.FrameTrace.Begin();
        try
        {
            Dispatch((GpuRemoteMessage)type, payload);
        }
        finally
        {
            var handled = Interlocked.Increment(ref _handled);
            SharpEmu.HLE.Diagnostics.FrameTrace.Span(SharpEmu.HLE.Diagnostics.FrameTraceKind.Receive, traced, handled, sub: (byte)type);
            if (Volatile.Read(ref _barrierWaiters) != 0)
            {
                lock (_barrierGate)
                {
                    Monitor.PulseAll(_barrierGate);
                }
            }
        }
    }

    private void Dispatch(GpuRemoteMessage type, ReadOnlySpan<byte> payload)
    {
        if (type == GpuRemoteMessage.SplitStart)
        {
            Start(payload);
            return;
        }

        if (!_ready)
        {
            Report($"A {type} record arrived before the GPU process was ready; it is dropped.");
            return;
        }

        var backend = _backend!;
        switch (type)
        {
            case GpuRemoteMessage.SubmitCommandStream:
            {
                var message = GpuSplitWire.Read<SubmitCommandStreamMessage>(payload);
                TransportStats.NoteSubmissionArrived(message.SentClockLow);
                Interlocked.Increment(ref _submissions);
                _ = _guestMemory!.Replica.Sync(message.ViewLogSequence);
                // The submission is built here; its mapping-table version is the guest's (A's), from when it submitted.
                CommandSubmission.AmbientRegionVersion = message.RegionVersion;
                Volatile.Read(ref _writeReach)?.NoteVersion(message.RegionVersion);
                try
                {
                    backend.SubmitCommandStream(_space!, message.Queue, message.Address, message.DwordCount, message.SubmissionId,
                        TakeCommandCopy(in message));
                }
                finally
                {
                    CommandSubmission.AmbientRegionVersion = null;
                }

                break;
            }

            case GpuRemoteMessage.SubmitCommandBytes:
                TakeCommandBytes(payload);
                break;

            case GpuRemoteMessage.FlipRequest:
            {
                var message = GpuSplitWire.Read<FlipRequestMessage>(payload);
                Interlocked.Increment(ref _flipRequests);
                _bridge!.NoteHdrRequested(message.HdrRequested != 0);
                if (!backend.TrySubmitGuestImage(
                        message.VideoOutHandle, message.DisplayBufferIndex, message.Address, message.Width, message.Height,
                        message.PitchInPixel, message.FlipRequestId))
                {
                    Interlocked.Increment(ref _flipsRefused);
                    SendFlipEvent(GpuSplitFlipEvent.Refused, message.FlipRequestId);
                }

                break;
            }

            case GpuRemoteMessage.CpuWrite:
            {
                // By the time a record is read the write may have landed: nothing may be put under it.
                var message = GpuSplitWire.Read<CpuWriteMessage>(payload);
                _memory!.MarkCpuWriteLanded(message.Address, message.Size);
                break;
            }

            case GpuRemoteMessage.ShaderHeader:
            {
                var snapshot = SplitConvert.ShaderSnapshotFromWire(payload, out var code);
                AgcBackendServices.MirrorShaderSnapshot(code, snapshot);
                break;
            }

            case GpuRemoteMessage.CreatedShader:
            {
                var message = GpuSplitWire.Read<CreatedShaderMessage>(payload);
                var header = payload[Unsafe.SizeOf<CreatedShaderMessage>()..];
                if (header.Length != message.HeaderLength)
                {
                    throw new InvalidDataException(
                        $"A CreatedShader record of {payload.Length} bytes says a header of {message.HeaderLength} bytes follows.");
                }

                AgcBackendServices.MirrorCreatedShader(_space!, message.CodeAddress, message.HeaderAddress, header.ToArray(), message.Thread);
                break;
            }

            case GpuRemoteMessage.TessellationRings:
            {
                var message = GpuSplitWire.Read<TessellationRingsMessage>(payload);
                TessellationRings.TessFactorRing = message.FactorRing;
                TessellationRings.TessFactorRingSize = message.FactorRingSize;
                TessellationRings.SetOffchip(message.OffchipBuffer, message.OffchipParameter);
                break;
            }

            case GpuRemoteMessage.FusedProgram:
            {
                var descriptor = SplitConvert.FusedDescriptorFromWire(payload, out var message);
                Gen5ShaderTranslator.MirrorFusedProgram(
                    _space!, message.Entry, message.EntryHeader, message.Continuation, message.ContinuationHeader, descriptor);
                break;
            }

            case GpuRemoteMessage.Control:
            {
                var control = GpuSplitWire.Read<ControlMessage>(payload);
                if ((GpuSplitControl)control.Kind == GpuSplitControl.MouseCapture)
                {
                    InputWindowSink.TakeCapture(control.Width);
                    break;
                }

                RunControl(backend, control);
                break;
            }

            case GpuRemoteMessage.InputSettings:
                InputWindowSink.TakeSettings(payload);
                break;

            case GpuRemoteMessage.HostFrame:
                TakeHostFrame(backend, payload);
                break;

            case GpuRemoteMessage.OverlayLayer:
                GuestOverlayLayers.Take(payload);
                break;

            case GpuRemoteMessage.SystemUiRequest:
                SystemUiWindowSink.TakeRequest(GpuSplitWire.Read<SystemUiRequestMessage>(payload));
                break;

            case GpuRemoteMessage.PausedFrame:
                SystemUiWindowSink.TakePausedPiece(payload);
                break;

            case GpuRemoteMessage.GamepadOutput:
                ApplyGamepadOutput(GpuSplitWire.Read<GamepadOutputMessage>(payload));
                break;

            case GpuRemoteMessage.VideoOptions:
                _options.ConfigureVideo?.Invoke(SplitConvert.FromWire(GpuSplitWire.Read<VideoOptionsWire>(payload)));
                break;

            case GpuRemoteMessage.FrameBoundary:
            {
                // In ring order, behind the submissions A sent before it; A's wait call collects it.
                // A session shutting down leaves the whole SubmitDone (its worker teardown) to the call thread.
                var message = GpuSplitWire.Read<FrameBoundaryMessage>(payload);
                var space = _space!;
                Func<IdleOutcome>? wait = () => backend.SubmitDone(space);
                var outcome = HostSessionControl.IsShutdownRequested
                    ? IdleOutcome.Completed
                    : backend.BeginSubmitDone(space, out wait);
                _frameBoundaries[message.Ticket] = (outcome, wait);
                break;
            }

            default:
                Report($"Ignoring split record type {type} ({payload.Length} bytes).");
                break;
        }
    }

    private void Start(ReadOnlySpan<byte> payload)
    {
        if (_ready || _guestMemory is not null)
        {
            Report("A second split start was ignored.");
            return;
        }

        try
        {
            var start = GpuSplitWire.Read<SplitStartMessage>(payload);
            var textStart = Unsafe.SizeOf<SplitStartMessage>();
            if (payload.Length < textStart + start.ServiceNameLength + start.TitleIdLength)
            {
                throw new InvalidDataException("The split start is shorter than the names it announces.");
            }

            var serviceName = Encoding.UTF8.GetString(payload.Slice(textStart, (int)start.ServiceNameLength));
            var titleId = Encoding.UTF8.GetString(payload.Slice(textStart + (int)start.ServiceNameLength, (int)start.TitleIdLength));
            var video = start.HasVideoOptions != 0 ? SplitConvert.FromWire(start.Video) : null;
            var pro = ((GpuSplitConsoleFlags)start.ConsoleFlags & GpuSplitConsoleFlags.Pro) != 0;
            var quality = start.UpscalingQuality == 0 ? (SuperResolutionQuality?)null : (SuperResolutionQuality)(start.UpscalingQuality - 1);
            if (quality is { } known && !Enum.IsDefined(known))
            {
                throw new InvalidDataException($"The split start names an unknown upscaling quality ({start.UpscalingQuality}).");
            }

            var plan = start.PlanOutputWidth == 0
                ? (SuperResolutionPlan?)null
                : new SuperResolutionPlan(start.PlanRenderWidth, start.PlanRenderHeight, start.PlanOutputWidth, start.PlanOutputHeight);

            // A region made without the split's block (a plain GPU host start) cannot carry it.
            _state = new SplitSharedState(_channel);
            _guestMemory = _options.ConnectGuestMemory(serviceName, start.ArenaAddress);
            _ = _guestMemory.Replica.Sync(start.ViewLogSequence);
            _space = new RemoteGuestAddressSpace(
                _guestMemory.Mirror, _guestMemory.Translator, _guestMemory.Replica, _guestMemory.ChunkBytes,
                _guestMemory.ObjectBytes, this, _state)
            {
                PendingWritebacks = PendingWritebackPages.Enabled ? new PendingWritebackPages(_state) : null,
            };
            _memory = new GuestGpuMemory(_space);
            _bridge = new RemoteVideoOutBridge(this, titleId, start.HdrRequested != 0, _state.AgcBuffers);
            if (_options.InstallGlobals)
            {
                GuestGpuMemoryHook.Attach(_memory);
                VideoOutBackendServices.Bridge = _bridge;
                EndOfPipeEvents.Redirect = new InterruptSink(this);
                // The overlay counts guest flip submissions, which happen in the guest process;
                // this one presents every guest frame, so it counts those instead (else 0 fps).
                PerfOverlay.UsePresentedGuestFrameTiming();
                // The system dialogs' overlay layers are painted in the guest process, for the
                // drawable here; the window's typed text goes there.
                OverlayLayerOutput.Source = GuestOverlayLayers;
                OverlayLayerOutput.SurfaceChanged += SendOverlaySurface;
                HostWindowInput.TextForwarder = SendTypedText;
                // The window's menu and screenshot keys, pointer and state go to the guest process's system menu.
                SystemUiWindow.Sink = SystemUiWindowSink;
                // The window's mouse capture follows the guest process's wish; its motion and controller go there.
                InputWindow.Sink = InputWindowSink;
                // The console model the guest process runs, for what the backend decides by it (PSSR, its capture).
                ConsoleHardware.Configure(pro);
                // Its PS5-mode upscaling: whether it is on (capture) and the size the upscaler stops at.
                SuperResolutionSettings.Adopt(quality, plan);
                // The window here reads the screen's refresh rate; the video-out exports there answer from it.
                HostVideoHost.DisplayRefreshRateChanged += SendDisplayRefreshRate;
                // The GPU worker's compile waits hold the guest process's long sleeps (SplitSharedState).
                HostCompileStall.Shared.Publisher = _state;
                // The guest clock holds made here (compile waits, the frame pacer) hold the guest process's clock.
                _forwardGuestClock = ForwardGuestClock;
                GuestClockHold.Forward = _forwardGuestClock;
                // The guest's mapping table (and its protections) lives in the guest process: the GPU backend asks it
                // whether a shader store could have reached bytes it is about to read (protected reads). A failed call
                // answers "may have", which keeps the wait.
                var reach = new GpuWriteReachCache((address, size, version) =>
                    CallGuest(GpuRemoteReverseOpcode.MayGpuWriteSince,
                        new GpuWriteReachRequest { Address = address, Size = size, Version = version },
                        out ValueResponse answer) && answer.Value is (long)GpuWriteReach.None or (long)GpuWriteReach.MayHave
                        ? (GpuWriteReach)answer.Value
                        : GpuWriteReach.Unknown);
                Volatile.Write(ref _writeReach, reach);
                GpuWriteProtection.Use(reach);
                _globalsInstalled = true;
            }

            _backend = _options.ComposeBackend(new SplitGpuEnvironment(_memory, _space, video));
            _ready = true;
            if (_globalsInstalled)
            {
                var (width, height) = OverlayLayerOutput.Surface;
                SendOverlaySurface(width, height);
                SendDisplayRefreshRate(HostVideoHost.DisplayRefreshRate);
            }

            StartInputPoll();
            StartProgressPublisher();
            StartReplicaFollower();
            Console.Error.WriteLine(
                $"[GPU-SPLIT][INFO] GPU process ready: {_backend.BackendName}, title {titleId}, guest memory {serviceName}, " +
                $"console {(pro ? "PS5 Pro" : "PS5")}{(quality is null ? "" : $", upscaling {quality}")}.");
            SendReady(GpuSplitStatus.Ok, null);
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"[GPU-SPLIT][ERROR] The GPU process could not start: {exception}");
            SendReady(GpuSplitStatus.Failed, exception.Message);
        }
    }

    private void SendReady(int status, string? error)
    {
        var ready = new SplitReadyMessage { Status = status, ReplicaBase = _guestMemory?.Replica.Base ?? 0 };
        var text = Encoding.UTF8.GetBytes(error ?? string.Empty);
        ready.ErrorLength = Math.Min(text.Length, 1024);
        _ = _writer.Write(GpuRemoteMessage.SplitReady, in ready, text.AsSpan(0, ready.ErrorLength));
    }

    private static void RunControl(IGuestGpuBackend backend, in ControlMessage control)
    {
        switch ((GpuSplitControl)control.Kind)
        {
            case GpuSplitControl.EnsureStarted:
                backend.EnsureStarted(control.Width, control.Height);
                break;
            case GpuSplitControl.HideSplashScreen:
                backend.HideSplashScreen();
                break;
            case GpuSplitControl.RequestClose:
                // The guest process is leaving: the worker's teardown and the window follow, off
                // the ring thread (the teardown joins the worker, which may be in a call to the guest).
                HostSessionControl.RequestShutdown("the guest process closed the GPU backend");
                new Thread(backend.RequestClose) { IsBackground = true, Name = "SharpEmu GPU split close" }.Start();
                break;
            case GpuSplitControl.CountShaderCompilation:
                backend.CountShaderCompilation();
                break;
            case GpuSplitControl.TextInput:
                HostWindowInput.SetPeerWantsText(control.Width != 0);
                break;
        }
    }

    // A root buffer arrives in pieces of at most one record each, written back to back before its submission.
    private void TakeCommandBytes(ReadOnlySpan<byte> payload)
    {
        var header = GpuSplitWire.Read<SubmitCommandBytesMessage>(payload);
        var piece = payload[Unsafe.SizeOf<SubmitCommandBytesMessage>()..];
        if (header.Offset == 0)
        {
            DropCommandCopy();
            if (header.TotalBytes == 0)
            {
                return;
            }

            _commandCopy = System.Buffers.ArrayPool<byte>.Shared.Rent((int)header.TotalBytes);
            _commandCopySubmission = header.SubmissionId;
            _commandCopyTotal = header.TotalBytes;
            _commandCopyReceived = 0;
        }
        else if (_commandCopy is null || header.SubmissionId != _commandCopySubmission || header.TotalBytes != _commandCopyTotal ||
                 header.Offset != _commandCopyReceived)
        {
            // An unreadable piece (no total) was reported by A; anything else is a broken sequence. The submission
            // finds no copy and says so.
            DropCommandCopy();
            return;
        }

        if ((ulong)header.Offset + (ulong)piece.Length > header.TotalBytes)
        {
            throw new InvalidDataException("A command buffer piece reaches past its buffer.");
        }

        piece.CopyTo(_commandCopy.AsSpan((int)header.Offset));
        _commandCopyReceived = header.Offset + (uint)piece.Length;
    }

    // The copy the pieces before this submission made, handed to the backend; null when none was sent. A copy that
    // was sent and did not arrive whole is counted and reported, and the submission walks guest memory.
    private object? TakeCommandCopy(in SubmitCommandStreamMessage message)
    {
        if (message.CopiedBytes == 0)
        {
            DropCommandCopy();
            return null;
        }

        if (_commandCopy is not { } copy || _commandCopySubmission != message.SubmissionId ||
            _commandCopyTotal != message.CopiedBytes || _commandCopyReceived != message.CopiedBytes ||
            (ulong)message.CopiedBytes != (ulong)message.DwordCount * sizeof(uint))
        {
            SubmitCapture.NoteRefusal(
                $"the copy of submission {message.SubmissionId} ({message.CopiedBytes} bytes) did not reach the GPU process whole " +
                $"(have {(_commandCopy is null ? "none" : $"submission {_commandCopySubmission}, {_commandCopyReceived} of {_commandCopyTotal} bytes")})");
            DropCommandCopy();
            return null;
        }

        _commandCopy = null;
        return SubmitCapture.PacketsCopy(copy, (int)message.CopiedBytes);
    }

    private void DropCommandCopy()
    {
        if (_commandCopy is { } copy)
        {
            _commandCopy = null;
            System.Buffers.ArrayPool<byte>.Shared.Return(copy);
        }
    }

    // A frame arrives in pieces of at most one record each, written back to back.
    private void TakeHostFrame(IGuestGpuBackend backend, ReadOnlySpan<byte> payload)
    {
        var header = GpuSplitWire.Read<HostFrameMessage>(payload);
        var piece = payload[Unsafe.SizeOf<HostFrameMessage>()..];
        if (header.Offset == 0 || _frame is null || _frame.Length != header.TotalBytes ||
            _frameWidth != header.Width || _frameHeight != header.Height || _frameReceived != header.Offset)
        {
            if (header.Offset != 0)
            {
                Report("A host frame piece arrived out of order; the frame is dropped.");
                _frame = null;
                return;
            }

            _frame = new byte[header.TotalBytes];
            _frameWidth = header.Width;
            _frameHeight = header.Height;
            _frameReceived = 0;
        }

        if ((ulong)header.Offset + (ulong)piece.Length > (ulong)_frame.Length)
        {
            throw new InvalidDataException("A host frame piece reaches past its frame.");
        }

        piece.CopyTo(_frame.AsSpan((int)header.Offset));
        _frameReceived = header.Offset + (uint)piece.Length;
        if (_frameReceived == header.TotalBytes)
        {
            var frame = _frame;
            _frame = null;
            backend.Submit(frame, header.Width, header.Height);
        }
    }

    private static void ApplyGamepadOutput(in GamepadOutputMessage message)
    {
        if (HostWindowInputSource.Current is not { } input)
        {
            return;
        }

        switch ((GpuSplitGamepadOutput)message.Kind)
        {
            case GpuSplitGamepadOutput.Rumble:
                input.SetRumble(message.A, message.B);
                break;
            case GpuSplitGamepadOutput.HapticRumble:
                input.SetHapticRumble(message.A, message.B, message.DurationMs);
                break;
            case GpuSplitGamepadOutput.TriggerRumble:
                input.SetTriggerRumble((message.Flags & 1) != 0 ? message.A : null, (message.Flags & 2) != 0 ? message.B : null);
                break;
            case GpuSplitGamepadOutput.AdaptiveTriggers:
                input.SetAdaptiveTriggerEffect(SplitConvert.FromWire(message.Left), SplitConvert.FromWire(message.Right));
                break;
            case GpuSplitGamepadOutput.Lightbar:
                input.SetLightbar(message.A, message.B, message.C);
                break;
            case GpuSplitGamepadOutput.ResetLightbar:
                input.ResetLightbar();
                break;
            case GpuSplitGamepadOutput.ResetOrientation:
                HostWindowInput.ResetMotionOrientation(forwardToOutput: false);
                break;
            case GpuSplitGamepadOutput.TiltCorrection:
                HostWindowInput.SetMotionTiltCorrection(message.A != 0, forwardToOutput: false);
                break;
        }
    }

    // ---- calls (call threads) ----

    public int HandleCall(uint opcode, ReadOnlySpan<byte> request, Span<byte> response, out int status)
    {
        var traced = SharpEmu.HLE.Diagnostics.FrameTrace.Begin();
        var length = AnswerCall(opcode, request, response, out status);
        SharpEmu.HLE.Diagnostics.FrameTrace.Span(SharpEmu.HLE.Diagnostics.FrameTraceKind.Serve, traced, opcode);
        return length;
    }

    private int AnswerCall(uint opcode, ReadOnlySpan<byte> request, Span<byte> response, out int status)
    {
        status = GpuSplitStatus.Ok;
        if (!_ready)
        {
            status = GpuSplitStatus.NotReady;
            return 0;
        }

        try
        {
            switch ((GpuRemoteSyncOpcode)opcode)
            {
                case GpuRemoteSyncOpcode.SubmitDone:
                {
                    var call = GpuSplitWire.Read<BarrierRequest>(request);
                    if (!WaitForRecords(call.Barrier, LongWait))
                    {
                        status = GpuSplitStatus.Failed;
                        return 0;
                    }

                    var outcome = _backend!.SubmitDone(_space!);
                    return GpuSplitWire.Write(response, new IdleOutcomeResponse { Outcome = (int)outcome });
                }

                case GpuRemoteSyncOpcode.WaitFrameBoundary:
                {
                    var call = GpuSplitWire.Read<FrameBoundaryWaitRequest>(request);
                    if (!WaitForRecords(call.Barrier, LongWait) ||
                        !_frameBoundaries.TryRemove(call.Ticket, out var boundary))
                    {
                        status = GpuSplitStatus.Failed;
                        return 0;
                    }

                    var outcome = boundary.Outcome == IdleOutcome.Completed && boundary.Wait is { } wait
                        ? wait()
                        : boundary.Outcome;
                    return GpuSplitWire.Write(response, new IdleOutcomeResponse { Outcome = (int)outcome });
                }

                case GpuRemoteSyncOpcode.BracketBegin:
                    return BeginBracket(GpuSplitWire.Read<BracketBeginRequest>(request), response, out status);

                case GpuRemoteSyncOpcode.BracketEnd:
                {
                    var call = GpuSplitWire.Read<BracketEndRequest>(request);
                    if (!_brackets.TryRemove(call.BracketId, out var bracket))
                    {
                        status = GpuSplitStatus.Failed;
                        return 0;
                    }

                    var replica = _guestMemory!.Replica;
                    if (!bracket.End(() => replica.Sync(call.ViewLogSequence), LongWait))
                    {
                        Report($"GPU worker bracket {call.BracketId} did not end in time.");
                    }

                    _ = WaitApplied(LastRequested);
                    return 0;
                }

                case GpuRemoteSyncOpcode.Fault:
                {
                    var call = GpuSplitWire.Read<FaultRequest>(request);
                    var memory = _memory!;
                    // SHARPEMU_DIAG_FRAME_OVERLAP=1: a page the diagnostic armed is counted and let go
                    // first; the stores run as well only when another watcher still holds it.
                    var overlapBlocked = false;
                    var overlap = SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled &&
                        SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.TryHandleFault((FaultKind)call.Kind, call.Address, out overlapBlocked);
                    bool handled;
                    using (SharpEmu.HLE.GpuMemory.GuestWriteWait.Enter(CpuWriteWaitMilliseconds))
                    {
                        handled = (overlap && !overlapBlocked) || (call.Kind == (uint)FaultKind.Write
                            ? memory.Images?.MarkCpuWrite(call.Address, call.Size) ?? false
                            : memory.Buffers?.DownloadToCpu(call.Address, call.Size) ?? false) || overlap;
                    }

                    // The store may have dropped watches: the guest retries the access as soon as
                    // this answers, so their protections must be in place first.
                    _ = WaitApplied(LastRequested);
                    // No store held the page: its watch may have gone between the fault and this
                    // call. Its restoration version lets the guest retry the store once
                    // (GuestGpuMemory.TryRetryReleasedWrite does this from the guard in one process).
                    var restoration = !handled && call.Kind == (uint)FaultKind.Write
                        ? memory.Pages.GetWriteRestorationVersion(call.Address)
                        : 0;
                    return GpuSplitWire.Write(response, new HandledResponse { Handled = handled ? 1u : 0u, RestorationVersion = restoration });
                }

                case GpuRemoteSyncOpcode.CpuWrite:
                {
                    var call = GpuSplitWire.Read<CpuWriteRequest>(request);
                    if (!WaitForRecords(call.Barrier, LongWait))
                    {
                        status = GpuSplitStatus.Failed;
                        return 0;
                    }

                    // A fence wait this write meets names the guest's writer, not this thread.
                    bool handled;
                    bool again;
                    using (SharpEmu.HLE.GpuMemory.GuestWriteOrigin.Enter(
                               (SharpEmu.HLE.GpuMemory.GuestWriteKind)call.Origin, (int)Math.Max(call.ThreadId, 1)))
                    using (SharpEmu.HLE.GpuMemory.GuestWriteWait.Enter(CpuWriteWaitMilliseconds))
                    {
                        handled = _memory!.MarkCpuWrite(call.Address, call.Size);
                        again = SharpEmu.HLE.GpuMemory.GuestWriteWait.CutShort;
                    }

                    return GpuSplitWire.Write(response, new HandledResponse { Handled = handled ? 1u : 0u, Again = again ? 1u : 0u });
                }

                case GpuRemoteSyncOpcode.SpanRegister:
                {
                    var call = GpuSplitWire.Read<SpanRequest>(request);
                    _memory!.Register(call.Address, call.Size, (GuestPageProtection)call.Protection);
                    // The guest applies no protection of its own for the span (IGuestSpanObserver):
                    // when ours did not land, it falls back to the plain guest protection.
                    if (!WaitApplied(LastRequested))
                    {
                        status = GpuSplitStatus.Failed;
                    }

                    return 0;
                }

                case GpuRemoteSyncOpcode.SpanProtect:
                {
                    var call = GpuSplitWire.Read<SpanRequest>(request);
                    var handled = _memory!.NoteProtected(call.Address, call.Size, (GuestPageProtection)call.Protection);
                    if (!WaitApplied(LastRequested))
                    {
                        status = GpuSplitStatus.Failed;
                    }

                    return GpuSplitWire.Write(response, new HandledResponse { Handled = handled ? 1u : 0u });
                }

                case GpuRemoteSyncOpcode.SpanUnregister:
                {
                    var call = GpuSplitWire.Read<SpanRequest>(request);
                    Unregister([new GuestSpan(call.Address, call.Size)], call.BracketId);
                    return 0;
                }

                case GpuRemoteSyncOpcode.SpanUnregisterList:
                {
                    var call = GpuSplitWire.Read<SpanListRequest>(request);
                    var ranges = MemoryMarshal.Cast<byte, SpanListRange>(request[Unsafe.SizeOf<SpanListRequest>()..]);
                    if (call.Count == 0 || call.Count > (uint)ranges.Length)
                    {
                        status = GpuSplitStatus.Failed;
                        return 0;
                    }

                    var spans = new GuestSpan[call.Count];
                    for (var index = 0; index < spans.Length; index++)
                    {
                        spans[index] = new GuestSpan(ranges[index].Address, ranges[index].Size);
                    }

                    Unregister(spans, call.BracketId);
                    return 0;
                }

                case GpuRemoteSyncOpcode.ResidencyRange:
                    MirrorResidencyRange(GpuSplitWire.Read<ResidencyRangeRequest>(request));
                    return 0;

                case GpuRemoteSyncOpcode.Query:
                    return Query(GpuSplitWire.Read<QueryRequest>(request), response);

                case GpuRemoteSyncOpcode.PssrCapture:
                    return PssrCapture(GpuSplitWire.Read<PssrCaptureRequest>(request), response, out status);

                default:
                    status = GpuSplitStatus.UnknownOpcode;
                    return 0;
            }
        }
        catch (InvalidDataException exception)
        {
            Report($"Malformed call {opcode}: {exception.Message}");
            status = GpuSplitStatus.Malformed;
            return 0;
        }
    }

    // A PRT aperture or the AMM area the guest process's kernel set, moved or dropped (PartiallyResidentRanges): image
    // reads here answer from it as the kernel answers there (ResidentImageBacking), and an aperture the kernel registered
    // as lazily backed GPU memory is registered with this process's manager as GuestGpuMemoryHook.NoteLazyRange does
    // there, so a managed write into it reaches the caches here and the ledger stays the guest process's.
    private void MirrorResidencyRange(in ResidencyRangeRequest call)
    {
        var range = new PartiallyResidentRanges.Range(call.Id, call.Address, call.Size, call.LazilyBacked != 0);
        _ = PartiallyResidentRanges.Mirror(range);
        var memory = _memory!;
        lock (_lazyRanges)
        {
            if (_lazyRanges.Remove(call.Id, out var lazy))
            {
                memory.UnregisterLazyRange(lazy.Address, lazy.Size);
            }

            if (range.LazilyBacked && GuestGpuMemoryHook.IsWithinGpuAddressSpace(range.Address, range.Size))
            {
                _lazyRanges[call.Id] = (range.Address, range.Size);
                memory.RegisterLazyRange(range.Address, range.Size);
            }
        }

        Interlocked.Increment(ref _residencyChanges);
    }

    // Inside a bracket the worker is parked in it: the unregistration runs there, as it runs on the worker in one process.
    // The guest unmaps the ranges once this answers, with every protection asked for them landed.
    private void Unregister(GuestSpan[] ranges, ulong bracketId)
    {
        var memory = _memory!;
        if (bracketId == 0 || !_brackets.TryGetValue(bracketId, out var bracket) ||
            !bracket.TryRun(() => memory.Unregister(ranges), BracketWorkWait))
        {
            memory.Unregister(ranges);
        }

        _ = WaitApplied(LastRequested);
    }

    private readonly Dictionary<int, (ulong Address, ulong Size)> _lazyRanges = [];
    private long _residencyChanges;

    /// <summary>PRT/AMM range changes the guest process sent (<see cref="GpuRemoteSyncOpcode.ResidencyRange"/>).</summary>
    internal long ResidencyChanges => Interlocked.Read(ref _residencyChanges);

    private int BeginBracket(in BracketBeginRequest call, Span<byte> response, out int status)
    {
        status = GpuSplitStatus.Ok;
        if (!WaitForRecords(call.Barrier, LongWait))
        {
            status = GpuSplitStatus.Failed;
            return 0;
        }

        var id = (ulong)Interlocked.Increment(ref _nextBracket);
        var bracket = new WorkerBracket(id, () => !_stopping && _channel.IsPeerAlive);
        _brackets[id] = bracket;
        var memory = _memory!;
        var backend = _backend!;
        bracket.Start((GpuSplitBracket)call.Kind == GpuSplitBracket.AfterPendingCommandStreams
            ? park => backend.RunAfterPendingCommandStreams(park)
            : park => memory.RunMappingChange(park));
        if (!bracket.WaitParked(LongWait))
        {
            _ = _brackets.TryRemove(id, out _);
            _ = bracket.End(static () => { }, TimeSpan.Zero);
            Report($"The GPU worker did not park for bracket {id}.");
            status = GpuSplitStatus.Failed;
            return 0;
        }

        return GpuSplitWire.Write(response, new BracketResponse { BracketId = id });
    }

    private int Query(in QueryRequest call, Span<byte> response)
    {
        var answer = new QueryResponse();
        switch ((GpuSplitQuery)call.Which)
        {
            case GpuSplitQuery.PerfCounters:
                var (draws, drawMs, pipelines, compilations) = _backend!.ReadAndResetPerfCounters();
                answer.A = draws;
                answer.B = pipelines;
                answer.C = compilations;
                answer.D = drawMs;
                break;
            case GpuSplitQuery.HdrOutputSupport:
                answer.A = _options.QueryHdrOutputSupport?.Invoke() == true ? 1 : 0;
                break;
            case GpuSplitQuery.MeshPipelines:
                answer.A = _backend!.SupportsPrimitiveShaderMeshPipelines ? 1 : 0;
                break;
            case GpuSplitQuery.StallReport:
                answer.A = _backend!.ReportStall() ? 1 : 0;
                break;
            case GpuSplitQuery.SplashHold:
                answer.A = _backend!.HoldsAtSplashScreen ? 1 : 0;
                break;
        }

        return GpuSplitWire.Write(response, answer);
    }

    // The guest's PSSR capture calls: the capture is kept here, where the images are (the backend's dispatch takes it).
    private static int PssrCapture(in PssrCaptureRequest call, Span<byte> response, out int status)
    {
        status = GpuSplitStatus.Ok;
        switch ((GpuSplitPssrCapture)call.Kind)
        {
            case GpuSplitPssrCapture.Request:
                return GpuSplitWire.Write(response, new ValueResponse
                {
                    Value = PsmlExports.RequestCaptureForContext(call.ContextId, (int)call.Frames),
                });
            case GpuSplitPssrCapture.InProgress:
                return GpuSplitWire.Write(response, new ValueResponse
                {
                    Value = PsmlExports.IsCaptureInProgressForContext(call.ContextId) ? 1 : 0,
                });
            default:
                status = GpuSplitStatus.Malformed;
                return 0;
        }
    }

    // Waits until the ring thread has handled as many split records as the guest had written.
    private bool WaitForRecords(ulong barrier, TimeSpan timeout)
    {
        if (Volatile.Read(ref _handled) >= barrier)
        {
            return true;
        }

        var deadline = Environment.TickCount64 + (long)timeout.TotalMilliseconds;
        Interlocked.Increment(ref _barrierWaiters);
        try
        {
            lock (_barrierGate)
            {
                while (Volatile.Read(ref _handled) < barrier)
                {
                    if (_stopping || !_channel.IsPeerAlive || Environment.TickCount64 >= deadline)
                    {
                        Report($"Gave up waiting for the guest's record {barrier} (handled {Volatile.Read(ref _handled)}).");
                        return false;
                    }

                    Monitor.Wait(_barrierGate, 50);
                }
            }

            return true;
        }
        finally
        {
            Interlocked.Decrement(ref _barrierWaiters);
        }
    }

    // ---- page protections ----

    public ulong Request(ulong address, ulong size, GuestPageProtection guestAccess, GuestPageProtection access, ProtectRequestFlags flags)
    {
        var message = new ProtectRequestMessage
        {
            Address = address,
            Size = size,
            GuestAccess = (uint)guestAccess,
            Access = (uint)access,
            Flags = flags,
        };
        lock (_writer.Gate)
        {
            // Numbered under the ring's lock, so numbers and ring order agree.
            var sequence = _protectSequence + 1;
            message.Sequence = sequence;
            if (!_writer.WriteLocked(GpuRemoteMessage.ProtectRequest, GpuSplitWire.Bytes(in message)))
            {
                return 0;
            }

            Volatile.Write(ref _protectSequence, sequence);
            return sequence;
        }
    }

    public ulong LastRequested => Volatile.Read(ref _protectSequence);

    public bool WaitApplied(ulong sequence)
    {
        if (sequence == 0 || _state!.ProtectApplied.WaitAtLeast(sequence, ProtectTimeoutNanoseconds))
        {
            return true;
        }

        if (_channel.IsPeerAlive)
        {
            Report($"The guest process has not applied page protection #{sequence} within {ProtectTimeoutNanoseconds / 1_000_000_000} s.");
        }

        return false;
    }

    // ---- messages and calls to the guest process ----

    internal void SendFlipEvent(GpuSplitFlipEvent kind, ulong requestId)
    {
        var message = new FlipEventMessage { Kind = (uint)kind, RequestId = requestId };
        _ = _writer.Write(GpuRemoteMessage.FlipEvent, in message);
    }

    /// <summary>A flip step the video-out bridge reports to the guest process (as a record or a call), for <see cref="Summary"/>.</summary>
    internal void NoteFlipEvent(GpuSplitFlipEvent kind)
    {
        if ((uint)kind < (uint)_flipEventsSent.Length)
        {
            Interlocked.Increment(ref _flipEventsSent[(uint)kind]);
        }
    }

    /// <summary>The drawable took a new size: the guest process paints the overlay layers for it.</summary>
    internal void SendOverlaySurface(int width, int height)
    {
        if (width > 0 && height > 0)
        {
            _ = _writer.Write(
                GpuRemoteMessage.OverlaySurface, new OverlaySurfaceMessage { Width = (uint)width, Height = (uint)height });
        }
    }

    /// <summary>The refresh rate of the window's screen, for the guest process's video-out exports.</summary>
    internal void SendDisplayRefreshRate(int refreshRate)
    {
        // From the window thread when the screen changes: queued for the window's sender, never written here.
        if (refreshRate > 0)
        {
            SystemUiWindowSink.QueueNotice(GpuSplitNotice.DisplayRefreshRate, refreshRate.ToString(CultureInfo.InvariantCulture));
        }
    }

    /// <summary>
    /// Text typed into the window, for the guest process's system dialog. The window thread calls this for every key:
    /// it is queued for the window's sender, so a full ring never holds the window's event handling.
    /// </summary>
    internal void SendTypedText(string text) => SystemUiWindowSink.QueueNotice(GpuSplitNotice.TypedText, text);

    private Action<bool>? _forwardGuestClock;

    /// <summary>
    /// <see cref="GuestClockHold.Forward"/> here: an outer pause or resume of this process's guest clock, as a notice the
    /// guest process applies to its own clock in the order sent (from any thread, the ring thread included: a record).
    /// </summary>
    internal void ForwardGuestClock(bool held) =>
        SendNotice(held ? GpuSplitNotice.GuestClockHeld : GpuSplitNotice.GuestClockReleased);

    internal void SendNotice(GpuSplitNotice kind, string? text = null)
    {
        var notice = new VideoOutNoticeMessage { Kind = (uint)kind };
        var bytes = Encoding.UTF8.GetBytes(text ?? string.Empty);
        notice.TextLength = (uint)Math.Min(bytes.Length, 4096);
        _ = _writer.Write(GpuRemoteMessage.VideoOutNotice, in notice, bytes.AsSpan(0, (int)notice.TextLength));
    }

    internal void SendInterrupt(int eventId, uint contextId)
    {
        var message = new InterruptMessage { EventId = eventId, ContextId = contextId };
        _ = _writer.Write(GpuRemoteMessage.Interrupt, in message);
    }

    // A call, like the flip steps beside it on the GPU's completion thread, so the guest sees
    // interrupts and flips in the order the GPU finished them; a record from the ring thread.
    internal void TriggerInterrupt(int eventId, uint contextId)
    {
        if (OnRingThread || !CallGuest(GpuRemoteReverseOpcode.TriggerInterrupt,
                new InterruptMessage { EventId = eventId, ContextId = contextId }, out ValueResponse _))
        {
            SendInterrupt(eventId, contextId);
        }
    }

    /// <summary>
    /// A call into the guest's video-out state. False when it could not be made: from the ring
    /// thread (see the type remarks), with the guest process gone, or unanswered in time.
    /// </summary>
    internal bool CallGuest<TRequest, TResponse>(GpuRemoteReverseOpcode opcode, in TRequest request, out TResponse response)
        where TRequest : unmanaged
        where TResponse : unmanaged
    {
        response = default;
        // The answer's size is the response type's, so it fits the stack: no buffer per call.
        Span<byte> answer = stackalloc byte[Unsafe.SizeOf<TResponse>()];
        if (!CallGuest(opcode, GpuSplitWire.Bytes(in request), answer, out var length))
        {
            return false;
        }

        if (length < Unsafe.SizeOf<TResponse>())
        {
            Report($"The guest's answer to {opcode} is {length} bytes; {Unsafe.SizeOf<TResponse>()} were expected.");
            return false;
        }

        response = GpuSplitWire.Read<TResponse>(answer);
        return true;
    }

    internal bool CallGuest(GpuRemoteReverseOpcode opcode, ReadOnlySpan<byte> request, out byte[] response, out int length)
    {
        response = Array.Empty<byte>();
        var buffer = new byte[_channel.ReverseSyncCalls.PayloadCapacity];
        if (!CallGuest(opcode, request, buffer, out length))
        {
            return false;
        }

        response = buffer;
        return true;
    }

    private bool CallGuest(GpuRemoteReverseOpcode opcode, ReadOnlySpan<byte> request, Span<byte> response, out int length)
    {
        length = 0;
        if (t_onRingThread)
        {
            Report($"{opcode} was asked of the guest from the ring thread; answered without it.");
            return false;
        }

        var traced = SharpEmu.HLE.Diagnostics.FrameTrace.Begin();
        var result = _channel.ReverseSyncCalls.Call((uint)opcode, request, response, out length, out var code, ReverseTimeoutNanoseconds);
        SharpEmu.HLE.Diagnostics.FrameTrace.Span(SharpEmu.HLE.Diagnostics.FrameTraceKind.Call, traced, (ulong)opcode);
        if (result != SyncCallStatus.Completed || code != GpuSplitStatus.Ok)
        {
            if (result != SyncCallStatus.PeerExited)
            {
                Report($"The guest process did not answer {opcode}: {result}, status {code}.");
            }

            return false;
        }

        return true;
    }

    // The view log also records every page protection the guest process applies, thousands a
    // second under page watches, and a replica a whole ring (65,536 records) behind starts again
    // from the table, remapping its whole window. Submissions sync it often enough while a title
    // draws; this keeps it close when nothing is submitted (a loading screen, a held prewarm).
    // Replaying early is safe: unmaps of GPU memory happen inside brackets, with the worker parked.
    private void StartReplicaFollower()
    {
        var replica = _guestMemory!.Replica;
        // It holds the replica's lock while it replays, and the GPU worker takes that lock: not a thread to be displaced.
        _ = SharpEmu.HLE.Host.HostHelperThread.Start("SharpEmu GPU split replica", 1024 * 1024, () =>
        {
            while (!_stopping && _channel.IsPeerAlive)
            {
                Thread.Sleep(ReplicaFollowMilliseconds);
                try
                {
                    _ = replica.Sync();
                }
                catch (ObjectDisposedException)
                {
                    return;
                }
            }
        }, SharpEmu.HLE.Host.HostThreadQos.UserInitiated);
    }

    private const int ReplicaFollowMilliseconds = 100;

    private static readonly TimeSpan IdleCheck = TimeSpan.FromMilliseconds(250);

    private void StartInputPoll()
    {
        if (_options.InputPollInterval <= TimeSpan.Zero)
        {
            return;
        }

        _inputThread = SharpEmu.HLE.Host.HostHelperThread.Start("SharpEmu GPU split input", 1024 * 1024, PollInput);
    }

    /// <summary>
    /// How often this process's GPU progress is dated and published. The guest process's watchdog counts seconds (20 by
    /// default, 1 at the least), so a date a quarter of a second late decides nothing.
    /// </summary>
    internal const int ProgressPublishMilliseconds = 250;

    // The guest process's stall watchdog asks whether the GPU side it may be waiting for gets on (GuestGpuProgress). A
    // thread of its own, which waits for nothing else, so that only a process that is gone or stopped stops publishing: the
    // state's own time then stands still, and the watchdog no longer counts the compiles in it.
    private void StartProgressPublisher()
    {
        var state = _state!;
        _progressThread = new Thread(() =>
        {
            while (!_stopping && _channel.IsPeerAlive)
            {
                state.PublishGpuProgress(GuestGpuProgress.Shared.SampleLocal());
                _ = _progressStop.Wait(ProgressPublishMilliseconds);
            }
        })
        {
            IsBackground = true,
            Name = "SharpEmu GPU split progress",
        };
        _progressThread.Start();
    }

    // The window lives here; the guest process's pad and keyboard exports read its state there.
    private unsafe void PollInput()
    {
        // The thread sleeps on the input state's change signal instead of waking every interval to
        // look: a change goes out at once when the last message is at least one interval old and
        // otherwise at the interval's end (the old poll's rate and worst case, coalescing a burst of
        // events into one message), and an idle window costs a wake-up per IdleCheck, only to see
        // whether the peer is still there. SHARPEMU_SPLIT_INPUT_POLL=1 keeps the fixed-interval poll.
        var interval = _options.InputPollInterval;
        var sent = long.MinValue;
        var lastSend = Stopwatch.GetTimestamp() - Stopwatch.Frequency;
        Span<int> keys = stackalloc int[InputMessage.MaxKeys];
        while (!_stopping && _channel.IsPeerAlive)
        {
            if (_options.InputWakeOnChange)
            {
                if (!HostWindowInput.WaitForChange(sent, IdleCheck))
                {
                    continue;
                }

                var sinceLast = Stopwatch.GetElapsedTime(lastSend);
                if (sinceLast < interval)
                {
                    Thread.Sleep(interval - sinceLast);
                }
            }
            else
            {
                Thread.Sleep(interval);
            }

            var version = HostWindowInput.Version;
            if (version == sent)
            {
                continue;
            }

            lastSend = Stopwatch.GetTimestamp();
            sent = version;
            var count = HostWindowInput.CopyState(keys, out var focused, out var gamepad, out var name);
            var message = new InputMessage
            {
                Focused = focused ? 1u : 0u,
                KeyCount = (uint)count,
                Gamepad = SplitConvert.ToWire(gamepad),
            };
            for (var index = 0; index < count; index++)
            {
                message.Keys[index] = keys[index];
            }

            var nameBytes = Encoding.UTF8.GetBytes(name ?? string.Empty);
            message.NameLength = (uint)Math.Min(nameBytes.Length, InputMessage.MaxNameBytes);
            for (var index = 0; index < message.NameLength; index++)
            {
                message.Name[index] = nameBytes[index];
            }

            _ = _writer.Write(GpuRemoteMessage.Input, in message);
        }
    }

    private void Report(string message)
    {
        if (Interlocked.Increment(ref _reports) <= MaxReports)
        {
            Console.Error.WriteLine($"[GPU-SPLIT][WARN] {message}");
        }
    }

    // ---- teardown ----

    // The guest process is gone or shut down: no more writes to its ring (a thread in the middle of
    // one finishes it first), so nothing writes into the region after the client unmaps it.
    public void Stop()
    {
        _stopping = true;
        // Nothing holds the cursor for a guest process that is gone.
        InputWindowSink.PeerLost();
        SystemUiWindowSink.PeerLost();
        _writer.Close();
        lock (_barrierGate)
        {
            Monitor.PulseAll(_barrierGate);
        }

        if (_inputThread is { IsCurrentThread: false } input)
        {
            _ = input.Join(TimeSpan.FromSeconds(2));
        }

        // Only the publisher waits on the event and it never sleeps longer than its interval: it is not disposed.
        _progressStop.Set();
        _ = _progressThread?.Join(TimeSpan.FromSeconds(2));
    }

    /// <summary>
    /// Takes the seams out again (tests); the GPU process itself just exits, with the backend
    /// still holding guest memory.
    /// </summary>
    public void Dispose()
    {
        Stop();
        if (_globalsInstalled)
        {
            OverlayLayerOutput.SurfaceChanged -= SendOverlaySurface;
            if (ReferenceEquals(OverlayLayerOutput.Source, GuestOverlayLayers))
            {
                OverlayLayerOutput.Source = new OverlayLayerPainter();
            }

            HostWindowInput.TextForwarder = null;
            HostWindowInput.SetPeerWantsText(false);
            SystemUiWindowSink.Close();
            if (ReferenceEquals(SystemUiWindow.Sink, SystemUiWindowSink))
            {
                SystemUiWindow.Sink = null!;
            }

            if (ReferenceEquals(InputWindow.Sink, InputWindowSink))
            {
                InputWindow.Sink = null!;
            }

            HostVideoHost.DisplayRefreshRateChanged -= SendDisplayRefreshRate;
            if (ReferenceEquals(HostCompileStall.Shared.Publisher, _state))
            {
                HostCompileStall.Shared.Publisher = null;
            }

            if (_forwardGuestClock is not null && ReferenceEquals(GuestClockHold.Forward, _forwardGuestClock))
            {
                GuestClockHold.Forward = null;
            }

            EndOfPipeEvents.Redirect = null;
            VideoOutBackendServices.Bridge = null;
            if (ReferenceEquals(GuestGpuMemoryHook.Current, _memory))
            {
                GuestGpuMemoryHook.Attach(null);
            }
        }
    }

    private sealed class InterruptSink(SplitGpuHost host) : IEndOfPipeSink
    {
        public void TriggerInterrupt(int eventId, uint contextId) => host.TriggerInterrupt(eventId, contextId);
    }
}
