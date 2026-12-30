// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.VideoOut;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.Libs.Gpu.FrameState;

// How the recorder is reached from the guest's calls and from the GPU side, and what it asks the HLE libraries for.
public sealed unsafe partial class FrameRecorder
{
    private static FrameRecorder? _current;

    /// <summary>The recorder of this run; null without a folder for it, which is what every site asks first.</summary>
    public static FrameRecorder? Current => _current;

    // The guest's calls in the order the GPU side takes them: several guest threads submit. Taken before _gate, never inside it.
    private readonly object _order = new();
    // Read without a lock of the video-out state, under which guest memory may be stored to.
    private ulong _eopOrder;
    // What the title told the libraries of its programs, as the recording has it.
    private Dictionary<ulong, ShaderDescriptorSnapshot> _shaders = [];
    private (ulong Entry, ulong EntryHeader, ulong Continuation, ulong ContinuationHeader, FusedProgramDescriptor Descriptor)[] _fused = [];
    private object? _fusedVersion;
    private FrameTessellationRings _rings;

    private ICpuMemory CpuMemory => (ICpuMemory)_memory.AddressSpace;

    /// <summary>Arms the recorder where this run was started for one. Called once guest memory is there.</summary>
    public static void Arm(GuestGpuMemory memory)
    {
        var folder = Environment.GetEnvironmentVariable(FolderVariable);
        if (string.IsNullOrWhiteSpace(folder))
        {
            return;
        }

        var limit = Environment.GetEnvironmentVariable(LimitVariable);
        var gigabytes = 12;
        if (!string.IsNullOrWhiteSpace(limit) &&
            (!int.TryParse(limit, NumberStyles.None, CultureInfo.InvariantCulture, out gigabytes) || gigabytes < 1))
        {
            throw new InvalidOperationException($"{LimitVariable}={limit} is no number of GiB.");
        }

        var recorder = new FrameRecorder(folder, (long)gigabytes << 30, memory, backend: null);
        recorder.Attach();
        LiveSwitches.FrameRecord.Subscribe(recorder.Request);
        Say("INFO", $"armed: set {LiveSwitches.FrameRecordVariable}=<frames> in the live control file records into {folder} (at most {gigabytes} GiB)");
    }

    internal void Attach()
    {
        if (VideoOutBackendServices.Bridge is not null)
        {
            throw new InvalidOperationException("Frames cannot be recorded: something else answers for the video output already.");
        }

        _eopOrder = VideoOutExports.CurrentEopOrder;
        VideoOutBackendServices.Bridge = new VideoOut(this);
        _current = this;
    }

    /// <summary>The game ends: what is under way is given up while its memory is still there.</summary>
    public static void EndRun()
    {
        if (_current is { } recorder)
        {
            _current = null;
            recorder.Stop();
            VideoOutBackendServices.Bridge = null;
        }
    }

    // ---- the guest's calls ----

    public void Submit(uint queue, ulong address, uint dwordCount, ulong submissionId, Action submit)
    {
        lock (_order)
        {
            TakeLibraries();
            // The stream reads the buffer where it is, and so does the replay.
            TakeRecord(FrameRecordKind.SubmitCommandStream, FrameRecordingMessages.Bytes(new FrameSubmission
            {
                Queue = queue, DwordCount = dwordCount, Address = address, SubmissionId = submissionId,
            }));
            submit();
        }
    }

    public bool Flip(int handle, int bufferIndex, ulong address, uint width, uint height, uint pitchInPixel, ulong requestId, Func<bool> submit)
    {
        lock (_order)
        {
            TakeRecord(FrameRecordKind.FlipRequest, FrameRecordingMessages.Bytes(new FrameFlipRequest
            {
                Handle = handle, BufferIndex = bufferIndex, Address = address, Width = width, Height = height, PitchInPixel = pitchInPixel,
                HdrRequested = VideoOutExports.IsHdrOutputRequested ? 1u : 0u, RequestId = requestId,
            }));
            return submit();
        }
    }

    public delegate IdleOutcome BeginBoundary(out Func<IdleOutcome>? wait);

    /// <summary>A frame's end. The wait the guest makes for it is recorded when it is over.</summary>
    public IdleOutcome Boundary(BeginBoundary begin, out Func<IdleOutcome>? wait)
    {
        ulong ticket;
        IdleOutcome outcome;
        Func<IdleOutcome>? inner;
        lock (_order)
        {
            ticket = ++_boundaryTicket;
            TakeRecord(FrameRecordKind.FrameBoundary, FrameRecordingMessages.Bytes(in ticket));
            outcome = begin(out inner);
        }

        wait = inner is null ? null : () =>
        {
            var waited = inner();
            TakeCall(FrameCallKind.WaitFrameBoundary, FrameRecordingMessages.Bytes(new FrameBoundaryWait { Ticket = ticket }));
            return waited;
        };
        return outcome;
    }

    // ---- guest memory ----

    // Threads of the GPU side store labels and small copies into guest memory the way the emulator's own code does.
    [ThreadStatic] private static sbyte _gpuSide;

    private static bool OnGpuSide()
    {
        if (_gpuSide == 0)
        {
            var name = Thread.CurrentThread.Name ?? "";
            _gpuSide = (sbyte)(name.StartsWith("SharpEmu", StringComparison.Ordinal) &&
                (name.Contains("GPU", StringComparison.Ordinal) || name.Contains("command stream", StringComparison.Ordinal) ||
                    name.Contains("resolve", StringComparison.Ordinal) || name.Contains("Metal", StringComparison.Ordinal)) ? 1 : -1);
        }

        return _gpuSide > 0;
    }

    // The video output stores the labels of the title's display buffers, on whatever thread brings a flip further: the guest's stores.
    private readonly ref struct ForTheGuest
    {
        private readonly sbyte _before;

        private ForTheGuest(sbyte before) => _before = before;

        public static ForTheGuest Begin()
        {
            var before = _gpuSide;
            _gpuSide = -1;
            return new ForTheGuest(before);
        }

        public void Dispose() => _gpuSide = _before;
    }

    private void AttachMappings() => FrameRecordHooks.AttachGuest(
        new FrameRecordHooks.GuestNotes(
            TryTakeFault,
            (address, size) =>
            {
                if (!OnGpuSide())
                {
                    TakeHostStore(address, size);
                }
            },
            (address, size, protection) => TakeSpan(FrameSpanChange.Register, address, size, protection),
            (address, size, protection) => TakeSpan(FrameSpanChange.Protect, address, size, protection),
            (address, size) => TakeSpan(FrameSpanChange.Unregister, address, size, default),
            TakeStack),
        () => NoteProgress(FrameProgress.Interrupt));

    private static void Detach()
    {
        FrameRecordHooks.Attach(null, null);
        FrameRecordHooks.AttachGuest(null, null);
    }

    private bool TryGetOffset(ulong address, out ulong offset, out ulong contiguous)
    {
        var (low, high) = (0, _views.Length);
        while (low < high)
        {
            var middle = (low + high) / 2;
            (low, high) = _views[middle].Address <= address ? (middle + 1, high) : (low, middle);
        }

        if (low == 0 || address >= _views[low - 1].End)
        {
            (offset, contiguous) = (0, 0);
            return false;
        }

        var view = _views[low - 1];
        (offset, contiguous) = (view.Offset + (address - view.Address), view.End - address);
        return true;
    }

    private FrameView[] SnapshotViews(out object? version)
    {
        // The version first: a change between the two is found again at the next look.
        version = _guest.BackingAliasSnapshot;
        if (!_guest.TrySnapshotViews(out var records))
        {
            throw new InvalidDataException("the guest's mappings could not be read: they were being changed for a second");
        }

        var views = Array.ConvertAll(records, static record => new FrameView(record.Address, record.Size, record.Offset, (uint)record.Protection));
        Array.Sort(views, static (one, other) => one.Address.CompareTo(other.Address));
        return views;
    }

    // Caller holds the gate.
    private void FollowViews()
    {
        if (ReferenceEquals(_guest.BackingAliasSnapshot, _viewSnapshot) && _viewSnapshot is not null)
        {
            return;
        }

        var now = SnapshotViews(out _viewSnapshot);
        foreach (var gone in Difference(_views, now))
        {
            AppendView(0, gone);
        }

        foreach (var added in Difference(now, _views))
        {
            AppendView(1, added);
        }

        _views = now;
    }

    private void AppendView(uint mapped, in FrameView view)
    {
        Span<byte> bytes = stackalloc byte[32];
        MemoryMarshal.Write(bytes, in mapped);
        MemoryMarshal.Write(bytes[4..], view.Protection);
        MemoryMarshal.Write(bytes[8..], view.Address);
        MemoryMarshal.Write(bytes[16..], view.Size);
        MemoryMarshal.Write(bytes[24..], view.Offset);
        Append(FrameEventKind.View, bytes, default);
    }

    /// <summary>
    /// What <paramref name="of"/> maps and <paramref name="without"/> does not map to the same place. Both in order and without
    /// overlaps. Views that were only cut or joined differ in nothing.
    /// </summary>
    internal static List<FrameView> Difference(FrameView[] of, FrameView[] without)
    {
        var rest = new List<FrameView>();
        var next = 0;
        foreach (var view in of)
        {
            while (next < without.Length && without[next].End <= view.Address)
            {
                next++;
            }

            var at = view.Address;
            for (var other = next; other < without.Length && without[other].Address < view.End; other++)
            {
                var same = without[other];
                if (same.Offset - same.Address != view.Offset - view.Address)
                {
                    continue;
                }

                Add(at, Math.Max(at, same.Address));
                at = Math.Max(at, Math.Min(same.End, view.End));
            }

            Add(at, view.End);

            void Add(ulong from, ulong to)
            {
                if (from < to)
                {
                    rest.Add(view with { Address = from, Size = to - from, Offset = view.Offset + (from - view.Address) });
                }
            }
        }

        return rest;
    }

    // ---- the libraries ----

    private static byte[] DescribeRun()
    {
        var options = HostVideoHost.CurrentOptions;
        return FrameRecordingMessages.Bytes(new FrameStart
        {
            WindowMode = (int)options.WindowMode, ScalingMode = (int)options.ScalingMode, Width = options.Width, Height = options.Height,
            DisplayIndex = options.DisplayIndex, RefreshRate = options.RefreshRate, VSync = options.VSync ? 1 : 0, HdrMode = (int)options.HdrMode,
            DisplayResolution = (int)options.DisplayResolution, FpsLimit = options.FpsLimit, HasVideoOptions = 1,
            HdrRequested = VideoOutExports.IsHdrOutputRequested ? 1u : 0u, ConsoleFlags = ConsoleHardware.IsPro ? 1u : 0u,
        });
    }

    private static FrameTessellationRings Rings() => new()
    {
        FactorRing = TessellationRings.TessFactorRing, FactorRingSize = TessellationRings.TessFactorRingSize,
        OffchipBuffer = TessellationRings.OffchipBuffer, OffchipParameter = TessellationRings.OffchipParameter,
    };

    // Not under the gate: a mapping call holds the kernel's lock when it comes to it.
    private void SaveLibraries(FrameState state)
    {
        _rings = Rings();
        state.Records.Add(((uint)FrameRecordKind.TessellationRings, FrameRecordingMessages.Bytes(in _rings)));
        _shaders = [];
        foreach (var (code, snapshot) in AgcExports.SnapshotShaderHeaders())
        {
            _shaders[code] = snapshot;
            state.Records.Add(((uint)FrameRecordKind.ShaderHeader, FrameRecordingMessages.WriteShader(code, snapshot)));
        }

        _fusedVersion = Gen5ShaderTranslator.FusedProgramsVersion(CpuMemory);
        _fused = [.. Gen5ShaderTranslator.FusedPrograms(CpuMemory)];
        foreach (var (entry, entryHeader, continuation, continuationHeader, descriptor) in _fused)
        {
            state.Records.Add(((uint)FrameRecordKind.FusedProgram,
                FrameRecordingMessages.WriteFusedProgram(entry, entryHeader, continuation, continuationHeader, descriptor)));
        }

        foreach (var range in FrameReplayGuest.ResidencyRanges())
        {
            state.ResidencyRanges.Add(FrameRecordingMessages.Bytes(in range));
        }

        foreach (var (address, size) in KernelMemoryCompatExports.RangesTheGpuMayNotWrite())
        {
            state.Answers.Add(((uint)FrameAnswerKind.MayGpuWriteSince,
                FrameRecordingMessages.Bytes(new FrameWriteReach { Address = address, Size = size }), new byte[sizeof(long)]));
        }
    }

    // Programs and rings the title gave the libraries since the last submission: ahead of the one that may use them.
    private void TakeLibraries()
    {
        if (_phase != Phase.Recording)
        {
            return;
        }

        if (Rings() is var rings && !FrameRecordingMessages.Bytes(in rings).AsSpan().SequenceEqual(FrameRecordingMessages.Bytes(in _rings)))
        {
            _rings = rings;
            TakeRecord(FrameRecordKind.TessellationRings, FrameRecordingMessages.Bytes(in rings));
        }

        foreach (var (code, snapshot) in AgcExports.SnapshotShaderHeaders())
        {
            if (!_shaders.TryGetValue(code, out var known) || !ReferenceEquals(known, snapshot))
            {
                _shaders[code] = snapshot;
                TakeRecord(FrameRecordKind.ShaderHeader, FrameRecordingMessages.WriteShader(code, snapshot));
            }
        }

        var version = Gen5ShaderTranslator.FusedProgramsVersion(CpuMemory);
        if (ReferenceEquals(version, _fusedVersion))
        {
            return;
        }

        _fusedVersion = version;
        var before = _fused.ToDictionary(static program => program.Entry);
        _fused = [.. Gen5ShaderTranslator.FusedPrograms(CpuMemory)];
        foreach (var program in _fused)
        {
            if (!before.Remove(program.Entry, out var known) || known != program)
            {
                TakeRecord(FrameRecordKind.FusedProgram, FrameRecordingMessages.WriteFusedProgram(
                    program.Entry, program.EntryHeader, program.Continuation, program.ContinuationHeader, program.Descriptor));
            }
        }

        foreach (var entry in before.Keys)
        {
            TakeRecord(FrameRecordKind.FusedProgram, FrameRecordingMessages.WriteFusedProgram(entry, 0, 0, 0, null));
        }
    }

    /// <summary>The video output as it is, with what it answers the GPU side and when a flip is done written down.</summary>
    private sealed class VideoOut(FrameRecorder recorder) : IVideoOutBackendBridge
    {
        public bool IsHdrOutputRequested => VideoOutExports.IsHdrOutputRequested;

        public ulong CurrentEopOrder => VideoOutExports.CurrentEopOrder;

        public ulong FindAgcFlip(uint context, ulong label)
        {
            var found = VideoOutExports.FindAgcFlip(context, label);
            recorder.NoteAnswer(FrameAnswerKind.FindAgcFlip,
                FrameRecordingMessages.Bytes(new FrameFindAgcFlip { Context = context, Label = label }), FrameRecordingMessages.Bytes(in found));
            return found;
        }

        public bool ReleaseAgcFlip(ulong requestId, out VideoOutExports.FlipRequestInfo info)
        {
            bool released;
            using (ForTheGuest.Begin())
            {
                released = VideoOutExports.ReleaseAgcFlip(requestId, out info);
            }

            Volatile.Write(ref recorder._eopOrder, VideoOutExports.CurrentEopOrder);
            recorder.NoteAnswer(FrameAnswerKind.ReleaseAgcFlip, FrameRecordingMessages.Bytes(in requestId), FrameRecordingMessages.Bytes(new FrameReleasedAgcFlip
            {
                Released = released ? 1u : 0u, HdrRequested = VideoOutExports.IsHdrOutputRequested ? 1u : 0u, Handle = info.Handle,
                BufferIndex = info.Index, FlipMode = info.Mode, FlipArgument = info.Arg,
            }));
            return released;
        }

        public bool TryGetDisplayBufferInfo(int handle, int bufferIndex, out VideoOutExports.DisplayBufferInfo info)
        {
            var found = VideoOutExports.TryGetDisplayBufferInfo(handle, bufferIndex, out info);
            recorder.NoteAnswer(FrameAnswerKind.TryGetDisplayBuffer,
                FrameRecordingMessages.Bytes(new FrameFlipSlot { Handle = handle, BufferIndex = bufferIndex }),
                FrameRecordingMessages.Bytes(new FrameDisplayBuffer
                {
                    Found = found ? 1u : 0u, TilingMode = info.TilingMode, Address = info.Address, PixelFormat = info.PixelFormat,
                    Width = info.Width, Height = info.Height, PitchInPixel = info.PitchInPixel, Option = info.Option,
                }));
            return found;
        }

        public void CompleteFlip(ulong requestId)
        {
            recorder.NoteProgress(FrameProgress.FlipOnGpu);
            using var guest = ForTheGuest.Begin();
            VideoOutExports.CompleteFlip(requestId);
        }

        public void CompleteFlipOnGpu(ulong requestId)
        {
            recorder.NoteProgress(FrameProgress.FlipOnGpu);
            using var guest = ForTheGuest.Begin();
            VideoOutExports.CompleteFlipOnGpu(requestId);
        }

        public bool CanPresentFlip(ulong requestId, long timestamp) => VideoOutExports.CanPresentFlip(requestId, timestamp);

        public long NextFlipPresentTimestamp(ulong requestId, long timestamp) => VideoOutExports.NextFlipPresentTimestamp(requestId, timestamp);

        public void CancelFlip(ulong requestId)
        {
            using var guest = ForTheGuest.Begin();
            VideoOutExports.CancelFlip(requestId);
        }

        public void CancelOutstandingFlips()
        {
            using var guest = ForTheGuest.Begin();
            VideoOutExports.CancelOutstandingFlips();
        }

        public void DiscardFlip(ulong requestId)
        {
            using var guest = ForTheGuest.Begin();
            VideoOutExports.DiscardFlip(requestId);
        }

        public string GetApplicationTitleId() => VideoOutExports.GetApplicationTitleId();

        public int GetFlipEventCount(ulong requestId) => VideoOutExports.GetFlipEventCount(requestId);

        public string GetWindowTitle() => VideoOutExports.GetWindowTitle();

        public bool IsFlipDone(int handle, int bufferIndex) => VideoOutExports.IsFlipDone(handle, bufferIndex);

        public bool IsFlipPresentationPending(ulong requestId) => VideoOutExports.IsFlipPresentationPending(requestId);

        public void MarkFlipPresented(ulong requestId)
        {
            using var guest = ForTheGuest.Begin();
            VideoOutExports.MarkFlipPresented(requestId);
        }

        public void NoteFlipRecorded(ulong requestId)
        {
            using var guest = ForTheGuest.Begin();
            VideoOutExports.NoteFlipRecorded(requestId);
        }

        public void NotifyPresentationWindowClosed() => VideoOutExports.NotifyPresentationWindowClosed();

        public bool ReleaseNoBufferFlip(int bufferIndex, ulong requestId) => VideoOutExports.ReleaseNoBufferFlip(bufferIndex, requestId);

        public bool IsAgcBufferSafe(int handle, int index, ulong before, ulong order) => VideoOutExports.IsAgcBufferSafe(handle, index, before, order);

        public void ReportPresentedFrame() => VideoOutExports.ReportPresentedFrame();

        public void SetSelectedGpuName(string gpuName) => VideoOutExports.SetSelectedGpuName(gpuName);

        public void TraceGpuFlip(int handle, int bufferIndex, int flipMode, long flipArg, ulong address, ulong requestId) =>
            VideoOutExports.TraceGpuFlip(recorder.CpuMemory, handle, bufferIndex, flipMode, flipArg, address, VideoOutExports.GetFlipEventCount(requestId));

        public int TryReserveFlipRequest(int handle, int bufferIndex, int flipMode, long flipArg, bool gpuQueued, out ulong requestId) =>
            VideoOutExports.TryReserveFlipRequest(handle, bufferIndex, flipMode, flipArg, gpuQueued, out requestId);

        public ulong AllocateGpuFlipId(int handle, int bufferIndex) => VideoOutExports.AllocateGpuFlipId(handle, bufferIndex);

        public int TryReserveFlipRequest(int handle, int bufferIndex, int flipMode, long flipArg, bool gpuQueued, out ulong requestId, ulong allocatedId) =>
            VideoOutExports.TryReserveFlipRequest(handle, bufferIndex, flipMode, flipArg, gpuQueued, out requestId, allocatedId);
    }
}
