// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.FrameState;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.FrameReplay;

/// <summary>
/// The video output of the recorded guest: display buffers and the title's own flips from the recording, and a display that is always
/// ready, since what is measured is how fast frames get made. No buffer is ever held: a display wait that was over in the recording
/// could otherwise wait for a flip behind its end.
/// </summary>
internal sealed class ReplayVideoOut : IVideoOutBackendBridge
{
    private readonly FrameState _state;
    private readonly string _title;
    private readonly Action<string> _say;
    private readonly Action<string> _fail;
    private readonly Lock _gate = new();
    private readonly Dictionary<(uint Kind, string Question), Queue<byte[]>> _answers = [];
    private readonly Dictionary<(uint Kind, string Question), byte[]> _lastAnswers = [];
    private readonly Dictionary<(int Handle, int Index), FrameDisplayBuffer> _buffers = [];
    private readonly Dictionary<ulong, ulong> _recordedFlips = [];
    private readonly HashSet<ulong> _presented = [];
    private const ulong FirstFlip = 1;
    private ulong _nextFlip = FirstFlip;
    private ulong _eopOrder;
    private long _unknown;
    private volatile bool _hdr;

    public ReplayVideoOut(FrameState state, string title, bool hdr, Action<string> say, Action<string> fail)
    {
        (_state, _title, _hdr, _say, _fail) = (state, title, hdr, say, fail);
        Rewind();
    }

    /// <summary>The GPU has finished the frame of this flip. On a thread of the GPU side.</summary>
    public Action<ulong>? FlipFinished { get; set; }

    /// <summary>Questions the recording has no answer to.</summary>
    public long UnknownAnswers => Interlocked.Read(ref _unknown);

    public void Rewind()
    {
        lock (_gate)
        {
            _answers.Clear();
            foreach (var (kind, question, answer) in _state.Answers)
            {
                switch ((FrameAnswerKind)kind)
                {
                    case FrameAnswerKind.TryGetDisplayBuffer:
                        var slot = MemoryMarshal.Read<FrameFlipSlot>(question);
                        _buffers[(slot.Handle, slot.BufferIndex)] = MemoryMarshal.Read<FrameDisplayBuffer>(answer);
                        break;
                    case FrameAnswerKind.TryReserveFlip:
                        var reserve = MemoryMarshal.Read<FrameReserveFlip>(question);
                        if (MemoryMarshal.Read<FrameReservedFlip>(answer).Buffer is { Found: not 0 } buffer)
                        {
                            _buffers[(reserve.Handle, reserve.BufferIndex)] = buffer;
                        }

                        break;
                    case FrameAnswerKind.FindAgcFlip or FrameAnswerKind.ReleaseAgcFlip:
                        var key = (kind, Convert.ToHexString(question));
                        if (!_answers.TryGetValue(key, out var queue))
                        {
                            _answers[key] = queue = new Queue<byte[]>();
                        }

                        queue.Enqueue(answer);
                        break;
                }
            }
        }
    }

    public void TakeDisplayTable(ReadOnlySpan<byte> bytes) => Volatile.Write(ref _eopOrder, FrameRecordingMessages.EopOrderOf(bytes));

    public ulong NewFlip()
    {
        lock (_gate)
        {
            return ++_nextFlip;
        }
    }

    /// <summary>The last flip the frames asked for, whether the GPU came to it yet or not; 0: none.</summary>
    public ulong LastFlip
    {
        get
        {
            lock (_gate)
            {
                return _nextFlip == FirstFlip ? 0 : _nextFlip;
            }
        }
    }

    public bool IsPresented(ulong flip)
    {
        lock (_gate)
        {
            return _presented.Contains(flip);
        }
    }

    private byte[]? Answer<T>(FrameAnswerKind kind, in T question) where T : unmanaged
    {
        var key = ((uint)kind, Convert.ToHexString(FrameRecordingMessages.Bytes(in question)));
        if (_answers.TryGetValue(key, out var queue) && queue.TryDequeue(out var next))
        {
            return _lastAnswers[key] = next;
        }

        if (_lastAnswers.TryGetValue(key, out var last))
        {
            return last;
        }

        Interlocked.Increment(ref _unknown);
        _fail($"the frame asks for a flip the recording does not have ({kind} {key.Item2})");
        return null;
    }

    public ulong FindAgcFlip(uint context, ulong label)
    {
        lock (_gate)
        {
            if (Answer(FrameAnswerKind.FindAgcFlip, new FrameFindAgcFlip { Context = context, Label = label }) is not { } answer ||
                MemoryMarshal.Read<ulong>(answer) is not (var recorded and not 0))
            {
                return 0;
            }

            _recordedFlips[++_nextFlip] = recorded;
            return _nextFlip;
        }
    }

    public bool ReleaseAgcFlip(ulong requestId, out VideoOutExports.FlipRequestInfo info)
    {
        lock (_gate)
        {
            info = default;
            // Asked with the id this replay gave the recorded flip.
            if (Answer(FrameAnswerKind.ReleaseAgcFlip, _recordedFlips.GetValueOrDefault(requestId, requestId)) is not { } answer)
            {
                return false;
            }

            var released = MemoryMarshal.Read<FrameReleasedAgcFlip>(answer);
            _hdr = released.HdrRequested != 0;
            info = new VideoOutExports.FlipRequestInfo(released.Handle, released.BufferIndex, released.FlipMode, released.FlipArgument);
            return released.Released != 0;
        }
    }

    public bool TryGetDisplayBufferInfo(int handle, int bufferIndex, out VideoOutExports.DisplayBufferInfo info)
    {
        lock (_gate)
        {
            info = default;
            if (!_buffers.TryGetValue((handle, bufferIndex), out var buffer))
            {
                Interlocked.Increment(ref _unknown);
                _fail($"display buffer {bufferIndex} of port {handle} is not in the recording");
                return false;
            }

            info = new VideoOutExports.DisplayBufferInfo(
                buffer.Address, buffer.PixelFormat, buffer.TilingMode, buffer.Width, buffer.Height, buffer.PitchInPixel, buffer.Option);
            return buffer.Found != 0;
        }
    }

    public int TryReserveFlipRequest(int handle, int bufferIndex, int flipMode, long flipArg, bool gpuQueued, out ulong requestId) =>
        TryReserveFlipRequest(handle, bufferIndex, flipMode, flipArg, gpuQueued, out requestId, 0);

    public int TryReserveFlipRequest(int handle, int bufferIndex, int flipMode, long flipArg, bool gpuQueued, out ulong requestId, ulong allocatedId)
    {
        lock (_gate)
        {
            requestId = allocatedId != 0 ? allocatedId : ++_nextFlip;
            return 0;
        }
    }

    public ulong AllocateGpuFlipId(int handle, int bufferIndex) => NewFlip();

    public void CompleteFlip(ulong requestId)
    {
        CompleteFlipOnGpu(requestId);
        MarkFlipPresented(requestId);
    }

    public void CompleteFlipOnGpu(ulong requestId) => FlipFinished?.Invoke(requestId);

    public void MarkFlipPresented(ulong requestId)
    {
        lock (_gate)
        {
            _presented.Add(requestId);
        }
    }

    public void DiscardFlip(ulong requestId) => MarkFlipPresented(requestId);

    public void CancelFlip(ulong requestId) => MarkFlipPresented(requestId);

    public bool IsFlipPresentationPending(ulong requestId) => !IsPresented(requestId);

    public bool IsHdrOutputRequested => _hdr;

    public ulong CurrentEopOrder => Volatile.Read(ref _eopOrder);

    public bool IsAgcBufferSafe(int handle, int index, ulong before, ulong order) => true;

    public bool CanPresentFlip(ulong requestId, long timestamp) => true;

    public long NextFlipPresentTimestamp(ulong requestId, long timestamp) => timestamp;

    public bool IsFlipDone(int handle, int bufferIndex) => true;

    public bool ReleaseNoBufferFlip(int bufferIndex, ulong requestId)
    {
        if (bufferIndex is not (-1 or -2))
        {
            return false;
        }

        MarkFlipPresented(requestId);
        return true;
    }

    public string GetApplicationTitleId() => _title;

    public string GetWindowTitle() => "SharpEmu frame replay";

    public int GetFlipEventCount(ulong requestId) => 0;

    public void CancelOutstandingFlips()
    {
    }

    public void NoteFlipRecorded(ulong requestId)
    {
    }

    public void NotifyPresentationWindowClosed() => _say("the window was closed");

    public void ReportPresentedFrame()
    {
    }

    public void SetSelectedGpuName(string gpuName)
    {
    }

    public void TraceGpuFlip(int handle, int bufferIndex, int flipMode, long flipArg, ulong address, ulong requestId)
    {
    }
}
