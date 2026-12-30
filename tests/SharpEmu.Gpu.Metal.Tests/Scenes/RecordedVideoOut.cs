// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>Video-out as the backend bridge reaches it: every flip step recorded, with its thread.</summary>
internal sealed class RecordedVideoOut(ulong display, uint side = RecordedVideoOut.DefaultSide) : IVideoOutBackendBridge
{
    public const int Handle = 1;
    public const uint DefaultSide = 128; // one 64 KiB render-target block of 32-bit texels
    private const ulong DisplayFormat = 0x8000000022000000UL;

    private readonly object _gate = new();
    private readonly Dictionary<ulong, (int Handle, int Index)> _unpublished = [];
    private readonly Dictionary<ulong, (int Handle, int Index)> _pending = [];
    private readonly List<(ulong Id, int Thread)> _allocations = [];
    private readonly List<(ulong Id, long Argument, int Thread)> _reservations = [];
    private readonly List<(ulong Id, long Timestamp)> _completions = [];
    private readonly List<ulong> _cancelled = [];
    private ulong _next = 1000;
    private int _completed;

    public int CompletedCount => Volatile.Read(ref _completed);

    // Buffer 1, for the tests that register one.
    public ulong SecondDisplay { get; set; }

    public List<(ulong Id, int Thread)> Allocations { get { lock (_gate) return [.. _allocations]; } }

    public List<(ulong Id, long Argument, int Thread)> Reservations { get { lock (_gate) return [.. _reservations]; } }

    public List<(ulong Id, long Timestamp)> Completions { get { lock (_gate) return [.. _completions]; } }

    public List<ulong> Cancelled { get { lock (_gate) return [.. _cancelled]; } }

    public List<ulong> Unpublished { get { lock (_gate) return [.. _unpublished.Keys]; } }

    public bool IsHdrOutputRequested => false;

    public bool CanPresentFlip(ulong requestId, long timestamp) => true;

    public long NextFlipPresentTimestamp(ulong requestId, long timestamp) => timestamp;

    public void CancelFlip(ulong requestId)
    {
        lock (_gate)
        {
            var known = _unpublished.Remove(requestId) | _pending.Remove(requestId);
            if (known) _cancelled.Add(requestId);
        }
    }

    public void CancelOutstandingFlips()
    {
        lock (_gate)
        {
            _cancelled.AddRange(_unpublished.Keys);
            _cancelled.AddRange(_pending.Keys);
            _unpublished.Clear();
            _pending.Clear();
        }
    }

    public void CompleteFlip(ulong requestId) => CompleteFlipOnGpu(requestId);

    public void CompleteFlipOnGpu(ulong requestId)
    {
        lock (_gate)
        {
            _pending.Remove(requestId);
            _completions.Add((requestId, Stopwatch.GetTimestamp()));
            _completed++;
        }
    }

    public void DiscardFlip(ulong requestId)
    {
        lock (_gate) _pending.Remove(requestId);
    }

    public string GetApplicationTitleId() => "TEST00000";

    public int GetFlipEventCount(ulong requestId) => 0;

    public string GetWindowTitle() => "test";

    public bool IsFlipDone(int handle, int bufferIndex)
    {
        lock (_gate)
        {
            return !_unpublished.ContainsValue((handle, bufferIndex)) && !_pending.ContainsValue((handle, bufferIndex));
        }
    }

    // Whether a flip's presentation is still pending (a blank flip shows black only then).
    public bool PresentationPending { get; set; }

    public bool IsFlipPresentationPending(ulong requestId) => PresentationPending;

    public void MarkFlipPresented(ulong requestId)
    {
    }

    public void NoteFlipRecorded(ulong requestId)
    {
    }

    public void NotifyPresentationWindowClosed()
    {
    }

    public bool ReleaseNoBufferFlip(int bufferIndex, ulong requestId) => bufferIndex is -1 or -2;

    // Where video-out keeps the display buffers' labels (VideoOutExports.TryGetAgcBufferLabel): one qword per buffer.
    public const ulong LabelBase = 0x7000_0000;

    private readonly Dictionary<ulong, (int Handle, int Index, int Mode, long Argument)> _recorded = [];
    private readonly Dictionary<ulong, ulong> _releaseOrders = [];
    private readonly List<(ulong Id, ulong Order, int Thread)> _released = [];
    private ulong _order;

    public List<(ulong Id, ulong Order, int Thread)> Released { get { lock (_gate) return [.. _released]; } }

    // sceAgcDcbSetFlip: a GPU-queued flip reserved before the packet is submitted.
    public ulong ReserveRecorded(int handle, int index, int mode, long argument)
    {
        lock (_gate)
        {
            var id = ++_next;
            _recorded.Add(id, (handle, index, mode, argument));
            _pending.Add(id, (handle, index));
            return id;
        }
    }

    public ulong FindAgcFlip(uint context, ulong label)
    {
        lock (_gate)
        {
            foreach (var (id, flip) in _recorded)
            {
                var expected = flip.Index < 0 ? 0 : LabelBase + (ulong)flip.Index * 8;
                if (!_releaseOrders.ContainsKey(id) && context == (0x08000000u | (uint)(id & 255)) && label == expected)
                    return id;
            }

            return 0;
        }
    }

    public bool ReleaseAgcFlip(ulong requestId, out VideoOutExports.FlipRequestInfo info)
    {
        lock (_gate)
        {
            info = default;
            if (!_recorded.TryGetValue(requestId, out var flip) || _releaseOrders.ContainsKey(requestId)) return false;
            _releaseOrders.Add(requestId, ++_order);
            _released.Add((requestId, _order, Environment.CurrentManagedThreadId));
            info = new VideoOutExports.FlipRequestInfo(flip.Handle, flip.Index, flip.Mode, flip.Argument);
            return true;
        }
    }

    public ulong CurrentEopOrder { get { lock (_gate) return _order; } }

    public bool IsAgcBufferSafe(int handle, int index, ulong before, ulong order)
    {
        lock (_gate)
        {
            foreach (var (id, slot) in _pending)
            {
                if (slot != (handle, index)) continue;
                if (_recorded.ContainsKey(id)
                    ? _releaseOrders.TryGetValue(id, out var released) && released <= order
                    : id < before)
                    return false;
            }

            return !_unpublished.Any(pair => pair.Key < before && pair.Value == (handle, index));
        }
    }

    public void ReportPresentedFrame()
    {
    }

    public void SetSelectedGpuName(string gpuName)
    {
    }

    public void TraceGpuFlip(int handle, int bufferIndex, int flipMode, long flipArg, ulong address, ulong requestId)
    {
    }

    public bool TryGetDisplayBufferInfo(int handle, int bufferIndex, out VideoOutExports.DisplayBufferInfo info)
    {
        info = new VideoOutExports.DisplayBufferInfo(bufferIndex == 1 ? SecondDisplay : display, DisplayFormat, 0, side, side, side);
        return handle == Handle && (bufferIndex == 0 || (bufferIndex == 1 && SecondDisplay != 0));
    }

    public int TryReserveFlipRequest(int handle, int bufferIndex, int flipMode, long flipArg, bool gpuQueued, out ulong requestId) =>
        TryReserveFlipRequest(handle, bufferIndex, flipMode, flipArg, gpuQueued, out requestId, 0);

    public ulong AllocateGpuFlipId(int handle, int bufferIndex)
    {
        lock (_gate)
        {
            var id = ++_next;
            _unpublished.Add(id, (handle, bufferIndex));
            _allocations.Add((id, Environment.CurrentManagedThreadId));
            return id;
        }
    }

    public int TryReserveFlipRequest(int handle, int bufferIndex, int flipMode, long flipArg, bool gpuQueued, out ulong requestId,
        ulong allocatedId)
    {
        lock (_gate)
        {
            requestId = 0;
            if (allocatedId != 0 && !_unpublished.Remove(allocatedId))
            {
                return unchecked((int)0x8029_0001);
            }

            requestId = allocatedId != 0 ? allocatedId : ++_next;
            _pending.Add(requestId, (handle, bufferIndex));
            _reservations.Add((requestId, flipArg, Environment.CurrentManagedThreadId));
            return 0;
        }
    }
}
