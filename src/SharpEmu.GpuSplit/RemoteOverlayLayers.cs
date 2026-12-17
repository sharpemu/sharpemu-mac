// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using SharpEmu.GpuRemote;
using SharpEmu.Libs.Overlay;

namespace SharpEmu.GpuSplit;

/// <summary>
/// Process B's overlay layers: the frames the guest process painted (<see cref="SplitOverlayLayerSender"/>),
/// put together from their <see cref="GpuRemoteMessage.OverlayLayer"/> pieces, for the presenter
/// (<see cref="OverlayLayerOutput.Source"/>).
/// </summary>
internal sealed class RemoteOverlayLayers : IOverlayLayerSource
{
    private readonly object _gate = new();
    private readonly Dictionary<int, OverlayLayerFrame> _frames = new();
    private readonly List<OverlayLayerFrame> _ordered = [];
    private readonly Action<string> _report;
    private long _version;
    private long _systemVersion;

    // The layer being received: its pieces arrive back to back on the ring thread.
    private OverlayLayerMessage _pending;
    private byte[]? _pixels;
    private uint _received;

    public RemoteOverlayLayers(Action<string> report)
    {
        _report = report;
    }

    public long Version => Interlocked.Read(ref _version);

    public long SystemVersion => Interlocked.Read(ref _systemVersion);

    private void Changed(bool system)
    {
        Interlocked.Increment(ref _version);
        if (system)
        {
            Interlocked.Increment(ref _systemVersion);
        }
    }

    // Draw order: the layer's order, then its id (A's registry inserts a layer after those of the same order, and ids
    // grow with registration), as A's painter collects them.
    public void Collect(int surfaceWidth, int surfaceHeight, List<OverlayLayerFrame> frames, bool systemOnly = false)
    {
        lock (_gate)
        {
            _ordered.Clear();
            foreach (var frame in _frames.Values)
            {
                // A layer painted for the previous size waits for its repaint at this one.
                if (frame.SurfaceWidth == surfaceWidth && frame.SurfaceHeight == surfaceHeight &&
                    (!systemOnly || frame.IsSystem))
                {
                    _ordered.Add(frame);
                }
            }

            _ordered.Sort(static (a, b) => a.Order != b.Order ? a.Order.CompareTo(b.Order) : a.Id.CompareTo(b.Id));
            frames.AddRange(_ordered);
            _ordered.Clear();
        }
    }

    /// <summary>One <see cref="GpuRemoteMessage.OverlayLayer"/> record, on the ring thread.</summary>
    public void Take(ReadOnlySpan<byte> payload)
    {
        var header = GpuSplitWire.Read<OverlayLayerMessage>(payload);
        var piece = payload[Unsafe.SizeOf<OverlayLayerMessage>()..];
        if (header.Visible == OverlayLayerVisibility.Moved)
        {
            lock (_gate)
            {
                if (_frames.TryGetValue((int)header.Id, out var held) && held.Revision == header.Revision)
                {
                    _frames[held.Id] = held.WithHorizontalOffset(header.HorizontalOffset);
                    Changed(held.IsSystem);
                }
                else
                {
                    // Only after a painted record for this revision was refused (reported there): the layer keeps its
                    // last good pixels where they were until its next revision is painted.
                    _report($"Overlay layer {header.Id} moved at revision {header.Revision}, which this process does not hold; the move is dropped.");
                }
            }

            return;
        }

        if (header.Visible == OverlayLayerVisibility.Hidden)
        {
            _pixels = null;
            lock (_gate)
            {
                if (_frames.Remove((int)header.Id, out var removed))
                {
                    Changed(removed.IsSystem);
                }
            }

            return;
        }

        if ((ulong)header.Width * header.Height * 4 != header.TotalBytes || header.TotalBytes == 0)
        {
            _report($"An overlay layer record's size {header.Width}x{header.Height} does not match its {header.TotalBytes} bytes; the layer is dropped.");
            _pixels = null;
            return;
        }

        if (header.Offset == 0)
        {
            _pending = header;
            _pixels = new byte[header.TotalBytes];
            _received = 0;
        }
        else if (_pixels is null || _pending.Id != header.Id || _pending.Revision != header.Revision ||
                 _pending.TotalBytes != header.TotalBytes || _received != header.Offset)
        {
            _report("An overlay layer piece arrived out of order; the layer is dropped.");
            _pixels = null;
            return;
        }

        if ((ulong)header.Offset + (ulong)piece.Length > header.TotalBytes)
        {
            throw new InvalidDataException("An overlay layer piece reaches past its layer.");
        }

        piece.CopyTo(_pixels!.AsSpan((int)header.Offset));
        _received = header.Offset + (uint)piece.Length;
        if (_received != header.TotalBytes)
        {
            return;
        }

        var frame = new OverlayLayerFrame(
            (int)header.Id, header.Revision, (int)header.SurfaceWidth, (int)header.SurfaceHeight, header.Left,
            header.Top, (int)header.Width, (int)header.Height, _pixels, header.Order, header.HorizontalOffset);
        _pixels = null;
        lock (_gate)
        {
            var system = frame.IsSystem || (_frames.TryGetValue(frame.Id, out var previous) && previous.IsSystem);
            _frames[frame.Id] = frame;
            Changed(system);
        }
    }
}
