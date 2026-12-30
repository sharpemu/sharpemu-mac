// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The host's side of the encoder ring (<see cref="MetalEncodeRing"/>, SHARPEMU_METAL_V2_ENCODE_THREAD): which command
/// buffers are recorded into it, and when what was recorded has to be played.
/// </summary>
/// <remarks>
/// The switch is taken where a main command buffer opens, with none open: everything recorded so far is played there, so
/// a buffer is either recorded as a whole or encoded directly as a whole.
/// </remarks>
internal sealed partial class MetalRenderHost
{
    private MetalEncodeRing? _encodeRing;
    private int _encodeMode;
    private int? _encodeModeOverride;
    private bool _encodeStopped;
    private long _encodeReportedFlips;

    /// <summary>Who makes the encoder calls: 0 the worker as it goes, else one of <see cref="MetalEncodeRing"/>'s modes.</summary>
    internal int EncodeMode
    {
        get => _encodeModeOverride ?? LiveSwitches.EncodeThread.Value;
        set => _encodeModeOverride = value;
    }

    internal MetalEncodeRing? EncodeRing => _encodeRing;

    // A diagnostic that asks Metal's own encoder for things while it is open gets that one: a ring would be drained at each.
    private int WantedEncodeMode() =>
        _encodeStopped || PassProfileEnabled || GateHoistProbe || EncoderStatusEnabled ? 0 : EncodeMode;

    private MetalCommandBuffer Recorded(MetalCommandBuffer buffer)
    {
        if (_commandBuffer.IsNull && _encodeRing is not { HasOpenBuffers: true } && WantedEncodeMode() is var mode && mode != _encodeMode)
        {
            if (mode != 0 && _encodeRing is null)
            {
                _encodeRing = new MetalEncodeRing();
                _completions.BeforeWait = () => _encodeRing.PlayAll(MetalDrainCause.Wait);
            }

            _encodeRing?.SetMode(mode);
            _encodeMode = mode;
            ShareResidencyWithRing(mode == 0 ? null : _encodeRing);
        }

        return _encodeMode == 0 || buffer.IsNull ? buffer : _encodeRing!.Record(buffer);
    }

    private void ShareResidencyWithRing(MetalEncodeRing? ring)
    {
        if (_guestMemory.SubmissionResidency is { } residency)
        {
            residency.Ring = ring;
        }
    }

    // Whether the ring's thread ended (none: true).
    private bool StopEncodeRing()
    {
        _encodeStopped = true;
        if (_encodeRing is not { } ring)
        {
            return true;
        }

        _completions.BeforeWait = null;
        _encodeMode = 0;
        var ended = ring.Stop();
        ShareResidencyWithRing(null);
        return ended;
    }

    private string DescribeEncodeWindow()
    {
        var flips = Interlocked.Read(ref _flipsPublished);
        var frames = flips - _encodeReportedFlips;
        _encodeReportedFlips = flips;
        return _encodeRing is { } ring ? ring.DescribeWindow(_encodeMode, frames) + " " : string.Empty;
    }
}
