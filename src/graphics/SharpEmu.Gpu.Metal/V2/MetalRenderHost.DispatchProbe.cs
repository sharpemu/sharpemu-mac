// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_METAL_V2_DISPATCH_PROBE=<hash,...> (diagnostic, off without it): what a named program's dispatches need before
// them to run right. Each program goes through the preparations SHARPEMU_METAL_V2_DISPATCH_PROBE_MODES names (wait, event,
// commit, none unless set), one per dispatch, and starts one further along in the next frame, so that every program meets
// every preparation at every place of the frame:
//   none    nothing;
//   event   an event barrier in the same command buffer: every encoder before the dispatch has finished and is visible;
//   commit  the command buffer is committed, so the dispatch opens a submission of its own; nothing is waited for;
//   wait    the same, and the host waits until the GPU has finished it and its completion work has run.
// Each gets a line with the submission and the words the host read for it; SHARPEMU_METAL_V2_PROFILE_PASSES=1 has the time.
internal sealed partial class MetalRenderHost
{
    private enum DispatchProbeMode
    {
        None,
        Event,
        Commit,
        Wait,
    }

    private const int MaxDispatchProbeLines = 2000;
    private const int MaxDispatchProbeWords = 48;

    private static readonly HashSet<ulong> DispatchProbeHashes = ParseDumpBufferHashesFrom("SHARPEMU_METAL_V2_DISPATCH_PROBE");
    private static readonly DispatchProbeMode[] DispatchProbeModes = ParseDispatchProbeModes(
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DISPATCH_PROBE_MODES"));

    private readonly Dictionary<ulong, int> _dispatchProbeIndices = [];
    private long _dispatchProbeFlip = -1;
    private int _dispatchProbeFrames;
    private int _dispatchProbeLines;

    private static DispatchProbeMode[] ParseDispatchProbeModes(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return [DispatchProbeMode.Wait, DispatchProbeMode.Event, DispatchProbeMode.Commit, DispatchProbeMode.None];
        }

        return text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(static name => Enum.Parse<DispatchProbeMode>(name, ignoreCase: true)).ToArray();
    }

    // In the bind, after the stage's images are acquired and before its buffers and argument buffer are written.
    private void ProbeDispatch(MetalStageBindings stage, SharpEmu.ShaderCompiler.Resources.ResourceSnapshot snapshot)
    {
        if (DispatchProbeHashes.Count == 0 || !DispatchProbeHashes.Contains(stage.Program.Hash))
        {
            return;
        }

        var flip = Interlocked.Read(ref _flips);
        if (flip != _dispatchProbeFlip)
        {
            _dispatchProbeFlip = flip;
            _dispatchProbeFrames++;
            _dispatchProbeIndices.Clear();
        }

        var index = _dispatchProbeIndices.GetValueOrDefault(stage.Program.Hash);
        _dispatchProbeIndices[stage.Program.Hash] = index + 1;
        // The program's hash sets where it starts, so that one frame's first dispatches don't all get the same one.
        var start = (int)(stage.Program.Hash % (ulong)DispatchProbeModes.Length);
        var mode = DispatchProbeModes[(_dispatchProbeFrames - 1 + index + start) % DispatchProbeModes.Length];
        var encodersBefore = _encodersInBuffer;
        var serialBefore = _submissionSerial;
        switch (mode)
        {
            case DispatchProbeMode.Event:
                EndEncoders(PassEndCause.Other);
                EncodeEventBarrier(EnsureCommandBuffer());
                break;
            case DispatchProbeMode.Commit:
                FlushCommandBuffer(MetalFlushCause.Other);
                break;
            case DispatchProbeMode.Wait:
                FlushAndWaitForGpu(MetalWaitReason.Other);
                break;
        }

        if (_dispatchProbeLines++ >= MaxDispatchProbeLines)
        {
            return;
        }

        static string Words(uint[] words) =>
            string.Join(',', words.Take(MaxDispatchProbeWords).Select(static word => word.ToString("X", CultureInfo.InvariantCulture)));
        Console.Error.WriteLine(
            $"[METAL-V2][DISPATCH-PROBE] frame={_dispatchProbeFrames} flip={flip} mode={mode} hash=0x{stage.Program.Hash:X16} " +
            $"serial={_submissionSerial} after={serialBefore}+{encodersBefore} completed={CompletedSerial} " +
            $"user=[{Words(snapshot.UserData)}] table=[{Words(snapshot.FlattenedResourceTable)}] ranges=[" +
            string.Join(' ', snapshot.DeviceAddressRanges.Take(16).Select(static range =>
                $"h{range.Handle}:{(range.Planned ? string.Empty : "?")}{range.Base:X}+{range.Size:X}{(range.Written ? "w" : string.Empty)}")) + "]");
    }
}
