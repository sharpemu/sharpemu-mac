// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;

namespace SharpEmu.Gpu.Metal.V2;

internal sealed partial class MetalRenderHost
{
    private const uint FrameStateMark = 0x31534647;

    /// <summary>See <see cref="SharpEmu.Libs.Gpu.FrameState.IFrameStateBackend.SaveFrameState"/>. Behind every accepted submission.</summary>
    internal IReadOnlyList<string> SaveFrameState(BinaryWriter writer)
    {
        IReadOnlyList<string> lost = [];
        if (RunOnWorker(() => lost = SaveFrameState(writer)))
        {
            return lost;
        }

        DrainDraws();
        // All of the GPU's address space but the page at 0, which no valid range has.
        _imageCache.PublishStaleHtiles(TrackerLayout.PageBytes, TrackerLayout.SpaceBytes - TrackerLayout.PageBytes);
        SynchronizeGpu();
        writer.Write(FrameStateMark);
        var refusals = new List<string>();
        CommandStream.SaveFrameState(writer, refusals);
        var share = _guestMemory.GdsWords();
        writer.Write(share.Length);
        writer.Write(share);
        try
        {
            lost = _imageCache.SaveFrameState(writer);
        }
        catch (NotSupportedException exception)
        {
            refusals.Add($"image metadata: {exception.Message}");
        }

        return refusals.Count == 0 ? lost : throw new InvalidOperationException(string.Join("; ", refusals));
    }

    /// <summary>See <see cref="SharpEmu.Libs.Gpu.FrameState.IFrameStateBackend.StandsAt"/>. From any thread.</summary>
    internal IReadOnlyList<ulong> StandsAt() => GpuHasWork ? [] : CommandStream.StandsAt();

    /// <summary>See <see cref="SharpEmu.Libs.Gpu.FrameState.IFrameStateBackend.StandsStill"/>. From any thread.</summary>
    internal bool StandsStill() => !GpuHasWork && CommandStream.StandsStill();

    /// <summary>The number of the work recorded now, or of the next to be recorded. Unlike <see cref="SubmissionSerial"/> it begins none.</summary>
    internal ulong RecordedWork => HasOpenBuffer ? SubmissionSerial : Volatile.Read(ref _previousSerial) + 1;

    // Read from any thread: one word of the buffer says whether there is one.
    private bool HasOpenBuffer
    {
        get
        {
            Interlocked.MemoryBarrier();
            return !_commandBuffer.IsNull;
        }
    }

    private bool GpuHasWork =>
        CommandThreadHasWork || Completions.SignaledValue < Volatile.Read(ref _previousSerial) || OpenWorkMoves();

    // A command buffer may stay open while every queue is blocked: nobody commits it until one goes on. After this long it is no work
    // under way (the callers ask about the queues as well).
    private static readonly long OpenWorkTicks = System.Diagnostics.Stopwatch.Frequency / 50;
    private readonly Lock _openWorkGate = new();
    private (ulong Serial, long Since) _openWork;

    private bool OpenWorkMoves()
    {
        lock (_openWorkGate)
        {
            if (!HasOpenBuffer)
            {
                _openWork = default;
                return false;
            }

            var (serial, now) = (Volatile.Read(ref _submissionSerial), System.Diagnostics.Stopwatch.GetTimestamp());
            if (_openWork.Since == 0 || _openWork.Serial != serial)
            {
                _openWork = (serial, now);
            }

            return now - _openWork.Since < OpenWorkTicks;
        }
    }

    private MetalGpuFiller? _filler;

    /// <summary>See <see cref="SharpEmu.Libs.Gpu.FrameState.IFrameStateBackend.KeepGpuBusy"/>.</summary>
    internal void KeepGpuBusy(Action<double, double> filled)
    {
        if (RunOnWorker(() => KeepGpuBusy(filled)))
        {
            return;
        }

        if (GateHoistProbe)
        {
            throw new NotSupportedException("The gate-hoist probe commits work of its own: the GPU cannot be kept busy beside it.");
        }

        if (_filler is null)
        {
            Volatile.Write(ref _filler, new MetalGpuFiller(_device, Volatile.Read(ref _previousSerial), () => Completions.SignaledValue, filled));
        }
    }

    /// <summary>What GPU work there is, for a report.</summary>
    internal string DescribeWork() =>
        $"GPU work: {(HasOpenBuffer ? $"{Volatile.Read(ref _submissionSerial)} open, " : "")}{Volatile.Read(ref _previousSerial)} committed, " +
        $"{Completions.SignaledValue} finished{(CommandThreadHasWork ? ", the command thread has more" : "")}";

    /// <summary>See <see cref="SharpEmu.Libs.Gpu.FrameState.IFrameStateBackend.LoadFrameState"/>. Behind every accepted submission.</summary>
    internal IReadOnlyList<string> LoadFrameState(BinaryReader reader, bool images)
    {
        IReadOnlyList<string> notes = [];
        if (RunOnWorker(() => notes = LoadFrameState(reader, images)))
        {
            return notes;
        }

        SynchronizeGpu();
        if (reader.ReadUInt32() != FrameStateMark)
        {
            throw new InvalidDataException("This is no saved frame state of the Metal backend.");
        }

        var all = new List<string>(CommandStream.LoadFrameState(reader));
        var share = _guestMemory.GdsWords();
        var length = reader.ReadInt32();
        if (length != share.Length)
        {
            throw new InvalidDataException($"The recording's data share has {length} bytes, this build's {share.Length}.");
        }

        reader.BaseStream.ReadExactly(share);
        if (images)
        {
            all.AddRange(_imageCache.LoadFrameState(reader));
        }

        return all;
    }
}
