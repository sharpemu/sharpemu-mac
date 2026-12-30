// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.FrameState;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;

namespace SharpEmu.Libs.Gpu.GpuCommands;

public sealed partial class CommandStreamQueue
{
    /// <summary>
    /// Saves the registers of every queue that ever ran. Only from work behind all accepted submissions (a control barrier): then no
    /// queue is inside one, wherever in its submission the frame's flip stood. Every reason that speaks against it goes into
    /// <paramref name="refusals"/>, and what was written is of no use then.
    /// </summary>
    public void SaveFrameState(BinaryWriter writer, List<string> refusals)
    {
        lock (_gate)
        {
            foreach (var queue in _queues)
            {
                if (queue.First is { } head)
                {
                    var wait = head.Value.Blocked ? $", waiting for {head.Value.Wait.Kind} at 0x{head.Value.Wait.Address:X}" : "";
                    refusals.Add($"queue {head.Value.QueueId} has {queue.Count} unfinished submissions, the first {(head.Value.Started ? "begun" : "not begun")}{wait}");
                }
            }
        }

        var graph = new PlainGraph();
        writer.Write(_syntheticOcclusionCounters.Length);
        foreach (var counter in _syntheticOcclusionCounters)
        {
            writer.Write(counter);
        }

        writer.Write(_interpreters.Count(static interpreter => interpreter is not null));
        for (var queue = 0; queue < _interpreters.Length; queue++)
        {
            if (_interpreters[queue] is { } interpreter)
            {
                writer.Write(queue);
                try
                {
                    interpreter.SaveFrameState(writer, graph);
                }
                catch (Exception exception) when (exception is InvalidOperationException or NotSupportedException)
                {
                    refusals.Add($"queue {queue}: {exception.Message}");
                }
            }
        }
    }

    /// <summary>The guest words the queues wait for, when none of them has anything else to run; else empty.</summary>
    public IReadOnlyList<ulong> StandsAt()
    {
        lock (_gate)
        {
            if (_controlBarriers.Count == 0 && _submissionCount == 0 || HasRunnableWorkLocked())
            {
                return [];
            }

            var words = new List<ulong>();
            foreach (var queue in _queues)
            {
                if (queue.First is { Value: { Blocked: true, Wait: { Kind: CommandWaitKind.GuestMemory or CommandWaitKind.Unknown, Address: not 0 } } head })
                {
                    words.Add(head.Wait.Address);
                }
            }

            return words;
        }
    }

    /// <summary>
    /// Whether nothing here goes on by itself: no work is left, or every queue is blocked, and none by a pipeline still compiled.
    /// </summary>
    public bool StandsStill()
    {
        lock (_gate)
        {
            return !_processing && !HasRunnableWorkLocked() &&
                !_queues.Any(static queue => queue.First is { Value: { Blocked: true, Wait.Kind: CommandWaitKind.Pipeline } });
        }
    }

    /// <summary>Every queue that waits looks again: a gate has opened (FrameRecordHooks.Gate).</summary>
    public void LookAgain()
    {
        lock (_gate)
        {
            WakeMatchingLocked(static wait => wait.Kind == CommandWaitKind.Unknown, DsWakeSource.GuestMemoryWritten);
        }
    }

    /// <summary>Loads what <see cref="SaveFrameState"/> saved; returns what the two builds do not share, one line each.</summary>
    public IReadOnlyList<string> LoadFrameState(BinaryReader reader)
    {
        // Before the conservative rasterization bit was decoded.
        var graph = new PlainGraph().AllowShorter<RasterModeRegisters>(12);
        if (reader.ReadInt32() != _syntheticOcclusionCounters.Length)
        {
            throw new InvalidDataException("The recording has another number of occlusion counters.");
        }

        for (var index = 0; index < _syntheticOcclusionCounters.Length; index++)
        {
            _syntheticOcclusionCounters[index] = reader.ReadUInt64();
        }

        for (var count = reader.ReadInt32(); count > 0; count--)
        {
            GetInterpreter(reader.ReadInt32()).LoadFrameState(reader, graph);
        }

        return graph.Notes;
    }
}
