// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Text;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>What a command buffer of the main queue was made for.</summary>
internal enum MetalCommandBufferKind : byte
{
    Submission,
    UploadPrelude,
    KeepWarm,
    HoistStandIn,
}

/// <summary>
/// The barriers one command buffer waits at, for the stall report. Each is a signal and a wait encoded one after the
/// other in that same buffer. The shared event is signalled ahead of every CPU-visible one, so its value says how many
/// of them the GPU has passed; a device-only event has no value the CPU can read.
/// </summary>
internal readonly record struct MetalBarrierMarks(nint SharedEvent, ulong SharedBefore, ulong SharedLast, ulong DeviceBarriers);

/// <summary>
/// The command buffers of the main queue that are committed and not finished (or about to be committed), oldest first:
/// those a classic Metal queue counts against its limit. The worker adds and drops them; any thread may describe them.
/// </summary>
/// <remarks>
/// A Metal 4 queue has no limit and never waits by itself. The worker keeps to the same one there: past it a new
/// submission only takes more memory for the time until the GPU gets to it.
///
/// A buffer counts until it has completed, which is later than the shared-event signal at its end. The lock is held for
/// status reads only, never across a call that can block, so the stall report always gets it.
/// </remarks>
internal sealed class MetalCommandBufferSlots
{
    /// <summary>
    /// The classic main queue's maxCommandBufferCount: -commandBuffer blocks while this many are unfinished.
    /// </summary>
    internal const int QueueLimit = 64;

    /// <summary>Buffers kept free below <see cref="QueueLimit"/> for those made beside the one being recorded.</summary>
    internal const int Reserve = 4;

    private static readonly nint SelRetain = MetalNative.Selector("retain");
    private static readonly nint SelRelease = MetalNative.Selector("release");
    private static readonly nint SelSignaledValue = MetalNative.Selector("signaledValue");

    private static readonly string[] StatusNames = ["not enqueued", "enqueued", "committed", "scheduled", "completed", "error"];
    private static readonly string[] KindNames = ["submission", "upload-prelude", "keep-warm", "hoist-stand-in"];

    private readonly record struct Slot(
        MetalCommandBuffer Buffer,
        ulong Serial,
        MetalCommandBufferKind Kind,
        long Committed,
        MetalBarrierMarks Barriers,
        (ulong Allocations, ulong Bytes) Residency,
        string? WorkKind,
        string? WorkLabel);

    private readonly object _gate = new();
    private readonly Queue<Slot> _slots = new(QueueLimit);

    /// <summary>Buffers held here, finished or not.</summary>
    internal int Tracked
    {
        get
        {
            lock (_gate)
            {
                return _slots.Count;
            }
        }
    }

    /// <summary>Adds a buffer that is about to be committed. It and its shared event are kept until it has finished.</summary>
    internal void Track(
        MetalCommandBuffer buffer, ulong serial, MetalCommandBufferKind kind, in MetalBarrierMarks barriers = default,
        (ulong Allocations, ulong Bytes) residency = default, string? workKind = null, string? workLabel = null)
    {
        buffer.Retain();
        if (barriers.SharedEvent != 0)
        {
            MetalNative.SendVoid(barriers.SharedEvent, SelRetain);
        }

        lock (_gate)
        {
            _slots.Enqueue(new Slot(buffer, serial, kind, Stopwatch.GetTimestamp(), barriers, residency, workKind, workLabel));
        }
    }

    /// <summary>Lets go of the finished buffers at the front and returns how many are left. The queue's worker only.</summary>
    internal int CountUnfinished()
    {
        while (true)
        {
            Slot finished;
            lock (_gate)
            {
                if (_slots.Count == 0 || !Finished(_slots.Peek()))
                {
                    return _slots.Count;
                }

                finished = _slots.Dequeue();
            }

            Let(finished);
        }
    }

    /// <summary>Whether the oldest buffer has finished, or none is left.</summary>
    internal bool OldestFinished()
    {
        lock (_gate)
        {
            return _slots.Count == 0 || Finished(_slots.Peek());
        }
    }

    /// <summary>Lets go of every buffer, finished or not (the host is being disposed).</summary>
    internal void ReleaseAll()
    {
        while (true)
        {
            Slot slot;
            lock (_gate)
            {
                if (!_slots.TryDequeue(out slot))
                {
                    return;
                }
            }

            Let(slot);
        }
    }

    /// <summary>Any thread: how many buffers are unfinished, and what the oldest <paramref name="oldest"/> of them are at.</summary>
    internal (int Unfinished, List<string> Oldest) Describe(int oldest)
    {
        var lines = new List<string>(oldest);
        var unfinished = 0;
        lock (_gate)
        {
            foreach (var slot in _slots)
            {
                if (Finished(slot))
                {
                    continue;
                }

                if (unfinished++ < oldest)
                {
                    lines.Add(Describe(slot));
                }
            }
        }

        return (unfinished, lines);
    }

    private static string Describe(in Slot slot)
    {
        var status = slot.Buffer.Status();
        var text = new StringBuilder();
        text.Append(CultureInfo.InvariantCulture,
            $"serial={slot.Serial} kind={KindNames[(int)slot.Kind]} " +
            $"status=[{(status < (nuint)StatusNames.Length ? StatusNames[status] : status.ToString(CultureInfo.InvariantCulture))}] " +
            $"age_s={Stopwatch.GetElapsedTime(slot.Committed).TotalSeconds:F1} ");
        // Metal 4 reports when the GPU started a commit only once it has finished it.
        text.Append(slot.Buffer.IsMetal4
            ? "gpu_started=unknown"
            : $"kernel_started={Reached(slot.Buffer.KernelStartTime())} kernel_ended={Reached(slot.Buffer.KernelEndTime())} " +
              $"gpu_started={Reached(slot.Buffer.GpuStartTime())}");
        var barriers = slot.Barriers;
        if (barriers.SharedEvent != 0)
        {
            var signaled = MetalV2Native.SendValue64(barriers.SharedEvent, SelSignaledValue);
            var passed = Math.Clamp(signaled, barriers.SharedBefore, barriers.SharedLast) - barriers.SharedBefore;
            text.Append(CultureInfo.InvariantCulture,
                $" cpu_barriers=[passed={passed} of={barriers.SharedLast - barriers.SharedBefore} " +
                $"signaled={signaled} last_wait={barriers.SharedLast}]");
        }

        text.Append(CultureInfo.InvariantCulture,
            $" device_barriers={barriers.DeviceBarriers} " +
            $"residency=[allocations={slot.Residency.Allocations} mb={slot.Residency.Bytes / (1024 * 1024)}]");
        return text.Append(slot.WorkLabel is null ? " last=none" : $" last={slot.WorkKind} {slot.WorkLabel}").ToString();
    }

    // Metal gives these times as they are reached and zero before.
    private static string Reached(double time) => time > 0 ? "yes" : "no";

    // Completed, or the error status after it.
    private static bool Finished(in Slot slot) => slot.Buffer.Status() >= MetalCommandBuffer.StatusCompleted;

    private static void Let(in Slot slot)
    {
        slot.Buffer.Release();
        if (slot.Barriers.SharedEvent != 0)
        {
            MetalNative.SendVoid(slot.Barriers.SharedEvent, SelRelease);
        }
    }
}
