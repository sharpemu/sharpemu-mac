// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;

namespace SharpEmu.Gpu.Metal.V2;

// How many command buffers the worker puts on the main queue, and its wait once there are that many.
//
// The classic queue's own limit is a wait inside -commandBuffer that nothing can end but the GPU: the worker in it sees no stop and
// no failure, and no counter or report says it is there. A game that fills the queue spends its time in that call, so
// when the GPU stopped, all the log had was a worker "in" whatever asked for the next buffer. The worker now waits
// itself, a few buffers below Metal's limit: the wait ends with the worker's other waits, is counted (cb_limit on the
// PERF line), and says what the oldest buffers are at once it lasts longer than GPU work can.
//
// The wait cannot close a circle. It is for the oldest committed buffer, and a committed buffer never waits for one that
// is not committed yet:
// - a barrier's wait follows its own signal in the same buffer, on an event no other unfinished buffer uses
//   (EncodeEventBarrier, EncodeDeviceEventBarrier, TakeLabelEvent);
// - an encoder waits for the encoder fence of encoders before it in commit order (EncoderOrdering);
// - an upload prelude is committed as soon as it is encoded, and waits for nothing of the buffer still open;
// - the gate-hoist probe's stand-in waits for a buffer of the other queue that was committed before it.
// The reserve is for the buffers made while another is open or beside it (a prelude, the keep-warm buffer): they have
// room without waiting for a buffer the worker would have to commit first.
internal sealed partial class MetalRenderHost
{
    internal const int DefaultCommandBufferLimit = MetalCommandBufferSlots.QueueLimit - MetalCommandBufferSlots.Reserve;

    // macOS ends work that keeps the GPU for about 5 s, a wait for an event included, and the buffer then finishes with
    // an error. One that is unfinished for longer, and has not failed, is not running.
    private const int CommandBufferStallMilliseconds = 6000;
    private const int MaxInFlightReports = 4;
    private const int OldestDescribed = 3;

    private readonly MetalCommandBufferSlots _commandBufferSlots = new();
    private Func<bool>? _oldestCommandBufferFinished;
    private long _commandBufferWantedSince;
    private long _commandBufferWaits;
    private long _commandBufferWaitTicks;
    private long _commandBufferWaitsCut;
    private long _commandBufferStalls;
    private int _commandBufferPeak;
    private int _inFlightReports;

    /// <summary>
    /// Unfinished command buffers on the main queue, the open one included, past which the worker waits for the oldest
    /// (SHARPEMU_METAL_V2_COMMAND_BUFFER_LIMIT); zero leaves the wait to Metal.
    /// </summary>
    internal int CommandBufferLimit { get; set; } =
        ParseCommandBufferLimit(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_COMMAND_BUFFER_LIMIT"));

    /// <summary>How long a wait for a free command buffer lasts before it is reported.</summary>
    internal int CommandBufferStallReportMilliseconds { get; set; } = CommandBufferStallMilliseconds;

    internal static int ParseCommandBufferLimit(string? configured) =>
        !int.TryParse(configured, NumberStyles.Integer, CultureInfo.InvariantCulture, out var limit) || limit < 0
            ? DefaultCommandBufferLimit
            : limit == 0 ? 0 : Math.Clamp(limit, 2, DefaultCommandBufferLimit);

    // The one place a command buffer of the main queue is made. extra: beside the one being recorded, from the reserve.
    private MetalCommandBuffer NewCommandBuffer(bool extra = false)
    {
        Volatile.Write(ref _commandBufferWantedSince, Stopwatch.GetTimestamp());
        try
        {
            WaitForCommandBufferRoom(extra);
            return Recorded(EncoderStatusEnabled
                ? RecordQueue.NewCommandBuffer(EncoderStatusDescriptor.Value)
                : RecordQueue.NewCommandBuffer());
        }
        finally
        {
            Volatile.Write(ref _commandBufferWantedSince, 0);
        }
    }

    // Returns once the new buffer makes at most the limit of unfinished ones, or when the worker's waits are cancelled: the
    // buffer then comes out of the reserve, so a worker that is being stopped gets as far as noticing it. Without a limit
    // it only lets go of the finished ones.
    private void WaitForCommandBufferRoom(bool extra)
    {
        var limit = CommandBufferLimit;
        var allowed = limit + (extra ? MetalCommandBufferSlots.Reserve : 0) - 1 - (_commandBuffer.IsNull ? 0 : 1);
        var unfinished = _commandBufferSlots.CountUnfinished();
        if (unfinished + 1 > _commandBufferPeak)
        {
            _commandBufferPeak = unfinished + 1;
        }

        if (limit == 0 || unfinished <= allowed)
        {
            return;
        }

        var started = Stopwatch.GetTimestamp();
        var stalled = false;
        _oldestCommandBufferFinished ??= _commandBufferSlots.OldestFinished;
        do
        {
            if (!_completions.WaitUntil(_oldestCommandBufferFinished, CommandBufferStallReportMilliseconds))
            {
                if (!stalled)
                {
                    stalled = true;
                    Interlocked.Increment(ref _commandBufferStalls);
                    ReportInFlight($"The worker has waited {Seconds(started)} s for the GPU to finish a command buffer.");
                }
            }
            else if (!_commandBufferSlots.OldestFinished())
            {
                Interlocked.Increment(ref _commandBufferWaitsCut);
                break;
            }
        }
        while (_commandBufferSlots.CountUnfinished() > allowed);

        Interlocked.Increment(ref _commandBufferWaits);
        Interlocked.Add(ref _commandBufferWaitTicks, Stopwatch.GetTimestamp() - started);
        if (stalled)
        {
            Console.Error.WriteLine($"[METAL-V2][WARN] The wait for a command buffer ended after {Seconds(started)} s.");
        }
    }

    private static string Seconds(long since) =>
        Stopwatch.GetElapsedTime(since).TotalSeconds.ToString("F1", CultureInfo.InvariantCulture);

    /// <summary>Waits for a free command buffer since startup, those cut short by a stop, and those that were reported.</summary>
    internal (long Waits, long Cut, long Stalls) CommandBufferWaits =>
        (Interlocked.Read(ref _commandBufferWaits), Interlocked.Read(ref _commandBufferWaitsCut),
            Interlocked.Read(ref _commandBufferStalls));

    /// <summary>Command buffers still kept for the count, the finished ones the worker has not let go of included.</summary>
    internal int TrackedCommandBuffers => _commandBufferSlots.Tracked;

    private long _reportedCommandBufferWaits;
    private long _reportedCommandBufferWaitTicks;

    // The PERF line's view: waits, their time and the deepest queue since the last line; cut and stalls since startup.
    private string DescribeCommandBufferWindow()
    {
        var (waits, cut, stalls) = CommandBufferWaits;
        var ticks = Interlocked.Read(ref _commandBufferWaitTicks);
        var text = string.Create(CultureInfo.InvariantCulture,
            $"cb_limit=[limit={CommandBufferLimit} waits={waits - _reportedCommandBufferWaits} " +
            $"wait_ms={(ticks - _reportedCommandBufferWaitTicks) * 1000.0 / Stopwatch.Frequency:F1} peak={_commandBufferPeak} " +
            $"cut={cut} stalls={stalls}]");
        (_reportedCommandBufferWaits, _reportedCommandBufferWaitTicks, _commandBufferPeak) = (waits, ticks, 0);
        return text;
    }

    // A buffer of this host about to be committed to the main queue, with what the stall report says about it.
    private void TrackSubmission(MetalCommandBuffer buffer, ulong serial, (ulong Allocations, ulong Bytes) residency) =>
        _commandBufferSlots.Track(buffer, serial, MetalCommandBufferKind.Submission, BarrierMarksOf(serial), residency,
            _lastWorkKind, _lastWorkLabel);

    private MetalBarrierMarks BarrierMarksOf(ulong serial)
    {
        var shared = LabelBarrierShared && _labelBarrierEvent != 0 && _labelBarrierSerial == serial;
        return new MetalBarrierMarks(
            shared ? _labelBarrierEvent : 0,
            shared ? _labelBarrierBefore : 0,
            shared ? _labelBarrierValue : 0,
            _deviceBarrierEvent != 0 && _deviceBarrierSerial == serial ? _deviceBarrierValue - _deviceBarrierBefore : 0);
    }

    // A wait of the worker for the GPU that lasts, said while it lasts: the watchdog may never report it.
    private void ReportInFlight(string reason)
    {
        if (Interlocked.Increment(ref _inFlightReports) > MaxInFlightReports)
        {
            return;
        }

        Console.Error.WriteLine($"[METAL-V2][WARN] {reason}");
        foreach (var line in DescribeInFlight())
        {
            Console.Error.WriteLine($"[METAL-V2][IN-FLIGHT] {line}");
        }
    }

    /// <summary>Any thread: the main queue's unfinished command buffers, what the oldest are at, and the memory behind them.</summary>
    internal IEnumerable<string> DescribeInFlight()
    {
        var (unfinished, oldest) = _commandBufferSlots.Describe(OldestDescribed);
        var wanted = Volatile.Read(ref _commandBufferWantedSince);
        yield return $"in_flight: unfinished={unfinished} limit={CommandBufferLimit} queue_limit={MetalCommandBufferSlots.QueueLimit} " +
            $"worker=[{(wanted == 0 ? "not waiting for a command buffer" : $"waiting for a command buffer for {Seconds(wanted)} s")}]";
        for (var index = 0; index < oldest.Count; index++)
        {
            yield return $"in_flight[{index}]: {oldest[index]}";
        }

        const ulong Mb = 1024 * 1024;
        var host = MetalHostMemory.Sample();
        yield return $"memory: device_mb={MetalV2Native.SendValue64(_device, SelDeviceCurrentAllocatedSize) / Mb} " +
            $"working_set_mb={MetalV2Native.SendValue64(_device, SelRecommendedMaxWorkingSetSize) / Mb} " +
            $"held_for_gpu_mb={_guestMemory.RetiredBytes / Mb} host_available_mb={host.AvailableBytes / Mb} " +
            $"host_mb={host.PhysicalBytes / Mb} pressure={host.Pressure}";
    }
}
