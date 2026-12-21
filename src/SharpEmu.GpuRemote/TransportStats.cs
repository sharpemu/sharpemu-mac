// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace SharpEmu.GpuRemote;

/// <summary>
/// What the split transport costs in this process: records and bytes written per message kind, the wake system calls
/// the doorbells made and why, how the ring reader and the call waiters waited (data already there, found while
/// spinning, or a sleep), the synchronous calls by opcode with their time, the ring latency of each command stream
/// (guest submit to the GPU process's ring thread), and the process's own context switches, faults and system calls.
/// </summary>
/// <remarks>
/// Off unless <c>SHARPEMU_TRANSPORT_STATS=1</c>; then a <c>[TRANSPORT]</c> line every five seconds from each process.
/// Every counter is a plain interlocked add on a static array, so the call side stays safe in a signal handler (the
/// guest process makes calls from its fault handler); <see cref="SyncCallTable.PrepareForSignalContext"/> runs the
/// static constructor first. Off, each site costs one load of <see cref="Enabled"/>.
/// </remarks>
public static unsafe class TransportStats
{
    public static readonly bool Enabled =
        Environment.GetEnvironmentVariable("SHARPEMU_TRANSPORT_STATS") == "1";

    private const int Kinds = 64;
    private const int Opcodes = 32;
    private const int LatencySamples = 8192;

    /// <summary>Doorbell wake system calls, by the bell that made them.</summary>
    public enum Wake
    {
        /// <summary>A ring writer published a record while the reader slept.</summary>
        RingData,

        /// <summary>A ring reader gave space back while the writer waited for room.</summary>
        RingSpace,

        /// <summary>A caller posted a call while a server thread slept.</summary>
        CallService,

        /// <summary>A server answered a caller that slept.</summary>
        CallAnswer,

        /// <summary>A slot was freed while a caller waited for one.</summary>
        CallFree,
    }

    /// <summary>How a wait for the other process ended.</summary>
    public enum WaitSite
    {
        /// <summary>The ring reader (the peer's ring thread) waiting for records.</summary>
        RingReader,

        /// <summary>A ring writer waiting for room.</summary>
        RingWriterSpace,

        /// <summary>A call server thread waiting for requests.</summary>
        CallServer,

        /// <summary>A caller waiting for its answer.</summary>
        CallAnswer,
    }

    private const int WaitSites = 4;

    private static readonly long[] RecordsWritten = new long[Kinds];
    private static readonly long[] BytesWritten = new long[Kinds];
    private static readonly long[] RecordsRead = new long[Kinds];
    private static readonly long[] Wakes = new long[5];
    private static readonly long[] WaitImmediate = new long[WaitSites];
    private static readonly long[] WaitSpun = new long[WaitSites];
    private static readonly long[] WaitSlept = new long[WaitSites];
    private static readonly long[] SleptNanoseconds = new long[WaitSites];
    private static readonly long[] CallsMade = new long[Opcodes];
    private static readonly long[] CallNanoseconds = new long[Opcodes];
    private static readonly long[] CallsServed = new long[Opcodes];
    private static readonly long[] ServeNanoseconds = new long[Opcodes];
    private static readonly int[] RingLatency = new int[LatencySamples];
    private static long _ringLatencyCount;

    private static readonly long[] Reported = new long[Kinds * 3 + 5 + WaitSites * 4 + Opcodes * 4 + 1];
    private static Timer? _timer;
    private static long _windowStart;
    private static TaskEvents _lastEvents;

    /// <summary>"A" (the guest process) or "B" (the GPU process); names the line and the opcodes.</summary>
    public static string Role { get; set; } = "?";

    /// <summary>Extra text another layer appends to each line (the GPU process's queue latency).</summary>
    public static Func<string>? Extra { get; set; }

    /// <summary>Runs the static constructor; for <see cref="SyncCallTable.PrepareForSignalContext"/>.</summary>
    public static void Touch()
    {
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void NoteWrite(uint type, int length)
    {
        if (Enabled && type < Kinds)
        {
            Interlocked.Increment(ref RecordsWritten[type]);
            Interlocked.Add(ref BytesWritten[type], length + SpscRing.RecordHeaderSize);
            EnsureTimer();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void NoteRead(uint type)
    {
        if (Enabled && type < Kinds)
        {
            Interlocked.Increment(ref RecordsRead[type]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void NoteWake(Wake bell)
    {
        if (Enabled)
        {
            Interlocked.Increment(ref Wakes[(int)bell]);
        }
    }

    /// <summary>A wait that found its condition already true (no spin, no sleep).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void NoteWaitImmediate(WaitSite site)
    {
        if (Enabled)
        {
            Interlocked.Increment(ref WaitImmediate[(int)site]);
        }
    }

    /// <summary>A wait that ended while spinning.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void NoteWaitSpun(WaitSite site)
    {
        if (Enabled)
        {
            Interlocked.Increment(ref WaitSpun[(int)site]);
        }
    }

    /// <summary>One sleep (a system call that blocks: a context switch out and, when woken, back in).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void NoteSleep(WaitSite site, long nanoseconds)
    {
        if (Enabled)
        {
            Interlocked.Increment(ref WaitSlept[(int)site]);
            Interlocked.Add(ref SleptNanoseconds[(int)site], nanoseconds);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void NoteCall(uint opcode, long nanoseconds)
    {
        if (Enabled && opcode < Opcodes)
        {
            Interlocked.Increment(ref CallsMade[opcode]);
            Interlocked.Add(ref CallNanoseconds[opcode], nanoseconds);
            EnsureTimer();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void NoteServed(uint opcode, long nanoseconds)
    {
        if (Enabled && opcode < Opcodes)
        {
            Interlocked.Increment(ref CallsServed[opcode]);
            Interlocked.Add(ref ServeNanoseconds[opcode], nanoseconds);
        }
    }

    /// <summary>The low 32 bits of the monotonic clock in nanoseconds: what a submission carries across.</summary>
    public static uint ClockLow => (uint)RemoteNative.MonotonicNanoseconds();

    /// <summary>
    /// A command stream arrived at the GPU process's ring thread; <paramref name="sentClockLow"/> is the guest
    /// process's <see cref="ClockLow"/> when it wrote the record (zero: not stamped). One writer: the ring thread.
    /// </summary>
    public static void NoteSubmissionArrived(uint sentClockLow)
    {
        if (!Enabled || sentClockLow == 0)
        {
            return;
        }

        // Both processes read the same system clock; the difference of the low words is exact below 4.29 s.
        var nanoseconds = unchecked(ClockLow - sentClockLow);
        var index = Interlocked.Increment(ref _ringLatencyCount) - 1;
        RingLatency[index & (LatencySamples - 1)] = (int)Math.Min(nanoseconds, int.MaxValue);
    }

    private static void EnsureTimer()
    {
        if (Volatile.Read(ref _timer) is not null)
        {
            return;
        }

        var timer = new Timer(static _ => Report(), null, Timeout.Infinite, Timeout.Infinite);
        if (Interlocked.CompareExchange(ref _timer, timer, null) is not null)
        {
            timer.Dispose();
            return;
        }

        _windowStart = Stopwatch.GetTimestamp();
        _ = TryReadTaskEvents(out _lastEvents);
        timer.Change(5000, 5000);
    }

    /// <summary>Starts the report timer in a process that may never write a record.</summary>
    public static void Start()
    {
        if (Enabled)
        {
            EnsureTimer();
        }
    }

    private static long Delta(int slot, long total)
    {
        var delta = total - Reported[slot];
        Reported[slot] = total;
        return delta;
    }

    private static void Report()
    {
        var now = Stopwatch.GetTimestamp();
        var seconds = Math.Max((now - _windowStart) / (double)Stopwatch.Frequency, 1e-3);
        _windowStart = now;
        var c = CultureInfo.InvariantCulture;
        var line = new StringBuilder();
        line.Append(c, $"[TRANSPORT] proc={Role} window_s={seconds:F1}");
        var slot = 0;
        long writtenRecords = 0, writtenBytes = 0;
        var kinds = new StringBuilder();
        for (var kind = 0; kind < Kinds; kind++, slot += 2)
        {
            var records = Delta(slot, Interlocked.Read(ref RecordsWritten[kind]));
            var bytes = Delta(slot + 1, Interlocked.Read(ref BytesWritten[kind]));
            if (records != 0)
            {
                writtenRecords += records;
                writtenBytes += bytes;
                kinds.Append(c, $" {(GpuRemoteMessage)kind}:{records / seconds:F0}/{bytes / seconds / 1024:F0}K");
            }
        }

        line.Append(c, $" written={writtenRecords / seconds:F0}rec/s,{writtenBytes / seconds / 1024:F0}KiB/s [{kinds.ToString().Trim()}]");
        var reads = new StringBuilder();
        for (var kind = 0; kind < Kinds; kind++, slot++)
        {
            var records = Delta(slot, Interlocked.Read(ref RecordsRead[kind]));
            if (records != 0)
            {
                reads.Append(c, $" {(GpuRemoteMessage)kind}:{records / seconds:F0}");
            }
        }

        line.Append(c, $" read/s=[{reads.ToString().Trim()}]");
        line.Append(" wakes/s=[");
        for (var bell = 0; bell < Wakes.Length; bell++, slot++)
        {
            line.Append(c, $"{(bell == 0 ? "" : " ")}{(Wake)bell}:{Delta(slot, Interlocked.Read(ref Wakes[bell])) / seconds:F0}");
        }

        line.Append("] waits/s=[");
        for (var site = 0; site < WaitSites; site++, slot += 4)
        {
            var immediate = Delta(slot, Interlocked.Read(ref WaitImmediate[site]));
            var spun = Delta(slot + 1, Interlocked.Read(ref WaitSpun[site]));
            var slept = Delta(slot + 2, Interlocked.Read(ref WaitSlept[site]));
            var sleptNs = Delta(slot + 3, Interlocked.Read(ref SleptNanoseconds[site]));
            line.Append(c,
                $"{(site == 0 ? "" : " ")}{(WaitSite)site}:now={immediate / seconds:F0},spun={spun / seconds:F0},slept={slept / seconds:F0}(avg {sleptNs / 1000.0 / Math.Max(slept, 1):F0}us)");
        }

        line.Append("] calls=[");
        AppendCalls(line, c, seconds, ref slot, CallsMade, CallNanoseconds, made: true);
        line.Append("] served=[");
        AppendCalls(line, c, seconds, ref slot, CallsServed, ServeNanoseconds, made: false);
        line.Append(']');

        var latencyCount = Interlocked.Read(ref _ringLatencyCount);
        var newLatencies = (int)Math.Min(Delta(Reported.Length - 1, latencyCount), LatencySamples);
        if (newLatencies > 0)
        {
            var samples = new int[newLatencies];
            for (var i = 0; i < newLatencies; i++)
            {
                samples[i] = RingLatency[(latencyCount - 1 - i) & (LatencySamples - 1)];
            }

            Array.Sort(samples);
            line.Append(c,
                $" submit_to_ring_us=[n={newLatencies} p50={samples[newLatencies / 2] / 1000.0:F1} p90={samples[newLatencies * 9 / 10] / 1000.0:F1} p99={samples[newLatencies * 99 / 100] / 1000.0:F1} max={samples[^1] / 1000.0:F0}]");
        }

        if (TryReadTaskEvents(out var events))
        {
            var last = _lastEvents;
            _lastEvents = events;
            line.Append(c,
                $" task/s=[csw={(events.Csw - last.Csw) / seconds:F0} faults={(events.Faults - last.Faults) / seconds:F0} " +
                $"cow={(events.CowFaults - last.CowFaults) / seconds:F0} pageins={(events.Pageins - last.Pageins) / seconds:F0} " +
                $"unix_syscalls={(events.SyscallsUnix - last.SyscallsUnix) / seconds:F0} mach_syscalls={(events.SyscallsMach - last.SyscallsMach) / seconds:F0} " +
                $"mach_msgs={(events.MessagesSent - last.MessagesSent) / seconds:F0}]");
        }

        if (Extra is { } extra)
        {
            try
            {
                line.Append(' ').Append(extra());
            }
            catch (Exception exception)
            {
                line.Append(" extra_failed=").Append(exception.GetType().Name);
            }
        }

        Console.Error.WriteLine(line.ToString());
    }

    private static void AppendCalls(StringBuilder line, CultureInfo c, double seconds, ref int slot, long[] counts, long[] nanoseconds, bool made)
    {
        var first = true;
        for (var opcode = 0; opcode < Opcodes; opcode++, slot += 2)
        {
            var count = Delta(slot, Interlocked.Read(ref counts[opcode]));
            var ns = Delta(slot + 1, Interlocked.Read(ref nanoseconds[opcode]));
            if (count == 0)
            {
                continue;
            }

            // The guest process calls GpuRemoteSyncOpcode and serves GpuRemoteReverseOpcode; the GPU process the reverse.
            var forward = (Role == "A") == made;
            var name = forward ? ((GpuRemoteSyncOpcode)opcode).ToString() : ((GpuRemoteReverseOpcode)opcode).ToString();
            line.Append(c, $"{(first ? "" : " ")}{name}:{count / seconds:F0}/s,{ns / 1000.0 / count:F0}us");
            first = false;
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct TaskEvents
    {
        public int Faults;
        public int Pageins;
        public int CowFaults;
        public int MessagesSent;
        public int MessagesReceived;
        public int SyscallsMach;
        public int SyscallsUnix;
        public int Csw;
    }

    private const int TaskEventsInfo = 2;

    [DllImport("libSystem.dylib")]
    private static extern uint mach_task_self();

    [DllImport("libSystem.dylib")]
    private static extern int task_info(uint task, int flavor, TaskEvents* info, uint* count);

    private static bool TryReadTaskEvents(out TaskEvents events)
    {
        events = default;
        if (!OperatingSystem.IsMacOS())
        {
            return false;
        }

        uint count = (uint)(sizeof(TaskEvents) / sizeof(int));
        TaskEvents value;
        if (task_info(mach_task_self(), TaskEventsInfo, &value, &count) != 0)
        {
            return false;
        }

        events = value;
        return true;
    }
}
