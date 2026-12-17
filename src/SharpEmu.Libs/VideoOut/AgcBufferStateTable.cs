// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;

namespace SharpEmu.Libs.VideoOut;

/// <summary>
/// The answer to every AGC display-buffer wait, published where another process reads it in place: the two-process
/// split's GPU process runs the command stream whose wait packets ask <c>VideoOutExports.IsAgcBufferSafe</c>, while the
/// flip requests live in the guest process. The wait is polled, so it reads this table instead of asking per poll.
/// </summary>
/// <remarks>
/// <para>A buffer is held while a pending flip still needs it: a recorded end-of-pipe flip the stream released at or
/// before the wait's release order, or any other flip (and any GPU flip whose id was taken but not yet reserved) older
/// than the wait's next request id. Per buffer the table keeps the smallest release order of the first kind and the
/// smallest request id of the second (zero for none), which answers the wait for any pair of thresholds exactly as the
/// flip requests would. It also keeps the last release order the stream took (<c>CurrentEopOrder</c>).</para>
///
/// <para>One writer (the guest process, under the video-out state lock) with a sequence word around each write, odd
/// while it writes; a reader retries a read that saw it change. A port is one slot (its handle, then the two values
/// per buffer); a zeroed table holds nothing, so every buffer is safe, which is also the answer for a port that does
/// not exist.</para>
/// </remarks>
public sealed unsafe class AgcBufferStateTable
{
    public const int MaxPorts = 4;
    public const int BuffersPerPort = 16;
    private const int SequenceWord = 0;
    private const int EopOrderWord = 1;
    private const int PortsWord = 2;
    private const int PortWords = 1 + 2 * BuffersPerPort;
    // A reader spins this many times for a write in progress, then sleeps 1 ms per retry: the writer is the guest
    // process's managed code (under Rosetta), which the scheduler or a GC may stop mid-write for many milliseconds.
    private const int SpinsBeforeSleeping = 1_000;
    // A write still in progress after this long means the writer stopped inside it (its process is gone or wedged).
    private const long DefaultGiveUpMilliseconds = 60_000;

    /// <summary>The bytes the table needs.</summary>
    public const int Bytes = (PortsWord + MaxPorts * PortWords) * sizeof(long);

    private readonly long* _words;
    private readonly long _giveUpTicks;

    /// <summary>A table over <see cref="Bytes"/> bytes at <paramref name="memory"/>, 8-byte aligned, shared or not.</summary>
    public AgcBufferStateTable(void* memory) : this(memory, DefaultGiveUpMilliseconds)
    {
    }

    internal AgcBufferStateTable(void* memory, long giveUpMilliseconds)
    {
        _giveUpTicks = giveUpMilliseconds * Stopwatch.Frequency / 1000;
        if (memory == null || ((nint)memory & 7) != 0)
        {
            throw new ArgumentException("The AGC buffer state needs 8-byte aligned memory.", nameof(memory));
        }

        _words = (long*)memory;
    }

    /// <summary>Writer: zeroes the whole table (no port, no release yet).</summary>
    public void Clear()
    {
        var sequence = BeginWrite();
        for (var word = EopOrderWord; word < PortsWord + MaxPorts * PortWords; word++)
        {
            Volatile.Write(ref _words[word], 0);
        }

        EndWrite(sequence);
    }

    /// <summary>Writer: the last release order the stream took.</summary>
    public void PublishEopOrder(ulong order)
    {
        var sequence = BeginWrite();
        Volatile.Write(ref _words[EopOrderWord], (long)order);
        EndWrite(sequence);
    }

    /// <summary>
    /// Writer: the hold of one buffer: the smallest release order of a pending recorded flip the stream released, and
    /// the smallest id of a pending unrecorded or unreserved flip (zero for none).
    /// </summary>
    public void PublishBuffer(int handle, int index, ulong minimumReleaseOrder, ulong minimumRequestId)
    {
        if (handle <= 0 || (uint)index >= BuffersPerPort)
        {
            throw new ArgumentOutOfRangeException(nameof(index), $"No AGC buffer state for handle {handle} index {index}.");
        }

        var slot = FindSlot(handle);
        if (slot < 0)
        {
            if (minimumReleaseOrder == 0 && minimumRequestId == 0)
            {
                return;
            }

            slot = FindSlot(0);
            if (slot < 0)
            {
                throw new InvalidOperationException(
                    $"The AGC buffer state has no slot left for video-out handle {handle} ({MaxPorts} ports).");
            }
        }

        var port = PortsWord + slot * PortWords;
        var sequence = BeginWrite();
        Volatile.Write(ref _words[port], handle);
        Volatile.Write(ref _words[port + 1 + index], (long)minimumReleaseOrder);
        Volatile.Write(ref _words[port + 1 + BuffersPerPort + index], (long)minimumRequestId);
        EndWrite(sequence);
    }

    /// <summary>Writer: the port is closed; its slot holds nothing.</summary>
    public void ClosePort(int handle)
    {
        var slot = FindSlot(handle);
        if (handle <= 0 || slot < 0)
        {
            return;
        }

        var port = PortsWord + slot * PortWords;
        var sequence = BeginWrite();
        for (var word = port + PortWords - 1; word >= port; word--)
        {
            Volatile.Write(ref _words[word], 0);
        }

        EndWrite(sequence);
    }

    /// <summary>Reader: the last release order the stream took.</summary>
    public ulong CurrentEopOrder
    {
        get
        {
            var spinner = new SpinWait();
            var started = 0L;
            while (true)
            {
                var before = Volatile.Read(ref _words[SequenceWord]);
                var order = (ulong)Volatile.Read(ref _words[EopOrderWord]);
                if (ReadIsStable(before, ref spinner, ref started))
                {
                    return order;
                }
            }
        }
    }

    /// <summary>Reader: what <c>VideoOutExports.IsAgcBufferSafe</c> answers in the writer's process.</summary>
    public bool IsBufferSafe(int handle, int index, ulong before, ulong order)
    {
        if (handle <= 0 || (uint)index >= BuffersPerPort)
        {
            return true;
        }

        var spinner = new SpinWait();
        var started = 0L;
        while (true)
        {
            var sequence = Volatile.Read(ref _words[SequenceWord]);
            var held = false;
            for (var slot = 0; slot < MaxPorts; slot++)
            {
                var port = PortsWord + slot * PortWords;
                if (Volatile.Read(ref _words[port]) != handle)
                {
                    continue;
                }

                var release = (ulong)Volatile.Read(ref _words[port + 1 + index]);
                var request = (ulong)Volatile.Read(ref _words[port + 1 + BuffersPerPort + index]);
                held = (release != 0 && release <= order) || (request != 0 && request < before);
                break;
            }

            if (ReadIsStable(sequence, ref spinner, ref started))
            {
                return !held;
            }
        }
    }

    // One writer: the slot lookup needs no sequence.
    private int FindSlot(int handle)
    {
        for (var slot = 0; slot < MaxPorts; slot++)
        {
            if (Volatile.Read(ref _words[PortsWord + slot * PortWords]) == handle)
            {
                return slot;
            }
        }

        return -1;
    }

    private long BeginWrite()
    {
        var sequence = Volatile.Read(ref _words[SequenceWord]);
        Volatile.Write(ref _words[SequenceWord], sequence + 1);
        Interlocked.MemoryBarrier();
        return sequence;
    }

    private void EndWrite(long sequence) => Volatile.Write(ref _words[SequenceWord], sequence + 2);

    // True when the values read after `before` came from one write; otherwise waits a little (the caller reads again).
    private bool ReadIsStable(long before, ref SpinWait spinner, ref long started)
    {
        Interlocked.MemoryBarrier();
        if ((before & 1) == 0 && Volatile.Read(ref _words[SequenceWord]) == before)
        {
            return true;
        }

        var now = Stopwatch.GetTimestamp();
        if (started == 0)
        {
            started = now;
        }
        else if (now - started > _giveUpTicks)
        {
            // The writer stopped inside a write: its process died or is wedged (the guest is stopped for a lost
            // peer elsewhere). Refused loudly rather than answered from half-written holds.
            throw new InvalidOperationException(
                $"The AGC buffer state stayed mid-write for {(now - started) * 1000 / Stopwatch.Frequency} ms: its writer stopped inside a write.");
        }

        if (spinner.Count < SpinsBeforeSleeping)
        {
            spinner.SpinOnce(sleep1Threshold: -1);
        }
        else
        {
            Thread.Sleep(1);
        }

        return false;
    }
}
