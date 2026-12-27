// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.GpuRemote;

namespace SharpEmu.GpuSplit;

/// <summary>
/// The writing end of one ring for every thread of a process: the ring has one producer, so
/// writers take <see cref="Gate"/> (the lock the transport's own writer in this process takes
/// too: <c>GpuProcessHost.SyncRoot</c> in A, <c>GpuProcessClient.OutboundLock</c> in B).
/// </summary>
/// <remarks>
/// A full ring is waited out for up to <see cref="TimeoutNanoseconds"/>: a stall past
/// <see cref="StallNanoseconds"/> is reported (the GPU host's ring thread may legitimately wait
/// that long, for one, while the shader prewarm holds the first submission, as the guest thread
/// would wait in one process), and a record is dropped only when the whole timeout passes or the
/// reader has exited (whose death is reported elsewhere). <see cref="Written"/> counts the
/// records written, which A's calls that must come after its earlier records carry as their
/// barrier.
/// </remarks>
internal sealed class SplitWriter
{
    public const long StallNanoseconds = 30_000_000_000;
    public const long TimeoutNanoseconds = 600_000_000_000;

    private readonly RingWriter _ring;
    private readonly GpuRemoteChannel _channel;
    private ulong _written;
    private int _stallReported;
    private bool _closed;

    public SplitWriter(GpuRemoteChannel channel, RingWriter ring, object gate)
    {
        _channel = channel;
        _ring = ring;
        Gate = gate;
    }

    public object Gate { get; }

    /// <summary>Records written so far.</summary>
    public ulong Written => Volatile.Read(ref _written);

    /// <summary>The largest payload one record carries.</summary>
    public int MaxPayloadLength => _ring.MaxPayloadLength;

    public bool Write(GpuRemoteMessage type, ReadOnlySpan<byte> payload)
    {
        lock (Gate)
        {
            return WriteLocked(type, payload);
        }
    }

    public bool Write<T>(GpuRemoteMessage type, in T value)
        where T : unmanaged =>
        Write(type, MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in value)));

    /// <summary>A record of <paramref name="header"/> followed by <paramref name="tail"/>.</summary>
    public bool Write<T>(GpuRemoteMessage type, in T header, ReadOnlySpan<byte> tail)
        where T : unmanaged
    {
        var length = Unsafe.SizeOf<T>() + tail.Length;
        var buffer = ArrayPool<byte>.Shared.Rent(length);
        try
        {
            MemoryMarshal.Write(buffer, in header);
            tail.CopyTo(buffer.AsSpan(Unsafe.SizeOf<T>()));
            return Write(type, buffer.AsSpan(0, length));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    /// <summary>
    /// No more writes: once a write in progress is done, every later one fails. Called before the
    /// region is unmapped.
    /// </summary>
    public void Close()
    {
        lock (Gate)
        {
            _closed = true;
        }
    }

    /// <summary>Writes with <see cref="Gate"/> already held (a caller that numbers its records under it).</summary>
    public bool WriteLocked(GpuRemoteMessage type, ReadOnlySpan<byte> payload)
    {
        if (_closed)
        {
            return false;
        }

        var traced = SharpEmu.HLE.Diagnostics.FrameTrace.Begin();
        if (_ring.Write((uint)type, payload, StallNanoseconds) ||
            (_channel.IsPeerAlive && ReportStall(type) && _ring.Write((uint)type, payload, TimeoutNanoseconds - StallNanoseconds)))
        {
            _written++;
            SharpEmu.HLE.Diagnostics.FrameTrace.Span(SharpEmu.HLE.Diagnostics.FrameTraceKind.Send, traced, _written, sub: (byte)type);
            return true;
        }

        if (_channel.IsPeerAlive)
        {
            Console.Error.WriteLine(
                $"[GPU-SPLIT][ERROR] The other process has not read its ring for {TimeoutNanoseconds / 1_000_000_000} s; " +
                $"a {type} record was dropped.");
        }

        return false;
    }

    /// <summary>
    /// Reserves a record of <paramref name="length"/> payload bytes to fill in place, with <see cref="Gate"/> already
    /// held; <see cref="EndWriteLocked"/> publishes it. Waits for room as <see cref="WriteLocked"/> does.
    /// </summary>
    public bool BeginWriteLocked(GpuRemoteMessage type, int length, out Span<byte> payload)
    {
        payload = default;
        if (_closed)
        {
            return false;
        }

        if (_ring.BeginWrite((uint)type, length, StallNanoseconds, out payload) ||
            (_channel.IsPeerAlive && ReportStall(type) &&
             _ring.BeginWrite((uint)type, length, TimeoutNanoseconds - StallNanoseconds, out payload)))
        {
            return true;
        }

        if (_channel.IsPeerAlive)
        {
            Console.Error.WriteLine(
                $"[GPU-SPLIT][ERROR] The other process has not read its ring for {TimeoutNanoseconds / 1_000_000_000} s; " +
                $"a {type} record was dropped.");
        }

        return false;
    }

    /// <summary>Publishes the record <see cref="BeginWriteLocked"/> reserved.</summary>
    public void EndWriteLocked()
    {
        // Before the other process can see the record. Its type is the receiver's to tell: it was named at the reservation.
        var traced = SharpEmu.HLE.Diagnostics.FrameTrace.Begin();
        _ring.EndWrite();
        _written++;
        SharpEmu.HLE.Diagnostics.FrameTrace.Span(SharpEmu.HLE.Diagnostics.FrameTraceKind.Send, traced, _written);
    }

    private bool ReportStall(GpuRemoteMessage type)
    {
        if (Interlocked.Exchange(ref _stallReported, 1) == 0)
        {
            Console.Error.WriteLine(
                $"[GPU-SPLIT][WARN] The other process has not read its ring for {StallNanoseconds / 1_000_000_000} s; " +
                $"a {type} record waits for room.");
        }

        return true;
    }
}
