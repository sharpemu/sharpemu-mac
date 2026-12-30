// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.GpuMemory;

/// <summary>
/// What the frame recorder (docs/macos/frame-replay.md) hears from the code that records GPU work: every guest range the
/// GPU or its command processor writes, and the value where the command stream knows it. The recorder tells a guest CPU
/// store from a GPU store by it. Null while nothing records: a site then costs one load.
/// </summary>
public static class FrameRecordHooks
{
    public delegate void GpuWriteNote(ulong address, ulong size, OverlapWrite origin);

    /// <summary>A write whose bytes the command stream has: a label, WRITE_DATA, a small copy made by the CPU.</summary>
    public delegate void GpuValueNote(ulong address, ReadOnlySpan<byte> value);

    private static GpuWriteNote? _gpuWrite;
    private static GpuValueNote? _gpuValue;

    public static GpuWriteNote? GpuWrite => Volatile.Read(ref _gpuWrite);

    public static GpuValueNote? GpuValue => Volatile.Read(ref _gpuValue);

    /// <summary>
    /// A command stream comes to a packet that keeps it from what the guest still stores (a REWIND, a memory wait), and it is open:
    /// whether the stream may go on. False: it is suspended, and looks and asks again when it is woken. Only the frame replay attaches one.
    /// </summary>
    public delegate bool GpuGate(int queue, ulong packet);

    private static GpuGate? _gate;

    public static GpuGate? Gate => Volatile.Read(ref _gate);

    /// <summary>A command buffer the GPU has finished: its number and the GPU's own times of its start and end, in seconds.</summary>
    public delegate void GpuDoneNote(ulong work, double start, double end);

    private static GpuDoneNote? _gpuDone;

    public static GpuDoneNote? GpuDone => Volatile.Read(ref _gpuDone);

    public static void AttachReplay(GpuGate? gate, GpuDoneNote? done)
    {
        Volatile.Write(ref _gate, gate);
        Volatile.Write(ref _gpuDone, done);
    }

    private static Action? _interrupt;

    /// <summary>An interrupt of the GPU has reached the guest's event queues.</summary>
    public static Action? Interrupt
    {
        get => Volatile.Read(ref _interrupt);
        set => Volatile.Write(ref _interrupt, value);
    }

    private static Action? _interruptComing;

    /// <summary>An interrupt of the GPU is about to reach the guest's event queues: what the guest does next may follow from it.</summary>
    public static Action? InterruptComing => Volatile.Read(ref _interruptComing);

    /// <summary>What the recorder hears of the guest's memory. One object, so that a site reads one field while nothing records.</summary>
    /// <param name="StoreFault">A guest store met a page watch: true when the recorder watched it (others may, too).</param>
    /// <param name="HostStored">The emulator stored for the guest, through a view no watch covers.</param>
    /// <param name="Mapped">The memory manager knows a new mapping.</param>
    /// <param name="Protected">The guest changed what it may do with a mapping.</param>
    /// <param name="Unmapping">The memory manager is about to forget a mapping.</param>
    /// <param name="Stack">A thread runs on this range (start, end) from now on: no watch may be there.</param>
    public sealed record GuestNotes(
        Func<ulong, bool> StoreFault, Action<ulong, ulong> HostStored, Action<ulong, ulong, GuestPageProtection> Mapped,
        Action<ulong, ulong, GuestPageProtection> Protected, Action<ulong, ulong> Unmapping, Action<ulong, ulong> Stack);

    private static GuestNotes? _guest;

    public static GuestNotes? Guest => Volatile.Read(ref _guest);

    public static void AttachGuest(GuestNotes? notes, Action? interruptComing)
    {
        Volatile.Write(ref _interruptComing, interruptComing);
        Volatile.Write(ref _guest, notes);
    }

    public static void Attach(GpuWriteNote? write, GpuValueNote? value)
    {
        Volatile.Write(ref _gpuWrite, write);
        Volatile.Write(ref _gpuValue, value);
    }
}
