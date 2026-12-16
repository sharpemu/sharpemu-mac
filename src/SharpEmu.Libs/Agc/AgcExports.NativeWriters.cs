// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Libs.Agc;

// The native packet stubs (DirectExecutionBackend.AgcStubs.cs) append in guest context: they take no
// stripe lock and never reach the writer table, so a buffer written only through them has no writer,
// or a stale one, and a diagnostic marker from another guest thread would reserve space inside the
// stub's packet (the race the writer table exists for). Each stub that advances a cursor therefore
// records, after its stores, the buffer and the calling thread's identity (its guest TLS base, read
// from the host TLS slot the backend binds per guest thread) in a slot of this table. A marker refuses
// a buffer whose slot names another thread; an ordinary export clears the slot as it takes the buffer
// over. The record is best effort in the same way as the writer table: the first stub append races a
// marker that is already past its check, as an inline store does.
public static partial class AgcExports
{
    // SHARPEMU_AGC_STUB_WRITER=0: the stubs record nothing and markers ignore the table (the behaviour before).
    public static readonly bool NativeWriterRecordEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_AGC_STUB_WRITER") != "0";

    /// <summary>Slots in the table; the index is the top bits of the buffer address times <see cref="NativeWriterHashMultiplier"/>.</summary>
    public const int NativeWriterSlots = 256;

    public const ulong NativeWriterHashMultiplier = 0x9E3779B97F4A7C15UL;

    public const int NativeWriterHashShift = 56;

    /// <summary>A slot per cache line, so stubs on different threads do not share one: the buffer at +0, the writer at +8.</summary>
    public const int NativeWriterSlotShift = 6;

    private static readonly object _nativeWriterInit = new();
    private static nint _nativeWriterTable;
    private static Func<ulong>? _nativeWriterIdentity;
    private static long _nativeWriterMarkersRefused;

    /// <summary>Markers refused because another thread's native stub wrote the buffer last.</summary>
    public static long NativeWriterMarkersRefused => Interlocked.Read(ref _nativeWriterMarkersRefused);

    /// <summary>The table the stubs write; allocated once and never freed (emitted code holds its address).</summary>
    public static nint NativeWriterTable
    {
        get
        {
            var table = Volatile.Read(ref _nativeWriterTable);
            if (table != 0)
            {
                return table;
            }

            lock (_nativeWriterInit)
            {
                if (_nativeWriterTable == 0)
                {
                    unsafe
                    {
                        var bytes = (nuint)NativeWriterSlots << NativeWriterSlotShift;
                        var memory = NativeMemory.AlignedAlloc(bytes, 64);
                        NativeMemory.Clear(memory, bytes);
                        Volatile.Write(ref _nativeWriterTable, (nint)memory);
                    }
                }

                return _nativeWriterTable;
            }
        }
    }

    /// <summary>
    /// Arms the HLE side: <paramref name="identity"/> answers, on the calling host thread, the value the
    /// stubs record (null disarms). Set by the backend that emits recording stubs.
    /// </summary>
    public static void SetNativeWriterIdentity(Func<ulong>? identity) => Volatile.Write(ref _nativeWriterIdentity, identity);

    public static int NativeWriterSlotIndex(ulong commandBufferAddress) =>
        (int)((commandBufferAddress * NativeWriterHashMultiplier) >> NativeWriterHashShift);

    private static nint NativeWriterSlot(nint table, ulong commandBufferAddress) =>
        table + (NativeWriterSlotIndex(commandBufferAddress) << NativeWriterSlotShift);

    /// <summary>What a recording stub does after its stores (the emitted code is this, in x86-64).</summary>
    internal static void NoteNativeWriter(ulong commandBufferAddress, ulong writer)
    {
        var slot = NativeWriterSlot(NativeWriterTable, commandBufferAddress);
        Marshal.WriteInt64(slot, (long)commandBufferAddress);
        Marshal.WriteInt64(slot, 8, (long)writer);
    }

    // A marker on a buffer another thread's stub wrote last (a writer of 0 is no evidence) is refused.
    private static bool IsNativelyWrittenByAnotherThread(ulong commandBufferAddress)
    {
        var identity = Volatile.Read(ref _nativeWriterIdentity);
        var table = Volatile.Read(ref _nativeWriterTable);
        if (identity is null || table == 0 || !NativeWriterRecordEnabled)
        {
            return false;
        }

        var slot = NativeWriterSlot(table, commandBufferAddress);
        if ((ulong)Marshal.ReadInt64(slot) != commandBufferAddress)
        {
            return false;
        }

        var writer = (ulong)Marshal.ReadInt64(slot, 8);
        var current = identity();
        if (writer == 0 || writer == current)
        {
            return false;
        }

        var refused = Interlocked.Increment(ref _nativeWriterMarkersRefused);
        if (refused <= 4)
        {
            Console.Error.WriteLine(
                $"[AGC][WARN] Marker on command buffer 0x{commandBufferAddress:X16} skipped: a native packet stub on another guest thread " +
                $"(TLS 0x{writer:X16}, this one 0x{current:X16}) wrote it last (refused={refused}; SHARPEMU_AGC_STUB_WRITER=0 turns this off).");
        }

        return true;
    }

    // An ordinary export takes the buffer over from a stub writer, as it does from an export writer.
    private static void ForgetNativeWriter(ulong commandBufferAddress)
    {
        var table = Volatile.Read(ref _nativeWriterTable);
        if (table == 0)
        {
            return;
        }

        var slot = NativeWriterSlot(table, commandBufferAddress);
        if ((ulong)Marshal.ReadInt64(slot) == commandBufferAddress)
        {
            Marshal.WriteInt64(slot, 0);
        }
    }
}
