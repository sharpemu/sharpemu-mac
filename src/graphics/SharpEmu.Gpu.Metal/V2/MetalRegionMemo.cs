// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The ring ranges one submission already filled, found again by content: an argument buffer or
/// an uploaded table that comes out byte for byte the same as one an earlier draw of the same
/// command buffer wrote is the same range, so the draw binds it instead of reserving, clearing
/// and filling a new one.
/// <para>
/// A range is only reused by the submission that wrote it. The ring a range lives in belongs to
/// that submission until it completes (<see cref="MetalGuestMemory.Allocate"/> stamps it), and a
/// later submission may find the ring recycled and its bytes overwritten, so a range an earlier
/// serial wrote is never handed out again. Within one submission nothing rewrites a range: the
/// bytes the GPU reads when the command buffer runs are the bytes the draw recorded.
/// </para>
/// <para>One thread uses an instance: the one recording draws.</para>
/// </summary>
internal sealed class MetalRegionMemo
{
    private struct Slot
    {
        public ulong Serial;
        public MetalGuestRange Range;
        // The bytes where they were written, in the range itself: a third copy of every block that no later draw repeats (most
        // of a dispatch's) was all a copy beside it gave. Read only while the submission that wrote them records.
        public unsafe byte* Bytes;
        public int Length;
    }

    private readonly Slot[] _slots;
    private int _next;

    public MetalRegionMemo(int slots)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(slots, 1);
        _slots = new Slot[slots];
    }

    /// <summary>Ranges handed back instead of a new one.</summary>
    public long Hits { get; private set; }

    /// <summary>Lookups that found nothing for the submission.</summary>
    public long Misses { get; private set; }

    /// <summary>The range this submission already holds these bytes in, if it does.</summary>
    public unsafe bool TryFind(ReadOnlySpan<byte> bytes, ulong serial, out MetalGuestRange range)
    {
        var slots = _slots;
        for (var index = 0; index < slots.Length; index++)
        {
            ref var slot = ref slots[index];
            if (slot.Bytes != null && slot.Serial == serial && slot.Length == bytes.Length &&
                new ReadOnlySpan<byte>(slot.Bytes, slot.Length).SequenceEqual(bytes))
            {
                range = slot.Range;
                Hits++;
                return true;
            }
        }

        range = default;
        Misses++;
        return false;
    }

    /// <summary>
    /// Remembers a range this submission just filled. <paramref name="written"/> is the range's own memory, the bytes to find it
    /// by: it neither moves nor changes until the submission completes, and is not looked at by any later one.
    /// </summary>
    public unsafe void Add(ReadOnlySpan<byte> written, ulong serial, in MetalGuestRange range)
    {
        ref var slot = ref _slots[_next];
        _next = _next + 1 == _slots.Length ? 0 : _next + 1;
        slot.Bytes = (byte*)System.Runtime.CompilerServices.Unsafe.AsPointer(
            ref System.Runtime.InteropServices.MemoryMarshal.GetReference(written));
        slot.Length = written.Length;
        slot.Serial = serial;
        slot.Range = range;
    }

    /// <summary>Forgets everything (a new device or a disposed ring pool).</summary>
    public unsafe void Clear()
    {
        for (var index = 0; index < _slots.Length; index++)
        {
            _slots[index].Bytes = null;
            _slots[index].Length = 0;
        }
    }
}
