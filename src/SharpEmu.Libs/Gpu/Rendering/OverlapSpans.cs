// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using SharpEmu.HLE.GpuMemory;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// The bytes a group of dispatches used in one way (DispatchChain), each span kept once per program and tag: dispatches of
/// one pass bind the same tables again and again, and a group can hold hundreds of them.
/// </summary>
internal sealed class OverlapSpans
{
    private ulong[] _starts = new ulong[32];
    private ulong[] _ends = new ulong[32];
    private (ulong Program, ulong Tag, int Bucket)[] _owners = new (ulong, ulong, int)[32];
    // Open addressing: an entry's index + 1, 0 where empty. At most half full.
    private int[] _buckets = new int[64];
    private int _count;
    // Every span lies in [_low, _high).
    private ulong _low = ulong.MaxValue;
    private ulong _high;

    public int Count => _count;

    public GuestSpan this[int index] => new(_starts[index], _ends[index] - _starts[index]);

    public ulong ProgramAt(int index) => _owners[index].Program;

    public ulong TagAt(int index) => _owners[index].Tag;

    /// <summary>Whether a span with the tag was added; the newest are looked at first.</summary>
    public bool HoldsTag(ulong tag)
    {
        for (var index = _count - 1; index >= 0; index--)
        {
            if (_owners[index].Tag == tag)
            {
                return true;
            }
        }

        return false;
    }

    public void Clear()
    {
        for (var index = 0; index < _count; index++)
        {
            _buckets[_owners[index].Bucket] = 0;
        }

        _count = 0;
        _low = ulong.MaxValue;
        _high = 0;
    }

    public void Add(List<GuestSpan> spans, ulong program, ulong tag = 0)
    {
        foreach (var span in spans)
        {
            Add(span, program, tag);
        }
    }

    public void Add(GuestSpan span, ulong program, ulong tag = 0)
    {
        if (span.Size == 0)
        {
            return;
        }

        var (start, end) = (span.Address, span.End);
        var bucket = FindBucket(start, end, program, tag);
        if (_buckets[bucket] != 0)
        {
            return;
        }

        if (_count == _starts.Length)
        {
            Grow();
            bucket = FindBucket(start, end, program, tag);
        }

        _starts[_count] = start;
        _ends[_count] = end;
        _owners[_count] = (program, tag, bucket);
        _buckets[bucket] = ++_count;
        _low = Math.Min(_low, start);
        _high = Math.Max(_high, end);
    }

    /// <summary>Whether a span of the set shares bytes with <paramref name="span"/>.</summary>
    public bool Meets(GuestSpan span) => Find(span, 0) >= 0;

    public bool Meets(List<GuestSpan> spans)
    {
        if (_count == 0)
        {
            return false;
        }

        foreach (var span in spans)
        {
            if (Find(span, 0) >= 0)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>Whether a span with another tag shares bytes with one of <paramref name="spans"/>; 0 is always another one.</summary>
    public bool MeetsOtherTag(List<GuestSpan> spans, ulong tag)
    {
        if (_count == 0)
        {
            return false;
        }

        foreach (var span in spans)
        {
            for (var index = Find(span, 0); index >= 0; index = Find(span, index + 1))
            {
                if (tag == 0 || _owners[index].Tag != tag)
                {
                    return true;
                }
            }
        }

        return false;
    }

    /// <summary>The same, and whether one that <paramref name="program"/> added itself does.</summary>
    public bool MeetsOtherTagOrOwnProgram(List<GuestSpan> spans, ulong tag, ulong program)
    {
        if (_count == 0)
        {
            return false;
        }

        foreach (var span in spans)
        {
            for (var index = Find(span, 0); index >= 0; index = Find(span, index + 1))
            {
                if (tag == 0 || _owners[index].Tag != tag || _owners[index].Program == program)
                {
                    return true;
                }
            }
        }

        return false;
    }

    /// <summary>Whether a span another program added shares bytes with one of <paramref name="spans"/>. A program without a
    /// hash is another one.</summary>
    public bool MeetsOtherProgram(List<GuestSpan> spans, ulong program)
    {
        if (_count == 0)
        {
            return false;
        }

        foreach (var span in spans)
        {
            for (var index = Find(span, 0); index >= 0; index = Find(span, index + 1))
            {
                if (program == 0 || _owners[index].Program != program)
                {
                    return true;
                }
            }
        }

        return false;
    }

    /// <summary>The first span from index <paramref name="from"/> on that shares bytes with <paramref name="span"/>, or -1.</summary>
    public int Find(GuestSpan span, int from)
    {
        var (start, end) = (span.Address, span.End);
        if (start >= _high || end <= _low)
        {
            return -1;
        }

        var index = from;
        if (Vector128.IsHardwareAccelerated)
        {
            ref var starts = ref MemoryMarshal.GetArrayDataReference(_starts);
            ref var ends = ref MemoryMarshal.GetArrayDataReference(_ends);
            var (low, high) = (Vector128.Create(start), Vector128.Create(end));
            for (; index + Vector128<ulong>.Count <= _count; index += Vector128<ulong>.Count)
            {
                var meets = Vector128.LessThan(Vector128.LoadUnsafe(ref starts, (nuint)index), high) &
                    Vector128.GreaterThan(Vector128.LoadUnsafe(ref ends, (nuint)index), low);
                if (meets != Vector128<ulong>.Zero)
                {
                    break;
                }
            }
        }

        for (; index < _count; index++)
        {
            if (_starts[index] < end && start < _ends[index])
            {
                return index;
            }
        }

        return -1;
    }

    private int FindBucket(ulong start, ulong end, ulong program, ulong tag)
    {
        var hash = (start * 0x9E37_79B9_7F4A_7C15) ^ (end * 0xC2B2_AE3D_27D4_EB4F) ^ (program * 0x1656_67B1_9E37_79F9) ^ tag;
        var mask = _buckets.Length - 1;
        for (var bucket = (int)(hash >> 40) & mask; ; bucket = (bucket + 1) & mask)
        {
            var index = _buckets[bucket] - 1;
            if (index < 0 || (_starts[index] == start && _ends[index] == end && _owners[index].Program == program && _owners[index].Tag == tag))
            {
                return bucket;
            }
        }
    }

    private void Grow()
    {
        Array.Resize(ref _starts, _count * 2);
        Array.Resize(ref _ends, _count * 2);
        Array.Resize(ref _owners, _count * 2);
        _buckets = new int[_count * 4];
        for (var index = 0; index < _count; index++)
        {
            var bucket = FindBucket(_starts[index], _ends[index], _owners[index].Program, _owners[index].Tag);
            _owners[index].Bucket = bucket;
            _buckets[bucket] = index + 1;
        }
    }
}
