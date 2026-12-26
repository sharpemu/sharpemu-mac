// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using SharpEmu.HLE.GpuMemory;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// The textures shaders can reach through the bindless heap, by the guest bytes they lie over, for the check that orders
/// dispatches (DispatchChain.KeepsOverlap): a heap read is read-only, so it can only conflict with a write of such bytes.
/// Answers for a dispatch once its bindings are prepared: preparing them makes the heap's textures current.
/// </summary>
public interface IHeapTextures
{
    /// <summary>How many textures the heap has let go of. An answer for the dispatches since an earlier value counts the ones
    /// let go of since then as well: a dispatch before the change may still read them.</summary>
    long Removals { get; }

    /// <summary>Whether a texture of the arrays (a bit per BindlessHeap image slot) lies over an image a dispatch writes.</summary>
    bool Meets(uint arrays, GuestSpan written, long since);

    /// <summary>Whether <see cref="MeetsInPlace"/> can say yes at all.</summary>
    bool HoldsInPlace(long since);

    /// <summary>Whether a texture of the arrays that reads the guest bytes themselves lies over a buffer a dispatch writes. Every
    /// other texture has storage of its own, and takes such bytes in a copy that is ordered when it is recorded.</summary>
    bool MeetsInPlace(uint arrays, GuestSpan written, long since);
}

/// <summary>The bytes of a heap's textures, kept by the host as its records resolve. One thread (the GPU worker).</summary>
public sealed class HeapTextureSpans : IHeapTextures
{
    // Past this many since a group began, the answer is yes: a scene change replaces thousands at once.
    internal const int KeptRemovals = 256;
    private const int KeptAnswers = 64;

    private readonly record struct Removal(ulong Start, ulong End, uint Arrays, bool InPlace);

    // The arrays with a texture over a span asked about; Arrays is right while Known is set.
    private struct Answer
    {
        public ulong Start;
        public ulong End;
        public uint Arrays;
        public bool Known;
    }

    // By handle - 1. An entry given back has an empty range.
    private ulong[] _starts = new ulong[256];
    private ulong[] _ends = new ulong[256];
    private uint[] _arrays = new uint[256];
    private int _used;
    private readonly Stack<int> _free = new();
    private readonly HashSet<int> _inPlace = [];
    private readonly Removal[] _removed = new Removal[KeptRemovals];
    private long _lastInPlaceRemoval = -1;
    private readonly Answer[] _answers = new Answer[KeptAnswers];

    public long Removals { get; private set; }

    /// <summary>The spans looked for among all textures since the last call (report count).</summary>
    public long TakeScans() => Interlocked.Exchange(ref _scans, 0);

    private long _scans;

    internal int Count => _used - _free.Count;

    /// <summary>Notes what the holder of <paramref name="handle"/> (0: nothing yet) stands for from now on: a texture of the image
    /// array <paramref name="slot"/> over the span. An empty span is none.</summary>
    public void Set(ref int handle, int slot, GuestSpan span, bool inPlace)
    {
        var arrays = 1u << slot;
        var index = handle - 1;
        if (index >= 0 && _starts[index] == span.Address && _ends[index] == span.End && _arrays[index] == arrays &&
            _inPlace.Contains(index) == inPlace)
        {
            return;
        }

        Remove(ref handle);
        if (span.Size == 0)
        {
            return;
        }

        if (!_free.TryPop(out index))
        {
            index = _used++;
            if (index == _starts.Length)
            {
                Array.Resize(ref _starts, index * 2);
                Array.Resize(ref _ends, index * 2);
                Array.Resize(ref _arrays, index * 2);
            }
        }

        (_starts[index], _ends[index], _arrays[index]) = (span.Address, span.End, arrays);
        if (inPlace)
        {
            _inPlace.Add(index);
        }

        handle = index + 1;
        ForgetAnswers(span.Address, span.End);
    }

    /// <summary>The holder's texture is no longer reached through the heap. <paramref name="covered"/>: another holder's span has
    /// all of its bytes, so nothing left the heap.</summary>
    public void Remove(ref int handle, bool covered = false)
    {
        if (handle == 0)
        {
            return;
        }

        var index = handle - 1;
        handle = 0;
        var (start, end) = (_starts[index], _ends[index]);
        var inPlace = _inPlace.Remove(index);
        if (inPlace)
        {
            _lastInPlaceRemoval = Removals;
        }

        if (!covered)
        {
            _removed[Removals++ % KeptRemovals] = new Removal(start, end, _arrays[index], inPlace);
        }

        (_starts[index], _ends[index]) = (0, 0);
        _free.Push(index);
        ForgetAnswers(start, end);
    }

    public bool Meets(uint arrays, GuestSpan written, long since) =>
        (ArraysOver(written.Address, written.End) & arrays) != 0 || MeetsRemoved(arrays, written, since, inPlaceOnly: false);

    public bool HoldsInPlace(long since) => _inPlace.Count != 0 || _lastInPlaceRemoval >= since;

    public bool MeetsInPlace(uint arrays, GuestSpan written, long since)
    {
        foreach (var index in _inPlace)
        {
            if (_starts[index] < written.End && written.Address < _ends[index] && (_arrays[index] & arrays) != 0)
            {
                return true;
            }
        }

        return _lastInPlaceRemoval >= since && MeetsRemoved(arrays, written, since, inPlaceOnly: true);
    }

    private bool MeetsRemoved(uint arrays, GuestSpan written, long since, bool inPlaceOnly)
    {
        if (Removals - since > KeptRemovals)
        {
            return true;
        }

        for (var number = since; number < Removals; number++)
        {
            ref readonly var removal = ref _removed[number % KeptRemovals];
            if (removal.Start < written.End && written.Address < removal.End && (removal.Arrays & arrays) != 0 &&
                (removal.InPlace || !inPlaceOnly))
            {
                return true;
            }
        }

        return false;
    }

    // The few images the dispatches of a pass write are asked about again and again, and few textures come or go between two
    // dispatches: an answer holds until one over its own bytes does.
    private uint ArraysOver(ulong start, ulong end)
    {
        ref var answer = ref _answers[(int)((start * 0x9E37_79B9_7F4A_7C15) >> 58)];
        if (!answer.Known || answer.Start != start || answer.End != end)
        {
            answer = new Answer { Start = start, End = end, Arrays = Scan(start, end), Known = true };
        }

        return answer.Arrays;
    }

    private uint Scan(ulong start, ulong end)
    {
        _scans++;
        var arrays = 0u;
        var index = 0;
        ref var starts = ref MemoryMarshal.GetArrayDataReference(_starts);
        ref var ends = ref MemoryMarshal.GetArrayDataReference(_ends);
        var (low, high) = (Vector128.Create(start), Vector128.Create(end));
        while (index < _used)
        {
            if (index + Vector128<ulong>.Count <= _used &&
                (Vector128.LessThan(Vector128.LoadUnsafe(ref starts, (nuint)index), high) &
                 Vector128.GreaterThan(Vector128.LoadUnsafe(ref ends, (nuint)index), low)) == Vector128<ulong>.Zero)
            {
                index += Vector128<ulong>.Count;
                continue;
            }

            if (_starts[index] < end && start < _ends[index])
            {
                arrays |= _arrays[index];
            }

            index++;
        }

        return arrays;
    }

    private void ForgetAnswers(ulong start, ulong end)
    {
        for (var index = 0; index < _answers.Length; index++)
        {
            ref var answer = ref _answers[index];
            if (answer.Known && answer.Start < end && start < answer.End)
            {
                answer.Known = false;
            }
        }
    }
}
