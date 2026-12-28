// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Which stretches of the guest backing the title has given back for good, as far as one can tell: no mapping has covered them
/// for a while. A title's page pool keeps such pages and hands them out again when it streams the next part of a world in, so
/// a stretch counts only after <see cref="ScansUntilDead"/> looks in a row, and only from <see cref="LeastBytes"/> on: every
/// stretch costs one more window.
///
/// This decides what is worth cutting out, never what the GPU may read: a page that is mapped again a moment later is reached
/// through the window over it like any other.
/// </summary>
internal sealed class MetalDeadPieces
{
    internal const ulong ChunkBytes = 64 * 1024;
    internal const ulong LeastBytes = 512 * 1024;
    internal const int ScansUntilDead = 8;

    // How many looks a stretch that was used although no mapping covers it counts as mapped for.
    internal const int ScansAfterUse = 64;

    private readonly int[] _lastMapped;
    private readonly ulong _bytes;
    private int _scan;

    public MetalDeadPieces(ulong backingBytes)
    {
        _bytes = backingBytes;
        _lastMapped = new int[checked((int)((backingBytes + ChunkBytes - 1) / ChunkBytes))];
    }

    /// <summary>One look: the parts of the backing that are mapped now. A chunk any of them touches is mapped.</summary>
    public void Scan(IReadOnlyList<(ulong Offset, ulong Size)> mapped)
    {
        _scan++;
        for (var index = 0; index < mapped.Count; index++)
        {
            var (offset, size) = mapped[index];
            Mark(offset, size, _scan);
        }
    }

    /// <summary>Something uses these bytes without a mapping the scans know of: they are not dead for a while.</summary>
    public void NoteUse(ulong offset, ulong size) => Mark(offset, size, _scan + ScansAfterUse);

    private void Mark(ulong offset, ulong size, int scan)
    {
        if (size == 0 || offset >= _bytes)
        {
            return;
        }

        var first = (int)(offset / ChunkBytes);
        var last = (int)((Math.Min(_bytes, offset + size) - 1) / ChunkBytes);
        for (var chunk = first; chunk <= last; chunk++)
        {
            _lastMapped[chunk] = Math.Max(_lastMapped[chunk], scan);
        }
    }

    private bool IsDead(int chunk) => _scan - _lastMapped[chunk] >= ScansUntilDead;

    /// <summary>
    /// The dead stretches that reach into [<paramref name="start"/>, <paramref name="end"/>), in order. They may begin before it
    /// and end after it, so a stretch that a window edge parts is not taken for two short ones.
    /// </summary>
    public void Collect(ulong start, ulong end, List<(ulong Start, ulong End)> dead)
    {
        dead.Clear();
        var chunk = (int)(start / ChunkBytes);
        var stop = (int)((Math.Min(end, _bytes) + ChunkBytes - 1) / ChunkBytes);
        while (chunk < stop)
        {
            if (!IsDead(chunk))
            {
                chunk++;
                continue;
            }

            var first = chunk;
            while (first > 0 && IsDead(first - 1))
            {
                first--;
            }

            while (chunk < _lastMapped.Length && IsDead(chunk))
            {
                chunk++;
            }

            var from = (ulong)first * ChunkBytes;
            var to = Math.Min((ulong)chunk * ChunkBytes, _bytes);
            if (to - from >= LeastBytes)
            {
                dead.Add((from, to));
            }
        }
    }
}
