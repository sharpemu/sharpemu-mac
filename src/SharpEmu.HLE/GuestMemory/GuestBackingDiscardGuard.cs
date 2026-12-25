// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.GuestMemory;

/// <summary>
/// Emptying a chunk of a chunked backing (a release, or a clear done by emptying) hands its pages back to the OS, and a
/// GPU cannot fault them back in: GPU work still queued or running over those bytes through a buffer on the backing's GPU
/// alias takes a page fault (kIOGPUCommandBufferCallbackErrorPageFault), and the whole command buffer is lost. The guest
/// frees memory once its own view of the GPU says the work is done, which on the host can be ahead of the GPU.
/// <see cref="GpuMayRead"/> is the GPU backend's answer for a backing range (Metal: a window over the bytes that a
/// submission not yet completed uses); while it is true the chunk is not emptied: a release keeps its pages (their
/// contents are undefined after a release anyway) and a clear writes zeros in place. Counted in <see cref="Kept"/>.
/// SHARPEMU_BACKING_DISCARD_GUARD=0 empties regardless, as before.
/// </summary>
public static class GuestBackingDiscardGuard
{
    public static readonly bool Enabled = Environment.GetEnvironmentVariable("SHARPEMU_BACKING_DISCARD_GUARD") != "0";

    /// <summary>
    /// Set by the GPU backend: whether pending GPU work may still read the bytes [offset, offset + size) of the backing whose
    /// canonical alias starts at aliasBase (the first argument; each backing's is its own).
    /// </summary>
    public static Func<ulong, ulong, ulong, bool>? GpuMayRead { get; set; }

    private static long _keptReleases, _keptClears, _keptBytes;

    public static bool MayEmpty(ulong aliasBase, ulong offset, ulong size) =>
        !Enabled || GpuMayRead is not { } mayRead || !mayRead(aliasBase, offset, size);

    internal static void NoteKept(ulong size, bool clear)
    {
        Interlocked.Increment(ref clear ? ref _keptClears : ref _keptReleases);
        Interlocked.Add(ref _keptBytes, (long)size);
    }

    /// <summary>Releases and clears that kept their pages because GPU work may still read them, and their bytes, since the last call.</summary>
    public static (long Releases, long Clears, long Bytes) TakeKept() =>
        (Interlocked.Exchange(ref _keptReleases, 0), Interlocked.Exchange(ref _keptClears, 0), Interlocked.Exchange(ref _keptBytes, 0));
}
