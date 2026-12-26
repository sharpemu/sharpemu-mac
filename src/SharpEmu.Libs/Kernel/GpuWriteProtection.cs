// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Kernel;

/// <summary>
/// Where the GPU backend asks whether a shader store could have reached guest bytes since a mapping-table version
/// (<see cref="KernelMemoryCompatExports.MayGpuWriteSince"/>). In one process that is the kernel's own table; the
/// two-process split's GPU process has no guest mapping table and points this at a call to the guest process.
/// </summary>
public static class GpuWriteProtection
{
    private static Func<ulong, ulong, long, bool> _mayGpuWriteSince = KernelMemoryCompatExports.MayGpuWriteSince;

    /// <summary>True when a GPU store may have reached any byte of [address, address + size) since version.</summary>
    public static bool MayGpuWriteSince(ulong address, ulong size, long version) =>
        Volatile.Read(ref _mayGpuWriteSince)(address, size, version);

    /// <summary>Replaces the answer (the split's GPU process asks the guest process).</summary>
    public static void Use(Func<ulong, ulong, long, bool> mayGpuWriteSince) =>
        Volatile.Write(ref _mayGpuWriteSince, mayGpuWriteSince);

    /// <summary>The kept answers in front of the calls to the guest process; null in one process.</summary>
    public static GpuWriteReachCache? Kept { get; private set; }

    /// <summary>The split's GPU process: questions go through <paramref name="cache"/>.</summary>
    public static void Use(GpuWriteReachCache cache)
    {
        Kept = cache;
        Use(cache.MayGpuWriteSince);
    }
}

/// <summary>What the guest's mapping table says about a shader store into a range (<see cref="GpuWriteProtection"/>).</summary>
public enum GpuWriteReach
{
    // The protections kept every store out all along.
    None = 0,
    MayHave = 1,
    // Nobody could look: another thread holds the table, or the call failed. Taken as "may have", true of this moment only.
    Unknown = 2,
}

/// <summary>
/// The split's GPU process: asks the guest process whether a shader store may have reached bytes, and keeps the "may have"
/// answers until a submission brings a newer mapping-table version. Most guest memory is writable for the GPU, the same bytes
/// are asked about thousands of times a frame, and each question is a call to the other process. "May have" only makes the
/// caller wait, so keeping one past its time is safe, and so is a mix-up of two ranges; "none" is never kept. Safe on any
/// thread.
/// </summary>
public sealed class GpuWriteReachCache(Func<ulong, ulong, long, GpuWriteReach> ask)
{
    private const int PageShift = 14;
    private const int SlotBits = 13;

    // Each slot holds one hash of a range and a version, so a reader never pairs a range with another entry's version.
    private readonly ulong[] _mayWrite = new ulong[1 << SlotBits];
    private long _version;
    private long _asked;
    private long _kept;

    /// <summary>The guest's mapping-table version a submission carried.</summary>
    public void NoteVersion(long version)
    {
        var known = Volatile.Read(ref _version);
        while (version > known)
        {
            var seen = Interlocked.CompareExchange(ref _version, version, known);
            if (seen == known)
            {
                return;
            }

            known = seen;
        }
    }

    /// <summary>Questions sent to the guest process and questions a kept answer served, so far.</summary>
    public (long Asked, long Kept) Counts => (Interlocked.Read(ref _asked), Interlocked.Read(ref _kept));

    public bool MayGpuWriteSince(ulong address, ulong size, long version)
    {
        // Protections hold for whole pages: a range inside one is asked about as that page, a longer one as itself.
        var page = address >> PageShift;
        var range = size == 0 || (address + (size - 1)) >> PageShift == page ? Mix(page) : Mix(Mix(address) ^ size);
        ref var slot = ref _mayWrite[(int)(range >> (64 - SlotBits))];
        // The version before the call: an answer from after a newer one is kept under the older one, and goes with it.
        var entry = Mix(range ^ (ulong)Volatile.Read(ref _version)) | 1;
        if (Volatile.Read(ref slot) == entry)
        {
            Interlocked.Increment(ref _kept);
            return true;
        }

        Interlocked.Increment(ref _asked);
        var answer = ask(address, size, version);
        if (answer == GpuWriteReach.MayHave)
        {
            Volatile.Write(ref slot, entry);
        }

        return answer != GpuWriteReach.None;
    }

    // The finalizer of SplitMix64.
    private static ulong Mix(ulong value)
    {
        value += 0x9E37_79B9_7F4A_7C15UL;
        value = (value ^ (value >> 30)) * 0xBF58_476D_1CE4_E5B9UL;
        value = (value ^ (value >> 27)) * 0x94D0_49BB_1331_11EBUL;
        return value ^ (value >> 31);
    }
}
