// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.GuestMemory;

/// <summary>
/// The part of the guest's address space the host cannot map, and where its bytes are instead.
/// </summary>
/// <remarks>
/// <para>
/// Guest code runs natively and a guest address is normally the host address. macOS 27 keeps
/// [0xF_C000_0000, 0x70_0000_0000) for itself in every process, which covers the first 0x60_0000_0000 bytes
/// of the console's application area. A guest address in there stays the guest's address everywhere: the
/// kernel's answers, HLE, the GPU's descriptors and packets, the page trackers. Only the pages the CPU
/// touches are mapped elsewhere, at the address's <em>twin</em>, <see cref="TwinOffset"/> higher, which no
/// guest is ever told.
/// </para>
/// <para>
/// Few places therefore translate, and each does it at the last moment: the host view layer when it maps or
/// protects, the fault bridge when it reports where a fault was, the guest's own access sites (rewritten on
/// their first fault, DirectExecutionBackend.WindowAccess), and managed code that turns a guest address into
/// a pointer.
/// </para>
/// </remarks>
public static class GuestAddressWindow
{
    /// <summary>Address bits below the ones the access sites look up; the window is whole granules.</summary>
    public const int GranuleShift = 31;

    /// <summary>
    /// The host's guard starts at 0xF_C000_0000; the window starts at the granule that holds it. The gigabyte
    /// this adds is below the application area, where no title maps anything.
    /// </summary>
    public const ulong Start = 0xF_8000_0000UL;

    /// <summary>
    /// Nothing of the host may ever be mapped in the window: an access to a guest address in it has to fault, or it
    /// would reach the host's memory instead of the twin.
    /// </summary>
    public const ulong End = GuestMemoryLayout.HostBlockedWindowEnd;

    /// <summary>Twins are at [0x200F_8000_0000, 0x2070_0000_0000), far above every address this process uses for guest memory.</summary>
    public const int TwinBit = 45;
    public const ulong TwinOffset = 1UL << TwinBit;

    // SHARPEMU_VA_WINDOW_TRANSLATION=0 turns it off: the kernel then moves such requests above the window
    // (GuestVaHole.Relocates), and a title that uses the address it asked for faults. 1 turns it on where the
    // host does not block the window, for tests.
    private static readonly string? Setting = Environment.GetEnvironmentVariable("SHARPEMU_VA_WINDOW_TRANSLATION");

    private static readonly bool EnabledByHost = Setting == "1" || (Setting != "0" && GuestMemoryLayout.HostBlocksUserAreaStart);

    /// <summary>Tests pin it; null follows the host and the switch.</summary>
    internal static bool? EnabledOverride { get; set; }

    /// <summary>Whether guest memory inside the window is mapped at its twin in this process.</summary>
    public static bool Enabled => EnabledOverride ?? EnabledByHost;

    public static bool Contains(ulong address) => address - Start < End - Start;

    public static bool ContainsTwin(ulong hostAddress) => Contains(unchecked(hostAddress - TwinOffset));

    /// <summary>Where the bytes of a guest address are for this process's CPU.</summary>
    public static ulong ToHost(ulong guestAddress) =>
        Contains(guestAddress) && Enabled ? guestAddress + TwinOffset : guestAddress;

    /// <summary>The guest address a host address stands for; an address that is no twin is its own.</summary>
    public static ulong ToGuest(ulong hostAddress) =>
        ContainsTwin(hostAddress) && Enabled ? hostAddress - TwinOffset : hostAddress;

    /// <summary>A range's bytes are contiguous for the CPU unless it crosses an edge of the window.</summary>
    public static bool IsContiguous(ulong address, ulong size)
    {
        if (size == 0 || !Enabled)
        {
            return true;
        }

        var last = unchecked(address + (size - 1));
        return last < address
            ? false
            : Contains(address) == Contains(last) && (Contains(address) || last < Start || address >= End);
    }

    /// <summary>
    /// Where RSP starts for guest code that is to run on [address, address + size). Pushes, calls and the frame of a
    /// signal use RSP without an address any site could translate, so such code runs on the stack's twin, and a
    /// pointer it takes to a local names the twin: guest memory accepts both names (PhysicalVirtualMemory). A stack
    /// across an edge of the window has no contiguous twin and is refused.
    /// </summary>
    public static bool TryGetStackTop(ulong address, ulong size, out ulong top)
    {
        top = 0;
        if (!IsContiguous(address, size))
        {
            Console.Error.WriteLine(
                $"[LOADER][ERROR] The guest stack 0x{address:X}+0x{size:X} crosses an edge of the host's blocked window and cannot be used.");
            return false;
        }

        top = ToHost(address) + size;
        return true;
    }

    /// <summary>A guest range cut at the window's edges: at most a part below, a part inside and a part above.</summary>
    public static Pieces Split(ulong address, ulong size) => new(address, size);

    public readonly record struct Piece(ulong Guest, ulong Host, ulong Size)
    {
        /// <summary>How far into the split range this piece starts.</summary>
        public ulong OffsetFrom(ulong rangeStart) => Guest - rangeStart;
    }

    /// <summary>The pieces of one range, in address order. Allocation-free: the fault path protects pages through it.</summary>
    public struct Pieces(ulong address, ulong size)
    {
        private ulong _next = address;
        private ulong _left = size;

        public Piece Current { get; private set; }

        public readonly Pieces GetEnumerator() => this;

        public bool MoveNext()
        {
            if (_left == 0)
            {
                return false;
            }

            var count = _left;
            if (Enabled)
            {
                var edge = _next < Start ? Start : _next < End ? End : ulong.MaxValue;
                count = Math.Min(count, edge - _next);
            }

            Current = new Piece(_next, ToHost(_next), count);
            _next = unchecked(_next + count);
            _left -= count;
            return true;
        }
    }
}
