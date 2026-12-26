// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GuestMemory;

namespace SharpEmu.Libs.Kernel;

// macOS keeps [0xF_C000_0000, 0x70_0000_0000) for graphics memory, which covers the first
// 0x60_0000_0000 bytes of the PS5 app map area and the 1 GiB below it. Direct execution uses guest addresses as host
// addresses, so nothing can live there: kernel-chosen placements search around the window on
// every macOS, and from macOS 27 on, where the host refuses even fixed mappings in it, a guest
// needs help to map at a fixed address inside the window. There are two schemes, and a title gets one:
//
// Translation (Translates; the default). The title keeps the address it asked for, and its pages are mapped
// at a host-only twin that only the CPU's accesses use (GuestAddressWindow). Nothing here moves.
//
// Relocation (Relocates), for a title whose one arena base the load-time patch moved out of the window
// (GuestVaHolePatcher), and with SHARPEMU_VA_WINDOW_TRANSLATION=0. Such a title runs at full speed above the
// window, and whatever window address it still uses has to name the same moved memory.
// The two workarounds of this scheme share one shift. The load-time code patch (GuestVaHolePatcher) moves the
// hardcoded arena bases it recognises by Shift; the kernel moves every other guest-supplied
// address inside the window by the same Shift at each memory call. A title whose base was patched
// asks for the moved address directly and never touches the window, a title that maps fixed at X
// and uses the address it gets back works at X + Shift, and a title that keeps computing addresses
// from a base it never changed (Ghost of Tsushima streaming into an arena the patcher moved) lands
// exactly where the moved arena is. Kernel-chosen placements avoid the shadow [Start + Shift,
// End + Shift) while there is room elsewhere, so a later relocated request does not replace a live
// mapping. A range that only partly lies in the window has no single translation and is still
// refused, with ENOMEM, the error of an occupied fixed range, before it touches any state.
internal static class GuestVaHole
{
    // The host's guard as measured on macOS 27, for x64 (Rosetta) and arm64 processes alike: mach_vm_region
    // reports two no-access entries, [0xF_C000_0000, 0x10_0000_0000) and [0x10_0000_0000, 0x70_0000_0000), a
    // fixed mach_vm_allocate in either fails with KERN_NO_SPACE and an mmap hint there is moved, while
    // 0xF_BFFF_0000 and 0x70_0000_0000 map exactly.
    public const ulong Start = 0xF_C000_0000UL;
    public const ulong End = SharpEmu.HLE.GuestMemoryLayout.HostBlockedWindowEnd;

    // Where a search goes on that has run into the window.
    public const ulong SearchEnd = SharpEmu.HLE.GuestMemoryLayout.HostPlacementStart;

    // Where the PS5 user area's first byte (0x10_0000_0000) moves to; SHARPEMU_VA_HOLE_BASE overrides it
    // (hexadecimal). The shift is anchored there rather than at Start because the load-time patcher moves the
    // user-area arena bases it recognises by it: 0x10_0000_0000 -> 0x80_0000_0000, 0xF_C000_0000 -> 0x7F_C000_0000.
    private const ulong UserAreaStart = 0x10_0000_0000UL;
    private const ulong DefaultRelocatedBase = 0x80_0000_0000UL;

    private static int _blockedFixedRequests;
    private static int _relocationLogs;
    private static readonly HashSet<(ulong Address, ulong Length)> _loggedRelocations = [];

    // Tests pin the host behaviour; null follows the running OS.
    internal static bool? SkipsSearchOverride { get; set; }
    internal static bool? BlocksFixedOverride { get; set; }
    internal static bool? RelocatesOverride { get; set; }

    public static bool SkipsSearch => SkipsSearchOverride ?? OperatingSystem.IsMacOS();
    public static bool BlocksFixed => BlocksFixedOverride ?? SharpEmu.HLE.GuestMemoryLayout.HostBlocksUserAreaStart;

    public static int BlockedFixedRequests => Volatile.Read(ref _blockedFixedRequests);

    // How far the application area can be extended. A host that blocks the window cannot map the
    // area's first 0x60_0000_0000 bytes; for a title whose reservation is too large for what is left
    // below the console's end the area keeps its size and ends that much higher
    // (GuestMemoryLayout.ShiftedUserAreaEnd), and the reservation is placed above the window and
    // runs past the console's end instead of into the window (KernelMemoryCompatExports).
    public static ulong ExtendedAreaEnd =>
        BlocksFixed ? SharpEmu.HLE.GuestMemoryLayout.ShiftedUserAreaEnd : SharpEmu.HLE.GuestMemoryLayout.UserAreaEnd;

    // The one amount both workarounds move a window address by.
    public static ulong Shift => Volatile.Read(ref _shift);

    private static readonly string? RelocatedBaseSetting = Environment.GetEnvironmentVariable("SHARPEMU_VA_HOLE_BASE");
    private static ulong _shift = ReadShift();

    // Called by the loader, before the title runs, for a title that uses the AMM area as well: the default base is that
    // area's first address. A base the user named stays.
    internal static void RelocateAboveAmmArea()
    {
        if (string.IsNullOrWhiteSpace(RelocatedBaseSetting))
            Volatile.Write(ref _shift, SharpEmu.Libs.Ampr.AmprExports.AmmMultimapAreaEnd - UserAreaStart);
    }

    private static ulong ReadShift()
    {
        var text = RelocatedBaseSetting;
        var relocatedBase = DefaultRelocatedBase;
        if (!string.IsNullOrWhiteSpace(text))
        {
            relocatedBase = Convert.ToUInt64(
                text.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? text[2..] : text, 16);
        }

        return unchecked(relocatedBase - UserAreaStart);
    }

    // Set once by the loader, before the title runs: its arena base now lies above the window.
    private static bool _arenaBaseMoved;

    internal static void NoteArenaBaseMoved() => Volatile.Write(ref _arenaBaseMoved, true);

    internal static bool? TranslatesOverride { get; set; }

    // A test that pins relocation pins the scheme.
    public static bool Translates =>
        TranslatesOverride ?? (RelocatesOverride is null && GuestAddressWindow.Enabled && !Volatile.Read(ref _arenaBaseMoved));

    // A mapping whose non-fixed request names a free place in the window gets that place, as the console's kernel
    // gives it. Titles rely on it: one that lays its arenas out from a base of its own passes each address as a hint,
    // never looks at the answer and writes to the address it asked for.
    //
    // A reservation is not memory yet, and whatever a title maps in it later names its own address, so a reservation
    // is still placed above the window, where accesses need no translation. SHARPEMU_VA_WINDOW_GRANT_HINT=1
    // (diagnostic) gives a large one its hint too, to exercise translation with a title that would run above the
    // window. 0 moves mappings as well.
    internal static bool? GrantsHintOverride { get; set; }

    private static readonly bool? GrantsHintSetting = Environment.GetEnvironmentVariable("SHARPEMU_VA_WINDOW_GRANT_HINT") switch
    {
        "1" => true,
        "0" => false,
        _ => null,
    };

    public static bool GrantsReservationHint => (GrantsHintOverride ?? GrantsHintSetting) == true && Translates;

    // Where a fixed request in the window is served too: translated, or on a macOS that does not block it.
    public static bool GrantsMappingHint =>
        (GrantsHintOverride ?? GrantsHintSetting) != false && SkipsSearch && (Translates || !BlocksFixed);

    // SHARPEMU_VA_HOLE_RELOCATE=0 turns the kernel-side relocation off, which brings the refusal back.
    private static readonly bool RelocationDisabled = Environment.GetEnvironmentVariable("SHARPEMU_VA_HOLE_RELOCATE") == "0";

    public static bool Relocates =>
        RelocatesOverride ?? (BlocksFixed && !Translates && !RelocationDisabled);

    public static bool Overlaps(ulong address, ulong length) =>
        length != 0 && address < End && (address > ulong.MaxValue - length || address + length > Start);

    private static bool Contains(ulong address) => address >= Start && address < End;

    // The top of the PS5 user range. Titles reserve fixed ranges just below it, and a kernel-chosen placement
    // above it would not fit the 40-bit address fields of GPU descriptors.
    public const ulong UserRangeEnd = 0xFC_0000_0000UL;

    // The shadow is where the window's addresses end up; searches stay out of it.
    public static bool OverlapsShadow(ulong address, ulong length) =>
        OverlapsRange(address, length, unchecked(Start + Shift), unchecked(End + Shift));

    // What kernel-chosen searches avoid while there is room elsewhere: the AMM and multimap areas, which the AMPR
    // library reserves (fixed) at a title's first AMM call, and with relocation the shadow above them. Without
    // relocation only a host avoids them whose placements begin right there (GuestMemoryLayout.HostPlacementStart): on
    // the others a title has 64 GiB of placements before the first one reaches them.
    public static bool AvoidsAmmArea =>
        AvoidsAmmAreaOverride ?? SharpEmu.HLE.GuestMemoryLayout.HostPlacementStart >= SharpEmu.Libs.Ampr.AmprExports.AmmAreaStart;

    internal static bool? AvoidsAmmAreaOverride { get; set; }

    public static bool HasSearchExclusion => Relocates || AvoidsAmmArea;

    private static ulong SearchExclusionStart => Relocates
        ? Math.Min(SharpEmu.Libs.Ampr.AmprExports.AmmAreaStart, unchecked(Start + Shift))
        : SharpEmu.Libs.Ampr.AmprExports.AmmAreaStart;

    private static ulong SearchExclusionEnd =>
        Relocates ? unchecked(End + Shift) : SharpEmu.Libs.Ampr.AmprExports.AmmMultimapAreaEnd;

    public static bool OverlapsSearchExclusion(ulong address, ulong length) =>
        HasSearchExclusion && OverlapsRange(address, length, SearchExclusionStart, SearchExclusionEnd);

    private static bool OverlapsRange(ulong address, ulong length, ulong start, ulong end) =>
        length != 0 && start < end && address < end && (address > ulong.MaxValue - length || address + length > start);

    // A single guest address inside the window and where the kernel really keeps it. An address of a local on a
    // stack in the window names the stack's twin (GuestAddressWindow); the kernel knows it by its guest address.
    public static ulong Translate(ulong address) =>
        Relocates && Contains(address) ? unchecked(address + Shift) : GuestAddressWindow.ToGuest(address);

    // The same for a range, translated only when all of it lies inside the window.
    public static bool TryTranslateRange(ulong address, ulong length, out ulong translated)
    {
        if (Relocates && length != 0 && Contains(address) && length <= End - address)
        {
            translated = unchecked(address + Shift);
            return true;
        }

        translated = GuestAddressWindow.ToGuest(address);
        return false;
    }

    public static ulong TranslateRange(ulong address, ulong length)
    {
        _ = TryTranslateRange(address, length, out var translated);
        return translated;
    }

    // Translates a fixed request that is about to map or reserve, and says so for the first few.
    public static ulong RelocateFixedRequest(ulong address, ulong length)
    {
        if (!TryTranslateRange(address, length, out var translated))
            return translated;
        if (Volatile.Read(ref _relocationLogs) < 8)
        {
            bool first;
            lock (_loggedRelocations)
                first = _loggedRelocations.Count < 8 && _loggedRelocations.Add((address, length));
            if (first)
            {
                Interlocked.Increment(ref _relocationLogs);
                Console.Error.WriteLine(
                    $"[LOADER][INFO] Fixed guest mapping in macOS 27's blocked window relocated: 0x{address:X} -> 0x{translated:X} size=0x{length:X}");
            }
        }

        return translated;
    }

    public static bool IsFixedRequestBlocked(ulong address, ulong length)
    {
        if (!BlocksFixed || Translates || !Overlaps(address, length))
            return false;
        if (Interlocked.Increment(ref _blockedFixedRequests) <= 8)
            Console.Error.WriteLine(
                $"[LOADER][WARN] Fixed guest mapping in the host's blocked window refused: address=0x{address:X16} size=0x{length:X} " +
                $"window=[0x{Start:X}, 0x{End:X}).");
        return true;
    }

    private static int _grantedHintLogs;

    public static void NoteGrantedHint(ulong address, ulong length)
    {
        if (Interlocked.Increment(ref _grantedHintLogs) <= 8)
            Console.Error.WriteLine($"[LOADER][INFO] Guest mapping placed at its hint in the host's blocked window: 0x{address:X} size=0x{length:X}");
    }

    // Moves a kernel-chosen search start past the window when the range would touch it, and past the
    // search exclusion (AMM areas and the window's shadow) too unless the caller is out of other room
    // (avoidShadow false). A result at or above UserRangeEnd means no room below it.
    public static ulong SkipForSearch(ulong desired, ulong length, bool avoidShadow = true)
    {
        // Each step only moves forward over a finite span, so this ends.
        while (true)
        {
            // The translated window starts a little below the host's guard, and a range across that edge is in two places.
            if (SkipsSearch && length != 0 &&
                ((desired < SearchEnd && (desired > ulong.MaxValue - length || desired + length > Start)) ||
                 (desired < End && !GuestAddressWindow.IsContiguous(desired, length))))
                desired = SearchEnd;
            else if (avoidShadow && OverlapsSearchExclusion(desired, length))
                desired = SearchExclusionEnd;
            else
                return desired;
        }
    }
}
