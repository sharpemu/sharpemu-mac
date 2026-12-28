// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Threading;
using Iced.Intel;
using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Core.Cpu.Native;

// The guest's own accesses inside the window the host blocks (GuestAddressWindow). Such an address is mapped at its
// twin, so the first access of a site faults; the site is then rewritten once into a jump to a trampoline that looks
// the address up on every pass (WindowAccessTrampoline). The emulator's own stubs, memset and memcpy among them,
// take guest pointers and do their accesses themselves, so they are sites like any other. A title that never uses
// the window never gets here.
//
// The rewrite changes the bytes of the faulting instruction only. A jump needs five; where the instruction is
// shorter, the bytes behind it serve, as they are, as the high bytes of the jump's displacement, and the trampoline
// is put where that points. So no neighbour moves, a branch to one still finds it, and no other thread can stand
// inside the changed bytes. They change in the order of the hot sites (DirectExecutionBackend.HotSitePatch): first
// byte #UD, the rest, then the jump's first byte; a thread that arrives in between is sent to the trampoline.
//
// Such a short jump leans on the instruction behind it. When that one is rewritten too, the jump's target moves with
// its bytes, so every rewrite of guest code first stops the jumps that lean on it (#UD again) and aims them anew
// when it is done (ChangeGuestCode). Where a jump went before stays valid for threads that are already on the way.
//
// The bytes behind a short site can point where memory is taken, the guest's own code more often than not. Then the
// instruction there is moved into a trampoline too (TryMakeRoom): its jump begins with a known byte, and the next ones
// are chosen so that the short site finds free memory. Whoever branches or returns to the moved instruction finds a
// jump there as well.
//
// The faulting thread resumes in the trampoline whether or not the site could be rewritten. One that could not
// faults every time: correct, slow, and counted.
public sealed partial class DirectExecutionBackend
{
    private enum WindowFault
    {
        NotOurs,
        Resumed,
        Refused,
    }

    private sealed class WindowTrampoline
    {
        public required ulong Site { get; init; }
        public required ulong Start { get; init; }
        public required ulong End { get; init; }

        // Where the guest's instruction is. String instructions only: where the lookup starts, and which registers hold what.
        public ulong Access { get; init; }
        public ulong Restart { get; init; }
        public required WindowAccessTrampoline.TranslatedPointer[] Pointers { get; init; }

        // What it takes to put the guest's registers back at that instruction, and what cannot be (WindowAccessTrampoline.Body).
        public int Frame { get; init; }
        public required Register[] Slots { get; init; }
        public ushort Lost { get; init; }
        public bool LosesVectors { get; init; }
    }

    private sealed class WindowSite
    {
        public required ulong Address { get; init; }
        public required byte[] Original { get; init; }
        public required ulong Trampoline { get; init; }

        // What stands over the instruction: the jump, or null while the instruction keeps faulting.
        public byte[]? Jump { get; set; }

        // Where the jump goes, and how many bytes it has: those past the instruction are the code behind it.
        public ulong Entry { get; set; }
        public int JumpLength { get; set; }

        // The last write to it stopped half way: #UD may stand in its first byte, and it is reached by that alone.
        public bool IsHalfWritten { get; set; }

        // How often it faulted without a jump.
        public long SlowFaults { get; set; }

        // No access that met the window, but the instruction behind one, moved to make room for its jump.
        public bool IsMoved { get; init; }

        // Set when the jump of the short site right below ends in this one's: it has to begin with the opcode, and its
        // displacement with these bytes.
        public byte[]? Wanted { get; set; }

        public int RoomAttempts { get; set; }

        public bool HasWanted(ulong entry)
        {
            Span<byte> displacement = stackalloc byte[8];
            BinaryPrimitives.WriteUInt64LittleEndian(displacement, unchecked(entry - Address - EntryJumpBytes));
            return displacement.StartsWith(Wanted);
        }

        public int LongestJump => Original.Length < EntryJumpBytes ? Original.Length - 1 + EntryJumpBytes : EntryJumpBytes;
    }

    // Executable memory trampolines and their entry jumps are placed in, at addresses the sites dictate.
    private sealed class WindowCodeBlock(ulong address, int size)
    {
        public ulong Address { get; } = address;
        public int Size { get; } = size;

        // Used spans, in address order.
        private readonly List<(int Start, int End)> _used = [];

        /// <summary>The trampolines in it, in address order.</summary>
        public List<WindowTrampoline> Trampolines { get; } = [];

        // The smallest size the whole block had no room for: spans are never given back.
        private int _noRoomFor = int.MaxValue;

        /// <summary>Takes size bytes that start in [low, high).</summary>
        public ulong Take(ulong low, ulong high, int size)
        {
            if (size >= _noRoomFor)
            {
                return 0;
            }

            var cursor = low > Address ? low - Address : 0;
            for (var index = 0; index <= _used.Count; index++)
            {
                var gapEnd = index < _used.Count ? _used[index].Start : Size;
                if (cursor + (ulong)size <= (ulong)gapEnd)
                {
                    if (Address + cursor >= high)
                    {
                        return 0;
                    }

                    _used.Insert(index, ((int)cursor, (int)cursor + size));
                    return Address + cursor;
                }

                if (index < _used.Count)
                {
                    cursor = Math.Max(cursor, (ulong)_used[index].End);
                }
            }

            if (low <= Address)
            {
                _noRoomFor = size;
            }

            return 0;
        }
    }

    // All under ImportStubPatchGate, which every rewrite of guest code holds.
    // Blocks are in address order. The narrow ones serve the shortest sites, whose jumps reach 64 KiB or less: there are
    // tens of thousands, most with one jump in them, so nobody else looks through them. The last block that had room for
    // a site that can go anywhere most often has room for the next.
    private readonly List<WindowCodeBlock> _windowCodeBlocks = [];
    private readonly List<WindowCodeBlock> _windowNarrowBlocks = [];
    private WindowCodeBlock? _windowWideBlock;
    private readonly Dictionary<ulong, WindowSite> _windowSites = [];
    private int _windowSitesFaulting;
    private int _windowSitesMoved;
    private long _windowCodeBytes;
    private long _windowSiteSlowFaults;
    private long _windowJumpsAimedAnew;
    private long _windowSitesForgotten;
    private long _windowCodeEntries;

    /// <summary>
    /// Sites rewritten, sites that keep faulting, how often those did, how often a jump was aimed anew, how many
    /// instructions beside a site were moved to make room, and the memory taken for trampolines.
    /// </summary>
    internal (long Patched, long Unpatched, long SlowFaults, long AimedAnew, long Moved, long CodeBytes) WindowAccessCounters
    {
        get
        {
            if (_translation is not null)
            {
                // No site is rewritten there: each one that met the window is translated with a look at its address.
                return (_translation.Code.MovedSiteCount, 0, 0, 0, 0, 0);
            }

            lock (ImportStubPatchGate)
            {
                return (_windowSites.Count - _windowSitesFaulting - _windowSitesMoved, _windowSitesFaulting, _windowSiteSlowFaults, _windowJumpsAimedAnew, _windowSitesMoved, _windowCodeBytes);
            }
        }
    }

    /// <summary>How often the guest went to code inside the window.</summary>
    internal long WindowCodeEntries => Volatile.Read(ref _windowCodeEntries);

    private const int WindowBlockBytes = 0x10000;
    private const int WindowNarrowBlockBytes = (int)HostPage.Bytes;
    private const int EntryJumpBytes = 5;

    // How much code behind a site is searched for registers it no longer needs.
    private const int DeadRegisterScanBytes = 48;

    private unsafe WindowFault HandleWindowAccessFault(EXCEPTION_RECORD* record, void* context, ulong rip)
    {
        // The third value is where the CPU looked; bridges without it have no window.
        if (record->NumberParameters < 3 || !GuestAddressWindow.Enabled)
        {
            return WindowFault.NotOurs;
        }

        var native = record->ExceptionInformation[2];
        var access = record->ExceptionInformation[0];
        if (_translation is not null)
        {
            // The translator goes to the twins by itself, for data (MovedRange) and for code (GuestTranslation), so code
            // that gets here is not mapped or not executable there, and other accesses cannot be helped.
            return access == 8 || !GuestAddressWindow.Contains(native) ? WindowFault.NotOurs :
                RefuseWindowAccess(rip, native, "the instruction uses the stack pointer, or the access runs over an end of the window");
        }

        if (GuestAddressWindow.Contains(native))
        {
            return access == 8 || native == rip
                ? ContinueAtTwin(context, rip, native)
                : FindWindowTrampoline(rip) is { } inside
                    ? RestartWindowString(inside, context, rip, native)
                    : TranslateWindowSite(context, rip, native);
        }

        // Past the last twin there is nothing: an access that runs over the window's end stops here.
        const ulong TwinEnd = GuestAddressWindow.End + GuestAddressWindow.TwinOffset;
        return native - TwinEnd < 64 && FindWindowTrampoline(rip) is { } trampoline
            ? RestartWindowString(trampoline, context, rip, native)
            : WindowFault.NotOurs;
    }

    // The guest went to code inside the window: memory it mapped there and made executable. Its bytes are at the twin
    // like all others, so it runs there. What such code names relative to itself (constants, calls, return addresses)
    // are twins too, which guest memory accepts as the addresses they stand for. Only the way in faults, every time.
    // A twin that is not mapped or not executable faults again there, as an ordinary fault of the guest's.
    private unsafe WindowFault ContinueAtTwin(void* context, ulong rip, ulong address)
    {
        if (address != rip)
        {
            return RefuseWindowAccess(rip, address, "an instruction runs across the window's lower edge");
        }

        var count = Interlocked.Increment(ref _windowCodeEntries);
        if (count == 1 || (count >= 1024 && BitOperations.IsPow2(count)))
        {
            Console.Error.WriteLine(
                $"[LOADER][{(count == 1 ? "INFO" : "WARN")}] Blocked window: the guest runs code at 0x{rip:X}, which this host cannot map; it runs at +0x{GuestAddressWindow.TwinOffset:X}, " +
                $"and each way in costs a fault ({count} so far).");
        }

        WriteCtxU64(context, CTX_RIP, GuestAddressWindow.ToHost(rip));
        return WindowFault.Resumed;
    }

    private unsafe WindowFault TranslateWindowSite(void* context, ulong rip, ulong address)
    {
        // Only code this process tracks as its own memory: guest images and the emulator's stubs. Anything else is
        // managed or library code that was handed a guest address without translating it.
        if (VirtualQuery((void*)rip, out var region, (nuint)sizeof(MEMORY_BASIC_INFORMATION64)) == 0 || region.State != 4096)
        {
            return RefuseWindowAccess(rip, address, "host code was handed the guest's address");
        }

        lock (ImportStubPatchGate)
        {
            if (_windowSites.TryGetValue(rip, out var site) && !StandsAsWritten(site))
            {
                // The guest put other code here.
                ForgetWindowSite(site);
                site = null;
            }

            if (site is null && _patchedHotSites.TryGetValue(rip, out var stub))
            {
                // Rewritten for another reason since this thread read it.
                WriteCtxU64(context, CTX_RIP, (ulong)stub);
                return WindowFault.Resumed;
            }

            if (site is not null)
            {
                // Another thread was faster, or the site could not be rewritten.
                if (site.Jump is null)
                {
                    NoteSlowWindowFault(site);
                    TryMakeRoom(site);
                }
            }
            else
            {
                if (!TryAddWindowSite(rip, address, out site, out var refusal))
                {
                    return RefuseWindowAccess(rip, address, refusal);
                }

                TranslateSteppedAccesses();
            }

            WriteCtxU64(context, CTX_RIP, site.Trampoline);
            return WindowFault.Resumed;
        }
    }

    private bool TryAddWindowSite(ulong rip, ulong address, [NotNullWhen(true)] out WindowSite? site, out string refusal)
    {
        site = null;
        if (!TryReadFaultingInstruction(rip, out var instruction))
        {
            refusal = "the instruction cannot be read";
            return false;
        }

        if (!TryBuildWindowSite(in instruction, rip, out site, out refusal))
        {
            refusal = $"{instruction.Mnemonic} ({instruction.Code}): {refusal}";
            return false;
        }

        // From here a fault at the site resumes in the trampoline, whatever state its bytes are in.
        _windowSites[rip] = site;
        _windowSitesFaulting++;
        _patchedHotSites[rip] = (nint)site.Trampoline;
        ChangeGuestCode(rip, null);
        TryMakeRoom(site);
        NoteWindowSite(site, address, in instruction);
        return true;
    }

    // Rosetta does some instructions in steps: masked accesses and gathers element by element, a store of half floats
    // after the conversion. Where a fault meets one behind its first step, it ends the process ("unexpectedly need to
    // EmulateForward on a synchronous exception") before any handler runs. So these sites cannot wait for a fault of
    // their own: the scan of the guest's code at load notes them, and the first access of any kind inside the window
    // has all of them rewritten. A test lets every other form a title can contain fault once.
    private readonly List<ulong> _steppedAccesses = [];

    internal static bool IsSteppedAccess(in Instruction instruction) =>
        (instruction.Mnemonic is Mnemonic.Vmaskmovps or Mnemonic.Vmaskmovpd or Mnemonic.Vpmaskmovd or Mnemonic.Vpmaskmovq or Mnemonic.Vcvtps2ph &&
            (instruction.Op0Kind == OpKind.Memory || instruction.Mnemonic != Mnemonic.Vcvtps2ph) &&
            instruction.MemoryBase is not (Register.RSP or Register.RIP)) ||
        instruction.MemoryIndex.IsVectorRegister();

    private void NoteSteppedAccess(in Instruction instruction)
    {
        if (_translation is null && IsSteppedAccess(in instruction) && GuestAddressWindow.Enabled)
        {
            _steppedAccesses.Add(instruction.IP);
        }
    }

    // Under ImportStubPatchGate.
    private void TranslateSteppedAccesses()
    {
        if (_steppedAccesses.Count == 0)
        {
            return;
        }

        ulong[] sites = [.. _steppedAccesses];
        _steppedAccesses.Clear();
        var (rewritten, refused, reason) = (0, 0, "");
        foreach (var rip in sites)
        {
            // Code may have come and gone since the scan.
            if (_patchedHotSites.ContainsKey(rip) || !TryReadFaultingInstruction(rip, out var instruction) || !IsSteppedAccess(in instruction))
            {
                continue;
            }

            if (TryAddWindowSite(rip, 0, out _, out var refusal))
            {
                rewritten++;
            }
            else
            {
                refused++;
                reason = refusal;
            }
        }

        Console.Error.WriteLine(
            $"[LOADER][INFO] Blocked window: {rewritten} masked accesses, gathers and half-float stores rewritten ahead of their first use." +
            (refused == 0 ? "" : $" {refused} could not be, and one that meets the window ends the process: {reason}."));
    }

    // The longest jump: over four bytes, the opcode in the last of them.
    private const int MaxJumpBytes = 8;

    /// <summary>
    /// Runs a change of the guest code at address, under ImportStubPatchGate. The window jumps that lean on those
    /// bytes stand still meanwhile and are aimed by the new ones afterwards, as is the site at address if it is one.
    /// </summary>
    private void ChangeGuestCode(ulong address, Action? change)
    {
        // Highest first. A jump that is aimed anew changes bytes too, so what leans on it follows; the bytes a jump
        // leans on begin right behind it, so the lowest changed address tells.
        var affected = new List<WindowSite>();
        if (_windowSites.TryGetValue(address, out var own))
        {
            affected.Add(own);
        }

        var lowest = address;
        for (var below = address - 1; _windowSites.Count != 0 && lowest - below < MaxJumpBytes; below--)
        {
            // A short site that keeps faulting may find something in its reach with the new bytes.
            if (_windowSites.TryGetValue(below, out var site) &&
                below + (ulong)(site.Jump is null ? site.LongestJump : site.JumpLength) > lowest && StandsAsWritten(site))
            {
                affected.Add(site);
                lowest = below;
            }
        }

        // From the lowest up: the byte that stops a jump may be one that the jump below leans on.
        for (var index = affected.Count - 1; index >= 0; index--)
        {
            if (affected[index].Jump is not null)
            {
                WriteTlsInstructionLocked((nint)affected[index].Address, [InvalidOpcodeByte]);
            }
        }

        change?.Invoke();

        // From the highest down: each is aimed by bytes that stay.
        foreach (var site in affected)
        {
            AimWindowJump(site);
        }
    }

    // Writes the jump of a site, whose first byte is the instruction's own or #UD. Without anything in its reach the
    // instruction is put back and faults.
    private void AimWindowJump(WindowSite site)
    {
        var before = (site.Jump, site.Entry);
        var entry = FindWindowEntry(site, out var prefixes);
        if (entry == 0 && site.Wanted is not null && !site.IsMoved)
        {
            // Its own jump comes before that of the site below.
            site.Wanted = null;
            entry = FindWindowEntry(site, out prefixes);
        }

        var bytes = entry != 0 ? SiteJump(site.Address, site.Original.Length, entry, prefixes) : site.Original;
        site.Jump = entry != 0 ? bytes : null;
        site.Entry = entry;
        site.JumpLength = prefixes + EntryJumpBytes;
        if (before.Jump is not null || site.Jump is not null || site.IsHalfWritten)
        {
            site.IsHalfWritten = !TryWriteSite(site.Address, bytes);
        }

        if (!site.IsHalfWritten)
        {
            _windowSitesFaulting += (site.Jump is null ? 1 : 0) - (before.Jump is null ? 1 : 0);
            _windowJumpsAimedAnew += before.Jump is not null && before.Entry != entry ? 1 : 0;
            return;
        }

        // Its first byte is #UD, or its page cannot be written: it faults either way and resumes in the trampoline.
        site.Jump = null;
        _windowSitesFaulting += before.Jump is null ? 0 : 1;
    }

    // Where the jump of a site can go: the trampoline, or a jump to it in the site's reach, the one it has if that will do.
    private ulong FindWindowEntry(WindowSite site, out int prefixes)
    {
        var entry = 0UL;
        prefixes = 0;
        if (LeansOnWritableCode(site))
        {
            return 0;
        }

        var windows = JumpWindows(site.Address, site.Original.Length);
        if (site.Wanted is not null)
        {
            // The site below counts on the opcode in the first byte.
            windows.RemoveAll(static window => window.Prefixes != 0);
        }

        foreach (var known in (ReadOnlySpan<ulong>)[site.Trampoline, site.Entry])
        {
            foreach (var (low, high, prefixCount) in windows)
            {
                if (entry == 0 && known >= low && known < high && site.HasWanted(known))
                {
                    (entry, prefixes) = (known, prefixCount);
                }
            }
        }

        foreach (var (low, high, prefixCount) in windows)
        {
            if (entry != 0)
            {
                break;
            }

            entry = TakeWindowEntry(site, low, high);
            prefixes = prefixCount;
        }

        return entry;
    }

    // A jump to the site's trampoline somewhere in [low, high), where the site's own jump can go.
    private ulong TakeWindowEntry(WindowSite site, ulong low, ulong high)
    {
        var size = Distance(low, site.Trampoline) <= JumpReach && Distance(high, site.Trampoline) <= JumpReach
            ? EntryJumpBytes
            : FarJumpBytes;
        var entry = 0UL;
        if (site.Wanted is not { Length: > 0 } chosen)
        {
            entry = TakeWindowCode(low, high, size, site.Address);
        }
        else
        {
            // One address in every step has the wanted bytes. From the trampoline on, where there may be room already.
            var step = 1UL << (8 * chosen.Length);
            Span<byte> wanted = stackalloc byte[8];
            wanted.Clear();
            chosen.CopyTo(wanted);
            var first = unchecked(site.Address + EntryJumpBytes + BinaryPrimitives.ReadUInt64LittleEndian(wanted)) & (step - 1);
            var start = Math.Clamp(site.Trampoline, low, high - 1) & ~(step - 1) | first;
            for (var index = 0UL; index < WantedEntryAttempts && entry == 0; index++)
            {
                var candidate = unchecked(index % 2 == 0 ? start + index / 2 * step : start - (index + 1) / 2 * step);
                entry = candidate >= low && candidate < high ? TakeWindowCode(candidate, candidate + 1, size, site.Address) : 0;
            }
        }

        return entry != 0 && TryWriteWindowCode(entry, JumpBytes(entry, site.Trampoline, size)) ? entry : 0;
    }

    private const ulong WantedEntryAttempts = 512;

    /// <summary>
    /// Gives a short site whose jump finds nothing free in its reach something to reach: the instruction behind it is
    /// moved into a trampoline, and the jump that takes its place has the bytes the site's jump needs. Under
    /// ImportStubPatchGate, outside ChangeGuestCode.
    /// </summary>
    private void TryMakeRoom(WindowSite site, int depth = 2)
    {
        var length = site.Original.Length;
        if (site.Jump is not null || length is < 2 or >= EntryJumpBytes || LeansOnWritableCode(site) || site.RoomAttempts++ >= 2)
        {
            return;
        }

        // The site's displacement: its own bytes, the opcode of the jump behind it, the low bytes of that one's, and
        // where the instruction there is too short for those, what stands behind it.
        var next = site.Address + (ulong)length;
        if (!TryGetNeighbour(site, next, out var neighbour, out var isNew))
        {
            return;
        }

        var tail = new byte[4 - length];
        var chosen = Math.Min(tail.Length, neighbour.Original.Length - 1);
        var fixedTail = new byte[tail.Length - chosen];
        if (fixedTail.Length != 0 && !TryReadExecutableBytes(next + 1 + (ulong)chosen, fixedTail))
        {
            return;
        }

        fixedTail.CopyTo(tail, chosen);

        // Best is a choice that gives both somewhere to go: the first round. One for the site alone will do where the
        // neighbour can have room made for it in turn.
        var before = (neighbour.Wanted, neighbour.Entry);
        var choices = chosen == 0 ? 1 : 256;
        var found = false;
        neighbour.Wanted = [];
        // What the neighbour can reach whatever the choice. It may be all there is: the choice below has to find it again.
        var reach = FindWindowEntry(neighbour, out _);
        for (var choice = reach != 0 ? 0 : choices; choice < choices * depth && !found; choice++)
        {
            // The highest byte decides where it goes: first below the site, near to far, then above it. A byte between
            // that and the opcode is as good as any other.
            tail.AsSpan(0, chosen).Fill(0x40);
            if (chosen != 0)
            {
                tail[chosen - 1] = (byte)~choice;
            }

            neighbour.Wanted = tail[..chosen];
            neighbour.Entry = choice < choices ? reach : before.Entry;
            if (choice < choices && (neighbour.Entry = FindWindowEntry(neighbour, out _)) == 0)
            {
                continue;
            }

            uint displacement = 0xE9u << (8 * (length - 1));
            for (var index = 0; index < tail.Length; index++)
            {
                displacement |= (uint)tail[index] << (8 * (length + index));
            }

            var low = unchecked(site.Address + EntryJumpBytes + (ulong)(long)(int)displacement);
            site.Entry = TakeWindowEntry(site, low, unchecked(low + (1UL << (8 * (length - 1)))));
            found = site.Entry != 0;
        }

        if (!found)
        {
            (neighbour.Wanted, neighbour.Entry) = before;
            return;
        }

        _windowJumpsAimedAnew += neighbour.Jump is not null && neighbour.Entry != before.Entry ? 1 : 0;
        if (isNew)
        {
            // From here a fault at the instruction resumes in its trampoline.
            _windowSites[next] = neighbour;
            _windowSitesFaulting++;
            _windowSitesMoved++;
            _patchedHotSites[next] = (nint)neighbour.Trampoline;
        }

        ChangeGuestCode(next, null);
        if (neighbour.Jump is null && depth > 1)
        {
            TryMakeRoom(neighbour, depth - 1);
        }

        if (neighbour.Jump is null && neighbour.IsMoved && !neighbour.IsHalfWritten)
        {
            // It stands as it was and never faults by itself.
            ForgetWindowSite(neighbour);
        }
    }

    // The instruction behind a site as a site: the one it is, or a new one that is not known to anybody yet.
    private bool TryGetNeighbour(WindowSite site, ulong next, [NotNullWhen(true)] out WindowSite? neighbour, out bool isNew)
    {
        isNew = false;
        if (_windowSites.TryGetValue(next, out neighbour))
        {
            return StandsAsWritten(neighbour);
        }

        // Behind a jump may be anything, and what was rewritten for another reason stays as that left it.
        if (_patchedHotSites.ContainsKey(next) || !TryReadFaultingInstruction(site.Address, out var instruction) || instruction.Length != site.Original.Length ||
            instruction.FlowControl is not (FlowControl.Next or FlowControl.IndirectCall) || !TryReadFaultingInstruction(next, out var behind))
        {
            return false;
        }

        isNew = true;
        return TryBuildWindowSite(in behind, next, out neighbour, out _, moved: true);
    }

    private static bool StandsAsWritten(WindowSite site)
    {
        var bytes = new byte[site.Original.Length];
        return TryReadExecutableBytes(site.Address, bytes) &&
            (bytes.AsSpan().SequenceEqual(site.Jump ?? site.Original) || (site.IsHalfWritten && bytes[0] == InvalidOpcodeByte));
    }

    /// <summary>
    /// Whether the guest can write the bytes a short site's jump would lean on, as a JIT does. Nothing says when it does,
    /// and the jump would go wherever the new bytes point, so there such a site keeps its instruction and faults. What
    /// this cannot see: code the guest writes through a second mapping of the same memory, or makes writable later.
    /// The loader's trampolines are writable too, but hold instructions of the image that only the emulator moved.
    /// </summary>
    private static unsafe bool LeansOnWritableCode(WindowSite site)
    {
        return site.Original.Length < EntryJumpBytes &&
            (IsWritable(site.Address) || IsWritable(site.Address + (ulong)site.LongestJump - 1));

        static bool IsWritable(ulong address) =>
            !EmulatorCodeBlocks.Contains(address) &&
            VirtualQuery((void*)address, out var region, (nuint)sizeof(MEMORY_BASIC_INFORMATION64)) != 0 &&
            (region.Protect & 0xFF) is not (PAGE_EXECUTE or PAGE_EXECUTE_READ);
    }

    // Its trampoline stays: a thread may be in it.
    private void ForgetWindowSite(WindowSite site)
    {
        _windowSites.Remove(site.Address);
        _patchedHotSites.TryRemove(site.Address, out _);
        _windowSitesFaulting -= site.Jump is null ? 1 : 0;
        _windowSitesMoved -= site.IsMoved ? 1 : 0;
        if (!site.IsMoved && _windowSitesForgotten++ == 0)
        {
            Console.Error.WriteLine(
                $"[LOADER][INFO] Blocked window: the code at 0x{site.Address:X16} was replaced since its access was rewritten; it is translated again.");
        }
    }

    // Guest code as the guest wrote it, without the jumps of sites. Called under ImportStubPatchGate.
    private bool TryReadGuestCode(ulong address, byte[] buffer)
    {
        if (!TryReadExecutableBytes(address, buffer))
        {
            return false;
        }

        for (var offset = 0; offset < buffer.Length; offset++)
        {
            if (_windowSites.TryGetValue(address + (ulong)offset, out var site) && site.Jump is { } jump)
            {
                var length = Math.Min(jump.Length, buffer.Length - offset);
                if (buffer.AsSpan(offset, length).SequenceEqual(jump.AsSpan(0, length)))
                {
                    site.Original.AsSpan(0, length).CopyTo(buffer.AsSpan(offset));
                }
            }
        }

        return true;
    }

    /// <summary>
    /// A string instruction walked over an edge of the window. The registers say how far it got, so its pointers get
    /// their guest values back and the lookup starts again from there.
    /// </summary>
    private unsafe WindowFault RestartWindowString(WindowTrampoline trampoline, void* context, ulong rip, ulong native)
    {
        if (trampoline.Restart == 0 || rip != trampoline.Access)
        {
            return RefuseWindowAccess(trampoline.Site, native, "one access crosses an edge of the window");
        }

        var moved = false;
        foreach (var (pointer, complement) in trampoline.Pointers)
        {
            var pointerOffset = GprContextOffset(pointer);
            var value = ReadCtxU64(context, pointerOffset);
            var guest = unchecked(value + ReadCtxU64(context, GprContextOffset(complement)) + 1);
            // It has to stand on the other side now; a pointer that does not means one element crosses the edge.
            moved |= GuestAddressWindow.Contains(guest) != (guest != value);
            WriteCtxU64(context, pointerOffset, guest);
        }

        if (!moved)
        {
            return RefuseWindowAccess(trampoline.Site, native, "one element of a string crosses an edge of the window");
        }

        WriteCtxU64(context, CTX_RIP, trampoline.Restart);
        return WindowFault.Resumed;
    }

    /// <summary>
    /// A fault in a trampoline that is the guest's own to handle: gives the thread the registers it had at the site, as if
    /// the instruction there had faulted. Refuses where a register's value is gone, and at every instruction but the
    /// guest's: those only touch the stack, and how far they got is not known.
    /// </summary>
    private unsafe bool TryLeaveWindowTrampoline(WindowTrampoline trampoline, void* context, ref ulong rip, ref ulong rsp)
    {
        var reason =
            trampoline.LosesVectors ? "a gather's trampoline uses vector registers" :
            rip != trampoline.Access ? $"it is {rip - trampoline.Start} bytes into the trampoline, beside the guest's instruction" :
            trampoline.Lost != 0 ? $"its trampoline does not have the values of {RegisterNames(trampoline.Lost)}, which the code behind the access " +
                "does not need; it was rewritten before the guest installed its handler" :
            null;
        if (reason is not null)
        {
            RefuseGuestSignal($"the fault is one of the access at 0x{trampoline.Site:X16}, rewritten for the host's blocked window, and {reason}", rip);
            return false;
        }

        foreach (var (pointer, complement) in trampoline.Pointers)
        {
            WriteCtxU64(context, GprContextOffset(pointer),
                unchecked(ReadCtxU64(context, GprContextOffset(pointer)) + ReadCtxU64(context, GprContextOffset(complement)) + 1));
        }

        for (var index = 0; index < trampoline.Slots.Length; index++)
        {
            WriteCtxU64(context, GprContextOffset(trampoline.Slots[index]), ((ulong*)rsp)[index]);
        }

        rsp += (ulong)trampoline.Frame;
        rip = trampoline.Site;
        WriteCtxU64(context, CTX_RSP, rsp);
        WriteCtxU64(context, CTX_RIP, rip);
        return true;
    }

    private static string RegisterNames(ushort registers)
    {
        var names = new List<string>();
        for (var number = 0; number < 16; number++)
        {
            if ((registers & (1 << number)) != 0)
            {
                names.Add((Register.RAX + number).ToString());
            }
        }

        return string.Join(", ", names);
    }

    private static int GprContextOffset(Register register) => CTX_RAX + 8 * (register - Register.RAX);

    private int _windowRefusals;

    private WindowFault RefuseWindowAccess(ulong rip, ulong address, string reason)
    {
        if (Interlocked.Increment(ref _windowRefusals) <= 8)
        {
            Console.Error.WriteLine(
                $"[LOADER][FATAL] Guest access to 0x{address:X} in the host's blocked window cannot be translated at 0x{rip:X16}: {reason}.");
        }

        return WindowFault.Refused;
    }

    // Trampolines are looked up only by faults inside them that no page watch explains.
    private WindowTrampoline? FindWindowTrampoline(ulong rip)
    {
        lock (ImportStubPatchGate)
        {
            if (FindWindowCodeBlock(rip) is not { } block)
            {
                return null;
            }

            var next = FirstAbove(block.Trampolines, static trampoline => trampoline.Start, rip);
            return next > 0 && rip < block.Trampolines[next - 1].End ? block.Trampolines[next - 1] : null;
        }
    }

    private WindowCodeBlock? FindWindowCodeBlock(ulong address)
    {
        return Find(_windowCodeBlocks) ?? Find(_windowNarrowBlocks);

        WindowCodeBlock? Find(List<WindowCodeBlock> blocks)
        {
            var next = FirstAbove(blocks, static block => block.Address, address);
            return next > 0 && address - blocks[next - 1].Address < (ulong)blocks[next - 1].Size ? blocks[next - 1] : null;
        }
    }

    // The first index whose address lies above the given one.
    private static int FirstAbove<T>(List<T> ordered, Func<T, ulong> addressOf, ulong address)
    {
        var (low, high) = (0, ordered.Count);
        while (low < high)
        {
            var middle = (low + high) / 2;
            (low, high) = addressOf(ordered[middle]) > address ? (low, middle) : (middle + 1, high);
        }

        return low;
    }

    private bool TryFindWindowTrampoline(ulong rip, out ulong site)
    {
        site = FindWindowTrampoline(rip)?.Site ?? 0;
        return site != 0;
    }

    // Builds and places the trampoline of a site, where the site's jump can go if there is room.
    private bool TryBuildWindowSite(in Instruction instruction, ulong rip, [NotNullWhen(true)] out WindowSite? site, out string refusal, bool moved = false)
    {
        site = null;
        var original = new byte[instruction.Length];
        if (!TryReadExecutableBytes(rip, original))
        {
            refusal = "the instruction cannot be read";
            return false;
        }

        var following = new byte[DeadRegisterScanBytes];
        var dead = TryReadGuestCode(instruction.NextIP, following)
            ? WindowAccessTrampoline.FindDeadRegisters(following, instruction.NextIP)
            : (ushort)0;
        refusal = string.Empty;
        // A guest that handles its own faults sees the registers of the ones at this site.
        var keepAll = KernelPosixCompatExports.TryGetSignalAction(GuestSigsegv, out _, out _);
        if (!(moved && WindowAccessTrampoline.TryBuildCopy(in instruction, out var body)) &&
            !WindowAccessTrampoline.TryBuild(in instruction, WindowAccessTrampoline.Table, dead, out body, out refusal, keepAll))
        {
            return false;
        }

        // The size does not depend on the address as long as the jump back is a rel32 one, which the placement sees
        // to. Encoded away from the site: next to it the encoder would shorten that jump.
        if (!TryEncodeWindowBody(body, rip ^ 0x1000_0000, out var code, out _))
        {
            refusal = "the trampoline cannot be encoded";
            return false;
        }

        var place = 0UL;
        foreach (var (low, high, _) in JumpWindows(rip, instruction.Length))
        {
            // At the far end of a jump's reach the trampoline itself could not jump back.
            if (place == 0 && Distance(low, rip) <= JumpReach && Distance(high, rip) <= JumpReach)
            {
                place = TakeWindowCode(low, high, code.Length, rip);
            }
        }

        if (place == 0)
        {
            place = TakeWindowCode(Below(rip), rip + JumpReach, code.Length, rip);
        }

        if (place == 0 || !TryEncodeWindowBody(body, place, out var placed, out var offsets) || placed.Length != code.Length ||
            !TryWriteWindowCode(place, placed))
        {
            refusal = "no memory for the trampoline within reach";
            return false;
        }

        var strings = body.RestartIndex >= 0;
        var trampolines = FindWindowCodeBlock(place)!.Trampolines;
        trampolines.Insert(FirstAbove(trampolines, static trampoline => trampoline.Start, place), new WindowTrampoline
        {
            Site = rip,
            Start = place,
            End = place + (ulong)placed.Length,
            Restart = strings ? place + offsets[body.RestartIndex] : 0,
            // A moved instruction is the first of its trampoline.
            Access = place + offsets[Math.Max(body.AccessIndex, 0)],
            Pointers = [.. body.Pointers],
            Frame = body.Frame,
            Slots = [.. body.Slots],
            Lost = body.Lost,
            LosesVectors = body.LosesVectors,
        });
        site = new WindowSite { Address = rip, Original = original, Trampoline = place, IsMoved = moved };
        return true;
    }

    private static bool TryEncodeWindowBody(WindowAccessTrampoline.Body body, ulong address, out byte[] code, out uint[] offsets)
    {
        var writer = new StubCodeWriter();
        var block = new InstructionBlock(writer, body.Code, address);
        if (!BlockEncoder.TryEncode(64, block, out _, out var result, BlockEncoderOptions.ReturnNewInstructionOffsets))
        {
            code = [];
            offsets = [];
            return false;
        }

        code = [.. writer.Bytes];
        offsets = result.NewInstructionOffsets;
        return true;
    }

    // A jump to anywhere: through the eight bytes behind it.
    private const int FarJumpBytes = 14;

    private static byte[] JumpBytes(ulong from, ulong to, int size = EntryJumpBytes)
    {
        var bytes = new byte[size];
        if (size == FarJumpBytes)
        {
            (bytes[0], bytes[1]) = (0xFF, 0x25);
            BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(6), to);
            return bytes;
        }

        bytes[0] = 0xE9;
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(1), checked((int)unchecked((long)(to - from - EntryJumpBytes))));
        return bytes;
    }

    // The bytes a site's jump puts over its instruction. Where the jump is longer, what stands behind the instruction
    // is the rest of it: the placement chose the entry by that.
    private static byte[] SiteJump(ulong rip, int length, ulong entry, int prefixes)
    {
        var jump = new byte[Math.Max(length, prefixes + EntryJumpBytes)];
        jump.AsSpan().Fill(0x90);
        jump.AsSpan(0, prefixes).Fill(IdlePrefix);
        JumpBytes(rip + (ulong)prefixes, entry).CopyTo(jump.AsSpan(prefixes));
        return jump[..length];
    }

    // A rel32 jump's reach, less what both ends of a trampoline can add to a distance.
    private const ulong JumpReach = 0x7FFF_0000UL;

    private static ulong Distance(ulong left, ulong right) => left > right ? left - right : right - left;

    private static ulong Below(ulong address) => address > JumpReach + 0x10000 ? address - JumpReach : 0x10000;

    // The prefix a jump can carry without meaning anything: it moves the displacement one byte on.
    private const byte IdlePrefix = 0x2E;

    // Where a jump written over length bytes at rip can go, best first. The displacement's bytes past the site are
    // the code behind it, so a short site leaves a choice only in the low ones.
    private static List<(ulong Low, ulong High, int Prefixes)> JumpWindows(ulong rip, int length)
    {
        if (length >= EntryJumpBytes)
        {
            return [(Below(rip), rip + JumpReach, 0)];
        }

        var windows = new List<(ulong, ulong, int)>();
        var behind = new byte[4];
        if (!TryReadExecutableBytes(rip + (ulong)length, behind))
        {
            return windows;
        }

        for (var prefixCount = 0; prefixCount < length; prefixCount++)
        {
            var free = length - prefixCount - 1;
            uint fixedPart = 0;
            for (var index = free; index < 4; index++)
            {
                fixedPart |= (uint)behind[index - free] << (8 * index);
            }

            var target = unchecked(rip + (ulong)(prefixCount + EntryJumpBytes) + (ulong)(long)(int)fixedPart);
            windows.Add((target, unchecked(target + (1UL << (8 * free))), prefixCount));
        }

        return windows;
    }

    private static bool InApplicationArea(ulong address) =>
        address >= GuestAddressWindow.Start && address < SharpEmu.HLE.GuestMemoryLayout.ShiftedUserAreaEnd;

    // size bytes of trampoline memory starting in [low, high), from a block that has room or a new one. New ones stay
    // out of the application area, where a title may map later, unless the site itself is there.
    private unsafe ulong TakeWindowCode(ulong low, ulong high, int size, ulong rip)
    {
        if (low < 0x10000 || low >= high || high >= 0x7FFF_0000_0000UL)
        {
            return 0;
        }

        var wide = high - low > 0x1000_0000;
        var narrow = high - low <= 0x10000;
        if (wide && _windowWideBlock is { } recent && recent.Address < high && recent.Address + (ulong)recent.Size > low &&
            recent.Take(low, high, size) is var again && again != 0)
        {
            return again;
        }

        if (TakeFrom(_windowCodeBlocks) is var taken && taken != 0)
        {
            return taken;
        }

        if (narrow && TakeFrom(_windowNarrowBlocks) is var little && little != 0)
        {
            return little;
        }

        WindowCodeBlock? added = null;
        if (wide && low < rip && high > rip)
        {
            var memory = (ulong)TryAllocateNear(rip, WindowBlockBytes);
            if (memory != 0)
            {
                added = new WindowCodeBlock(memory, WindowBlockBytes);
            }
        }

        if (added is null && (!InApplicationArea(low) || InApplicationArea(rip)))
        {
            var bytes = narrow ? WindowNarrowBlockBytes : WindowBlockBytes;
            var step = narrow ? (ulong)WindowNarrowBlockBytes : wide ? 0x1000_0000UL : 0x10_0000UL;
            for (var candidate = low & ~(ulong)(WindowNarrowBlockBytes - 1); candidate < high && added is null; candidate += step)
            {
                var memory = (ulong)VirtualAlloc((void*)candidate, (nuint)bytes, 12288u, 64u);
                if (memory == candidate)
                {
                    added = new WindowCodeBlock(memory, bytes);
                }
                else if (memory != 0)
                {
                    // The host takes the address for a hint.
                    VirtualFree((void*)memory, 0u, 32768u);
                }
            }
        }

        if (added is null)
        {
            return 0;
        }

        // Only TryWriteWindowCode writes to it from here: threads run what is in it.
        new Span<byte>((void*)added.Address, added.Size).Fill(0xCC);
        uint previousProtection = 0;
        VirtualProtect((void*)added.Address, (nuint)added.Size, PAGE_EXECUTE_READ, &previousProtection);
        var blocks = added.Size == WindowBlockBytes ? _windowCodeBlocks : _windowNarrowBlocks;
        blocks.Insert(FirstAbove(blocks, static block => block.Address, added.Address), added);
        _windowCodeBytes += added.Size;
        if (wide)
        {
            _windowWideBlock = added;
        }

        return added.Take(low, high, size);

        ulong TakeFrom(List<WindowCodeBlock> blocks)
        {
            for (var index = Math.Max(FirstAbove(blocks, static block => block.Address, low) - 1, 0); index < blocks.Count && blocks[index].Address < high; index++)
            {
                var block = blocks[index];
                if (block.Address + (ulong)block.Size > low && block.Take(low, high, size) is var place && place != 0)
                {
                    _windowWideBlock = wide ? block : _windowWideBlock;
                    return place;
                }
            }

            return 0;
        }
    }

    // Trampolines next to this one may be running.
    private static unsafe bool TryWriteWindowCode(ulong address, ReadOnlySpan<byte> code) =>
        HostMemory.WriteCode((void*)address, code);

    private void NoteWindowSite(WindowSite site, ulong address, in Instruction instruction)
    {
        if (site.Jump is null)
        {
            if (_windowSitesFaulting <= 8)
            {
                var reason = LeansOnWritableCode(site) ? "the guest can write the bytes its jump would lean on" : "nothing its jump reaches is free";
                Console.Error.WriteLine(
                    $"[LOADER][WARN] Blocked window: {instruction.Mnemonic} at 0x{site.Address:X16} ({instruction.Length} bytes) cannot be rewritten, {reason}; it faults on every access.");
            }

            return;
        }

        var count = _windowSites.Count - _windowSitesFaulting - _windowSitesMoved;
        if (count == 1)
        {
            Console.Error.WriteLine(
                $"[LOADER][INFO] Blocked window: the guest uses 0x{address:X}, which this host cannot map; its bytes are at +0x{GuestAddressWindow.TwinOffset:X} and " +
                $"each access site is rewritten on its first use ({instruction.Mnemonic} at 0x{site.Address:X16}).");
        }
        else if (BitOperations.IsPow2(count) && count >= 16)
        {
            Console.Error.WriteLine(
                $"[LOADER][INFO] Blocked window: {count} access sites rewritten, {_windowSitesFaulting} keep faulting ({_windowSiteSlowFaults} faults), {_windowJumpsAimedAnew} jumps aimed anew, {_windowSitesMoved} instructions beside them moved, " +
                $"{_windowCodeBytes / 1024} KiB of trampolines in {_windowCodeBlocks.Count + _windowNarrowBlocks.Count} blocks.");
        }
    }

    private void NoteSlowWindowFault(WindowSite site)
    {
        site.SlowFaults++;
        if (++_windowSiteSlowFaults >= 1024 && BitOperations.IsPow2(_windowSiteSlowFaults))
        {
            var worst = _windowSites.Values.Where(candidate => candidate.SlowFaults != 0).OrderByDescending(candidate => candidate.SlowFaults).Take(4)
                .Select(candidate => $"0x{candidate.Address:X16} ({Convert.ToHexString(candidate.Original)}) {candidate.SlowFaults}");
            Console.Error.WriteLine(
                $"[LOADER][WARN] Blocked window: {_windowSiteSlowFaults} accesses took the slow path at {_windowSitesFaulting} sites that could not be rewritten, most at {string.Join(", ", worst)}.");
        }
    }
}
