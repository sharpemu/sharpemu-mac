// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Threading;

namespace SharpEmu.HLE.GpuMemory;

/// <summary>
/// Catches the instruction that writes one slot of a guest structure, when no managed
/// hook can see it because the store is native guest code. The page holding the slot is
/// write-protected through <see cref="PageGuard"/>; the resulting fault names the guest
/// RIP, and the watch is then released so the store lands and the run continues. A timer
/// re-arms it, so the trap keeps catching without single-stepping.
///
/// The slot is named by its offset inside an aligned block, not by its address: the block
/// moves with the title's allocation order and cannot be known before the run. Blocks are
/// adopted by the shape of their mapping, which is how a title's pool allocations are
/// recognised — <c>SHARPEMU_TRAP_BLOCK_BYTES</c> long (64 KiB) and mapped with
/// <c>SHARPEMU_TRAP_PROTECTION</c> (0xF2, read/write and GPU-visible).
///
/// Off unless <c>SHARPEMU_TRAP_SLOT=&lt;hex offset&gt;</c>.
/// </summary>
public static class GuestSlotTrap
{
    private const int MaxBlocks = 1024;
    private const int MaxReports = 64;

    // How long a released page stays writable before the trap takes it back. Long enough
    // that the faulting store and the handful that follow it make progress, short enough
    // that the trap is armed again well inside one frame.
    private static readonly TimeSpan RearmDelay = TimeSpan.FromMilliseconds(2);

    // SHARPEMU_TRAP_ADDRESS=<hex>: watch one known guest address instead of a slot of the
    // pool blocks. Its block is adopted at the first submission boundary after the address
    // is mapped, whatever the mapping's shape, and the slot is the address's offset in the
    // block unless SHARPEMU_TRAP_SLOT names one.
    private static readonly ulong FixedAddress = Parse("SHARPEMU_TRAP_ADDRESS");
    private static readonly ulong SlotMask = ParseOr("SHARPEMU_TRAP_SLOT_MASK", 0xFFFF);
    private static readonly ulong SlotOffset =
        ParseOr("SHARPEMU_TRAP_SLOT", FixedAddress & SlotMask);
    private static readonly ulong BlockBytes = ParseOr("SHARPEMU_TRAP_BLOCK_BYTES", 0x10000);
    private static readonly ulong Protection = ParseOr("SHARPEMU_TRAP_PROTECTION", 0xF2);
    private static readonly ulong SlotBytes = ParseOr("SHARPEMU_TRAP_SLOT_BYTES", 8);

    // SHARPEMU_TRAP_BAND_HI: adopt only mappings whose top 32 address bits match. Without
    // it the first blocks of the right shape take every slot, and a title maps hundreds
    // before the one that matters: the band is what points the trap at the right heap.
    private static readonly ulong BandHigh = Parse("SHARPEMU_TRAP_BAND_HI");

    // SHARPEMU_TRAP_VALUE: report only the faults that are about to store this value, as
    // told by the registers. The slot's legitimate traffic is the allocator pushing and
    // popping pointers; one value among them is the corruption, and without this filter it
    // is one line in thousands.
    private static readonly ulong TrapValue = Parse("SHARPEMU_TRAP_VALUE");

    // SHARPEMU_TRAP_PAGE_GUARD=0 adopts the blocks without write-protecting anything. A
    // page the CPU cannot write without faulting costs a signal per write, and a title
    // that maps a hundred and fifty pool blocks writes them constantly: the first run that
    // armed them all stalled the guest's own clock at 27 seconds. Watching the slots from
    // a submission boundary costs a few bytes per commit and does not perturb the run, so
    // the two halves are separable.
    private static readonly bool PageGuardEnabled =
        !string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_TRAP_PAGE_GUARD"), "0", StringComparison.Ordinal);

    // SHARPEMU_TRAP_UNIQUE_RIP=1: report each storing instruction once. A slot that a loop
    // rewrites every frame otherwise spends every report on the same store.
    private static readonly bool UniqueRips =
        string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_TRAP_UNIQUE_RIP"), "1", StringComparison.Ordinal);

    // SHARPEMU_TRAP_SINGLE_STEP=1: a write fault on a watched page runs its instruction alone (the trap flag) and the
    // page is protected again the moment that instruction retires, instead of after RearmDelay, so a page the title
    // writes constantly still has every store to the slot reported. Rosetta 2 delivers the step as SIGTRAP
    // (PosixFaultBridge). Stores other threads make to the page during that one instruction go unseen.
    private static readonly bool SingleStep =
        string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_TRAP_SINGLE_STEP"), "1", StringComparison.Ordinal);

    // The block this thread released and is single-stepping through, plus one; zero when none.
    [ThreadStatic]
    private static int _steppingBlock;

    // What the stepped instruction is judged by: the slot's bytes before it ran, and the machine state of its fault. A
    // fault names the first byte the store touched, so a 16- or 32-byte store (or a copy loop) that starts below the
    // slot and covers it never "hits" the slot by address; comparing the slot across the one instruction catches it.
    [ThreadStatic]
    private static byte[]? _stepBefore;

    [ThreadStatic]
    private static ulong[]? _stepRegisters;

    [ThreadStatic]
    private static ulong _stepRip;

    [ThreadStatic]
    private static ulong _stepFault;

    private static long _stepChanges;
    private static long _unattributedChanges;

    /// <summary>True when the fault just resolved released a watched page for one instruction: the signal handler
    /// sets the trap flag so <see cref="TryCompleteSingleStep"/> runs when it retires.</summary>
    public static bool SingleStepRequested => _steppingBlock != 0;

    /// <summary>Handles the single step after a released store: reports the instruction when it changed the slot,
    /// then protects its page again. False when this thread was not stepping for the trap, in which case the trap
    /// belongs to someone else.</summary>
    public static bool TryCompleteSingleStep()
    {
        var block = _steppingBlock;
        if (block == 0)
        {
            return false;
        }

        _steppingBlock = 0;
        Interlocked.Increment(ref _stepsCompleted);
        ReportIfStepChangedSlot(block - 1);
        ArmBlock(block - 1);
        return true;
    }

    private static unsafe void SnapshotSlotBeforeStep(int index)
    {
        var slot = Volatile.Read(ref BlockBases[index]) + SlotOffset;
        var before = _stepBefore ??= new byte[WatchedBytes];
        new ReadOnlySpan<byte>((void*)slot, before.Length).CopyTo(before);
        var context = GuestFaultContext.Capture();
        _stepRip = context.IsValid ? context.Rip : 0;
        var registers = _stepRegisters ??= new ulong[GuestFaultContext.RegisterNames.Length];
        if (context.IsValid && context.Registers is { } published)
        {
            published.AsSpan(0, Math.Min(published.Length, registers.Length)).CopyTo(registers);
        }
        else
        {
            registers.AsSpan().Clear();
        }
    }

    private static unsafe void ReportIfStepChangedSlot(int index)
    {
        if (_stepBefore is not { } before)
        {
            return;
        }

        var slot = Volatile.Read(ref BlockBases[index]) + SlotOffset;
        var after = new ReadOnlySpan<byte>((void*)slot, before.Length);
        if (after.SequenceEqual(before))
        {
            return;
        }

        RememberSlot(after);
        var count = Interlocked.Increment(ref _stepChanges);
        if (count > MaxReports)
        {
            return;
        }

        var context = new GuestFaultContext.Snapshot(_stepRip, _stepRegisters, _stepRip != 0);
        Console.Error.WriteLine(
            $"[LOADER][WARN] slot_trap CHANGED slot=0x{slot:X16} {Convert.ToHexString(before)} -> " +
            $"{Convert.ToHexString(after)} by rip=0x{_stepRip:X16} (fault 0x{_stepFault:X16}) code={context.DescribeCode()}");
        Console.Error.WriteLine($"[LOADER][WARN] slot_trap registers {context.DescribeRegisters()}");
        Console.Error.WriteLine($"[LOADER][WARN] slot_trap stack {DescribeStack(_stepRegisters)}");
        Console.Error.Flush();
    }

    // How many bytes from the slot a step is judged by.
    private static int WatchedBytes => (int)Math.Clamp(SlotBytes, 1UL, 64UL);

    // The slot's last value the trap accounted for, so the guard thread can tell a change no trapped store made (a
    // store from another thread while a page was released, a host-side write, or the GPU).
    private static readonly byte[] LastSeen = new byte[64];
    private static int _lastSeenValid;

    private static void RememberSlot(ReadOnlySpan<byte> value)
    {
        lock (LastSeen)
        {
            value.CopyTo(LastSeen);
            _lastSeenValid = 1;
        }
    }

    private static unsafe void CheckUnattributedChange()
    {
        // A step in flight accounts for its own change when it retires.
        if (Volatile.Read(ref _blockCount) == 0 || Volatile.Read(ref BlockBases[0]) is not (var baseAddress and not 0) ||
            Interlocked.Read(ref _stepsStarted) != Interlocked.Read(ref _stepsCompleted))
        {
            return;
        }

        var current = new ReadOnlySpan<byte>((void*)(baseAddress + SlotOffset), WatchedBytes);
        lock (LastSeen)
        {
            var seen = LastSeen.AsSpan(0, current.Length);
            if (_lastSeenValid != 0 && current.SequenceEqual(seen))
            {
                return;
            }

            var first = _lastSeenValid == 0;
            var previous = Convert.ToHexString(seen);
            current.CopyTo(seen);
            _lastSeenValid = 1;
            if (!first && Interlocked.Increment(ref _unattributedChanges) <= MaxReports)
            {
                Console.Error.WriteLine(
                    $"[LOADER][WARN] slot_trap changed WITHOUT a trapped store: slot=0x{baseAddress + SlotOffset:X16} " +
                    $"{previous} -> {Convert.ToHexString(current)} (steps={Interlocked.Read(ref _stepsStarted)})");
            }
        }
    }

    // The call chain of a guest store: the qwords in up to StackScanBytes above RSP that are return addresses into the
    // main executable's code (the bytes before them are a call). This runs in a signal handler, where a fault is fatal,
    // so the stack is copied with mach_vm_read_overwrite (which fails instead of faulting on a page that is unmapped
    // or not readable, like the guard above a thread's top frame), and only values inside the main executable's text
    // segment, which is mapped whole, are tested for a call before them.
    private const ulong StackScanBytes = 0x4000;

    [ThreadStatic]
    private static byte[]? _stackCopy;
    private const ulong MainCodeStart = 0x8_0000_0000UL;
    private const ulong MainCodeEnd = 0x8_08F6_0000UL;

    [System.Runtime.InteropServices.DllImport("libSystem.dylib", EntryPoint = "task_self_trap")]
    private static extern uint TaskSelfTrap();

    [System.Runtime.InteropServices.DllImport("libSystem.dylib", EntryPoint = "mach_vm_read_overwrite")]
    private static extern unsafe int MachVmReadOverwrite(uint task, ulong address, ulong size, void* data, ulong* outSize);

    // Copies what is readable of [address, address + destination.Length) page by page; the bytes copied.
    private static unsafe int SafeRead(ulong address, Span<byte> destination)
    {
        if (!OperatingSystem.IsMacOS())
        {
            return 0;
        }

        var task = TaskSelfTrap();
        var done = 0;
        while (done < destination.Length)
        {
            var at = address + (ulong)done;
            var chunk = (int)Math.Min((ulong)(destination.Length - done), ((at | (PageBytes - 1)) + 1) - at);
            ulong copied = 0;
            fixed (byte* target = destination[done..])
            {
                if (MachVmReadOverwrite(task, at, (ulong)chunk, target, &copied) != 0 || copied != (ulong)chunk)
                {
                    break;
                }
            }

            done += chunk;
        }

        return done;
    }

    private static unsafe bool FollowsACall(ulong returnAddress)
    {
        var code = (byte*)returnAddress;
        return code[-5] == 0xE8 || // call rel32
            (code[-2] == 0xFF && (code[-1] & 0x38) == 0x10) || // call r/m (register)
            (code[-3] == 0xFF && (code[-2] & 0x38) == 0x10) || // call [reg+disp8]
            (code[-6] == 0xFF && (code[-5] & 0x38) == 0x10) || // call [rip+disp32] / [reg+disp32]
            (code[-7] == 0xFF && (code[-6] & 0x38) == 0x10); // call [reg+index+disp32]
    }

    private static string DescribeStack(ulong[]? registers)
    {
        if (registers is null || registers.Length <= 4 || registers[4] < 0x10000)
        {
            return "<unavailable>";
        }

        var rsp = registers[4] & ~7UL;
        // Not stackalloc: the handler may run on a small alternate signal stack.
        var stack = _stackCopy ??= new byte[StackScanBytes];
        var read = SafeRead(rsp, stack) & ~7;
        var qwords = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ulong>(stack.AsSpan(0, read));
        var text = new System.Text.StringBuilder();
        for (var index = 0; index < qwords.Length; index++)
        {
            var value = qwords[index];
            if (value is >= MainCodeStart + 8 and < MainCodeEnd && FollowsACall(value))
            {
                text.Append(text.Length == 0 ? string.Empty : " ")
                    .Append("+0x").Append((index * 8).ToString("X")).Append("=0x").Append(value.ToString("X"));
            }
        }

        return text.Length == 0 ? $"<none in 0x{read:X} bytes>" : text.ToString();
    }

    private static readonly ulong[] ReportedRips = new ulong[MaxReports];
    private static int _fixedAdopted;

    private const ulong PageBytes = TrackerLayout.PageBytes;

    private static readonly ulong[] BlockBases = new ulong[MaxBlocks];
    private static readonly bool[] BlockArmed = new bool[MaxBlocks];
    private static int _blockCount;
    private static long _faults;
    private static long _armRefusals;
    private static long _stepsStarted;
    private static long _stepsCompleted;
    private static long _otherKindFaults;
    private static long _slotFaults;
    private static int _reports;
    private static long _rearmTicks;
    private static Timer? _rearmTimer;
    private static int _rearmPending;

    /// <summary>True while the trap is watching a slot.</summary>
    public static bool Armed => SlotOffset != 0 || SlotOffsetIsZeroButRequested || FixedAddress != 0;

    private static readonly bool SlotOffsetIsZeroButRequested =
        !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("SHARPEMU_TRAP_SLOT")) && SlotOffset == 0;

    /// <summary>How many faults the trap has taken on a watched page.</summary>
    public static long Faults => Interlocked.Read(ref _faults);

    /// <summary>How many of those faults were on the watched slot itself.</summary>
    public static long SlotFaults => Interlocked.Read(ref _slotFaults);

    /// <summary>The blocks the trap has adopted, for a caller that wants to watch them too.</summary>
    public static int CopyBlocks(Span<ulong> destination)
    {
        var count = Math.Min(Volatile.Read(ref _blockCount), destination.Length);
        for (var index = 0; index < count; index++)
        {
            destination[index] = Volatile.Read(ref BlockBases[index]);
        }

        return count;
    }

    /// <summary>The byte count of a trapped block.</summary>
    public static ulong BlockSize => BlockBytes;

    /// <summary>
    /// How many bytes from the slot a watcher that snapshots it should take. The slot's own
    /// neighbourhood by default: the whole block, times every adopted block, times every
    /// submission, is more copying than a diagnostic should cost, and a page-mate that
    /// changes is not the question being asked.
    /// </summary>
    public static ulong SnapshotBytes { get; } = ParseOr("SHARPEMU_TRAP_SNAPSHOT_BYTES", 64);

    /// <summary>The watched offset inside a block.</summary>
    public static ulong Slot => SlotOffset;

    /// <summary>The value being hunted, or zero when any change is interesting.</summary>
    public static ulong Value => TrapValue;

    /// <summary>
    /// The watched slot a guest range covers, if any. A producer that names its
    /// destination can be tested against every adopted slot as it records it, which is
    /// what lets a watcher keep the handful of entries that could explain a change
    /// instead of every binding a submission ever resolved.
    /// </summary>
    public static bool TryFindCoveredSlot(ulong address, ulong size, out ulong slot)
    {
        slot = 0;
        if (size == 0 || address > ulong.MaxValue - size)
        {
            return false;
        }

        var end = address + size;
        var count = Volatile.Read(ref _blockCount);
        for (var index = 0; index < count && index < MaxBlocks; index++)
        {
            var baseAddress = Volatile.Read(ref BlockBases[index]);
            if (baseAddress == 0)
            {
                continue;
            }

            var candidate = baseAddress + SlotOffset;
            if (candidate >= address && candidate < end)
            {
                slot = candidate;
                return true;
            }
        }

        return false;
    }

    /// <summary>Adopts a mapping whose shape matches the one the watched structure lives in.</summary>
    public static void OnDirectMapping(ulong mappedAddress, ulong length, int protection)
    {
        if (!Armed || FixedAddress != 0 || !MatchesShape(length, (ulong)protection, BlockBytes, Protection) ||
            !MatchesBand(mappedAddress, BandHigh))
        {
            return;
        }

        Adopt(mappedAddress);
    }

    private static void Adopt(ulong mappedAddress)
    {
        lock (BlockArmed)
        {
            var existing = Volatile.Read(ref _blockCount);
            for (var scan = 0; scan < existing && scan < MaxBlocks; scan++)
            {
                if (Volatile.Read(ref BlockBases[scan]) == mappedAddress)
                {
                    return;
                }
            }
        }

        var index = Interlocked.Increment(ref _blockCount) - 1;
        if (index >= MaxBlocks)
        {
            Interlocked.Decrement(ref _blockCount);
            return;
        }

        Volatile.Write(ref BlockBases[index], mappedAddress);
        if (index < 4 || !PageGuardEnabled)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] slot_trap adopted 0x{mappedAddress + SlotOffset:X16} " +
                $"(block 0x{mappedAddress:X16}+0x{BlockBytes:X}, slot 0x{SlotOffset:X}, " +
                $"page_guard={(PageGuardEnabled ? 1 : 0)}, block #{index})");
            Console.Error.Flush();
        }
        ArmBlock(index);
        EnsureRearmTimer();
        EnsureArmGuard();
    }

    // With SingleStep the trap's own bookkeeping says a page is armed until a store releases it, but the watch counts
    // are shared with the GPU page tracking, which can drop a watch with its own (a CPU write to a page the GPU used).
    // A page the trap holds that has become writable is then taken back every millisecond, and the first time says so.
    private static Thread? _armGuard;
    private static int _armGuardRestores;

    private static void EnsureArmGuard()
    {
        if (!SingleStep || _armGuard is not null)
        {
            return;
        }

        lock (BlockArmed)
        {
            if (_armGuard is not null)
            {
                return;
            }

            _armGuard = new Thread(() =>
            {
                var lastReport = Environment.TickCount64;
                var lastFaults = -1L;
                while (true)
                {
                    Thread.Sleep(1);
                    CheckUnattributedChange();
                    if (Environment.TickCount64 - lastReport >= 2000 && Faults != lastFaults)
                    {
                        lastReport = Environment.TickCount64;
                        lastFaults = Faults;
                        bool armed0;
                        lock (BlockArmed) armed0 = BlockArmed[0];
                        Console.Error.WriteLine(
                            $"[LOADER][INFO] slot_trap stats faults={Faults} slot_faults={SlotFaults} steps={Interlocked.Read(ref _stepsStarted)}/" +
                            $"{Interlocked.Read(ref _stepsCompleted)} armed0={armed0} restores={_armGuardRestores}");
                    }

                    var pages = GuestGpuMemoryHook.Current?.Pages;
                    if (pages is null)
                    {
                        continue;
                    }

                    var count = Volatile.Read(ref _blockCount);
                    for (var index = 0; index < count && index < MaxBlocks; index++)
                    {
                        var baseAddress = Volatile.Read(ref BlockBases[index]);
                        if (baseAddress == 0)
                        {
                            continue;
                        }

                        var page = PageOfSlot(baseAddress, SlotOffset);
                        lock (BlockArmed)
                        {
                            if (!BlockArmed[index] || !pages.Allows(page, FaultKind.Write))
                            {
                                continue;
                            }

                            pages.AddWatch(page, PageBytes, blockReads: false);
                        }

                        if (Interlocked.Increment(ref _armGuardRestores) is 1 or 100 or 10000)
                        {
                            Console.Error.WriteLine(
                                $"[LOADER][WARN] slot_trap page 0x{page:X16} was writable while armed; protected again " +
                                $"(restores={_armGuardRestores}).");
                        }
                    }
                }
            })
            { IsBackground = true, Name = "SharpEmu slot trap guard" };
            _armGuard.Start();
        }
    }

    /// <summary>
    /// Handles a fault on a watched page: reports the guest instruction when the access is
    /// the slot's own, then releases the page so the store lands. False when the trap does
    /// not own this address, in which case the usual recovery chain continues.
    /// </summary>
    public static bool TryHandleFault(FaultKind kind, ulong address)
    {
        if (!Armed)
        {
            return false;
        }

        var index = FindBlockOfPage(address);
        if (index < 0)
        {
            return false;
        }

        // The trap only takes writes away, so a fault on a page it holds is a store whatever the access type says:
        // under Rosetta 2 the page-fault error code is not always filled in, and a read-modify-write store then
        // classifies as a read.
        if (kind != FaultKind.Write)
        {
            bool armed;
            lock (BlockArmed) armed = BlockArmed[index];
            if (!armed)
            {
                return false;
            }

            if (Interlocked.Increment(ref _otherKindFaults) == 1)
            {
                Console.Error.WriteLine($"[LOADER][WARN] slot_trap took a {kind} fault on its page as a store (0x{address:X16}).");
            }
        }

        Interlocked.Increment(ref _faults);
        if (HitsSlot(address, SlotOffset, SlotMask, SlotBytes))
        {
            Interlocked.Increment(ref _slotFaults);
            Report(address);
        }

        // A page the trap is not holding faulted for another watcher, which must resolve it:
        // claiming it here would retry a store that can never land.
        if (!ReleaseBlock(index, rearmLater: !SingleStep))
        {
            return false;
        }

        if (SingleStep)
        {
            _stepFault = address;
            SnapshotSlotBeforeStep(index);
            _steppingBlock = index + 1;
            Interlocked.Increment(ref _stepsStarted);
        }

        return true;
    }

    /// <summary>Re-protects every page the trap released. Safe to call from any thread.</summary>
    public static void Rearm()
    {
        if (FixedAddress != 0 && Volatile.Read(ref _fixedAdopted) == 0 &&
            GuestGpuMemoryHook.Current?.Covers(FixedAddress, 1) == true &&
            Interlocked.Exchange(ref _fixedAdopted, 1) == 0)
        {
            Adopt(FixedAddress - SlotOffset);
        }

        if (!Armed || Interlocked.Exchange(ref _rearmPending, 0) == 0)
        {
            return;
        }

        // Taken back at once: a page left writable is a page whose writes the trap cannot
        // see, and the caller is a submission boundary, so this runs hundreds of times a
        // second without the trap ever having to single-step.


        var count = Volatile.Read(ref _blockCount);
        for (var index = 0; index < count && index < MaxBlocks; index++)
        {
            ArmBlock(index);
        }
    }

    private static void Report(ulong address)
    {
        var context = GuestFaultContext.Capture();
        // The value a store is about to write is in one of its registers. Reporting only
        // the faults that carry the watched value is what separates the corruption from
        // the allocator's own traffic through the same slot.
        var carries = TrapValue == 0 || context.CarriesValue(TrapValue);
        if (!carries || (UniqueRips && !FirstReportOf(context.Rip)) ||
            Interlocked.Increment(ref _reports) > MaxReports)
        {
            return;
        }

        Console.Error.WriteLine(
            $"[LOADER][WARN] slot_trap HIT dest=0x{address:X16} slot=0x{SlotOffset:X} " +
            $"rip=0x{context.Rip:X16} code={context.DescribeCode()}");
        Console.Error.WriteLine($"[LOADER][WARN] slot_trap registers {context.DescribeRegisters()}");
        Console.Error.WriteLine($"[LOADER][WARN] slot_trap stack {context.DescribeStackCodePointers()}");
        Console.Error.Flush();
    }

    private static bool FirstReportOf(ulong rip)
    {
        for (var index = 0; index < ReportedRips.Length; index++)
        {
            var seen = Interlocked.CompareExchange(ref ReportedRips[index], rip, 0);
            if (seen == 0)
            {
                return true;
            }

            if (seen == rip)
            {
                return false;
            }
        }

        return false;
    }

    /// <summary>True when an access touches the watched slot rather than merely its page.</summary>
    internal static bool HitsSlot(ulong address, ulong slot, ulong slotMask, ulong slotBytes)
    {
        var offset = address & slotMask;
        return offset >= slot && offset < slot + slotBytes;
    }

    /// <summary>True when an address is in the watched band, or when no band was given.</summary>
    internal static bool MatchesBand(ulong address, ulong bandHigh) =>
        bandHigh == 0 || (address >> 32) == bandHigh;

    /// <summary>True when a mapping has the shape the watched structure lives in.</summary>
    internal static bool MatchesShape(ulong length, ulong protection, ulong blockBytes, ulong wantedProtection) =>
        length == blockBytes && protection == wantedProtection;

    /// <summary>The page a block's watched slot lives on.</summary>
    internal static ulong PageOfSlot(ulong blockBase, ulong slot) => (blockBase + slot) & ~(PageBytes - 1);

    private static int FindBlockOfPage(ulong address)
    {
        var count = Volatile.Read(ref _blockCount);
        for (var index = 0; index < count && index < MaxBlocks; index++)
        {
            var baseAddress = Volatile.Read(ref BlockBases[index]);
            if (baseAddress == 0)
            {
                continue;
            }

            var page = PageOfSlot(baseAddress, SlotOffset);
            if (address >= page && address < page + PageBytes)
            {
                return index;
            }
        }

        return -1;
    }

    private static void ArmBlock(int index)
    {
        var pages = GuestGpuMemoryHook.Current?.Pages;
        var baseAddress = Volatile.Read(ref BlockBases[index]);
        if (pages is null || baseAddress == 0)
        {
            return;
        }

        var page = PageOfSlot(baseAddress, SlotOffset);
        lock (BlockArmed)
        {
            // Only take a page that nothing else is holding: the watch counts are shared,
            // and an unbalanced change of them is fatal.
            if (!PageGuardEnabled || BlockArmed[index] || !pages.Allows(page, FaultKind.Write))
            {
                if (PageGuardEnabled && !BlockArmed[index] && Interlocked.Increment(ref _armRefusals) is 1 or 10 or 100 or 1000)
                {
                    Console.Error.WriteLine(
                        $"[LOADER][WARN] slot_trap could not re-arm 0x{page:X16}: another watcher holds it (refusals={_armRefusals})");
                }

                return;
            }

            BlockArmed[index] = true;
            pages.AddWatch(page, PageBytes, blockReads: false);
        }
    }

    private static bool ReleaseBlock(int index, bool rearmLater = true)
    {
        var pages = GuestGpuMemoryHook.Current?.Pages;
        var baseAddress = Volatile.Read(ref BlockBases[index]);
        if (pages is null || baseAddress == 0)
        {
            return false;
        }

        var page = PageOfSlot(baseAddress, SlotOffset);
        lock (BlockArmed)
        {
            if (!BlockArmed[index])
            {
                return false;
            }

            BlockArmed[index] = false;
            // Someone else may have dropped the watch with the mapping it belonged to.
            if (!pages.Allows(page, FaultKind.Write))
            {
                pages.RemoveWatch(page, PageBytes, blockReads: false);
            }
        }
        if (rearmLater)
        {
            Volatile.Write(ref _rearmPending, 1);
            Volatile.Write(ref _rearmTicks, Environment.TickCount64);
        }

        return true;
    }

    private static void EnsureRearmTimer()
    {
        if (_rearmTimer is not null)
        {
            return;
        }

        _rearmTimer = new Timer(
            _ =>
            {
                if (Environment.TickCount64 - Volatile.Read(ref _rearmTicks) >= RearmDelay.TotalMilliseconds)
                {
                    Rearm();
                }
            },
            null,
            RearmDelay,
            RearmDelay);
    }

    private static ulong Parse(string name) => GuestWriteWatch.Parse(Environment.GetEnvironmentVariable(name));

    private static ulong ParseOr(string name, ulong fallback)
    {
        var value = Parse(name);
        return value != 0 ? value : fallback;
    }
}
