// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.Core.Loader;
using SharpEmu.Cpu.Translation;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;
using SharpEmu.HLE.Host;

namespace SharpEmu.Core.Cpu.Native;

/// <summary>
/// The translated guest code of one session: the shared translations, the runners that guest threads borrow, and the
/// addresses that stand for the emulator in guest code.
/// </summary>
/// <remarks>
/// On x64 an import stub jumps to emitted host code. Here it jumps to an address in a range that is reserved and never
/// readable. Reaching one ends the run, and the address says which import the guest called. Two more addresses there
/// take the places of the return stub and the context transfer stub, and some those of the host routines that emitted
/// x86-64 code calls. The addresses are the same in every session, because such code outlives one.
/// </remarks>
internal sealed unsafe class GuestTranslation : IDisposable
{
    private const int SlotBytes = 16;
    private const int SlotCount = 1 << 20;
    private const int FirstRoutineSlot = 2;
    private const int FirstImportSlot = 16;
    private const uint ExecutableProtections = HostMemory.PAGE_EXECUTE | HostMemory.PAGE_EXECUTE_READ |
        HostMemory.PAGE_EXECUTE_READWRITE;

    private static readonly TimeSpan CostInterval = TimeSpan.FromSeconds(2);
    private const int LoggedPlaces = 12;

    private static readonly ulong _slots = ReserveSlots();

    /// <summary>What emitted x86-64 code can call here, by the number of its address.</summary>
    private static readonly HostRuntimeFunction[] _routines =
        [HostRuntimeFunction.SwitchToThread, HostRuntimeFunction.GetCurrentThreadId, HostRuntimeFunction.SleepHundredNanoseconds];

    private readonly Timer? _costLog;
    private readonly GuestProfile? _profile;
    private TranslationCost _loggedCost;
    private readonly object _changeGate = new();
    private bool _disposed;
    private readonly ConcurrentBag<GuestRunner> _idle = [];

    [ThreadStatic]
    private static bool _isOrdered;

    public GuestTranslation()
    {
        // The setting belongs to a thread, so this one finds out for the others without changing itself.
        var hardware = false;
        var probe = new Thread(() => hardware = HardwareOrdering.TryEnable());
        probe.Start();
        probe.Join();
        Ordering = hardware ? MemoryOrdering.Hardware : MemoryOrdering.Barriers;
        var window = GuestAddressWindow.Enabled
            ? new MovedRange(GuestAddressWindow.Start, GuestAddressWindow.End, GuestAddressWindow.TwinOffset)
            : default;
        Code = new GuestCode(Read, Ordering, new GuestRange(_slots, _slots + (SlotCount * SlotBytes)), window);
        HostMemory.CodeChanged += Invalidate;
        if (Environment.GetEnvironmentVariable("SHARPEMU_LOG_TRANSLATION") == "1")
        {
            _costLog = new Timer(_ => LogCost(), null, CostInterval, CostInterval);
        }

        if (int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_GUEST_PROFILE"), out var seconds) && seconds > 0)
        {
            _profile = new GuestProfile(Code, TimeSpan.FromSeconds(seconds),
                static line => Console.Error.WriteLine($"[CPU][PROFILE] {line}"));
        }

        Console.Error.WriteLine($"[LOADER][INFO] Guest code is translated to arm64 (memory order: {Ordering}, FEAT_AFP: {Code.AlternateFloat}).");
    }

    public GuestCode Code { get; }

    public MemoryOrdering Ordering { get; }

    /// <summary>Where a guest entry function returns to.</summary>
    public ulong ReturnAddress => _slots;

    /// <summary>Marks a context transfer. No guest code ever goes there.</summary>
    public ulong ContextTransferAddress => _slots + SlotBytes;

    public ulong ImportAddress(int importIndex)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(importIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(importIndex, SlotCount - FirstImportSlot);
        return _slots + ((ulong)(importIndex + FirstImportSlot) * SlotBytes);
    }

    /// <summary>Where emitted x86-64 code calls a host routine, or 0 if translated code has none of the kind.</summary>
    public static ulong RoutineAddress(HostRuntimeFunction routine) =>
        Array.IndexOf(_routines, routine) is >= 0 and var index ? _slots + ((ulong)(index + FirstRoutineSlot) * SlotBytes) : 0;

    /// <summary>The routine an address in the reserved range stands for.</summary>
    public static bool TryGetRoutine(ulong address, out HostRuntimeFunction routine)
    {
        var index = ((address - _slots) / SlotBytes) - FirstRoutineSlot;
        var found = index < (ulong)_routines.Length && address % SlotBytes == 0;
        routine = found ? _routines[index] : default;
        return found;
    }

    /// <summary>The import an address in the reserved range stands for.</summary>
    public bool TryGetImport(ulong address, out int importIndex)
    {
        var slot = (address - _slots) / SlotBytes;
        importIndex = (int)slot - FirstImportSlot;
        return slot is >= FirstImportSlot and < SlotCount && address % SlotBytes == 0;
    }

    /// <summary>A runner for the calling thread until <see cref="Return"/>. A guest callback inside an import takes another one.</summary>
    public GuestRunner Rent()
    {
        if (Ordering == MemoryOrdering.Hardware && !_isOrdered)
        {
            if (!HardwareOrdering.TryEnable())
            {
                throw new InvalidOperationException("macOS refused the x86 memory order for a guest thread after it had allowed it.");
            }

            _isOrdered = true;
        }

        if (!_idle.TryTake(out var runner))
        {
            runner = new GuestRunner(Code);
            SpinNapRuntime.Limit(runner);
        }

        return runner;
    }

    public void Return(GuestRunner runner) => _idle.Add(runner);

    public void Dispose()
    {
        HostMemory.CodeChanged -= Invalidate;
        // Another thread may be raising the event right now, or be about to call what it held before this.
        lock (_changeGate)
        {
            _disposed = true;
        }

        if (_costLog is not null)
        {
            _costLog.Dispose();
            LogCost();
        }

        _profile?.Dispose();

        while (_idle.TryTake(out var runner))
        {
            runner.Dispose();
        }

        Code.Dispose();
    }

    private static ulong ReserveSlots()
    {
        var slots = (ulong)HostMemory.Alloc(null, SlotCount * SlotBytes, HostMemory.MEM_RESERVE, HostMemory.PAGE_NOACCESS);
        return slots != 0 ? slots : throw new OutOfMemoryException("Failed to reserve the addresses of the guest's imports.");
    }

    private void LogCost()
    {
        var cost = Code.Cost;
        if (cost.Translations == _loggedCost.Translations)
        {
            return;
        }

        Console.Error.WriteLine(
            $"[CPU][TRANSLATION] regions=+{cost.Translations - _loggedCost.Translations} ({cost.Translations}) " +
            $"instructions=+{cost.Instructions - _loggedCost.Instructions} ({cost.Instructions}) " +
            $"ms=+{(cost.Time - _loggedCost.Time).TotalMilliseconds:F1} ({cost.Time.TotalMilliseconds:F0}) " +
            $"longest_ms={cost.Longest.TotalMilliseconds:F1} allocated_mb={cost.AllocatedBytes >> 20} code_mb={Code.CodeBytes >> 20} " +
            $"moved_sites={Code.MovedSiteCount} split_sites={Code.SplitSiteCount} crossings={Code.CrossingCount} naps={SpinNapRuntime.TranslatedNapCount} {Code.DescribeUse(LoggedPlaces)}");
        _loggedCost = cost;
    }

    /// <summary>Drops what was made of changed code, under both of its addresses if it lies in the blocked window.</summary>
    private void Invalidate(ulong address, ulong length)
    {
        lock (_changeGate)
        {
            if (!_disposed)
            {
                InvalidateBoth(address, length);
            }
        }
    }

    private void InvalidateBoth(ulong address, ulong length)
    {
        Code.Invalidate(address, length);
        if (!GuestAddressWindow.Enabled)
        {
            return;
        }

        const ulong Start = GuestAddressWindow.Start, End = GuestAddressWindow.End, Twin = GuestAddressWindow.TwinOffset;
        InvalidateOther(Start, End, Twin);
        InvalidateOther(Start + Twin, End + Twin, unchecked(0 - Twin));

        void InvalidateOther(ulong start, ulong end, ulong offset)
        {
            var from = Math.Max(address, start);
            var to = Math.Min(length > ulong.MaxValue - address ? ulong.MaxValue : address + length, end);
            if (from < to)
            {
                Code.Invalidate(unchecked(from + offset), to - from);
            }
        }
    }

    /// <summary>
    /// Reads code only from where the guest may run it, as the CPU would. Code in the blocked window is read from its
    /// twin and keeps its own address, so nothing it says about itself changes and going to it costs nothing extra.
    /// </summary>
    private static int Read(ulong address, Span<byte> destination)
    {
        var done = 0;
        while (done < destination.Length)
        {
            var guest = address + (ulong)done;
            var at = GuestAddressWindow.Enabled ? GuestAddressWindow.ToHost(guest) : guest;
            if (HostMemory.Query((void*)at, out var region) == 0 || region.State != HostMemory.MEM_COMMIT ||
                (region.Protect & ExecutableProtections) == 0)
            {
                break;
            }

            var length = (int)Math.Min((ulong)(destination.Length - done), region.BaseAddress + region.RegionSize - at);
            if (GuestAddressWindow.Enabled && !GuestAddressWindow.IsContiguous(guest, (ulong)length))
            {
                // Over an end of the window the bytes go on somewhere else.
                var end = guest < GuestAddressWindow.Start ? GuestAddressWindow.Start : GuestAddressWindow.End;
                length = (int)Math.Min((ulong)length, end - guest);
            }

            new ReadOnlySpan<byte>((void*)at, length).CopyTo(destination[done..]);
            done += length;
        }

        return done;
    }
}
