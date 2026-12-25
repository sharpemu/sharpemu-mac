// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.Core.Loader;
using SharpEmu.Cpu.Translation;
using SharpEmu.HLE;
using SharpEmu.HLE.GuestMemory;

namespace SharpEmu.Core.Cpu.Native;

/// <summary>
/// The translated guest code of one session: the shared translations, the runners that guest threads borrow, and the
/// addresses that stand for the emulator in guest code.
/// </summary>
/// <remarks>
/// On x64 an import stub jumps to emitted host code. Here it jumps to an address in a range that is reserved and never
/// readable. Reaching one ends the run, and the address says which import the guest called. Two more addresses there
/// take the places of the return stub and the context transfer stub.
/// </remarks>
internal sealed unsafe class GuestTranslation : IDisposable
{
    private const int SlotBytes = 16;
    private const int SlotCount = 1 << 20;
    private const int FirstImportSlot = 2;
    private const uint ExecutableProtections = HostMemory.PAGE_EXECUTE | HostMemory.PAGE_EXECUTE_READ |
        HostMemory.PAGE_EXECUTE_READWRITE;

    private static readonly TimeSpan CostInterval = TimeSpan.FromSeconds(2);
    private const int LoggedPlaces = 12;

    private readonly ulong _slots;
    private readonly Timer? _costLog;
    private readonly GuestProfile? _profile;
    private TranslationCost _loggedCost;
    private readonly ConcurrentBag<GuestRunner> _idle = [];

    [ThreadStatic]
    private static bool _isOrdered;

    public GuestTranslation()
    {
        _slots = (ulong)HostMemory.Alloc(null, SlotCount * SlotBytes, HostMemory.MEM_RESERVE, HostMemory.PAGE_NOACCESS);
        if (_slots == 0)
        {
            throw new OutOfMemoryException("Failed to reserve the addresses of the guest's imports.");
        }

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
        HostMemory.Free((void*)_slots, 0, HostMemory.MEM_RELEASE);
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
