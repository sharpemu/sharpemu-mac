// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.Core.Cpu.Native.Platform;

namespace SharpEmu.Core.Cpu.Native;

/// <summary>
/// The emulator's own TLS slots, taken before the runtime loads anything else, so emitted code can read them inline from
/// the thread block. Only a platform whose emitted code does that has slots to run out of; the others allocate on demand.
/// </summary>
public static class ReservedTlsSlots
{
    private const int EmulatorSlotCount = 6;

    private static readonly ConcurrentQueue<uint> _slots = new();

    public static void Reserve()
    {
        var platform = DirectExecutionPlatform.Current;
        while ((platform.Capabilities & DirectExecutionCapabilities.EmittedThreadBlockTlsSlots) != 0 &&
            _slots.Count < EmulatorSlotCount)
        {
            _slots.Enqueue(platform.AllocateTlsSlot());
        }
    }

    internal static uint Take() =>
        _slots.TryDequeue(out var slot) ? slot : DirectExecutionPlatform.Current.AllocateTlsSlot();
}
