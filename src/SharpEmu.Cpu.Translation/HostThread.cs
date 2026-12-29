// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Cpu.Translation;

/// <summary>What x86-64 code of the emulator can ask about the host thread it runs on.</summary>
public static partial class HostThread
{
    /// <summary>
    /// Where the slots of pthread_key_create are for the calling thread: 8 bytes each, by key. In an x86-64 process of
    /// macOS this is the base of gs.
    /// </summary>
    public static ulong SlotBase => sharpemu_thread_slots();

    /// <summary>Ticks per second of the counter that translated code measures time with.</summary>
    internal static ulong CounterFrequency { get; } = sharpemu_counter_frequency();

    [LibraryImport("libsharpemu-translation.dylib"), SuppressGCTransition]
    private static partial ulong sharpemu_thread_slots();

    [LibraryImport("libsharpemu-translation.dylib"), SuppressGCTransition]
    private static partial ulong sharpemu_counter_frequency();
}
