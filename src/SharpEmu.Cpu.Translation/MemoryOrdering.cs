// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Cpu.Translation;

/// <summary>How translated code gives guest threads the x86 memory order (TSO) on ARM64.</summary>
public enum MemoryOrdering
{
    /// <summary>
    /// Plain loads and stores. Correct only on a thread that thread_set_x86_64_compat switched to the
    /// hardware's x86 order, which needs the com.apple.developer.cross-architecture-support entitlement.
    /// </summary>
    Hardware,

    /// <summary>A barrier after every load and before every store. Correct on every thread, and slower.</summary>
    Barriers,
}
