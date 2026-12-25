// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Cpu.Translation;

/// <summary>What translating guest code has cost.</summary>
/// <param name="Translations">How often a region was translated, for nothing too.</param>
/// <param name="Instructions">The guest instructions in them.</param>
/// <param name="Time">The time that threads spent on it.</param>
/// <param name="Longest">The longest that one region took.</param>
/// <param name="AllocatedBytes">Managed memory.</param>
public readonly record struct TranslationCost(long Translations, long Instructions, TimeSpan Time, TimeSpan Longest, long AllocatedBytes);
