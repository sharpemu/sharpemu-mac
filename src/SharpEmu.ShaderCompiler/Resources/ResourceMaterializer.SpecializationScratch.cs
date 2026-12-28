// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.ShaderCompiler.Resources;

public static partial class ResourceMaterializer
{
    // What a specialization is gathered in belongs to the thread: its lists grow while it is made, and the one that indexes the
    // sampled tables replaces the one before it. What leaves BuildSpecialization is a copy of the exact size, the caller's own.
    // SHARPEMU_MATERIALIZATION_SCRATCH=0 gathers in new objects each time.
    private sealed class SpecializationScratch
    {
        public readonly ResourceSpecialization Compact = new();
        public readonly ResourceSpecialization Indexed = new();
        public readonly List<(int Index, int Capacity)> Roots = [];
        public readonly List<int> Candidates = [];
        public readonly List<int> Slots = [];
        public int[] CandidateCounts = [];
    }

    [ThreadStatic]
    private static SpecializationScratch? _spareSpecialization;

    // Out of its slot while in use, like the other scratch here: a materialization may start another on this thread. A
    // specialization that fails does not bring its scratch back.
    private static SpecializationScratch TakeSpecializationScratch()
    {
        if (_spareSpecialization is not { } spare || LiveSwitches.MaterializationScratch.Value == 0) return new SpecializationScratch();
        _spareSpecialization = null;
        return spare;
    }

    // What a slot of a table without a texture of its own binds. Shared by all snapshots, so nothing may write it: descriptor
    // words are only cleared before IndexSampledTables puts these in.
    internal static readonly uint[] EmptyImageWords = new uint[8];

    private static Span<int> ClearedCandidateCounts(SpecializationScratch scratch, int count)
    {
        if (scratch.CandidateCounts.Length < count) scratch.CandidateCounts = new int[Math.Max(count, 64)];
        var counts = scratch.CandidateCounts.AsSpan(0, count);
        counts.Clear();
        return counts;
    }
}
