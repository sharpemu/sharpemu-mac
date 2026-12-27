// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Pipelines;

// The materializer hands a whole level of reads to one reader only when all its read delegates belong to that object
// (MaterializationProgram.LevelReader). This cache wraps the host's readers so it can log them (ReadLog), so it is that
// object, and passes the group on to a host that reads levels. A lookup that logs or traces its reads takes them one by one.
internal sealed partial class ShaderProgramCache : MaterializationProgram.ILevelReader
{
    private readonly MaterializationProgram.ILevelReader? _levelReader;

    private void PrepareGuestWordReads(ReadOnlySpan<ulong> addresses) => _host.PrepareGuestWordReads(addresses);

    bool MaterializationProgram.ILevelReader.CanSkipFullGuard => _levelReader is { CanSkipFullGuard: true } && !TracesLookups;

    bool MaterializationProgram.ILevelReader.TryLevel(MaterializationProgram.WordRun[] runs, ulong[] addresses, int[] targets, int[] offsets,
        ulong[] values, bool[] valid) =>
        _levelReader is { } reader && !TracesLookups && reader.TryLevel(runs, addresses, targets, offsets, values, valid);

    bool MaterializationProgram.ILevelReader.TryRuns(MaterializationProgram.WordRun[] runs, ulong[] addresses, int[] targets, int[] offsets,
        ulong[] values, bool[] valid, out ulong left)
    {
        left = 0;
        return _levelReader is { } reader && !TracesLookups && reader.TryRuns(runs, addresses, targets, offsets, values, valid, out left);
    }

    bool MaterializationProgram.ILevelReader.TryGuard(ulong address, Span<uint> words) =>
        _levelReader is { } reader && !TracesLookups && reader.TryGuard(address, words);
}
