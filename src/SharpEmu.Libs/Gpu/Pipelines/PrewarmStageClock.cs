// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;

namespace SharpEmu.Libs.Gpu.Pipelines;

/// <summary>What a prewarmed compute record goes through, in order.</summary>
public enum PrewarmStageKind
{
    /// <summary>The recorded code to instructions.</summary>
    Decode,

    /// <summary>The scalar graph (built, or read from the analysis folder) and the resource plan over it.</summary>
    Plan,

    /// <summary>The recorded specialization applied: resources, binding layout and compile request.</summary>
    Specialize,

    /// <summary>The translation cache's key of the request.</summary>
    Key,

    /// <summary>The translation: read from the translations folder, or made.</summary>
    Translate,

    /// <summary>The source hashed for its library's name, and the archive asked for it.</summary>
    Archive,

    /// <summary>Metal's library and pipeline.</summary>
    Compile,
}

/// <summary>
/// Thread time of the shader prewarm by stage, summed over its workers. A start that compiles nothing can still hold the
/// game for half a minute; the totals in the prewarm's closing line say in which stage.
/// </summary>
public static class PrewarmStageClock
{
    private static readonly long[] Ticks = new long[Enum.GetValues<PrewarmStageKind>().Length];

    /// <summary>Adds the time since <paramref name="since"/> to <paramref name="stage"/> and returns the time now.</summary>
    public static long Add(PrewarmStageKind stage, long since)
    {
        var now = Stopwatch.GetTimestamp();
        Interlocked.Add(ref Ticks[(int)stage], now - since);
        return now;
    }

    public static double Milliseconds(PrewarmStageKind stage) =>
        Volatile.Read(ref Ticks[(int)stage]) * 1000.0 / Stopwatch.Frequency;

    public static void Reset() => Array.Clear(Ticks);

    /// <summary>For example <c>decode:120,plan:9000</c>, in milliseconds of thread time.</summary>
    public static string Summary() => string.Join(',', Enum.GetValues<PrewarmStageKind>().Select(static stage =>
        string.Create(CultureInfo.InvariantCulture, $"{stage.ToString().ToLowerInvariant()}:{Milliseconds(stage):F0}")));
}
