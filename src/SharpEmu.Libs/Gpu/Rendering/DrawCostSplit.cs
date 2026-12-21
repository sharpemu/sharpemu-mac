// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// Diagnostic: the worker's whole time per draw item (a PendingDraw from issue to return), split by how the draw was
/// recorded: replayed (RenderRecorder.TryReplayDraw), retained (a hit of the previous frame's draw, DrawRetain) or the
/// full path. On with SHARPEMU_PROFILE_RENDER=1 or SHARPEMU_DIAG_DRAW_COST=1; it reads two timestamps per draw.
/// Reported in the recorder's in-place report as draw_cost=(replayed=n/us,retained=n/us,full=n/us), us per draw.
/// </summary>
public static class DrawCostSplit
{
    public static readonly bool Enabled =
        RenderPhaseProfile.Enabled || Environment.GetEnvironmentVariable("SHARPEMU_DIAG_DRAW_COST") == "1";

    public enum Kind
    {
        Full,
        Replayed,
        Retained,
        Count,
    }

    private static readonly string[] Names = ["full", "replayed", "retained"];
    private static readonly ThreadCounter[] _counts = Array.ConvertAll(Names, _ => new ThreadCounter());
    private static readonly ThreadCounter[] _ticks = Array.ConvertAll(Names, _ => new ThreadCounter());

    public static long Begin() => Enabled ? Stopwatch.GetTimestamp() : 0;

    public static void End(long started, Kind kind)
    {
        if (!Enabled)
        {
            return;
        }

        _counts[(int)kind].Increment();
        _ticks[(int)kind].Add(Stopwatch.GetTimestamp() - started);
    }

    public static string TakeReport()
    {
        var parts = new string[Names.Length];
        for (var index = 0; index < Names.Length; index++)
        {
            var count = _counts[index].Take();
            var ticks = _ticks[index].Take();
            var us = count == 0 ? 0 : ticks * 1_000_000.0 / Stopwatch.Frequency / count;
            parts[index] = FormattableString.Invariant($"{Names[index]}={count}/{us:F2}");
        }

        return "draw_cost=(" + string.Join(",", parts) + ")";
    }
}
