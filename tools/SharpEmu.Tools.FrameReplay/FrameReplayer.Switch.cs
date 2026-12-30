// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.FrameReplay;

/// <summary>A live switch and the two values its passes take in turn.</summary>
internal sealed record FrameReplaySwitch(LiveSwitch Switch, int First, int Second)
{
    // NAME=a,b
    public static FrameReplaySwitch? Parse(string text, out string problem)
    {
        problem = "";
        var parts = text.Split('=', 2);
        var values = parts.Length == 2 ? parts[1].Split(',') : [];
        if (values.Length != 2)
        {
            problem = $"--switch {text}: NAME=a,b is needed";
        }
        else if (LiveSwitches.Find(parts[0]) is not { } live)
        {
            problem = $"--switch {text}: {parts[0]} cannot change while the emulator runs; compare two processes instead";
        }
        else if (live.Parse(values[0]) is not { } first || live.Parse(values[1]) is not { } second || first == second)
        {
            problem = $"--switch {text}: two different values of {live.Allowed} are needed";
        }
        else
        {
            return new FrameReplaySwitch(live, first, second);
        }

        return null;
    }
}

// Two values of a live switch in one process, pass by pass in the order A B B A: what else the machine does meets both alike.
internal sealed unsafe partial class FrameReplayer
{
    private static bool IsSecond(int loop) => (loop & 3) is 1 or 2;

    // On the GPU side's own thread, with nothing under way: where a frame boundary of the game would commit it.
    private void TakeSwitch(int loop)
    {
        if (_options.Switch is { } turns)
        {
            _gpu.RunAfterPendingCommandStreams(() => turns.Switch.SetNow(IsSecond(loop) ? turns.Second : turns.First));
        }
    }

    private static readonly (string Name, Func<Pass, double> Of)[] Compared =
    [
        ("gpu_ms", static pass => pass.Gpu.Average()),
        ("frame_ms", static pass => pass.Frame),
        ("worker_cpu_ms", static pass => Of(pass, ThreadTimes.Worker).Milliseconds),
        ("resolver_cpu_ms", static pass => Of(pass, ThreadTimes.Resolver).Milliseconds),
        ("stream_cpu_ms", static pass => Of(pass, ThreadTimes.CommandStream).Milliseconds),
        ("worker_minstr", static pass => Of(pass, ThreadTimes.Worker).Instructions / 1e6),
        ("resolver_minstr", static pass => Of(pass, ThreadTimes.Resolver).Instructions / 1e6),
        ("stream_minstr", static pass => Of(pass, ThreadTimes.CommandStream).Instructions / 1e6),
    ];

    private void ReportSwitch(IReadOnlyList<(int Loop, Pass Pass)> passes)
    {
        if (_options.Switch is not { } turns)
        {
            return;
        }

        var (first, second) = (turns.Switch.Format(turns.First), turns.Switch.Format(turns.Second));
        foreach (var (name, of) in Compared)
        {
            var (a, b, differences) = Compare([.. passes.Select(pass => (pass.Loop, of(pass.Pass)))]);
            // The middle half of the differences: where it is on one side of zero, the switch does something.
            Say(string.Create(CultureInfo.InvariantCulture,
                $"SWITCH {turns.Switch.Name} {name}: {first} {a:F2}, {second} {b:F2}, difference {Median(differences):F2} (middle half {Quarter(differences, 1):F2} to {Quarter(differences, 3):F2}, {differences.Length} groups)"));
        }
    }

    /// <summary>The medians of both arms, and for every whole group A B B A the second arm's mean minus the first's.</summary>
    internal static (double First, double Second, double[] Differences) Compare(IReadOnlyList<(int Loop, double Value)> passes)
    {
        var differences = passes.GroupBy(static pass => pass.Loop / 4).Where(static group => group.Count() == 4)
            .Select(static group => group.Sum(static pass => IsSecond(pass.Loop) ? pass.Value : -pass.Value) / 2).ToArray();
        return (Median(passes.Where(static pass => !IsSecond(pass.Loop)).Select(static pass => pass.Value)),
            Median(passes.Where(static pass => IsSecond(pass.Loop)).Select(static pass => pass.Value)), differences);
    }

    internal static double Quarter(IEnumerable<double> values, int quarter)
    {
        var sorted = values.Order().ToArray();
        var at = (sorted.Length - 1) * quarter / 4.0;
        var below = (int)at;
        return sorted[below] + ((at - below) * (sorted[Math.Min(below + 1, sorted.Length - 1)] - sorted[below]));
    }
}
