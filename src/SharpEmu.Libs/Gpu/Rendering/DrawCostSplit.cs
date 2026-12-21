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
/// SHARPEMU_DIAG_DRAW_COST=steps also splits a replayed and a retained draw into the steps it passes (Step: the executor
/// before the record reaches the recorder, itself split at the main path's marks in DrawIndexedCore/DrawAutoCore/FillDraw
/// (entry, checks, target layout, program inputs, program take, adaptations, dynamic state, fill), the kept-target match, the replay decision, the prelude, attachments + index +
/// pipeline, the host's bind, state + pass begin, pipeline bind + emit, keep targets, seal, the item's tail), reported as
/// draw_steps_replayed=(...) and draw_steps_retained=(...) in us per draw.
/// </summary>
public static class DrawCostSplit
{
    public static readonly bool Enabled =
        RenderPhaseProfile.Enabled || Environment.GetEnvironmentVariable("SHARPEMU_DIAG_DRAW_COST") is "1" or "steps";

    public static readonly bool StepsEnabled = Environment.GetEnvironmentVariable("SHARPEMU_DIAG_DRAW_COST") == "steps";

    // Where a replayed or retained draw item is on the worker, in the order it passes them (RunDeferred, RecordDraw,
    // RecordDrawCommands, TryReplayDraw). Each step's time is from the mark before it.
    public enum Step
    {
        Start,
        ExecutorEntry,
        ExecutorChecks,
        ExecutorTargets,
        ExecutorInputs,
        ExecutorPrograms,
        ExecutorAdapt,
        ExecutorDynamic,
        ExecutorFill,
        Executor,
        KeptTargets,
        Decision,
        Prelude,
        AttachmentsPipeline,
        HostBind,
        PassBegin,
        Emit,
        KeepTargets,
        Seal,
        End,
        Count,
    }

    private static readonly string[] StepNames =
        ["start", "executor_entry", "executor_checks", "executor_targets", "executor_inputs", "executor_programs", "executor_adapt",
            "executor_dynamic", "executor_fill", "executor", "kept_targets", "decision", "prelude", "attachments_pipeline", "host_bind", "pass_begin", "emit",
            "keep_targets", "seal", "end"];

    // The worker's marks of the item running now (one worker thread records draws).
    [ThreadStatic] private static long[]? _marks;
    private static readonly long[][] _stepTicks = [new long[(int)Step.Count], new long[(int)Step.Count]];
    private static readonly long[] _stepCounts = new long[2];
    private static readonly object _stepGate = new();

    public static void Mark(Step step)
    {
        if (StepsEnabled)
        {
            (_marks ??= new long[(int)Step.Count])[(int)step] = Stopwatch.GetTimestamp();
        }
    }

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
        if (StepsEnabled && _marks is { } marks)
        {
            // Only an item that passed every step (a replay or retained hit through TryReplayDraw) is split.
            if (kind != Kind.Full && Array.TrueForAll(marks, mark => mark != 0))
            {
                lock (_stepGate)
                {
                    var ticks = _stepTicks[(int)kind - 1];
                    for (var step = 1; step < (int)Step.Count; step++)
                    {
                        ticks[step] += marks[step] - marks[step - 1];
                    }

                    _stepCounts[(int)kind - 1]++;
                }
            }

            Array.Clear(marks);
        }
    }

    private static string TakeStepReport()
    {
        var parts = new List<string>();
        lock (_stepGate)
        {
            for (var kind = 0; kind < 2; kind++)
            {
                var count = _stepCounts[kind];
                var steps = new List<string> { FormattableString.Invariant($"n={count}") };
                for (var step = 1; step < (int)Step.Count; step++)
                {
                    var us = count == 0 ? 0 : _stepTicks[kind][step] * 1_000_000.0 / Stopwatch.Frequency / count;
                    steps.Add(FormattableString.Invariant($"{StepNames[step]}={us:F3}"));
                    _stepTicks[kind][step] = 0;
                }

                _stepCounts[kind] = 0;
                parts.Add($"draw_steps_{Names[kind + 1]}=({string.Join(",", steps)})");
            }
        }

        return " " + string.Join(" ", parts);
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

        return "draw_cost=(" + string.Join(",", parts) + ")" + (StepsEnabled ? TakeStepReport() : "");
    }
}
