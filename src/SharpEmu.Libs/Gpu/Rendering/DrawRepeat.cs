// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// Draw repeat (SHARPEMU_DRAW_REPEAT): a direct indexed draw issued right after another one under the very same
/// register snapshot (no register written between them), with no other stream item between the two, is recorded as
/// one more native draw call of the previous draw's bound state with its own index range and count, without running
/// the executor (target resolution, program take, binding preparation) again. Everything the draw reads besides its
/// arguments comes from those registers and from guest memory no item between the two draws could have written, and
/// the host checks that nothing it bound has moved since (command buffer, encoder, pass, image epochs, pipeline).
/// <list type="bullet">
/// <item>unset or 0: off (the default until a game verification run with <c>verify</c> has passed).</item>
/// <item>1: on.</item>
/// <item>verify: every draw that would take the fast path runs the full path instead, and the bound state and draw
/// arguments it ends with are compared with what the fast path would have encoded; a difference is fatal.</item>
/// <item>census: counts the draws that would take it and why the others would not, and takes none (diagnostic).</item>
/// </list>
/// </summary>
public static class DrawRepeat
{
    public enum RepeatMode
    {
        Off,
        On,
        Verify,
        Census,
    }

    public static RepeatMode Mode { get; set; } = Parse(Environment.GetEnvironmentVariable("SHARPEMU_DRAW_REPEAT"));

    internal static RepeatMode Parse(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        null or "" or "0" or "off" => RepeatMode.Off,
        "1" or "on" => RepeatMode.On,
        "verify" => RepeatMode.Verify,
        "census" => RepeatMode.Census,
        _ => throw new InvalidOperationException($"SHARPEMU_DRAW_REPEAT={value} is not 0, 1, verify or census."),
    };

    // Why a draw did not repeat the previous one. The first group is the census of what a draw has in common with the
    // draw before it; the rest are the fast path's further conditions, in the order they are checked.
    public enum Refusal
    {
        // Not a candidate: another draw kind or no draw just before.
        NotAdjacent,
        OtherBanks,
        OtherKind,
        Indirect,
        // Candidates the fast path refuses.
        Automatic,
        Snapshots,
        Queue,
        Arguments,
        ZeroCount,
        NoTemplate,
        Trace,
        PendingStores,
        HostOff,
        HostSequence,
        HostRelay,
        HostSerial,
        HostPass,
        HostImages,
        HostPipeline,
        HostBindings,
        HostOwedStores,
        IndexMoved,
        Count,
    }

    private static readonly string[] RefusalNames =
    [
        "not_adjacent", "other_banks", "other_kind", "indirect",
        "automatic", "snapshots", "queue", "arguments", "zero_count", "no_template", "trace", "pending_stores",
        "host_off", "host_sequence", "host_relay", "host_serial", "host_pass", "host_images", "host_pipeline",
        "host_bindings", "host_owed_stores", "index_moved",
    ];

    public const int FirstCandidateRefusal = (int)Refusal.Automatic;

    private static readonly ThreadCounter _draws = new();
    private static readonly ThreadCounter _candidates = new();
    private static readonly ThreadCounter _repeated = new();
    private static readonly ThreadCounter _verified = new();
    private static readonly ThreadCounter[] _refusals = Array.ConvertAll(RefusalNames, _ => new ThreadCounter());

    internal static void NoteDraw() => _draws.Increment();

    internal static void NoteCandidate() => _candidates.Increment();

    internal static void NoteRepeated() => _repeated.Increment();

    internal static void NoteVerified() => _verified.Increment();

    internal static bool Refuse(Refusal refusal)
    {
        _refusals[(int)refusal].Increment();
        return false;
    }

    /// <summary>
    /// The counters since the last call: draws seen at the worker, candidates (same register snapshot, same direct
    /// indexed or automatic kind, the item right after the previous draw), draws repeated (or, under census and
    /// verify, that would have been), and the refusals by reason.
    /// </summary>
    public static string TakeReport()
    {
        var builder = new StringBuilder();
        builder.Append(CultureInfo.InvariantCulture,
            $"mode={Mode.ToString().ToLowerInvariant()} draws={_draws.Take()} candidates={_candidates.Take()} repeated={_repeated.Take()} verified={_verified.Take()} refused=(");
        var first = true;
        for (var index = 0; index < RefusalNames.Length; index++)
        {
            var count = _refusals[index].Take();
            if (count == 0) continue;
            builder.Append(first ? "" : ",").Append(RefusalNames[index]).Append('=').Append(count.ToString(CultureInfo.InvariantCulture));
            first = false;
        }

        return builder.Append(')').ToString();
    }
}
