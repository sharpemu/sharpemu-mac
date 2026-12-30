// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// Draw repeat (SHARPEMU_DRAW_REPEAT): an indexed draw issued right after another one of its kind (direct, or
/// indirect with a record no GPU work can still write) under the very same register snapshot (no register written
/// between them), with no other stream item between the two, is recorded as one more native draw call of the previous
/// draw's bound state with its own index range and counts, without running the executor (target resolution, program
/// take, binding preparation) again. Everything the draw reads besides its arguments comes from those registers and
/// from guest memory no item between the two draws could have written, and the host checks that nothing it bound has
/// moved since (command buffer, encoder, pass, image epochs, pipeline). The command thread, which sees the same
/// snapshot, submits no resolution for such a draw (SHARPEMU_DRAW_REPEAT_WITHOUT_JOBS); one that cannot repeat after
/// all takes the full path with the programs resolved for the draw before it (RenderExecutor.ProgramCarry).
/// A draw without an index buffer repeats too, unless SHARPEMU_DRAW_DELTA_NON_INDEXED=0; it keeps its resolution.
/// <list type="bullet">
/// <item>unset or 1: on.</item>
/// <item>0: off, every draw takes the full path.</item>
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

    public static RepeatMode Mode
    {
        get => (RepeatMode)LiveSwitches.DrawRepeat.Value;
        set => LiveSwitches.DrawRepeat.SetNow((int)value);
    }

    internal static RepeatMode Parse(string? value) => (RepeatMode)LiveSwitches.ParseDrawRepeatEnvironment(value);

    // Whether a repeat of the kind takes the full path, to be compared.
    internal static bool Verifies(bool indexed) => Mode == RepeatMode.Verify || (!indexed && DrawDelta.VerifiesNonIndexed);

    // The command thread leaves out the resolution of a draw it expects to repeat.
    internal static bool SkipsJobs => LiveSwitches.DrawRepeatWithoutJobs.Value != 0 && Mode == RepeatMode.On;

    // Why a draw did not repeat the previous one. The first group is the census of what a draw has in common with the
    // draw before it; the rest are the fast path's further conditions, in the order they are checked.
    public enum Refusal
    {
        // Not a candidate: another draw kind or no draw just before.
        NotAdjacent,
        // Other registers. One that differs in the user data alone may still be drawn as a delta (DrawDelta), and is not
        // counted here then.
        OtherBanks,
        OtherKind,
        // One of the two is direct and the other indirect, or a run of indirect draws in one item.
        Indirect,
        // Candidates the fast path refuses. Automatic: not indexed, with SHARPEMU_DRAW_DELTA_NON_INDEXED=0.
        Automatic,
        Snapshots,
        Queue,
        Arguments,
        ArgumentWindow,
        ZeroCount,
        NoTemplate,
        // The template reads through device addresses, whose ranges only a replay binds again.
        DeviceAddresses,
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
        // GPU work may still write the indirect record.
        RecordPending,
        // The index range is not mapped whole: the full path stops it at the mapped part.
        IndexUnmapped,
        IndexMoved,
        // Another index range while the open pass holds a guest fill, which the full path lands first when it is under the range.
        HeldFills,
        Count,
    }

    // Why a draw recorded in full armed no template for the next one.
    public enum ArmRefusal
    {
        Kind,
        Stores,
        Run,
        Traced,
        Emission,
        ZeroCount,
        Index,
        Mesh,
        Topology,
        DeviceAddresses,
        MetadataClear,
        Host,
        Count,
    }

    private static readonly string[] RefusalNames =
    [
        "not_adjacent", "other_banks", "other_kind", "indirect",
        "automatic", "snapshots", "queue", "arguments", "argument_window", "zero_count", "no_template", "device_addresses", "trace", "pending_stores",
        "host_off", "host_sequence", "host_relay", "host_serial", "host_pass", "host_images", "host_pipeline",
        "host_bindings", "host_owed_stores", "record_pending", "index_unmapped", "index_moved", "held_fills",
    ];

    private static readonly string[] ArmRefusalNames =
    [
        "kind", "stores", "run", "traced", "emission", "zero_count", "index", "mesh", "topology", "device_addresses", "metadata_clear", "host",
    ];

    // What a draw refused as `stores` stores to, by what its record says: a fragment stage that writes (FragmentStage), another
    // stage's written buffer (VertexStage), a store with no written stage, as a vertex stage's storage image or device-address
    // store (GuestStore), or none at all: a program that only reads through device addresses (MemoryUse).
    public enum ArmStores
    {
        FragmentStage,
        VertexStage,
        GuestStore,
        MemoryUse,
        Count,
    }

    // What a draw refused as `emission` is emitted as, the first that holds: its counts read by the GPU, not indexed, a fan
    // drawn as an indexed triangle list, patches.
    public enum ArmEmission
    {
        Indirect,
        Automatic,
        Fan,
        Patches,
        Count,
    }

    private static readonly string[] ArmStoresNames = ["fragment_stage", "vertex_stage", "guest_store", "memory_use"];
    private static readonly string[] ArmEmissionNames = ["indirect", "automatic", "fan", "patches"];

    public const int FirstCandidateRefusal = (int)Refusal.Automatic;

    private static readonly ThreadCounter _draws = new();
    private static readonly ThreadCounter _candidates = new();
    private static readonly ThreadCounter _repeated = new();
    private static readonly ThreadCounter _verified = new();
    private static readonly ThreadCounter _verifiedApart = new();
    private static readonly ThreadCounter _empty = new();
    private static readonly ThreadCounter _jobsSkipped = new();
    private static readonly ThreadCounter _carried = new();
    private static readonly ThreadCounter _resolvedAgain = new();
    private static readonly ThreadCounter[] _refusals = Array.ConvertAll(RefusalNames, _ => new ThreadCounter());
    private static readonly ThreadCounter[] _armRefusals = Array.ConvertAll(ArmRefusalNames, _ => new ThreadCounter());
    private static readonly ThreadCounter[] _armStores = Array.ConvertAll(ArmStoresNames, _ => new ThreadCounter());
    private static readonly ThreadCounter[] _armEmissions = Array.ConvertAll(ArmEmissionNames, _ => new ThreadCounter());

    internal static void NoteDraw() => _draws.Increment();

    internal static void NoteCandidate() => _candidates.Increment();

    internal static void NoteRepeated() => _repeated.Increment();

    /// <summary>The name prefix of the entries that say where the state is encoded, not what it is (command buffer, encoder, pass, the pipeline's form for that pass).</summary>
    public const string PlacePrefix = "place.";

    /// <summary>The place entry that names the open submission.</summary>
    public const string SubmissionEntry = PlacePrefix + "submission";

    /// <summary>The value of an entry a delta binds again (IRenderHost.DescribeDrawDeltaState): the full path's is not compared.</summary>
    public static readonly object Rebound = new();

    /// <summary>
    /// The value a delta should leave in an entry it binds again, foreseen before the full path bound it: compared only while
    /// <paramref name="Stands"/> says that nothing it was read from has moved since.
    /// </summary>
    public sealed record Foreseen(object? Value, Func<bool> Stands)
    {
        public override string ToString() => $"{Value}";

        internal bool Allows(object? actual) => Equals(actual, Value) || !Stands();
    }

    internal static void NoteVerified(bool apart)
    {
        _verified.Increment();
        if (apart)
        {
            _verifiedApart.Increment();
        }
    }

    /// <summary>
    /// What differs between the state a repeat stands on and the state its full path left (verify). The full path may
    /// commit the open command buffer before it records (the stream's caps, a flush the preparation asks for); a repeat
    /// leaves that to the next draw. The place entries then differ and say nothing about the state, so they are compared
    /// only within one submission; <paramref name="apart"/> says that they were not. Everything else is compared always,
    /// but for an entry a delta binds again without knowing its value (<see cref="Rebound"/>).
    /// </summary>
    internal static List<string> StateDifferences(IReadOnlyList<(string Name, object? Value)> repeat,
        IReadOnlyList<(string Name, object? Value)> full, out bool apart)
    {
        var differences = new List<string>();
        apart = false;
        if (repeat.Count != full.Count)
        {
            differences.Add($"state entries {full.Count} != {repeat.Count}");
            return differences;
        }

        for (var index = 0; index < full.Count; index++)
        {
            apart |= full[index].Name == SubmissionEntry && !Equals(full[index].Value, repeat[index].Value);
        }

        for (var index = 0; index < full.Count; index++)
        {
            if (full[index].Name != repeat[index].Name)
            {
                differences.Add($"entry {index}: {full[index].Name} != {repeat[index].Name}");
            }
            else if (!ReferenceEquals(repeat[index].Value, Rebound) && !Equals(full[index].Value, repeat[index].Value) &&
                     !(repeat[index].Value is Foreseen foreseen && foreseen.Allows(full[index].Value)) &&
                     !(apart && full[index].Name.StartsWith(PlacePrefix, StringComparison.Ordinal)))
            {
                differences.Add($"{full[index].Name}: {full[index].Value} != {repeat[index].Value}");
            }
        }

        return differences;
    }

    // A repeated draw whose record says to draw nothing.
    internal static void NoteEmpty() => _empty.Increment();

    // On the command thread: a draw deferred without a resolution.
    internal static void NoteJobSkipped() => _jobsSkipped.Increment();

    // A draw deferred without a resolution that did not repeat: the previous draw's programs were offered to it, or it
    // resolves its own on the worker.
    internal static void NoteSkippedJobTaken(bool carried) => (carried ? _carried : _resolvedAgain).Increment();

    internal static void RefuseArm(ArmRefusal refusal) => _armRefusals[(int)refusal].Increment();

    internal static void NoteArmStores(ArmStores stores) => _armStores[(int)stores].Increment();

    internal static void NoteArmEmission(ArmEmission emission) => _armEmissions[(int)emission].Increment();

    internal static bool Refuse(Refusal refusal)
    {
        _refusals[(int)refusal].Increment();
        return false;
    }

    /// <summary>
    /// The counters since the last call: draws seen at the worker, candidates (same register snapshot, same kind, the
    /// item right after the previous draw), draws repeated (or, under census and verify, that would have been) and
    /// those among them that draw nothing, draws deferred without a resolution and what became of the ones that did not
    /// repeat, the refusals by reason, why recorded draws armed no template, what the ones refused as `stores` store to and
    /// what the ones refused as `emission` are emitted as; then those of the deltas (DrawDelta).
    /// </summary>
    public static string TakeReport()
    {
        var builder = new StringBuilder();
        builder.Append(CultureInfo.InvariantCulture,
            $"mode={Mode.ToString().ToLowerInvariant()} draws={_draws.Take()} candidates={_candidates.Take()} repeated={_repeated.Take()} empty={_empty.Take()} verified={_verified.Take()} verified_apart={_verifiedApart.Take()} jobs_skipped={_jobsSkipped.Take()} carried={_carried.Take()} resolved_again={_resolvedAgain.Take()} refused=(");
        AppendCounts(builder, RefusalNames, _refusals, "");
        builder.Append(") unarmed=(");
        // Prefixed, so that a name both lists have (zero_count) is one counter each.
        AppendCounts(builder, ArmRefusalNames, _armRefusals, "arm_");
        builder.Append(") arm_stores_by=(");
        AppendCounts(builder, ArmStoresNames, _armStores, "");
        builder.Append(") arm_emission_by=(");
        AppendCounts(builder, ArmEmissionNames, _armEmissions, "");
        builder.Append(')');
        DrawDelta.AppendReport(builder);
        return builder.ToString();
    }

    internal static void AppendCounts(StringBuilder builder, string[] names, ThreadCounter[] counters, string prefix)
    {
        var first = true;
        for (var index = 0; index < names.Length; index++)
        {
            var count = counters[index].Take();
            if (count == 0) continue;
            builder.Append(first ? "" : ",").Append(prefix).Append(names[index]).Append('=').Append(count.ToString(CultureInfo.InvariantCulture));
            first = false;
        }
    }
}
