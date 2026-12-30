// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Pipelines;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>Why a draw job marked as a delta of the one before it (Job.DeltaOf) was resolved as any other.</summary>
public enum ResolveDeltaRefusal
{
    /// <summary>The job this shard resolved last is another one: the base went to another shard.</summary>
    Base,
    /// <summary>The base has no programs: its resolution was abandoned, or it draws nothing.</summary>
    Unresolved,
    /// <summary>The program cache state moved since the base's resolution began, or while the delta was resolved.</summary>
    ProgramState,
    /// <summary>The provider resolves no deltas: a shader frontend, traced lookups, draw reuse off.</summary>
    Unsupported,
    /// <summary>Not a plain vertex program with at most a pixel program: mesh, tessellation, a program without a header.</summary>
    Kind,
    /// <summary>A stage has shader calls: what they reach depends on the user data.</summary>
    Calls,
    /// <summary>A stage's snapshot does not come from a fast materialization that can be made again for other words.</summary>
    NotFast,
    /// <summary>A stage's code is no longer what the base's program was made from.</summary>
    Identity,
    /// <summary>Another number of user data words, which a program is planned for.</summary>
    WordCount,
    /// <summary>The vertex tables cannot be read here (VertexInputResolver.ReadResidentLayout).</summary>
    Tables,
    /// <summary>The vertex tables hold attributes the vertex program is not built for.</summary>
    Layout,
    /// <summary>The plan's program could not evaluate the words, or could not be asked.</summary>
    Evaluate,
    Failed,
    /// <summary>The words specialize a program otherwise.</summary>
    Specialization,
    /// <summary>An image slot that was null is not any more, and the program was picked for the null slot: it is built for another image.</summary>
    NullSlot,
    /// <summary>The snapshot names enough images for the program to be planned again with heap records.</summary>
    HeapRecords,
    /// <summary>A read had to be left to the worker.</summary>
    Abandoned,
    Count,
}

/// <summary>Why a draw job was not marked as a delta of the draw job submitted before it, the first that holds. Count: it was.</summary>
public enum ResolveDeltaUnmarked
{
    /// <summary>No draw job was submitted before it, or the one before it came without a source.</summary>
    First,
    /// <summary>The job comes without a source: not from the command thread's stream.</summary>
    NoSource,
    /// <summary>Another queue, or another submission of the same queue.</summary>
    Queue,
    Submit,
    /// <summary>One is indexed and the other is not.</summary>
    Indexed,
    /// <summary>Another user data word holds the first instance.</summary>
    StartInstance,
    /// <summary>
    /// One is a non-indexed indirect draw with a counts record and the other is not; with SHARPEMU_RESOLVE_DELTA_RECORDS=0
    /// also two such draws with different records.
    /// </summary>
    CountsAddress,
    /// <summary>A register bank other than the user data moved.</summary>
    Banks,
    Count,
}

/// <summary>
/// The graphics job a resolver shard resolved last, kept for the one after it (SHARPEMU_RESOLVE_DELTA). Used by the thread that
/// resolves the shard's job, one at a time (ParallelProgramPrefetch.ResolverShard.Running). It holds the programs itself:
/// the job lets go of them when it retires.
/// </summary>
public sealed class ResolveDeltaBase
{
    /// <summary>The job (Job.Index), or -1 before the first.</summary>
    public long Index { get; private set; } = -1;
    /// <summary>The job whose resolution made Programs: Index, unless the base stands for a later job that resolved nothing.</summary>
    public long Made { get; private set; } = -1;
    /// <summary>Null when the job has none to build on.</summary>
    public GraphicsPrograms? Programs { get; private set; }
    public GraphicsProgramInputs Inputs { get; private set; }
    /// <summary>The program cache state its resolution began under.</summary>
    public ProgramStateStamp State { get; private set; }

    // What the provider found out about Programs for the first delta (ShaderPipelineCache.ResolveDelta.cs). It follows from the
    // registers and the program cache state, so it stands for the deltas of that delta.
    internal bool Described;
    internal RegisteredShader? VertexShader;
    internal RegisteredShader? PixelShader;
    internal bool GeometryPointer;
    internal VertexTableMetadata? Tables;
    // What the tables of the last delta held.
    internal VertexLayoutMemo? Layout;

    internal void Keep(long index, GraphicsPrograms programs, in GraphicsProgramInputs inputs, ProgramStateStamp state, bool delta)
    {
        Index = index;
        Made = index;
        Programs = programs.Available ? programs : null;
        Inputs = inputs;
        State = state;
        Described &= delta;
    }

    internal void KeepNone(long index)
    {
        Index = index;
        Made = index;
        Programs = null;
        Described = false;
    }

    /// <summary>
    /// The base stays what it is and answers for the job `index` as well: a draw that resolved nothing and whose registers
    /// are the base's but for the user data (ParallelProgramPrefetch.KeepBaseOverEmptyDraw).
    /// </summary>
    internal void StandFor(long index) => Index = index;

    /// <summary>For a report: the job that made the programs, and the one they stand for when that is another.</summary>
    internal string Name => Made == Index ? $"{Index}" : $"{Made} (standing for {Index})";
}

/// <summary>
/// Resolve delta (SHARPEMU_RESOLVE_DELTA): the resolver's half of a draw delta (DrawDelta). A draw whose registers are those of
/// the draw job submitted right before it, but for the user data words, takes that job's programs and has only what the words
/// reach resolved again: the vertex tables and each stage's descriptors.
/// <list type="bullet">
/// <item>unset or 1: on.</item>
/// <item>0: off, no job is marked and none is remembered.</item>
/// <item>verify: each such draw is resolved in full from its registers as well. A difference is a verify failure (GpuFatal.VerifyFailed: fatal,
/// or on a resolving thread reported, counted and the job abandoned) unless guest memory or the program cache state moved between the two.</item>
/// </list>
/// </summary>
public static class ResolveDelta
{
    internal enum DeltaMode
    {
        Off,
        On,
        Verify,
    }

    internal static DeltaMode Mode
    {
        get => (DeltaMode)LiveSwitches.ResolveDelta.Value;
        set => LiveSwitches.ResolveDelta.SetNow((int)value);
    }

    internal static readonly string[] RefusalNames =
    [
        "base", "unresolved", "program_state", "unsupported", "kind", "calls", "not_fast", "identity", "word_count", "tables", "layout",
        "evaluate", "failed", "specialization", "null_slot", "heap_records", "abandoned",
    ];

    internal enum VerifyOutcome
    {
        Same,
        // They differ because guest memory moved between them.
        Raced,
        // They differ, and the program cache state moved between them: nothing can be told.
        Replanned,
        // They differ, and nothing moved.
        Differs,
    }

    internal delegate GraphicsPrograms? AgainDelta(out ResolveDeltaRefusal refusal);

    // Whether a delta made a moment ago can be refused for this only because guest memory, or who owns it, moved since. The same
    // checks passed then, over the same registers, base and program cache state; these are the ones that read guest memory. The
    // others follow from what did not move: a delta refused for one of them should not have been made.
    private static bool ReadsGuestMemory(ResolveDeltaRefusal refusal) => refusal is ResolveDeltaRefusal.Identity or ResolveDeltaRefusal.Tables or
        ResolveDeltaRefusal.Layout or ResolveDeltaRefusal.Evaluate or ResolveDeltaRefusal.Failed or ResolveDeltaRefusal.Specialization or
        ResolveDeltaRefusal.NullSlot or ResolveDeltaRefusal.HeapRecords;

    // delta against the draw's reference resolution (resolve), and the programs to hand out. A difference is a race, not a hole, when guest
    // memory moved between the two, told as VerifyResolveMemo tells it: a recorded GPU write superseded a read; or the delta made
    // again, by the same checks, is another one or is refused over what it reads (ReadsGuestMemory); or the reference made
    // again answers what the delta did.
    internal static GraphicsPrograms Settle(GraphicsPrograms delta, Func<GraphicsPrograms> resolve, Func<bool> superseded, AgainDelta again,
        out VerifyOutcome outcome, out string? difference)
    {
        var reference = resolve();
        difference = null;
        outcome = VerifyOutcome.Same;
        if (GraphicsProgramsComparer.Difference(delta, reference) is not { } field)
        {
            return delta;
        }

        outcome = VerifyOutcome.Raced;
        if (superseded())
        {
            return reference;
        }

        string? stands;
        if (again(out var refusal) is { } made)
        {
            if (GraphicsProgramsComparer.Difference(delta, made) is not null)
            {
                return reference;
            }

            stands = GraphicsProgramsComparer.Difference(delta, resolve());
            if (stands is null)
            {
                return delta;
            }
        }
        else if (refusal == ResolveDeltaRefusal.ProgramState)
        {
            outcome = VerifyOutcome.Replanned;
            return reference;
        }
        else if (ReadsGuestMemory(refusal))
        {
            return reference;
        }
        else
        {
            stands = "refused_" + refusal;
        }

        outcome = VerifyOutcome.Differs;
        difference = $"field={field} again={stands} delta_vs_reference=[{GraphicsProgramsComparer.DescribeStages(delta, reference)}] " +
            $"differences=[{GraphicsProgramsComparer.Differences(delta, reference)}]";
        return reference;
    }

    private static readonly ThreadCounter _marked = new();
    private static readonly ThreadCounter _taken = new();
    private static readonly ThreadCounter _unchanged = new();
    private static readonly ThreadCounter _emptyKept = new();
    private static readonly ThreadCounter _verified = new();
    private static readonly ThreadCounter _raced = new();
    private static readonly ThreadCounter _replanned = new();
    private static readonly ThreadCounter[] _refused = Array.ConvertAll(RefusalNames, _ => new ThreadCounter());

    private static readonly string[] UnmarkedNames = ["first", "no_source", "queue", "submit", "indexed", "start_instance", "counts_address", "banks"];
    private static readonly ThreadCounter[] _unmarked = Array.ConvertAll(UnmarkedNames, _ => new ThreadCounter());

    internal static void NoteMarked() => _marked.Increment();

    internal static void NoteUnmarked(ResolveDeltaUnmarked reason) => _unmarked[(int)reason].Increment();

    // unchanged: the words reached nothing the base did not hold already, so it was handed the base's programs themselves.
    internal static void NoteTaken(bool unchanged)
    {
        _taken.Increment();
        if (unchanged)
        {
            _unchanged.Increment();
        }
    }

    internal static void NoteRefused(ResolveDeltaRefusal refusal) => _refused[(int)refusal].Increment();

    // A draw that draws nothing left its base to the draw after it.
    internal static void NoteEmptyKept() => _emptyKept.Increment();

    internal static void NoteVerified() => _verified.Increment();

    internal static void NoteRaced() => _raced.Increment();

    // The two differ, and the program cache state moved between them: not told apart, and the take refuses the job.
    internal static void NoteVerifyReplanned() => _replanned.Increment();

    public static string TakeReport()
    {
        var text = new StringBuilder();
        text.Append(CultureInfo.InvariantCulture,
            $"resolve_delta=(mode={Mode.ToString().ToLowerInvariant()},marked={_marked.Take()},taken={_taken.Take()},unchanged={_unchanged.Take()},");
        text.Append(CultureInfo.InvariantCulture, $"empty_kept={_emptyKept.Take()},");
        text.Append(CultureInfo.InvariantCulture, $"verified={_verified.Take()},verify_raced={_raced.Take()},verify_replanned={_replanned.Take()},refused_by=(");
        for (var index = 0; index < _refused.Length; index++)
        {
            text.Append(index == 0 ? "" : ",").Append(RefusalNames[index]).Append('=').Append(_refused[index].Take());
        }

        text.Append("),unmarked_by=(");
        for (var index = 0; index < _unmarked.Length; index++)
        {
            text.Append(index == 0 ? "" : ",").Append(UnmarkedNames[index]).Append('=').Append(_unmarked[index].Take());
        }

        return text.Append("))").ToString();
    }
}
