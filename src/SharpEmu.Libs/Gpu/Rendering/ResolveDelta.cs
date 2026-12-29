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
    /// <summary>A stage's snapshot does not come from the fast materialization, which is the only one that is rebuilt.</summary>
    NotFast,
    /// <summary>Gated items ran since the base was resolved, and a stage's code is no longer what it was.</summary>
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
    /// <summary>An image slot that was null is not any more: the program may have been picked for the null slot alone.</summary>
    NullSlot,
    /// <summary>The snapshot names enough images for the program to be planned again with heap records.</summary>
    HeapRecords,
    /// <summary>A read had to be left to the worker.</summary>
    Abandoned,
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
    /// <summary>Null when the job has none to build on.</summary>
    public GraphicsPrograms? Programs { get; private set; }
    public GraphicsProgramInputs Inputs { get; private set; }
    /// <summary>The program cache state its resolution began under.</summary>
    public ProgramStateStamp State { get; private set; }
    /// <summary>The gated items that had run when its resolution began.</summary>
    public long ExecutedAtStart { get; private set; }

    // What the provider found out about Programs for the first delta (ShaderPipelineCache.ResolveDelta.cs). It follows from the
    // registers and the program cache state, so it stands for the deltas of that delta.
    internal bool Described;
    internal RegisteredShader? VertexShader;
    internal RegisteredShader? PixelShader;
    internal bool GeometryPointer;
    internal VertexTableMetadata? Tables;
    // What the tables of the last delta held.
    internal VertexLayoutMemo? Layout;

    internal void Keep(long index, GraphicsPrograms programs, in GraphicsProgramInputs inputs, ProgramStateStamp state, long executedAtStart,
        bool delta)
    {
        Index = index;
        Programs = programs.Available ? programs : null;
        Inputs = inputs;
        State = state;
        ExecutedAtStart = executedAtStart;
        Described &= delta;
    }

    internal void KeepNone(long index)
    {
        Index = index;
        Programs = null;
        Described = false;
    }
}

/// <summary>
/// Resolve delta (SHARPEMU_RESOLVE_DELTA): the resolver's half of a draw delta (DrawDelta). A draw whose registers are those of
/// the draw job submitted right before it, but for the user data words, takes that job's programs and has only what the words
/// reach resolved again: the vertex tables and each stage's descriptors.
/// <list type="bullet">
/// <item>unset or 1: on.</item>
/// <item>0: off, no job is marked and none is remembered.</item>
/// <item>verify: each such draw is resolved the usual way as well. A difference is a verify failure (GpuFatal.VerifyFailed: fatal,
/// or on a resolving thread reported, counted and the job abandoned) unless guest memory moved between the two.</item>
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

    private static readonly string[] RefusalNames =
    [
        "base", "unresolved", "program_state", "unsupported", "kind", "calls", "not_fast", "identity", "word_count", "tables", "layout",
        "evaluate", "failed", "specialization", "null_slot", "heap_records", "abandoned",
    ];

    private static readonly ThreadCounter _marked = new();
    private static readonly ThreadCounter _taken = new();
    private static readonly ThreadCounter _unchanged = new();
    private static readonly ThreadCounter _verified = new();
    private static readonly ThreadCounter _raced = new();
    private static readonly ThreadCounter[] _refused = Array.ConvertAll(RefusalNames, _ => new ThreadCounter());

    internal static void NoteMarked() => _marked.Increment();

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

    internal static void NoteVerified() => _verified.Increment();

    internal static void NoteRaced() => _raced.Increment();

    public static string TakeReport()
    {
        var text = new StringBuilder();
        text.Append(CultureInfo.InvariantCulture,
            $"resolve_delta=(mode={Mode.ToString().ToLowerInvariant()},marked={_marked.Take()},taken={_taken.Take()},unchanged={_unchanged.Take()},");
        text.Append(CultureInfo.InvariantCulture, $"verified={_verified.Take()},verify_raced={_raced.Take()},refused_by=(");
        for (var index = 0; index < _refused.Length; index++)
        {
            text.Append(index == 0 ? "" : ",").Append(RefusalNames[index]).Append('=').Append(_refused[index].Take());
        }

        return text.Append("))").ToString();
    }
}
