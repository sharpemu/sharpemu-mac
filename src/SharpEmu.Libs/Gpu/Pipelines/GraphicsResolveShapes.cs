// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Libs.Gpu.Pipelines;

// Why a draw whose key the memo does not hold was not answered from a shape and resolved in full.
internal enum ResolveShapeRefusal
{
    // No draw with these registers was resolved yet.
    New,
    // The program cache, the device data loads or the vertex table metadata changed since the shape was kept.
    Stale,
    // The code address names another header record, or its code changed.
    Header,
    // The pixel input semantics changed.
    Semantics,
    // A stage of the shape cannot complete off the shared tier (ShaderProgramCache.CompletesUnshared).
    NotFast,
    // A stage could not be completed for this draw's user data (ShaderProgramCache.UnsharedRefusal): a permutation not made
    // yet, a materialization that failed, a replan.
    Stage,
    Count,
}

// What the full resolutions of a resolver shard's draws have in common when only their user data differs: a draw whose
// registers (the memo key up to its user data) are those of a draw resolved before takes that draw's programs and input
// descriptions and materializes the two stages from its own user data (ShaderPipelineCache.TryTakeResolveShape). Used under
// the gate of the memo that holds it.
internal sealed class GraphicsResolveShapes
{
    // One set of registers: what its resolution picked before it read any user data. Holds no snapshot.
    internal sealed class Shape
    {
        public required byte[] Key;
        // The input descriptions and the handles' owner fields of the resolution it was kept from, without stage resources.
        public required GraphicsPrograms Template;
        public required ProgramSourceEntry VertexEntry;
        public required ShaderSource VertexSource;
        // The source the vertex program is compiled from when it is not the draw's own: its user data behind the pointer in
        // s[0:1] (ShaderPipelineCache.WithGeometryUserDataAddress).
        public required bool GeometryPointer;
        public ProgramSourceEntry? PixelEntry;
        public ShaderSource? PixelSource;
        public uint PixelSemanticCount;
        public uint PixelCustomMask;
        public long ContentEpoch;
        public int DeviceDataGeneration;
        public long TablesGeneration;
        // The user data of the last draw that took the shape: a draw with equal words shares the array.
        public uint[]? VertexUserData;
        public uint[]? PixelUserData;
    }

    // Sets of registers held; full, all are dropped and kept again as draws miss. An open-world scene has some 1500.
    internal const int Capacity = 4096;

    private readonly Dictionary<ulong, Shape> _shapes = [];

    public int Count => _shapes.Count;

    public Shape? Find(ulong hash, ReadOnlySpan<byte> registers) =>
        _shapes.TryGetValue(hash, out var shape) && registers.SequenceEqual(shape.Key) ? shape : null;

    public void Store(ulong hash, Shape shape)
    {
        if (_shapes.Count >= Capacity && !_shapes.ContainsKey(hash))
        {
            _shapes.Clear();
            _cleared.Increment();
        }

        _shapes[hash] = shape;
        _kept.Increment();
    }

    private static readonly ThreadCounter _taken = new();
    private static readonly ThreadCounter _kept = new();
    private static readonly ThreadCounter _cleared = new();
    private static readonly ThreadCounter _notKept = new();
    private static readonly ThreadCounter[] _refused =
        Enumerable.Range(0, (int)ResolveShapeRefusal.Count).Select(_ => new ThreadCounter()).ToArray();
    private static readonly ThreadCounter[] _stageRefused =
        Enumerable.Range(0, (int)ShaderProgramCache.UnsharedRefusal.Count).Select(_ => new ThreadCounter()).ToArray();
    private static readonly string[] RefusalNames = ["new", "stale", "header", "semantics", "not_fast", "stage"];

    public static void NoteTaken() => _taken.Increment();

    // A resolution whose draws cannot share a shape: its vertex inputs come from tables its user data names, its programs
    // have shader calls, tessellation or a mesh stage, or something it read changed meanwhile.
    public static void NoteNotKept() => _notKept.Increment();

    public static void NoteRefused(ResolveShapeRefusal why) => _refused[(int)why].Increment();

    public static void NoteStageRefused(ShaderProgramCache.UnsharedRefusal why)
    {
        _refused[(int)ResolveShapeRefusal.Stage].Increment();
        _stageRefused[(int)why].Increment();
    }

    // The resolve_shapes=(...) part of the prefetch counters.
    public static string TakeReport() => FormattableString.Invariant(
        $"resolve_shapes=(taken={_taken.Take()},kept={_kept.Take()},not_kept={_notKept.Take()},cleared={_cleared.Take()},") +
        "refused_by=(" + string.Join(",", RefusalNames.Select((name, index) => FormattableString.Invariant($"{name}={_refused[index].Take()}"))) + ")," +
        "stage_refused_by=(" + string.Join(",", ShaderProgramCache.UnsharedRefusalNames.Select((name, index) =>
            FormattableString.Invariant($"{name}={_stageRefused[index].Take()}"))) + "))";
}
