// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Pipelines;

internal sealed class PreparedComputeProgram(Gen5ShaderProgram program, ShaderResourcePlan plan)
{
    private readonly List<(ResourceSpecialization Specialization, uint PushDataCursor, Gen5ComputeSystemRegisters? SystemRegisters,
        string TranslationKey)> _permutations = [];

    public Gen5ShaderProgram Program { get; } = program;

    public ShaderResourcePlan Plan { get; } = plan;

    public void Add(ResourceSpecialization specialization, uint pushDataCursor, Gen5ComputeSystemRegisters? systemRegisters,
        string translationKey)
    {
        lock (_permutations)
        {
            _permutations.Add((specialization, pushDataCursor, systemRegisters, translationKey));
        }
    }

    public string? TakeTranslationKey(ResourceSpecialization specialization, uint pushDataCursor, Gen5ComputeSystemRegisters? systemRegisters)
    {
        lock (_permutations)
        {
            for (var index = 0; index < _permutations.Count; index++)
            {
                var permutation = _permutations[index];
                if (permutation.PushDataCursor == pushDataCursor && Equals(permutation.SystemRegisters, systemRegisters) &&
                    permutation.Specialization.Equals(specialization))
                {
                    _permutations.RemoveAt(index);
                    return permutation.TranslationKey;
                }
            }
        }

        return null;
    }
}

// Public for the Metal host, whose prewarm hands it on (no InternalsVisibleTo reaches it); only the program cache fills and takes.
public sealed class PreparedComputePrograms(long retainedByteLimit)
{
    // What a kept program holds for each instruction and graph value once its planning tables are released: 363 MB for the
    // 4.03 million of 572 programs, measured on a heap snapshot of a large game's start (773 MB with the tables).
    private const long RetainedBytesPerNode = 100;
    private const long MemoryShare = 64;

    private readonly ConcurrentDictionary<(ProgramKey Key, uint UserDataBase, bool PreferHeapRecords), PreparedComputeProgram> _programs = new();
    private long _retainedBytes;

    public PreparedComputePrograms() : this(GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / MemoryShare)
    {
    }

    public int Count => _programs.Count;

    public long RetainedBytes => Interlocked.Read(ref _retainedBytes);

    internal void Add(ProgramKey key, uint userDataBase, bool preferHeapRecords, Gen5ShaderProgram program, ShaderResourcePlan plan,
        ResourceSpecialization specialization, uint pushDataCursor, Gen5ComputeSystemRegisters? systemRegisters, string translationKey)
    {
        var identity = (key, userDataBase, preferHeapRecords);
        if (!_programs.TryGetValue(identity, out var prepared))
        {
            var bytes = EstimateBytes(program, plan);
            if (Interlocked.Add(ref _retainedBytes, bytes) > retainedByteLimit)
            {
                Interlocked.Add(ref _retainedBytes, -bytes);
                return;
            }

            plan.Graph.ReleasePlanningTables();
            var added = new PreparedComputeProgram(program, plan);
            prepared = _programs.GetOrAdd(identity, added);
            if (!ReferenceEquals(prepared, added))
            {
                Interlocked.Add(ref _retainedBytes, -bytes);
            }
        }

        prepared.Add(specialization, pushDataCursor, systemRegisters, translationKey);
    }

    internal PreparedComputeProgram? Take(ProgramKey key, uint userDataBase, bool preferHeapRecords)
    {
        if (!_programs.TryRemove((key, userDataBase, preferHeapRecords), out var prepared))
        {
            return null;
        }

        Interlocked.Add(ref _retainedBytes, -EstimateBytes(prepared.Program, prepared.Plan));
        return prepared;
    }

    private static long EstimateBytes(Gen5ShaderProgram program, ShaderResourcePlan plan) =>
        RetainedBytesPerNode * (program.Instructions.Count + (long)plan.Graph.ValueCount);
}
