// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;

namespace SharpEmu.Libs.Gpu.Rendering;

// An indirect indexed draw whose vertex program the host runs as a mesh pipeline reads its counts from guest memory
// when no GPU work still writes them (IRenderHost.TakesIndirectDrawArguments). That is known only once the program is
// resolved, so DrawIndexedCore found it out half-way: it recorded the half-built draw as skipped, read the counts and
// entered DrawIndexedCore again with them (DrawIndexedWithCpuArguments; the programs carried, RenderExecutor.ProgramCarry).
// In Demon's Souls that is ~1,330 draws a frame, each resolved, target-resolved and recorded twice.
//
// Whether the host runs a program as a mesh pipeline is a property of the program (the translator picks a mesh function
// from what the code does), not of the registers, so it is learned: the vertex program addresses whose resolved program
// took that path. A later indirect draw of a learned program asks the host first, at the same stream position the
// half-way question is asked today (nothing between the two records or runs GPU work), and when the host would read the
// counts now, reads them before anything is resolved and draws once. A program at a learned address that turns out not
// to run as a mesh pipeline is forgotten (mesh_early_mispredicted): its counts were read on the CPU with no GPU write
// pending, which draws exactly what the GPU would have read. SHARPEMU_MESH_INDIRECT_EARLY=0 always takes the half-way path.
public sealed partial class RenderExecutor
{
    internal static bool EarlyMeshIndirectCounts { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_MESH_INDIRECT_EARLY") != "0";

    // Bounds the learned set; a program past it takes the half-way path, as before.
    private const int MaxLearnedMeshPrograms = 16384;

    private readonly HashSet<ulong> _learnedMeshIndirectPrograms = [];

    // Set while an early draw's single DrawIndexedCore resolves its programs; the first resolution checks the guess.
    private bool _earlyMeshCheckPending;

    private static long _earlyMeshDraws;
    private static long _earlyMeshMispredicted;
    private static long _lateMeshDraws;
    private static long _earlyMeshEmpty;

    /// <summary>Indirect mesh draws read early, learned programs that were not mesh pipelines, and those still read half-way.</summary>
    public static (long Early, long Mispredicted, long Late) TakeEarlyMeshIndirectCounters() =>
        (Interlocked.Exchange(ref _earlyMeshDraws, 0), Interlocked.Exchange(ref _earlyMeshMispredicted, 0),
            Interlocked.Exchange(ref _lateMeshDraws, 0));

    /// <summary>Early reads that found nothing to draw and sent the draw the half-way path.</summary>
    public static long TakeEarlyMeshEmptyDraws() => Interlocked.Exchange(ref _earlyMeshEmpty, 0);

    private bool TryDrawLearnedMeshIndirect(ulong submitId, RegisterBanks banks, in DrawIndexedArguments arguments)
    {
        if (!EarlyMeshIndirectCounts || _learnedMeshIndirectPrograms.Count == 0 ||
            !_learnedMeshIndirectPrograms.Contains(banks.Shader.Vertex.ExportAddress) ||
            _host.TakesMeshIndirectDrawArguments(arguments.IndirectArgumentsAddress, IndexedIndirectArgumentsSize))
        {
            return false;
        }

        if (!TryReadCpuArguments(banks, submitId, in arguments, out var resolved))
        {
            throw _host.Fatal($"The indirect draw arguments are unreadable: address=0x{arguments.IndirectArgumentsAddress:X16}.");
        }

        if (resolved.IndexCount == 0 || resolved.InstanceCount == 0)
        {
            // A draw of nothing. The half-way path resolves its targets and records it skipped with them, which acquires
            // them (a pending fast clear applied, the image made) at this stream position, then records the binding
            // reset; recording only the reset here would leave that work to a later draw. It takes the half-way path, so
            // the switch changes no GPU work (the counts are read once more there).
            Interlocked.Increment(ref _earlyMeshEmpty);
            return false;
        }

        Interlocked.Increment(ref _earlyMeshDraws);
        _earlyMeshCheckPending = true;
        try
        {
            DrawIndexedCore(submitId, banks, in resolved, originalIndirectIndexedDraw: arguments);
        }
        finally
        {
            _earlyMeshCheckPending = false;
        }

        return true;
    }

    // The half-way question (DrawIndexedCore), which also learns the programs that answer it as mesh pipelines.
    private bool TakesIndexedIndirectArguments(RegisterBanks banks, in DrawState state, in DrawIndexedArguments arguments)
    {
        if (_host.TakesIndirectDrawArguments(state.Programs.Vertex, arguments.IndirectArgumentsAddress, IndexedIndirectArgumentsSize))
        {
            return true;
        }

        Interlocked.Increment(ref _lateMeshDraws);
        if (EarlyMeshIndirectCounts && _learnedMeshIndirectPrograms.Count < MaxLearnedMeshPrograms)
        {
            _learnedMeshIndirectPrograms.Add(banks.Shader.Vertex.ExportAddress);
        }

        return false;
    }

    // The early draw's guess against its resolved program: a program the host would have taken the counts of on the
    // GPU at this position is not run as a mesh pipeline (the early question already said no GPU write is pending).
    private void CheckLearnedMeshIndirect(RegisterBanks banks, in DrawState state, in DrawIndexedArguments original)
    {
        _earlyMeshCheckPending = false;
        if (state.Programs.Available &&
            _host.TakesIndirectDrawArguments(state.Programs.Vertex, original.IndirectArgumentsAddress, IndexedIndirectArgumentsSize))
        {
            Interlocked.Increment(ref _earlyMeshMispredicted);
            _learnedMeshIndirectPrograms.Remove(banks.Shader.Vertex.ExportAddress);
        }
    }

    internal bool HasLearnedMeshIndirectProgram(ulong exportAddress) => _learnedMeshIndirectPrograms.Contains(exportAddress);
}
