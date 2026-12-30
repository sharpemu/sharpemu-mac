// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The Pointers and MeshPointers variations (SHARPEMU_DS_DRAW_BENCH_VARIATION): draws without an index buffer whose vertex
/// stage reads through a pointer in its user data, all of which moves between draws, some with counts from a record in
/// memory and some of those empty (PointerStream). MeshPointers' vertex stage is a primitive shader the host runs as a mesh
/// pipeline.
/// </summary>
public sealed partial class DsDrawCostBenchTests
{
    // s[8:9] the vertex table (its second V# is loaded), s[10:11] a pointer to the positions, four floats a vertex.
    internal static readonly uint[] PointerVertex = [.. PointerFetch, 0xBF810000];

    // What makes a vertex program a primitive shader the host runs as a mesh pipeline: its subgroup's space from the wave's
    // counts in s3, then an S_BARRIER and the primitive from v0 (NGG passthrough).
    internal static uint[] PrimitiveShaderHead =>
    [
        0x8700FF03, 0x000000FF,    // s_and_b32 s0, s3, 0xff
        0x9381FF03, 0x00080008,    // s_bfe_u32 s1, s3, 0x80008
        0x8F018C01,                // s_lshl_b32 s1, s1, 12
        0x887C0100,                // s_or_b32 m0, s0, s1
        0xBF900009,                // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        0xBF8A0000,                // s_barrier
        0xF8000941, 0x00000000,    // exp prim v0, off, off, off done
    ];

    // PointerVertex as a primitive shader.
    internal static readonly uint[] PointerMeshVertex = [.. PrimitiveShaderHead, .. PointerVertex];

    private static uint[] PointerFetch =>
    [
        0x340C0A84,                // v_lshlrev_b32_e32 v6, 4, v5
        0xDC388000, 0x000A0006,    // global_load_dwordx4 v[0:3], v6, s[10:11]
        0xF4080404, 0xFA000010,    // s_load_dwordx4 s[16:19], s[8:9], 0x10
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0xE0382000, 0x80040A05,    // buffer_load_dwordx4 v[10:13], v5, s[16:19], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF80008CF, 0x03020100,    // exp pos0 v0, v1, v2, v3 done
        0xF800020F, 0x0D0C0B0A,    // exp param0 v10, v11, v12, v13
    ];

    private object MeasurePointers(SceneRig rig, uint[] words, int draws, int warm, int rounds, ulong[] targets, Variation variation)
    {
        var (pointers, nonIndexed) = (LiveSwitches.DrawReplayPointerReads.Value, LiveSwitches.DrawDeltaNonIndexed.Value);
        try
        {
            return MeasureArms(rig, words, draws, warm, rounds, targets, variation.ToString(),
            [
                ("Full", static () => Set(pointers: 0, nonIndexed: 0)),
                ("Replay", static () => Set(pointers: 1, nonIndexed: 0)),
                ("Delta", static () => Set(pointers: 1, nonIndexed: 1)),
            ]);
        }
        finally
        {
            Set(pointers, nonIndexed);
        }

        static void Set(int pointers, int nonIndexed)
        {
            LiveSwitches.DrawReplayPointerReads.SetNow(pointers);
            LiveSwitches.DrawDeltaNonIndexed.SetNow(nonIndexed);
        }
    }
}
