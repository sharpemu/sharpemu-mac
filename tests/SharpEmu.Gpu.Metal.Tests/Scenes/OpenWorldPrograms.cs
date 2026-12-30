// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Compute programs with the slot counts of an open-world title's dispatches (generated, no game code): what
/// GameDispatchCostBenchTests records and SharpEmu.Tools.PerfAudit's whole synthetic frames dispatch.
/// </summary>
internal static class OpenWorldPrograms
{
    /// <summary>The slots of a program and how many of twenty runs use one like it.</summary>
    internal sealed record Shape(string Name, int Weight, int Reads, int Writes, int Textures, int Empty, int Storage, bool Pointer, bool Indirect);

    internal static readonly Shape[] Shapes =
    [
        new("small", 8, Reads: 3, Writes: 1, Textures: 0, Empty: 0, Storage: 0, Pointer: true, Indirect: false),
        new("buffers", 4, Reads: 12, Writes: 2, Textures: 0, Empty: 0, Storage: 0, Pointer: true, Indirect: true),
        new("textures", 4, Reads: 14, Writes: 1, Textures: 12, Empty: 28, Storage: 0, Pointer: false, Indirect: false),
        new("images", 2, Reads: 9, Writes: 1, Textures: 8, Empty: 12, Storage: 1, Pointer: true, Indirect: false),
        new("stores", 2, Reads: 5, Writes: 3, Textures: 2, Empty: 0, Storage: 1, Pointer: true, Indirect: true),
    ];

    // WRITE_DATA of one dword to memory, confirmed.
    internal static void WriteData(ScenePm4 pm4, ulong address, uint value) =>
        pm4.Packet(0x37, (5u << 8) | (1u << 20), Descriptors.Lo(address), Descriptors.Hi(address), value);

    // s[0:1] the table: V#s of the reads, then of the writes (16 bytes each), T#s (32 bytes each), one S#; s[2:3] a guest
    // pointer. Each value read is added to v1, which every written buffer and image takes. 64 threads, v0 the lane.
    internal static uint[] Program(Shape shape, int salt)
    {
        var code = new List<uint>
        {
            0x7E0202FFu, (uint)salt,   // v_mov_b32_e32 v1, salt
            0x340A0082u,               // v_lshlrev_b32_e32 v5, 2, v0
            0x360C0087u,               // v_and_b32_e32 v6, 7, v0
            0x2C0E0083u,               // v_lshrrev_b32_e32 v7, 3, v0
            0x7E1002F0u,               // v_mov_b32_e32 v8, 0.5
            0x7E1202F0u,               // v_mov_b32_e32 v9, 0.5
        };
        const uint waitScalar = 0xBF8CC07Fu;
        const uint waitVector = 0xBF8C3F70u;
        void Load(uint opcode, uint destination, uint offset)
        {
            code.Add(opcode | (destination << 6));
            code.Add(0xFA000000u | offset);
        }

        var offset = 0u;
        for (var buffer = 0; buffer < shape.Reads; buffer++, offset += 16)
        {
            Load(0xF4080000u, 8, offset);              // s_load_dwordx4 s[8:11], s[0:1], offset
            code.Add(waitScalar);
            code.AddRange([0xE0302000u, 0x80020200u]); // buffer_load_dword v2, v0, s[8:11], 0 idxen
            code.Add(waitVector);
            code.Add(0x4A020501u);                     // v_add_nc_u32_e32 v1, v1, v2
        }

        var writes = offset;
        offset += (uint)shape.Writes * 16;
        var textures = offset = (offset + 31) & ~31u;
        var sampler = textures + (uint)(shape.Textures + shape.Empty + shape.Storage) * 32;
        if (shape.Textures + shape.Empty != 0)
        {
            Load(0xF4080000u, 20, sampler);            // s_load_dwordx4 s[20:23], s[0:1], sampler
        }

        for (var texture = 0; texture < shape.Textures + shape.Empty; texture++, offset += 32)
        {
            Load(0xF40C0000u, 12, offset);             // s_load_dwordx8 s[12:19], s[0:1], offset
            code.Add(waitScalar);
            code.AddRange([0xF09C0108u, 0x00A30208u]); // image_sample_lz v2, v[8:9], s[12:19], s[20:23] dmask:0x1 dim:2D
            code.Add(waitVector);
            code.Add(0x4A020501u);                     // v_add_nc_u32_e32 v1, v1, v2
        }

        if (shape.Pointer)
        {
            code.AddRange([0xDC308000u, 0x02020005u]); // global_load_dword v2, v5, s[2:3]
            code.Add(waitVector);
            code.Add(0x4A020501u);                     // v_add_nc_u32_e32 v1, v1, v2
        }

        for (var buffer = 0; buffer < shape.Writes; buffer++)
        {
            Load(0xF4080000u, 8, writes + (uint)buffer * 16);
            code.Add(waitScalar);
            code.AddRange([0xE0702000u, 0x80020100u]); // buffer_store_dword v1, v0, s[8:11], 0 idxen
        }

        for (var image = 0; image < shape.Storage; image++, offset += 32)
        {
            Load(0xF40C0000u, 12, offset);
            code.Add(waitScalar);
            code.AddRange([0xF0201108u, 0x00030106u]); // image_store v1, v[6:7], s[12:19] dmask:0x1 dim:2D unorm
        }

        code.Add(0xBF810000u);
        return [.. code];
    }
}
