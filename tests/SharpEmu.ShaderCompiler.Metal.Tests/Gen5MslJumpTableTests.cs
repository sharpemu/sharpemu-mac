// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A switch lowered to s_getpc / s_load_dword from a table after the code / s_sub / s_swappc_b64 null (upstream
/// c55d1208f, UFC 6). The shared decoder rewrites the jump into a compare chain over the loaded table entry; the Metal
/// twin of upstream's Gen5JumpTableTests runs it: the table load reads the program's own memory through the page table
/// at the run-time shader base, and every selector must reach its own case block.
/// </summary>
public sealed class Gen5MslJumpTableTests
{
    private const int BoundBytes = 2048;
    private const ulong ShaderBase = 0x4000_0000;
    private const uint ClampSelector = 0x83EA826A;  // s_min_u32 s106, s106, 2

    // A constant selector (s_mov_b32 s106, selector) lets the materializer read the one table entry; a selector the
    // program computes in a VGPR (v_mov_b32 v2, selector; v_readfirstlane_b32 s106, v2) is unknown until the shader
    // runs. The VGPR form is one word longer, which moves the code and the table alike, so the offsets still hold.
    private static uint[] Selector(uint selector, bool computed) =>
        computed ? [0x7E040280 | selector, 0x7ED40502] : [0xBEEA0380 | selector];

    // pc 0x00..0x30 prologue, cases at 0x34/0x3C/0x44, join at 0x4C (store s0), table at 0x5C (each 4 later when the
    // selector is computed).
    private static uint[] Switch(uint selector, bool computed) =>
    [
        .. Selector(selector, computed),
        ClampSelector,
        0xBE821F00,             // s_getpc_b64 s[2:3]           (s2 = base + 0x0C)
        0x800202FF, 0x50,       // s_add_u32 s2, 0x50, s2       (the table)
        0x82030380,             // s_addc_u32 s3, 0, s3
        0x8F6A826A,             // s_lshl_b32 s106, s106, 2
        0xF4000301, 0xD4000000, // s_load_dword s12, s[2:3], s106
        0xBF8CC07F,             // s_waitcnt lgkmcnt(0)
        0x80820C02,             // s_sub_u32 s2, s2, s12
        0x82838003,             // s_subb_u32 s3, s3, 0
        0xBEFD2102,             // s_swappc_b64 null, s[2:3]
        0xBE800381, 0xBF820004, // 0x34: s_mov_b32 s0, 1; s_branch 0x4C
        0xBE800382, 0xBF820002, // 0x3C: s_mov_b32 s0, 2; s_branch 0x4C
        0xBE800383, 0xBF820000, // 0x44: s_mov_b32 s0, 3; s_branch 0x4C
        0x7E020200,             // 0x4C: v_mov_b32 v1, s0
        0xE0700200, 0x80020100, // buffer_store_dword v1, off, s[8:11], 0 offset:512
        0xBF810000,             // s_endpgm
        0x28, 0x20, 0x18,       // 0x5C: table - case
    ];

    [Theory]
    [InlineData(0u, 1u, false)]
    [InlineData(1u, 2u, false)]
    [InlineData(2u, 3u, false)]
    [InlineData(5u, 3u, false)]
    [InlineData(0u, 1u, true)]
    [InlineData(1u, 2u, true)]
    [InlineData(2u, 3u, true)]
    [InlineData(5u, 3u, true)]
    public void EverySelectorReachesItsCase(uint selector, uint expected, bool computed)
    {
        var words = Switch(selector, computed);
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("jump-table", words, 8, BoundBytes));
        Assert.DoesNotContain(program.Instructions, static instruction => instruction.Opcode == "SSwappcB64");
        var userData = new uint[16];
        userData[8] = 0x200000;
        userData[10] = BoundBytes;
        userData[11] = 4 | (5 << 3) | (6 << 6) | (7 << 9) | (20u << 12);
        var snapshot = new ResourceSnapshot();
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Compute, localSizeX: 1,
            runtimeInputs: new ResourceRuntimeInputs
            {
                UserData = userData,
                ShaderBase = ShaderBase,
                ReadMemory = ReadCode,
                ReadCleanMemory = ReadCode,
            },
            materializedSnapshot: materialized => snapshot = materialized);

        // The table load reads the program's own words at the run-time shader base, as a draw's guest memory reader
        // serves them.
        bool ReadCode(ulong address, out uint word)
        {
            word = 0;
            if ((address & 3) != 0 || address < ShaderBase || address + 4 > ShaderBase + (ulong)words.Length * 4)
            {
                return false;
            }

            word = words[(int)((address - ShaderBase) / 4)];
            return true;
        }

        Assert.True(request.Bindings.UsesShaderBase);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return;
        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");

        // The program's own bytes at the shader base: the table load walks the page table to them.
        var code = new byte[1 << DeviceAddressPaging.PageBits];
        for (var index = 0; index < words.Length; index++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(code.AsSpan(index * 4), words[index]);
        }

        var layout = request.Bindings;
        var shaderData = new uint[layout.ShaderDataDwordCount];
        shaderData[layout.ShaderBaseDword] = (uint)ShaderBase;
        shaderData[layout.ShaderBaseDword + 1] = (uint)(ShaderBase >> 32);
        var push = new byte[PushData.ByteSize];
        var (tables, _) = MetalNative.CreateGuestMapping(ShaderBase, code, 0x1000);
        var allTables = tables.ToList();
        // Scalar data the materializer read from the program's memory (the table entry of a constant selector).
        if (layout.UsesFlattenedTable)
        {
            allTables.Add(MetalNative.CreateWordTable(DescriptorBindingKind.FlattenedResourceTable, snapshot.FlattenedResourceTable));
        }

        if (layout.UsesPushData)
        {
            for (var index = 0; index < shaderData.Length; index++)
            {
                BinaryPrimitives.WriteUInt32LittleEndian(push.AsSpan((int)(layout.PushDataStartDword + index) * 4), shaderData[index]);
            }
        }
        else
        {
            allTables.Add(MetalNative.CreateWordTable(DescriptorBindingKind.ShaderData, shaderData));
        }

        Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out var library, out error), error);
        try
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[BoundBytes], push,
                shader.ArgumentLayout!, 1, out var result, out _, out error, tables: allTables), error);
            Assert.Equal(expected, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(512)));
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }
}
