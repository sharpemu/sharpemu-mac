// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// S_WAITCNT_VSCNT null, 0 publishes every earlier vector store before a later atomic or GLC store (a BVH
/// refit writes the children's bounds, waits, then bumps the parent's count): the Metal twin of upstream's
/// Gen5SharedMemoryBarrierTests rows (3b5896ee4). Only SDST = null with a zero count fences; a nonzero count
/// or another SOPK wait (S_WAITCNT_VMCNT, 0x18) orders nothing.
/// </summary>
public sealed class Gen5MslVectorStoreCompletionTests
{
    private const string Fence = "atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_texture, memory_order_seq_cst, thread_scope_device);";

    // v_mov_b32 v1, 1; buffer_store_dword v1, off, s[8:11], 0; <wait>; buffer_atomic_add v1, off, s[8:11], 0 offset:4.
    private static Gen5ComputeFixture Fixture(uint wait) => new(
        "vector-store-completion",
        [0x7E020281, 0xE0700000, 0x80020100, wait, 0xE0C80004, 0x80020100, 0xBF810000],
        8, 64);

    [Theory]
    [InlineData(0xBBFD0000u, true)]  // s_waitcnt_vscnt null, 0
    [InlineData(0xBBFD003Fu, false)] // s_waitcnt_vscnt null, 63
    [InlineData(0xBC7D0000u, false)] // s_waitcnt_vmcnt null, 0
    public void OnlyAZeroVectorStoreCountWithANullDestinationFences(uint wait, bool fences)
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(Fixture(wait), localSizeX: 1);
        Assert.Equal(fences, shader.Source.Contains(Fence, StringComparison.Ordinal));
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1") return;
        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error + shader.Source);
        var initial = new byte[64];
        BinaryPrimitives.WriteUInt32LittleEndian(initial.AsSpan(4), 41);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, initial, new byte[PushData.ByteSize],
            shader.ArgumentLayout!, 1, out var result, out error), error);
        Assert.Equal(1u, BinaryPrimitives.ReadUInt32LittleEndian(result));
        Assert.Equal(42u, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(4)));
    }
}
