// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A buffer whose record count the GPU writes, once its words are left to the shader (DeviceBindingPlan): one compiled shader
/// follows the V# of every dispatch, so a base that was plain when the words were learned may be swizzled, or add the thread
/// index, later.
/// </summary>
public sealed class MslDeviceBindingWordsTests(ITestOutputHelper output)
{
    private const int Lanes = 32;
    private const uint Records = 24;
    private const uint Stride = 8;
    private const ulong GuestBase = 0x4000_0000;
    private const int GuestBytes = 1 << 14;
    private const int TargetOffset = 0x1000, ReadBackOffset = 0x2000;
    private const uint CountOffset = 0x7C;
    private const uint Swizzle = 1u << 31, AddThreadId = 1u << 23;
    private const uint Untouched = 0xCCCC_CCCC;

    // OOB_SELECT 1: the index is checked against the record count.
    private const uint Word3 = DescriptorConstants.IdentityDestinationSelect | (20u << 12) | (1u << 28);

    // s[0:1] the header, s[2:3] the buffer's base and stride, s4 its word 3, s5 where the read-back goes.
    private static readonly uint[] Words =
    [
        0xF4000600, 0xFA000000 | CountOffset,   // s_load_dword s24, s[0:1], 0x7c
        0xBF8CC07F,                             // s_waitcnt lgkmcnt(0)
        0xBE900302,                             // s_mov_b32 s16, s2
        0xBE910303,                             // s_mov_b32 s17, s3
        0xBE920318,                             // s_mov_b32 s18, s24
        0xBE930304,                             // s_mov_b32 s19, s4
        0x380800FF, 0xC0DE0000,                 // v_or_b32 v4, 0xc0de0000, v0
        0x380A00FF, 0xC0DF0000,                 // v_or_b32 v5, 0xc0df0000, v0
        0xE0742000, 0x80040400,                 // buffer_store_dwordx2 v[4:5], v0, s[16:19], 0 idxen
        0xE0342000, 0x80040600,                 // buffer_load_dwordx2 v[6:7], v0, s[16:19], 0 idxen
        0xBF8C3F70,                             // s_waitcnt vmcnt(0)
        // A store through a V# the lanes put together, without which the words stay with the host.
        0x2C04009F,                             // v_lshrrev_b32 v2, 31, v0
        0x4A040405,                             // v_add_nc_u32 v2, s5, v2
        0x7E280502,                             // v_readfirstlane_b32 s20, v2
        0x7E060280,                             // v_mov_b32 v3, 0
        0x7E2A0503,                             // v_readfirstlane_b32 s21, v3
        0xBE9603FF, 0x1000,                     // s_mov_b32 s22, 0x1000
        0xBE9703FF, Word3 | (3u << 28),         // s_mov_b32 s23, raw
        0x34020083,                             // v_lshlrev_b32 v1, 3, v0
        0xE0741000, 0x80050601,                 // buffer_store_dwordx2 v[6:7], v1, s[20:23], 0 offen
        0xBF810000,                             // s_endpgm
    ];

    [Fact]
    public void AShaderThatLearnedItsWordsUnswizzledFollowsEveryLaterBase()
    {
        const ulong hash = 0xB1ED_DE71_CE00_0001;
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("binding-words", Words, 16, 0));
        ShaderResourcePlan Plan() => ShaderResourcePlan.Extract(program, ShaderStage.Compute, hash, 0, 6, scalarDataOnDevice: false);
        var plain = UserData(0, 0);
        Assert.True(DeviceBindingPlan.LearnPending(Plan(), Inputs(plain, ReadCount), static _ => true));

        var plan = Plan();
        Assert.Equal(2, plan.DeviceBindings!.Count);
        Assert.Empty(plan.TableReads);
        var specialization = ResourceSpecialization.Default(plan.Info, plan.StableImageBindings);
        var resources = ResourceMaterializer.ApplyTo(plan, specialization);
        var layout = BindingLayout.Allocate(resources.Info, BindingLayout.CollectUserDataRegisters(program, 0, 6), false,
            ShaderCompileRequest.RequiresFlattenedTable(plan, resources), false, 0);
        Assert.True(Gen5MslTranslator.TryCompileProgram(new ShaderCompileRequest(plan, resources, layout) { WaveSize = 32, LocalSizeX = Lanes },
            out var shader, out var error), error);
        if (!RequireDevice()) return;

        Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out var library, out error), error);
        try
        {
            foreach (var (word1, word3) in new (uint, uint)[]
            {
                (0, 0), (Swizzle, 0), (Swizzle, 1u << 21), (Swizzle, 3u << 21), (0, AddThreadId), (Swizzle, AddThreadId), (Swizzle, AddThreadId | (2u << 21)), (0, 0),
            })
            {
                Check(plan, layout, shader, library, UserData(word1, word3));
            }
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }

    private static void Check(ShaderResourcePlan plan, BindingLayout layout, Gen5MslShader shader, nint library, uint[] userData)
    {
        var name = $"word1=0x{userData[3]:X8} word3=0x{userData[4]:X8}";
        // What the host does before the dispatch reads none of the words, and does not mind the kind of buffer.
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(plan, Inputs(userData, NoRead), ref snapshot, ref specialization), name);
        Assert.Contains(snapshot.DeviceAddressRanges, static range => range is { Planned: false, Written: true, Base: GuestBase + TargetOffset });

        var guest = Enumerable.Repeat((byte)0xCC, GuestBytes).ToArray();
        BinaryPrimitives.WriteUInt32LittleEndian(guest.AsSpan((int)CountOffset), Records);
        var push = new byte[PushData.ByteSize];
        for (var index = 0; index < layout.UserDataRegisters.Count; index++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(push.AsSpan((int)(layout.PushDataStartDword + index) * 4), userData[layout.UserDataRegisters[index]]);
        }

        var (tables, _) = MetalNative.CreateGuestMapping(GuestBase, guest, 0x1000);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[16], push, shader.ArgumentLayout!, Lanes,
            out _, out _, out var error, tables: tables), error);
        var memory = MetalNative.ReadWords(tables[0].Residents[0], GuestBytes / 4);

        var target = Enumerable.Repeat(Untouched, (ReadBackOffset - TargetOffset) / 4).ToArray();
        for (var lane = 0u; lane < Lanes; lane++)
        {
            var index = (userData[4] & AddThreadId) != 0 ? lane * 2 : lane;
            for (var dword = 0u; dword < 2; dword++)
            {
                var value = (dword == 0 ? 0xC0DE_0000u : 0xC0DF_0000u) | lane;
                var inRange = index < Records;
                if (inRange) target[Place(index, dword * 4, userData) / 4] = value;
                var readBack = memory[(ReadBackOffset / 4) + (lane * 2) + dword];
                Assert.True(readBack == (inRange ? value : 0u), $"{name}: lane {lane} dword {dword} read back 0x{readBack:X8}");
            }
        }

        for (var at = 0; at < target.Length; at++)
        {
            Assert.True(target[at] == memory[(TargetOffset / 4) + at], $"{name}: dword {at} holds 0x{memory[(TargetOffset / 4) + at]:X8}, not 0x{target[at]:X8}");
        }
    }

    // gfx10 swizzles in dwords: records lie in groups of the index stride (8 << n), a dword of each of them side by side.
    private static uint Place(uint index, uint offset, uint[] userData)
    {
        if ((userData[3] & Swizzle) == 0) return (index * Stride) + offset;
        var group = 8u << (int)((userData[4] >> 21) & 3);
        return (((index / group * Stride) + offset) * group) + (index % group * 4);
    }

    private static uint[] UserData(uint word1, uint word3) =>
        [(uint)GuestBase, 0, (uint)GuestBase + TargetOffset, (Stride << 16) | word1, Word3 | word3, (uint)GuestBase + ReadBackOffset];

    private static ResourceRuntimeInputs Inputs(uint[] userData, GuestWordReader reader) =>
        new() { UserData = userData, ReadMemory = reader, ReadCleanMemory = reader };

    private static bool ReadCount(ulong address, out uint value)
    {
        value = Records;
        return address == GuestBase + CountOffset;
    }

    private static bool NoRead(ulong address, out uint value) => throw new InvalidOperationException($"The host read 0x{address:X}.");

    private bool RequireDevice()
    {
        if (MetalNative.IsAvailable) return true;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "The required gate cannot run the buffer word test without a Metal device.");
        output.WriteLine("No Metal device on this host; the buffer word test skipped.");
        return false;
    }
}
