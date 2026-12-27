// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A store of half a dword between two loads of that dword in one invocation. Metal's compiler takes a ushort and a uint for
/// different memory: with the store through a ushort pointer every lane read the dword of before the store again. Bytes and
/// vectors may be part of anything. In LDS a kernel of nothing but the three accesses fails the same way. The shader below does
/// not, probably as each of its accesses has a branch of its own, so there it is the look at the text that holds the rule.
/// </summary>
public sealed partial class MslNarrowStoreAliasTests(ITestOutputHelper output)
{
    private const int Lanes = 32;
    private const int Bytes = Lanes * 4 * 3;
    private const uint Seed = 0x1234_5600;

    [Theory]
    [InlineData(0u)]
    [InlineData(2u)]
    public void ALoadAfterASixteenBitFormatStoreReadsIt(uint offset)
    {
        // v1 = lane * 4, v4 = lane + 0x8041; R16_UINT is format 11.
        uint[] words =
        [
            0x34020082,                             // v_lshlrev_b32 v1, 2, v0
            0x4A0800FF, 0x8041,                     // v_add_nc_u32 v4, 0x8041, v0
            0xE0301000, 0x80020201,                 // buffer_load_dword v2, v1, s[8:11], 0 offen
            0xBF8C3F70,                             // s_waitcnt vmcnt(0)
            0xE0101000 | offset, 0x80020401,        // buffer_store_format_x v4, v1, s[8:11], 0 offen offset:N
            0xE0301000, 0x80020501,                 // buffer_load_dword v5, v1, s[8:11], 0 offen
            0xBF8C3F70,                             // s_waitcnt vmcnt(0)
            0xE0701000 | (Lanes * 4), 0x80020201,   // buffer_store_dword v2, v1, s[8:11], 0 offen offset:128
            0xE0701000 | (Lanes * 8), 0x80020501,   // buffer_store_dword v5, v1, s[8:11], 0 offen offset:256
            0xBF810000,                             // s_endpgm
        ];
        var userData = new uint[16];
        userData[8] = 0x200000;
        userData[10] = Bytes;
        userData[11] = DescriptorConstants.IdentityDestinationSelect | (11u << 12) | (3u << 28);
        var request = Gen5ComputeFixtures.RequestOrThrow(
            Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("load-half-store-load", words, 8, Bytes)), ShaderStage.Compute,
            localSizeX: Lanes, runtimeInputs: new ResourceRuntimeInputs { UserData = userData });
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        Assert.Contains(" sharpemu_store_element(b0, ", shader!.Source, StringComparison.Ordinal);
        Assert.DoesNotMatch(HalfWidthPointer(), shader.Source);
        if (!RequireDevice()) return;

        Check(shader, offset);
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(2u)]
    public void ALoadAfterASixteenBitLdsStoreReadsIt(uint offset)
    {
        uint[] words =
        [
            0x34020082,                             // v_lshlrev_b32 v1, 2, v0
            0x4A0800FF, 0x8041,                     // v_add_nc_u32 v4, 0x8041, v0
            0xE0301000, 0x80020601,                 // buffer_load_dword v6, v1, s[8:11], 0 offen
            0xBF8C3F70,                             // s_waitcnt vmcnt(0)
            // v8 = v1 too, which only the loaded value tells.
            0x2C120C9F,                             // v_lshrrev_b32 v9, 31, v6
            0x34121282,                             // v_lshlrev_b32 v9, 2, v9
            0x4A101301,                             // v_add_nc_u32 v8, v1, v9
            0xD8340000, 0x00000601,                 // ds_write_b32 v1, v6
            0xD8D80000, 0x02000001,                 // ds_read_b32 v2, v1
            0xD87C0000 | offset, 0x00000408,        // ds_write_b16 v8, v4 offset:N
            0xD8D80000, 0x05000001,                 // ds_read_b32 v5, v1
            0xD8F00000 | offset, 0x07000008,        // ds_read_u16 v7, v8 offset:N
            0xE0701000 | (Lanes * 4), 0x80020201,   // buffer_store_dword v2, v1, s[8:11], 0 offen offset:128
            0xE0701000 | (Lanes * 8), 0x80020501,   // buffer_store_dword v5, v1, s[8:11], 0 offen offset:256
            0xE0701000, 0x80020701,                 // buffer_store_dword v7, v1, s[8:11], 0 offen
            0xBF810000,                             // s_endpgm
        ];
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(new Gen5ComputeFixture("lds-load-half-store-load", words, 8, Bytes),
            localSizeX: Lanes, localDataShareDwords: Lanes);
        Assert.DoesNotMatch(HalfWidthPointer(), shader.Source);
        if (!RequireDevice()) return;

        var result = Check(shader, offset);
        for (var lane = 0; lane < Lanes; lane++) Assert.Equal(Value(lane), Word(result, lane));
    }

    // The same for every place: no template names guest memory or LDS through a scalar that is neither the dword it is declared
    // with nor a byte.
    [Fact]
    public void NoTemplateReachesMemoryThroughAHalfWidthScalar()
    {
        var assembly = typeof(Gen5MslTranslator).Assembly;
        var names = assembly.GetManifestResourceNames().Where(static name => name.EndsWith(".msl", StringComparison.Ordinal)).ToArray();
        Assert.NotEmpty(names);
        foreach (var name in names)
        {
            using var reader = new StreamReader(assembly.GetManifestResourceStream(name)!);
            var found = HalfWidthPointer().Match(reader.ReadToEnd());
            Assert.False(found.Success, $"{name}: {found.Value}");
        }
    }

    [GeneratedRegex(@"\b(device|threadgroup)\s+(const\s+|volatile\s+|coherent\([^)]*\)\s+)*(ushort|short|half|uint16_t|int16_t)\s*[*&]")]
    private static partial Regex HalfWidthPointer();

    private static uint Value(int lane) => 0x8041u + (uint)lane;

    private static uint Word(byte[] bytes, int index) => BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(index * 4));

    // The dword before the store, then the dword after it.
    private static byte[] Check(Gen5MslShader shader, uint offset)
    {
        var initial = new byte[Bytes];
        for (var lane = 0; lane < Lanes; lane++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(initial.AsSpan(lane * 4), Seed + (uint)lane);
        }

        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, initial, new byte[PushData.ByteSize],
            shader.ArgumentLayout!, Lanes, out var result, out var runError), runError);
        for (var lane = 0; lane < Lanes; lane++)
        {
            var before = Seed + (uint)lane;
            var after = (before & ~(0xFFFFu << (int)(offset * 8))) | (Value(lane) << (int)(offset * 8));
            Assert.True(before == Word(result, Lanes + lane), $"lane {lane} loaded 0x{Word(result, Lanes + lane):X8} before the store, not 0x{before:X8}");
            Assert.True(after == Word(result, 2 * Lanes + lane), $"lane {lane} loaded 0x{Word(result, 2 * Lanes + lane):X8} after the store, not 0x{after:X8}");
        }

        return result;
    }

    private bool RequireDevice()
    {
        if (MetalNative.IsAvailable) return true;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "The required gate cannot run the narrow store test without a Metal device.");
        output.WriteLine("No Metal device on this host; the narrow store test skipped.");
        return false;
    }
}
