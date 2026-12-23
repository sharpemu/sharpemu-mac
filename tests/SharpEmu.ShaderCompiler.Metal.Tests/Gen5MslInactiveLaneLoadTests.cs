// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A load through the device-address page table runs in the lanes EXEC has on only, whether or not the write of its
/// result keeps a guard (Gen5MslTranslator.LaneDeviceLoad): the page table reports a page that is not mapped, not named
/// by the submission or released, and the address of a lane that is off is nothing the program asked for.
/// </summary>
public sealed class Gen5MslInactiveLaneLoadTests
{
    private const uint Lanes = 32;
    private const uint LanesOn = 8;
    private const int BoundBytes = 8192;
    private const int ResultOffset = 0x400;
    private const uint FaultWords = 0x4000;
    private const ulong PageBytes = 1ul << DeviceAddressPaging.PageBits;
    private const ulong GuestBase = 0x4000_0000;
    private const ulong GuestBytes = 4 * PageBytes;
    private const int DataOffset = 256;

    // FORMAT 32_UINT, the identity destination select, OOB_SELECT 3 (raw).
    private const uint RawWord3 = DescriptorConstants.IdentityDestinationSelect | (20u << 12) | (3u << 28);

    public static TheoryData<string, uint, uint> Loads() => new()
    {
        // v10 (v11) from s[4:5] + v1
        { "global_load_dword", 0xDC308000, 0x0A040001 },
        { "global_load_dword glc", 0xDC318000, 0x0A040001 },
        { "global_load_dwordx2", 0xDC348000, 0x0A040001 },
        { "global_load_ubyte", 0xDC208000, 0x0A040001 },
        { "global_load_sshort", 0xDC2C8000, 0x0A040001 },
        { "global_load_short_d16", 0xDC908000, 0x0A040001 },
        // the same through the V# in s[12:15]
        { "buffer_load_dword", 0xE0301000, 0x80030A01 },
        { "buffer_load_dwordx2 glc", 0xE0345000, 0x80030A01 },
        { "buffer_load_sbyte", 0xE0241000, 0x80030A01 },
        { "buffer_load_short_d16", 0xE0901000, 0x80030A01 },
        { "buffer_load_format_x", 0xE0001000, 0x80030A01 },
        { "tbuffer_load_format_x 32_uint", 0xE8A01000, 0x80030A01 },
    };

    [Theory]
    [MemberData(nameof(Loads))]
    public void ALaneThatIsOff_AsksThePageTableForNothing(string load, uint word0, uint word1)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "A Metal device is required.");
        var (guarded, _) = Run(new Gen5MslCodegenOptions(ExecGuardElision: false), word0, word1, LanesOn);
        foreach (var exact in new[] { true, false })
        {
            var (result, reports) = Run(new Gen5MslCodegenOptions { ExactLaneUnobservedWrites = exact }, word0, word1, LanesOn);
            Assert.True(reports.Length == 0, $"{load}, exact={exact}: a lane that is off reported {string.Join(", ", reports)}");
            Assert.Equal(guarded, result);
        }

        // With every lane on the same addresses are reported, so the silence above means something.
        Assert.NotEmpty(Run(new Gen5MslCodegenOptions(), word0, word1, Lanes).Reports);
    }

    // Lanes 0..7 read the guest range. The others hold an address in the hole behind it, on a page whose entry says
    // it was released (bit 62 of its page count) or on one whose entry says no submission named it (bit 63).
    private static uint OffsetOf(int lane) => (uint)(lane * 4) + (lane / 8) switch
    {
        0 => (uint)DataOffset,
        1 => (uint)GuestBytes,
        2 => (uint)(GuestBytes + PageBytes),
        _ => (uint)(GuestBytes + (2 * PageBytes)),
    };

    private static uint[] Program(uint word0, uint word1, uint lanesOn) =>
    [
        0xE0300FFC, 0x80020300,           // buffer_load_dword v3, off, s[8:11], 0 offset:4092
        0xBF8C3F70,                       // s_waitcnt vmcnt(0)
        0x7E080503,                       // v_readfirstlane_b32 s4, v3
        0xBE850380,                       // s_mov_b32 s5, 0
        0xF4080302, 0xFA000000,           // s_load_dwordx4 s[12:15], s[4:5], 0x0
        0x34040082,                       // v_lshlrev_b32 v2, 2, v0
        0xE0301000, 0x80020102,           // buffer_load_dword v1, v2, s[8:11], 0 offen
        0xBF8C0000,                       // s_waitcnt 0
        0x7E140280,                       // v_mov_b32 v10, 0
        0x7DA80080 | lanesOn,             // v_cmpx_gt_u32 exec, lanesOn, v0
        word0, word1,
        0xBF8C3F70,                       // s_waitcnt vmcnt(0)
        0xE0701000 | ResultOffset, 0x80020A02, // buffer_store_dword v10, v2, s[8:11], 0 offen offset:0x400
        0xBF810000,                       // s_endpgm
    ];

    private static (byte[] Result, string[] Reports) Run(Gen5MslCodegenOptions options, uint word0, uint word1, uint lanesOn)
    {
        var table = Array.Empty<uint>();
        var fixture = new Gen5ComputeFixture("inactive-lane-load", Program(word0, word1, lanesOn), 8, BoundBytes);
        var userData = new uint[16];
        userData[8] = 0x200000;
        userData[10] = BoundBytes;
        userData[11] = DescriptorConstants.IdentityDestinationSelect;
        var request = Gen5ComputeFixtures.RequestOrThrow(Gen5ComputeFixtures.DecodeOrThrow(fixture), ShaderStage.Compute,
            localSizeX: Lanes, runtimeInputs: new ResourceRuntimeInputs { UserData = userData },
            materializedSnapshot: snapshot => table = snapshot.FlattenedResourceTable);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);

        var guest = new byte[GuestBytes];
        for (var offset = DataOffset; offset < guest.Length; offset += 4)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(guest.AsSpan(offset), 0x8180_8000u + (uint)offset);
        }

        uint[] descriptor = [(uint)GuestBase, 0, (uint)(GuestBytes + (4 * PageBytes)), RawWord3];
        for (var word = 0; word < descriptor.Length; word++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(guest.AsSpan(word * 4), descriptor[word]);
        }

        var bound = new byte[BoundBytes];
        BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(4092), (uint)GuestBase);
        for (var lane = 0; lane < Lanes; lane++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(lane * 4), OffsetOf(lane));
        }

        var (tables, faults) = MetalNative.CreateGuestMapping(GuestBase, guest, FaultWords, trailingRanges: 3);
        MetalNative.WriteWord(tables[0].Buffer, 6 + 3, (1u << 30) | 5u);
        MetalNative.WriteWord(tables[0].Buffer, 12 + 3, (2u << 30) | 9u);
        // The bitmap of released pages: eight words from word 16.
        MetalNative.WriteWord(faults, 2, 16);
        MetalNative.WriteWord(faults, 3, 8);

        List<DeviceTable> all = [.. tables];
        if (request.Bindings.UsesFlattenedTable)
        {
            all.Add(MetalNative.CreateWordTable(DescriptorBindingKind.FlattenedResourceTable, table));
        }

        Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out var library, out error), error);
        try
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bound, new byte[PushData.ByteSize],
                shader.ArgumentLayout!, (int)Lanes, out var result, out _, out error, tables: all), error);
            var reports = MetalNative.ReadWords(faults, (int)FaultWords).Select(static (value, word) => (value, word))
                .Where(static entry => entry.value != 0 && entry.word is not (2 or 3))
                .Select(static entry => $"word {entry.word} = 0x{entry.value:X}").ToArray();
            return (result.AsSpan(ResultOffset, (int)Lanes * 4).ToArray(), reports);
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }
}
