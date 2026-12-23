// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Global loads through a base with a region (Gen5MslTranslator.AddressRegions.cs) against the page-table walk at every
/// load (SHARPEMU_MSL_ADDRESS_REGIONS=0): which programs take the form, and that both forms read the same words and
/// report the same faults wherever the base and the offsets lie.
/// </summary>
public sealed class Gen5MslAddressRegionTests
{
    private const uint Lanes = 32;
    private const int BoundBytes = 8192;
    private const int OffsetTable = 0;          // each lane's byte offset
    private const int SecondBase = 0x100;       // the base the program loads for its second round
    private const int Results = 0x400;          // 64 bytes a lane and round
    private const uint FaultWords = 0x4000;
    private const ulong PageBytes = 1ul << DeviceAddressPaging.PageBits;
    private const ulong GuestBase = 0x4000_0000;
    private const ulong GuestBytes = 4 * PageBytes;
    private const uint Untouched = 0xDEAD0000;

    // (dwords, offset): the loads of a round, into v10 up.
    private static readonly (uint Dwords, uint Offset)[] Loads = [(1, 0), (2, 4), (3, 8), (4, 0x15)];

    private static readonly Gen5MslCodegenOptions Walk = new() { AddressRegions = false };
    private static readonly Gen5MslCodegenOptions Region = new();

    private static uint GlobalLoad(uint dwords, uint offset, bool glc = false) =>
        0xDC008000u | ((dwords switch { 1 => 12u, 2 => 13u, 3 => 15u, _ => 14u }) << 18) | (glc ? 1u << 16 : 0u) | offset;

    private static uint GlobalRegisters(uint destination, uint scalarBase, uint address) =>
        (destination << 24) | (scalarBase << 16) | address;

    // Two rounds of the loads through s[4:5]: the base in user data, then the base a scalar load puts there. Every lane
    // adds its own offset (v1), under EXEC = lanes; the last load of a round overwrites v1 with its own words first.
    private static uint[] Program(uint lanes)
    {
        var words = new List<uint>
        {
            0x34040082,                         // v_lshlrev_b32 v2, 2, v0
            0x34060087,                         // v_lshlrev_b32 v3, 7, v0
        };
        for (var round = 0u; round < 2; round++)
        {
            words.AddRange([0xE0301000 | OffsetTable, 0x80020102]);     // buffer_load_dword v1, v2, s[8:11], 0 offen
            words.Add(0xBF8C3F70);                                      // s_waitcnt vmcnt(0)
            if (round == 1)
            {
                words.Add(0xBE840387);                                  // s_mov_b32 s4, 7: scratch between the bases
                words.AddRange([0xF4240104, 0xFA000000u | SecondBase]); // s_buffer_load_dwordx2 s[4:5], s[8:11], SecondBase
                words.Add(0xBF8CC07F);                                  // s_waitcnt lgkmcnt(0)
            }

            for (var index = 0u; index < 12; index++)
                words.AddRange([0x7E0002FFu | ((10 + index) << 17), Untouched + index]); // v_mov_b32 v10+index, Untouched + index
            words.AddRange([0xBEFE03FF, lanes]);                        // s_mov_b32 exec_lo, lanes
            var destination = 10u;
            foreach (var (dwords, offset) in Loads)
            {
                words.AddRange([GlobalLoad(dwords, offset), GlobalRegisters(destination, 4, 1)]);
                destination += dwords;
            }

            words.AddRange([GlobalLoad(2, 0x20), GlobalRegisters(1, 4, 1)]);            // global_load_dwordx2 v[1:2], s[4:5], v1
            words.Add(0xBF8C3F70);                                                      // s_waitcnt vmcnt(0)
            words.AddRange([0x7E000301u | (20 << 17), 0x7E000302u | (21 << 17)]);       // v_mov_b32 v20, v1; v_mov_b32 v21, v2
            words.Add(0xBEFE03C1);                                                      // s_mov_b32 exec_lo, -1
            for (var first = 0u; first < 12; first += 4)
                words.AddRange([0xE0781000u | (Results + (round * 64) + (first * 4)), 0x80020003u | ((10 + first) << 8)]); // buffer_store_dwordx4
            words.Add(0x34040082);                                                      // v_lshlrev_b32 v2, 2, v0
        }

        words.Add(0xBF810000);                  // s_endpgm
        return [.. words];
    }

    private const uint BoundAddress = 0x200000;

    private sealed record Compiled(Gen5MslShader Shader, BindingLayout Bindings, uint[] FlattenedTable);

    private static Compiled Compile(uint[] words, Gen5MslCodegenOptions options, ulong firstBase = 0, ulong secondBase = 0)
    {
        var userData = new uint[16];
        userData[4] = (uint)firstBase;
        userData[5] = (uint)(firstBase >> 32);
        userData[8] = BoundAddress;
        userData[10] = BoundBytes;
        userData[11] = 4 | (5 << 3) | (6 << 6) | (7 << 9) | (20u << 12);
        var table = Array.Empty<uint>();
        var request = Gen5ComputeFixtures.RequestOrThrow(
            Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("address-region", words, 8, BoundBytes)),
            ShaderStage.Compute, localSizeX: Lanes, 
            runtimeInputs: new ResourceRuntimeInputs { UserData = userData, ReadMemory = ReadBound, ReadCleanMemory = ReadBound },
            materializedSnapshot: snapshot => table = snapshot.FlattenedResourceTable);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return new Compiled(shader!, request.Bindings, table);

        // The scalar load's words, which the host reads ahead of the dispatch into the flattened table.
        bool ReadBound(ulong address, out uint word)
        {
            word = address == BoundAddress + SecondBase ? (uint)secondBase
                : address == BoundAddress + SecondBase + 4 ? (uint)(secondBase >> 32) : 0;
            return address is >= BoundAddress and < BoundAddress + BoundBytes;
        }
    }

    private static int Count(string text, string value) => text.Split(value).Length - 1;

    [Fact]
    public void AProgramThatLoadsManyTimesThroughOneBaseLooksItUpWhereItIsWritten()
    {
        var source = Compile(Program(0xFFFFFFFF), Region).Shader.Source;
        // One at entry for the user data and one behind the scalar load; no load walks beside them. The scratch value the
        // low half holds in between reaches no load, so it only empties the region.
        Assert.Equal(2, Count(source, "sharpemu_address_region(sharpemu_ranges"));
        Assert.Equal(1, Count(source, "sharpemu_region4 = Gen5AddressRegion{ nullptr, 0u };"));
        Assert.Equal(2 * (Loads.Length + 1), Count(source, "sharpemu_load_outside_region(sharpemu_ranges"));
        Assert.DoesNotContain("sharpemu_resolve_device_span(sharpemu_ranges", source, StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_load_device_dword(sharpemu_ranges", source, StringComparison.Ordinal);

        var walk = Compile(Program(0xFFFFFFFF), Walk).Shader.Source;
        Assert.DoesNotContain("Gen5AddressRegion", walk, StringComparison.Ordinal);
        Assert.Contains("sharpemu_resolve_device_span(sharpemu_ranges", walk, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("few")]
    [InlineData("glc")]
    [InlineData("computed")]
    [InlineData("half")]
    [InlineData("lane")]
    [InlineData("loop")]
    public void AProgramThatWouldNotGainKeepsTheWalkAtEachLoad(string shape)
    {
        var words = new List<uint> { 0x7E020280 }; // v_mov_b32 v1, 0
        words.AddRange(shape switch
        {
            "computed" => [0xBE840484u],                        // s_mov_b64 s[4:5], 4
            "half" => [0x80058105u],                            // s_add_u32 s5, s5, 1
            "lane" => [0x7E0A0501u],                            // v_readfirstlane_b32 s5, v1
            _ => Array.Empty<uint>(),
        });
        for (var index = 0u; index < (shape == "few" ? 3u : 8u); index++)
            words.AddRange([GlobalLoad(1, index * 4, glc: shape == "glc"), GlobalRegisters(10 + index, 4, 1)]);
        if (shape == "loop")
            words.AddRange([0x80048404u, 0xBF068004u, 0xBF840000u | (ushort)-(words.Count + 2)]); // s_add_u32 s4, s4, 4; s_cmp_eq_u32 s4, 0; s_cbranch_scc0 to the first load
        words.Add(0xBF810000);
        Assert.DoesNotContain("Gen5AddressRegion", Compile([.. words], Region).Shader.Source, StringComparison.Ordinal);
    }

    public enum Placement { Mapped, Unmapped, Unaligned, BelowTheRange, NearTheEnd }

    public static TheoryData<Placement, Placement, uint, int, bool> Runs()
    {
        var runs = new TheoryData<Placement, Placement, uint, int, bool>();
        foreach (var first in Enum.GetValues<Placement>())
        {
            foreach (var indexed in new[] { false, true })
            {
                runs.Add(first, Placement.Mapped, 0xFFFFFFFF, 0, indexed);
                runs.Add(Placement.Mapped, first, 0xA5A5_0FF0, 0, indexed);
            }
        }

        // The range reports its lookups: 2 is a window the submission did not name resident (bit 63), 1 a range whose
        // single copy was released (bit 62).
        runs.Add(Placement.Mapped, Placement.NearTheEnd, 0xFFFFFFFF, 2, false);
        runs.Add(Placement.Mapped, Placement.NearTheEnd, 0xFFFFFFFF, 1, false);
        return runs;
    }

    [Theory]
    [MemberData(nameof(Runs))]
    public void BothFormsReadTheSameWordsAndReportTheSameFaults(Placement first, Placement second, uint lanes, int flag, bool indexed)
    {
        ulong[] bases = [BaseOf(first), BaseOf(second)];
        var walk = Compile(Program(lanes), Walk, bases[0], bases[1]);
        var region = Compile(Program(lanes), Region, bases[0], bases[1]);
        Assert.Contains("sharpemu_address_region(sharpemu_ranges", region.Shader.Source, StringComparison.Ordinal);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            return;
        }

        Assert.True(MetalNative.IsAvailable, "The required execution gate needs a Metal device.");
        var (expected, expectedFaults) = Execute(walk, bases, flag, indexed);
        var (actual, actualFaults) = Execute(region, bases, flag, indexed);
        Assert.Equal(expected, actual);
        if (flag == 0)
        {
            Assert.Equal(expectedFaults, actualFaults);
            AssertModel(actual, bases, lanes);
            return;
        }

        // How often a flagged range is looked up is the shader's business (word 0 counts the window's lookups, word 1
        // the released range's); that it is, and for which granule or page, is what the host reads.
        var counter = flag == 2 ? 0 : 1;
        Assert.NotEqual(0u, expectedFaults[counter]);
        Assert.NotEqual(0u, actualFaults[counter]);
        expectedFaults[counter] = actualFaults[counter] = 0;
        Assert.Equal(expectedFaults, actualFaults);
    }

    private static ulong BaseOf(Placement placement) => placement switch
    {
        Placement.Mapped => GuestBase + 0x40,
        Placement.Unmapped => GuestBase + GuestBytes + 0x10_0000,
        Placement.Unaligned => GuestBase + 0x42,
        Placement.BelowTheRange => GuestBase - 0x20,
        _ => GuestBase + GuestBytes - 0x30,
    };

    // Dword and byte offsets inside the first page, across page boundaries, at and past the end of the base's range (in the
    // three ranges behind it and past them), and ones a 32-bit sum with the instruction's offset would wrap.
    private static uint OffsetOf(int lane) => lane switch
    {
        < 8 => (uint)lane * 5,
        < 16 => (uint)PageBytes - 0x40 - 16 + ((uint)(lane - 8) * 4),
        < 24 => (uint)GuestBytes - 0x40 - 0x28 + ((uint)(lane - 16) * 7),
        28 => 0xFFFFFFFC,
        29 => 0xFFFFFFE4,
        30 => 0x80000000,
        31 => 0x7FFFFFF0,
        _ => (uint)GuestBytes + ((uint)(lane - 23) * 0x5000),
    };

    private static uint GuestWord(ulong offset) => 0x9E37_0000u ^ ((uint)(offset / 4) * 0x0101_0101u);

    // CreateGuestMapping's trailing ranges: a hole of one page, then three one-page ranges on the guest's first page.
    private static uint Word(ulong address) =>
        address - GuestBase < GuestBytes ? GuestWord(address - GuestBase)
        : address - (GuestBase + GuestBytes + PageBytes) < 3 * PageBytes ? GuestWord((address - GuestBase) % PageBytes)
        : 0u;

    private static void AssertModel(byte[] result, ulong[] bases, uint lanes)
    {
        for (var lane = 0; lane < Lanes; lane++)
        {
            for (var round = 0; round < 2; round++)
            {
                var words = Enumerable.Range(0, 12).Select(index => Untouched + (uint)index).ToArray();
                if ((lanes >> lane & 1) != 0)
                {
                    var next = 0;
                    foreach (var (dwords, offset) in Loads.Append((2u, 0x20u)))
                    {
                        var address = (bases[round] + OffsetOf(lane) + offset) & ~3ul;
                        for (var index = 0u; index < dwords; index++)
                            words[next++] = Word(address + (index * 4));
                    }
                }

                var stored = Enumerable.Range(0, 12).Select(index =>
                    BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(Results + (lane * 128) + (round * 64) + (index * 4))));
                Assert.Equal(words, stored);
            }
        }
    }

    private static (byte[] Result, uint[] Faults) Execute(Compiled compiled, ulong[] bases, int flag, bool indexed)
    {
        var (shader, bindings, table) = compiled;
        var guest = new byte[GuestBytes];
        for (var offset = 0; offset < guest.Length; offset += 4)
            BinaryPrimitives.WriteUInt32LittleEndian(guest.AsSpan(offset), GuestWord((ulong)offset));
        var bound = new byte[BoundBytes];
        for (var lane = 0; lane < Lanes; lane++)
            BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(OffsetTable + (lane * 4)), OffsetOf(lane));

        var (tables, faults) = MetalNative.CreateGuestMapping(GuestBase, guest, FaultWords, trailingRanges: 3, indexed: indexed);
        if (flag != 0)
        {
            MetalNative.WriteWord(tables[0].Buffer, 3, ((uint)flag << 30) | 5u); // granule or backing page 5
            MetalNative.WriteWord(faults, 2, 16);                                // the released pages' bitmap: words 16 to 23
            MetalNative.WriteWord(faults, 3, 8);
        }

        Assert.True(bindings.UsesPushData);
        Assert.True(bindings.UsesFlattenedTable);
        var pushData = new byte[PushData.ByteSize];
        for (var index = 0; index < bindings.UserDataRegisters.Count; index++)
        {
            var value = bindings.UserDataRegisters[index] switch { 4 => (uint)bases[0], 5 => (uint)(bases[0] >> 32), _ => 0u };
            BinaryPrimitives.WriteUInt32LittleEndian(pushData.AsSpan((int)(bindings.PushDataStartDword + index) * 4), value);
        }

        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var error), error);
        try
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bound, pushData,
                shader.ArgumentLayout!, Lanes, out var result, out _, out error,
                tables: [.. tables, MetalNative.CreateWordTable(DescriptorBindingKind.FlattenedResourceTable, table)]), error);
            return (result, MetalNative.ReadWords(faults, (int)FaultWords));
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }
}
