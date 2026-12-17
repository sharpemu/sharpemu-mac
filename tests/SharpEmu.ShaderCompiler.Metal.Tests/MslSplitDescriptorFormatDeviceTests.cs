// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

// Formatted accesses through a split (GCN) V# read from guest memory, executed on the device: the Metal twins of
// upstream's DeviceAddressShaderTests.RuntimeFormattedDescriptorsRespectTheirFormatEncoding and
// GcnComputeDeviceTests.SpilledGnmFormattedStoreKeepsItsGcnFormatWidth (3b5896ee4). GcnStorageImageLowering marks every
// buffer access of a GCN program SplitDescriptorFormat: word 3 bits 15-18 are DATA_FORMAT and 12-14 NUM_FORMAT, not the
// unified format. A formatted access decodes the pair as GCN descriptor normalization does; a typed access is bound
// exactly when DATA_FORMAT is not INVALID.
public sealed class MslSplitDescriptorFormatDeviceTests(ITestOutputHelper output)
{
    private const int Lanes = 4;
    private const int BoundBytes = 2048;
    private const int ValueOffset = 1024;
    private const ulong GuestBase = 0x4000_0000;
    private const int GuestBytes = 1 << 14;
    private const int DeviceBufferOffset = 0x1000;
    private const uint Identity = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    private static readonly float[] Element = [0.25f, -2.5f, 123.75f, 1f];

    // 77 is unified 32_32_32_32 FLOAT; split 119 is DATA_FORMAT 14 (32_32_32_32) NUM_FORMAT 7 (FLOAT) and 111 is
    // 13 (32_32_32) FLOAT, whose missing W reads 1.0. Unsplit, 119 and 111 are no buffer format at all.
    [Theory]
    [InlineData(false, 77u)]
    [InlineData(true, 119u)]
    [InlineData(true, 111u)]
    public void RuntimeFormattedDescriptorsRespectTheirFormatEncoding(bool split, uint field)
    {
        var loaded = RunLoad(split, field, typedFormat: null);
        if (loaded is null) return;
        for (var lane = 0; lane < Lanes; lane++)
        {
            Assert.Equal(Element, loaded[lane].Select(BitConverter.UInt32BitsToSingle).ToArray());
        }
    }

    // Split 0x24 is DATA_FORMAT 4 (32) NUM_FORMAT 4 (UINT): X is the raw dword, Y and Z are missing and W is integer
    // one. Unsplit, 0x24 (36) is 10_11_11 FLOAT, which decodes the same dword as three small floats.
    [Fact]
    public void ASplitFieldIsNotReadAsAUnifiedFormat()
    {
        var split = RunLoad(true, 0x24, typedFormat: null);
        var unified = RunLoad(false, 0x24, typedFormat: null);
        if (split is null || unified is null) return;
        uint[] expected = [BitConverter.SingleToUInt32Bits(Element[0]), 0, 0, 1];
        for (var lane = 0; lane < Lanes; lane++)
        {
            Assert.Equal(expected, split[lane]);
            Assert.NotEqual(expected, unified[lane]);
        }
    }

    // DATA_FORMAT INVALID with a nonzero NUM_FORMAT (field 4, UINT) is unbound, as GCN normalization reads it (unified
    // 0): the load reads what an unsplit V# with format 0 reads, not the field's unified format 4 (8 SSCALED).
    [Fact]
    public void ASplitInvalidDataFormatReadsAsAnUnboundDescriptor()
    {
        var split = RunLoad(true, 4, typedFormat: null);
        var invalid = RunLoad(false, 0, typedFormat: null);
        var unified = RunLoad(false, 4, typedFormat: null);
        if (split is null || invalid is null || unified is null) return;
        for (var lane = 0; lane < Lanes; lane++)
        {
            Assert.Equal(invalid[lane], split[lane]);
            Assert.NotEqual(invalid[lane], unified[lane]);
        }
    }

    // A typed load (77, 32_32_32_32 FLOAT) converts with its own format; the V# only says whether it is bound. Split,
    // that is DATA_FORMAT != 0: field 0x20 (DATA_FORMAT 4, NUM_FORMAT UNORM, a pair with no unified format) is bound,
    // field 4 (DATA_FORMAT 0, NUM_FORMAT UINT) is not.
    [Theory]
    [InlineData(0x20u, true)]
    [InlineData(0x04u, false)]
    [InlineData(0x77u, true)]
    public void ASplitTypedLoadIsBoundByItsDataFormat(uint field, bool bound)
    {
        var loaded = RunLoad(true, field, typedFormat: 77);
        if (loaded is null) return;
        var expected = bound ? Element.Select(BitConverter.SingleToUInt32Bits).ToArray() : new uint[4];
        for (var lane = 0; lane < Lanes; lane++)
        {
            Assert.Equal(expected, loaded[lane]);
        }
    }

    // BUFFER_STORE_FORMAT_X of 0xAB. Split 12 is DATA_FORMAT 1 (8) UINT: one byte. Split 0x24 is 32 UINT: the dword.
    // Split 4 (DATA_FORMAT INVALID) stores nothing. Unsplit 12 is 16 SINT: two bytes.
    [Theory]
    [InlineData(true, 12u, 0xCCCCCCABu)]
    [InlineData(true, 0x24u, 0x000000ABu)]
    [InlineData(true, 4u, 0xCCCCCCCCu)]
    [InlineData(false, 12u, 0xCCCC00ABu)]
    public void ASplitFormattedStoreKeepsItsGcnFormatWidth(bool split, uint field, uint expected)
    {
        // buffer_store_format_x v4, v1, s[12:15], 0 offen
        var stored = RunStore(0xE0101000, split, field);
        if (stored is null) return;
        for (var lane = 0; lane < Lanes; lane++)
        {
            Assert.True(expected == stored[lane], $"lane {lane}: 0x{stored[lane]:X8}");
        }
    }

    // Word 3 bits 28-29 of a split (GCN) V# are MTYPE, not RDNA's OOB_SELECT: no value of them selects a bounds mode.
    // As upstream's device path (Gen5SpirvTranslator.LoadDeviceBufferDescriptor), an access is in range when its bytes
    // end within stride == 0 ? NUM_RECORDS : NUM_RECORDS * stride. Lane L reaches dword L of a V# three dwords long
    // (12 bytes at stride 0 through OFFEN, three 4-byte records through IDXEN): lane 3 is one element past the end. A
    // raw access is in range whatever the format field says, DATA_FORMAT INVALID (field 0) included.
    public static TheoryData<uint, uint, uint> GcnRanges()
    {
        var data = new TheoryData<uint, uint, uint>();
        foreach (var memoryType in new[] { 0u, 1u, 2u, 3u })
            foreach (var stride in new[] { 0u, 4u })
                foreach (var field in new[] { 0x24u, 0u })
                    data.Add(memoryType, stride, field);
        return data;
    }

    [Theory]
    [MemberData(nameof(GcnRanges))]
    public void ASplitRuntimeLoadIsInRangeByItsByteFootprint(uint memoryType, uint stride, uint field)
    {
        // buffer_load_dword v4, v2, s[12:15], 0 offen, or v0 idxen
        var load = stride == 0 ? new[] { 0xE0301000u, 0x80030402u } : [0xE0302000u, 0x80030400u];
        uint[] words =
        [
            .. DescriptorLoad,
            0x34040082,                         // v_lshlrev_b32 v2, 2, v0
            .. load,
            0xBF8C3F70,                         // s_waitcnt vmcnt(0)
            0xE0701000, 0x80020402,             // buffer_store_dword v4, v2, s[8:11], 0 offen
            0xBF810000,                         // s_endpgm
        ];
        var guest = Enumerable.Repeat((byte)0xCC, GuestBytes).ToArray();
        WriteDescriptor(guest, stride << 16, stride == 0 ? 12u : 3u, field, memoryType);
        for (var lane = 0; lane < Lanes; lane++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(guest.AsSpan(DeviceBufferOffset + lane * 4), RangeDword(lane));
        }

        var result = Run(words, split: true, guest, Bound([]), out _);
        if (result is null) return;
        for (var lane = 0; lane < Lanes; lane++)
        {
            var expected = lane < 3 ? RangeDword(lane) : 0u;
            var loaded = BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(lane * 4));
            Assert.True(expected == loaded, $"lane {lane}: 0x{loaded:X8}, expected 0x{expected:X8}");
        }
    }

    [Theory]
    [MemberData(nameof(GcnRanges))]
    public void ASplitRuntimeStoreIsInRangeByItsByteFootprint(uint memoryType, uint stride, uint field)
    {
        // buffer_store_dword v4, v2, s[12:15], 0 offen, or v0 idxen
        var store = stride == 0 ? new[] { 0xE0701000u, 0x80030402u } : [0xE0702000u, 0x80030400u];
        uint[] words =
        [
            .. DescriptorLoad,
            0x34040082,                         // v_lshlrev_b32 v2, 2, v0
            0xE0301400, 0x80020402,             // buffer_load_dword v4, v2, s[8:11], 0 offen offset:1024
            0xBF8C3F70,                         // s_waitcnt vmcnt(0)
            .. store,
            0xBF810000,                         // s_endpgm
        ];
        var guest = Enumerable.Repeat((byte)0xCC, GuestBytes).ToArray();
        WriteDescriptor(guest, stride << 16, stride == 0 ? 12u : 3u, field, memoryType);
        var values = Enumerable.Range(0, Lanes).Select(RangeDword).ToArray();
        if (Run(words, split: true, guest, Bound(values), out var tables) is null) return;
        var stored = MetalNative.ReadWords(tables![0].Residents[0], (DeviceBufferOffset / 4) + Lanes)[(DeviceBufferOffset / 4)..];
        for (var lane = 0; lane < Lanes; lane++)
        {
            var expected = lane < 3 ? values[lane] : 0xCCCCCCCCu;
            Assert.True(expected == stored[lane], $"lane {lane}: 0x{stored[lane]:X8}, expected 0x{expected:X8}");
        }
    }

    // The same rule through a bound split V# (in user data, so a host binding): its range is the byte footprint the host
    // binds, BoundBytes here at stride 0 and at stride 4, whatever its MTYPE bits. Lanes 0-1 load the last two dwords and
    // lanes 2-3 one and two elements past the end (zero); then lanes 0-1 store there and lanes 2-3 past the end.
    [Theory]
    [MemberData(nameof(GcnRanges))]
    public void ABoundSplitAccessIsInRangeByItsByteFootprint(uint memoryType, uint stride, uint field)
    {
        uint[] words =
        [
            0x34040082,                         // v_lshlrev_b32 v2, 2, v0
            0xE03017F8, 0x80020402,             // buffer_load_dword v4, v2, s[8:11], 0 offen offset:2040
            0x4A0C00FF, 0x000000A0,             // v_add_nc_u32 v6, 0xA0, v0
            0xBF8C3F70,                         // s_waitcnt vmcnt(0)
            0xE0701000, 0x80020402,             // buffer_store_dword v4, v2, s[8:11], 0 offen
            0xE07017F8, 0x80020602,             // buffer_store_dword v6, v2, s[8:11], 0 offen offset:2040
            0xBF810000,                         // s_endpgm
        ];
        var bound = Enumerable.Repeat((byte)0xCC, BoundBytes).ToArray();
        BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(BoundBytes - 8), RangeDword(0));
        BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(BoundBytes - 4), RangeDword(1));
        var guest = Enumerable.Repeat((byte)0xCC, GuestBytes).ToArray();
        var result = Run(words, split: true, guest, bound, out _, splitResource: 8,
            boundWord1: stride << 16, boundRecords: stride == 0 ? BoundBytes : BoundBytes / stride, boundWord3: Identity | (field << 12) | (memoryType << 28));
        if (result is null) return;
        uint[] expected = [RangeDword(0), RangeDword(1), 0, 0];
        for (var lane = 0; lane < Lanes; lane++)
        {
            var loaded = BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(lane * 4));
            Assert.True(expected[lane] == loaded, $"lane {lane}: 0x{loaded:X8}, expected 0x{expected[lane]:X8}");
        }

        Assert.Equal(0xA0u, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(BoundBytes - 8)));
        Assert.Equal(0xA1u, BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(BoundBytes - 4)));
    }

    private static uint RangeDword(int index) => 0x5EED0000u + (uint)index;

    // v[4:7] = the formatted load of element 0 through s[12:15]; each lane stores them at lane * 16 of the bound buffer.
    private uint[][]? RunLoad(bool split, uint field, uint? typedFormat)
    {
        // buffer_load_format_xyzw v[4:7], off, s[12:15], 0 or tbuffer_load_format_xyzw with the typed format
        var load = typedFormat is { } format ? 0xE8030000u | (format << 19) : 0xE00C0000u;
        uint[] words =
        [
            .. DescriptorLoad,
            load, 0x80030400,
            0xBF8C3F70,                         // s_waitcnt vmcnt(0)
            0x34020084,                         // v_lshlrev_b32 v1, 4, v0
            0xE0781000, 0x80020401,             // buffer_store_dwordx4 v[4:7], v1, s[8:11], 0 offen
            0xBF810000,                         // s_endpgm
        ];
        var guest = Enumerable.Repeat((byte)0xCC, GuestBytes).ToArray();
        WriteDescriptor(guest, (16u << 16), 1, field, oobSelect: 0);
        for (var component = 0; component < Element.Length; component++)
        {
            BinaryPrimitives.WriteSingleLittleEndian(guest.AsSpan(DeviceBufferOffset + component * 4), Element[component]);
        }

        var result = Run(words, split, guest, Bound([]), out _);
        if (result is null) return null;
        return Enumerable.Range(0, Lanes)
            .Select(lane => Enumerable.Range(0, 4)
                .Select(component => BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(lane * 16 + component * 4))).ToArray())
            .ToArray();
    }

    private uint[]? RunStore(uint storeWord, bool split, uint field)
    {
        uint[] words =
        [
            .. DescriptorLoad,
            0x34020082,                         // v_lshlrev_b32 v1, 2, v0
            0xE0301400, 0x80020401,             // buffer_load_dword v4, v1, s[8:11], 0 offen offset:1024
            0xBF8C3F70,                         // s_waitcnt vmcnt(0)
            storeWord, 0x80030401,              // the store of v4 at v1 through s[12:15]
            0xBF810000,                         // s_endpgm
        ];
        var guest = Enumerable.Repeat((byte)0xCC, GuestBytes).ToArray();
        WriteDescriptor(guest, 0, 0x1000, field, oobSelect: 3);
        if (Run(words, split, guest, Bound(Enumerable.Repeat(0xABu, Lanes).ToArray()), out var tables) is null) return null;
        return MetalNative.ReadWords(tables![0].Residents[0], (DeviceBufferOffset / 4) + Lanes)[(DeviceBufferOffset / 4)..];
    }

    // s[12:15] = the V# at guest address 0 (the bound buffer's last dword names the guest base).
    private static readonly uint[] DescriptorLoad =
    [
        0xE03003FC, 0x80020300,                 // buffer_load_dword v3, off, s[8:11], 0 offset:1020
        0xBF8C3F70,                             // s_waitcnt vmcnt(0)
        0x7E080503,                             // v_readfirstlane_b32 s4, v3
        0xBE850380,                             // s_mov_b32 s5, 0
        0xF4080302, 0xFA000000,                 // s_load_dwordx4 s[12:15], s[4:5], 0x0
        0xBF8CC07F,                             // s_waitcnt lgkmcnt(0)
    ];

    // Word 3 bits 28-29 are the RDNA OOB_SELECT the device path reads (on a GCN V# they are MTYPE): 0 checks the index
    // and the offset against the stride, 3 the raw byte offset against NUM_RECORDS.
    private static void WriteDescriptor(byte[] guest, uint word1, uint records, uint field, uint oobSelect)
    {
        var descriptor = new uint[] { (uint)(GuestBase + DeviceBufferOffset), word1, records, Identity | (field << 12) | (oobSelect << 28) };
        for (var word = 0; word < descriptor.Length; word++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(guest.AsSpan(word * 4), descriptor[word]);
        }
    }

    private static byte[] Bound(uint[] values)
    {
        var bound = Enumerable.Repeat((byte)0xCC, BoundBytes).ToArray();
        for (var lane = 0; lane < values.Length; lane++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(ValueOffset + lane * 4), values[lane]);
        }

        BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(1020), (uint)GuestBase);
        return bound;
    }

    private byte[]? Run(uint[] words, bool split, byte[] guest, byte[] bound, out IReadOnlyList<DeviceTable>? tables,
        uint splitResource = 12, uint boundWord1 = 0, uint boundRecords = BoundBytes, uint boundWord3 = Identity | (20u << 12))
    {
        tables = null;
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("split-format", words, 8, BoundBytes));
        // The accesses under test are the ones through s[12:15] (or the bound s[8:11]); GcnStorageImageLowering marks
        // every buffer access of a GCN program split.
        program = program with
        {
            Instructions = program.Instructions.Select(instruction =>
                split && instruction.Control is Gen5BufferMemoryControl control && control.ScalarResource == splitResource
                    ? instruction with { Control = control with { SplitDescriptorFormat = true } }
                    : instruction).ToArray(),
        };
        var marked = program.Instructions.Count(instruction =>
            instruction.Control is Gen5BufferMemoryControl { SplitDescriptorFormat: true });
        var throughResource = program.Instructions.Count(instruction =>
            instruction.Control is Gen5BufferMemoryControl control && control.ScalarResource == splitResource);
        Assert.Equal(split ? throughResource : 0, marked);

        var userData = new uint[16];
        userData[8] = 0x200000;
        userData[9] = boundWord1;
        userData[10] = boundRecords;
        userData[11] = boundWord3;
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Compute,
            localSizeX: Lanes, runtimeInputs: new ResourceRuntimeInputs { UserData = userData });
        Assert.Equal(splitResource == 12, request.Memory.Entries.Any(access => access.DeviceDescriptor));
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        Assert.Equal(split && program.Instructions.Any(instruction =>
                instruction.Opcode.StartsWith("BufferLoadFormat", StringComparison.Ordinal) ||
                instruction.Opcode.StartsWith("BufferStoreFormat", StringComparison.Ordinal)),
            shader!.Source.Contains("sharpemu_gcn_split_formats[128]", StringComparison.Ordinal));
        if (!RequireDevice()) return null;

        var (mapped, _) = MetalNative.CreateGuestMapping(GuestBase, guest, 0x1000);
        tables = mapped;
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        try
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bound,
                new byte[PushData.ByteSize], shader.ArgumentLayout!, Lanes, out var result, out _, out var runError,
                tables: mapped), runError);
            return result;
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }

    private bool RequireDevice()
    {
        if (MetalNative.IsAvailable) return true;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "The required gate cannot run the split descriptor format test without a Metal device.");
        output.WriteLine("No Metal device on this host; the split descriptor format test skipped.");
        return false;
    }
}
