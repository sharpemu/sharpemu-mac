// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// BUFFER_LOAD_FORMAT_* and TBUFFER_LOAD_FORMAT_* through a V# the program loads itself (sharpemu_device_format_fetch, device_format_fetch_prelude.msl)
/// against the decoder that emits every component at the load: a program that walks random V#s, each with its own format,
/// destination selectors, stride, swizzle, OOB_SELECT and alignment, stores the same words in both forms.
/// </summary>
public sealed partial class MslDeviceFormatFetchTests(ITestOutputHelper output)
{
    private const int Lanes = 32;
    private const int Page = 1 << DeviceAddressPaging.PageBits;
    private const ulong GuestBase = 0x4000_0000;
    private const int RecordBytes = 32;
    private const int InputBase = 16;
    private const uint Identity = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    private const uint FaultWords = 0x1000;
    private const uint LoadXyzw = 0xE00C3000;       // buffer_load_format_xyzw idxen offen
    private const string Fetch = "sharpemu_device_format_fetch(sharpemu_ranges";
    private const string ComponentLoad = "sharpemu_load_device_unaligned(sharpemu_ranges";

    private static readonly Gen5MslCodegenOptions Once = new();
    private static readonly Gen5MslCodegenOptions EachComponent = new() { DeviceFormatFetch = false };

    /// <summary>One V# with its scalar offset, and the index and offset registers of every lane.</summary>
    private sealed record Access(uint[] Descriptor, uint ScalarOffset, uint[] Index, uint[] Offset);

    // buffer_load_format_x .. xyzw, and the D16 forms, with an instruction offset
    [Theory]
    [InlineData(0x00u, 0u)]
    [InlineData(0x01u, 0u)]
    [InlineData(0x02u, 5u)]
    [InlineData(0x03u, 0u)]
    [InlineData(0x03u, 8u)]
    [InlineData(0x80u, 0u)]
    [InlineData(0x82u, 0u)]
    [InlineData(0x83u, 2u)]
    public void ALoadThatReadsItsElementOnce_StoresWhatEveryComponentOnItsOwnDid(uint opcode, uint instructionOffset) =>
        AssertSameWords(0xE0003000 | (opcode << 18) | instructionOffset, (int)opcode);

    // tbuffer_load_format_x .. xyzw converts with its own format, whatever the V#'s is; formats of one to four components
    // of every width, and the xyzw of one that lacks some.
    [Theory]
    [InlineData(0u, 22u)]   // x, 32 FLOAT
    [InlineData(1u, 24u)]   // xy, 16_16 SNORM
    [InlineData(1u, 14u)]   // xy, 8_8 UNORM
    [InlineData(2u, 36u)]   // xyz, 10_11_11 FLOAT
    [InlineData(3u, 24u)]   // xyzw, 16_16 SNORM
    [InlineData(3u, 50u)]   // xyzw, 2_10_10_10
    [InlineData(3u, 56u)]   // xyzw, 8_8_8_8 UNORM
    [InlineData(3u, 71u)]   // xyzw, 16_16_16_16 FLOAT
    [InlineData(3u, 77u)]   // xyzw, 32_32_32_32 FLOAT
    public void ATypedLoadThatReadsItsElementOnce_StoresWhatEveryComponentOnItsOwnDid(uint opcode, uint format) =>
        AssertSameWords(0xE8003000 | (format << 19) | (opcode << 16), (int)(100 + opcode));

    private void AssertSameWords(uint load, int seed) => AssertSameWords(load, seed, Once, EachComponent);

    private void AssertSameWords(uint load, int seed, Gen5MslCodegenOptions shared, Gen5MslCodegenOptions alone, uint[]? loads = null)
    {
        const int records = 1024;
        const int descriptorPages = records * RecordBytes / Page;
        const int dataPages = 3;
        var random = new Random(unchecked((seed * 31) + (int)(load & 0xFFF)));
        var guest = new byte[(descriptorPages + dataPages) * Page];
        random.NextBytes(guest);
        var data = GuestBase + descriptorPages * Page;
        var accesses = Enumerable.Range(0, records).Select(_ => loads is null ? RandomAccess(random, data, dataPages) : RandomScalarAccess(random, data, dataPages)).ToArray();

        var once = Run(accesses, load, guest, shared, out var faults, loads: loads);
        var each = Run(accesses, load, guest, alone, out var eachFaults, loads: loads);
        if (once is null || each is null) return;
        var raw = shared.SharedLoadTests != alone.SharedLoadTests;
        var wrong = new List<string>();
        var read = 0;
        for (var at = 0; at < once.Length; at += 4)
        {
            // A raw load of two or three dwords leaves what the other registers held: its first dword counts.
            read += each.AsSpan(at, raw ? 1 : 4).IndexOfAnyExcept(0u, 1u, 0x3F800000u) >= 0 ? 1 : 0;
            if (!once.AsSpan(at, 4).SequenceEqual(each.AsSpan(at, 4)))
            {
                var access = accesses[at / 4 / Lanes];
                var lane = at / 4 % Lanes;
                wrong.Add($"V# {Hex(access.Descriptor)} soffset {access.ScalarOffset:X} index {access.Index[lane]:X} offset {access.Offset[lane]:X}: " +
                    $"{Hex(once[at..(at + 4)])}, each component {Hex(each[at..(at + 4)])}");
            }
        }

        output.WriteLine($"{read} of {once.Length / 4} loads returned data");
        Assert.True(wrong.Count == 0, $"{wrong.Count} differ\n{string.Join('\n', wrong.Take(8))}");
        if (raw)
        {
            Assert.Equal(eachFaults, faults);
        }
        else
        {
            // The decoder of every component also looks up those no destination selects and those of an element it then drops.
            Assert.All(faults!.Zip(eachFaults!), static pair => Assert.Equal(0u, pair.First & ~pair.Second));
        }

        Assert.True(read > once.Length / 4 / 5, $"only {read} of {once.Length / 4} loads returned data");
    }

    // An element on a page the table does not map reads zero and names the page, so the host maps it; one that starts on a
    // mapped page and ends on the next names that one.
    [Theory]
    [InlineData(0, 0u)]
    [InlineData(-8, 0u)]
    [InlineData(-6, 0u)]
    public void AnElementOnAnUnmappedPageRecordsThatPage(int start, uint expectedLast)
    {
        var guest = Enumerable.Repeat((byte)0x5A, 2 * Page).ToArray();
        var end = GuestBase + 2 * Page;
        var access = new Access([(uint)((long)end + start), 16u << 16, 1, Identity | (77u << 12)], 0, new uint[Lanes], new uint[Lanes]);
        var once = Run([access], LoadXyzw, guest, Once, out var faults);
        var each = Run([access], LoadXyzw, guest, EachComponent, out var eachFaults);
        if (once is null || each is null) return;
        Assert.Equal(each, once);
        Assert.Equal(expectedLast, once[3]);
        var page = (uint)(end >> DeviceAddressPaging.PageBits);
        Assert.NotEqual(0u, faults![page >> 5] & (1u << (int)(page & 31)));
        Assert.Equal(eachFaults, faults);
    }

    // Lanes that are off hold addresses the program never uses: they must not reach the page table.
    [Fact]
    public void OnlyTheLanesExecHasOnFetch()
    {
        var shader = Compile(Program(1, LoadXyzw, onlyLaneZero: true), 1, Once);
        Assert.Contains("exec ? sharpemu_device_format_fetch(", shader.Source, StringComparison.Ordinal);
        var guest = Enumerable.Repeat((byte)0x5A, 2 * Page).ToArray();
        // Lane 0 reads the mapped element; the others' index leads to the page after the mapping.
        var access = new Access([(uint)(GuestBase + Page), 16u << 16, 0x10000, Identity | (77u << 12)], 0,
            Enumerable.Range(0, Lanes).Select(static lane => lane == 0 ? 0u : (uint)Page / 16).ToArray(), new uint[Lanes]);
        var stored = Run([access], LoadXyzw, guest, Once, out var faults, onlyLaneZero: true);
        if (stored is null) return;
        Assert.Equal(0x5A5A5A5Au, stored[0]);
        Assert.All(faults!, static word => Assert.Equal(0u, word));
    }

    [Theory]
    [InlineData(LoadXyzw)]
    [InlineData(0xE8033000 | (56u << 19))]          // tbuffer_load_format_xyzw, 8_8_8_8 UNORM
    public void TheElementIsLookedUpOnceInTheEmittedProgram(uint load)
    {
        var once = Compile(Program(1, load), 1, Once).Source;
        var each = Compile(Program(1, load), 1, EachComponent).Source;
        Assert.Equal(1, Count(once, Fetch));
        Assert.Equal(0, Count(once, ComponentLoad));
        Assert.Equal(0, Count(each, "sharpemu_device_format_fetch"));
        Assert.Equal(4, Count(each, ComponentLoad));
    }

    // A vertex program fetches its attributes through a V# it loaded in the same way.
    [Fact]
    public void AVertexProgramReadsItsElementOnceToo()
    {
        uint[] words =
        [
            0x7E080505,                             // v_readfirstlane_b32 s4, v5
            0xBE850380,                             // s_mov_b32 s5, 0
            0xF4080302, 0xFA000000,                 // s_load_dwordx4 s[12:15], s[4:5], 0
            0xBF8CC07F,                             // s_waitcnt lgkmcnt(0)
            0xE00C2000, 0x80030805,                 // buffer_load_format_xyzw v[8:11], v5, s[12:15], 0 idxen
            0xBF8C3F70,                             // s_waitcnt vmcnt(0)
            0xF80008CF, 0x0B0A0908,                 // exp pos0 v8, v9, v10, v11 done
            0xBF810000,                             // s_endpgm
        ];
        var shader = Gen5ComputeFixtures.CompileStageRequestOrThrow(words, ShaderStage.Vertex);
        Assert.Equal(1, Count(shader.Source, Fetch));
        Assert.Equal(0, Count(shader.Source, ComponentLoad));
        if (!RequireDevice()) return;
        Assert.True(MetalNative.CompilesOnDevice(shader.Source, out var error), error);
    }

    // A program with many device-address dwords keeps its page-table walks out of line; the fetch holds one of them.
    [Fact]
    public void TheFetchIsOutOfLineWhereDeviceAddressesAre()
    {
        var source = Gen5MslTranslator.RenderModulePreludes(Gen5MslPreludes.All, Once, outOfLineDeviceAddresses: true) + "kernel void empty() {}\n";
        Assert.Contains("__attribute__((noinline)) static uint4 sharpemu_device_format_fetch(", source, StringComparison.Ordinal);
        Assert.Contains("static inline uint4 sharpemu_device_format_fetch(", Gen5MslTranslator.RenderModulePreludes(Gen5MslPreludes.All), StringComparison.Ordinal);
        if (!RequireDevice()) return;
        Assert.True(MetalNative.CompilesOnDevice(source, out var error), error);
    }

    private static Access RandomAccess(Random random, ulong data, int dataPages)
    {
        T Pick<T>(params T[] values) => values[random.Next(values.Length)];
        var place = Pick(0, 0, 0, 1, 2) switch
        {
            0 => random.Next(0, Page),
            1 => Page - random.Next(1, 40),                 // across two mapped pages
            _ => (dataPages * Page) - random.Next(1, 40),   // into the page after the mapping
        };
        var start = data + (ulong)(place & ~Pick(0, 1, 3, 3, 15));
        var stride = (uint)Pick(0, 1, 2, 4, 4, 8, 12, 16, 16, 16, 20, 32, random.Next(0, 65), 0x3FFF);
        var swizzle = random.Next(5) == 0 ? 0x80000000u : 0u;
        var selectors = random.Next(3) != 0 ? Identity : (uint)random.Next(0x1000);
        var format = random.Next(12) == 0 ? (uint)random.Next(128) : (uint)random.Next(1, 78);
        var word3 = selectors | (format << 12) | ((uint)random.Next(4) << 21) |
            (random.Next(8) == 0 ? 1u << 23 : 0u) | ((uint)random.Next(4) << 28);
        var records = (uint)Pick(random.Next(0, 40), random.Next(0, 40), 0x400, 0x100000);
        var scalarOffset = Pick(0u, 0u, 0u, 4u, (uint)random.Next(64), 0xFFFFFFF0u);
        return new Access([(uint)start, (stride << 16) | swizzle, records, word3], scalarOffset,
            Enumerable.Range(0, Lanes).Select(_ => random.Next(16) == 0 ? Pick(0xFFFFFFFFu, 0x10000000u, (uint)random.Next()) : (uint)random.Next(24)).ToArray(),
            Enumerable.Range(0, Lanes).Select(_ => random.Next(12) == 0 ? 0xFFFFFFFFu - (uint)random.Next(24) : (uint)Pick(0, 0, 4, 8, random.Next(20))).ToArray());
    }

    private static uint[] Program(int records, uint load, bool onlyLaneZero = false, uint[]? loads = null)
    {
        var words = new List<uint>
        {
            0xE0300000, 0x80020300,                 // buffer_load_dword v3, off, s[8:11], 0: the guest base
            0xBF8C3F70,                             // s_waitcnt vmcnt(0)
            0x7E080503,                             // v_readfirstlane_b32 s4, v3
            0xBE850380,                             // s_mov_b32 s5, 0
            0xBE860380,                             // s_mov_b32 s6, 0
            0x34020083,                             // v_lshlrev_b32 v1, 3, v0
            0x34040084,                             // v_lshlrev_b32 v2, 4, v0
        };
        var top = words.Count;
        words.AddRange(
        [
            0x8F078506,                             // s_lshl_b32 s7, s6, 5
            0xF40C0302, 0x0E000000,                 // s_load_dwordx8 s[12:19], s[4:5], s7
            0x8F148806,                             // s_lshl_b32 s20, s6, 8
            0x4A080214,                             // v_add_nc_u32 v4, s20, v1
            0xE0341000 | InputBase, 0x80020604,     // buffer_load_dwordx2 v[6:7], v4, s[8:11], 0 offen offset:16
            0x7E1002FF, 0x11112222,                 // v_mov_b32 v8 .. v11
            0x7E1202FF, 0x33334444,
            0x7E1402FF, 0x55556666,
            0x7E1602FF, 0x77778888,
            0xBF8C0000,                             // s_waitcnt 0
        ]);
        if (onlyLaneZero)
        {
            words.Add(0x7DA40080);                  // v_cmpx_eq_u32 0, v0
        }

        words.AddRange(loads ?? [load, 0x10030806]); // the load of v[8:11] at v[6:7] through s[12:15], s16 idxen offen
        words.AddRange(
        [
            0xBF8C3F70,                             // s_waitcnt vmcnt(0)
            0x8F148906,                             // s_lshl_b32 s20, s6, 9
            0x4A0A0414,                             // v_add_nc_u32 v5, s20, v2
            0x4A0A0AFF, (uint)OutputBase(records),  // v_add_nc_u32 v5, outputs, v5
            0xE0781000, 0x80020805,                 // buffer_store_dwordx4 v[8:11], v5, s[8:11], 0 offen
            0x80068106,                             // s_add_u32 s6, s6, 1
            0xBF07FF06, (uint)records,              // s_cmp_lg_u32 s6, records
        ]);
        words.Add(0xBF850000 | (uint)((top - words.Count - 1) & 0xFFFF)); // s_cbranch_scc1 top
        words.Add(0xBF810000);                      // s_endpgm
        return [.. words];
    }

    private static int OutputBase(int records) => InputBase + (records * Lanes * 8);

    private static int BoundBytes(int records) => OutputBase(records) + (records * Lanes * 16);

    private static Gen5MslShader Compile(uint[] words, int records, Gen5MslCodegenOptions options)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("device-format-fetch", words, 8, BoundBytes(records)));
        var userData = new uint[16];
        userData[8] = 0x200000;
        userData[10] = (uint)BoundBytes(records);
        userData[11] = Identity | (20u << 12);
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Compute, localSizeX: Lanes,
            runtimeInputs: new ResourceRuntimeInputs { UserData = userData });
        // A scalar load through such a V# has no resource instead.
        Assert.Contains(request.Memory.Entries, static access => access.DeviceDescriptor ||
            access is { Kind: MemoryResourceKind.ScalarBuffer, PlanningOnly: false, Resource: MemoryAccessInfo.NoResource });
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader!;
    }

    /// <summary>The four registers of every lane after the load through each V#, and the fault bitmap.</summary>
    private uint[]? Run(Access[] accesses, uint load, byte[] guest, Gen5MslCodegenOptions options,
        out uint[]? faults, bool onlyLaneZero = false, uint[]? loads = null, int? countedPage = null)
    {
        faults = null;
        var shader = Compile(Program(accesses.Length, load, onlyLaneZero, loads), accesses.Length, options);
        if (!RequireDevice()) return null;

        guest = (byte[])guest.Clone();
        var bound = new byte[BoundBytes(accesses.Length)];
        BinaryPrimitives.WriteUInt32LittleEndian(bound, (uint)GuestBase);
        for (var record = 0; record < accesses.Length; record++)
        {
            uint[] words = [.. accesses[record].Descriptor, accesses[record].ScalarOffset];
            MemoryMarshal.AsBytes(words.AsSpan()).CopyTo(guest.AsSpan(record * RecordBytes));
            for (var lane = 0; lane < Lanes; lane++)
            {
                var at = InputBase + (((record * Lanes) + lane) * 8);
                BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(at), accesses[record].Index[lane]);
                BinaryPrimitives.WriteUInt32LittleEndian(bound.AsSpan(at + 4), accesses[record].Offset[lane]);
            }
        }

        var (tables, faultBuffer) = MetalNative.CreateGuestMapping(GuestBase, guest, FaultWords, countedPage: countedPage);
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        try
        {
            Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, bound, new byte[PushData.ByteSize],
                shader.ArgumentLayout!, Lanes, out var result, out var stepCaps, out var runError, tables: tables), runError);
            Assert.Equal(0u, stepCaps);
            faults = MetalNative.ReadWords(faultBuffer, (int)FaultWords);
            return MemoryMarshal.Cast<byte, uint>(result.AsSpan(OutputBase(accesses.Length))).ToArray();
        }
        finally
        {
            MetalNative.ReleaseCollisionLibrary(library);
        }
    }

    private static string Hex(IEnumerable<uint> words) => string.Join(' ', words.Select(static word => word.ToString("X8")));

    private static int Count(string text, string value) => text.Split(value).Length - 1;

    private bool RequireDevice()
    {
        if (MetalNative.IsAvailable) return true;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "The required gate cannot run the device format fetch test without a Metal device.");
        output.WriteLine("No Metal device on this host; the device format fetch test skipped.");
        return false;
    }
}
