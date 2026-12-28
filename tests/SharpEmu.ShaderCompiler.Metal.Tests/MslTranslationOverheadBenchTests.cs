// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.InteropServices;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// GPU time of synthetic programs with one translation change on and off, in turns on the same inputs. Runs with
/// SHARPEMU_GPU_BENCH=1 and SHARPEMU_TEST_REQUIRE_DEVICE=1 only; it prints times and asserts none.
/// </summary>
public sealed class MslTranslationOverheadBenchTests(ITestOutputHelper output)
{
    private const ulong GuestBase = 0x4000_0000;
    private const uint Identity = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    private const int Page = 1 << DeviceAddressPaging.PageBits;

    private static bool Enabled => Environment.GetEnvironmentVariable("SHARPEMU_GPU_BENCH") == "1" && MetalNative.IsAvailable;

    private static uint Loop(List<uint> words, int top) => 0xBF850000 | (uint)((top - words.Count - 1) & 0xFFFF);

    // 64 formatted loads per lane from a 1 MB buffer whose V# the program loads itself; the index follows the data.
    [Theory]
    [InlineData("xyzw 32x4 float", 0x03u, 77u, 16u)]
    [InlineData("xyzw 16x4 float", 0x03u, 71u, 8u)]
    [InlineData("xyzw 8x4 unorm", 0x03u, 56u, 4u)]
    [InlineData("x 32 float", 0x00u, 22u, 4u)]
    public void FormattedLoadsThroughADescriptorTheProgramLoads(string name, uint opcode, uint format, uint stride)
    {
        if (!Enabled) return;
        const int records = 1 << 16;
        const uint groups = 2048;
        var words = new List<uint>
        {
            0xE0300000, 0x80020300,                 // buffer_load_dword v3, off, s[8:11], 0: the guest base
            0xBF8C3F70,                             // s_waitcnt vmcnt(0)
            0x7E080503,                             // v_readfirstlane_b32 s4, v3
            0xBE850380,                             // s_mov_b32 s5, 0
            0xF4080302, 0xFA000000,                 // s_load_dwordx4 s[12:15], s[4:5], 0
            0xBF8CC07F,                             // s_waitcnt lgkmcnt(0)
            0x7E0C0300,                             // v_mov_b32 v6, v0
            0x7E020280,                             // v_mov_b32 v1, 0
            0xBE8603C0,                             // s_mov_b32 s6, 64
        };
        var top = words.Count;
        words.AddRange(
        [
            0xE0002000 | (opcode << 18), 0x80030806, // buffer_load_format v[8:11], v6, s[12:15], 0 idxen
            0xBF8C3F70,                             // s_waitcnt vmcnt(0)
            0x4A020308, 0x4A020309, 0x4A02030A, 0x4A02030B, // v1 += v8 .. v11
            0x4A0C0CFF, 1021,                       // v_add_nc_u32 v6, 1021, v6
            0x360C0CFF, records - 1,                // v_and_b32 v6, records - 1, v6
            0x81868106,                             // s_sub_i32 s6, s6, 1
            0xBF078006,                             // s_cmp_lg_u32 s6, 0
        ]);
        words.Add(Loop(words, top));
        words.AddRange(
        [
            0x34080082,                             // v_lshlrev_b32 v4, 2, v0
            0xE0701010, 0x80020104,                 // buffer_store_dword v1, v4, s[8:11], 0 offen offset:16
            0xBF810000,                             // s_endpgm
        ]);

        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("bench-device-format", [.. words], 8, 4096));
        var userData = new uint[16];
        (userData[8], userData[10], userData[11]) = (0x200000, 4096, Identity | (20u << 12));
        var guest = new byte[Page + (records * 16)];
        new Random(1).NextBytes(guest.AsSpan(Page));
        uint[] descriptor = [(uint)GuestBase + Page, stride << 16, records, Identity | (format << 12)];
        MemoryMarshal.AsBytes(descriptor.AsSpan()).CopyTo(guest);
        var bound = new byte[4096];
        BinaryPrimitives.WriteUInt32LittleEndian(bound, (uint)GuestBase);
        var (tables, _) = MetalNative.CreateGuestMapping(GuestBase, guest, 0x1000, trailingRanges: 2000, indexed: true);
        Compare(name, options => Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Compute, localSizeX: 32,
                runtimeInputs: new ResourceRuntimeInputs { UserData = userData }),
            new Gen5MslCodegenOptions { DeviceFormatFetch = false }, bound, groups, 32, tables);
    }

    // 16 ifs in a loop of 32 to 35 trips, each over a few lane-local instructions, in groups of 256 threads. The waves'
    // trips differ, so their exchanges meet at pair barriers.
    [Theory]
    [InlineData("a third of the lanes", 21u)]
    [InlineData("few lanes", 3u)]
    [InlineData("most lanes", 60u)]
    public void IfsInAGroupOfSeveralWaves(string name, uint bound)
    {
        if (!Enabled) return;
        var words = new List<uint>
        {
            0x7E060300,                             // v_mov_b32 v3, v0
            0x7E020280,                             // v_mov_b32 v1, 0
            0x7E0C0500,                             // v_readfirstlane_b32 s6, v0
            0x90068606,                             // s_lshr_b32 s6, s6, 6
            0x8006A006,                             // s_add_u32 s6, s6, 32: every wave its own trips
            0xD7650000, 0x000100C1, 0xD7660000, 0x000200C1, // v0 = the lane, 0..63
        };
        var top = words.Count;
        for (var branch = 0; branch < 16; branch++)
        {
            words.AddRange(
            [
                0xD5690003, 0x000206FF, (uint)(0x9E3779B1 + (branch * 2)), // v_mul_lo_u32 v3, literal, v3
                0x2C0A069A,                         // v_lshrrev_b32 v5, 26, v3: 0..63
                0x7D880A80 | bound,                 // v_cmp_gt_u32 vcc, bound, v5
                0xBE82246A,                         // s_and_saveexec_b64 s[2:3], vcc
                0xBF880006,                         // s_cbranch_execz join
                0x4A020305, 0x3A020303, 0x4A020300, // v1 += v5, ^= v3, += v0
                0x4A020305, 0x3A020303, 0x4A020300,
                0xBEFE0402,                         // join: s_mov_b64 exec, s[2:3]
            ]);
        }

        words.AddRange([0x81868106, 0xBF078006]);   // s6 -= 1; s_cmp_lg_u32 s6, 0
        words.Add(Loop(words, top));
        words.AddRange([0x34080082, 0xE0701000, 0x80020104, 0xBF810000]); // store v1 at lane * 4
        var fixture = new Gen5ComputeFixture("bench-group-ifs", [.. words], 8, 1024);
        Compare(name, _ => Gen5ComputeFixtures.CreateComputeRequest(fixture, 64, 256),
            new Gen5MslCodegenOptions { HalfLocalGroupBranches = false }, new byte[1024], 1024, 256);
    }

    // 64 lanes store shorts beside each other, or load eight of their neighbours' and add them up, 32 times.
    [Theory]
    [InlineData("short stores", false)]
    [InlineData("short loads", true)]
    public void ShortsInLds(string name, bool loads)
    {
        if (!Enabled) return;
        var words = new List<uint>
        {
            0x34040081,                             // v_lshlrev_b32 v2, 1, v0
            0xBE8603A0,                             // s_mov_b32 s6, 32
        };
        var top = words.Count;
        if (loads)
        {
            for (var load = 0u; load < 8; load++)
            {
                words.AddRange([0xD8F00000 | (load * 6), 0x04000002, 0x4A000104]); // ds_read_u16 v4, v2 offset; v0 += v4
            }

            words.AddRange([0xD87C0000, 0x00000002]); // ds_write_b16 v2, v0
            words.AddRange([0x360400FF, 0xFE]);       // v_and_b32 v2, 0xFE, v0: the next address follows the data
        }
        else
        {
            words.AddRange(
            [
                0xD87C0000, 0x00000002,             // ds_write_b16 v2, v0
                0xD87C0100, 0x00000002,             // ds_write_b16 v2, v0 offset:256
            ]);
        }

        words.AddRange(
        [
            0x4A000081,                             // v_add_nc_u32 v0, 1, v0
            0x81868106, 0xBF078006,                 // s6 -= 1; s_cmp_lg_u32 s6, 0
        ]);
        words.Add(Loop(words, top));
        words.AddRange(
        [
            0xBF8A0000,                             // s_barrier
            0x34060481,                             // v_lshlrev_b32 v3, 1, v2: lane * 4
            0xD8D80000, 0x01000002,                 // ds_read_b32 v1, v2
            0x4A020300,                             // v1 += v0
            0xE0701000, 0x80020103,                 // buffer_store_dword v1, v3, s[8:11], 0 offen
            0xBF810000,                             // s_endpgm
        ]);
        var fixture = new Gen5ComputeFixture("bench-short-stores", [.. words], 8, 256);
        Compare(name, _ => Gen5ComputeFixtures.CreateComputeRequest(fixture, 32, 64, localDataShareDwords: 256),
            new Gen5MslCodegenOptions { NativeSubwordLds = false }, new byte[256], 16384, 64);
    }

    private void Compare(string name, Func<Gen5MslCodegenOptions, ShaderCompileRequest> request, Gen5MslCodegenOptions before,
        byte[] bound, uint groups, uint threads, IReadOnlyList<DeviceTable>? tables = null)
    {
        var shaders = new Gen5MslShader[2];
        var libraries = new nint[2];
        var times = new List<double>[] { [], [] };
        foreach (var (index, options) in new[] { (0, before), (1, new Gen5MslCodegenOptions()) })
        {
            Assert.True(Gen5MslTranslator.TryCompileProgram(request(options), out var shader, out var error, options), error);
            shaders[index] = shader!;
            Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out libraries[index], out var compileError), compileError);
        }

        for (var round = 0; round < 6; round++)
        {
            for (var turn = 0; turn < 2; turn++)
            {
                var index = (turn + round) % 2;
                Assert.True(MetalNative.TryBenchmark(shaders[index], bound, new byte[PushData.ByteSize], groups, threads, 1,
                    out var result, out var error, tables, library: libraries[index]), error);
                Assert.False(result.StepCapHit);
                times[index].Add(result.GpuMilliseconds);
            }
        }

        static int Exchanges(Gen5MslShader shader) =>
            shader.Source.Split("threadgroup_barrier(").Length + shader.Source.Split("uint sharpemu_pair_spins").Length +
                shader.Source.Split("/* the halves meet at their slots */").Length - 3;
        var (old, now) = (times[0].Order().ElementAt(3), times[1].Order().ElementAt(3));
        output.WriteLine(FormattableString.Invariant(
            $"{name}: before {old:F3} ms (min {times[0].Min():F3}), now {now:F3} ms (min {times[1].Min():F3}), {100 * (now / old - 1):F1} %, exchanges {Exchanges(shaders[0])} and {Exchanges(shaders[1])}"));
    }
}
