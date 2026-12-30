// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.VideoOut;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The worker's per-draw and per-dispatch recording cost on draws and dispatches shaped like Demon's Souls' (their
/// binding counts taken from its translated programs): the vertex stage fetches four vertex buffers whose V#s it
/// loads from a table, plus an object-constant V# in user data and a table one; the pixel stage samples twelve 2D
/// textures and two 2D arrays through five samplers, every T# and S# loaded from a material table, and reads a
/// constant buffer; draws export to five or six attachments. Seven in ten draws are indexed, two indexed indirect,
/// one auto. A submission is twelve passes over three target sets (alternately five and six attachments). Dispatches
/// load five sampled T#s, two storage T#s, two S#s and four V#s from a table of their own; each stores two images and
/// a buffer of its own and samples what the dispatch sixteen before stored, a CS partial flush after every sixteenth.
/// </summary>
public sealed partial class DsDrawCostBenchTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Rgba8 = 56;
    private const uint Rgba32F = 77;
    private const uint TextureSize = 8;
    private const uint TargetSize = 64;
    private const uint StorageEdge = 16;
    private const int Passes = 12;
    private const int TargetSets = 3;
    private const int Meshes = 24;

    // SHARPEMU_DS_DRAW_BENCH_MATERIALS, _TEXTURES, _PROGRAMS: how many different material tables, sampled textures,
    // vertex and pixel programs (of each attachment count) the streams go through: a frame's working set.
    private static int Size(string name, int fallback) =>
        int.TryParse(Environment.GetEnvironmentVariable($"SHARPEMU_DS_DRAW_BENCH_{name}"), out var value) && value > 0 ? value : fallback;

    private static readonly int Materials = Size("MATERIALS", 48);
    private static readonly int SampledTextures = Size("TEXTURES", 32);
    private static readonly int VertexPrograms = Size("PROGRAMS", 3);
    private static readonly int PixelPrograms = Size("PROGRAMS", 4);
    private const int ArrayTextures = 4;
    private const int StorageImages = 16;

    // s[8:9] the vertex table (four vertex-buffer V#s, then the table's constant V#), s[12:15] the object constants.
    // Assembled with llvm-mc -triple=amdgcn -mcpu=gfx1030 -show-encoding.
    internal static readonly uint[] TableVertex =
    [
        0xF4100404, 0xFA000000,    // s_load_dwordx16 s[16:31], s[8:9], 0x0
        0xF4080804, 0xFA000040,    // s_load_dwordx4 s[32:35], s[8:9], 0x40
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0xE0382000, 0x80040005,    // buffer_load_dwordx4 v[0:3], v5, s[16:19], 0 idxen
        0xE0382000, 0x80050A05,    // buffer_load_dwordx4 v[10:13], v5, s[20:23], 0 idxen
        0xE0382000, 0x80060E05,    // buffer_load_dwordx4 v[14:17], v5, s[24:27], 0 idxen
        0xE0382000, 0x80071205,    // buffer_load_dwordx4 v[18:21], v5, s[28:31], 0 idxen
        0xF4280910, 0xFA000000,    // s_buffer_load_dwordx4 s[36:39], s[32:35], 0x0
        0xF4280A06, 0xFA000010,    // s_buffer_load_dwordx4 s[40:43], s[12:15], 0x10
        0xBF8C0070,                // s_waitcnt vmcnt(0) lgkmcnt(0)
        0x06141D0A,                // v_add_f32_e32 v10, v10, v14
        0x06161F0B,                // v_add_f32_e32 v11, v11, v15
        0x0618250C,                // v_add_f32_e32 v12, v12, v18
        0x061A270D,                // v_add_f32_e32 v13, v13, v19
        0x06000024,                // v_add_f32_e32 v0, s36, v0
        0x06020225,                // v_add_f32_e32 v1, s37, v1
        0x06040428,                // v_add_f32_e32 v2, s40, v2
        0xF80008CF, 0x03020100,    // exp pos0, v0, v1, v2, v3 done
        0xF800020F, 0x0D0C0B0A,    // exp param0, v10, v11, v12, v13
        0xBF810000,                // s_endpgm
    ];

    // As TableVertex with the table's first two buffers alone.
    private static readonly uint[] DeltaVertex =
    [
        0xF40C0404, 0xFA000000,    // s_load_dwordx8 s[16:23], s[8:9], 0x0
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0xE0382000, 0x80040005,    // buffer_load_dwordx4 v[0:3], v5, s[16:19], 0 idxen
        0xE0382000, 0x80050A05,    // buffer_load_dwordx4 v[10:13], v5, s[20:23], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF80008CF, 0x03020100,    // exp pos0, v0, v1, v2, v3 done
        0xF800020F, 0x0D0C0B0A,    // exp param0, v10, v11, v12, v13
        0xBF810000,                // s_endpgm
    ];

    // s[0:1] the material table (T#s 0-13 at 0x0, the last two 2D arrays; S#s 0-4 at 0x1C0), s[4:7] the constants
    // V#; eight user SGPRs, so the primitive mask is s8. Fourteen samples (or the first few) summed and scaled by constant 0.
    private static uint[] TablePixel(int targets, int textures = 14)
    {
        uint[] head =
        [
            0xBEFC0308,                // s_mov_b32 m0, s8
            0xC8080000,                // v_interp_p1_f32_e32 v2, v0, attr0.x
            0xC8090001,                // v_interp_p2_f32_e32 v2, v1, attr0.x
            0xC80C0100,                // v_interp_p1_f32_e32 v3, v0, attr0.y
            0xC80D0101,                // v_interp_p2_f32_e32 v3, v1, attr0.y
            0xF4100B00, 0xFA0001C0,    // s_load_dwordx16 s[44:59], s[0:1], 0x1c0
            0xF4081000, 0xFA000200,    // s_load_dwordx4 s[64:67], s[0:1], 0x200
            0xF4281102, 0xFA000000,    // s_buffer_load_dwordx4 s[68:71], s[4:7], 0x0
            0x7E280280,                // v_mov_b32_e32 v20, 0
            0x7E2A0280,                // v_mov_b32_e32 v21, 0
            0x7E2C0280,                // v_mov_b32_e32 v22, 0
            0x7E2E0280,                // v_mov_b32_e32 v23, 0
            0x7E300302,                // v_mov_b32_e32 v24, v2
            0x7E320303,                // v_mov_b32_e32 v25, v3
            0x7E340280,                // v_mov_b32_e32 v26, 0
        ];
        var code = new List<uint>(head);
        for (var group = 0; group * 4 < textures; group++)
        {
            var count = Math.Min(4, textures - group * 4);
            for (var slot = 0; slot < count; slot++)
            {
                // s_load_dwordx8 s[12 + 8 * slot : ...], s[0:1], texture * 32
                var texture = group * 4 + slot;
                code.Add(0xF40C0000u | ((uint)(12 + 8 * slot) << 6));
                code.Add(0xFA000000u | (uint)(texture * 32));
            }

            code.Add(0xBF8CC07F);    // s_waitcnt lgkmcnt(0)
            for (var slot = 0; slot < count; slot++)
            {
                // image_sample v[4 + 4 * slot : ...], coordinates, T# s[12 + 8 * slot], S# texture % 5 (s[44 + 4 * n], the fifth s[64:67])
                var texture = group * 4 + slot;
                var sampler = texture % 5;
                var samplerBase = sampler < 4 ? 44 + 4 * sampler : 64;
                var array = texture >= 12;
                code.Add(array ? 0xF0800F28u : 0xF0800F08u);
                code.Add((uint)(array ? 24 : 2) | ((uint)(4 + 4 * slot) << 8) | ((uint)(12 + 8 * slot) / 4 << 16) |
                    ((uint)samplerBase / 4 << 21));
            }

            code.Add(0xBF8C3F70);    // s_waitcnt vmcnt(0)
            for (var slot = 0; slot < count; slot++)
            {
                for (var channel = 0u; channel < 4; channel++)
                {
                    // v_add_f32_e32 v(20 + c), v(4 + 4 * slot + c), v(20 + c)
                    code.Add(0x06000000u | ((20 + channel) << 17) | ((20 + channel) << 9) | (256 + 4 + 4 * (uint)slot + channel));
                }
            }
        }

        for (var channel = 0u; channel < 4; channel++)
        {
            code.Add(0x10000000u | ((20 + channel) << 17) | ((20 + channel) << 9) | 68);    // v_mul_f32_e32 v(20 + c), s68, v(20 + c)
        }

        uint[] sources = [0x17161514, 0x07060504, 0x0B0A0908, 0x0F0E0D0C, 0x07060504, 0x17161514];
        for (var target = 0; target < targets; target++)
        {
            // exp mrt<n> (the last done vm)
            code.Add(0xF800000Fu | ((uint)target << 4) | (target == targets - 1 ? 0x1800u : 0u));
            code.Add(sources[target]);
        }

        code.Add(0xBF810000);    // s_endpgm
        return [.. code];
    }

    // s[0:1] the dispatch's table: sampled T#s 0-4 at 0x0, storage T#s at 0xA0 and 0xC0, S#s at 0xE0, V#s at 0x100
    // (three read, the fourth written); group ids s2/s3, 8x8 threads.
    internal static readonly uint[] TableCompute =
    [
        0xF4100100, 0xFA000000,    // s_load_dwordx16 s[4:19], s[0:1], 0x0
        0xF4100500, 0xFA000040,    // s_load_dwordx16 s[20:35], s[0:1], 0x40
        0xF40C0900, 0xFA000080,    // s_load_dwordx8 s[36:43], s[0:1], 0x80
        0xF4100B00, 0xFA0000A0,    // s_load_dwordx16 s[44:59], s[0:1], 0xa0
        0xF40C0F00, 0xFA0000E0,    // s_load_dwordx8 s[60:67], s[0:1], 0xe0
        0xF4101100, 0xFA000100,    // s_load_dwordx16 s[68:83], s[0:1], 0x100
        0x8F548302,                // s_lshl_b32 s84, s2, 3
        0x8F558303,                // s_lshl_b32 s85, s3, 3
        0x4A040054,                // v_add_nc_u32_e32 v2, s84, v0
        0x4A060255,                // v_add_nc_u32_e32 v3, s85, v1
        0x7E080D02,                // v_cvt_f32_u32_e32 v4, v2
        0x7E0A0D03,                // v_cvt_f32_u32_e32 v5, v3
        0x060808F0,                // v_add_f32_e32 v4, 0.5, v4
        0x060A0AF0,                // v_add_f32_e32 v5, 0.5, v5
        0x100808FF, 0x3D800000,    // v_mul_f32_e32 v4, 0x3d800000, v4
        0x100A0AFF, 0x3D800000,    // v_mul_f32_e32 v5, 0x3d800000, v5
        0xD746001A, 0x04090903,    // v_lshl_add_u32 v26, v3, 4, v2
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0xF09C0F08, 0x01E10604,    // image_sample_lz v[6:9], v[4:5], s[4:11], s[60:63] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xF09C0F08, 0x02030A04,    // image_sample_lz v[10:13], v[4:5], s[12:19], s[64:67] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xF09C0F08, 0x01E50E04,    // image_sample_lz v[14:17], v[4:5], s[20:27], s[60:63] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xF09C0F08, 0x02071204,    // image_sample_lz v[18:21], v[4:5], s[28:35], s[64:67] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xF09C0F08, 0x01E91604,    // image_sample_lz v[22:25], v[4:5], s[36:43], s[60:63] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xE0302000, 0x80111B1A,    // buffer_load_dword v27, v26, s[68:71], 0 idxen
        0xE0302000, 0x80121C1A,    // buffer_load_dword v28, v26, s[72:75], 0 idxen
        0xE0302000, 0x80131D1A,    // buffer_load_dword v29, v26, s[76:79], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0x060C1506,                // v_add_f32_e32 v6, v6, v10
        0x060E1707,                // v_add_f32_e32 v7, v7, v11
        0x06101908,                // v_add_f32_e32 v8, v8, v12
        0x06121B09,                // v_add_f32_e32 v9, v9, v13
        0x060C1D06,                // v_add_f32_e32 v6, v6, v14
        0x060E1F07,                // v_add_f32_e32 v7, v7, v15
        0x06102108,                // v_add_f32_e32 v8, v8, v16
        0x06122309,                // v_add_f32_e32 v9, v9, v17
        0x060C2506,                // v_add_f32_e32 v6, v6, v18
        0x060E2707,                // v_add_f32_e32 v7, v7, v19
        0x06102908,                // v_add_f32_e32 v8, v8, v20
        0x06122B09,                // v_add_f32_e32 v9, v9, v21
        0x100C0CF0,                // v_mul_f32_e32 v6, 0.5, v6
        0x100E0EF0,                // v_mul_f32_e32 v7, 0.5, v7
        0x06102D08,                // v_add_f32_e32 v8, v8, v22
        0x06122F09,                // v_add_f32_e32 v9, v9, v23
        0x4A36391B,                // v_add_nc_u32_e32 v27, v27, v28
        0x4A363B1B,                // v_add_nc_u32_e32 v27, v27, v29
        0xF0201F08, 0x000B0602,    // image_store v[6:9], v[2:3], s[44:51] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
        0xF0201F08, 0x000D1602,    // image_store v[22:25], v[2:3], s[52:59] dmask:0xf dim:SQ_RSRC_IMG_2D unorm
        0xE0702000, 0x80141B1A,    // buffer_store_dword v27, v26, s[80:83], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    private static uint[] WithNops(uint[] program, int count) => [.. Enumerable.Repeat(0xBF800000u, count), .. program];

    private static readonly Func<RenderPhaseProfile.Phase, long> PhaseTicks =
        typeof(RenderPhaseProfile).GetMethod("PhaseTicks", BindingFlags.Static | BindingFlags.NonPublic)!
            .CreateDelegate<Func<RenderPhaseProfile.Phase, long>>();

    private static readonly FieldInfo RenderPasses =
        typeof(MetalRenderHost).GetField("_renderPasses", BindingFlags.Instance | BindingFlags.NonPublic)!;

    private static readonly MethodInfo PrefetchCounters =
        typeof(MetalRenderHost).GetMethod("FormatPrefetchCounters", BindingFlags.Instance | BindingFlags.NonPublic)!;

    private static readonly MethodInfo KeptProgramsReport =
        typeof(SharpEmu.Libs.Gpu.Rendering.GraphicsPrograms).Assembly.GetType("SharpEmu.Libs.Gpu.Pipelines.ShaderPipelineCache")!
            .GetMethod("TakeKeptProgramsReport", BindingFlags.Static | BindingFlags.Public)!;

    private static readonly MethodInfo ReadBindingCounters =
        typeof(MetalRenderHost).GetMethod("TakeReadBindingCounters", BindingFlags.Instance | BindingFlags.NonPublic)!;

    [DllImport("libSystem.dylib")]
    private static extern ulong clock_gettime_nsec_np(int clockId);

    // CLOCK_THREAD_CPUTIME_ID: the recording thread's own CPU time.
    private static ulong ThreadCpuNanoseconds() => clock_gettime_nsec_np(16);

    private enum Variation { Draws, Dispatches, GameShaped, GameWords, Deltas, Shaders, Pointers, MeshPointers, TakeRepair, ResolveClasses }

    // GameShaped: the draw stream split into this many submissions a round, a command buffer committed about every
    // SubmissionsPerCommit of them (Demon's Souls: ~39 submissions and ~17.5 command buffers a frame).
    private const int GameSubmissions = 39;
    private const double SubmissionsPerCommit = 2.2;
    private const int ChurnTextures = 8;

    private static ulong Texels(SceneRig rig, uint width, uint height, uint layers, uint bytesPerTexel, Func<uint, uint, uint, uint> word)
    {
        var pitch = SceneDraws.LinearPitchBytes(width, bytesPerTexel) / 4;
        var words = new uint[pitch * height * layers];
        var wordsPerTexel = Math.Max(1, bytesPerTexel / 4);
        for (var layer = 0u; layer < layers; layer++)
        for (var y = 0u; y < height; y++)
        for (var x = 0u; x < width * wordsPerTexel; x++)
            words[(layer * height + y) * pitch + x] = word(layer, y, x);
        var address = rig.Memory.Allocate((ulong)words.Length * 4, 0x10000);
        rig.Memory.Write(address, MemoryMarshal.AsBytes(words.AsSpan()));
        return address;
    }

    // SHARPEMU_DS_DRAW_BENCH_OUTPUT=<path>: microseconds per draw and per dispatch (wall and this thread's CPU, which
    // records: no command thread), bytes allocated, gen0 collections, an FNV checksum of every target and storage
    // image, and with SHARPEMU_PROFILE_RENDER=1 the self time per render phase. _DRAWS (1024) draws and _DISPATCHES
    // (256) dispatches per submission, _ROUNDS (40) after _WARM (150), _VARIATION keeps one.
    [Fact]
    public void MeasureDsShapedRecordingWhenRequested()
    {
        var path = Environment.GetEnvironmentVariable("SHARPEMU_DS_DRAW_BENCH_OUTPUT");
        if (path is null) return;
        BackgroundLoad.OnPerformanceThread("bench recorder", () => Measure(path, shardBench: false));
    }

    // SHARPEMU_DS_SHARD_BENCH_OUTPUT=<path>: the resolver alone, as N independent shards on N threads (RunShardBench).
    // Builds the game stream of _VARIATION (GameWords by default) with the SHARPEMU_DS_DRAW_BENCH_* settings, records
    // _WARM rounds on the worker (20 by default here), captures the program resolutions the last of them takes, and
    // replays those without the worker.
    [Fact]
    public void MeasureShardedResolutionWhenRequested()
    {
        var path = Environment.GetEnvironmentVariable("SHARPEMU_DS_SHARD_BENCH_OUTPUT");
        if (path is null) return;
        Measure(path, shardBench: true);
    }

    private void Measure(string path, bool shardBench)
    {
        Environment.SetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE", "1");
        int Setting(string name, int fallback) =>
            int.TryParse(Environment.GetEnvironmentVariable($"SHARPEMU_DS_DRAW_BENCH_{name}"), out var value) && value > 0 ? value : fallback;
        var drawCount = Setting("DRAWS", 1024);
        var dispatchCount = Setting("DISPATCHES", 256);
        var rounds = Setting("ROUNDS", 40);
        var warm = Setting("WARM", shardBench ? 20 : 150);
        var only = Environment.GetEnvironmentVariable("SHARPEMU_DS_DRAW_BENCH_VARIATION") ?? (shardBench ? nameof(Variation.GameWords) : null);
        // _REBIND=n: every nth draw of a pass writes its targets and depth state again with the values they hold (no
        // flush), as a title's material binds do; 0 (the default) writes them only at a pass's first draw.
        var rebind = int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_DS_DRAW_BENCH_REBIND"), out var rebindEvery) && rebindEvery > 0 ? rebindEvery : 0;
        using var rig = CreateRig();
        Assert.NotNull(rig);

        // Three target sets of six RGBA32F attachments and a depth target each.
        var targets = Enumerable.Range(0, TargetSets).Select(_ => Enumerable.Range(0, 6).Select(_ => rig.ColorTarget(TargetSize, TargetSize, 16)).ToArray()).ToArray();
        var depths = Enumerable.Range(0, TargetSets).Select(_ => rig.Memory.Allocate(TargetSize * TargetSize * 4 + 0x10000, 0x10000)).ToArray();
        var textures = Enumerable.Range(0, SampledTextures).Select(index =>
            Texels(rig, TextureSize, TextureSize, 1, 4, (_, y, x) => 0x40000000u + (uint)index * 0x00030507u + y * 0x0100u + x * 0x10u)).ToArray();
        var arrays = Enumerable.Range(0, ArrayTextures).Select(index =>
            Texels(rig, TextureSize, TextureSize, 2, 4, (layer, y, x) => 0x20101010u + (uint)index * 0x00050301u + layer * 0x40u + y + x * 0x100u)).ToArray();
        uint[][] samplers =
        [
            Descriptors.Sampler(),
            Descriptors.Sampler(0, 0, 0, magFilter: 1, minFilter: 1),
            Descriptors.Sampler(1, 1, 1),
            Descriptors.Sampler(2, 2, 2, magFilter: 1, minFilter: 1),
            Descriptors.Sampler(0, 2, 2),
        ];
        var pixelConstants = rig.Memory.Upload<float>([0.0625f, 0, 0, 0, 0, 0, 0, 0], 256);
        var materials = Enumerable.Range(0, Materials).Select(material =>
        {
            var table = new List<uint>();
            for (var texture = 0; texture < 12; texture++)
                table.AddRange(Descriptors.Texture(textures[(material * 7 + texture * 3) % SampledTextures], Rgba8, TextureSize, TextureSize));
            for (var texture = 0; texture < 2; texture++)
                table.AddRange(Descriptors.Texture(arrays[(material + texture) % ArrayTextures], Rgba8, TextureSize, TextureSize, type: 13, depthOrLastLayer: 1));
            for (var sampler = 0; sampler < 5; sampler++) table.AddRange(samplers[(sampler + material) % samplers.Length]);
            return rig.Memory.Upload<uint>([.. table], 256);
        }).ToArray();

        // Each mesh a quad over one cell of a 6x4 grid, four 16-byte-record vertex buffers and a constants buffer;
        // indices 0-5 and an indexed-indirect argument record.
        var objectConstants = rig.Memory.Upload<float>(new float[16], 256);
        (ulong table, ulong indices, ulong arguments) Mesh(int mesh, ulong normalBuffer = 0, ulong tableAt = 0)
        {
            var (column, row) = (mesh % 6, mesh / 6 % 4);
            var (left, right) = (-1f + column / 3f, -1f + (column + 1) / 3f);
            var (top, bottom) = (1f - row / 2f, 1f - (row + 1) / 2f);
            float[] positions = [left, bottom, 0.5f, 1, right, bottom, 0.5f, 1, left, top, 0.5f, 1, left, top, 0.5f, 1, right, bottom, 0.5f, 1, right, top, 0.5f, 1];
            float[] uvs = [0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1];
            var position = rig.Memory.Upload<float>(positions);
            var uv = rig.Memory.Upload<float>(uvs);
            var normal = normalBuffer != 0 ? normalBuffer : rig.Memory.Upload<float>(new float[24]);
            var color = rig.Memory.Upload<float>(Enumerable.Range(0, 24).Select(index => index % 4 == 3 ? 0f : mesh % 512 / 512f).ToArray());
            var constants = rig.Memory.Upload<float>(new float[8], 256);
            uint[] tableWords =
            [
                .. Descriptors.Buffer(position, 16, 6), .. Descriptors.Buffer(uv, 16, 6), .. Descriptors.Buffer(normal, 16, 6),
                .. Descriptors.Buffer(color, 16, 6), .. Descriptors.Buffer(constants, 16, 2),
            ];
            if (tableAt != 0) rig.Memory.Write<uint>(tableAt, tableWords);
            var table = tableAt != 0 ? tableAt : rig.Memory.Upload<uint>(tableWords, 256);
            var indices = rig.Memory.Upload<ushort>([0, 1, 2, 3, 4, 5, 0, 0], 256);
            var arguments = rig.Memory.Upload<uint>([6, 1, 0, 0, 0, 0, 0, 0], 256);
            return (table, indices, arguments);
        }

        var meshes = Enumerable.Range(0, Meshes).Select(mesh => Mesh(mesh)).ToArray();

        var vertexPrograms = Enumerable.Range(0, VertexPrograms).Select(count => rig.Program(WithNops(TableVertex, count))).ToArray();
        var pixelPrograms = new[] { 5, 6 }.Select(attachments =>
            Enumerable.Range(0, PixelPrograms).Select(count => rig.Program(WithNops(TablePixel(attachments), count))).ToArray()).ToArray();

        // One draw as DrawStream records it: a pass's first draw (or a submission's) sets the targets and depth.
        void EmitDraw(ScenePm4 pm4, int draw, int pass, bool fullState, (ulong table, ulong indices, ulong arguments) mesh, ulong material,
            ulong pixelConstantsAt = 0)
        {
            var attachments = pass % 2 == 0 ? 5 : 6;
            var set = pass % TargetSets;
            uint[] vertexData = [Descriptors.Lo(mesh.table), Descriptors.Hi(mesh.table), 0, 0, .. Descriptors.Buffer(objectConstants, 16, 4)];
            uint[] pixelData = [Descriptors.Lo(material), Descriptors.Hi(material), 0, 0,
                .. Descriptors.Buffer(pixelConstantsAt != 0 ? pixelConstantsAt : pixelConstants, 16, 2)];
            var vertexProgram = vertexPrograms[(draw / 3) % vertexPrograms.Length];
            var pixelProgram = pixelPrograms[attachments - 5][(draw / 2) % PixelPrograms];
            SceneState state;
            var rebound = !fullState && rebind != 0 && draw % rebind == rebind - 1;
            if (fullState || rebound)
            {
                state = new SceneState(TargetSize, TargetSize)
                    .DepthTarget(depths[set], TargetSize, TargetSize, zFormat: 3)
                    .DepthControl(test: true, write: true, CompareFunc.LessEqual);
                for (var slot = 0u; slot < attachments; slot++)
                    state.ColorTarget(slot, targets[set][slot], TargetSize, TargetSize, format: 14, numberType: 7);
                var mask = (1u << (attachments * 4)) - 1;
                state.Context[Cx.CbTargetMask] = mask;
                state.Context[Cx.CbShaderMask] = mask;
                state.Context[Cx.SpiShaderColFormat] = 0x99999999u & mask;
                if (!rebound) pm4.Event(ScenePm4.EventCsPartialFlush);
            }
            else
            {
                state = new SceneState(TargetSize, TargetSize);
                state.Context.Clear();
                state.Uconfig.Clear();
                state.Shader.Clear();
            }

            state.VertexShader(vertexProgram, vertexData).PixelShader(pixelProgram, pixelData).Emit(pm4);
            pm4.NumInstances(1);
            switch (draw % 10)
            {
                case < 7:
                    pm4.IndexType(0);
                    pm4.DrawIndexed(mesh.indices, 6, 6);
                    break;
                case < 9:
                    pm4.Raw(ScenePm4.Header(4, ScenePm4.OpSetBase), 1u, (uint)mesh.arguments, (uint)(mesh.arguments >> 32));
                    pm4.IndexType(0).Packet(ScenePm4.OpIndexBase, (uint)mesh.indices, (uint)(mesh.indices >> 32)).Packet(ScenePm4.OpIndexBufferSize, 6u);
                    pm4.Packet(ScenePm4.OpDrawIndexIndirect, 0u, 0u, 0u, 0u);
                    break;
                default:
                    pm4.DrawAuto(6);
                    break;
            }
        }

        var drawIdenticalRun = Setting("IDENTICAL_RUN", 1);
        var drawIdenticalExtras = 0;
        uint[] DrawStream()
        {
            var pm4 = new ScenePm4();
            var passLength = (drawCount + Passes - 1) / Passes;
            for (var draw = 0; draw < drawCount; draw++)
            {
                var pass = draw / passLength;
                var attachments = pass % 2 == 0 ? 5 : 6;
                var set = pass % TargetSets;
                var mesh = meshes[(draw * 5 + pass) % Meshes];
                var material = materials[(draw * 11 + pass * 3) % Materials];
                uint[] vertexData = [Descriptors.Lo(mesh.table), Descriptors.Hi(mesh.table), 0, 0, .. Descriptors.Buffer(objectConstants, 16, 4)];
                uint[] pixelData = [Descriptors.Lo(material), Descriptors.Hi(material), 0, 0, .. Descriptors.Buffer(pixelConstants, 16, 2)];
                var vertexProgram = vertexPrograms[(draw / 3) % vertexPrograms.Length];
                var pixelProgram = pixelPrograms[attachments - 5][(draw / 2) % PixelPrograms];
                SceneState state;
                var rebound = draw % passLength != 0 && rebind != 0 && draw % rebind == rebind - 1;
                if (draw % passLength == 0 || rebound)
                {
                    state = new SceneState(TargetSize, TargetSize)
                        .DepthTarget(depths[set], TargetSize, TargetSize, zFormat: 3)
                        .DepthControl(test: true, write: true, CompareFunc.LessEqual);
                    for (var slot = 0u; slot < attachments; slot++)
                        state.ColorTarget(slot, targets[set][slot], TargetSize, TargetSize, format: 14, numberType: 7);
                    var mask = (1u << (attachments * 4)) - 1;
                    state.Context[Cx.CbTargetMask] = mask;
                    state.Context[Cx.CbShaderMask] = mask;
                    state.Context[Cx.SpiShaderColFormat] = 0x99999999u & mask;
                    if (!rebound) pm4.Event(ScenePm4.EventCsPartialFlush);
                }
                else
                {
                    // A material change rewrites both stages' user data, a program change their programs.
                    state = new SceneState(TargetSize, TargetSize);
                    state.Context.Clear();
                    state.Uconfig.Clear();
                    state.Shader.Clear();
                }

                state.VertexShader(vertexProgram, vertexData).PixelShader(pixelProgram, pixelData).Emit(pm4);
                pm4.NumInstances(1);
                switch (draw % 10)
                {
                    case < 7:
                        pm4.IndexType(0);
                        pm4.DrawIndexed(mesh.indices, 6, 6);
                        break;
                    case < 9:
                        pm4.Raw(ScenePm4.Header(4, ScenePm4.OpSetBase), 1u, (uint)mesh.arguments, (uint)(mesh.arguments >> 32));
                        pm4.IndexType(0).Packet(ScenePm4.OpIndexBase, (uint)mesh.indices, (uint)(mesh.indices >> 32)).Packet(ScenePm4.OpIndexBufferSize, 6u);
                        pm4.Packet(ScenePm4.OpDrawIndexIndirect, 0u, 0u, 0u, 0u);
                        break;
                    default:
                        pm4.DrawAuto(6);
                        break;
                }

                // SHARPEMU_DS_DRAW_BENCH_IDENTICAL_RUN=n: n - 1 more draws under the same registers, differing only in first
                // index and count (indexed) or count (automatic), as in a run of the game's identical draws.
                for (var repeat = 1; repeat < drawIdenticalRun && draw % 10 is < 7 or 9; repeat++)
                {
                    drawIdenticalExtras++;
                    if (draw % 10 == 9)
                    {
                        pm4.DrawAuto(3);
                        continue;
                    }

                    var first = (uint)(repeat % 2) * 3;
                    pm4.DrawIndexed(mesh.indices + first * 2, 6 - first, 3);
                }
            }

            return pm4.ToArray();
        }

        // Cleared to the far plane, so that the draws pass the depth test and the images say what they drew.
        void FarDepths()
        {
            for (var set = 0; set < TargetSets; set++)
            {
                depths[set] = rig.Memory.Allocate(TargetSize * TargetSize * 4 + 0x10000, 0x10000);
                rig.Memory.Write<float>(depths[set], [.. Enumerable.Repeat(1f, (int)(TargetSize * TargetSize))]);
            }
        }

        // Deltas: as DrawStream, but the draws of a pass keep its programs, targets and material and differ in the user data
        // alone, all direct and indexed: each has a mesh of its own (another vertex table with other buffers, other indices)
        // and pixel constants of its own (another V#), so both stages are bound again. A pass's first two draws are none: the
        // first sets its targets, the second its programs (DeltaVertex and four textures of TablePixel, whose data fits the
        // 32 push data words a draw has: the replay seals no draw with more, such as the other streams').
        uint[] DeltaStream()
        {
            var pm4 = new ScenePm4();
            var passLength = (drawCount + Passes - 1) / Passes;
            FarDepths();
            var deltaVertex = rig.Program(DeltaVertex);
            var deltaPixels = new[] { 5, 6 }.Select(attachments => rig.Program(TablePixel(attachments, textures: 4))).ToArray();
            var constants = Enumerable.Range(0, 64).Select(_ => rig.Memory.Upload<float>([0.0625f, 0, 0, 0, 0, 0, 0, 0], 256)).ToArray();
            for (var draw = 0; draw < drawCount; draw++)
            {
                var pass = draw / passLength;
                var mesh = meshes[(draw * 5 + pass) % Meshes];
                var material = materials[pass % Materials];
                if (draw % passLength == 0)
                {
                    EmitDraw(pm4, 0, pass, fullState: true, mesh, material, constants[draw % constants.Length]);
                    continue;
                }

                uint[] vertexData = [Descriptors.Lo(mesh.table), Descriptors.Hi(mesh.table)];
                uint[] pixelData = [Descriptors.Lo(material), Descriptors.Hi(material), 0, 0, .. Descriptors.Buffer(constants[draw % constants.Length], 16, 2)];
                if (draw % passLength == 1)
                {
                    var state = new SceneState(TargetSize, TargetSize);
                    state.Context.Clear();
                    state.Uconfig.Clear();
                    state.Shader.Clear();
                    state.VertexShader(deltaVertex, vertexData).PixelShader(deltaPixels[pass % 2], pixelData).Emit(pm4);
                }

                pm4.Shader(Sh.UserDataGs0, vertexData);
                pm4.Shader(Sh.UserDataPs0, pixelData);
                pm4.DrawIndexed(mesh.indices, 6, 6);
            }

            return pm4.ToArray();
        }

        // Pointers and MeshPointers: DeltaStream's passes as an open-world title draws them: no draw is indexed, the vertex
        // stage (PointerVertex, or PointerMeshVertex as a primitive shader) loads its positions through a pointer in the user
        // data, and that pointer and the tables move with every draw. Of ten draws _CPU_COUNTED (1) take their counts from a
        // record the CPU wrote, _EMPTY (2) more have one that says to draw nothing, and _GPU_COUNTED (5) one that GPU work of the
        // same command buffer may still write; the others are direct.
        uint[] PointerStream(bool mesh)
        {
            var pm4 = new ScenePm4();
            var passLength = (drawCount + Passes - 1) / Passes;
            for (var set = 0; set < TargetSets; set++)
            {
                depths[set] = rig.Memory.Allocate(TargetSize * TargetSize * 4 + 0x10000, 0x10000);
                rig.Memory.Write<float>(depths[set], [.. Enumerable.Repeat(1f, (int)(TargetSize * TargetSize))]);
            }

            int Share(string name, int fallback) =>
                int.TryParse(Environment.GetEnvironmentVariable($"SHARPEMU_DS_DRAW_BENCH_{name}"), out var value) && value >= 0 ? value : fallback;
            var counted = Share("CPU_COUNTED", 1);
            var empty = Share("EMPTY", 2);
            var gpuCounted = Share("GPU_COUNTED", 5);
            // The record of the GPU's own store comes first, and no draw names it.
            var gpuRecords = rig.Memory.Upload<uint>([.. Enumerable.Range(0, drawCount + 1).SelectMany(_ => new uint[] { 6, 1, 0, 0 })], 256);
            IndirectArgumentSceneTests.WriteRecordsOnTheGpu(rig, pm4, gpuRecords, ((uint)drawCount + 1) * 16, 6, 1, 0);
            var vertexProgram = rig.Program(mesh ? PointerMeshVertex : PointerVertex);
            var pixels = new[] { 5, 6 }.Select(attachments => rig.Program(TablePixel(attachments, textures: 4))).ToArray();
            var constants = Enumerable.Range(0, 64).Select(_ => rig.Memory.Upload<float>([0.0625f, 0, 0, 0, 0, 0, 0, 0], 256)).ToArray();
            var positions = meshes.Select(item => rig.Read<uint>(item.table, 2)).Select(words => words[0] | ((ulong)(words[1] & 0xFFFF) << 32)).ToArray();
            for (var draw = 0; draw < drawCount; draw++)
            {
                var pass = draw / passLength;
                var item = (draw * 5 + pass) % Meshes;
                var material = materials[pass % Materials];
                if (draw % passLength == 0)
                {
                    EmitDraw(pm4, 0, pass, fullState: true, meshes[item], material, constants[draw % constants.Length]);
                    continue;
                }

                uint[] vertexData = [Descriptors.Lo(meshes[item].table), Descriptors.Hi(meshes[item].table), Descriptors.Lo(positions[item]), Descriptors.Hi(positions[item])];
                uint[] pixelData = [Descriptors.Lo(material), Descriptors.Hi(material), 0, 0, .. Descriptors.Buffer(constants[draw % constants.Length], 16, 2)];
                if (draw % passLength == 1)
                {
                    var state = new SceneState(TargetSize, TargetSize);
                    state.Context.Clear();
                    state.Uconfig.Clear();
                    state.Shader.Clear();
                    if (mesh) state.PassthroughPrimitiveShader();
                    state.VertexShader(vertexProgram, vertexData).PixelShader(pixels[pass % 2], pixelData).Emit(pm4);
                }

                pm4.Shader(Sh.UserDataGs0, vertexData);
                pm4.Shader(Sh.UserDataPs0, pixelData);
                var kind = draw * 7 % 10;
                if (kind < counted + empty) pm4.DrawIndirect(rig.Memory.Upload<uint>([kind < counted ? 6u : 0u, 1, 0, 0], 16));
                else if (kind < counted + empty + gpuCounted) pm4.DrawIndirect(gpuRecords + (((ulong)draw + 1) * 16));
                else pm4.DrawAuto(6);
            }

            return pm4.ToArray();
        }

        // ResolveClasses: one pass of draws with a vertex table and a material table of their own each, in runs of drawCount /
        // _CLASS_PROGRAMS (16) draws that keep their programs and differ in the user data alone. The pixel program loads its
        // constants' V# from the material table too, so the resolver finds other words in either table when one is written.
        ResolveClassDraws ResolveClassStream()
        {
            var pm4 = new ScenePm4();
            var programs = Setting("CLASS_PROGRAMS", 16);
            var run = (drawCount + programs - 1) / programs;
            // s_load_dwordx4 s[4:7], s[0:1], 0x210; s_waitcnt lgkmcnt(0)
            var pixels = Enumerable.Range(0, programs)
                .Select(index => rig.Program([0xF4080100u, 0xFA000210u, 0xBF8CC07Fu, .. WithNops(TablePixel(5), index)])).ToArray();
            var vertices = Enumerable.Range(0, programs).Select(index => rig.Program(WithNops(TableVertex, index))).ToArray();
            var vertexTables = new ulong[drawCount];
            var pixelTables = new ulong[drawCount];
            const int TableWords = 0x210 / sizeof(uint);
            for (var draw = 0; draw < drawCount; draw++)
            {
                var mesh = meshes[draw % Meshes];
                vertexTables[draw] = rig.Memory.Upload<uint>(rig.Read<uint>(mesh.table, 20), 256);
                pixelTables[draw] = rig.Memory.Upload<uint>(
                    [.. rig.Read<uint>(materials[draw % Materials], TableWords), .. Descriptors.Buffer(pixelConstants, 16, 2)], 256);
                uint[] vertexData = [Descriptors.Lo(vertexTables[draw]), Descriptors.Hi(vertexTables[draw]), 0, 0, .. Descriptors.Buffer(objectConstants, 16, 4)];
                uint[] pixelData = [Descriptors.Lo(pixelTables[draw]), Descriptors.Hi(pixelTables[draw]), 0, 0, 0, 0, 0, 0];
                if (draw == 0) EmitDraw(pm4, 0, 0, fullState: true, mesh, materials[0]);
                if (draw % run == 0)
                {
                    var state = new SceneState(TargetSize, TargetSize);
                    state.Context.Clear();
                    state.Uconfig.Clear();
                    state.Shader.Clear();
                    state.VertexShader(vertices[draw / run], vertexData).PixelShader(pixels[draw / run], pixelData).Emit(pm4);
                }
                else
                {
                    pm4.Shader(Sh.UserDataGs0, vertexData);
                    pm4.Shader(Sh.UserDataPs0, pixelData);
                }

                pm4.DrawIndexed(mesh.indices, 6, 6);
            }

            // Other buffers for the constants V#s the tables hold, one for each pass over the draws in turn.
            var copies = Enumerable.Range(0, 64).Select(_ => rig.Memory.Upload<float>([0.0625f, 0, 0, 0, 0, 0, 0, 0], 256)).ToArray();
            return new ResolveClassDraws(pm4.ToArray(), run, [.. vertexTables.Select(table => table + 0x40)], [.. pixelTables.Select(table => table + 0x210)], copies);
        }

        // RGBA32F 16x16 storage images: the first sixteen dispatches sample sources, the others what dispatch n - 16
        // stored; every dispatch stores two images and a buffer no other writes, so the results do not depend on order.
        var sources = Enumerable.Range(0, StorageImages).Select(index =>
            Texels(rig, StorageEdge, StorageEdge, 1, 16, (_, y, x) => BitConverter.SingleToUInt32Bits((index + y + x) / 64f))).ToArray();
        var storage = Enumerable.Range(0, dispatchCount).Select(_ => Texels(rig, StorageEdge, StorageEdge, 1, 16, (_, _, _) => 0)).ToArray();
        var scratch = Enumerable.Range(0, dispatchCount).Select(_ => Texels(rig, StorageEdge, StorageEdge, 1, 16, (_, _, _) => 0)).ToArray();
        var readBuffers = Enumerable.Range(0, 8).Select(index =>
            rig.Memory.Upload<uint>(Enumerable.Range(0, (int)(StorageEdge * StorageEdge)).Select(word => (uint)(word * 3 + index)).ToArray(), 256)).ToArray();
        var writeBuffers = Enumerable.Range(0, dispatchCount).Select(_ => rig.Memory.Upload<uint>(new uint[StorageEdge * StorageEdge], 256)).ToArray();
        var computePrograms = Enumerable.Range(0, 4).Select(count => rig.Program(WithNops(TableCompute, count))).ToArray();

        uint[] DispatchStream()
        {
            var pm4 = new ScenePm4();
            for (var dispatch = 0; dispatch < dispatchCount; dispatch++)
            {
                var table = new List<uint>();
                table.AddRange(Descriptors.Texture(dispatch < StorageImages ? sources[dispatch] : storage[dispatch - StorageImages], Rgba32F, StorageEdge, StorageEdge));
                for (var texture = 1; texture < 5; texture++)
                    table.AddRange(Descriptors.Texture(textures[(dispatch * 3 + texture) % SampledTextures], Rgba8, TextureSize, TextureSize));
                table.AddRange(Descriptors.Texture(storage[dispatch], Rgba32F, StorageEdge, StorageEdge));
                table.AddRange(Descriptors.Texture(scratch[dispatch], Rgba32F, StorageEdge, StorageEdge));
                table.AddRange(samplers[dispatch % samplers.Length]);
                table.AddRange(samplers[(dispatch + 1) % samplers.Length]);
                for (var buffer = 0; buffer < 3; buffer++)
                    table.AddRange(Descriptors.Buffer(readBuffers[(dispatch + buffer) % readBuffers.Length], 4, StorageEdge * StorageEdge, 20));
                table.AddRange(Descriptors.Buffer(writeBuffers[dispatch], 4, StorageEdge * StorageEdge, 20));
                var address = rig.Memory.Upload<uint>([.. table], 256);
                var state = new SceneState(1, 1);
                state.Context.Clear();
                state.Uconfig.Clear();
                state.ComputeShader(computePrograms[(dispatch / 4) % computePrograms.Length], 8, 8, 1,
                    [Descriptors.Lo(address), Descriptors.Hi(address)], true, true, false, 1, 0);
                state.Emit(pm4);
                pm4.DispatchDirect(StorageEdge / 8, StorageEdge / 8, 1);
                if (dispatch % StorageImages == StorageImages - 1) pm4.Event(ScenePm4.EventCsPartialFlush);
            }

            return pm4.ToArray();
        }

        // The dispatch table DispatchStream binds for dispatch n, storing its buffer into writeBuffer.
        ulong DispatchTable(int dispatch, ulong writeBuffer)
        {
            var table = new List<uint>();
            table.AddRange(Descriptors.Texture(dispatch < StorageImages ? sources[dispatch] : storage[dispatch - StorageImages], Rgba32F, StorageEdge, StorageEdge));
            for (var texture = 1; texture < 5; texture++)
                table.AddRange(Descriptors.Texture(textures[(dispatch * 3 + texture) % SampledTextures], Rgba8, TextureSize, TextureSize));
            table.AddRange(Descriptors.Texture(storage[dispatch], Rgba32F, StorageEdge, StorageEdge));
            table.AddRange(Descriptors.Texture(scratch[dispatch], Rgba32F, StorageEdge, StorageEdge));
            table.AddRange(samplers[dispatch % samplers.Length]);
            table.AddRange(samplers[(dispatch + 1) % samplers.Length]);
            for (var buffer = 0; buffer < 3; buffer++)
                table.AddRange(Descriptors.Buffer(readBuffers[(dispatch + buffer) % readBuffers.Length], 4, StorageEdge * StorageEdge, 20));
            table.AddRange(Descriptors.Buffer(writeBuffer, 4, StorageEdge * StorageEdge, 20));
            return rig.Memory.Upload<uint>([.. table], 256);
        }

        // GameShaped: the draw stream shaped like a Demon's Souls frame where the read-binding memo sees it. _MESHES
        // (3000) meshes of about seven read-only ranges each (some 21k distinct ranges), _GAME_DRAWS (7300) draws a
        // round, each mesh in two draws in a row ~1.2 times a round, far apart; GameSubmissions submissions with a commit
        // about every SubmissionsPerCommit; in the last submission before each commit a WRITE_DATA every sixth draw into
        // a label area, held to the commit (~600 a round, pending for about half of each command buffer, which leaves
        // the v1 memo the ~38% of hits it had in game), every 200th of them into the object constants every draw binds;
        // four dispatches at the start of each pass storing four buffers that
        // the draws of four meshes read as their normals; and a texture on far pages dropped every third submission and
        // made again when sampled next (image-set changes).
        // GameWords: GameShaped whose descriptor words change between rounds under unchanged keys, as Demon's Souls'
        // per-frame constants do (resolve memo miss_by words ~32% of its draws, key_miss user_data_only ~8.5%): every
        // third mesh's table points its constants V# at one of two zero buffers in turn, and every 32nd draw's pixel
        // constants V# (user data) at a copy of the pixel constants that changes every round. Same image as GameShaped.
        var gameMeshCount = Setting("MESHES", 3000);
        var gameDrawCount = Setting("GAME_DRAWS", 7300);
        const int PixelConstantCopies = 256;
        var alternateConstants = rig.Memory.Upload<float>(new float[8], 256);
        var pixelConstantCopies = Enumerable.Range(0, PixelConstantCopies)
            .Select(_ => rig.Memory.Upload<float>([0.0625f, 0, 0, 0, 0, 0, 0, 0], 256)).ToArray();
        Assert.All(pixelConstantCopies, copy => Assert.Equal(Descriptors.Hi(pixelConstantCopies[0]), Descriptors.Hi(copy)));
        // SHARPEMU_DS_DRAW_BENCH_COPIED_TABLES=1: the game meshes' vertex tables (one per 128 bytes) lie in the
        // destination of a copy kernel the host refuses, armed again for every command buffer, as Demon's Souls' draws
        // read a table its copy kernel writes every frame: off the worker each table word is owned by the copy's pending
        // write and answered from its source (~20 word tests a draw, as in game). The destination holds the copy's result.
        var copiedTables = Environment.GetEnvironmentVariable("SHARPEMU_DS_DRAW_BENCH_COPIED_TABLES") == "1";
        // SHARPEMU_DS_DRAW_BENCH_DISPATCH_EVERY=n: one of the four buffer-storing dispatches after every nth draw of the game
        // streams as well, as Demon's Souls runs its ~1000 dispatches a frame between draws: each holds the program
        // resolution of the draw after it (its gate), unless that draw's job looks ahead of dispatches
        // (SHARPEMU_PREFETCH_DRAW_LOOKAHEAD). 0 (the default) leaves the streams as they were.
        // SHARPEMU_DS_DRAW_BENCH_CHURN_EVERY=n: GameWords changes the table of every nth mesh between rounds (3 by default);
        // 1 changes them all, so nearly every revalidation of a kept stage finds its words changed.
        var churnEvery = Setting("CHURN_EVERY", 3);
        // SHARPEMU_DS_DRAW_BENCH_MESH_REPEAT=n: each game mesh is drawn in n draws in a row (2 by default). With 1, _MESHES
        // at _GAME_DRAWS and _CHURN_EVERY=1, every draw has a mesh of its own whose table changes every round.
        var meshRepeat = Setting("MESH_REPEAT", 2);
        // SHARPEMU_DS_DRAW_BENCH_IDENTICAL_RUN=n: each direct game draw (indexed or automatic, not indirect) is followed by
        // n - 1 draws that write no register and differ from it only in first index and count (an indexed draw: one of
        // the quad's two triangles, from the same index buffer; an automatic draw: its first triangle), as Demon's Souls
        // issues runs of draws under one material (1, the default, adds none). The wall and CPU times are then per draw
        // of the longer stream, which counts them as items.
        var identicalRun = Setting("IDENTICAL_RUN", 1);
        var identicalExtras = 0;
        var dispatchEvery = int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_DS_DRAW_BENCH_DISPATCH_EVERY"), out var every) && every > 0 ? every : 0;
        // SHARPEMU_DS_DRAW_BENCH_DISPATCH_REBIND=1: those dispatches run each program over the four tables in turn, so a
        // dispatch's user data differs from the last of its program and its kept program is rebound (Demon's Souls: ~95%
        // of dispatches rebound, ~2% kept, ~2.5% resolved); without it each program keeps one table and is kept.
        var dispatchRebind = Environment.GetEnvironmentVariable("SHARPEMU_DS_DRAW_BENCH_DISPATCH_REBIND") == "1";
        // SHARPEMU_DS_DRAW_BENCH_BURST=1: a round's game streams are all submitted before the worker records any, as
        // Demon's Souls submits ~13 command buffers at once, so the collector call after each submission lies between
        // draws (and is looked ahead of with SHARPEMU_PREFETCH_DRAW_LOOKAHEAD); one commit and one copy arming a round,
        // and the churned textures unregistered after it. 0 (the default) records each submission as it is queued.
        var burst = Environment.GetEnvironmentVariable("SHARPEMU_DS_DRAW_BENCH_BURST") == "1";
        ulong copyDestination = 0, copySource = 0, copyWords = 0;
        void ArmCopiedTables()
        {
            if (copyWords == 0) return;
            Assert.False(rig.Host.TryCopyWordsOnHost(copyDestination, copySource, copyWords - 1, copyWords));
            rig.Host.NoteGuestMemoryWrite(copyDestination, copyWords * sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
        }

        (uint[][] Streams, ulong[] Written, ulong[] Churn, (ulong Address, uint[] Even, uint[] Odd)[] WordChurn, (int Stream, int Word)[] KeyChurn)
            GameStreams(bool churnWords)
        {
            identicalExtras = 0;
            if (copiedTables)
            {
                copyWords = (ulong)gameMeshCount * 32;
                copyDestination = rig.Memory.Allocate(copyWords * sizeof(uint), 0x10000);
                copySource = rig.Memory.Allocate(copyWords * sizeof(uint), 0x10000);
                rig.Host.HostKernelCopyMode = MetalHostKernelCopyMode.Off;
                rig.Host.HostKernelCopyDryRun = false;
            }

            var gameMeshes = Enumerable.Range(0, gameMeshCount)
                .Select(mesh => Mesh(mesh, tableAt: copiedTables ? copyDestination + (ulong)mesh * 128 : 0)).ToArray();
            if (copiedTables)
            {
                // dst[i] = src[i % (words - 1)]: the source is the destination, and the destination's last word (padding) its first.
                var copied = rig.Read<uint>(copyDestination, (int)copyWords);
                rig.Memory.Write<uint>(copySource, copied);
                rig.Memory.Write32(copyDestination + (copyWords - 1) * sizeof(uint), copied[0]);
            }

            var written = Enumerable.Range(0, 4).Select(_ => rig.Memory.Upload<uint>(new uint[StorageEdge * StorageEdge], 256)).ToArray();
            var dynamicMeshes = written.Select((buffer, index) => Mesh(index, normalBuffer: buffer)).ToArray();
            var dispatchTables = written.Select((buffer, index) => DispatchTable(index, buffer)).ToArray();
            var labels = rig.Memory.Allocate(0x10000, 0x10000);
            var churn = Enumerable.Range(0, ChurnTextures).Select(index =>
                Texels(rig, TextureSize, TextureSize, 1, 4, (_, y, x) => 0x30000000u + (uint)index * 0x00020406u + y * 0x0200u + x * 0x20u)).ToArray();
            var churnMaterials = churn.Select((texture, index) =>
            {
                var table = new List<uint>();
                table.AddRange(Descriptors.Texture(texture, Rgba8, TextureSize, TextureSize));
                for (var slot = 1; slot < 12; slot++)
                    table.AddRange(Descriptors.Texture(textures[(index * 5 + slot * 3) % SampledTextures], Rgba8, TextureSize, TextureSize));
                for (var slot = 0; slot < 2; slot++)
                    table.AddRange(Descriptors.Texture(arrays[(index + slot) % ArrayTextures], Rgba8, TextureSize, TextureSize, type: 13, depthOrLastLayer: 1));
                for (var sampler = 0; sampler < 5; sampler++) table.AddRange(samplers[(sampler + index) % samplers.Length]);
                return rig.Memory.Upload<uint>([.. table], 256);
            }).ToArray();

            var streams = new uint[GameSubmissions][];
            var passLength = (gameDrawCount + Passes - 1) / Passes;
            var labelWrites = 0;
            var wordChurn = churnWords
                ? gameMeshes.Where((_, index) => index % churnEvery == 0).Select(mesh =>
                    (mesh.table + 0x40, rig.Read<uint>(mesh.table + 0x40, 4), Descriptors.Buffer(alternateConstants, 16, 2))).ToArray()
                : [];
            var keyChurn = new List<(int Stream, int Word)>();
            var keyChurnStarts = new List<(int Stream, int Start, int End)>();
            ScenePm4? pm4 = null;
            var submission = -1;
            for (var draw = 0; draw <= gameDrawCount; draw++)
            {
                var next = draw == gameDrawCount ? GameSubmissions : (int)((long)draw * GameSubmissions / gameDrawCount);
                if (next != submission)
                {
                    if (pm4 is not null) streams[submission] = pm4.ToArray();
                    if (draw == gameDrawCount) break;
                    pm4 = new ScenePm4();
                    submission = next;
                }

                var pass = draw / passLength;
                var passStart = draw % passLength == 0;
                if (passStart)
                {
                    for (var dispatch = 0; dispatch < dispatchTables.Length; dispatch++)
                    {
                        var compute = new SceneState(1, 1);
                        compute.Context.Clear();
                        compute.Uconfig.Clear();
                        compute.ComputeShader(computePrograms[dispatch % computePrograms.Length], 8, 8, 1,
                            [Descriptors.Lo(dispatchTables[dispatch]), Descriptors.Hi(dispatchTables[dispatch])], true, true, false, 1, 0);
                        compute.Emit(pm4!);
                        pm4!.DispatchDirect(StorageEdge / 8, StorageEdge / 8, 1);
                    }
                }

                var firstOfSubmission = (int)((long)draw * GameSubmissions / gameDrawCount) != (int)((long)(draw - 1) * GameSubmissions / gameDrawCount) || draw == 0;
                var mesh = draw % 16 == 15
                    ? dynamicMeshes[draw / 16 % dynamicMeshes.Length]
                    : gameMeshes[(int)((ulong)(draw / meshRepeat) * 7919UL % (ulong)gameMeshCount)];
                var material = firstOfSubmission
                    ? churnMaterials[submission % ChurnTextures]
                    : materials[(draw * 11 + pass * 3) % Materials];
                var newKey = churnWords && draw % 32 == 7;
                var emittedFrom = pm4!.Count;
                EmitDraw(pm4!, draw, pass, passStart || firstOfSubmission, mesh, material, newKey ? pixelConstantCopies[0] : 0);
                if (newKey) keyChurnStarts.Add((submission, emittedFrom, pm4!.Count));
                for (var repeat = 1; repeat < identicalRun && draw % 10 is < 7 or 9; repeat++)
                {
                    identicalExtras++;
                    if (draw % 10 == 9)
                    {
                        pm4!.DrawAuto(3);
                        continue;
                    }

                    var first = (uint)(repeat % 2) * 3;
                    pm4!.DrawIndexed(mesh.indices + first * 2, 6 - first, 3);
                }
                if (dispatchEvery != 0 && draw % dispatchEvery == dispatchEvery - 1)
                {
                    var dispatch = draw / dispatchEvery % dispatchTables.Length;
                    var program = dispatchRebind ? draw / dispatchEvery / dispatchTables.Length % computePrograms.Length : dispatch % computePrograms.Length;
                    var compute = new SceneState(1, 1);
                    compute.Context.Clear();
                    compute.Uconfig.Clear();
                    compute.ComputeShader(computePrograms[program], 8, 8, 1,
                        [Descriptors.Lo(dispatchTables[dispatch]), Descriptors.Hi(dispatchTables[dispatch])], true, true, false, 1, 0);
                    compute.Emit(pm4!);
                    pm4!.DispatchDirect(StorageEdge / 8, StorageEdge / 8, 1);
                }

                var commitFollows = (int)((submission + 1) / SubmissionsPerCommit) != (int)(submission / SubmissionsPerCommit);
                if (commitFollows && draw % 6 == 5)
                {
                    labelWrites++;
                    var constants = labelWrites % 200 == 0;
                    var address = constants ? objectConstants + 0x3C : labels + (ulong)(labelWrites % 4096) * 4;
                    pm4!.Packet(ScenePm4.OpWriteData, [1u << 8, (uint)address, (uint)(address >> 32), constants ? 0u : (uint)labelWrites]);
                }
            }

            // The word of each such draw that holds its pixel constants' low address bits (found once in its packets).
            foreach (var (stream, start, end) in keyChurnStarts)
            {
                var found = Enumerable.Range(start, end - start).Where(word => streams[stream][word] == Descriptors.Lo(pixelConstantCopies[0])).ToArray();
                Assert.Single(found);
                keyChurn.Add((stream, found[0]));
            }

            return (streams, written, churn, wordChurn, [.. keyChurn]);
        }

        using var load = new BackgroundLoad(Setting("SPIN_THREADS", 0), Setting("MEM_THREADS", 0));
        var phases = Enum.GetValues<RenderPhaseProfile.Phase>().Where(phase => phase != RenderPhaseProfile.Phase.Count).ToArray();
        var profiling = RenderPhaseProfile.Enabled;
        var results = new List<object>();
        ulong submissionId = 1000;
        foreach (var variation in Enum.GetValues<Variation>().Where(variation => only is null || variation.ToString() == only))
        {
            if (variation == Variation.ResolveClasses)
            {
                // Asked for by name alone.
                if (only is null) continue;
                results.Add(MeasureResolveClasses(rig, ResolveClassStream(), drawCount, warm: Setting("WARM", 3), rounds));
                continue;
            }

            if (variation == Variation.Deltas)
            {
                var deltas = DeltaStream();
                results.Add(MeasureDeltas(rig, deltas, drawCount, warm, rounds, [.. targets.SelectMany(set => set)]));
                results.Add(MeasureResolveDeltas(rig, deltas, warm, rounds, [.. targets.SelectMany(set => set)],
                    [.. materials.Select(static material => (Descriptors.Lo(material), Descriptors.Hi(material)))]));
                continue;
            }

            if (variation is Variation.Pointers or Variation.MeshPointers)
            {
                var pointers = PointerStream(mesh: variation == Variation.MeshPointers);
                results.Add(MeasurePointers(rig, pointers, drawCount, warm, rounds, [.. targets.SelectMany(set => set)], variation));
                continue;
            }

            if (variation == Variation.Shaders)
            {
                var shaders = ShaderStream(rig, drawCount, targets, depths, meshes, materials, out var stored);
                results.Add(MeasureShaders(rig, shaders, drawCount, warm, rounds, [.. targets.SelectMany(set => set)], stored));
                continue;
            }

            if (variation == Variation.TakeRepair)
            {
                FarDepths();
                var plain = DrawStream();
                results.Add(MeasureTakeRepair(rig, plain, drawCount + drawIdenticalExtras, warm, rounds, [.. targets.SelectMany(set => set)],
                    [.. meshes.Select(static mesh => mesh.table + 0x40)]));
                continue;
            }

            var game = variation is Variation.GameShaped or Variation.GameWords ? GameStreams(variation == Variation.GameWords) : default;
            var words = variation switch
            {
                Variation.Draws => DrawStream(),
                Variation.Dispatches => DispatchStream(),
                _ => [],
            };
            var items = variation switch
            {
                Variation.Draws => drawCount + drawIdenticalExtras,
                Variation.Dispatches => dispatchCount,
                _ => gameDrawCount + identicalExtras,
            };
            var streamAddress = words.Length != 0 ? rig.Memory.Upload<uint>(words, 256) : 0;
            var gameStreams = game.Streams?.Select(stream => (Address: rig.Memory.Upload<uint>(stream, 256), Length: (uint)stream.Length)).ToArray();
            var wall = new List<double>();
            var cpu = new List<double>();
            var instructions = new List<double>();
            var cycles = new List<double>();
            var clocks = new List<double>();
            var phaseTotals = new Dictionary<string, double>();
            long allocated = 0;
            long allAllocated = 0;
            long passes = 0;
            var collections = 0;
            MetalEncodeRing.Totals recorded = default;
            var arms = EncodeArms.Requested(block: 4, warm);
            // The shard bench takes the resolutions of the worker's last warm round (its program takes, in order).
            var translation = shardBench ? TranslationField.GetValue(rig.Host)! : null;
            var liveExecutor = translation is not null ? (SharpEmu.Libs.Gpu.Rendering.RenderExecutor)TranslationExecutor.GetValue(translation)! : null;
            var capture = liveExecutor is not null
                ? new CapturingPrefetch(liveExecutor.Prefetch ?? throw new InvalidOperationException("The shard bench needs the parallel resolver."))
                : null;
            if (capture is not null) liveExecutor!.Prefetch = capture;
            for (var round = 0; round < warm + rounds; round++)
            {
                if (capture is not null)
                {
                    if (round == warm)
                    {
                        liveExecutor!.Prefetch = capture.Inner;
                        Output.WriteLine($"captured round, worker resolver: {PrefetchCounters.Invoke(rig.Host, null)}");
                        // SHARPEMU_DS_SHARD_BENCH_NEW_EVERY=n: one draw in n more takes per-frame pixel constants (a new key every
                        // frame), on top of the stream's every 32nd.
                        var newEvery = int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_DS_SHARD_BENCH_NEW_EVERY"), out var everyNew) && everyNew > 0 ? everyNew : 0;
                        var jobs = CapturedJobs(capture.Jobs!, Descriptors.Lo(pixelConstantCopies[(warm - 1) % PixelConstantCopies]), Descriptors.Lo(pixelConstants), newEvery);
                        results.Add(RunShardBench(rig, translation!, variation.ToString(), jobs,
                            frame =>
                            {
                                // The replay resolves every job while the tables' copy is pending, so each read goes through to
                                // the copy's source: the churn is written there too (Demon's Souls' copy source changes per frame).
                                foreach (var (address, even, odd) in game.WordChurn ?? [])
                                {
                                    rig.Memory.Write<uint>(address, frame % 2 == 0 ? even : odd);
                                    if (copyWords != 0) rig.Memory.Write<uint>(copySource + (address - copyDestination), frame % 2 == 0 ? even : odd);
                                }

                                foreach (var job in capture.Jobs!.Where(job => job.KeyWord >= 0))
                                    job.Banks.Shader.Pixel.UserScalars.Values[job.KeyWord] = Descriptors.Lo(pixelConstantCopies[frame % PixelConstantCopies]);
                                ArmCopiedTables();
                            },
                            () =>
                            {
                                rig.Host.FlushCommandBuffer();
                                rig.Drain();
                            },
                            firstFrame: warm));
                        break;
                    }

                    capture.Jobs = round == warm - 1 ? [] : null;
                    // The worker's own resolver counters over the captured round (the single-resolver mix in situ).
                    if (round == warm - 1) _ = PrefetchCounters.Invoke(rig.Host, null);
                }

                if (round == warm)
                {
                    _ = SharpEmu.Libs.Gpu.Rendering.RenderRecorderStatistics.TakeInPlaceReport();
                    _ = PrefetchCounters.Invoke(rig.Host, null);
                    _ = KeptProgramsReport.Invoke(null, null);
                    recorded = rig.Host.EncodeRing?.Counters ?? default;
                }
                foreach (var (address, even, odd) in game.WordChurn ?? []) rig.Memory.Write<uint>(address, round % 2 == 0 ? even : odd);
                foreach (var (stream, word) in game.KeyChurn ?? [])
                    rig.Memory.Write32(gameStreams![stream].Address + (ulong)word * 4, Descriptors.Lo(pixelConstantCopies[round % PixelConstantCopies]));
                RenderPasses.SetValue(rig.Host, 0L);
                arms?.Begin(rig.Host, round);
                var before = profiling ? phases.Select(phase => PhaseTicks(phase)).ToArray() : null;
                if (gameStreams is null) rig.Host.CommandStream.EnqueueGraphics(streamAddress, (uint)words.Length, ++submissionId, null);
                var allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
                var allBefore = GC.GetTotalAllocatedBytes(precise: false);
                var collectionsBefore = GC.CollectionCount(0);
                var countsBefore = GameDispatchCostBenchTests.ThreadCounts();
                var cpuStarted = ThreadCpuNanoseconds();
                var started = Stopwatch.GetTimestamp();
                if (gameStreams is null)
                {
                    rig.RecordPending();
                }
                else if (burst)
                {
                    ArmCopiedTables();
                    for (var index = 0; index < gameStreams.Length; index++)
                    {
                        rig.Host.CommandStream.EnqueueGraphics(gameStreams[index].Address, gameStreams[index].Length, ++submissionId, null);
                    }

                    rig.RecordPending();
                    rig.Host.FlushCommandBuffer();
                    for (var index = 2; index < gameStreams.Length; index += 3)
                    {
                        ((SharpEmu.HLE.GpuMemory.IGuestImageStore)rig.Host.ImageCache).Unregister(game.Churn[index % ChurnTextures], 0x10000);
                    }
                }
                else
                {
                    ArmCopiedTables();
                    for (var index = 0; index < gameStreams.Length; index++)
                    {
                        rig.Host.CommandStream.EnqueueGraphics(gameStreams[index].Address, gameStreams[index].Length, ++submissionId, null);
                        rig.RecordPending();
                        if ((int)((index + 1) / SubmissionsPerCommit) != (int)(index / SubmissionsPerCommit))
                        {
                            rig.Host.FlushCommandBuffer();
                            ArmCopiedTables();
                        }

                        if (index % 3 == 2)
                        {
                            var churn = game.Churn[index % ChurnTextures];
                            ((SharpEmu.HLE.GpuMemory.IGuestImageStore)rig.Host.ImageCache).Unregister(churn, 0x10000);
                        }
                    }
                }

                var elapsed = Stopwatch.GetTimestamp() - started;
                var cpuElapsed = ThreadCpuNanoseconds() - cpuStarted;
                var countsAfter = GameDispatchCostBenchTests.ThreadCounts();
                var instructionsElapsed = countsAfter.Instructions - countsBefore.Instructions;
                var cyclesElapsed = countsAfter.Cycles - countsBefore.Cycles;
                var roundAllocated = GC.GetAllocatedBytesForCurrentThread() - allocatedBefore;
                var roundAll = GC.GetTotalAllocatedBytes(precise: false) - allBefore;
                var roundCollections = GC.CollectionCount(0) - collectionsBefore;
                rig.Drain();
                arms?.End(round, cpuElapsed / 1e6, instructionsElapsed);
                passes = (long)RenderPasses.GetValue(rig.Host)!;
                var counters = rig.Host.ReadAndResetPerfCounters();
                if (round < warm) continue;
                wall.Add(elapsed * 1e6 / Stopwatch.Frequency / items);
                cpu.Add(cpuElapsed / 1e3 / items);
                instructions.Add(instructionsElapsed / (double)items);
                cycles.Add(cyclesElapsed / (double)items);
                clocks.Add(cyclesElapsed / (double)cpuElapsed);
                allocated += roundAllocated;
                allAllocated += roundAll;
                collections += roundCollections;
                if (before is null) continue;
                for (var index = 0; index < phases.Length; index++)
                {
                    var delta = PhaseTicks(phases[index]) - before[index];
                    if (delta == 0) continue;
                    var key = phases[index].ToString();
                    phaseTotals[key] = phaseTotals.GetValueOrDefault(key) + delta * 1e6 / Stopwatch.Frequency / items;
                }
            }

            if (capture is not null) continue;
            var prefetch = (string)PrefetchCounters.Invoke(rig.Host, null)!;
            // The recorder's target reuse over the measured rounds, and the render passes of the last one.
            var inPlace = SharpEmu.Libs.Gpu.Rendering.RenderRecorderStatistics.TakeInPlaceReport();
            // The compute kept programs of the measured rounds; the graphics ones and the resolve memo are in the prefetch counters.
            var kept = (string)KeptProgramsReport.Invoke(null, null)!;
            // Read-only bindings answered from the one before (MetalReadBindingMemo) over every round, warm-up included.
            var bindings = (string)ReadBindingCounters.Invoke(rig.Host, null)!;
            var checksum = 0xCBF29CE484222325UL;
            void Fold(ulong address, int count)
            {
                foreach (var word in rig.Read<uint>(address, count)) checksum = (checksum ^ word) * 0x100000001B3UL;
            }

            if (variation != Variation.Dispatches)
            {
                foreach (var set in targets)
                foreach (var target in set)
                    Fold(target, (int)(SceneDraws.LinearPitchBytes(TargetSize, 16) / 4 * TargetSize));
                foreach (var buffer in game.Written ?? []) Fold(buffer, (int)(StorageEdge * StorageEdge));
            }
            else
            {
                foreach (var image in storage.Concat(scratch)) Fold(image, (int)(SceneDraws.LinearPitchBytes(StorageEdge, 16) / 4 * StorageEdge));
                foreach (var buffer in writeBuffers) Fold(buffer, (int)(StorageEdge * StorageEdge));
            }

            wall.Sort();
            cpu.Sort();
            instructions.Sort();
            cycles.Sort();
            clocks.Sort();
            var unit = variation == Variation.Dispatches ? "dispatch" : "draw";
            Output.WriteLine($"{variation}: wall median {wall[wall.Count / 2]:F2} us/{unit}, p25 {wall[wall.Count / 4]:F2}; " +
                $"thread cpu median {cpu[cpu.Count / 2]:F2}, p25 {cpu[cpu.Count / 4]:F2}; instructions median {instructions[instructions.Count / 2]:F0}, p25 {instructions[instructions.Count / 4]:F0}; {allocated / (double)(rounds * items):F0} B/{unit} (all threads {allAllocated / (double)(rounds * items):F0}), " +
                $"gen0 {collections}; checksum {checksum:X16}");
            foreach (var arm in arms?.Report() ?? []) Output.WriteLine($"{variation}: {arm}");
            // With SHARPEMU_METAL_V2_ENCODE_THREAD: what one of them takes to write into the encoder ring and to play.
            if (rig.Host.EncodeRing?.Counters is { } ring)
            {
                double Each(double end, double start) => (end - start) / ((long)rounds * items);
                Output.WriteLine($"{variation}: encoder ring, a {unit}: {Each(ring.Records, recorded.Records):F1} records, " +
                    $"{Each(ring.Bytes, recorded.Bytes):F0} B, write {Each(ring.WriteMs, recorded.WriteMs) * 1000:F2} us, " +
                    $"play {Each(ring.PlayMs, recorded.PlayMs) * 1000:F2} us, played by others {Each(ring.PlayElsewhereMs, recorded.PlayElsewhereMs) * 1000:F2} us");
            }

            results.Add(new
            {
                variation = variation.ToString(),
                items,
                identicalRun,
                identicalExtras = identicalExtras + drawIdenticalExtras,
                rounds,
                wallMedianMicroseconds = wall[wall.Count / 2],
                wallP25Microseconds = wall[wall.Count / 4],
                wallMinMicroseconds = wall[0],
                cpuMedianMicroseconds = cpu[cpu.Count / 2],
                cpuP25Microseconds = cpu[cpu.Count / 4],
                instructionsMedian = instructions[instructions.Count / 2],
                instructionsP25 = instructions[instructions.Count / 4],
                cyclesMedian = cycles[cycles.Count / 2],
                cyclesP25 = cycles[cycles.Count / 4],
                gigahertzMedian = clocks[clocks.Count / 2],
                allocatedBytesPerItem = allocated / (double)(rounds * items),
                allThreadsAllocatedBytesPerItem = allAllocated / (double)(rounds * items),
                gen0Collections = collections,
                gen0CollectionsPerThousandItems = collections * 1000.0 / (rounds * items),
                checksum = $"{checksum:X16}",
                counters = prefetch,
                kept,
                bindings,
                inPlace,
                passesLastRound = passes,
                phaseMicroseconds = phaseTotals.Where(pair => pair.Value / rounds >= 0.005)
                    .OrderByDescending(pair => pair.Value).ToDictionary(pair => pair.Key, pair => Math.Round(pair.Value / rounds, 3)),
            });
        }

        Assert.Empty(rig.Fatals);
        File.WriteAllText(path, JsonSerializer.Serialize(
            new { arch = RuntimeInformation.ProcessArchitecture.ToString(), profiling, gc = System.Runtime.GCSettings.IsServerGC ? "server" : "workstation", results },
            new JsonSerializerOptions { WriteIndented = true }));
    }
}
