// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// A pixel program the game drew is recorded in the graphics prewarm list, and the prewarm's
// replay of the record translates to the very MSL the draw compiled: the library the
// prewarm makes is the one the game asks for. The draw's translation depends on the
// process-wide mip-statistics switch, so the replay must run with it set the same way.
[Collection(SchedulingStateCollection.Name)]
public sealed class GraphicsPrewarmReplayTests : IDisposable
{
    private const ulong CodeAddress = PipelineTestGuest.MemoryBase + 0x1_0000;
    private const ulong HeaderAddress = PipelineTestGuest.MemoryBase + 0x8000;
    private const uint ImageType2D = 9;

    // MRT0 = the 2D image T# s[0:7] sampled through S# s[8:11] at PARAM0.xy (s12 is the primitive mask).
    private static readonly uint[] SampledTexture =
    [
        0xBEFC030C,                // s_mov_b32 m0, s12
        0xC8080000,                // v_interp_p1_f32_e32 v2, v0, attr0.x
        0xC8090001,                // v_interp_p2_f32_e32 v2, v1, attr0.x
        0xC80C0100,                // v_interp_p1_f32_e32 v3, v0, attr0.y
        0xC80D0101,                // v_interp_p2_f32_e32 v3, v1, attr0.y
        0xF0800F08, 0x00400402,    // image_sample v[4:7], v[2:3], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x07060504,    // exp mrt0 v4, v5, v6, v7 done vm
        0xBF810000,                // s_endpgm
    ];

    // A wave32 row scan read at lanes 15 and 31 (Gen5MslTranslator.WaveReductions): s80 copies the entry EXEC,
    // s0 = EXEC & s80, V_CNDMASK gives lanes outside s0 the identity, a DPP row_shr 1/2/4/8 add scans each row.
    private static readonly uint[] RowScan =
    [
        0xD7650000, 0x020100C1,    // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xBE89037E,                // s_mov_b32 s9, exec_lo
        0xBED0037E,                // s_mov_b32 s80, exec_lo
        0x8A50FF50, 0xFFF80000,    // s_andn2_b32 s80, s80, 0xfff80000
        0x34020083,                // v_lshlrev_b32 v1, 3, v0
        0x4A0202FF, 0x00000064,    // v_add_nc_u32 v1, 0x64, v1
        0x8700507E,                // s_and_b32 s0, exec_lo, s80
        0xBE94407E,                // s_orn2_saveexec_b32 s20, exec_lo
        0xD5010002, 0x00020280,    // v_cndmask_b32_e64 v2, 0, v1, s0
        0x4A0404FA, 0xFF011102,    // v_add_nc_u32_dpp v2, v2, v2 row_shr:1 row_mask:0xf bank_mask:0xf
        0x4A0404FA, 0xFF011202,    // v_add_nc_u32_dpp v2, v2, v2 row_shr:2 row_mask:0xf bank_mask:0xf
        0x4A0404FA, 0xFF011402,    // v_add_nc_u32_dpp v2, v2, v2 row_shr:4 row_mask:0xf bank_mask:0xf
        0x4A0404FA, 0xFF011802,    // v_add_nc_u32_dpp v2, v2, v2 row_shr:8 row_mask:0xf bank_mask:0xf
        0xBEFE0314,                // s_mov_b32 exec_lo, s20
        0xD7600001, 0x02011F02,    // v_readlane_b32 s1, v2, 15
        0xD7600002, 0x02013F02,    // v_readlane_b32 s2, v2, 31
        0x7E080201,                // v_mov_b32 v4, s1
        0x7E0A0202,                // v_mov_b32 v5, s2
        0x7E180209,                // v_mov_b32 v12, s9
        0xF800180F, 0x0C000504,    // exp mrt0 v4, v5, v0, v12 done vm
        0xBF810000,                // s_endpgm
    ];

    // Per lane, the T# at key * 32 of a table (V# at s[0:1] + 0x10) sampled in a waterfall, the texel stored through the
    // V# at + 0x20: the program of MetalBindlessHeapTests, whose T# is a record of the bindless heap on a host with one.
    private static readonly uint[] HeapSample =
    [
        0xF4080200, 0xFA000010, 0xF4080600, 0xFA000020, 0xF4080700, 0xFA000030, 0xBF8CC07F, 0x34020082,
        0x4A0202FF, 0x00014000, 0x34060084, 0xE0301000, 0x80060201, 0xBF8C3F70, 0x2C160484, 0x7E0802F0,
        0x7E0A02F0, 0x7E0C02F2, 0x7E0E0280, 0xBE86047E, 0x7E260281, 0x7EC8050B, 0xBE94047E, 0x7DA41664,
        0x8F648564, 0x7E260280, 0xF42C0304, 0xC8000000, 0xBF8CC07F, 0xF0900F28, 0x00E31404, 0xBEFE0414,
        0x7DAA2680, 0xBF89FFF3, 0xBEFE0406, 0xBF8C3F70, 0xE0781000, 0x80061403, 0xBF810000,
    ];

    private const ulong HeapBlockAddress = PipelineTestGuest.MemoryBase + 0x2_0000;
    private const ulong HeapTableAddress = PipelineTestGuest.MemoryBase + 0x4_0000;
    private const uint HeapEntries = 64;

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "SharpEmuTests", Guid.NewGuid().ToString("N"));
    private readonly FatalScope _fatal = new();
    private readonly bool _previousMipStatistics = ResourceMaterializer.RecordMipStatistics;

    public void Dispose()
    {
        ResourceMaterializer.RecordMipStatistics = _previousMipStatistics;
        _fatal.Dispose();
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }

    private static uint[] UserData()
    {
        var userData = new uint[13];
        userData[0] = 0x20;                                                         // T# base
        userData[1] = 71u << 20;                                                    // 8_8_8_8 unorm
        userData[2] = (63u << 14) | 63u;                                            // 64 x 64
        userData[3] = (ImageType2D << 28) | Gen5ShaderTranslator.IdentityImageDstSelect;
        userData[5] = 1u << 25;                                                     // MIP_STATS_ENABLE
        return userData;
    }

    // The draw: translates with the switch as the Metal host sets it, and records the program.
    private string RecordDraw(bool mipStatistics, uint[]? program = null, bool pixelSubgroupArithmetic = false, bool bindlessHeap = false,
        uint[]? userData = null, Action<PipelineTestGuest>? prepare = null, Action<GraphicsPrewarmList>? beforeDraw = null,
        PixelInputInfo? pixelInfo = null)
    {
        ResourceMaterializer.RecordMipStatistics = mipStatistics;
        var drawn = new List<string>();
        var guest = new PipelineTestGuest(request =>
        {
            Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
            drawn.Add(shader.Source);
            return Encoding.UTF8.GetBytes(shader.Source);
        });
        using (var list = GraphicsPrewarmList.Open(_directory))
        {
            Assert.NotNull(list);
            beforeDraw?.Invoke(list);
            guest.Host.GraphicsPrewarm = list;
            guest.Host.PixelSubgroupArithmetic = pixelSubgroupArithmetic;
            guest.Host.SupportsBindlessHeap = bindlessHeap;
            guest.RegisterProgram(CodeAddress, HeaderAddress, program ?? SampledTexture);
            prepare?.Invoke(guest);
            var source = guest.Source(CodeAddress, ShaderStage.Pixel, userData ?? UserData());
            var options = new StageCompileOptions { PixelInfo = pixelInfo ?? new PixelInputInfo() };
            var cursor = 0u;
            guest.Programs.GetOrCompile(source, options, ref cursor, out _);
        }

        return Assert.Single(drawn);
    }

    // The prewarm: replays every recorded item through the shared request builders.
    private string Replay(bool mipStatistics, bool bindlessHeap = false)
    {
        ResourceMaterializer.RecordMipStatistics = mipStatistics;
        using var list = GraphicsPrewarmList.Open(_directory);
        Assert.NotNull(list);
        var item = Assert.Single(list.Loaded());
        var compiler = new FakeShaderCompiler(request =>
        {
            Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
            return Encoding.UTF8.GetBytes(shader.Source);
        });
        Assert.True(ShaderPrewarmCompiler.TryCompileGraphicsPrewarm(item, compiler, null, out var compiled, out var replayError, out _,
            bindlessHeap), replayError);
        Assert.NotNull(compiled);
        return Encoding.UTF8.GetString(((FakeCompiledShader)compiled).Spirv);
    }

    // A draw's quad mask makes another program of the same code, which the record has to name.
    [Theory]
    [InlineData(QuadDrop.Pixels)]
    [InlineData(QuadDrop.Samples)]
    public void ARecordedProgramThatDropsPixelsReplaysToTheSameMsl(QuadDrop dropped)
    {
        var drawn = RecordDraw(mipStatistics: true, pixelInfo: new PixelInputInfo { QuadDrop = dropped });
        Assert.Contains("sharpemu_quad_dropped", drawn);
        Assert.Equal(drawn, Replay(mipStatistics: true));
    }

    // What was loaded goes once the prewarm has taken it; the list still knows which programs it has.
    [Fact]
    public void ReleasedProgramsAreFreedAndNotRecordedAgain()
    {
        RecordDraw(mipStatistics: true);
        RecordDraw(mipStatistics: true, beforeDraw: static list =>
        {
            var body = BodyOfTheOnlyProgram(list);
            list.ReleaseLoaded();
            GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true);
            Assert.False(body.IsAlive);
            Assert.Throws<InvalidOperationException>(() => list.Loaded());
        });

        using var again = GraphicsPrewarmList.Open(_directory);
        Assert.NotNull(again);
        Assert.Single(again.Loaded());
    }

    // Who listens hears of what the session adds, once, as the next start will load it.
    [Fact]
    public void AListenerIsHandedWhatTheNextStartLoads()
    {
        var added = new List<GraphicsPrewarmList.Item>();
        RecordDraw(mipStatistics: true, beforeDraw: list => list.Added = added.Add);
        RecordDraw(mipStatistics: true, beforeDraw: list => list.Added = added.Add);
        var item = Assert.Single(added);
        using var next = GraphicsPrewarmList.Open(_directory);
        Assert.NotNull(next);
        var loaded = Assert.Single(next.Loaded());
        Assert.Equal((loaded.Identity, loaded.Code.Key), (item.Identity, item.Code.Key));
        Assert.Equal(loaded.Body, item.Body);
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static WeakReference BodyOfTheOnlyProgram(GraphicsPrewarmList list) => new(Assert.Single(list.Loaded()).Body);

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARecordedPixelProgramReplaysToTheMslTheDrawCompiled(bool mipStatistics)
    {
        var drawn = RecordDraw(mipStatistics);
        Assert.Equal(mipStatistics, drawn.Contains("mip_stats", StringComparison.Ordinal));
        Assert.Equal(drawn, Replay(mipStatistics));
    }

    [Fact]
    public void AReplayWithoutTheDrawsMipStatisticsSwitchMakesALibraryTheGameNeverAsksFor()
    {
        var drawn = RecordDraw(mipStatistics: true);
        Assert.NotEqual(drawn, Replay(mipStatistics: false));
    }

    private string RecordHeapDraw(bool bindlessHeap)
    {
        var userData = new uint[16];
        userData[0] = unchecked((uint)HeapBlockAddress);
        userData[1] = (uint)(HeapBlockAddress >> 32);
        return RecordDraw(mipStatistics: false, HeapSample, bindlessHeap: bindlessHeap, userData: userData, prepare: static guest =>
        {
            guest.WriteWords(HeapBlockAddress + 0x10, unchecked((uint)HeapTableAddress), (uint)(HeapTableAddress >> 32),
                HeapEntries * 32, DescriptorConstants.IdentityDestinationSelect);
            guest.WriteWords(HeapBlockAddress + 0x20, 0x30000, 0, 0x18000, 0x00038FAC);
            for (var entry = 0u; entry < HeapEntries; entry++)
            {
                guest.WriteWords(HeapTableAddress + entry * 32, 0x100 + entry, 71u << 20, 0,
                    (13u << 28) | Gen5ShaderTranslator.IdentityImageDstSelect, 1, 0, 0, 0);
            }
        });
    }

    // The list does not keep whether the host has the bindless heap: the start that replays it says so, as the compute
    // prewarm does. Planned without the heap, the program is not the one the draw asks for.
    [Fact]
    public void ARecordedHeapProgramReplaysWithTheHeapOfTheRunningHost()
    {
        var drawn = RecordHeapDraw(bindlessHeap: true);
        Assert.Equal(drawn, Replay(mipStatistics: false, bindlessHeap: true));
        using var list = GraphicsPrewarmList.Open(_directory);
        Assert.NotNull(list);
        var replayed = ShaderPrewarmCompiler.TryCompileGraphicsPrewarm(Assert.Single(list.Loaded()), new FakeShaderCompiler(request =>
        {
            Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
            return Encoding.UTF8.GetBytes(shader.Source);
        }), out var compiled, out _);
        Assert.False(replayed && Encoding.UTF8.GetString(((FakeCompiledShader)compiled!).Spirv) == drawn);
    }

    // A list written before the flag existed stays whole: the record's bytes, and so its identity, do not name the flag,
    // and a session does not record what is on the list again.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheHeapFlagDoesNotRecordAProgramAgain(bool bindlessHeap)
    {
        _ = RecordDraw(mipStatistics: false);
        _ = RecordDraw(mipStatistics: false, bindlessHeap: bindlessHeap);
        using var list = GraphicsPrewarmList.Open(_directory);
        Assert.NotNull(list);
        var record = GraphicsPrewarmList.Decode(Assert.Single(list.Loaded()));
        Assert.Null(record.Host.BindlessHeap);
        Assert.DoesNotContain($"\"{nameof(ShaderCorpusHostFlags.BindlessHeap)}\"", Encoding.UTF8.GetString(ShaderCorpus.SerializeBody(record)));
    }

    // The host's PixelSubgroupArithmetic answer is kept with the record, so the prewarm compiles the reduction (or
    // the plain scan) the draw asked for.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARecordedRowScanReplaysWithTheHostsSubgroupArithmetic(bool pixelSubgroupArithmetic)
    {
        var drawn = RecordDraw(mipStatistics: false, RowScan, pixelSubgroupArithmetic);
        // A pixel program's wave is its quad (Gen5MslCodegenOptions.QuadWaves).
        Assert.Equal(pixelSubgroupArithmetic ? 2 : 0, drawn.Split("quad_sum(").Length - 1);
        Assert.Equal(drawn, Replay(mipStatistics: false));
    }
}
