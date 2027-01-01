// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Gpu.Vulkan;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using SharpEmu.ShaderCompiler.Vulkan;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// A recorded compute program translates through the translation cache: the next prewarm of the build takes its SPIR-V
// from disk instead of translating it again.
[Collection(TranslationDiskCacheCollection.Name)]
public sealed class ComputePrewarmTranslationCacheTests : IDisposable
{
    private const ulong CodeAddress = PipelineTestGuest.MemoryBase + 0x1_0000;
    private const ulong HeaderAddress = PipelineTestGuest.MemoryBase + 0x8000;
    private const ulong BufferAddress = PipelineTestGuest.MemoryBase + 0x4_0000;

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "SharpEmuTests", Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        TranslationDiskCache.UseGameFolder(null, null);
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }

    [Fact]
    public void ASecondPrewarmTakesTheRecordsTranslationFromTheCache()
    {
        var (record, code) = RecordedComputeProgram();
        TranslationDiskCache.UseGameFolder(Path.Combine(_directory, "translations"), "test-stamp");
        // The first prewarm's translation carries a marker no translation emits: a cache hit returns it.
        byte[] marker = [0, 0, 0, 0];
        var first = new FakeShaderCompiler(request => [.. Translate(request), .. marker]);
        Assert.True(Prewarm(record, code, first, out var stored, out var error), error);
        Assert.Single(first.Requests);

        Assert.True(Prewarm(record, code, new VulkanGuestGpuBackend(), out var loaded, out error), error);

        Assert.Equal(stored, loaded);
        Assert.Equal(marker, loaded[^marker.Length..]);
    }

    // A linked record compiles without the translation cache: its session looks the program up under the caller's key,
    // which carries the caller's device record count option the record does not keep, so a store under the record's key
    // would never be read. The prewarm translates once and stores nothing; the live lookup after it translates once and
    // stores the one entry, under its own key.
    [Fact]
    public void ALinkedPrewarmStoresNothingForTheLiveLookupToMiss()
    {
        TranslationDiskCache.UseGameFolder(null, null);
        using (var list = ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not open."))
        {
            CompileLinked(LinkedGuest(list));
        }

        ComputePrewarmRecord record;
        ShaderCodeCapture code;
        using (var reloaded = ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not reopen."))
        {
            (record, code) = Assert.Single(reloaded.LoadedComputes());
        }

        Assert.NotNull(record.Linked);
        Assert.False(record.DeviceRecordCounts);
        TranslationDiskCache.UseGameFolder(Path.Combine(_directory, "translations"), "test-stamp");
        var prewarm = new FakeShaderCompiler(Translate);
        Assert.True(Prewarm(record, code, prewarm, out _, out var error), error);
        Assert.Single(prewarm.Requests);
        Assert.Empty(CacheEntries());

        var live = LinkedGuest(null);
        CompileLinked(live);
        Assert.Single(live.Compiler.Requests);
        Assert.Single(CacheEntries());
    }

    [Fact]
    public void ASessionTakesThePreparedProgramOnce()
    {
        var (record, code) = RecordedComputeProgram();
        TranslationDiskCache.UseGameFolder(Path.Combine(_directory, "translations"), "test-stamp");
        using var list = ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not reopen.");
        Assert.True(ShaderProgramCache.TryCompilePrewarm(record, code, new FakeShaderCompiler(Translate), false, true, false,
            out _, out _, out var error, prepared: list.Prepared), error);
        Assert.Equal(1, list.Prepared.Count);
        Session(list);

        Assert.Equal(0, list.Prepared.Count);
        Assert.Equal(0, list.Prepared.RetainedBytes);
        Assert.Single(CacheEntries());
        Session(list);
        Assert.Single(CacheEntries());
    }

    // The later start of a build: with the translation on disk, a plan-only prewarm comes to the same key, translates and
    // reads nothing, and leaves the session a program to take.
    [Fact]
    public void APlanOnlyPrewarmComesToTheKeyOfTheStoredTranslation()
    {
        var (record, code) = RecordedComputeProgram();
        TranslationDiskCache.UseGameFolder(Path.Combine(_directory, "translations"), "test-stamp");
        var full = new PrewarmTranslation();
        Assert.True(ShaderProgramCache.TryCompilePrewarm(record, code, new FakeShaderCompiler(Translate), false, true, false,
            out _, out _, out var error, translation: full), error);
        Assert.True(TranslationCache.Holds(full.Key!));

        using var list = ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not reopen.");
        var untouched = new FakeShaderCompiler(Translate);
        var planned = new PrewarmTranslation { PlanOnly = true };
        Assert.True(ShaderProgramCache.TryCompilePrewarm(record, code, untouched, false, true, false,
            out var compiled, out _, out error, prepared: list.Prepared, translation: planned), error);

        Assert.Equal(full.Key, planned.Key);
        Assert.Null(compiled);
        Assert.Empty(untouched.Requests);
        Assert.Equal(1, list.Prepared.Count);
        Session(list);
        Assert.Equal(0, list.Prepared.Count);
        Assert.Single(CacheEntries());
    }

    // Without the entry (trimmed, or deleted) it is made, as by any prewarm.
    [Fact]
    public void APlanOnlyPrewarmTranslatesWhatTheFolderLost()
    {
        var (record, code) = RecordedComputeProgram();
        TranslationDiskCache.UseGameFolder(Path.Combine(_directory, "translations"), "test-stamp");
        var compiler = new FakeShaderCompiler(Translate);
        Assert.True(ShaderProgramCache.TryCompilePrewarm(record, code, compiler, false, true, false,
            out var compiled, out _, out var error, translation: new PrewarmTranslation { PlanOnly = true }), error);
        Assert.NotNull(compiled);
        Assert.Single(compiler.Requests);
        Assert.Single(CacheEntries());
    }

    // A program the session planned before it was prepared is known, so nobody prepares it for no use.
    [Fact]
    public void AProgramTheSessionPlannedItselfIsNotWorthPreparing()
    {
        var (record, _) = RecordedComputeProgram();
        TranslationDiskCache.UseGameFolder(Path.Combine(_directory, "translations"), "test-stamp");
        using var list = ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not reopen.");
        Assert.False(list.Prepared.WasMissed(record.Hash, record.CodeSize));
        Session(list);
        Assert.True(list.Prepared.WasMissed(record.Hash, record.CodeSize));
    }

    [Fact]
    public void ProgramsPastTheByteLimitAreNotKept()
    {
        var (record, code) = RecordedComputeProgram();
        TranslationDiskCache.UseGameFolder(Path.Combine(_directory, "translations"), "test-stamp");
        var prepared = new PreparedComputePrograms(retainedByteLimit: 1);

        Assert.True(ShaderProgramCache.TryCompilePrewarm(record, code, new FakeShaderCompiler(Translate), false, true, false,
            out _, out _, out var error, prepared: prepared), error);

        Assert.Equal(0, prepared.Count);
        Assert.Equal(0, prepared.RetainedBytes);
        Assert.True(prepared.Full);
    }

    [Fact]
    public void ASessionWithOtherThreadCountsLeavesThePreparedProgram()
    {
        var (record, code) = RecordedComputeProgram();
        TranslationDiskCache.UseGameFolder(Path.Combine(_directory, "translations"), "test-stamp");
        using var list = ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not reopen.");
        Assert.True(ShaderProgramCache.TryCompilePrewarm(record, code, new FakeShaderCompiler(Translate), false, true, false,
            out _, out _, out var error, prepared: list.Prepared), error);

        Session(list, threadsX: 32);

        Assert.Equal(1, list.Prepared.Count);
        Assert.Equal(2, CacheEntries().Length);
    }

    // The Metal prewarm (MetalShaderPrewarm.TryCompileCompute, as its workers call it) keeps the program and its plan for a
    // session whose host answers what MetalRenderHost answers, and the session's own request has the key the prewarm stored
    // the translation under: the first session takes the program and translates nothing, and one that plans for itself
    // finds the same entry.
    [Fact]
    public void ASessionOnMetalTakesTheProgramTheMetalPrewarmPrepared()
    {
        var limits = MetalStableImagePrewarmTests.MetalLimits;
        var (record, code) = RecordedComputeProgram(AnswerAsMetal);
        TranslationDiskCache.UseGameFolder(Path.Combine(_directory, "translations"), "test-stamp");
        using var list = ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not reopen.");
        Assert.True(SharpEmu.Gpu.Metal.V2.MetalShaderPrewarm.TryCompileCompute(record, code, new FakeShaderCompiler(Translate), limits,
            list.Prepared, out _, out var error), error);
        Assert.Equal(1, list.Prepared.Count);
        Assert.Single(CacheEntries());

        Session(list, answer: AnswerAsMetal);
        Assert.Equal(0, list.Prepared.Count);
        Assert.Single(CacheEntries());

        Session(list, answer: AnswerAsMetal);
        Assert.Single(CacheEntries());
    }

    // A counted loop that reads three textures reserves every slot its table may ever name, the rest null. A session that
    // plans the program itself does not count those and keeps the table; one that takes the prewarm's plan must decide the
    // same, or the program moves to the bindless heap, where a dispatch's first reads are null, and the list remembers it.
    [Fact]
    public void AProgramThePrewarmPreparedKeepsTheTableASessionGaveIt()
    {
        var host = AnswerAsMetal;
        using (var list = ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not open."))
        {
            var recorded = CountedLoopSession(list, host);
            Assert.False(recorded.Resources.Info.UsesBindlessHeap);
            // As many slots as the loop may reach, far more than the three it names.
            Assert.True(recorded.Resources.Info.Images.Count >= 64);
        }

        TranslationDiskCache.UseGameFolder(Path.Combine(_directory, "translations"), "test-stamp");
        using var reloaded = ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not reopen.");
        var (record, code) = Assert.Single(reloaded.LoadedComputes());
        Assert.False(record.PreferHeapRecords);
        Assert.True(SharpEmu.Gpu.Metal.V2.MetalShaderPrewarm.TryCompileCompute(record, code, new FakeShaderCompiler(static _ => [1, 2, 3, 4]),
            MetalStableImagePrewarmTests.MetalLimits, reloaded.Prepared, out _, out var error), error);
        Assert.Equal(1, reloaded.Prepared.Count);

        var request = CountedLoopSession(reloaded, host);
        Assert.Equal(0, reloaded.Prepared.Count);
        Assert.False(request.Resources.Info.UsesBindlessHeap);
        Assert.False(reloaded.PrefersHeapRecords(record.Hash, record.CodeSize, record.ContinuationAddressOffset));
    }

    private static void AnswerAsMetal(FakePipelineHost host)
    {
        var limits = MetalStableImagePrewarmTests.MetalLimits;
        host.ComputeImageDescriptorLimits = limits;
        host.GraphicsImageDescriptorLimits = limits;
        host.MaxComputeSharedMemoryBytes = SharpEmu.ShaderCompiler.Metal.Gen5MslTranslator.MaxComputeSharedMemoryBytes;
        host.SupportsBindlessHeap = SharpEmu.Gpu.Metal.V2.MetalRenderHost.BindlessHeapEnabled;
        host.ShaderSignedZeroInfNanPreserveFloat32Supported = SharpEmu.Gpu.Metal.V2.MetalRenderHost.PrewarmSignedZeroInfNanPreserve;
        host.RuntimeImageSwizzlesSupported = SharpEmu.Gpu.Metal.V2.MetalRenderHost.PrewarmRuntimeImageSwizzles;
        host.NonUniformSampledImageIndexingEnabled = SharpEmu.Gpu.Metal.V2.MetalRenderHost.PrewarmNonUniformSampledImageIndexing;
    }

    // for (i = 0; i < table[0x108]; i++) sum += sample(T# at table + 32 * i, S# at table + 0xE0)
    private static readonly uint[] CountedLoopProgram =
    [
        0x7E060280,                // v_mov_b32 v3, 0
        0x7E080280,                // v_mov_b32 v4, 0
        0x7E0C0280,                // v_mov_b32 v6, 0
        0xBE900380,                // s_mov_b32 s16, 0
        0xF4000440, 0xFA000108,    // s_load_dword s17, s[0:1], 0x108
        0xBF8CC07F,                // s_waitcnt lmcnt(0)
        0xBF041110,                // s_cmp_lt_i32 s16, s17
        0xBF84000B,                // s_cbranch_scc0 end
        0x8F6A8510,                // s_lshl_b32 vcc_lo, s16, 5
        0xF4080300, 0xFA0000E0,    // s_load_dwordx4 s[12:15], s[0:1], 0xE0
        0xF40C0100, 0xD4000000,    // s_load_dwordx8 s[4:11], s[0:1], vcc_lo
        0xBF8CC07F,                // s_waitcnt lmcnt(0)
        0xF09C2108, 0x00610703,    // image_sample_lz v7, v[3:4], s[4:11], s[12:15] dmask:0x1 dim:2d
        0x3E0C0E6A,                // v_mac_f32 v6, vcc_lo, v7
        0x81108110,                // s_add_i32 s16, s16, 1
        0xBF82FFF3,                // s_branch loop
        0xBF810000,                // s_endpgm
    ];

    // One launch that dispatches the loop over three textures. Returns what it asked its compiler for.
    private static ShaderCompileRequest CountedLoopSession(ShaderPrewarmList list, Action<FakePipelineHost> answer)
    {
        var guest = new PipelineTestGuest(static _ => [1, 2, 3, 4]);
        guest.Host.ShaderPrewarm = list;
        answer(guest.Host);
        guest.RegisterProgram(CodeAddress, HeaderAddress, CountedLoopProgram);
        for (var record = 0u; record < 3; record++)
        {
            guest.WriteWords(BufferAddress + record * 32, 0x2000 + record, 22u << 20, 0, 0xFACu | (9u << 28), 0, 0, 0, 0);
        }

        guest.WriteWords(BufferAddress + 0xE0, 0x880, 0x00FFF000, 0x0A503F44, 0);
        guest.WriteWords(BufferAddress + 0x108, 3);
        var cursor = 0u;
        guest.Programs.GetOrCompile(
            guest.Source(CodeAddress, ShaderStage.Compute, [unchecked((uint)BufferAddress), (uint)(BufferAddress >> 32)]),
            PipelineTestGuest.ComputeOptions(threadsX: 64), ref cursor, out _);
        return Assert.Single(guest.Compiler.Requests);
    }

    private static void Session(ShaderPrewarmList list, uint threadsX = 64, Action<FakePipelineHost>? answer = null)
    {
        var guest = new PipelineTestGuest(Translate);
        guest.Host.ShaderPrewarm = list;
        answer?.Invoke(guest.Host);
        guest.RegisterProgram(CodeAddress, HeaderAddress, PipelineTestGuest.FormatLoadProgram);
        var cursor = 0u;
        guest.Programs.GetOrCompile(
            guest.Source(CodeAddress, ShaderStage.Compute,
                PipelineTestGuest.BufferDescriptor(BufferAddress, 4, 64, BufferDescriptorWords.Format32UInt)),
            PipelineTestGuest.ComputeOptions(threadsX: threadsX), ref cursor, out _);
    }

    private const ulong LinkedCaller = PipelineTestGuest.MemoryBase + 0x1000;
    private const ulong LinkedTable = PipelineTestGuest.MemoryBase + 0x10000;
    private const ulong LinkedCallee = PipelineTestGuest.MemoryBase + 0x20000;

    // ShaderPrewarmLinkedReplayTests' linked caller: it loads the callee address from a table and calls it with s_swappc.
    private static PipelineTestGuest LinkedGuest(ShaderPrewarmList? list)
    {
        var guest = new PipelineTestGuest(Translate);
        guest.Host.ShaderPrewarm = list;
        guest.RegisterProgram(LinkedCaller, HeaderAddress, [0xF4280400, 125u << 25, 0xBF8C0000, 0xBE8E0310, 0xBE8F0311,
            0xBE900312, 0xBE910313, 0xBE8E210E, 0xBF810000]);
        guest.WriteWords(LinkedCallee, 0xBF800000, 0xBE80200E);
        guest.WriteWords(LinkedTable, unchecked((uint)LinkedCallee), (uint)(LinkedCallee >> 32), 0x3000, 0);
        return guest;
    }

    private static void CompileLinked(PipelineTestGuest guest)
    {
        var cursor = 0u;
        guest.Programs.GetOrCompile(guest.Source(LinkedCaller, ShaderStage.Compute, PipelineTestGuest.BufferDescriptor(LinkedTable, 16, 1, 0)),
            PipelineTestGuest.ComputeOptions(32), ref cursor, out _);
    }

    private static string[] CacheEntries() => TranslationDiskCache.Folder is { } folder && Directory.Exists(folder)
        ? Directory.GetFiles(folder, "*.spvc")
        : [];

    private static bool Prewarm(ComputePrewarmRecord record, ShaderCodeCapture code, SharpEmu.Libs.Gpu.IGuestGpuBackend compiler,
        out byte[] payload, out string error)
    {
        var compiled = ShaderProgramCache.TryCompilePrewarm(record, code, compiler, false, true, false, out var shader, out _, out error);
        payload = shader?.Payload ?? [];
        return compiled;
    }

    private static byte[] Translate(ShaderCompileRequest request)
    {
        Assert.True(Gen5SpirvTranslator.TryCompileProgram(request, out var shader, out var error), error);
        return shader.Spirv;
    }

    private (ComputePrewarmRecord Record, ShaderCodeCapture Code) RecordedComputeProgram(Action<FakePipelineHost>? answer = null)
    {
        using (var list = ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not open."))
        {
            var guest = new PipelineTestGuest(Translate);
            guest.Host.ShaderPrewarm = list;
            answer?.Invoke(guest.Host);
            guest.RegisterProgram(CodeAddress, HeaderAddress, PipelineTestGuest.FormatLoadProgram);
            var cursor = 0u;
            guest.Programs.GetOrCompile(
                guest.Source(CodeAddress, ShaderStage.Compute,
                    PipelineTestGuest.BufferDescriptor(BufferAddress, 4, 64, BufferDescriptorWords.Format32UInt)),
                PipelineTestGuest.ComputeOptions(threadsX: 64), ref cursor, out _);
        }

        using var reloaded = ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not reopen.");
        return Assert.Single(reloaded.LoadedComputes());
    }
}
