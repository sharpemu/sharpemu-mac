// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// A host that reads a level of descriptors in one group is asked to by an indirect dispatch's rebind, through the cache
// that wraps the host's readers, and by nothing else.
[Collection(SchedulingStateCollection.Name)]
public sealed class IndirectLevelReaderTests
{
    private const ulong CodeAddress = PipelineTestGuest.MemoryBase + 0x1000;
    private const ulong HeaderAddress = PipelineTestGuest.MemoryBase + 0x8000;
    private const ulong FirstTable = PipelineTestGuest.MemoryBase + 0x40000;
    private const ulong SecondTable = PipelineTestGuest.MemoryBase + 0x50000;

    private sealed class LevelHost(ICpuMemory memory) : FakePipelineHost(memory), MaterializationProgram.ILevelReader, IShaderPipelineHost
    {
        public int RunCalls { get; private set; }

        public bool ReadsRuns { get; set; }

        public int Prepared { get; private set; }

        public bool Prepares { get; set; }

        bool IShaderPipelineHost.PreparesGuestWordReads => Prepares;

        void IShaderPipelineHost.PrepareGuestWordReads(ReadOnlySpan<ulong> addresses) => Prepared++;

        public bool TryRuns(MaterializationProgram.WordRun[] runs, ulong[] addresses, int[] targets, int[] offsets, ulong[] values, bool[] valid,
            out ulong left)
        {
            left = 0;
            if (!ReadsRuns)
            {
                return false;
            }

            RunCalls++;
            var levels = Levels;
            var read = TryLevel(runs, addresses, targets, offsets, values, valid);
            Levels = levels;
            return read;
        }

        public int Levels { get; private set; }

        public bool Declines { get; set; }

        public bool TryLevel(MaterializationProgram.WordRun[] runs, ulong[] addresses, int[] targets, int[] offsets, ulong[] values, bool[] valid)
        {
            Levels++;
            if (Declines)
            {
                return false;
            }

            foreach (var run in runs)
            {
                for (var word = run.Start; word < run.End; word++)
                {
                    valid[targets[word]] = TryReadGuestWord(addresses[run.Start] + (uint)offsets[word], out var value);
                    values[targets[word]] = value;
                }
            }

            return true;
        }

        public bool TryGuard(ulong address, Span<uint> words) => false;
    }

    // Two images, one from each user pointer, sampled with one sampler: two runs in the program's one level.
    internal static readonly uint[] Code =
    [
        0xF4080600, 0xFA000200, // s_load_dwordx4 s[24:27], s[0:1], 512
        0xF40C0400, 0xFA000000, // s_load_dwordx8 s[16:23], s[0:1], 0
        0xF09C0F08, 0x00C40400, // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27], 2D
        0xF40C0401, 0xFA000000, // s_load_dwordx8 s[16:23], s[2:3], 0
        0xF09C0F08, 0x00C40400,
        0xBF810000,
    ];

    private static (ShaderPipelineCache Cache, PipelineTestGuest Guest, LevelHost Host, RegisterBanks Banks) Setup(bool prepares = false)
    {
        var guest = new PipelineTestGuest();
        var host = new LevelHost(guest.Memory) { ResidentReads = true, Prepares = prepares, ComputeImageDescriptorLimits = ImageBindingTestProgram.Limits };
        guest.RegisterProgram(CodeAddress, HeaderAddress, Code);
        foreach (var table in new[] { FirstTable, SecondTable })
        {
            ImageBindingTestProgram.WriteDescriptors(guest, table, ImageBindingTestProgram.Partitions[0]);
        }

        var banks = new RegisterBanks(static message => new InvalidOperationException(message));
        var compute = banks.Shader.Compute;
        compute.Address = CodeAddress;
        compute.ThreadsX = compute.ThreadsY = compute.ThreadsZ = 1;
        compute.UserScalarCount = 8;
        SetTable(banks, 0, FirstTable);
        SetTable(banks, 2, SecondTable);
        return (new ShaderPipelineCache(guest.Context, host, guest.Compiler, guest.Registry), guest, host, banks);
    }

    private static void SetTable(RegisterBanks banks, uint register, ulong table)
    {
        var user = banks.Shader.Compute.UserScalars;
        user.Set(register, unchecked((uint)table), UserScalarKind.Unknown);
        user.Set(register + 1, (uint)(table >> 32), UserScalarKind.Unknown);
    }

    // Under the pipeline cache's shared lock (a host that predicts kernels) and without it.
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    public void AnIndirectRebindReadsItsLevelsInOneGroup(bool declines, bool underSharedLock)
    {
        using var fatal = new FatalScope();
        var (cache, guest, host, banks) = Setup();
        host.Declines = declines;
        host.ConsumesKernelPredictions = underSharedLock;
        ShaderPipelineCache.TakeShardReport();
        var first = cache.GetComputeProgram(banks, 0x8001, 1, 1, 1, indirect: true);
        Assert.True(first.Available);
        Assert.Equal(0, host.Levels);

        // Another table and new words in it: the same program with the words that are there now.
        guest.WriteWords(SecondTable + 0x1000, 0x83, 77u << 20, 3u | (3u << 14), 0xFACu | (9u << 28), 0, 0, 0, 0);
        SetTable(banks, 2, SecondTable + 0x1000);
        var rebound = cache.GetComputeProgram(banks, 0x8001, 1, 1, 1, indirect: true);
        Assert.Equal(1, host.Levels);
        Assert.Contains(underSharedLock ? "unshared_compute=(kept=0,rebound=0)" : "unshared_compute=(kept=0,rebound=1)",
            ShaderPipelineCache.TakeShardReport());
        Assert.Equal(first.Program, rebound.Program);
        Assert.Contains(rebound.Input.Stage.Resources.Images, image => image[0] == 0x83u);
        Assert.Contains(rebound.Input.Stage.Resources.Images, image => image[0] == 0x20u);
        Assert.DoesNotContain(first.Input.Stage.Resources.Images, image => image[0] == 0x83u);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OnlyAHostThatPreparesWordsIsGivenTheirAddresses(bool prepares)
    {
        using var fatal = new FatalScope();
        var (cache, _, host, banks) = Setup(prepares);
        Assert.True(cache.GetComputeProgram(banks, 0x8001, 1, 1, 1).Available);
        Assert.Equal(prepares, host.Prepared != 0);
    }

    // A direct dispatch's rebind hands the runs of its level on in one call, with or without a host that prepares words.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADirectRebindReadsItsRunsInOneCall(bool prepares)
    {
        using var fatal = new FatalScope();
        var (cache, guest, host, banks) = Setup(prepares);
        Assert.True(cache.GetComputeProgram(banks, 0x8001, 1, 1, 1).Available);
        var prepared = host.Prepared;
        host.ReadsRuns = true;
        guest.WriteWords(SecondTable + 0x1000, 0x83, 77u << 20, 3u | (3u << 14), 0xFACu | (9u << 28), 0, 0, 0, 0);
        SetTable(banks, 2, SecondTable + 0x1000);
        var rebound = cache.GetComputeProgram(banks, 0x8001, 1, 1, 1);
        Assert.Contains(rebound.Input.Stage.Resources.Images, image => image[0] == 0x83u);
        Assert.Contains(rebound.Input.Stage.Resources.Images, image => image[0] == 0x20u);
        Assert.Equal((1, 0, prepared), (host.RunCalls, host.Levels, host.Prepared));
    }

    [Fact]
    public void ADirectRebindReadsItsLevelsAsBefore()
    {
        using var fatal = new FatalScope();
        var (cache, guest, host, banks) = Setup();
        Assert.True(cache.GetComputeProgram(banks, 0x8001, 1, 1, 1).Available);
        guest.WriteWords(SecondTable, 0x83);
        SetTable(banks, 0, FirstTable);
        banks.Shader.Compute.UserScalars.Set(5, 1, UserScalarKind.Unknown);
        var rebound = cache.GetComputeProgram(banks, 0x8001, 1, 1, 1);
        Assert.Contains(rebound.Input.Stage.Resources.Images, image => image[0] == 0x83u);
        Assert.Equal(0, host.Levels);
    }
}
