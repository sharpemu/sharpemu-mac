// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// One resolver and the GPU worker on one pipeline cache: what one of them waits for must not hold up the other.
public sealed partial class ComputeProgramReuseTests
{
    private const ulong ResolverTable = PipelineTestGuest.MemoryBase + 0x40000;
    private const ulong WorkerTable = PipelineTestGuest.MemoryBase + 0x50000;
    private const ulong PendingTable = PipelineTestGuest.MemoryBase + 0x60000;

    // The worker resolves for itself a dispatch the prefetch refused, for descriptors the GPU still has to write, and
    // waits for them. The resolver answers the dispatches behind it meanwhile, and each gets its own words.
    [Fact]
    public void TheResolverGoesOnWhileTheWorkerWaitsForAWordOfItsOwnDispatch()
    {
        using var fatal = new FatalScope();
        var guest = new PipelineTestGuest();
        guest.Host.ConsumesKernelPredictions = false;
        guest.Host.ComputeImageDescriptorLimits = ImageBindingTestProgram.Limits;
        guest.RegisterProgram(CodeAddress, HeaderAddress, IndirectLevelReaderTests.Code);
        foreach (var table in new[] { ResolverTable, WorkerTable, PendingTable })
        {
            ImageBindingTestProgram.WriteDescriptors(guest, table, ImageBindingTestProgram.Partitions[0]);
        }

        guest.WriteWords(PendingTable, 0x83);
        guest.WriteWords(ResolverTable + 0x1000, 0x47, 77u << 20, 3u | (3u << 14), 0xFACu | (9u << 28), 0, 0, 0, 0);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry) { ResolveShardCount = 1 };
        using var waiting = new ManualResetEventSlim();
        using var landed = new ManualResetEventSlim();
        using var kept = new Barrier(2);
        using var answered = new ManualResetEventSlim();
        Exception? failure = null;
        ComputeProgram? workers = null, resolvers = null;
        Thread worker = null!;
        guest.Host.WordRead = (address, word) =>
        {
            if (address == PendingTable && ReferenceEquals(Thread.CurrentThread, worker))
            {
                waiting.Set();
                landed.Wait();
            }

            return word;
        };
        worker = Start(() =>
        {
            var banks = TableBanks(WorkerTable);
            Assert.True(cache.GetComputeProgram(banks, 0x8001, 1, 1, 1).Available);
            kept.SignalAndWait();
            SetTable(banks, PendingTable);
            workers = cache.GetComputeProgram(banks, 0x8001, 1, 1, 1);
        });
        var resolver = Start(() =>
        {
            var banks = TableBanks(ResolverTable);
            Assert.NotNull(cache.ResolveComputeProgramAhead(banks, 0x8001, 1, 1, 1, indirect: false, out _));
            kept.SignalAndWait();
            waiting.Wait();
            SetTable(banks, ResolverTable + 0x1000);
            resolvers = cache.ResolveComputeProgramAhead(banks, 0x8001, 1, 1, 1, indirect: false, out _);
            answered.Set();
        });
        try
        {
            Assert.True(waiting.Wait(TimeSpan.FromSeconds(20)) || failure is not null, "The worker's dispatch read no word of its table.");
            Assert.True(answered.Wait(TimeSpan.FromSeconds(20)) || failure is not null, "The resolver waited for the worker.");
        }
        finally
        {
            waiting.Set();
            landed.Set();
            worker.Join();
            resolver.Join();
        }

        Assert.Null(failure);
        Assert.Contains(workers!.Input.Stage.Resources.Images, image => image[0] == 0x83u);
        Assert.Contains(resolvers!.Input.Stage.Resources.Images, image => image[0] == 0x47u);
        Assert.Equal(workers.Program, resolvers.Program);

        Thread Start(Action body)
        {
            var thread = new Thread(() =>
            {
                try
                {
                    body();
                }
                catch (Exception exception)
                {
                    failure ??= exception;
                    if (kept.CurrentPhaseNumber == 0) kept.RemoveParticipant();
                }
            }) { IsBackground = true };
            thread.Start();
            return thread;
        }
    }

    // SHARPEMU_RESOLVE_UNSHARED_COMPUTE=0 answers every dispatch under the shared lock, with the same programs; the report
    // names what each took it for.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void WithOneResolverKeptDispatchesTakeTheSharedLockOnlyWithTheSwitchOff(bool unshared)
    {
        using var fatal = new FatalScope();
        var saved = ShaderPipelineCache.UnsharedCompute;
        try
        {
            ShaderPipelineCache.UnsharedCompute = unshared;
            var (cache, _) = CreateCache();
            cache.ResolveShardCount = 1;
            var banks = Banks();
            ShaderPipelineCache.TakeShardReport();
            var words = new uint[] { 0, 0x1234, 0x1234, 0x5678 };
            foreach (var word in words)
            {
                banks.Shader.Compute.UserScalars.Set(0, word, UserScalarKind.Unknown);
                var program = cache.ResolveComputeProgramAhead(banks, 0x8001, 1, 1, 1, indirect: false, out var refusal);
                Assert.Equal(ComputePrefetchRefusal.None, refusal);
                Assert.Equal(word, program!.Input.Stage.Resources.UserData[0]);
            }

            var report = ShaderPipelineCache.TakeShardReport();
            Assert.Contains(unshared ? "shared_takes=1 " : "shared_takes=4 ", report);
            Assert.Contains(unshared ? "unshared_compute=(kept=1,rebound=2)" : "unshared_compute=(kept=0,rebound=0)", report);
        }
        finally
        {
            ShaderPipelineCache.UnsharedCompute = saved;
        }
    }

    // One in 64 dispatches of a kept program asks whether its address still holds it, off the shared lock.
    [Fact]
    public void TheIdentityRecheckOfAnUnchangedProgramTakesNoSharedLock()
    {
        using var fatal = new FatalScope();
        var (cache, _) = CreateCache();
        cache.ResolveShardCount = 2;
        var banks = Banks();
        ShaderPipelineCache.TakeShardReport();
        for (var use = 0u; use <= 130; use++)
        {
            Assert.Equal(use, Ahead(cache, banks, use).Input.Stage.Resources.UserData[0]);
        }

        var report = ShaderPipelineCache.TakeShardReport();
        Assert.Contains("shared_takes=1 ", report);
        Assert.Contains("unshared_compute=(kept=0,rebound=130)", report);
        Assert.Contains("recheck=0", report);
        Assert.EndsWith("unshared_recheck=2", report);
    }

    // Other code at the address of a kept program, with nothing registered: the recheck finds it, and the shared tier
    // resolves the program that is there now.
    [Fact]
    public void TheIdentityRecheckFindsOtherCodeAtTheAddress()
    {
        using var fatal = new FatalScope();
        var guest = new PipelineTestGuest();
        guest.RegisterProgram(CodeAddress, HeaderAddress, [0xBF800013u, 0xBF810000u]);
        var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry) { ResolveShardCount = 2 };
        var banks = Banks();
        var first = Ahead(cache, banks, 0);
        guest.WriteWords(CodeAddress, 0xBF800014u, 0xBF810000u);
        ShaderPipelineCache.TakeShardReport();
        for (var use = 1u; use < 64; use++)
        {
            Assert.Equal(first.Program, Ahead(cache, banks, use).Program);
        }

        Assert.NotEqual(first.Program, Ahead(cache, banks, 64).Program);
        Assert.Equal(2, guest.Host.Modules.Select(static module => module.Hash).Distinct().Count());
        var report = ShaderPipelineCache.TakeShardReport();
        Assert.Contains("shared_takes=1 ", report);
        Assert.Contains(",recheck=1", report);
        Assert.EndsWith("unshared_recheck=0", report);
    }

    // A store through a V# of a table the shader walks: the plan is not fast, as the ranges the walk reaches are added for
    // each draw, and still each dispatch is materialized off the shared lock, with what the shared tier makes of it.
    [Fact]
    public void AProgramThatWalksADescriptorTableIsReboundOffTheSharedLock()
    {
        using var fatal = new FatalScope();
        var saved = ShaderPipelineCache.UnsharedCompute;
        try
        {
            // Tables of 2, 0, 3 and again 2 buffers, the last with other addresses.
            uint[] counts = [2, 0, 3, 2];
            var expected = Resolve(unshared: false, out var shared);
            var actual = Resolve(unshared: true, out var unshared);
            Assert.Contains("shared_takes=4 ", shared);
            Assert.Contains("shared_takes=1 ", unshared);
            Assert.Contains("unshared_compute=(kept=0,rebound=3)", unshared);
            for (var index = 0; index < counts.Length; index++)
            {
                var (wanted, got) = (expected[index].Input.Stage.Resources, actual[index].Input.Stage.Resources);
                Assert.Equal((int)counts[index], got.DeviceAddressRanges.Count(static range => range.Written));
                Assert.Equal(wanted.DeviceAddressRanges, got.DeviceAddressRanges);
                Assert.Equal(wanted.FlattenedResourceTable, got.FlattenedResourceTable);
                Assert.Equal(wanted.UserData.ToArray(), got.UserData.ToArray());
                Assert.Equal(actual[0].Program, actual[index].Program);
            }

            List<ComputeProgram> Resolve(bool unshared, out string report)
            {
                ShaderPipelineCache.UnsharedCompute = unshared;
                var guest = new PipelineTestGuest();
                guest.RegisterProgram(CodeAddress, HeaderAddress, TableWalk);
                var cache = new ShaderPipelineCache(guest.Context, guest.Host, guest.Compiler, guest.Registry) { ResolveShardCount = 2 };
                var banks = Banks();
                var programs = new List<ComputeProgram>();
                ShaderPipelineCache.TakeShardReport();
                for (var index = 0; index < counts.Length; index++)
                {
                    var table = ResolverTable + ((ulong)index * 0x1000);
                    guest.WriteWords(table + 136, counts[index]);
                    for (var entry = 0u; entry < counts[index]; entry++)
                    {
                        guest.WriteWords(table + 16 + (entry * 16),
                            unchecked((uint)WorkerTable) + ((uint)index * 0x4000) + (entry * 0x1000), (uint)(WorkerTable >> 32) | (4u << 16), 64, 0);
                    }

                    SetTable(banks, table);
                    var program = cache.ResolveComputeProgramAhead(banks, 0x8001, 1, 1, 1, indirect: false, out _);
                    Assert.True(program!.Available);
                    programs.Add(program);
                }

                var plan = ShaderProgramCache.LastEntry!.Plan;
                Assert.NotEmpty(plan.DeviceDescriptorTables);
                Assert.False(SharpEmu.ShaderCompiler.Resources.ResourceMaterializer.CanMaterializeFast(plan));
                report = ShaderPipelineCache.TakeShardReport();
                return programs;
            }
        }
        finally
        {
            ShaderPipelineCache.UnsharedCompute = saved;
        }
    }

    // s3 = 0; s10 = the count at [s0:s1 + 136]; while (s3 < s10) { s[4:7] = [s0:s1 + (s3 << 4) + 16]; store v0 there; s3++; }
    private static readonly uint[] TableWalk =
    [
        0xBE830380,             // s_mov_b32 s3, 0
        0xF4000280, 0xFA000088, // s_load_dword s10, s[0:1], 136
        0xBF0A0A03,             // s_cmp_lt_u32 s3, s10
        0xBF840007,             // s_cbranch_scc0 to the end
        0x988C9003,             // s_lshl4_add_u32 s12, s3, 16
        0xF4080100, 0x18000000, // s_load_dwordx4 s[4:7], s[0:1], s12
        0xE0700000, 0x80010000, // buffer_store_dword v0, off, s[4:7], 0
        0x80038103,             // s_add_u32 s3, s3, 1
        0xBF82FFF5,             // s_branch to the load of the count
        0xBF810000,             // s_endpgm
    ];

    private static ComputeProgram Ahead(ShaderPipelineCache cache, RegisterBanks banks, uint word)
    {
        banks.Shader.Compute.UserScalars.Set(0, word, UserScalarKind.Unknown);
        var program = cache.ResolveComputeProgramAhead(banks, 0x8001, 1, 1, 1, indirect: false, out var refusal);
        Assert.Equal(ComputePrefetchRefusal.None, refusal);
        return program!;
    }

    // Every full resolution, one in 64 rebindings under the shared lock, asks whether the program is one of a few short kernels.
    // That needs its length only: a program that let go of its instructions is not decoded again for it.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AFullResolutionOfAKnownProgramLeavesItsInstructionsLetGo(bool ahead)
    {
        using var fatal = new FatalScope();
        var saved = ShaderPipelineCache.UnsharedCompute;
        ShaderPipelineCache.UnsharedCompute = false;
        using var restore = new Restore(() => ShaderPipelineCache.UnsharedCompute = saved);
        var (cache, _) = CreateCache();
        var banks = Banks();
        Dispatch(0);
        var program = ShaderProgramCache.LastEntry!.Program;
        program.DecodeAgainWith(static () => throw new InvalidOperationException("The program was decoded again."));
        program.InstructionStore.ReleaseIfUnused();
        program.InstructionStore.ReleaseIfUnused();
        Assert.False(program.InstructionStore.IsHeld);
        for (var use = 1u; use <= 130; use++)
        {
            Dispatch(use);
        }

        Assert.Same(program, ShaderProgramCache.LastEntry!.Program);
        Assert.False(program.InstructionStore.IsHeld);

        void Dispatch(uint value)
        {
            banks.Shader.Compute.UserScalars.Set(0, value, UserScalarKind.Unknown);
            var resolved = ahead
                ? cache.ResolveComputeProgramAhead(banks, 0x8001, 1, 1, 1, indirect: false, out _)
                : cache.GetComputeProgram(banks, 0x8001, 1, 1, 1);
            Assert.True(resolved!.Available);
        }
    }

    private sealed class Restore(Action action) : IDisposable
    {
        public void Dispose() => action();
    }

    private static RegisterBanks TableBanks(ulong table)
    {
        var banks = Banks();
        SetTable(banks, table);
        var user = banks.Shader.Compute.UserScalars;
        user.Set(2, unchecked((uint)ResolverTable), UserScalarKind.Unknown);
        user.Set(3, (uint)(ResolverTable >> 32), UserScalarKind.Unknown);
        return banks;
    }

    private static void SetTable(RegisterBanks banks, ulong table)
    {
        var user = banks.Shader.Compute.UserScalars;
        user.Set(0, unchecked((uint)table), UserScalarKind.Unknown);
        user.Set(1, (uint)(table >> 32), UserScalarKind.Unknown);
    }
}
