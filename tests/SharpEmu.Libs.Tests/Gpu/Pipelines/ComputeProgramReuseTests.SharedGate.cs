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

    // Every full resolution, one in 64 dispatches of a kept program, asks whether the program is one of a few short kernels.
    // That needs its length only: a program that let go of its instructions is not decoded again for it.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AFullResolutionOfAKnownProgramLeavesItsInstructionsLetGo(bool ahead)
    {
        using var fatal = new FatalScope();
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
