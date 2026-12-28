// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

/// <summary>
/// What a resolved stage allocates: the materialization of real programs' resource plans and the binding packet made from it,
/// in bytes and microseconds per stage. The programs come from a shader corpus (SHARPEMU_ALLOCATION_BENCH_CORPUS, a directory
/// SHARPEMU_SHADER_CORPUS_DIR wrote); a corpus holds no guest memory, so the descriptors are made up from the address: half of
/// all 32-byte blocks hold a T#, the others words that read as a V#. "moved": the share of blocks with new contents each round.
/// </summary>
public sealed class ResolveAllocationBenchTests(ITestOutputHelper output)
{
    private static readonly string? Corpus = Environment.GetEnvironmentVariable("SHARPEMU_ALLOCATION_BENCH_CORPUS");

    // A bound for "bytes per stage", 0 for a measurement alone.
    private static readonly int Bound =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_ALLOCATION_BENCH_BOUND"), out var bound) ? bound : 0;

    private sealed class MadeUpMemory
    {
        public uint Round;
        public uint MovedPercent;

        private static uint Mix(ulong value)
        {
            value = (value ^ (value >> 31)) * 0x9E3779B97F4A7C15UL;
            value = (value ^ (value >> 29)) * 0xBF58476D1CE4E5B9UL;
            return (uint)(value >> 32);
        }

        public bool Read(ulong address, out uint word)
        {
            var block = address >> 5;
            var kind = Mix(block);
            var round = kind % 100 < MovedPercent ? Round : 0;
            var place = (int)(address >> 2) & 7;
            if ((kind & 0x100) != 0)
            {
                word = place switch
                {
                    0 => 0x1000 + (Mix(block ^ ((ulong)round << 40)) & 0xFFFF),
                    1 => 56u << 20,
                    2 => 15u << 14,
                    3 => (9u << 28) | 0xFAC,
                    _ => 0,
                };
                return true;
            }

            word = Mix((block << 3 | (uint)place) ^ ((ulong)round << 40)) & 0xFFFF;
            return true;
        }
    }

    private enum Path { Fast, Uncached, Full }

    private sealed class Stage(ShaderCorpusRecord record, ShaderResourcePlan plan)
    {
        public readonly ShaderResourcePlan Plan = plan;
        public readonly Path Path = ResourceMaterializer.CanMaterializeFast(plan) ? Path.Fast
            : ResourceMaterializer.CanMaterializeUncached(plan) ? Path.Uncached : Path.Full;
        public readonly uint[] UserData = record.UserData;
        public ResourceSnapshot Snapshot = new();
        public ResourceSpecialization Specialization = new();
        public ResourceSpecialization? AppliedTo;
        public ShaderProgramInfo? Program;

        public bool Materialize(ResourceRuntimeInputs inputs)
        {
            inputs.UserData = UserData;
            inputs.ShaderBase = record.Code.Address;
            return Path switch
            {
                Path.Fast => ResourceMaterializer.MaterializeFast(Plan, inputs, ref Snapshot, ref Specialization, out _),
                Path.Uncached => ResourceMaterializer.MaterializeUnkept(Plan, inputs, ref Snapshot, ref Specialization, out _),
                _ => ResourceMaterializer.Materialize(Plan, inputs, ref Snapshot, ref Specialization, out _),
            };
        }

        // The program the specialization stands for, as a permutation keeps it.
        public void Apply()
        {
            if (Specialization.Equals(AppliedTo)) return;
            AppliedTo = Specialization;
            Program = new ShaderProgramInfo
            {
                Hash = Plan.Hash, Resources = ResourceMaterializer.ApplyTo(Plan, Specialization),
                Bindings = new BindingLayout { UserDataRegisters = [], ShaderBaseDword = BindingLayout.NoShaderBase, MemoryOffsetDword = 32 },
            };
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(30)]
    [InlineData(100)]
    public void AResolvedStageOfRealPrograms(int movedPercent)
    {
        if (Corpus is null) return;
        var guards = ResourceMaterializer.SpecializationGuards;
        // As the Metal host sets it.
        ResourceMaterializer.SpecializationGuards = false;
        try
        {
            Run(movedPercent);
        }
        finally
        {
            ResourceMaterializer.SpecializationGuards = guards;
        }
    }

    private void Run(int movedPercent)
    {
        var memory = new MadeUpMemory { MovedPercent = (uint)movedPercent };
        var inputs = new ResourceRuntimeInputs { ReadMemory = memory.Read, ReadCleanMemory = memory.Read, NullsOffClassLoopRecords = true };
        var stages = new List<Stage>();
        var refused = 0;
        foreach (var path in Directory.EnumerateFiles(Corpus!, "*" + ShaderCorpus.FileExtension).Order(StringComparer.Ordinal))
        {
            var record = ShaderCorpus.Load(path);
            if (record.Specialization is null || !ShaderProgramCache.TryPlan(record, out var plan, out _)) { refused++; continue; }
            var stage = new Stage(record, plan!);
            try
            {
                if (stage.Materialize(inputs)) { stage.Apply(); stages.Add(stage); continue; }
            }
            catch (Exception exception) when (exception is ResourcePlanException or InvalidOperationException or ArgumentException)
            {
            }

            refused++;
        }

        const int rounds = 40;
        var bytes = new long[3, 2];
        var ticks = new long[3, 2];
        var counts = new long[3];
        MetalBindingPacket? packet = null;
        for (var round = 0; round < rounds + 10; round++)
        {
            memory.Round = (uint)round + 1;
            foreach (var stage in stages)
            {
                var (before, started) = (GC.GetAllocatedBytesForCurrentThread(), Stopwatch.GetTimestamp());
                if (!stage.Materialize(inputs)) continue;
                var (materialized, resolved) = (GC.GetAllocatedBytesForCurrentThread(), Stopwatch.GetTimestamp());
                stage.Apply();
                var (packetBefore, packetStarted) = (GC.GetAllocatedBytesForCurrentThread(), Stopwatch.GetTimestamp());
                packet = MetalRenderHost.BuildBindingPacket(stage.Program!, stage.Program!.Resources!, stage.Program.Bindings!, stage.Snapshot, 0, packet) ?? packet;
                var (packed, ended) = (GC.GetAllocatedBytesForCurrentThread(), Stopwatch.GetTimestamp());
                if (round < 10) continue;
                var kind = (int)stage.Path;
                counts[kind]++;
                bytes[kind, 0] += materialized - before;
                bytes[kind, 1] += packed - packetBefore;
                ticks[kind, 0] += resolved - started;
                ticks[kind, 1] += ended - packetStarted;
            }
        }

        output.WriteLine($"{stages.Count} stages, {refused} left out, {movedPercent} % moved");
        for (var kind = 0; kind < 3; kind++)
        {
            if (counts[kind] == 0) continue;
            double Per(long value) => (double)value / counts[kind];
            double Micros(long value) => Per(value) * 1e6 / Stopwatch.Frequency;
            output.WriteLine($"{(Path)kind,-9} n={counts[kind] / rounds,5}  materialize {Per(bytes[kind, 0]),8:F0} B {Micros(ticks[kind, 0]),7:F2} us   " +
                $"packet {Per(bytes[kind, 1]),6:F0} B {Micros(ticks[kind, 1]),6:F2} us");
            if (Bound != 0) Assert.InRange(Per(bytes[kind, 0] + bytes[kind, 1]), 0, Bound);
        }

        output.WriteLine(ResourceMaterializer.TakeProgramReport());
    }
}
