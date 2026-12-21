// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

// A rebuild (ResourceMaterializer.RevalidateOrRebuildFast) is counted by what changed: base_only when only buffer
// descriptors' base addresses moved (program-prefetch finding 1's kill test), other otherwise. The bench beside it times a
// rebuild against a proved revalidation and an evaluation alone (SHARPEMU_RESOLVER_BENCH=1 for the timed arm).
[Collection(nameof(ReadProofModeCollection))]
public sealed class RebuildClassTests(ITestOutputHelper output)
{
    private const ulong Table = 0x1000;
    private const int Descriptors = 4;

    // s[0:1] points at a table of four V#s the program loads into s[4:19] and reads through.
    private static ShaderResourcePlan TablePlan()
    {
        var plan = ShaderResourcePlan.Extract(Program(ScalarLoad(0, 0, 4, 8), ScalarLoad(8, 0, 12, 8, 0x20), BufferLoad(16, 4), BufferLoad(24, 8),
            BufferLoad(32, 12), BufferLoad(40, 16), EndProgram(48)), ShaderStage.Compute, Hash, 0, 4);
        Assert.True(ResourceMaterializer.CanMaterializeFast(plan));
        return plan;
    }

    private sealed class Comparer(TestWordMemory memory)
    {
        public bool Compare(ReadOnlySpan<ulong> addresses, ReadOnlySpan<int> lengths, ReadOnlySpan<byte> recorded)
        {
            var offset = 0;
            for (var index = 0; index < addresses.Length; index++)
            {
                for (var word = 0; word < lengths[index] / sizeof(uint); word++)
                {
                    var address = addresses[index] + (ulong)(word * sizeof(uint));
                    if (memory.At(address) != System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(recorded[(offset + word * sizeof(uint))..]))
                    {
                        return false;
                    }
                }

                offset += lengths[index];
            }

            return true;
        }
    }

    private static (ShaderResourcePlan Plan, TestWordMemory Memory, ResourceSnapshot Snapshot) Setup()
    {
        var plan = TablePlan();
        var memory = new TestWordMemory { Base = Table, Words = new uint[Descriptors * 4] };
        for (var index = 0; index < Descriptors; index++)
        {
            uint[] descriptor = [0x8000u + (uint)index * 0x1000, 0x10 << 16, 64, 0x24FAC];
            descriptor.CopyTo(memory.Words, index * 4);
        }

        var inputs = new ResourceRuntimeInputs { ReadMemory = memory.Read, CompareGuestWords = new Comparer(memory).Compare };
        inputs.UserData = new uint[] { (uint)Table, 0, 0, 0 };
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.MaterializeFast(plan, inputs, ref snapshot, ref specialization, out _));
        return (plan, memory, snapshot);
    }

    private static long Counter(string report, string name) => long.Parse(Regex.Match(report, $@"[(,]{name}=(\d+)").Groups[1].Value);

    [Fact]
    public void ARebuildIsCountedBaseOnlyWhenOnlyBufferBasesMoved()
    {
        var (_, memory, snapshot) = Setup();
        _ = ResourceMaterializer.TakeReadProofReport();

        // A relocated base: word 0, and word 1's low 16 bits.
        memory.Words[0] += 0x100;
        memory.Words[5] += 1;
        Assert.Equal(ResourceMaterializer.FastRevalidation.Rebuilt, ResourceMaterializer.RevalidateOrRebuildFast(snapshot, out var rebuilt));
        var report = ResourceMaterializer.TakeReadProofReport();
        Assert.Equal(1, Counter(report, "base_only"));
        Assert.Equal(0, Counter(report, "other"));

        // The record count (word 2) is not a base.
        memory.Words[2] = 128;
        Assert.Equal(ResourceMaterializer.FastRevalidation.Rebuilt, ResourceMaterializer.RevalidateOrRebuildFast(rebuilt!, out _));
        report = ResourceMaterializer.TakeReadProofReport();
        Assert.Equal(0, Counter(report, "base_only"));
        Assert.Equal(1, Counter(report, "other"));
    }

    [Fact]
    public void OnlyBufferBasesDifferComparesEveryOtherWord()
    {
        ResourceSnapshot With(uint[][] buffers) => new() { Buffers = buffers, Images = [], Samplers = [] };
        var before = With([[1, 0x0010_0002, 3, 4]]);
        Assert.True(ResourceMaterializer.OnlyBuffersBasesDiffer(before, With([[9, 0x0010_FFFF, 3, 4]])));
        Assert.False(ResourceMaterializer.OnlyBuffersBasesDiffer(before, With([[1, 0x0011_0002, 3, 4]])));
        Assert.False(ResourceMaterializer.OnlyBuffersBasesDiffer(before, With([[1, 0x0010_0002, 3, 5]])));
        Assert.False(ResourceMaterializer.OnlyBuffersBasesDiffer(before, With([[1, 0x0010_0002, 3, 4], [1, 2, 3, 4]])));
    }

    // Timed arm: per call, a proved revalidation, an evaluation that finds the words changed, and a rebuild.
    [Fact]
    public void MeasureRebuildCostWhenRequested()
    {
        var timed = Environment.GetEnvironmentVariable("SHARPEMU_RESOLVER_BENCH") == "1";
        var rounds = timed ? 200_000 : 200;
        var (_, memory, snapshot) = Setup();

        // Warm.
        for (var round = 0; round < 1000; round++)
        {
            memory.Words[(round % Descriptors) * 4] += 0x100;
            Assert.Equal(ResourceMaterializer.FastRevalidation.Rebuilt, ResourceMaterializer.RevalidateOrRebuildFast(snapshot, out var warm));
            snapshot = warm!;
        }

        var watch = Stopwatch.StartNew();
        for (var round = 0; round < rounds; round++)
        {
            ResourceMaterializer.RevalidateOrRebuildFast(snapshot, out _);
        }

        var proved = watch.Elapsed.TotalMicroseconds / rounds;

        memory.Words[0] += 0x100;
        watch.Restart();
        for (var round = 0; round < rounds; round++)
        {
            ResourceMaterializer.RevalidateFast(snapshot);
        }

        var evaluated = watch.Elapsed.TotalMicroseconds / rounds;

        var allocated = GC.GetAllocatedBytesForCurrentThread();
        watch.Restart();
        for (var round = 0; round < rounds; round++)
        {
            memory.Words[(round % Descriptors) * 4] += 0x100;
            ResourceMaterializer.RevalidateOrRebuildFast(snapshot, out var next);
            snapshot = next ?? snapshot;
        }

        var rebuiltUs = watch.Elapsed.TotalMicroseconds / rounds;
        var bytes = (GC.GetAllocatedBytesForCurrentThread() - allocated) / rounds;
        var report = ResourceMaterializer.TakeReadProofReport();
        var line = string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"rebuild_bench rounds={rounds} proved_us={proved:F3} evaluate_changed_us={evaluated:F3} rebuild_us={rebuiltUs:F3} rebuild_bytes={bytes} " +
            $"base_only={Counter(report, "base_only")} other={Counter(report, "other")}");
        output.WriteLine(line);
        if (timed && Environment.GetEnvironmentVariable("SHARPEMU_RESOLVER_BENCH_OUT") is { Length: > 0 } file)
        {
            File.AppendAllText(file, line + Environment.NewLine);
        }
    }
}
