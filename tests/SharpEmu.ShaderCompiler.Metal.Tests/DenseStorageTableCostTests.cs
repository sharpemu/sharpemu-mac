// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.ShaderCompiler.Ir;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>A compute program's storage image table keeps every entry, up to 4096, and is materialized on each cache miss.</summary>
public sealed class DenseStorageTableCostTests(ITestOutputHelper output)
{
    // MetalDenseStorageTableTests' program; the low byte of s_bfe_u32's upper half is the key's width in bits.
    private static uint[] DenseTable(int keyBits) =>
    [
        0x34040082, 0x7E180502, 0xF4200302, 0x18000000, 0x4A080081, 0x360A009F, 0x7E0C0280, 0x9390FF0C,
        (uint)keyBits << 16 | 0x10, 0x8F6A8510, 0x811BFF6A, 0x00000830, 0xBE970380, 0xF40C0700, 0x36000000, 0xF0201108,
        0x00070405, 0x81178117, 0xBF048217, 0xBF85FFF9, 0xBF810000,
    ];

    // A table four times as long may take about four times as long, not sixteen: choosing the table's image class compared
    // every candidate with every other one (4096 entries: 33 to 42 ms).
    [Fact]
    public void TheCostOfADenseStorageTableIsLinearInItsEntries()
    {
        // Another program's load can slow the two measurements unevenly. The old cost was sixteen times in every round.
        var report = string.Empty;
        for (var round = 0; round < 6; round++)
        {
            var small = MaterializeMilliseconds(10);
            var large = MaterializeMilliseconds(12);
            report = $"1024 entries: {small:F2} ms, 4096 entries: {large:F2} ms";
            output.WriteLine(report);
            if (large < 8 * small)
            {
                return;
            }
        }

        Assert.Fail(report);
    }

    private static double MaterializeMilliseconds(int keyBits)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(new Gen5ComputeFixture("dense-table-cost", DenseTable(keyBits), 0, 0));
        var plan = ShaderResourcePlan.Extract(program, ShaderStage.Compute, 0x4445_4E53_0000_0000u + (uint)keyBits, 0, 8,
            bindlessNullDescriptors: true, bindlessHeap: true, scalarDataOnDevice: false, runtimeImageSwizzles: true,
            stableImageLimits: new(1_000_000, 1_000_000, 996, uint.MaxValue, 1_000_000)
            {
                FitsAlongsideBindlessHeap = true, DynamicStorageImageIndexing = true, NonUniformStorageImageIndexing = true,
            });
        const ulong Table = 0x1000 + 0x830;
        bool Read(ulong address, out uint word)
        {
            word = 0;
            if (address < Table || address >= Table + ((ulong)32 << keyBits)) return false;
            var entry = (uint)(address - Table) / 32;
            word = ((address - Table) % 32 / 4) switch { 0 => 0x2000u + entry, 1 => 20u << 20, 3 => 0xFACu | (9u << 28), _ => 0 };
            return true;
        }

        var best = double.MaxValue;
        for (var run = 0; run < 8; run++)
        {
            var snapshot = new ResourceSnapshot();
            var specialization = new ResourceSpecialization();
            var start = Stopwatch.GetTimestamp();
            Assert.True(ResourceMaterializer.Materialize(plan,
                new ResourceRuntimeInputs { UserData = [0x1000, 0, 0, 0, 0x8000, 0, 0x4000, 0x00038FAC], ReadMemory = Read, ReadCleanMemory = Read },
                ref snapshot, ref specialization, out var failure), $"materialize: {failure}");
            best = Math.Min(best, Stopwatch.GetElapsedTime(start).TotalMilliseconds);
            Assert.Equal(1 << keyBits, specialization.Images.Count);
        }

        return best;
    }
}
