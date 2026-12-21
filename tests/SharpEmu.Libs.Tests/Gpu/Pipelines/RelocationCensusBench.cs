// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// Resolver bench (program-prefetch finding 1): over a shader corpus (SHARPEMU_RESOLVER_BENCH_CORPUS=<dir>, else skipped),
// how many graphics plans read buffer descriptors whose base word is a pure copy (ResourceMaterializer.DescribeRelocation),
// i.e. would qualify for patching a relocated base into the snapshot instead of evaluating the program again.
public sealed class RelocationCensusBench(ITestOutputHelper output)
{
    [Fact]
    public void CorpusRelocationCensus()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_RESOLVER_BENCH_CORPUS") is not { Length: > 0 } directory || !Directory.Exists(directory))
        {
            return;
        }

        int plans = 0, failed = 0, noProgram = 0, withMemoryBases = 0, allPure = 0, anyAddressRead = 0;
        long buffers = 0, fromMemory = 0, pure = 0, other = 0, reads = 0, address = 0, control = 0;
        foreach (var file in Directory.EnumerateFiles(directory, "*.corpus").Order())
        {
            var name = Path.GetFileName(file);
            if (!name.StartsWith("vertex-", StringComparison.Ordinal) && !name.StartsWith("pixel-", StringComparison.Ordinal))
            {
                continue;
            }

            ShaderResourcePlan? plan;
            try
            {
                if (!ShaderProgramCache.TryPlanCorpusRecord(ShaderCorpus.Load(file), out plan, out _) || plan is null)
                {
                    failed++;
                    continue;
                }
            }
            catch (Exception)
            {
                failed++;
                continue;
            }

            plans++;
            var census = ResourceMaterializer.DescribeRelocation(plan);
            if (!census.HasProgram)
            {
                noProgram++;
                continue;
            }

            buffers += census.Buffers;
            fromMemory += census.BaseFromMemory;
            pure += census.BasePureCopy;
            other += census.BaseFromOther;
            reads += census.Reads;
            address += census.ReadsUsedAsAddress;
            control += census.ReadsUsedAsControl;
            if (census.BaseFromMemory != 0)
            {
                withMemoryBases++;
                if (census.BasePureCopy == census.BaseFromMemory) allPure++;
            }

            if (census.ReadsUsedAsAddress != 0) anyAddressRead++;
        }

        var report = string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"relocation_census plans={plans} failed={failed} no_program={noProgram} with_memory_bases={withMemoryBases} all_bases_pure={allPure} " +
            $"any_read_used_as_address={anyAddressRead} buffers={buffers} base_from_memory={fromMemory} base_pure_copy={pure} base_other={other} " +
            $"reads={reads} reads_as_address={address} reads_as_control={control}");
        output.WriteLine(report);
        if (Environment.GetEnvironmentVariable("SHARPEMU_RESOLVER_BENCH_OUT") is { Length: > 0 } outFile)
        {
            File.WriteAllText(outFile, report + Environment.NewLine);
        }
    }
}
