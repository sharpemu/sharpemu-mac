// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Pipelines;

// prewarm-variants <list directory> [hash ...]: the compute programs a shader prewarm list recorded, grouped by shader
// hash, and for each hash recorded under more than one specialization what every later one differs in from the first
// (ResourceSpecialization.DifferenceFrom), counted by the field that differs. Variants of one shader each cost a
// pipeline compile; this says which part of the specialization keeps making new ones. Open a copy of the directory:
// opening a list takes it for writing.
internal static class PrewarmVariantsCommand
{
    public static int Run(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine("Usage: SharpEmu.Tools.ShaderDump prewarm-variants <list directory> [hash ...]");
            return 2;
        }

        var stableOnly = args.Contains("--stable-only");
        // --da: each device-address handle of the named hashes' plans, and why it is or is not bounded and evaluable.
        var deviceAddresses = args.Contains("--da");
        var only = args[1..].Where(text => text is not ("--stable-only" or "--da" or "--da-reads" or "--branches" or "--disasm"))
            .Select(text => Convert.ToUInt64(text.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? text[2..] : text, 16))
            .ToHashSet();
        using var list = ShaderPrewarmList.Open(args[0]);
        if (list is null)
        {
            Console.Error.WriteLine($"No prewarm list in {args[0]}.");
            return 1;
        }

        var computes = list.LoadedComputes();
        foreach (var hash in only)
        {
            var linkedProperty = typeof(ComputePrewarmRecord).GetProperty("Linked",
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public);
            var linked = computes.Count(item => item.Record.Hash == hash && linkedProperty?.GetValue(item.Record) is not null);
            var records = computes.Where(item => item.Record.Hash == hash).Select(item => item.Record.Specialization).ToList();
            var first = computes.FirstOrDefault(item => item.Record.Hash == hash);
            if (first.Record is not null && first.Code.CodeSize != 0 &&
                SharpEmu.ShaderCompiler.Gen5ShaderTranslator.TryDecodeProgram(first.Code.CreateContext(), first.Code.Address, out var program, out _))
            {
                var limits = new SharpEmu.ShaderCompiler.Resources.StableImageDescriptorLimits(1_000_000, 1_000_000, 500_000, uint.MaxValue, 1_000_000) { FitsAlongsideBindlessHeap = true };
                var plan = SharpEmu.ShaderCompiler.Resources.ShaderResourcePlan.Extract(program, SharpEmu.ShaderCompiler.Resources.ShaderStage.Compute, hash,
                    first.Record.UserDataBase, first.Record.UserDataCount, waveSize: first.Record.Info.WaveSize, bindlessHeap: true,
                    stableImageLimits: limits);
                if (args.Contains("--disasm"))
                {
                    // Every decoded instruction: pc, opcode, destinations <- sources, and its control record.
                    foreach (var instruction in program.Instructions)
                    {
                        Console.WriteLine($"  0x{instruction.Pc:X4} {instruction.Opcode,-24} " +
                            $"{string.Join(",", instruction.Destinations)} <- {string.Join(",", instruction.Sources)}" +
                            (instruction.Control is { } control ? $"  {control}" : string.Empty) +
                            $"  [{string.Join(' ', instruction.Words.Select(static word => $"{word:X8}"))}]");
                    }
                }

                if (args.Contains("--branches"))
                {
                    // Each branch with its target (SOPP: pc + 4 + simm16 * 4), backward ones marked: the loops.
                    foreach (var instruction in program.Instructions.Where(instruction =>
                                 instruction.Opcode.StartsWith("SCbranch", StringComparison.Ordinal) || instruction.Opcode == "SBranch"))
                    {
                        var pc = instruction.Pc;
                        var simm = (short)(instruction.Words[0] & 0xFFFF);
                        var target = (long)pc + 4 + simm * 4L;
                        Console.WriteLine($"  0x{pc:X4} {instruction.Opcode,-16} -> 0x{target:X4}{(target <= (long)pc ? "  <loop>" : string.Empty)}");
                    }
                }

                var info = plan.Info;
                Console.WriteLine($"  plan: stable={plan.StableImageBindings} images={info.Images.Count} buffers={info.Buffers.Count} " +
                    $"samplers={info.Samplers.Count} indirect={plan.IndirectImages.Count} candidate_tables={plan.BufferCandidateTables.Count} " +
                    $"heap={info.UsesBindlessHeap} call_records={info.UsesCallRecords} call_marks={info.UsesCallMarks} " +
                    $"calls={program.Instructions.Count(instruction => instruction.Opcode is "SSwappcB64" or "SCallB64")} " +
                    $"mip_modes=[{string.Join(',', info.Images.Select(image => image.MipMode).Distinct())}] " +
                    $"mip_counts=[{string.Join(',', info.Images.Select(image => image.MipCount).Distinct())}] " +
                    $"classes=[{string.Join(',', info.Images.Select(image => image.ResourceClass).Distinct())}] " +
                    $"device_addresses={info.UsesDeviceAddresses}");
                if (deviceAddresses)
                {
                    static string Short(object? value) => value?.ToString() is { } text ? text.Length > 240 ? text[..240] + "..." : text : "null";
                    var find = typeof(ShaderPrewarmList).Assembly.GetType("SharpEmu.Libs.Gpu.Pipelines.ShaderProgramCache")?.GetMethod("FindRecordTableSources",
                        System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public);
                    var recordSources = find?.Invoke(null, [plan]) as System.Collections.IEnumerable;
                    Console.WriteLine("  record_table_sources=" + (recordSources is null ? "null" :
                        string.Join(' ', recordSources.Cast<object>().Select(source => source.ToString()))));
                    Console.WriteLine($"  da: writes={info.WritesDeviceAddresses} reads_bounded={plan.DeviceAddressReadsBounded} " +
                        $"reads_windowed={plan.DeviceAddressReadsWindowed} tables={plan.DeviceDescriptorTables.Count} " +
                        $"unplanned_descriptor_writes={plan.UnplannedDeviceDescriptorWrites} call_callees={plan.CallRecordCallees.Count}");
                    foreach (var table in plan.DeviceDescriptorTables)
                    {
                        Console.WriteLine($"  table direct={table.Direct} offsets={(table.Offsets is { } offsets ? string.Join(',', offsets.Select(offset => $"0x{offset:X}")) : "-")} " +
                            $"base=0x{table.BaseOffset:X} stride={table.Stride} initial={table.Initial} step={table.Step} limit={Short(table.Limit)} " +
                            $"inclusive={table.LimitInclusive} first_imm={table.FirstImmediate} record_table={Short(table.RecordTable)} record_stride={table.RecordStride}");
                        Console.WriteLine($"     table_low={Short(table.TableLow)} table_high={Short(table.TableHigh)}");
                        Console.WriteLine($"     words={string.Join(" | ", table.Words.Select(word => Short(word)))}");
                    }

                    foreach (var range in plan.DeviceAddressRanges.Where(range => range.Written || args.Contains("--da-reads")))
                    {
                        var opcodes = string.Join(',', range.MemoryIndices.Select(index => plan.Memory[index].Opcode).Distinct());
                        Console.WriteLine($"  h{range.Handle} written={range.Written} bounded={range.Bounded} plannable={range.Plannable} " +
                            $"reason={range.UnboundedReason} bytes=[{range.FirstByte},{range.EndByte}) ops={opcodes}");
                        Console.WriteLine($"     low={Short(range.BaseLow)}");
                        Console.WriteLine($"     high={Short(range.BaseHigh)}");
                    }
                }
            }

            Console.WriteLine($"0x{hash:X16} records={records.Count} linked={linked} stable={records.Count(specialization => specialization.StableImageBindings)} " +
                $"image_counts=[{string.Join(',', records.Select(specialization => specialization.Images.Count).Distinct())}]");
        }

        var byHash = computes.Where(item => !stableOnly || item.Record.Specialization.StableImageBindings)
            .GroupBy(item => item.Record.Hash).Where(group => only.Count == 0 || only.Contains(group.Key))
            .Select(group => (Hash: group.Key, Records: group.Select(item => item.Record).ToList()))
            .Where(group => group.Records.Count > 1)
            .OrderByDescending(group => group.Records.Count)
            .ToList();
        Console.WriteLine($"computes={computes.Count} hashes={computes.Select(item => item.Record.Hash).Distinct().Count()} " +
            $"with_variants={byHash.Count}");
        var fields = new Dictionary<string, int>(StringComparer.Ordinal);
        // What canonical forms would merge: the distinct specializations of each hash as recorded, with the indirect
        // search fixed (no mapping offset or iteration count), and with every table's candidates in a canonical order too.
        long distinct = 0, withoutSearch = 0, canonicalOrder = 0;
        foreach (var (hash, records) in byHash)
        {
            distinct += records.Select(record => record.Specialization).Distinct().Count();
            withoutSearch += records.Select(record => Canonical(record.Specialization, sortCandidates: false)).Distinct(StringComparer.Ordinal).Count();
            canonicalOrder += records.Select(record => Canonical(record.Specialization, sortCandidates: true)).Distinct(StringComparer.Ordinal).Count();
        }

        long uniformCompare = 0, uniformCompareCounts = 0;
        foreach (var (hash, records) in byHash)
        {
            uniformCompare += records.Select(record => TableCanonical(record.Specialization, countsOnly: false)).Distinct(StringComparer.Ordinal).Count();
            uniformCompareCounts += records.Select(record => TableCanonical(record.Specialization, countsOnly: true)).Distinct(StringComparer.Ordinal).Count();
        }

        Console.WriteLine($"specializations of hashes with variants: recorded={distinct} search_fixed={withoutSearch} " +
            $"search_fixed_and_candidates_sorted={canonicalOrder} plus_uniform_table_compare={uniformCompare} " +
            $"plus_table_counts_ignored={uniformCompareCounts}");
        foreach (var (hash, records) in byHash)
        {
            var first = records[0].Specialization;
            Console.WriteLine($"0x{hash:X16} variants={records.Count} images={first.Images.Count} buffers={first.Buffers.Count} " +
                $"base_buffers={first.BaseBufferCount} candidate_tables={first.BufferCandidateTables.Count} " +
                $"indirect_roots={first.Images.Where((image, index) => image.IndirectRoot == index).Count()} " +
                $"mips={string.Join(',', first.Images.Select(image => image.MipCount).Distinct())} stable={first.StableImageBindings}");
            foreach (var record in records.Skip(1))
            {
                var difference = record.Specialization.DifferenceFrom(first) ?? "equal specialization (other inputs differ)";
                var field = difference.Split(' ', 2)[0].Split('[')[0];
                fields[field] = fields.GetValueOrDefault(field) + 1;
                Console.WriteLine($"  {difference}");
            }
        }

        Console.WriteLine("by field: " + string.Join(' ', fields.OrderByDescending(pair => pair.Value).Select(pair => $"{pair.Key}={pair.Value}")));
        return 0;
    }

    // Per table (root and its candidates): compare emulation made uniform (any candidate emulating makes all), candidates
    // sorted; with countsOnly the candidates are reduced to their distinct kinds, as a table padded to a fixed size would.
    private static string TableCanonical(SharpEmu.ShaderCompiler.Resources.ResourceSpecialization specialization, bool countsOnly)
    {
        var none = SharpEmu.ShaderCompiler.Resources.DescriptorConstants.NoIndex;
        var images = specialization.Images.Select(image => image with { IndirectMappingOffset = 0, IndirectSearchIterations = 0 }).ToList();
        var tables = images.Select((image, index) => (image, index)).Where(item => item.image.IndirectRoot != none)
            .GroupBy(item => item.image.IndirectRoot).OrderBy(group => group.Key).ToList();
        var plain = images.Where(image => image.IndirectRoot == none).Select(image => image.ToString());
        var parts = new List<string>();
        foreach (var table in tables)
        {
            var emulated = table.Max(item => item.image.EmulatedCompareFunction);
            var kinds = table.Select(item => (item.image with { EmulatedCompareFunction = emulated, IndirectRoot = 0 }).ToString())
                .Order(StringComparer.Ordinal).ToList();
            parts.Add(table.Key + ":" + string.Join('|', countsOnly ? kinds.Distinct() : kinds));
        }

        return string.Join('|', specialization.Buffers) + "#" + string.Join('|', plain) + "#" + string.Join('#', parts) + "#" +
            string.Join(',', specialization.ImageDescriptorGroups) + "#" + string.Join('|', specialization.Samplers) + "#" +
            specialization.StableImageBindings;
    }

    // The specialization as text with the indirect search's offset and iteration count left out, and optionally each
    // table's candidates (the images past the plan's, by root) sorted.
    private static string Canonical(SharpEmu.ShaderCompiler.Resources.ResourceSpecialization specialization, bool sortCandidates)
    {
        var images = specialization.Images.Select(image => image with { IndirectMappingOffset = 0, IndirectSearchIterations = 0 }).ToList();
        var candidates = images.Select((image, index) => (image, index))
            .Where(item => item.image.IndirectRoot != SharpEmu.ShaderCompiler.Resources.DescriptorConstants.NoIndex &&
                item.image.IndirectRoot != item.index)
            .ToList();
        var plain = images.Where((image, index) => !candidates.Any(candidate => candidate.index == index)).Select(image => image.ToString());
        var rest = candidates.Select(item => item.image.ToString());
        if (sortCandidates)
        {
            rest = rest.Order(StringComparer.Ordinal);
        }

        return string.Join('|', specialization.Buffers) + "#" + string.Join('|', plain) + "#" + string.Join('|', rest) + "#" +
            string.Join(',', specialization.ImageDescriptorGroups) + "#" + string.Join(',', specialization.SamplerDescriptorGroups) + "#" +
            string.Join('|', specialization.Samplers) + "#" + string.Join('|', specialization.BufferCandidateTables) + "#" +
            specialization.StableImageBindings;
    }
}
