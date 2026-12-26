// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Globalization;
using System.Text;
using SharpEmu.Gpu.Metal;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.ShaderCache;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;

// mode=computematch: every recorded compute program predicted again from its AGC header alone, as the static precompile
// does it (StaticShaderPlanner.TryBuild), and compared with what the title's dispatches asked for: the specialization by
// field, the stage inputs, and the translated MSL. Records come from a copy of a title's prewarm list (dir=), or from a
// shader corpus (corpus=). slow=<file> names the hashes (first word of each line) reported apart; csv=<file> writes one
// row a program, seconds=<n> stops after that long, translate=always compares the
// MSL of programs with equal keys too, shard=<index>/<count> takes every count-th program.
internal static class ComputeMatch
{
    // recorded=lengths: translates every recorded variant and gives its MSL's length (what a COMPILE-SLOW line of a session's
    // log names) and its equal samplers, instead of comparing predictions.
    private static bool RecordedLengths;

    private sealed record Recorded(ComputePrewarmRecord Record, ShaderCodeCapture Code)
    {
        // Its place in the list, in the order the sessions recorded.
        public int Order { get; init; }
    }

    private sealed class Row
    {
        public ulong Hash;
        public uint CodeSize;
        public bool Slow;
        public bool Linked;
        public int Records;
        public int Specializations;
        public int Predictions;
        public string Outcome = "";
        public long Characters;
        // Every field that differs between the prediction and the recorded variant nearest to it.
        public HashSet<string> Fields = [];
        public string Example = "";
        // The distinct recorded variants: place in the list, how the image tables were planned, images.
        public string Variants = "";
        // images=<file>: a line for every image of the recorded variants, as the program and as the dispatch have it.
        public List<string> Images = [];
    }

    public static int Run(string dir, Func<string, string, string> arg)
    {
        MetalGpuBackend.Register();
        var compiler = GuestGpu.Current;
        MetalRenderHost.ApplyTranslationSwitches();
        var limits = MetalStableImageLimits.Of(MetalNative.MTLCreateSystemDefaultDevice());
        // samplers=grouped: programs keyed by their equal samplers, as before IndependentComputeSamplers.
        if (arg("samplers", "") == "grouped")
        {
            limits = limits with { IndependentComputeSamplers = false };
        }

        var threads = int.Parse(arg("threads", "6"), CultureInfo.InvariantCulture);
        var slow = arg("slow", "") is { Length: > 0 } slowFile
            ? File.ReadLines(slowFile).Select(static line => line.Split(' ')[0]).Where(static text => text.Length != 0)
                .Select(static text => ulong.Parse(text, NumberStyles.HexNumber, CultureInfo.InvariantCulture)).ToHashSet()
            : [];
        var slowOnly = arg("only", "") == "slow";
        var recorded = (arg("corpus", "") is { Length: > 0 } corpus ? FromCorpus(corpus) : FromList(dir))
            .Where(item => !slowOnly || slow.Contains(item.Record.Hash))
            .GroupBy(static item => (item.Record.Hash, item.Record.CodeSize)).OrderBy(static group => group.Key).ToList();
        // shard=<index>/<count>: every count-th program, so a long comparison runs in parts, and one part is an even sample.
        if (arg("shard", "") is { Length: > 0 } shard)
        {
            var parts = shard.Split('/').Select(static text => int.Parse(text, CultureInfo.InvariantCulture)).ToArray();
            recorded = recorded.Where((_, index) => index % parts[1] == parts[0]).ToList();
        }

        List<ShaderCorpusRecord> graphics = [];
        if (GraphicsPrewarmList.Open(dir) is { } graphicsList)
        {
            using (graphicsList)
            {
                graphics = graphicsList.Loaded().Select(static item => GraphicsPrewarmList.Decode(item)).ToList();
            }
        }

        using var planner = StaticShaderPlanner.Open(arg("inventory", dir), graphics, null, limits,
            // host=recorded: planned under a recorded graphics program's host answers, as before computeHost.
            arg("host", "") == "recorded" ? null : MetalShaderPrewarm.ComputeHost(limits)) ?? throw new InvalidOperationException("no inventory");
        var units = planner.Computes().ToLookup(static unit => (unit.CodeHash, unit.CodeSize));
        Console.WriteLine($"recorded programs={recorded.Count} records={recorded.Sum(static group => group.Count())} " +
            $"slow_named={slow.Count} slow_recorded={recorded.Count(group => slow.Contains(group.Key.Hash))} " +
            $"inventory_computes={units.Sum(static group => group.Count())}");

        var rows = new ConcurrentBag<Row>();
        var next = -1;
        var translateAlways = arg("translate", "") == "always";
        // seconds=<n>: no program is begun after that long, nor once the file stopfile=<path> exists (a measurement began that
        // this one would disturb), and the report says how many were left out.
        var stopFile = arg("stopfile", "");
        RecordedLengths = arg("recorded", "") == "lengths";
        var seconds = double.Parse(arg("seconds", "1e9"), CultureInfo.InvariantCulture);
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var workers = Enumerable.Range(0, threads).Select(_ => new Thread(() =>
        {
            int index;
            while (clock.Elapsed.TotalSeconds < seconds && !(stopFile.Length != 0 && File.Exists(stopFile)) && (index = Interlocked.Increment(ref next)) < recorded.Count)
            {
                var begun = clock.Elapsed.TotalSeconds;
                var group = recorded[index];
                var row = new Row
                {
                    Hash = group.Key.Hash,
                    CodeSize = group.Key.CodeSize,
                    Slow = slow.Contains(group.Key.Hash),
                    Records = group.Count(),
                    Linked = group.Any(static item => IsLinked(item.Record)),
                };
                try
                {
                    Compare(row, group.ToList(), units[group.Key].ToList(), planner, compiler, limits, translateAlways);
                }
                catch (Exception exception)
                {
                    row.Outcome = $"error {exception.GetType().Name}";
                    row.Example = exception.Message;
                }

                rows.Add(row);
                if (clock.Elapsed.TotalSeconds - begun > 20 || rows.Count % 100 == 0)
                {
                    Console.WriteLine($"{clock.Elapsed.TotalSeconds:F0} s: {rows.Count}/{recorded.Count} 0x{row.Hash:X16} took {clock.Elapsed.TotalSeconds - begun:F1} s, {row.Outcome}");
                }
            }
        }, 64 << 20)).ToList();
        workers.ForEach(static thread => thread.Start());
        workers.ForEach(static thread => thread.Join());

        Console.WriteLine($"compared={rows.Count} left_out={recorded.Count - rows.Count} s={clock.Elapsed.TotalSeconds:F1}");
        Report("slow", rows.Where(static row => row.Slow).ToList());
        Report("all", rows.ToList());
        if (arg("csv", "") is { Length: > 0 } csv)
        {
            var text = new StringBuilder("hash\tsize\tslow\tlinked\trecords\tvariants\tpredictions\toutcome\tchars\tfields\trecorded\texample\n");
            foreach (var row in rows.OrderByDescending(static row => row.Characters))
            {
                text.Append(CultureInfo.InvariantCulture, $"{row.Hash:X16}\t{row.CodeSize}\t{(row.Slow ? 1 : 0)}\t{(row.Linked ? 1 : 0)}\t{row.Records}\t")
                    .Append(CultureInfo.InvariantCulture, $"{row.Specializations}\t{row.Predictions}\t{row.Outcome}\t{row.Characters}\t")
                    .Append(string.Join(' ', row.Fields.Order(StringComparer.Ordinal))).Append('\t').Append(row.Variants).Append('\t').Append(row.Example.ReplaceLineEndings(" ")).Append('\n');
            }

            File.WriteAllText(csv, text.ToString());
        }

        if (arg("images", "") is { Length: > 0 } images)
        {
            File.WriteAllLines(images, rows.OrderBy(static row => row.Hash).SelectMany(static row => row.Images)
                .Prepend("hash\tslow\tvariant\tindex\tclass\tdim\tuse\tpc\tnumeric\tactual_dim\tcube\tconversion\tswizzle\tmips\tcompare\tpredicted\tvotes"));
        }

        return 0;
    }

    private static List<Recorded> FromList(string dir)
    {
        using var list = ShaderPrewarmList.Open(dir) ?? throw new InvalidOperationException("no compute list");
        // LoadedComputes orders by the time a record's compile has to start; the list's own order is the order of recording.
        var recorded = (List<ComputePrewarmRecord>)typeof(ShaderPrewarmList)
            .GetField("_loadedComputes", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.GetValue(list)!;
        var order = new Dictionary<ComputePrewarmRecord, int>(ReferenceEqualityComparer.Instance);
        for (var index = 0; index < recorded.Count; index++)
        {
            order.TryAdd(recorded[index], index);
        }

        Console.WriteLine($"list_records={recorded.Count}");
        return list.LoadedComputes().OrderBy(item => order[item.Record])
            .Select(item => new Recorded(item.Record, item.Code) { Order = order[item.Record] }).ToList();
    }

    private static List<Recorded> FromCorpus(string directory)
    {
        var records = new List<Recorded>();
        foreach (var file in Directory.EnumerateFiles(directory, "compute-*" + ShaderCorpus.FileExtension).Order(StringComparer.Ordinal))
        {
            var record = ShaderCorpus.Load(file);
            if (record.Specialization is null || record.Options?.ComputeInfo is not { } info)
            {
                continue;
            }

            records.Add(new Recorded(new ComputePrewarmRecord
            {
                Hash = record.Hash,
                CodeSize = record.Code.CodeSize,
                Address = record.Code.Address,
                UserDataBase = record.UserDataBase,
                UserDataCount = (uint)record.UserData.Length,
                PushDataCursor = record.PushDataCursor,
                Info = info,
                SystemRegisters = record.Options.ComputeSystemRegisters,
                Specialization = record.Specialization,
                DeviceRecordCounts = record.Options.DeviceRecordCounts,
            }, record.Code));
        }

        return records;
    }

    private static bool IsLinked(ComputePrewarmRecord record) =>
        typeof(ComputePrewarmRecord).GetProperty("Linked", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
            .GetValue(record) is not null;

    // Two programs of one code under the same stage inputs, plan options and canonical specialization translate to the same
    // MSL, so only what differs in one of them is translated.
    private static void Compare(Row row, List<Recorded> records, List<StaticShaderJob> units, StaticShaderPlanner planner,
        IGuestGpuBackend compiler, StableImageDescriptorLimits limits, bool translateAlways)
    {
        var plans = new Dictionary<(uint, uint, bool, bool), ShaderResourcePlan?>();
        var variants = new List<(Recorded Item, ResourceSpecialization Canonical, string? Source)>();
        foreach (var item in records)
        {
            var canonical = Canonical(item, limits, plans);
            if (!variants.Any(known => Fields(known.Item.Record, known.Canonical, item.Record, canonical, out _).Count == 0))
            {
                variants.Add((item, canonical, null));
            }
        }

        row.Specializations = variants.Count;
        row.Variants = string.Join(' ', variants.Select(variant =>
            $"{variant.Item.Order}:{(variant.Item.Record.PreferHeapRecords ? "heap" : "table")}:{variant.Canonical.Images.Count}" +
            (RecordedLengths ? $":{Translate(variant.Item, compiler, limits, out _)?.Length ?? 0}:{string.Join('.', variant.Canonical.SamplerDescriptorGroups)}" : "")));
        if (RecordedLengths)
        {
            row.Outcome = "recorded only";
            return;
        }

        for (var index = 0; index < variants.Count; index++)
        {
            var record = variants[index].Item.Record;
            if (plans.TryGetValue((record.UserDataBase, record.UserDataCount, record.DeviceRecordCounts, record.PreferHeapRecords), out var plan) && plan is not null)
            {
                row.Images.AddRange(DescribeImages(row, index, plan, variants[index].Canonical));
            }
        }

        if (units.Count == 0)
        {
            row.Outcome = "not in the inventory";
            return;
        }

        var refusal = "";
        var predictions = new List<(Recorded Item, ResourceSpecialization Canonical)>();
        foreach (var unit in units)
        {
            if (planner.TryBuild(unit, out var build, out var reason) && build.Compute is { } compute)
            {
                var prediction = new Recorded(compute, build.ComputeCode!);
                predictions.Add((prediction, Canonical(prediction, limits, plans)));
            }
            else
            {
                refusal = reason;
            }
        }

        row.Predictions = predictions.Count;
        if (predictions.Count == 0)
        {
            row.Outcome = "not predicted";
            row.Example = refusal;
            return;
        }

        foreach (var (prediction, canonical) in predictions)
        {
            foreach (var variant in variants)
            {
                var fields = Fields(prediction.Record, canonical, variant.Item.Record, variant.Canonical, out var example);
                if (fields.Count == 0)
                {
                    row.Fields.Clear();
                    row.Example = "";
                    row.Outcome = "same";
                    if (!ReferenceEquals(variant.Item, variants[^1].Item))
                    {
                        // The list is only ever appended to, so a later session or dispatch asked for the last one.
                        row.Outcome = "same as an older variant";
                        row.Fields = Fields(prediction.Record, canonical, variants[^1].Item.Record, variants[^1].Canonical, out var newer);
                        row.Example = "newest: " + newer;
                    }

                    if (translateAlways)
                    {
                        var mine = Translate(prediction, compiler, limits, out var myError);
                        row.Characters = mine?.Length ?? 0;
                        if (mine is null || mine != Translate(variant.Item, compiler, limits, out _))
                        {
                            row.Outcome = "EQUAL KEY, OTHER MSL";
                            row.Example = myError;
                        }
                    }

                    return;
                }

                if (row.Fields.Count == 0 || fields.Count < row.Fields.Count)
                {
                    row.Fields = fields;
                    row.Example = example;
                }
            }
        }

        var translated = false;
        foreach (var (prediction, _) in predictions)
        {
            if (Translate(prediction, compiler, limits, out var error) is not { } source)
            {
                refusal = error;
                continue;
            }

            translated = true;
            row.Characters = Math.Max(row.Characters, source.Length);
            foreach (var variant in variants)
            {
                if (Translate(variant.Item, compiler, limits, out _) == source)
                {
                    // The fields that differ do not reach the MSL.
                    row.Outcome = "same MSL, other fields";
                    return;
                }
            }
        }

        row.Outcome = translated ? "differs" : "prediction does not translate";
        row.Example = translated ? row.Example : refusal;
    }

    private static IEnumerable<string> DescribeImages(Row row, int variant, ShaderResourcePlan plan, ResourceSpecialization recorded)
    {
        var predicted = ResourceSpecialization.Predict(plan);
        var votes = new Dictionary<(int, string), int>();
        SharpEmu.ShaderCompiler.Ir.Gen5ImageLoadClassAnalysis.Analyze(plan.Graph.Program, plan.Graph.Memory.Entries, plan.Info.Images.Count,
            (voted, opcode) => votes[(voted, opcode)] = votes.GetValueOrDefault((voted, opcode)) + 1);
        for (var index = 0; index < Math.Min(plan.Info.Images.Count, recorded.Images.Count); index++)
        {
            var image = plan.Info.Images[index];
            var actual = recorded.Images[index];
            var use = string.Join(',', new[] { (image.Read, "read"), (image.Written, "written"), (image.Atomic, "atomic"), (image.Gather, "gather"),
                (image.DepthCompare, "compare"), (image.CubeAccess, "cube"), (image.Packed, "packed"), (image.NativeCompareView >= 0, "colour_view"),
                (image.ColorCompareView >= 0, "native_view") }.Where(static flag => flag.Item1).Select(static flag => flag.Item2));
            yield return string.Join('\t', $"{row.Hash:X16}", row.Slow ? 1 : 0, variant, index, image.ResourceClass, image.Dimension, use, $"{image.FirstUsePc:X}",
                actual.NumericClass, actual.Dimension, actual.Cube, actual.ConversionFormat, $"{actual.ShaderSwizzle:X}", actual.MipCount, actual.EmulatedCompareFunction,
                predicted.Images[index].NumericClass, string.Join(' ', votes.Where(vote => vote.Key.Item1 == index).OrderByDescending(static vote => vote.Value)
                    .Select(static vote => $"{vote.Key.Item2}:{vote.Value}")));
        }
    }

    private static string? Translate(Recorded item, IGuestGpuBackend compiler, StableImageDescriptorLimits limits, out string error)
    {
        try
        {
            return MetalShaderPrewarm.TryCompileCompute(item.Record, item.Code, compiler, limits, prepared: null, out var compiled, out error) &&
                compiled is MetalCompiledGuestShader metal ? metal.Shader.Source : null;
        }
        catch (Exception exception)
        {
            error = $"{exception.GetType().Name}: {exception.Message}";
            return null;
        }
    }

    // The specialization as the prewarm hands it to the plan (ShaderProgramCache.TryCompilePrewarm), or as recorded when
    // the program's plan refuses.
    private static ResourceSpecialization Canonical(Recorded item, StableImageDescriptorLimits limits,
        Dictionary<(uint, uint, bool, bool), ShaderResourcePlan?> plans)
    {
        var record = item.Record;
        try
        {
            if (IsLinked(record))
            {
                return record.Specialization;
            }

            var key = (record.UserDataBase, record.UserDataCount, record.DeviceRecordCounts, record.PreferHeapRecords);
            if (plans.TryGetValue(key, out var plan))
            {
                return plan is null ? record.Specialization : ResourceMaterializer.CanonicalPrewarm(plan, record.Specialization);
            }

            plans[key] = null;
            if (!Gen5ShaderTranslator.TryDecodeProgram(item.Code.CreateContext(), item.Code.Address, out var program, out _))
            {
                return record.Specialization;
            }

            plan = ShaderResourcePlan.Extract(program, ShaderStage.Compute, record.Hash, record.UserDataBase, record.UserDataCount,
                waveSize: record.Info.WaveSize, bindlessNullDescriptors: true, bindlessHeap: MetalRenderHost.BindlessHeapEnabled,
                stableImageLimits: limits, deviceRecordCounts: record.DeviceRecordCounts,
                runtimeImageSwizzles: MetalRenderHost.PrewarmRuntimeImageSwizzles, preferHeapRecords: record.PreferHeapRecords);
            plans[key] = plan;
            return ResourceMaterializer.CanonicalPrewarm(plan, record.Specialization);
        }
        catch (Exception exception) when (exception is InvalidOperationException or ArgumentException or ResourcePlanException)
        {
            return record.Specialization;
        }
    }

    private static HashSet<string> Fields(ComputePrewarmRecord a, ResourceSpecialization x, ComputePrewarmRecord b, ResourceSpecialization y,
        out string example)
    {
        var fields = new HashSet<string>(StringComparer.Ordinal);
        var first = "";
        void Note(string name, object? mine, object? theirs)
        {
            if (Equals(mine, theirs))
            {
                return;
            }

            if (fields.Add(name) && first.Length < 300)
            {
                first += $"{name}: predicted {mine} recorded {theirs}; ";
            }
        }

        foreach (var property in typeof(ComputeInputInfo).GetProperties().Where(static property => property.Name != nameof(ComputeInputInfo.Stage)))
        {
            // The thread counts of a thread dispatch are shader data (DispatchThreadLimits), not part of the program.
            if (property.Name is not (nameof(ComputeInputInfo.DispatchThreadsX) or nameof(ComputeInputInfo.DispatchThreadsY) or
                nameof(ComputeInputInfo.DispatchThreadsZ)))
            {
                Note("info." + property.Name, property.GetValue(a.Info), property.GetValue(b.Info));
            }
        }

        Note("user_data_base", a.UserDataBase, b.UserDataBase);
        Note("user_data_count", a.UserDataCount, b.UserDataCount);
        Note("push_data_cursor", a.PushDataCursor, b.PushDataCursor);
        Note("system_registers", a.SystemRegisters, b.SystemRegisters);
        Note("device_record_counts", a.DeviceRecordCounts, b.DeviceRecordCounts);
        Note("prefer_heap_records", a.PreferHeapRecords, b.PreferHeapRecords);
        Note("linked", IsLinked(a), IsLinked(b));
        Note("stable_images", x.StableImageBindings, y.StableImageBindings);
        Note("base_buffers", x.BaseBufferCount, y.BaseBufferCount);
        Note("buffer_count", x.Buffers.Count, y.Buffers.Count);
        for (var index = 0; index < Math.Min(x.Buffers.Count, y.Buffers.Count); index++)
        {
            Note("buffer.swizzle_enable", (x.Buffers[index].PackedStride >> 14) & 1, (y.Buffers[index].PackedStride >> 14) & 1);
            Note("buffer.index_stride", (x.Buffers[index].PackedStride >> 16) & 3, (y.Buffers[index].PackedStride >> 16) & 3);
            Note("buffer.add_tid", (x.Buffers[index].PackedStride >> 20) & 1, (y.Buffers[index].PackedStride >> 20) & 1);
            Note("buffer.stride", x.Buffers[index].PackedStride & 0x3FFF, y.Buffers[index].PackedStride & 0x3FFF);
            Note("buffer.format", x.Buffers[index].DescriptorFormat, y.Buffers[index].DescriptorFormat);
            Note("buffer.swizzle", x.Buffers[index].DescriptorSwizzle, y.Buffers[index].DescriptorSwizzle);
        }

        Note("image_count", x.Images.Count, y.Images.Count);
        for (var index = 0; index < Math.Min(x.Images.Count, y.Images.Count); index++)
        {
            foreach (var property in typeof(ImageSpecialization).GetProperties().Where(static property => property.Name != nameof(ImageSpecialization.BindlessSlot)))
            {
                Note("image." + property.Name, property.GetValue(x.Images[index]), property.GetValue(y.Images[index]));
            }
        }

        Note("candidate_tables", string.Join('|', x.BufferCandidateTables), string.Join('|', y.BufferCandidateTables));
        Note("image_groups", string.Join(',', x.ImageDescriptorGroups), string.Join(',', y.ImageDescriptorGroups));
        Note("sampler_groups", string.Join(',', x.SamplerDescriptorGroups), string.Join(',', y.SamplerDescriptorGroups));
        Note("samplers", string.Join('|', x.Samplers), string.Join('|', y.Samplers));
        example = first;
        return fields;
    }

    private static void Report(string name, List<Row> rows)
    {
        if (rows.Count == 0)
        {
            return;
        }

        var same = rows.Count(static row => row.Outcome.StartsWith("same", StringComparison.Ordinal));
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"[{name}] programs={rows.Count} predicted_msl_matches={same} ({100.0 * same / rows.Count:F1} %) linked={rows.Count(static row => row.Linked)} " +
            $"variants={rows.Sum(static row => row.Specializations)} programs_with_several={rows.Count(static row => row.Specializations > 1)}"));
        foreach (var group in rows.GroupBy(static row => (row.Outcome, row.Linked)).OrderByDescending(static group => group.Count()))
        {
            Console.WriteLine($"  {group.Count(),6}  {group.Key.Outcome}{(group.Key.Linked ? " (linked)" : "")}");
        }

        Console.WriteLine("  fields: " + string.Join(' ', rows.SelectMany(static row => row.Fields).GroupBy(static field => field)
            .OrderByDescending(static group => group.Count()).Select(static group => $"{group.Key}={group.Count()}")));
        Console.WriteLine("  field sets: " + string.Join(" | ", rows.Where(static row => row.Fields.Count != 0)
            .GroupBy(static row => string.Join('+', row.Fields.Order(StringComparer.Ordinal)))
            .OrderByDescending(static group => group.Count()).Take(12).Select(static group => $"{group.Count()}x {group.Key}")));
    }
}
