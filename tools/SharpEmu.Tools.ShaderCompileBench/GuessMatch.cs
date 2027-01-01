// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Text.RegularExpressions;
using SharpEmu.Gpu.Metal;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.ShaderCache;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

// mode=guessmatch: the graphics guesses of the static precompile (StaticShaderPlanner) against what the title's draws asked for.
// The planner learns the draw states of every second drawn pixel program and guesses the others, which is what it does for one
// the game has created and not drawn; a guess counts when its MSL is one a recorded draw of the program translates to.
// heap=0 plans the guesses without the live host's bindless heap, as before they had it. first=<n> lets it learn only from the n programs drawn first, as in a title's first session. all=1 lets it learn from every program, the guessed one included. threads=<n>, limit=<programs>.
// replay=1: a title's first session, from the list of one: the planner starts with nothing, learns each program as it is drawn, and the units come out of
// the precompile's own queue as fast as its budget (or cap=<guesses>) allows. Per drawn pixel program: whether a guess was queued (known), how many
// programs earlier its library was compiled (ready) and as which one (place).
internal static class GuessMatch
{
    public static int Run(string dir, Func<string, string, string> arg)
    {
        MetalGpuBackend.Register();
        var compiler = GuestGpu.Current;
        MetalRenderHost.ApplyTranslationSwitches();
        var limits = MetalStableImageLimits.Of(MetalNative.MTLCreateSystemDefaultDevice());
        var threads = int.Parse(arg("threads", "6"));
        var all = arg("all", "") == "1";
        var first = int.Parse(arg("first", "0"));
        var heap = arg("heap", "1") != "0" && MetalRenderHost.BindlessHeapEnabled;
        IReadOnlyList<GraphicsPrewarmList.Item> items;
        using (var list = GraphicsPrewarmList.Open(dir) ?? throw new InvalidOperationException("no graphics list")) items = list.Loaded();
        ShaderCorpusRecord Decode(GraphicsPrewarmList.Item item)
        {
            var record = GraphicsPrewarmList.Decode(item);
            ShaderPrewarmCompiler.TakeSampleLocationsPerDraw(record);
            return record;
        }

        var records = items.Select(item => (Item: item, Record: Decode(item))).ToList();
        if (arg("replay", "") == "1") return Replay(dir, records, compiler, limits, int.Parse(arg("cap", "0")));
        var programs = records.Where(entry => entry.Record.Stage == ShaderStage.Pixel)
            .GroupBy(entry => (entry.Record.Hash, entry.Record.Code.CodeSize)).ToList();
        var learned = programs.Where((_, index) => all || (first > 0 ? index < first : index % 2 == 0)).Select(group => group.Key).ToHashSet();
        var states = records.Where(entry => entry.Record.Stage != ShaderStage.Pixel ||
            learned.Contains((entry.Record.Hash, entry.Record.Code.CodeSize)))
            .Select(entry => heap ? entry.Record with { Host = entry.Record.Host with { BindlessHeap = true } } : entry.Record).ToList();
        using var planner = StaticShaderPlanner.Open(dir, states, null, limits, MetalShaderPrewarm.ComputeHost(limits), sampleLocationsPerDraw: true) ?? throw new InvalidOperationException("no inventory");
        var units = planner.Plan(static _ => false).Where(static job => job.Kind == StaticShaderKind.Graphics)
            .GroupBy(static job => (job.CodeHash, job.CodeSize)).ToDictionary(static group => group.Key, static group => group.OrderBy(static job => job.State).ToList());
        var asked = programs.Where((_, index) => all || (first > 0 ? index >= first : index % 2 == 1)).Take(int.Parse(arg("limit", "100000"))).ToList();
        Console.WriteLine($"drawn pixel programs {programs.Count}, learned from {learned.Count}, guessed {asked.Count}, share drawn {planner.DrawnShare:F2}");
        var results = new ConcurrentBag<(uint Size, string Outcome, int State, int Units, string Difference)>();
        Parallel.ForEach(asked, new ParallelOptions { MaxDegreeOfParallelism = threads }, group =>
        {
            var real = new HashSet<string>(StringComparer.Ordinal);
            foreach (var entry in group)
            {
                if (ShaderPrewarmCompiler.TryCompileGraphicsPrewarm(entry.Item, compiler, limits, out var compiled, out _, out _,
                        MetalRenderHost.BindlessHeapEnabled, sampleLocationsPerDraw: true) && compiled is MetalCompiledGuestShader metal)
                {
                    real.Add(metal.AcquireShader().Source);
                }
            }

            if (real.Count == 0) { results.Add((group.Key.CodeSize, "record not translatable", -1, 0, "")); return; }
            if (!units.TryGetValue((group.Key.Hash, group.Key.CodeSize), out var jobs)) { results.Add((group.Key.CodeSize, "no guess: signature or partner unknown", -1, 0, "")); return; }
            string? nearest = null;
            var fewest = int.MaxValue;
            var reason = "";
            var built = 0;
            foreach (var job in jobs)
            {
                if (!planner.TryBuild(job, out var build, out var why)) { reason = why; continue; }
                foreach (var shader in MetalStaticPrecompile.Translate(build, compiler, limits).Where(static shader => shader.Stage == Gen5MslStage.Pixel))
                {
                    built++;
                    if (real.Contains(shader.Source)) { results.Add((group.Key.CodeSize, "right", job.State, jobs.Count, "")); return; }
                    foreach (var source in real)
                    {
                        var (count, first) = Compare(shader.Source, source);
                        if (count < fewest) (fewest, nearest) = (count, first);
                    }
                }
            }

            results.Add(built == 0 ? (group.Key.CodeSize, "not derivable: " + Shape(reason), -1, jobs.Count, "")
                : (group.Key.CodeSize, "wrong", -1, jobs.Count, $"{(fewest > 40 ? "many" : fewest > 6 ? "7 to 40" : fewest.ToString())} lines; first: {nearest}"));
        });

        foreach (var (name, from) in new[] { ("all sizes", 0u), ("12 KB of code and more", 12288u) })
        {
            var rows = results.Where(row => row.Size >= from).ToList();
            Console.WriteLine($"== {name}: {rows.Count} programs");
            foreach (var group in rows.GroupBy(row => row.Outcome).OrderByDescending(group => group.Count())) Console.WriteLine($"{group.Count(),6}  {group.Key}");
            Console.WriteLine("   right by state " + string.Join(" ", rows.Where(row => row.State >= 0).GroupBy(row => row.State).OrderBy(group => group.Key).Select(group => $"{group.Key}:{group.Count()}")));
        }

        foreach (var group in results.Where(row => row.Outcome == "wrong").GroupBy(row => row.Difference).OrderByDescending(group => group.Count()).Take(25)) Console.WriteLine($"{group.Count(),6}  {group.Key}");
        return 0;
    }

    private static int Replay(string dir, List<(GraphicsPrewarmList.Item Item, ShaderCorpusRecord Record)> records, IGuestGpuBackend compiler,
        StableImageDescriptorLimits limits, int cap)
    {
        using var planner = StaticShaderPlanner.Open(dir, [], null, limits, MetalShaderPrewarm.ComputeHost(limits), sampleLocationsPerDraw: true) ??
            throw new InvalidOperationException("no inventory");
        planner.NoteCreatedBefore();
        var queue = new StaticUnitQueue();
        var compiled = new Dictionary<string, (int At, StaticShaderJob Job, int Place)>(StringComparer.Ordinal);
        var queued = new HashSet<(ulong, uint)>();
        var drawn = new HashSet<(ulong, uint)>();
        var units = 0;
        // As MetalStaticPrecompile counts them.
        var guessed = new HashSet<(ulong, int)>();
        for (var at = 0; at < records.Count; at++)
        {
            var record = records[at].Record;
            var code = (record.Hash, record.Code.CodeSize);
            if (record.Stage == ShaderStage.Pixel && drawn.Add(code))
            {
                var real = ShaderPrewarmCompiler.TryCompileGraphicsPrewarm(records[at].Item, compiler, limits, out var result, out _, out _,
                    MetalRenderHost.BindlessHeapEnabled, sampleLocationsPerDraw: true) && result is MetalCompiledGuestShader metal ? metal.AcquireShader().Source : null;
                var ready = real is not null && compiled.TryGetValue(real, out var guess) ? $"ready={at - guess.At} state={guess.Job.State} rank={guess.Job.Rank} place={guess.Place}" : "ready=-";
                Console.WriteLine($"ROW at={at} hash=0x{code.Hash:X16} size={code.CodeSize} known={(queued.Contains(code) ? 1 : 0)} {ready} compiled={compiled.Count}");
            }

            foreach (var job in planner.LearnDrawn(record))
            {
                queue.AddCreated(job);
                queued.Add((job.CodeHash, job.CodeSize));
            }

            while (guessed.Count < (cap > 0 ? cap : MetalStaticPrecompile.GuessBudget(planner.DrawnShare)) &&
                queue.Take(static () => false, static () => true, out var job) == StaticUnitQueue.Taken.Unit)
            {
                if (MetalStaticPrecompile.IsOutdated(planner, job, out var current)) { queue.PutBack(current); continue; }
                units++;
                guessed.Add((job.Program, job.State));
                if (!planner.TryBuild(job, out var build, out _)) continue;
                foreach (var shader in MetalStaticPrecompile.Translate(build, compiler, limits)) compiled.TryAdd(shader.Source, (at, job, compiled.Count));
            }
        }

        Console.WriteLine($"programs {records.Count}, units taken {units} of {queue.CreatedCount}, guesses {guessed.Count}, compiled {compiled.Count}, signatures {planner.Signatures}, states {planner.States}, share {planner.DrawnShare:F3}");
        return 0;
    }

    private static string Shape(string text) => Regex.Replace(text.Length > 150 ? text[..150] : text, "0x[0-9A-Fa-f]+|[0-9]+", "#");

    // The lines that differ, position by position after a common start and end, and the first of them.
    private static (int Count, string First) Compare(string guess, string real)
    {
        var a = guess.Split('\n');
        var b = real.Split('\n');
        var start = 0;
        while (start < a.Length && start < b.Length && a[start] == b[start]) start++;
        var end = 0;
        while (end < a.Length - start && end < b.Length - start && a[^(end + 1)] == b[^(end + 1)]) end++;
        return (Math.Max(a.Length, b.Length) - start - end, $"[{Shape(start < a.Length ? a[start].Trim() : "")}] against [{Shape(start < b.Length ? b[start].Trim() : "")}]");
    }
}
