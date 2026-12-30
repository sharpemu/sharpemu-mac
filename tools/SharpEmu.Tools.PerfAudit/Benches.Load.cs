// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.Diagnostics;
using SharpEmu.Gpu.Metal;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.PerfAudit;

/// <summary>
/// The shader stage of a game's start without the game: a recorded prewarm list (a copy, outside the repository) goes
/// through the code the prewarm's workers run, against caches of the bench's own. It compiles nothing with Metal.
/// Passes: an empty cache (the first start of a build), then full ones (every later start).
/// </summary>
internal static class LoadBenches
{
    public static void Run(string[] args)
    {
        string? Option(string name) => args.FirstOrDefault(a => a.StartsWith(name + "=", StringComparison.Ordinal))?[(name.Length + 1)..];
        var source = Option("--list") ?? throw new ArgumentException("prewarm needs --list=<folder with a copy of shader-prewarm-*.bin>");
        var work = Option("--work") ?? Path.Combine(Path.GetTempPath(), "sharpemu-load-bench");
        var workers = int.Parse(Option("--workers") ?? "6");
        var stride = int.Parse(Option("--stride") ?? "1");
        var passes = int.Parse(Option("--passes") ?? "3");
        var device = MetalNative.MTLCreateSystemDefaultDevice();
        var compiler = new MetalV2Backend();
        MetalShaderPrewarm.TranslateAsTheGameDoes();

        // The list opens for writing and prunes lists of other schemas, so it opens on a copy.
        var listFolder = Path.Combine(work, "list");
        Directory.CreateDirectory(listFolder);
        foreach (var file in Directory.GetFiles(source, "shader-prewarm-*"))
        {
            File.Copy(file, Path.Combine(listFolder, Path.GetFileName(file)), overwrite: true);
        }

        ShaderAnalysisCache.UseGameFolder(Path.Combine(work, "analysis"));
        TranslationCache.UseGameFolder(Path.Combine(work, "translations"), MetalTranslationCache.Stamp(compiler, device));
        var opened = Stopwatch.StartNew();
        using var list = ShaderPrewarmList.Open(listFolder) ?? throw new InvalidOperationException("the list did not open");
        var pending = MetalShaderPrewarm.PendingComputes(list, "bench", out _).Where(item => item.Record.Linked is null).ToList();
        // Whole programs, so that how often a program repeats stays what it is in the full list.
        var programs = pending.GroupBy(item => item.Record.CodeKey).Where((_, index) => index % stride == 0).ToList();
        var records = pending.Where(item => programs.Any(group => group.Key == item.Record.CodeKey)).ToList();
        Console.WriteLine($"list opened in {opened.ElapsedMilliseconds} ms: {pending.Count} records; taking {records.Count} of {programs.Count} programs, {workers} workers");
        var limits = MetalStableImageLimits.Of(device);
        var expected = new ConcurrentDictionary<ulong, UInt128>();
        var stamp = ComputePrewarmIndex.Stamp(MetalTranslationCache.Stamp(compiler, device) + "|" + MetalShaderPrewarm.ComputeHost(limits));
        var results = ComputePrewarmIndex.Open(listFolder, stamp);
        for (var pass = 0; pass < passes; pass++)
        {
            PrewarmStageClock.Reset();
            var prepared = new PreparedComputePrograms();
            var queue = new ConcurrentQueue<(ComputePrewarmRecord Record, ShaderCodeCapture Code)>(records);
            long instructions = 0, cycles = 0, failed = 0, changed = 0;
            var (loads, misses) = (TranslationDiskCache.Loads, TranslationDiskCache.Misses);
            var allocated = GC.GetTotalAllocatedBytes();
            var wall = Stopwatch.StartNew();
            var threads = Enumerable.Range(0, workers).Select(_ => new Thread(() =>
            {
                var before = ThreadCounts.Now();
                while (queue.TryDequeue(out var item))
                {
                    var learned = ComputePrewarmIndex.LearnedLoads(item.Record.Hash);
                    var translation = new PrewarmTranslation();
                    if (!MetalShaderPrewarm.TryCompileCompute(item.Record, item.Code, compiler, limits, prepared, out var compiled, out var error, translation))
                    {
                        if (Interlocked.Increment(ref failed) == 1) Console.WriteLine($"first refusal: {error}");
                        continue;
                    }

                    var clock = Stopwatch.GetTimestamp();
                    var shader = ((MetalCompiledGuestShader)compiled!).Shader;
                    var key = MetalBinaryArchive.LibraryKey(shader.Source, shader.UsesPerVertexInputs);
                    PrewarmStageClock.Add(PrewarmStageKind.Archive, clock);
                    results.Add(item.Record, learned, new ComputePrewarmResult(key, ((MetalCompiledGuestShader)compiled!).PayloadHash, translation.Key!));
                    // Every pass has to come to the same source for a record, whatever it took from disk.
                    if (expected.GetOrAdd(ShaderPrewarmList.Identity(item.Record), key) != key) Interlocked.Increment(ref changed);
                }

                var after = ThreadCounts.Now();
                Interlocked.Add(ref instructions, (long)(after.Instructions - before.Instructions));
                Interlocked.Add(ref cycles, (long)(after.Cycles - before.Cycles));
            }, 16 << 20)).ToArray();
            foreach (var thread in threads) thread.Start();
            foreach (var thread in threads) thread.Join();
            Console.WriteLine($"pass {pass}: wall {wall.ElapsedMilliseconds} ms, {instructions / 1e9:F1} G instructions, {cycles / 1e9:F1} G cycles, " +
                $"{(GC.GetTotalAllocatedBytes() - allocated) >> 20} MB allocated, translations loaded={TranslationDiskCache.Loads - loads} made={TranslationDiskCache.Misses - misses} " +
                $"failed={failed} source_changed={changed} prepared={prepared.Count}");
            Console.WriteLine($"  thread ms by stage: {PrewarmStageClock.Summary()}");
            if (changed != 0) throw new InvalidOperationException("a pass came to another source than the first");
        }

        results.Flush();
        var libraries = expected.Values.ToHashSet();
        Console.WriteLine($"distinct sources: {libraries.Count} of {expected.Count}");

        // What a later start does instead of a pass: the index read, and each record's two files looked for.
        var check = Stopwatch.StartNew();
        var counts = ThreadCounts.Now();
        var index = ComputePrewarmIndex.Open(listFolder, stamp);
        var left = records.ToList();
        var ready = MetalShaderPrewarm.SplitReady(left, index, libraries.Contains, TranslationCache.Holds);
        Console.WriteLine($"index: {ready.Count} ready, {left.Count} left, wall {check.Elapsed.TotalMilliseconds:F1} ms, " +
            $"{(ThreadCounts.Now().Instructions - counts.Instructions) / 1e6:F0} M instructions");

        // And what it leaves to threads behind the game: decode and plan, to the same keys.
        long other = 0, spent = 0;
        var plans = new ConcurrentQueue<(ComputePrewarmRecord Record, ShaderCodeCapture Code, ComputePrewarmResult Result)>(ready);
        var kept = new PreparedComputePrograms();
        PrewarmStageClock.Reset();
        check.Restart();
        var preparers = Enumerable.Range(0, Math.Max(1, workers / 2)).Select(_ => new Thread(() =>
        {
            var before = ThreadCounts.Now();
            while (!kept.Full && plans.TryDequeue(out var item))
            {
                var translation = new PrewarmTranslation { PlanOnly = true };
                if (!MetalShaderPrewarm.TryCompileCompute(item.Record, item.Code, compiler, limits, kept, out var _, out var _, translation) ||
                    translation.Key != item.Result.TranslationKey)
                {
                    Interlocked.Increment(ref other);
                }
            }

            Interlocked.Add(ref spent, (long)(ThreadCounts.Now().Instructions - before.Instructions));
        }, 16 << 20)).ToArray();
        foreach (var thread in preparers) thread.Start();
        foreach (var thread in preparers) thread.Join();
        Console.WriteLine($"prepare behind the game: {kept.Count} programs, {kept.RetainedBytes >> 20} MB, full={kept.Full}, other_key={other}, wall {check.ElapsedMilliseconds} ms, {spent / 1e9:F1} G instructions");
        Console.WriteLine($"  thread ms by stage: {PrewarmStageClock.Summary()}");
        if (other != 0) throw new InvalidOperationException("the index named another translation than the plan comes to");
    }
}
