// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.HLE;
using SharpEmu.Libs.Ampr;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.PerfAudit;

/// <summary>
/// A title's file table at boot: it resolves every asset path it will ever read to an id and a size, some 223,000 of them in
/// Demon's Souls, in calls of up to 1,024 paths. Here a generated tree of small files is resolved once, one step at a time:
/// guest path to host path, host path to size, both to an id. <code>files --work=DIR [--files=40000] [--warm=0]</code>
/// </summary>
internal static class FileBenches
{
    public static void Run(string[] args)
    {
        string Setting(string name, string fallback) => args.FirstOrDefault(argument => argument.StartsWith($"--{name}=", StringComparison.Ordinal))?[(name.Length + 3)..] ?? fallback;
        var work = Setting("work", "");
        if (work.Length == 0) throw new ArgumentException("files --work=DIR [--files=40000] [--warm=0]");
        var count = int.Parse(Setting("files", "40000"));
        var root = Path.Combine(Path.GetFullPath(work), "app0");
        var relatives = Enumerable.Range(0, count).Select(index =>
            $"assets/level_{index / 2000:D3}/environment/materials/group_{index / 12:D5}/surface_{index:D6}_albedo_roughness.texture").ToArray();
        foreach (var folder in relatives.Select(relative => Path.GetDirectoryName(relative)!).Distinct()) Directory.CreateDirectory(Path.Combine(root, folder));
        foreach (var relative in relatives)
        {
            var path = Path.Combine(root, relative);
            if (!File.Exists(path)) File.WriteAllBytes(path, new byte[relative.Length]);
        }

        Environment.SetEnvironmentVariable("SHARPEMU_APP0_DIR", root);
        Environment.SetEnvironmentVariable("SHARPEMU_AMPR_INDEX_CACHE", Path.Combine(Path.GetFullPath(work), "index"));
        // As the loader does before the guest runs: every directory listed by threads of their own, then the ids of every file.
        // --warm=0 leaves the listings to the resolutions, as for a guest that gets ahead of those threads.
        if (Setting("warm", "1") != "0")
        {
            var walking = Stopwatch.GetTimestamp();
            var used = ProcessThreads.Sample();
            _ = HostDirectoryIndex.WarmCore(root, snapshotPath: null, fingerprint: 0);
            var wall = Stopwatch.GetElapsedTime(walking).TotalMilliseconds;
            var here = ProcessThreads.Sample().Where(thread => used.ContainsKey(thread.Key)).Aggregate(default(ProcessThreads.Use),
                (all, thread) => all + (thread.Value.Use - used[thread.Key].Use));
            Console.WriteLine($"every directory listed in {wall:F0} ms (this thread and the runtime's: {here.Instructions / 1e6:F0} M instructions)");
        }

        var indexing = Stopwatch.GetTimestamp();
        AmprFileRegistry.EnsureApp0Indexed(root);
        Console.WriteLine($"ids of every file: {Stopwatch.GetElapsedTime(indexing).TotalMilliseconds:F0} ms");
        var roots = KernelMemoryCompatExports.RootConfigurationToken();
        var guest = relatives.Select(relative => "$/" + relative).ToArray();
        for (var pass = 0; pass < 2; pass++)
        {
            Console.WriteLine(pass == 0 ? $"{count} files, first resolution:" : "again (memoized):");
            var hosts = new string[count];
            var sizes = new ulong[count];
            Step("guest path to host path", index => hosts[index] = KernelMemoryCompatExports.ResolveGuestPath(guest[index], roots));
            Step("host path to size", index =>
            {
                if (!KernelMemoryCompatExports.TryGetAprFileSize(hosts[index], out sizes[index])) throw new InvalidOperationException($"{hosts[index]} has no size.");
            });
            Step("to an id", index => _ = AmprFileRegistry.RegisterAprResolvedPath(guest[index], hosts[index]));
            for (var index = 0; index < count; index++)
            {
                if (sizes[index] != (ulong)relatives[index].Length) throw new InvalidOperationException($"{relatives[index]}: size {sizes[index]}.");
            }
        }

        void Step(string name, Action<int> body)
        {
            var bytes = GC.GetAllocatedBytesForCurrentThread();
            var (instructions, cycles) = ThreadCounts.Now();
            var started = Stopwatch.GetTimestamp();
            for (var index = 0; index < count; index++) body(index);
            var elapsed = Stopwatch.GetElapsedTime(started);
            var (instructionsAfter, cyclesAfter) = ThreadCounts.Now();
            Console.WriteLine($"  {name,-26} {elapsed.TotalMicroseconds / count,8:F2} us {(instructionsAfter - instructions) / (double)count,10:F0} instructions " +
                $"{(cyclesAfter - cycles) / (double)count,9:F0} cycles {(GC.GetAllocatedBytesForCurrentThread() - bytes) / (double)count,7:F0} B a path");
        }
    }
}
