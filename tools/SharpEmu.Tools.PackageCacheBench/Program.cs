// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.IO.Hashing;
using System.Runtime.InteropServices;
using SharpEmu.HLE.FileSystem;
using SharpEmu.HLE.FileSystem.Pkg;

// PackageCacheBench <package.pkg> <new data root> [MB to read = 1024] [threads = 8] [seed = 1]
//
// Mounts the package as a game run does, with the cache on, and reads random 100 KB ranges of its largest file, `MB` of them
// in all. Then it closes the package, drops the cache's files from the page cache, mounts it again and repeats the reads. For
// each pass it prints the time and what the process really read from drives (`disk_mb`, from the kernel), so a pass that memory
// answered shows. The bytes of both passes are compared. The data root must not exist; delete it afterwards.
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length < 2 || Path.Exists(args[1]))
{
    Console.Error.WriteLine("usage: PackageCacheBench <package.pkg> <data root that does not exist> [MB] [threads] [seed]");
    return 2;
}

var package = Path.GetFullPath(args[0]);
var root = Path.GetFullPath(args[1]);
var megabytes = args.Length > 2 ? int.Parse(args[2]) : 1024;
var threads = args.Length > 3 ? int.Parse(args[3]) : 8;
var seed = args.Length > 4 ? int.Parse(args[4]) : 1;
const int ReadBytes = 100_000;
// Before anything asks for either.
Environment.SetEnvironmentVariable("SHARPEMU_DATA_ROOT", root);
Environment.SetEnvironmentVariable(PackageBlockCache.Variable, "16");
Environment.SetEnvironmentVariable("SHARPEMU_PKG_STATS", "1");

var reads = (int)(megabytes * 1048576L / ReadBytes);
var cold = Pass("cold");
Bench.DropFromMemory(Path.Combine(root, "user", "package_cache"));
var warm = Pass("warm");
var same = cold.AsSpan().SequenceEqual(warm);
Console.WriteLine($"{RuntimeInformation.ProcessArchitecture}: {reads} reads, bytes of both passes {(same ? "are the same" : "DIFFER")}");
return same ? 0 : 1;

ulong[] Pass(string name)
{
    var opening = Stopwatch.StartNew();
    using var source = App0SourceFactory.OpenPatched(package, out _, PackageBlockCache.Configured);
    var (file, size) = Largest(source, string.Empty);
    var random = new Random(seed);
    var offsets = Enumerable.Range(0, reads).Select(_ => (ulong)random.NextInt64((long)size - ReadBytes)).ToArray();
    var hashes = new ulong[reads];
    var opened = opening.Elapsed.TotalSeconds;
    var disk = Bench.DiskBytesRead();
    var longest = 0L;
    var busy = 0L;
    var time = Stopwatch.StartNew();
    var next = -1;
    var workers = Enumerable.Range(0, threads).Select(_ => new Thread(() =>
    {
        var buffer = new byte[ReadBytes];
        for (int i; (i = Interlocked.Increment(ref next)) < reads;)
        {
            var started = Stopwatch.GetTimestamp();
            var count = source.Read(file, offsets[i], buffer);
            var ticks = Stopwatch.GetTimestamp() - started;
            Interlocked.Add(ref busy, ticks);
            for (long seen; ticks > (seen = Volatile.Read(ref longest)) && Interlocked.CompareExchange(ref longest, ticks, seen) != seen;)
            {
            }

            hashes[i] = XxHash3.HashToUInt64(buffer.AsSpan(0, count), count);
        }
    })).ToList();
    workers.ForEach(static worker => worker.Start());
    workers.ForEach(static worker => worker.Join());
    var seconds = time.Elapsed.TotalSeconds;
    var diskMb = (Bench.DiskBytesRead() - disk) / 1048576.0;
    var readMb = reads * (double)ReadBytes / 1048576;
    static double Ms(double ticks) => ticks * 1000 / Stopwatch.Frequency;
    Console.WriteLine($"{name}: open_s={opened:F1} s={seconds:F2} read_mb={readMb:F0} ({readMb / seconds:F1} MB/s) disk_mb={diskMb:F0} " +
        $"({diskMb / seconds:F1} MB/s) threads={threads} read_ms={Ms((double)busy / reads):F2} read_max_ms={Ms(longest):F1}");
    return hashes;
}

static (int Node, ulong Size) Largest(IApp0Source source, string folder)
{
    var best = (Node: IApp0Source.InvalidNode, Size: 0UL);
    foreach (var entry in source.GetEntries(source.LookUp(folder)))
    {
        var path = folder + "/" + entry.Name;
        var found = entry.IsDirectory ? Largest(source, path) : (source.LookUp(path), entry.Size);
        best = found.Item2 > best.Size ? found : best;
    }

    return best;
}

internal static unsafe class Bench
{
    // Bytes this process has read from drives: ri_diskio_bytesread of rusage_info_v2.
    public static long DiskBytesRead()
    {
        var info = stackalloc ulong[64];
        return proc_pid_rusage(Environment.ProcessId, 2, info) == 0 ? (long)info[18] : throw new InvalidOperationException("proc_pid_rusage failed");
    }

    // Writes the files out and takes their pages out of the page cache.
    public static void DropFromMemory(string folder)
    {
        foreach (var path in Directory.GetFiles(folder))
        {
            using var file = File.Open(path, FileMode.Open, FileAccess.ReadWrite);
            file.Flush(flushToDisk: true);
            if (file.Length == 0)
            {
                continue;
            }

            var handle = (int)file.SafeFileHandle.DangerousGetHandle();
            var view = mmap(0, (nuint)file.Length, 1, 1, handle, 0);
            if (view == -1 || msync(view, (nuint)file.Length, 0x12) != 0)
            {
                throw new InvalidOperationException($"{path} stays in memory (error {Marshal.GetLastPInvokeError()})");
            }

            munmap(view, (nuint)file.Length);
        }
    }

    [DllImport("libc")]
    private static extern int proc_pid_rusage(int pid, int flavor, ulong* info);

    [DllImport("libc", SetLastError = true)]
    private static extern nint mmap(nint address, nuint length, int protection, int flags, int file, long offset);

    // 0x12: MS_SYNC | MS_INVALIDATE.
    [DllImport("libc", SetLastError = true)]
    private static extern int msync(nint address, nuint length, int flags);

    [DllImport("libc", SetLastError = true)]
    private static extern int munmap(nint address, nuint length);
}
