// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.FileSystem;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.Tests.Cpu;
using SharpEmu.Logging;
using HLEPkg = SharpEmu.HLE.FileSystem.Pkg;
using Xunit;

namespace SharpEmu.Libs.Tests.FileSystem;

// Mounts the process-wide App0Archive and replaces through the overlay: serialised with the other tests that do.
[Collection("App0FileOverlay")]
public sealed class App0ArchiveTests : IDisposable
{
    private readonly string _directory = Directory.CreateTempSubdirectory("sharpemu-app0-").FullName;
    private readonly string _root;

    public App0ArchiveTests()
    {
        var archivePath = Path.Combine(_directory, "game.zar");
        File.WriteAllBytes(archivePath, ZArchiveTestWriter.Build(
        [
            ("eboot.bin", Bytes(100_000, 1)),
            ("sce_sys/param.json", Bytes(500, 2)),
            ("data/movies/intro.bk2", Bytes(80_000, 3)),
            ("data/level.bin", Bytes(3_000, 4)),
        ]));
        _root = Path.Combine(_directory, "cache");
        Directory.CreateDirectory(_root);
        App0Archive.Mount(ZArchive.Open(archivePath)!, _root);
    }

    public void Dispose()
    {
        App0Archive.Unmount();
        Directory.Delete(_directory, recursive: true);
    }

    private static byte[] Bytes(int length, int seed)
    {
        var bytes = new byte[length];
        for (var index = 0; index < length; index++)
        {
            bytes[index] = (byte)(index * 13 + seed);
        }

        return bytes;
    }

    // An archive whose first block, all of damaged.bin, no longer decompresses; intact.bin is in the second.
    private string MountDamagedArchive()
    {
        App0Archive.Unmount();
        var archivePath = Path.Combine(_directory, "damaged.zar");
        var archive = ZArchiveTestWriter.Build([("damaged.bin", Bytes(ZArchive.BlockSize, 5)), ("intact.bin", Bytes(3_000, 6))]);
        archive.AsSpan(0, 16).Fill(0xFF);
        File.WriteAllBytes(archivePath, archive);
        var root = Path.Combine(_directory, "damaged-cache");
        Directory.CreateDirectory(root);
        App0Archive.Mount(ZArchive.Open(archivePath)!, root);
        return root;
    }

    [Fact]
    public void ADamagedBlockIsAnInputOutputErrorOfTheRead()
    {
        var root = MountDamagedArchive();
        var buffer = new byte[256];
        using (var damaged = App0Archive.OpenRead(Path.Combine(root, "damaged.bin"))!)
        {
            var exception = Assert.Throws<IOException>(() => damaged.Read(buffer));
            Assert.IsType<InvalidDataException>(exception.InnerException);
            Assert.Contains("damaged.bin", exception.Message);
        }

        using (var intact = App0Archive.OpenRead(Path.Combine(root, "intact.bin"))!)
        {
            Assert.Equal(buffer.Length, intact.Read(buffer));
            Assert.Equal(Bytes(3_000, 6)[..buffer.Length], buffer);
        }
    }

    // In a process of its own: an exception that leaves the asynchronous reader's thread ends the process.
    [Fact]
    public async Task AnAsynchronousReadOfADamagedBlockFailsWithEioAndTheProcessGoesOn()
    {
        if (Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.WorkerEnvironmentVariable) != "1")
        {
            var result = await Gen5NativeReturnSmokeTests.RunIsolatedWorker(
                typeof(App0ArchiveTests), nameof(AnAsynchronousReadOfADamagedBlockFailsWithEioAndTheProcessGoesOn));
            Assert.True(result.Completed && result.ExitCode == 0, result.Output);
            return;
        }

        const ulong memoryBase = 0x10000, path = memoryBase + 0x40, request = memoryBase + 0x100, id = memoryBase + 0x200,
            state = memoryBase + 0x300, completion = memoryBase + 0x400, data = memoryBase + 0x800;
        const long eio = unchecked((int)0x80020005);
        KernelMemoryCompatExports.RegisterGuestPathMount("/damaged", MountDamagedArchive());
        var memory = new FakeCpuMemory(memoryBase, 0x4000);
        var context = new CpuContext(memory, Generation.Gen5);
        memory.WriteCString(path, "/damaged/damaged.bin");
        context[CpuRegister.Rdi] = path;
        Assert.Equal((int)OrbisGen2Result.ORBIS_GEN2_OK, KernelExports.KernelOpen(context));
        var command = new byte[40];
        BitConverter.TryWriteBytes(command.AsSpan(8), 256UL);
        BitConverter.TryWriteBytes(command.AsSpan(16), data);
        BitConverter.TryWriteBytes(command.AsSpan(24), completion);
        BitConverter.TryWriteBytes(command.AsSpan(32), (int)context[CpuRegister.Rax]);
        Assert.True(memory.TryWrite(request, command));
        (context[CpuRegister.Rdi], context[CpuRegister.Rsi], context[CpuRegister.Rdx], context[CpuRegister.Rcx]) = (request, 1, 0, id);
        Assert.Equal(0, KernelMemoryCompatExports.KernelAioSubmitReadCommands(context));

        var identifier = new byte[4];
        Assert.True(memory.TryRead(id, identifier));
        (context[CpuRegister.Rdi], context[CpuRegister.Rsi], context[CpuRegister.Rdx]) = (BitConverter.ToUInt32(identifier), state, 0);
        Assert.Equal(0, KernelMemoryCompatExports.KernelAioWaitRequest(context));
        var value = new byte[8];
        Assert.True(memory.TryRead(completion, value));
        Assert.Equal(eio, BitConverter.ToInt64(value));
    }

    [Fact]
    public void HostPathsUnderTheMountResolveInTheArchive()
    {
        Assert.True(App0Archive.TryGetFile(Path.Combine(_root, "DATA", "level.bin"), out var size));
        Assert.Equal(3_000UL, size);
        Assert.True(App0Archive.IsDirectory(Path.Combine(_root, "data", "movies")));
        Assert.True(App0Archive.IsDirectory(_root));
        Assert.False(App0Archive.Exists(Path.Combine(_root, "data", "missing.bin")));
        Assert.False(App0Archive.Exists(Path.Combine(_directory, "data", "level.bin")));
        Assert.False(App0Archive.Exists(_root + "-other" + Path.DirectorySeparatorChar + "eboot.bin"));
    }

    [Fact]
    public void ArchiveMountProtectsMissingFilesThroughWritableAliases()
    {
        const string alias = "/archivetest";
        KernelMemoryCompatExports.RegisterGuestPathMount(alias, _root);
        try
        {
            var missing = alias + "/new.bin";
            Assert.True(KernelMemoryCompatExports.IsReadOnlyGuestMutationPath(missing));
            Assert.True(KernelMemoryCompatExports.IsReadOnlyGuestMutationPath(alias + "/eboot.bin"));
            App0Archive.Unmount();
            Assert.False(KernelMemoryCompatExports.IsReadOnlyGuestMutationPath(missing));
        }
        finally
        {
            KernelMemoryCompatExports.UnregisterGuestPathMount(alias);
        }
    }

    [Fact]
    public void AStreamSeeksAndReadsLikeAFile()
    {
        using var stream = App0Archive.OpenRead(Path.Combine(_root, "data", "movies", "intro.bk2"))!;
        var expected = Bytes(80_000, 3);

        Assert.Equal(expected.Length, stream.Length);
        stream.Seek(-1_000, SeekOrigin.End);
        var tail = new byte[4_000];
        Assert.Equal(1_000, stream.Read(tail));
        Assert.Equal(expected.AsSpan(79_000).ToArray(), tail.AsSpan(0, 1_000).ToArray());
        Assert.Equal(0, stream.Read(tail));

        var window = new byte[10_000];
        Assert.Equal(window.Length, stream.ReadAt(window, 60_000));
        Assert.Equal(expected.AsSpan(60_000, window.Length).ToArray(), window);
        Assert.Equal(expected.Length, stream.Position);
        Assert.Throws<NotSupportedException>(() => stream.Write(window, 0, 1));
    }

    [Fact]
    public void ExtractionWritesOneFileAndListingsShowTheArchive()
    {
        var movie = Path.Combine(_root, "data", "movies", "intro.bk2");
        Assert.True(App0Archive.Extract(movie));
        Assert.Equal(Bytes(80_000, 3), File.ReadAllBytes(movie));
        Assert.False(File.Exists(Path.Combine(_root, "data", "level.bin")));
        Assert.False(App0Archive.Extract(Path.Combine(_root, "data", "missing.bin")));

        App0Archive.ExtractDirectory("sce_sys");
        Assert.Equal(Bytes(500, 2), File.ReadAllBytes(Path.Combine(_root, "sce_sys", "param.json")));

        var names = App0Archive.List(_root).Select(entry => entry.Name).Order(StringComparer.OrdinalIgnoreCase);
        Assert.Equal(["data", "eboot.bin", "sce_sys"], names);
    }

    [Fact]
    public void RecursiveListingsJoinTheDiskAndTheArchive()
    {
        File.WriteAllBytes(Path.Combine(_root, "local.bk2"), [1]);

        var movies = App0Archive.EnumerateFilesRecursive(_root, "*.bk2")
            .Select(path => Path.GetRelativePath(_root, path).Replace('\\', '/'))
            .Order(StringComparer.OrdinalIgnoreCase);

        Assert.Equal(["data/movies/intro.bk2", "local.bk2"], movies);
        Assert.Equal(
            ["data/level.bin", "data/movies/intro.bk2", "eboot.bin", "sce_sys/param.json"],
            App0Archive.ListAllFiles().Order(StringComparer.OrdinalIgnoreCase));
    }

    [Fact]
    public void AReadOpenPrefersTheDiskAndFallsBackToTheArchive()
    {
        var level = Path.Combine(_root, "data", "level.bin");
        using (var archived = App0Archive.OpenReadOrFile(level))
        {
            Assert.IsType<ZArchiveFileStream>(archived);
            Assert.Equal(3_000, archived.Length);
        }

        Directory.CreateDirectory(Path.GetDirectoryName(level)!);
        File.WriteAllBytes(level, [9, 9]);
        using (var onDisk = App0Archive.OpenReadOrFile(level))
        {
            Assert.IsType<FileStream>(onDisk);
            Assert.Equal(2, onDisk.Length);
        }
    }

    [Fact]
    public void AnEntryLookupAnswersFilesDirectoriesAndReplacedContent()
    {
        Assert.True(App0Archive.TryGetEntry(Path.Combine(_root, "data", "level.bin"), out var isDirectory, out var size));
        Assert.False(isDirectory);
        Assert.Equal(3_000UL, size);
        Assert.True(App0Archive.TryGetEntry(Path.Combine(_root, "data", "movies"), out isDirectory, out _));
        Assert.True(isDirectory);
        Assert.False(App0Archive.TryGetEntry(Path.Combine(_root, "data", "missing.bin"), out _, out _));

        // The overlay is process-wide; the entry is keyed by this test's own temporary path.
        var replaced = Path.Combine(_root, "sce_sys", "param.json");
        App0FileOverlay.Replace(replaced, [1, 2, 3], "test");
        Assert.True(App0Archive.TryGetEntry(replaced, out _, out size));
        Assert.Equal(3UL, size);
        Assert.True(App0Archive.TryGetFile(replaced, out size));
        Assert.Equal(3UL, size);
    }

    [Fact]
    public void TheKernelSizesArchivedPathsWithoutThemOnDisk()
    {
        var level = Path.Combine(_root, "data", "level.bin");
        Assert.True(KernelMemoryCompatExports.TryGetAprFileSize(level, out var size));
        Assert.Equal(3_000UL, size);
        // Cached: the same answer for a repeated query.
        Assert.True(KernelMemoryCompatExports.TryGetAprFileSize(level, out size));
        Assert.Equal(3_000UL, size);
        Assert.True(KernelMemoryCompatExports.TryGetAprFileSize(Path.Combine(_root, "DATA", "Movies"), out size));
        Assert.Equal(65536UL, size);
        Assert.False(KernelMemoryCompatExports.TryGetAprFileSize(Path.Combine(_root, "data", "missing.bin"), out _));

        // An extracted file is the archive's, so either source gives the same size.
        var eboot = Path.Combine(_root, "eboot.bin");
        Assert.True(App0Archive.Extract(eboot));
        Assert.True(KernelMemoryCompatExports.TryGetAprFileSize(eboot, out size));
        Assert.Equal(100_000UL, size);

        // A file only on disk still comes from the host.
        var local = Path.Combine(_root, "local.bin");
        File.WriteAllBytes(local, new byte[42]);
        Assert.True(KernelMemoryCompatExports.TryGetAprFileSize(local, out size));
        Assert.Equal(42UL, size);
    }

    [Fact]
    public void TheCacheLivesInTheDataRootByDefault()
    {
        Assert.Equal(
            Path.Combine(SharpEmuPaths.UserPath("zar-cache"), "game"),
            ZArchiveCache.GetCacheRoot(Path.Combine(_directory, "game.zar")));
    }

    [Fact]
    public void ExtractionLeavesNoTemporaryFileBehind()
    {
        var movie = Path.Combine(_root, "data", "movies", "intro.bk2");
        Assert.True(App0Archive.Extract(movie));

        Assert.Equal(["intro.bk2"], Directory.GetFiles(Path.GetDirectoryName(movie)!).Select(Path.GetFileName));
    }

    [Fact]
    public void TheCacheKeepsItsFilesUntilTheArchiveChanges()
    {
        var cacheParent = Path.Combine(_directory, "caches");
        var archivePath = Path.Combine(_directory, "game.zar");

        var cacheRoot = ZArchiveCache.ExtractMetadata(archivePath, cacheParent)!;
        Assert.Equal(Path.Combine(cacheParent, "game"), cacheRoot);
        Assert.Equal(Bytes(500, 2), File.ReadAllBytes(Path.Combine(cacheRoot, "sce_sys", "param.json")));

        var kept = Path.Combine(cacheRoot, "kept.bin");
        File.WriteAllBytes(kept, [1]);
        ZArchiveCache.Prepare(archivePath, cacheParent);
        Assert.True(File.Exists(kept));

        File.SetLastWriteTimeUtc(archivePath, DateTime.UtcNow.AddMinutes(5));
        ZArchiveCache.Prepare(archivePath, cacheParent);
        Assert.False(File.Exists(kept));

        var plain = Path.Combine(_directory, "plain.zar");
        File.WriteAllBytes(plain, Bytes(4096, 5));
        Assert.Null(ZArchiveCache.ExtractMetadata(plain, cacheParent));
    }

    [Fact]
    public void ACacheWrittenByAnOlderFormatStartsOver()
    {
        var cacheParent = Path.Combine(_directory, "caches");
        var archivePath = Path.Combine(_directory, "game.zar");
        var cacheRoot = ZArchiveCache.GetCacheRoot(archivePath, cacheParent);
        Directory.CreateDirectory(Path.Combine(cacheRoot, "sce_sys"));
        var stale = Path.Combine(cacheRoot, "sce_sys", "npbind.dat");
        File.WriteAllBytes(stale, [1, 2, 3]);
        var archive = new FileInfo(archivePath);
        File.WriteAllText(Path.Combine(cacheRoot, ".sharpemu-archive"), $"{archive.FullName}|{archive.Length}|{archive.LastWriteTimeUtc.Ticks}");

        Assert.Equal(cacheRoot, ZArchiveCache.Prepare(archivePath, cacheParent));
        Assert.False(File.Exists(stale));

        Directory.CreateDirectory(Path.Combine(cacheRoot, "sce_sys"));
        File.WriteAllBytes(stale, [1, 2, 3]);
        ZArchiveCache.Prepare(archivePath, cacheParent);
        Assert.True(File.Exists(stale));
    }

    [Fact]
    public void APackageMountedAsApp0ServesTheSameFilesAsItsInstall()
    {
        var (bytes, files) = Ps5PkgTests.BuildSamplePackage();
        var packagePath = Path.Combine(_directory, "game.pkg");
        File.WriteAllBytes(packagePath, bytes);
        var root = Path.Combine(_directory, "pkgcache");
        Directory.CreateDirectory(root);
        App0Archive.Mount(HLEPkg.Ps5PackageSource.Open(packagePath), root);

        Assert.True(App0Archive.IsMounted);
        Assert.Equal(files.Keys.Order(StringComparer.Ordinal), App0Archive.ListAllFiles().Order(StringComparer.Ordinal));
        foreach (var (name, expected) in files)
        {
            var host = Path.Combine(root, name.Replace('/', Path.DirectorySeparatorChar));
            Assert.True(App0Archive.TryGetFile(host, out var size), name);
            Assert.Equal((ulong)expected.Length, size);
            using var stream = App0Archive.OpenRead(host)!;
            var read = new byte[expected.Length];
            stream.ReadExactly(read);
            Assert.True(expected.AsSpan().SequenceEqual(read), name);
        }

        Assert.True(App0Archive.IsDirectory(Path.Combine(root, "assets")));
        Assert.Contains(App0Archive.List(Path.Combine(root, "assets")), entry => entry.Name == "sub" && entry.IsDirectory);

        var extracted = Path.Combine(root, "eboot.bin");
        Assert.True(App0Archive.Extract(extracted));
        Assert.True(files["eboot.bin"].AsSpan().SequenceEqual(File.ReadAllBytes(extracted)));
    }
}
