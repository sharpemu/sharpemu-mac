// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.FileSystem;
using SharpEmu.HLE.Host.Sandbox;
using SharpEmu.Libs.Tests.FileSystem;
using Xunit;

namespace SharpEmu.Libs.Tests.HLE;

/// <summary>
/// The macOS (Seatbelt) side of the sandbox plan and the SBPL profiles generated from it. The plans are pure; the
/// paths go through realpath, so the expectations are built from resolved paths too.
/// </summary>
public sealed class SandboxPlanMacTests : IDisposable
{
    private readonly string _root;

    public SandboxPlanMacTests()
    {
        var root = Path.Combine(Path.GetTempPath(), $"sharpemu-sandbox-mac-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        _root = SandboxPlan.NormalizeRealPath(root);
    }

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private string Folder(params string[] parts)
    {
        var path = Path.Combine([_root, .. parts]);
        Directory.CreateDirectory(path);
        return path;
    }

    private string GameWithTitle(string folderName, string titleId)
    {
        var sceSys = Folder("games", folderName, "sce_sys");
        File.WriteAllText(Path.Combine(sceSys, "param.json"), "{ \"titleId\": \"" + titleId + "\" }");
        var game = Path.GetDirectoryName(sceSys)!;
        File.WriteAllText(Path.Combine(game, "eboot.bin"), "x");
        return game;
    }

    private static SandboxInputs Inputs(
        string executable, string dataRoot, string? eboot, Dictionary<string, string>? variables = null,
        string[]? runtime = null) =>
        new(executable, dataRoot, eboot, null, [], name => variables?.GetValueOrDefault(name),
            SandboxConfinement.Seatbelt, runtime);

    private static SandboxFolder Find(SandboxPlan plan, string path) =>
        Assert.Single(plan.Folders, folder => string.Equals(folder.Path, path, StringComparison.OrdinalIgnoreCase));

    [Fact]
    public void ASeatbeltPlanPointsTmpdirAtTheSandboxTempFolder()
    {
        var data = Folder("data");
        var plan = SandboxPlan.Build(Inputs(Folder("emulator"), data, null));

        var temp = Path.Combine(data, "user", "sandbox-temp");
        Assert.Equal(temp, plan.TempDirectory);
        Assert.Equal(temp, plan.Environment[SandboxPlan.SeatbeltTempVariable]);
        Assert.False(plan.Environment.ContainsKey("TEMP"));
        Assert.False(plan.Environment.ContainsKey("TMP"));
        Assert.Contains("TMPDIR=", plan.Describe());
    }

    [Fact]
    public void AnArchiveIsGrantedByPathAndMountedUnderTheDataRoot()
    {
        var data = Folder("data");
        var source = GameWithTitle("src", "PPSA00077");
        var archive = Path.Combine(_root, "src.zar");
        ZArchiveWriter.Pack(source, archive);
        var emulator = Folder("emulator");
        var plan = SandboxPlan.Build(Inputs(emulator, data, archive));

        var granted = Find(plan, archive);
        Assert.True(granted.IsFile);
        Assert.True(granted.IsGame);
        Assert.Equal(SandboxAccess.ReadExecute, granted.Access);
        Assert.Empty(plan.InheritedFiles);
        // ZArchiveCache mounts under SharpEmuPaths.UserPath("zar-cache"), not beside the executable (the bundle).
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, Path.Combine(data, "user", "zar-cache")).Access);
        Assert.DoesNotContain(plan.Folders, folder => folder.Path == Path.Combine(emulator, "user", "zar-cache"));
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, Path.Combine(data, "user", "savedata", "PPSA00077")).Access);
    }

    [Fact]
    public void ALinkedGameFolderIsPlannedByItsRealPath()
    {
        var game = GameWithTitle("real-game", "PPSA00010");
        var link = Path.Combine(_root, "linked-game");
        Directory.CreateSymbolicLink(link, game);
        var plan = SandboxPlan.Build(Inputs(Folder("emulator"), Folder("data"), Path.Combine(link, "eboot.bin")));

        Assert.True(Find(plan, game).IsGame);
        Assert.DoesNotContain(plan.Folders, folder => folder.Path.StartsWith(link, StringComparison.Ordinal));
    }

    [Fact]
    public void TheMetalDumpFoldersAreWritableAndTheirOnOffWordsAreNotFolders()
    {
        var msl = Folder("msl");
        var thumbs = Folder("thumbs");
        var plan = SandboxPlan.Build(Inputs(Folder("emulator"), Folder("data"), null, new()
        {
            ["SHARPEMU_SHADER_MSL_DUMP_DIR"] = msl,
            ["SHARPEMU_METAL_V2_FLIP_THUMB_DIR"] = thumbs,
            ["SHARPEMU_SHADER_ANALYSIS_CACHE_PATH"] = "1",
        }));

        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, msl).Access);
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, thumbs).Access);
        Assert.DoesNotContain(plan.Folders, folder => folder.Path.EndsWith(Path.DirectorySeparatorChar + "1", StringComparison.Ordinal));
    }

    [Fact]
    public void OnlyTheLaunchedTitlesGameLogsAreReachableInsideTheLogsFolder()
    {
        var data = Folder("data");
        var game = GameWithTitle("PPSA00001-app", "PPSA00001");
        var plan = SandboxPlan.Build(Inputs(Folder("emulator"), data, Path.Combine(game, "eboot.bin")));

        var logs = Path.Combine(data, "user", "logs");
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, logs).Access);
        Assert.Equal(SandboxAccess.Hidden, Find(plan, Path.Combine(logs, "game_logs")).Access);
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, Path.Combine(logs, "game_logs", "PPSA00001")).Access);
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, Path.Combine(data, "user", "savedata", "PPSA00001")).Access);
        Assert.Equal(SandboxAccess.AttributesOnly, Find(plan, Path.Combine(data, "user", "savedata")).Access);
    }

    [Fact]
    public void TheLogFolderVariableMovesTheLogsAndTheGameLogs()
    {
        var logs = Folder("elsewhere", "logs");
        var game = GameWithTitle("PPSA00002-app", "PPSA00002");
        var plan = SandboxPlan.Build(Inputs(Folder("emulator"), Folder("data"), Path.Combine(game, "eboot.bin"),
            new() { ["SHARPEMU_LOG_DIR"] = logs }));

        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, logs).Access);
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, Path.Combine(logs, "game_logs", "PPSA00002")).Access);
    }

    [Fact]
    public void TheRuntimeAndTheBundleAreReadAndMappable()
    {
        var bundle = Folder("SharpEmu.app");
        var executable = Folder("SharpEmu.app", "Contents", "MacOS");
        var runtime = Folder("dotnet", "shared", "Microsoft.NETCore.App", "10.0.0");
        var plan = SandboxPlan.Build(Inputs(executable, Folder("data"), null, runtime: [runtime]));

        Assert.Equal(SandboxAccess.ReadExecute, Find(plan, bundle).Access);
        Assert.Equal(SandboxAccess.ReadExecute, Find(plan, runtime).Access);
        Assert.DoesNotContain(plan.Folders, folder => folder.Path == executable);
    }

    [Fact]
    public void TheGuestProfileDeniesByDefaultAndOrdersTheHiddenFolderBetweenItsParentAndTheTitle()
    {
        var data = Folder("data");
        var game = GameWithTitle("PPSA00003-app", "PPSA00003");
        var plan = SandboxPlan.Build(Inputs(Folder("emulator"), data, Path.Combine(game, "eboot.bin")));
        var profile = SeatbeltProfile.Build(plan);

        Assert.StartsWith("(version 1)\n(deny default)\n(import \"system.sb\")", profile.Source.ReplaceLineEndings("\n"), StringComparison.Ordinal);
        // Paths travel as parameters only: nothing of the user's folders is spliced into the source.
        Assert.DoesNotContain(_root, profile.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("process-exec", profile.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("process-fork", profile.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("network", profile.Source, StringComparison.Ordinal);

        var text = profile.Describe();
        var logs = Path.Combine(data, "user", "logs");
        var parent = text.IndexOf($"(allow file-read* file-write* (subpath \"{logs}\"))", StringComparison.Ordinal);
        var hidden = text.IndexOf($"(deny file-read* file-write* (subpath \"{Path.Combine(logs, "game_logs")}\"))", StringComparison.Ordinal);
        var title = text.IndexOf($"(allow file-read* file-write* (subpath \"{Path.Combine(logs, "game_logs", "PPSA00003")}\"))", StringComparison.Ordinal);
        Assert.True(parent >= 0 && hidden > parent && title > hidden, text);
        // The game is read, never mapped executable; the emulator's own libraries are.
        Assert.Contains($"(allow file-read* (subpath \"{game}\"))", text, StringComparison.Ordinal);
        Assert.DoesNotContain($"(allow file-map-executable (subpath \"{game}\"))", text, StringComparison.Ordinal);
        Assert.Contains($"(allow file-map-executable (subpath \"{Path.Combine(_root, "emulator")}\"))", text, StringComparison.Ordinal);
    }

    private const string PackageParam =
        """{"titleId":"PPSA01234","applicationCategoryType":0,"contentVersion":"01.000.000"}""";

    private string WritePackage(string relative, Ps5PkgTests.Spec spec)
    {
        var path = Path.Combine(_root, relative);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllBytes(path, Ps5PkgTests.BuildPackage(spec).Bytes);
        return path;
    }

    // Seatbelt cannot hand a file over by handle: the package game, its patch package and its DLC packages are each
    // granted by path (read + map executable), and mounting them needs the archive cache under the data root.
    [Fact]
    public void APackageGameItsPatchPackageAndItsDlcAreGrantedByPath()
    {
        var data = Folder("data");
        var game = WritePackage(Path.Combine("pkgs", "base.pkg"), new Ps5PkgTests.Spec { ParamJson = PackageParam });
        var patch = WritePackage(Path.Combine("pkgs", "patch.pkg"),
            new Ps5PkgTests.Spec { ParamJson = PackageParam.Replace("01.000.000", "01.008.000") });
        var dlc = WritePackage(Path.Combine("pkgs", "dlc", "extra.pkg"), new Ps5PkgTests.Spec
        {
            ContentId = "EP9000-PPSA01234_00-TESTADDONLABEL01",
            ParamJson = """{"titleId":"PPSA01234","localizedParameters":{"defaultLanguage":"en-US","en-US":{"titleName":"Extra"}}}""",
        });
        var unrelated = WritePackage(Path.Combine("pkgs", "other.pkg"), new Ps5PkgTests.Spec
        {
            ContentId = "EP9000-PPSA09999_00-OTHERTITLELABEL1",
            ParamJson = """{"titleId":"PPSA09999"}""",
        });

        var plan = SandboxPlan.Build(Inputs(Folder("emulator"), data, game));

        var image = Find(plan, game);
        Assert.True(image.IsFile);
        Assert.True(image.IsGame);
        Assert.Equal(SandboxAccess.ReadExecute, image.Access);
        foreach (var package in new[] { patch, dlc })
        {
            var granted = Find(plan, package);
            Assert.True(granted.IsFile);
            Assert.Equal(SandboxAccess.ReadExecute, granted.Access);
        }

        Assert.DoesNotContain(plan.Folders, folder => folder.Path == unrelated);
        Assert.DoesNotContain(plan.Folders, folder => folder.Path == Path.Combine(_root, "pkgs"));
        Assert.Empty(plan.InheritedFiles);
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, Path.Combine(data, "user", "zar-cache")).Access);
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, Path.Combine(data, "user", "savedata", "PPSA01234")).Access);
    }

    // A raw exFAT image (#1218) is mounted in place like an archive: granted by path, title id read from inside it.
    [Fact]
    public void AnExfatImageIsGrantedByPathAndKeysTheTitleFolders()
    {
        var data = Folder("data");
        var image = Path.Combine(_root, "game.exfat");
        File.WriteAllBytes(image, DiskImageBuilders.BuildExfat(
            DiskImageBuilders.DirItem("sce_sys",
                DiskImageBuilders.FileItem("param.json", DiskImageBuilders.Utf8("""{"titleId":"PPSA00321"}"""))),
            DiskImageBuilders.FileItem("eboot.bin", [1, 2, 3])));

        var plan = SandboxPlan.Build(Inputs(Folder("emulator"), data, image));

        var granted = Find(plan, image);
        Assert.True(granted.IsFile);
        Assert.True(granted.IsGame);
        Assert.Equal(SandboxAccess.ReadExecute, granted.Access);
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, Path.Combine(data, "user", "zar-cache")).Access);
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, Path.Combine(data, "user", "savedata", "PPSA00321")).Access);
    }

    // A folder patch beside a folder game is granted for reading and named to the child, which cannot list the
    // folders around the game.
    [Fact]
    public void AFolderPatchIsGrantedAndNamedInThePatchVariable()
    {
        var game = Folder("games", "game");
        File.WriteAllText(Path.Combine(Folder("games", "game", "sce_sys"), "param.json"),
            """{"titleId":"PPSA09999","applicationCategoryType":0,"contentVersion":"01.000.000"}""");
        File.WriteAllText(Path.Combine(game, "eboot.bin"), "x");
        var patch = Folder("games", "game-108");
        File.WriteAllText(Path.Combine(Folder("games", "game-108", "sce_sys"), "param.json"),
            """{"titleId":"PPSA09999","applicationCategoryType":0,"contentVersion":"01.008.000"}""");

        var plan = SandboxPlan.Build(Inputs(Folder("emulator"), Folder("data"), Path.Combine(game, "eboot.bin")));

        Assert.Equal(SandboxAccess.ReadExecute, Find(plan, patch).Access);
        Assert.False(Find(plan, patch).IsFile);
        Assert.Equal(patch, plan.Environment[GamePatches.PatchDirectoryVariable]);
    }

    [Fact]
    public void TheHomebrewModuleAndTheTitlesScreenshotFolderAreGranted()
    {
        var data = Folder("data");
        var modules = Folder("data", "modules");
        var module = Path.Combine(modules, "libSceLibcInternal.prx");
        File.WriteAllBytes(module, [0x7F, (byte)'E', (byte)'L', (byte)'F']);
        var game = GameWithTitle("game", "PPSA00042");
        var plan = SandboxPlan.Build(Inputs(Folder("emulator"), data, Path.Combine(game, "eboot.bin")) with
        {
            HomebrewModulePath = module,
        });

        var granted = Find(plan, module);
        Assert.True(granted.IsFile);
        Assert.Equal(SandboxAccess.ReadExecute, granted.Access);
        Assert.DoesNotContain(plan.Folders, folder => folder.Path == modules);
        // Screenshots.Write saves under user/screenshots/<title>; only the launched title's folder is writable.
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, Path.Combine(data, "user", "screenshots", "PPSA00042")).Access);
        Assert.DoesNotContain(plan.Folders, folder => folder.Path == Path.Combine(data, "user", "screenshots"));

        // A module path that does not exist grants nothing.
        var missing = SandboxPlan.Build(Inputs(Folder("emulator"), data, Path.Combine(game, "eboot.bin")) with
        {
            HomebrewModulePath = Path.Combine(modules, "missing.prx"),
        });
        Assert.DoesNotContain(missing.Folders, folder => folder.Path.StartsWith(modules, StringComparison.Ordinal));
    }

    [Fact]
    public void TheProfileReachesMetalAndTheWindowButNoOtherProgram()
    {
        var game = GameWithTitle("PPSA00004-app", "PPSA00004");
        var metal = Folder("cache", "com.apple.metalfe");
        var plan = SandboxPlan.Build(
            Inputs(Folder("emulator"), Folder("data"), Path.Combine(game, "eboot.bin")) with { MetalCacheDirectories = [metal] });
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, metal).Access);

        var text = SeatbeltProfile.Build(plan).Describe();
        Assert.Contains("(system-graphics)", text, StringComparison.Ordinal);
        Assert.Contains("com.apple.MTLCompilerService", text, StringComparison.Ordinal);
        Assert.Contains("com.apple.windowserver.active", text, StringComparison.Ordinal);
        Assert.Contains($"(allow file-issue-extension (subpath \"{metal}\"))", text, StringComparison.Ordinal);
        // Only what Metal's compiler service works on may be handed to another process.
        var cache = Path.Combine(_root, "data", "user", "pipeline_cache", "PPSA00004");
        Assert.Equal(
            new[] { metal, cache }.Order(StringComparer.Ordinal),
            text.Split('\n').Where(line => line.StartsWith("(allow file-issue-extension", StringComparison.Ordinal))
                .Select(line => line.Split('"')[1]).Order(StringComparer.Ordinal));
        // system-graphics grants LaunchServices' database, with which a process can open any program: taken back after it.
        Assert.True(text.IndexOf("(deny mach-lookup (global-name-prefix \"com.apple.lsd.\") (global-name \"com.apple.runningboard\"))", StringComparison.Ordinal) >
            text.IndexOf("(system-graphics)", StringComparison.Ordinal), text);
        foreach (var refused in new[] { "network", "process-exec", "process-fork", "(allow lsopen", "appleevent", "pasteboard", "launchservicesd" })
        {
            Assert.DoesNotContain(refused, text, StringComparison.Ordinal);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void APipelineCacheInsideAnotherWritableFolderStaysOneMetalCanUse(bool cacheFirst)
    {
        var data = Folder("data");
        var game = GameWithTitle("PPSA00006-app", "PPSA00006");
        var outer = Folder("caches");
        var variables = new Dictionary<string, string>
        {
            [cacheFirst ? "SHARPEMU_VK_PIPELINE_CACHE_PATH" : "SHARPEMU_SHADER_ANALYSIS_CACHE_PATH"] =
                cacheFirst ? Path.Combine(outer, "inner", "cache.bin") : outer,
            [cacheFirst ? "SHARPEMU_LOG_DIR" : "SHARPEMU_VK_PIPELINE_CACHE_PATH"] =
                cacheFirst ? Folder("elsewhere") : Path.Combine(outer, "inner", "cache.bin"),
        };
        var plan = SandboxPlan.Build(new SandboxInputs(
            Folder("emulator"), data, Path.Combine(game, "eboot.bin"), cacheFirst ? Path.Combine(outer, "game.log") : null, [],
            name => variables.GetValueOrDefault(name), SandboxConfinement.Seatbelt));
        Assert.True(Find(plan, outer).IsMetalCache);
        Assert.DoesNotContain(plan.Folders, folder => folder.Path == Path.Combine(outer, "inner"));
    }

    [Fact]
    public void AnAppBundleFindsMetalsCachesInItsOwnFolder()
    {
        Assert.Equal(
            ["/c/org.example.app/com.apple.metalfe", "/c/org.example.app/com.apple.gpuarchiver", "/c/org.example.app/com.apple.metal"],
            SeatbeltSandbox.MetalCacheDirectories("/c", "org.example.app"));
        Assert.Equal(
            ["/c/com.apple.metalfe", "/c/com.apple.gpuarchiver", "/c/com.apple.metal"],
            SeatbeltSandbox.MetalCacheDirectories("/c", null));
    }

    [Fact]
    public void TheFilesOfTheTestHarnessAreReachableAndNothingBesideThem()
    {
        var game = GameWithTitle("PPSA00007-app", "PPSA00007");
        var run = Folder("run");
        var keys = Path.Combine(run, "keys.state");
        var times = Path.Combine(run, "frame-times.txt");
        File.WriteAllText(keys, "");
        var variables = new Dictionary<string, string> { ["SHARPEMU_INPUT_FILE"] = keys, ["SHARPEMU_FRAME_TIMES"] = times };
        var plan = SandboxPlan.Build(new SandboxInputs(
            Folder("emulator"), Folder("data"), Path.Combine(game, "eboot.bin"), null, [],
            name => variables.GetValueOrDefault(name), SandboxConfinement.Seatbelt));

        var text = SeatbeltProfile.Build(plan).Describe();
        Assert.Contains($"(allow file-read* (literal \"{keys}\"))", text, StringComparison.Ordinal);
        Assert.DoesNotContain($"(allow file-map-executable (literal \"{keys}\"))", text, StringComparison.Ordinal);
        Assert.Contains($"(allow file-read* file-write* (literal \"{times}\"))", text, StringComparison.Ordinal);
        Assert.DoesNotContain(plan.Folders, folder => folder.Path == run);
    }

    private string ChannelFile(string data)
    {
        var path = Path.Combine(Folder("data", "user", "input-channel"), "4242-0123456789abcdef0123456789abcdef.bin");
        File.WriteAllBytes(path, new byte[16]);
        return path;
    }

    [Fact]
    public void TheInputChannelFileIsReadableAndNothingElseOfItsFolder()
    {
        var data = Folder("data");
        var game = GameWithTitle("PPSA00005-app", "PPSA00005");
        var channel = ChannelFile(data);
        var variables = new Dictionary<string, string> { [SandboxPlan.InputChannelVariable] = channel };
        var plan = SandboxPlan.Build(Inputs(Folder("emulator"), data, Path.Combine(game, "eboot.bin"), variables));

        var granted = Find(plan, channel);
        Assert.True(granted.IsFile);
        Assert.True(granted.IsData);
        Assert.Equal(SandboxAccess.ReadExecute, granted.Access);
        Assert.DoesNotContain(plan.Folders, folder => folder.Path == Path.GetDirectoryName(channel));

        var text = SeatbeltProfile.Build(plan).Describe();
        Assert.Contains($"(allow file-read* (literal \"{channel}\"))", text, StringComparison.Ordinal);
        Assert.DoesNotContain($"file-map-executable (literal \"{channel}\")", text, StringComparison.Ordinal);
        Assert.DoesNotContain($"file-write* (literal \"{channel}\")", text, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("elsewhere")]
    [InlineData("missing")]
    [InlineData("not-bin")]
    public void AnInputChannelVariableOutsideTheChannelFolderGrantsNothing(string kind)
    {
        var data = Folder("data");
        var game = GameWithTitle("PPSA00006-app", "PPSA00006");
        var path = kind switch
        {
            "elsewhere" => Path.Combine(Folder("secrets"), "4242-x.bin"),
            "missing" => Path.Combine(Folder("data", "user", "input-channel"), "4242-gone.bin"),
            _ => Path.Combine(Folder("data", "user", "input-channel"), "4242-x.json"),
        };
        if (kind != "missing")
        {
            File.WriteAllText(path, "x");
        }

        var plan = SandboxPlan.Build(Inputs(
            Folder("emulator"), data, Path.Combine(game, "eboot.bin"),
            new Dictionary<string, string> { [SandboxPlan.InputChannelVariable] = path }));

        Assert.DoesNotContain(plan.Folders, folder => folder.Path == path);
        Assert.Contains(plan.Warnings, warning => warning.Contains(SandboxPlan.InputChannelVariable, StringComparison.Ordinal));
    }
}
