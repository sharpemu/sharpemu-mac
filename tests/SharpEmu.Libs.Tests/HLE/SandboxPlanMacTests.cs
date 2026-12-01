// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.FileSystem;
using SharpEmu.HLE.Host.Sandbox;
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
        var profile = SeatbeltProfile.Build(plan, SeatbeltRole.Guest);

        Assert.StartsWith("(version 1)\n(deny default)\n(import \"system.sb\")", profile.Source.ReplaceLineEndings("\n"), StringComparison.Ordinal);
        // Paths travel as parameters only: nothing of the user's folders is spliced into the source.
        Assert.DoesNotContain(_root, profile.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("process-exec", profile.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("process-fork", profile.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("network", profile.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("file-issue-extension", profile.Source, StringComparison.Ordinal);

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

    [Fact]
    public void TheGpuHostPlanHasNoGameFilesOrSavesAndItsProfileHasTheGraphicsRules()
    {
        var data = Folder("data");
        var host = Folder("osx-arm64");
        var metal = Folder("cache", "com.apple.metalfe");
        var plan = SandboxPlan.BuildGpuHost(
            new SandboxInputs(host, data, null, null, [], _ => null, SandboxConfinement.Seatbelt), "PPSA00004", [metal]);

        Assert.Equal(SandboxAccess.ReadExecute, Find(plan, host).Access);
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, Path.Combine(data, "user", "pipeline_cache", "PPSA00004")).Access);
        Assert.Equal(SandboxAccess.ReadWrite, Find(plan, metal).Access);
        Assert.DoesNotContain(plan.Folders, folder => folder.IsGame);
        Assert.DoesNotContain(plan.Folders, folder => folder.Path.Contains("savedata", StringComparison.Ordinal));

        var profile = SeatbeltProfile.Build(plan, SeatbeltRole.GpuHost);
        Assert.Contains("(system-graphics)", profile.Source, StringComparison.Ordinal);
        Assert.Contains("com.apple.MTLCompilerService", profile.Source, StringComparison.Ordinal);
        Assert.Contains("file-issue-extension", profile.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("network", profile.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("process-exec", profile.Source, StringComparison.Ordinal);
    }
}
