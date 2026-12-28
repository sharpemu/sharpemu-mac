// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using SharpEmu.HLE.FileSystem;

namespace SharpEmu.HLE.Host.Sandbox;

public enum SandboxAccess
{
    ReadExecute,
    ReadWrite,
    /// <summary>
    /// Read attributes of this one folder, nothing below it and no listing. It makes a folder that only holds
    /// granted subfolders (user/savedata) answer "exists" instead of "access denied" when the runtime creates it.
    /// </summary>
    AttributesOnly = -1,
    /// <summary>
    /// Nothing at or below this folder, although a folder above it is granted; entries the plan lists inside it are
    /// reachable again. Seatbelt plans only (its rules are ordered, the last match wins): the fork keeps every title's
    /// devkit mounts under the writable logs folder, and this keeps the other titles' ones out of reach.
    /// </summary>
    Hidden = -2,
}

/// <summary>
/// How the plan is enforced. An AppContainer (Windows) is granted per object through access control entries and gets
/// the game archive as an inherited handle; Seatbelt (macOS) matches resolved paths, so the plan names real paths,
/// grants the archive by path and points <c>TMPDIR</c> at the sandbox temp folder.
/// </summary>
public enum SandboxConfinement
{
    AppContainer,
    Seatbelt,
}

/// <summary>One path the sandboxed emulator may touch and how. A file entry covers that file alone.</summary>
/// <param name="IsData">A data file read in place (never mapped executable), such as the live input-settings channel.</param>
public sealed record SandboxFolder(
    string Path, SandboxAccess Access, string Purpose, bool IsFile = false, bool IsGame = false, bool IsData = false)
{
    public string Describe() =>
        $"{Label(Access)} {Path} ({Purpose})";

    private static string Label(SandboxAccess access) => access switch
    {
        SandboxAccess.ReadWrite => "RW+Low",
        SandboxAccess.AttributesOnly => "attrs",
        SandboxAccess.Hidden => "hidden",
        _ => "RX",
    };
}

/// <summary>What the launcher knows about this launch; the plan is derived from it alone.</summary>
/// <param name="ExecutableDirectory">The folder of the emulator executable the child starts.</param>
/// <param name="DataRoot">The user data root (SharpEmuPaths.DataRoot) the parent resolved.</param>
/// <param name="EbootPath">The game's eboot.bin (or .zar archive), when known.</param>
/// <param name="LogFilePath">The log file the child mirrors its console into, when it opens one.</param>
/// <param name="Arguments">The child's command line, searched for the GNM session file.</param>
/// <param name="GetVariable">Reads the environment variables the child will inherit.</param>
/// <param name="Confinement">The mechanism that enforces the plan.</param>
/// <param name="RuntimeDirectories">
/// Folders of the .NET runtime the process loads from when it is not inside the emulator folder (a framework-dependent
/// development build). Read and execute.
/// </param>
public sealed record SandboxInputs(
    string ExecutableDirectory,
    string DataRoot,
    string? EbootPath,
    string? LogFilePath,
    IReadOnlyList<string> Arguments,
    Func<string, string?> GetVariable,
    SandboxConfinement Confinement = SandboxConfinement.AppContainer,
    IReadOnlyList<string>? RuntimeDirectories = null)
{
    public string? HomebrewModulePath { get; init; }
}

/// <summary>
/// The folders an AppContainer child gets and the environment that makes it use exactly those folders. Inside the
/// container the user's profile folders (AppData, Documents, Temp) are not reachable, so every path the emulator
/// writes is resolved by the parent and handed over explicitly. <see cref="InheritedFiles"/> are files the child
/// cannot be granted (an exFAT drive has no ACLs) or needs no grant for: the parent opens them and passes the handles.
/// </summary>
public sealed record SandboxPlan(
    IReadOnlyList<SandboxFolder> Folders,
    IReadOnlyDictionary<string, string> Environment,
    string TempDirectory,
    IReadOnlyList<string> Warnings,
    IReadOnlyList<string> InheritedFiles)
{
    public const string UserDirectoryVariable = "SHARPEMU_USER_DIR";

    // Variables naming a folder the emulator writes when set, with what each one is for.
    private static readonly (string Name, string Purpose)[] WritableDirectoryVariables =
    [
        ("SHARPEMU_SAVEDATA_DIR", "save data"),
        ("SHARPEMU_TEMP0_DIR", "/temp0"),
        ("SHARPEMU_DOWNLOAD0_DIR", "/download0"),
        ("SHARPEMU_HOSTAPP_DIR", "/hostapp"),
        ("SHARPEMU_HOST_DIR", "/host"),
        ("SHARPEMU_DEVLOG_APP_DIR", "/devlog/app"),
        ("SHARPEMU_SHADER_ANALYSIS_CACHE_PATH", "shader analysis cache"),
        ("SHARPEMU_AMPR_INDEX_CACHE", "APR index cache"),
        ("__GL_SHADER_DISK_CACHE_PATH", "driver shader cache"),
        ("SHARPEMU_SHADER_MSL_DUMP_DIR", "MSL dumps"),
        ("SHARPEMU_METAL_V2_FLIP_THUMB_DIR", "flip thumbnails"),
    ];

    /// <summary>The folder named by <c>TMPDIR</c> (Seatbelt) or <c>TEMP</c>/<c>TMP</c> (AppContainer).</summary>
    public const string SeatbeltTempVariable = "TMPDIR";

    /// <summary>The live input-settings channel file the launcher made for this game (InputSettingsFileChannel in
    /// SharpEmu.Libs, which this assembly does not reference: the two names must stay equal).</summary>
    public const string InputChannelVariable = "SHARPEMU_INPUT_CHANNEL_FILE";

    /// <summary>
    /// The launch error when the game the launcher was given does not exist, else null. Without it a missing .zar would
    /// be planned as a game folder and fail later on the volume check with a message about the drive.
    /// </summary>
    public static string? FindMissingGame(SandboxInputs inputs)
    {
        if (string.IsNullOrWhiteSpace(inputs.EbootPath))
        {
            return null;
        }

        var ebootPath = System.IO.Path.GetFullPath(inputs.EbootPath);
        return File.Exists(ebootPath) || Directory.Exists(ebootPath) ? null : $"Game file not found: {ebootPath}";
    }

    public static SandboxPlan Build(SandboxInputs inputs)
    {
        var seatbelt = inputs.Confinement == SandboxConfinement.Seatbelt;
        // Seatbelt compares the resolved path of the file being opened, so every planned path is resolved first
        // (/tmp is /private/tmp, a games folder may be a link to another volume).
        Func<string, string> normalize = seatbelt ? NormalizeRealPath : Normalize;
        var executableDirectory = normalize(inputs.ExecutableDirectory);
        var dataRoot = normalize(inputs.DataRoot);
        var userDirectory = System.IO.Path.Combine(dataRoot, "user");
        var tempDirectory = System.IO.Path.Combine(userDirectory, "sandbox-temp");
        var builder = new Builder();
        var environment = new SortedDictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        var inheritedFiles = new List<string>();
        builder.Add(executableDirectory, SandboxAccess.ReadExecute, "emulator folder");
        if (seatbelt)
        {
            // Inside SharpEmu.app the executable folder is Contents/MacOS: the bundle's resources and frameworks are
            // read too. A framework-dependent build loads the runtime from the dotnet folder.
            if (FindBundleRoot(executableDirectory) is { } bundle)
            {
                builder.Add(bundle, SandboxAccess.ReadExecute, "app bundle");
            }

            foreach (var runtime in inputs.RuntimeDirectories ?? [])
            {
                if (!string.IsNullOrWhiteSpace(runtime))
                {
                    builder.Add(normalize(runtime), SandboxAccess.ReadExecute, ".NET runtime");
                }
            }
        }

        var game = AddGame(builder, inputs, normalize, inheritedFiles, environment);
        if (inputs.HomebrewModulePath is { } modulePath && File.Exists(modulePath))
        {
            builder.Add(normalize(modulePath), SandboxAccess.ReadExecute, "homebrew runtime library", isFile: true);
        }

        // Everything the emulator keeps (settings read, saves, caches, logs, mods, temp) lives under user/. The data
        // root itself is not granted: it may be the emulator folder (read-only here) or a folder of the user's own.
        // The folders keyed by title id are granted for the launched game only, so a game cannot read or damage the
        // saves of another one; without a title id the whole folder is granted, as before.
        var userWarnings = new List<string>();
        AddUserFolders(builder, inputs, userDirectory, game, userWarnings, normalize);
        AddInputChannel(builder, inputs, userDirectory, normalize, userWarnings);
        if (!string.Equals(dataRoot, executableDirectory, StringComparison.OrdinalIgnoreCase) &&
            System.IO.Path.Combine(dataRoot, "gui-settings.json") is { } settingsFile && File.Exists(settingsFile))
        {
            builder.Add(settingsFile, SandboxAccess.ReadExecute, "launcher settings", isFile: true);
        }

        foreach (var (name, purpose) in WritableDirectoryVariables)
        {
            var value = inputs.GetVariable(name)?.Trim();
            // The dump switches also take on/off words, which name no folder (on means a folder under logs).
            if (!string.IsNullOrWhiteSpace(value) && value is not ("0" or "1") &&
                !value.Equals("true", StringComparison.OrdinalIgnoreCase) && !value.Equals("false", StringComparison.OrdinalIgnoreCase) &&
                !value.Equals("on", StringComparison.OrdinalIgnoreCase) && !value.Equals("off", StringComparison.OrdinalIgnoreCase))
            {
                builder.Add(normalize(value), SandboxAccess.ReadWrite, $"{name}: {purpose}");
            }
        }

        // The pipeline cache variable names a file; its linked, binaries, analysis, translations and driver
        // siblings sit beside it.
        if (inputs.GetVariable("SHARPEMU_VK_PIPELINE_CACHE_PATH") is { } cachePath && !string.IsNullOrWhiteSpace(cachePath))
        {
            var directory = System.IO.Path.GetDirectoryName(normalize(System.Environment.ExpandEnvironmentVariables(cachePath)));
            if (!string.IsNullOrEmpty(directory))
            {
                builder.Add(directory, SandboxAccess.ReadWrite, "SHARPEMU_VK_PIPELINE_CACHE_PATH: pipeline cache");
            }
        }

        if (!string.IsNullOrWhiteSpace(inputs.LogFilePath) &&
            System.IO.Path.GetDirectoryName(normalize(inputs.LogFilePath)) is { Length: > 0 } logDirectory)
        {
            builder.Add(logDirectory, SandboxAccess.ReadWrite, "log file");
        }

        // The parent keeps the session file of a compatibility-mode (GNM) game in its own temp folder, and the
        // child writes its restart request beside it; that one session folder is all it needs of the real temp.
        foreach (var argument in inputs.Arguments)
        {
            const string sessionPrefix = "--gnm-session=";
            if (argument.StartsWith(sessionPrefix, StringComparison.Ordinal) &&
                System.IO.Path.GetDirectoryName(normalize(argument[sessionPrefix.Length..])) is { Length: > 0 } sessionDirectory)
            {
                builder.Add(sessionDirectory, SandboxAccess.ReadWrite, "GNM LoadExec session");
            }
        }

        if (seatbelt)
        {
            environment[SeatbeltTempVariable] = tempDirectory;
        }
        else
        {
            environment["TEMP"] = tempDirectory;
            environment["TMP"] = tempDirectory;
        }

        environment[UserDirectoryVariable] = dataRoot;
        // Without it the child would look for the cache in %LOCALAPPDATA%, which the container hides.
        if (string.IsNullOrWhiteSpace(inputs.GetVariable("SHARPEMU_AMPR_INDEX_CACHE")))
        {
            environment["SHARPEMU_AMPR_INDEX_CACHE"] = System.IO.Path.Combine(userDirectory, "ampr-index");
        }

        var warnings = new List<string>(builder.Warnings);
        warnings.AddRange(userWarnings);
        if (inputs.GetVariable("SHARPEMU_WRITABLE_APP0") == "1")
        {
            warnings.Add("SHARPEMU_WRITABLE_APP0=1: the game folder is read-only in the sandbox, guest writes under /app0 will fail");
        }

        if (inputs.GetVariable("SHARPEMU_CRASH_CAPTURE") == "1")
        {
            warnings.Add(seatbelt
                ? "SHARPEMU_CRASH_CAPTURE=1: the crash helper process cannot start, the sandbox refuses every process start"
                : "SHARPEMU_CRASH_CAPTURE=1: the crash helper process cannot start under the one-process job limit");
        }

        return new SandboxPlan(builder.Folders, environment, tempDirectory, warnings, inheritedFiles);
    }

    /// <summary>
    /// The plan of the GPU host (process B of the split, Seatbelt only). It renders guest-controlled command streams
    /// and shaders, so it gets its own, smaller set: no game files and no save data, its executable and runtime, the
    /// title's shader caches, the logs, the sandbox temp folder and the Metal compiler's cache.
    /// </summary>
    public static SandboxPlan BuildGpuHost(
        SandboxInputs inputs, string? titleId, IReadOnlyList<string> metalCacheDirectories, string? executablePath = null)
    {
        var executableDirectory = NormalizeRealPath(inputs.ExecutableDirectory);
        var userDirectory = System.IO.Path.Combine(NormalizeRealPath(inputs.DataRoot), "user");
        var tempDirectory = System.IO.Path.Combine(userDirectory, "sandbox-temp");
        var builder = new Builder();
        builder.Add(executableDirectory, SandboxAccess.ReadExecute, "GPU host folder");
        // The host may run through a copy of its apphost named after the game (user/launchers/<title>), whose app
        // path points back at the folder above.
        if (!string.IsNullOrWhiteSpace(executablePath) &&
            System.IO.Path.GetDirectoryName(NormalizeRealPath(executablePath)) is { Length: > 0 } launcherDirectory)
        {
            builder.Add(launcherDirectory, SandboxAccess.ReadExecute, "GPU host launcher");
        }

        if (FindBundleRoot(executableDirectory) is { } bundle)
        {
            builder.Add(bundle, SandboxAccess.ReadExecute, "app bundle");
        }

        foreach (var runtime in inputs.RuntimeDirectories ?? [])
        {
            if (!string.IsNullOrWhiteSpace(runtime))
            {
                builder.Add(NormalizeRealPath(runtime), SandboxAccess.ReadExecute, ".NET runtime");
            }
        }

        var cacheSegment = titleId is { Length: > 0 } ? SandboxTitleId.CacheSegment(titleId) : null;
        builder.Add(
            cacheSegment is null ? System.IO.Path.Combine(userDirectory, "pipeline_cache")
                : System.IO.Path.Combine(userDirectory, "pipeline_cache", cacheSegment),
            SandboxAccess.ReadWrite,
            cacheSegment is null ? "pipeline caches" : $"pipeline cache of {titleId}");
        builder.Add(System.IO.Path.Combine(userDirectory, "shader_seeds"), SandboxAccess.ReadWrite, "shader seeds");
        var logsRoot = inputs.GetVariable("SHARPEMU_LOG_DIR") is { } logDirectory && !string.IsNullOrWhiteSpace(logDirectory)
            ? NormalizeRealPath(logDirectory)
            : System.IO.Path.Combine(userDirectory, "logs");
        builder.Add(System.IO.Path.Combine(logsRoot, "game_logs"), SandboxAccess.Hidden, "game logs (guest process only)");
        builder.Add(logsRoot, SandboxAccess.ReadWrite, "logs");
        builder.Add(tempDirectory, SandboxAccess.ReadWrite, "sandbox temp");
        foreach (var metalCache in metalCacheDirectories)
        {
            builder.Add(NormalizeRealPath(metalCache), SandboxAccess.ReadWrite, "Metal compiler cache");
        }

        if (!string.IsNullOrWhiteSpace(inputs.LogFilePath) &&
            System.IO.Path.GetDirectoryName(NormalizeRealPath(inputs.LogFilePath)) is { Length: > 0 } logFileDirectory)
        {
            builder.Add(logFileDirectory, SandboxAccess.ReadWrite, "log file");
        }

        foreach (var (name, purpose) in WritableDirectoryVariables)
        {
            if (name is "SHARPEMU_SHADER_ANALYSIS_CACHE_PATH" or "SHARPEMU_SHADER_MSL_DUMP_DIR" or "SHARPEMU_METAL_V2_FLIP_THUMB_DIR" &&
                inputs.GetVariable(name)?.Trim() is { Length: > 1 } value &&
                !value.Equals("true", StringComparison.OrdinalIgnoreCase) && !value.Equals("on", StringComparison.OrdinalIgnoreCase) &&
                !value.Equals("off", StringComparison.OrdinalIgnoreCase) && !value.Equals("false", StringComparison.OrdinalIgnoreCase))
            {
                builder.Add(NormalizeRealPath(value), SandboxAccess.ReadWrite, $"{name}: {purpose}");
            }
        }

        var environment = new SortedDictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            [SeatbeltTempVariable] = tempDirectory,
        };
        var hostWarnings = new List<string>();
        AddInputChannel(builder, inputs, userDirectory, NormalizeRealPath, hostWarnings);
        return new SandboxPlan(builder.Folders, environment, tempDirectory, [.. builder.Warnings, .. hostWarnings], []);
    }

    public string Describe()
    {
        var text = new StringBuilder();
        text.Append(string.Join("; ", Folders.Select(folder => folder.Describe())));
        text.Append(Environment.ContainsKey(SeatbeltTempVariable) ? "; TMPDIR=" : "; TEMP=TMP=").Append(TempDirectory);
        foreach (var file in InheritedFiles)
        {
            text.Append("; handle ").Append(file).Append(" (game archive, opened by the launcher)");
        }

        foreach (var warning in Warnings)
        {
            text.Append("; WARNING ").Append(warning);
        }

        return text.ToString();
    }

    /// <summary>What the plan learned about the launched game: its title id and the folder name of its app0.</summary>
    private sealed record GameInfo(string? TitleId, string? AppName);

    // Folders of user/ the runtime writes (or reads) directly. Each one is created by the launcher when it is writable.
    private static void AddUserFolders(
        Builder builder, SandboxInputs inputs, string userDirectory, GameInfo game, List<string> warnings,
        Func<string, string> normalize)
    {
        var seatbelt = inputs.Confinement == SandboxConfinement.Seatbelt;
        // The fork keeps every log, trace and dump under one logs folder (SharpEmuPaths.LogsRoot), the per-title
        // devkit mounts (/hostapp, /devlog, /host) included: <logs>/game_logs/<title>.
        var logsRoot = inputs.GetVariable("SHARPEMU_LOG_DIR") is { } logDirectory && !string.IsNullOrWhiteSpace(logDirectory)
            ? normalize(logDirectory)
            : System.IO.Path.Combine(userDirectory, "logs");
        if (game.TitleId is not { } titleId)
        {
            builder.Add(userDirectory, SandboxAccess.ReadWrite, "user data: saves, caches, logs, mods, temp");
            if (!IsUnder(userDirectory, logsRoot))
            {
                builder.Add(logsRoot, SandboxAccess.ReadWrite, "logs");
            }

            warnings.Add("The title id of the game could not be read (no sce_sys/param.json with a titleId): " +
                "the whole user folder is writable, so the saves of other games are reachable");
            return;
        }

        var saveSegment = SandboxTitleId.SaveDataSegment(titleId);
        var cacheSegment = SandboxTitleId.CacheSegment(titleId);
        string User(params string[] parts) => System.IO.Path.Combine([userDirectory, .. parts]);

        // A configured save or pipeline cache location replaces the default one: the child never touches the
        // default folder, and the configured folder is granted by the variables below.
        if (string.IsNullOrWhiteSpace(inputs.GetVariable("SHARPEMU_SAVEDATA_DIR")))
        {
            builder.Add(User("savedata", saveSegment), SandboxAccess.ReadWrite, $"saves of {titleId}");
            // sceSaveDataInitialize creates the save root; without this entry that fails with "access denied"
            // inside the container even though the folder exists, and the entry reveals no title folder.
            builder.Add(User("savedata"), SandboxAccess.AttributesOnly, "save root exists check");
        }

        if (string.IsNullOrWhiteSpace(inputs.GetVariable("SHARPEMU_VK_PIPELINE_CACHE_PATH")))
        {
            builder.Add(User("pipeline_cache", cacheSegment), SandboxAccess.ReadWrite, $"pipeline cache of {titleId}");
        }

        var gameLogs = System.IO.Path.Combine(logsRoot, "game_logs");
        if (seatbelt)
        {
            builder.Add(gameLogs, SandboxAccess.Hidden, "game logs of other titles");
        }

        builder.Add(System.IO.Path.Combine(gameLogs, cacheSegment), SandboxAccess.ReadWrite, $"game logs of {titleId}");
        builder.Add(User("temp", game.AppName ?? "default"), SandboxAccess.ReadWrite, "per-game scratch (/download0)");
        // The system menu's screenshots (Screenshots.Write: user/screenshots/<title id, invalid characters as '_'>).
        builder.Add(User("screenshots", saveSegment), SandboxAccess.ReadWrite, $"screenshots of {titleId}");
        builder.Add(logsRoot, SandboxAccess.ReadWrite, "logs");
        builder.Add(User("sandbox-temp"), SandboxAccess.ReadWrite, "sandbox temp");
        builder.Add(User("ampr-index"), SandboxAccess.ReadWrite, "APR index cache");
        builder.Add(User("redzone_cache"), SandboxAccess.ReadWrite, "patched code cache");
        builder.Add(User("package_cache"), SandboxAccess.ReadWrite, "package block cache");
        if (seatbelt)
        {
            // The GPU process's static shader plan, and the overlay layouts the in-game editor saves.
            builder.Add(User("shader_seeds"), SandboxAccess.ReadWrite, "shader seeds");
            builder.Add(User("overlay"), SandboxAccess.ReadWrite, "overlay layouts");
            // Per-game settings the runtime reads (custom_configs/<title>.json, game_defaults.json).
            if (Directory.Exists(User("custom_configs")))
            {
                builder.Add(User("custom_configs"), SandboxAccess.ReadExecute, "per-game settings");
            }

            if (File.Exists(User("game_defaults.json")))
            {
                builder.Add(User("game_defaults.json"), SandboxAccess.ReadExecute, "per-game defaults", isFile: true);
            }
        }

        // Read by the runtime, written by the launcher.
        foreach (var directory in new[] { User("mods"), User("patches") })
        {
            if (Directory.Exists(directory))
            {
                builder.Add(directory, SandboxAccess.ReadExecute, System.IO.Path.GetFileName(directory));
            }
        }

        if (File.Exists(User("entitlements.json")))
        {
            builder.Add(User("entitlements.json"), SandboxAccess.ReadExecute, "add-on entitlements", isFile: true);
        }
    }

    private static GameInfo AddGame(
        Builder builder, SandboxInputs inputs, Func<string, string> normalize, List<string> inheritedFiles,
        IDictionary<string, string> environment)
    {
        var seatbelt = inputs.Confinement == SandboxConfinement.Seatbelt;
        var dataRoot = normalize(inputs.DataRoot);
        string? app0Root = null;
        string? archiveName = null;
        if (!string.IsNullOrWhiteSpace(inputs.EbootPath))
        {
            var ebootPath = seatbelt ? normalize(inputs.EbootPath) : System.IO.Path.GetFullPath(inputs.EbootPath);
            if (App0SourceFactory.IsMountableImage(ebootPath))
            {
                // AppContainer: the launcher opens the archive, package or disk image (.zar, .pkg, .exfat) and the child reads it through the inherited handle (no
                // ACE, so it works on any drive). Seatbelt matches paths on any file system: the archive is granted by
                // path. The runtime mounts it at a folder under the data root's user/zar-cache (ZArchiveCache).
                if (seatbelt)
                {
                    builder.Add(ebootPath, SandboxAccess.ReadExecute, "game archive", isFile: true, isGame: true);
                }
                else
                {
                    inheritedFiles.Add(ebootPath);
                }

                archiveName = System.IO.Path.GetFileNameWithoutExtension(ebootPath);
                builder.Add(System.IO.Path.Combine(dataRoot, "user", "zar-cache"), SandboxAccess.ReadWrite, "archive cache");
            }
            else if (System.IO.Path.GetDirectoryName(ebootPath) is { Length: > 0 } gameDirectory)
            {
                app0Root = gameDirectory;
                builder.Add(gameDirectory, SandboxAccess.ReadExecute, "game folder (app0)", isGame: true);
                // SharpEmuRuntime mounts /app0 at the parent of a decrypted sidecar folder that sits beside Media.
                if (string.Equals(System.IO.Path.GetFileName(gameDirectory), "decrypted", StringComparison.OrdinalIgnoreCase) &&
                    System.IO.Path.GetDirectoryName(gameDirectory) is { Length: > 0 } parent &&
                    Directory.Exists(System.IO.Path.Combine(parent, "Media")))
                {
                    app0Root = parent;
                    builder.Add(parent, SandboxAccess.ReadExecute, "game folder (parent of decrypted)", isGame: true);
                }
            }
        }

        if (inputs.GetVariable("SHARPEMU_APP0_DIR") is { } configuredApp0 && !string.IsNullOrWhiteSpace(configuredApp0))
        {
            app0Root = normalize(configuredApp0);
            builder.Add(app0Root, SandboxAccess.ReadExecute, "SHARPEMU_APP0_DIR", isGame: true);
        }

        AddPatch(builder, inputs, normalize, dataRoot, inheritedFiles, environment);
        AddDlcPackages(builder, inputs, normalize, dataRoot, inheritedFiles);

        // Add-on content: SHARPEMU_ADDCONT_DIR, else the addcont folder beside the game folder, when there is one.
        var addcont = inputs.GetVariable("SHARPEMU_ADDCONT_DIR");
        if (!string.IsNullOrWhiteSpace(addcont))
        {
            builder.Add(normalize(addcont), SandboxAccess.ReadExecute, "SHARPEMU_ADDCONT_DIR");
        }
        else if (app0Root is not null &&
            normalize(System.IO.Path.Combine(app0Root, "..", "addcont")) is { } sibling && Directory.Exists(sibling))
        {
            builder.Add(sibling, SandboxAccess.ReadExecute, "add-on content");
        }

        // The runtime names the per-game scratch folder after the app0 folder, invalid characters replaced.
        var appName = archiveName ?? (app0Root is null ? null : System.IO.Path.GetFileName(System.IO.Path.TrimEndingDirectorySeparator(app0Root)));
        if (!string.IsNullOrWhiteSpace(appName))
        {
            var invalid = System.IO.Path.GetInvalidFileNameChars();
            appName = new string([.. appName.Select(character => Array.IndexOf(invalid, character) >= 0 ? '_' : character)]);
        }
        else
        {
            appName = null;
        }

        return new GameInfo(SandboxTitleId.Read(inputs.EbootPath, app0Root), appName);
    }

    // A patch of the game (an image's or a game folder's): a package is handed over like the game image (an
    // inherited handle under AppContainer, a path grant under Seatbelt), a folder is granted for reading and named
    // in SHARPEMU_PATCH_DIR (the child cannot list the folders around it).
    private static void AddPatch(
        Builder builder, SandboxInputs inputs, Func<string, string> normalize, string dataRoot, List<string> inheritedFiles,
        IDictionary<string, string> environment)
    {
        var patchDirectory = inputs.GetVariable(GamePatches.PatchDirectoryVariable);
        if (!string.IsNullOrWhiteSpace(patchDirectory))
        {
            builder.Add(normalize(patchDirectory), SandboxAccess.ReadExecute, GamePatches.PatchDirectoryVariable);
        }

        if (string.IsNullOrWhiteSpace(inputs.EbootPath) ||
            System.IO.Path.GetFullPath(inputs.EbootPath) is not { } image ||
            GamePatches.Find(image, patchDirectory) is not { } patch)
        {
            return;
        }

        if (patch.IsFolder)
        {
            builder.Add(normalize(patch.Path), SandboxAccess.ReadExecute, "game patch");
            if (string.IsNullOrWhiteSpace(patchDirectory))
            {
                environment[GamePatches.PatchDirectoryVariable] = normalize(patch.Path);
            }
        }
        else
        {
            HandOverPackage(builder, inputs, normalize, inheritedFiles, patch.Path, "game patch package");
        }

        builder.Add(System.IO.Path.Combine(dataRoot, "user", "zar-cache"), SandboxAccess.ReadWrite, "archive cache");
    }

    // The DLC packages next to the game image or game folder are handed over like the image itself: the child cannot
    // list their folder, and an exFAT drive has no ACLs to grant. Mounting one needs the archive cache folder.
    private static void AddDlcPackages(
        Builder builder, SandboxInputs inputs, Func<string, string> normalize, string dataRoot, List<string> inheritedFiles)
    {
        if (string.IsNullOrWhiteSpace(inputs.EbootPath) ||
            System.IO.Path.GetFullPath(inputs.EbootPath) is not { } image ||
            SandboxTitleId.Read(image, null) is not { } titleId)
        {
            return;
        }

        var found = AddonPackages.Find(image, titleId, inputs.GetVariable(AddonPackages.AddcontDirectoryVariable));
        if (found.Count == 0)
        {
            return;
        }

        foreach (var addon in found)
        {
            HandOverPackage(builder, inputs, normalize, inheritedFiles, addon.Path, "add-on package");
        }

        builder.Add(System.IO.Path.Combine(dataRoot, "user", "zar-cache"), SandboxAccess.ReadWrite, "archive cache");
    }

    // AppContainer: the launcher opens the file and the child inherits the handle. Seatbelt: the file is granted by path.
    private static void HandOverPackage(
        Builder builder, SandboxInputs inputs, Func<string, string> normalize, List<string> inheritedFiles, string path,
        string purpose)
    {
        if (inputs.Confinement == SandboxConfinement.Seatbelt)
        {
            builder.Add(normalize(path), SandboxAccess.ReadExecute, purpose, isFile: true);
        }
        else if (!inheritedFiles.Contains(path, StringComparer.OrdinalIgnoreCase))
        {
            inheritedFiles.Add(path);
        }
    }

    private static string Normalize(string path) =>
        System.IO.Path.TrimEndingDirectorySeparator(System.IO.Path.GetFullPath(path));

    /// <summary>
    /// Grants the live input-settings channel (<see cref="InputChannelVariable"/>): read-only, never mapped executable,
    /// that one file, and only a file directly in the data root's <c>user/input-channel</c> folder, so the variable
    /// cannot open anything else. The game and, under the GPU split, the GPU host (which reads the pad) both poll it.
    /// </summary>
    private static void AddInputChannel(
        Builder builder, SandboxInputs inputs, string userDirectory, Func<string, string> normalize, List<string> warnings)
    {
        if (inputs.GetVariable(InputChannelVariable)?.Trim() is not { Length: > 0 } value)
        {
            return;
        }

        var path = normalize(value);
        var directory = System.IO.Path.Combine(userDirectory, "input-channel");
        if (!string.Equals(System.IO.Path.GetDirectoryName(path), directory, StringComparison.Ordinal) ||
            !path.EndsWith(".bin", StringComparison.Ordinal) || !File.Exists(path))
        {
            warnings.Add($"{InputChannelVariable}={value} is not a channel file in {directory}: input settings changed while the game runs will not reach it");
            return;
        }

        // A writable grant of user/ (a launch without a title id) already reaches it.
        if (builder.Folders.Any(folder => !folder.IsFile && folder.Access == SandboxAccess.ReadWrite &&
                path.StartsWith(folder.Path.TrimEnd(System.IO.Path.DirectorySeparatorChar) + System.IO.Path.DirectorySeparatorChar, StringComparison.Ordinal)))
        {
            return;
        }

        builder.Add(path, SandboxAccess.ReadExecute, "live input settings", isFile: true, isData: true);
    }

    /// <summary>
    /// The full path with every link resolved, as the kernel sees it when Seatbelt checks an access. A path that does
    /// not exist yet is resolved up to its deepest existing folder and the rest appended.
    /// </summary>
    public static string NormalizeRealPath(string path)
    {
        var full = Normalize(path);
        var missing = new Stack<string>();
        var existing = full;
        while (!Directory.Exists(existing) && !File.Exists(existing) &&
            System.IO.Path.GetDirectoryName(existing) is { Length: > 0 } parent)
        {
            missing.Push(System.IO.Path.GetFileName(existing));
            existing = parent;
        }

        var resolved = SeatbeltNative.RealPath(existing) ?? existing;
        while (missing.Count > 0)
        {
            resolved = System.IO.Path.Combine(resolved, missing.Pop());
        }

        return System.IO.Path.TrimEndingDirectorySeparator(resolved);
    }

    // SharpEmu.app/Contents/MacOS (or a folder below it) -> SharpEmu.app.
    private static string? FindBundleRoot(string executableDirectory)
    {
        for (var directory = executableDirectory; !string.IsNullOrEmpty(directory); directory = System.IO.Path.GetDirectoryName(directory))
        {
            if (directory.EndsWith(".app", StringComparison.OrdinalIgnoreCase) &&
                Directory.Exists(System.IO.Path.Combine(directory, "Contents")))
            {
                return directory;
            }
        }

        return null;
    }

    internal static bool IsUnder(string parent, string child) =>
        child.StartsWith(parent + System.IO.Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);

    // Collects folders without duplicates: a folder inside one that already gives the same access (or more) adds
    // nothing, and a read-write folder swallows the read-only folders inside it.
    private sealed class Builder
    {
        private readonly List<SandboxFolder> _folders = [];
        private readonly List<string> _warnings = [];

        public IReadOnlyList<SandboxFolder> Folders => _folders;

        public IReadOnlyList<string> Warnings => _warnings;

        public void Add(string path, SandboxAccess access, string purpose, bool isFile = false, bool isGame = false, bool isData = false)
        {
            foreach (var existing in _folders)
            {
                var same = string.Equals(existing.Path, path, StringComparison.OrdinalIgnoreCase);
                if (same && existing.IsFile == isFile)
                {
                    if (access == SandboxAccess.ReadWrite && existing.Access == SandboxAccess.ReadExecute)
                    {
                        _folders[_folders.IndexOf(existing)] = new SandboxFolder(path, access, purpose, isFile, existing.IsGame || isGame);
                        _warnings.Add($"{path} is both read-only and writable: it is writable");
                    }
                    else if (access > existing.Access)
                    {
                        _folders[_folders.IndexOf(existing)] = new SandboxFolder(path, access, purpose, isFile, existing.IsGame || isGame);
                    }

                    return;
                }

                // A folder grant covers what lies inside it when it gives the same or more; an attributes-only entry
                // covers nothing below it.
                if (!existing.IsFile && existing.Access is not (SandboxAccess.AttributesOnly or SandboxAccess.Hidden) &&
                    access != SandboxAccess.Hidden && IsUnder(existing.Path, path) && !HiddenBetween(existing.Path, path) &&
                    (existing.Access == SandboxAccess.ReadWrite || access != SandboxAccess.ReadWrite))
                {
                    if (existing.Access == SandboxAccess.ReadWrite && access == SandboxAccess.ReadExecute)
                    {
                        _warnings.Add($"{path} ({purpose}) lies inside the writable folder {existing.Path}");
                    }

                    return;
                }
            }

            if (!isFile)
            {
                foreach (var inside in _folders
                    .Where(folder => IsUnder(path, folder.Path) &&
                        access is not (SandboxAccess.AttributesOnly or SandboxAccess.Hidden) &&
                        folder.Access != SandboxAccess.Hidden && !HiddenBetween(path, folder.Path) &&
                        (access == SandboxAccess.ReadWrite || folder.Access != SandboxAccess.ReadWrite))
                    .ToArray())
                {
                    _folders.Remove(inside);
                    if (access == SandboxAccess.ReadWrite && inside.Access == SandboxAccess.ReadExecute)
                    {
                        _warnings.Add($"{inside.Path} ({inside.Purpose}) lies inside the writable folder {path}");
                    }
                }
            }

            _folders.Add(new SandboxFolder(path, access, purpose, isFile, isGame, isData));
        }

        // A hidden folder at or above path and below outer: outer's grant does not reach path.
        private bool HiddenBetween(string outer, string path) =>
            _folders.Any(folder => folder.Access == SandboxAccess.Hidden && IsUnder(outer, folder.Path) &&
                (IsUnder(folder.Path, path) || string.Equals(folder.Path, path, StringComparison.OrdinalIgnoreCase)));
    }
}

/// <summary>One path the sandbox added an access control entry (and for writable folders a Low label) to.</summary>
public sealed record SandboxGrantEntry(string Path, SandboxAccess Access, bool IsFile, bool Labeled);

/// <summary>
/// What a launch changed on disk, kept in the user folder so <c>--sandbox-cleanup</c> knows what to revoke. Every
/// launch adds to it; cleanup removes the file.
/// </summary>
public sealed record SandboxGrantRecord(string ProfileName, IReadOnlyList<SandboxGrantEntry> Entries)
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        Converters = { new JsonStringEnumConverter() },
    };

    public static string FilePath(string dataRoot) =>
        System.IO.Path.Combine(dataRoot, "user", "sandbox-grants.json");

    public string ToJson() => JsonSerializer.Serialize(this, JsonOptions);

    public static SandboxGrantRecord FromJson(string json) =>
        JsonSerializer.Deserialize<SandboxGrantRecord>(json, JsonOptions)
            ?? throw new JsonException("The sandbox grant record is empty.");

    /// <summary>The record without the folder entry at this path (revoked by a launch that no longer needs it).</summary>
    public SandboxGrantRecord Without(string path) =>
        this with
        {
            Entries = [.. Entries.Where(entry => entry.IsFile || !string.Equals(entry.Path, path, StringComparison.OrdinalIgnoreCase))],
        };

    /// <summary>Adds entries; a path already recorded keeps the wider access and any label.</summary>
    public SandboxGrantRecord Merge(IEnumerable<SandboxGrantEntry> added)
    {
        var merged = new List<SandboxGrantEntry>(Entries);
        foreach (var entry in added)
        {
            var index = merged.FindIndex(known =>
                known.IsFile == entry.IsFile && string.Equals(known.Path, entry.Path, StringComparison.OrdinalIgnoreCase));
            if (index < 0)
            {
                merged.Add(entry);
                continue;
            }

            var known = merged[index];
            merged[index] = known with
            {
                Access = known.Access == SandboxAccess.ReadWrite || entry.Access == SandboxAccess.ReadWrite
                    ? SandboxAccess.ReadWrite
                    : SandboxAccess.ReadExecute,
                Labeled = known.Labeled || entry.Labeled,
            };
        }

        return this with { Entries = merged };
    }
}
