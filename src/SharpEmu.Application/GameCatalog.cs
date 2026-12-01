// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
using System.Text.Json;
namespace SharpEmu.Application;

/// <summary>Owned metadata only; image files are loaded by the selected frontend.</summary>
/// <param name="CompatibilityMode">The executable runs in the PS4 compatibility mode (GnmMode).</param>
/// <param name="NeedsInstall">A package that cannot run in place (PS4): listed dimmed, launching it offers to install it.</param>
/// <param name="SupportsPs5Pro">param.json marks the title PS5 Pro enhanced.</param>
public sealed record CatalogGame(string Name, string? TitleId, string? Version, string Path,
    long SizeBytes, string? CoverPath, string? BackgroundPath, bool CompatibilityMode = false,
    bool NeedsInstall = false, bool SupportsPs5Pro = false);

/// <summary>What the frontend read from a game package's header.</summary>
/// <param name="RunsInPlace">A PS5 package the emulator runs straight from the file, like an archive.</param>
/// <param name="Title">The package's title, for a package that must be installed first.</param>
/// <param name="TitleId">The package's title id, for a package that must be installed first.</param>
public sealed record CatalogPackage(bool RunsInPlace, string? Title = null, string? TitleId = null);

public static class GameCatalog
{
    /// <param name="archiveMetadataPath">
    /// When given, game archives (<c>*.zar</c>) are listed too; it maps an archive to the eboot path
    /// whose sce_sys folder holds that archive's metadata, or null when none could be read.
    /// </param>
    /// <param name="compatibilityInfo">
    /// When given, asked about an executable without param.json metadata: it returns the title, title
    /// id and version of a PS4 (compatibility mode) executable, or null when it is not one.
    /// </param>
    /// <param name="packageInfo">
    /// When given, game packages (<c>*.pkg</c>) are listed too; it reads a package's header and returns null
    /// for a patch, DLC or unreadable file, which stay hidden. A package that runs in place has its metadata
    /// read through <paramref name="archiveMetadataPath"/>; one that cannot is listed to install.
    /// </param>
    public static List<CatalogGame> ScanFolders(IReadOnlyList<string> folders, IReadOnlySet<string> excludedPaths,
        Func<string, string?>? archiveMetadataPath = null,
        Func<string, (string? Title, string? TitleId, string? Version)?>? compatibilityInfo = null,
        Func<string, CatalogPackage?>? packageInfo = null)
    {
        var games = new List<CatalogGame>();
        var seen = new HashSet<string>(GameLibraryPath.Comparer);
        var enumeration = new EnumerationOptions
        {
            IgnoreInaccessible = true,
            RecurseSubdirectories = true,
            MaxRecursionDepth = 8,
        };

        foreach (var folder in folders)
        {
            if (!Directory.Exists(folder))
            {
                continue;
            }

            try
            {
                // A game is a folder with eboot.bin or, when the caller can read them, a .zar archive of one
                // or a PS5 .pkg run in place.
                var files = Directory.EnumerateFiles(folder, "eboot.bin", enumeration);
                if (archiveMetadataPath is not null)
                {
                    files = files.Concat(Directory.EnumerateFiles(folder, "*.zar", enumeration));
                }

                if (packageInfo is not null)
                {
                    files = files.Concat(Directory.EnumerateFiles(folder, "*.pkg", enumeration));
                }

                foreach (var file in files)
                {
                    var fullPath = Path.GetFullPath(file);
                    if (!seen.Add(fullPath) || excludedPaths.Contains(fullPath))
                    {
                        continue;
                    }

                    CatalogPackage? package = null;
                    if (packageInfo is not null && fullPath.EndsWith(".pkg", StringComparison.OrdinalIgnoreCase))
                    {
                        package = packageInfo(fullPath);
                        if (package is null)
                        {
                            continue;
                        }
                    }

                    long size = 0;
                    try
                    {
                        size = new FileInfo(fullPath).Length;
                    }
                    catch (IOException exception)
                    {
                        Console.Error.WriteLine(
                            $"[GUI][WARN] Could not inspect executable '{fullPath}': {exception.Message}");
                    }

                    // An archive's metadata is read from where the caller unpacked it, which stands in
                    // for the game folder.
                    // A PS4 package cannot run in place. Its name and title id come from the package header;
                    // with none, the file name stands in.
                    if (package is { RunsInPlace: false })
                    {
                        games.Add(new CatalogGame(
                            string.IsNullOrWhiteSpace(package.Title) ? Path.GetFileNameWithoutExtension(fullPath) : package.Title,
                            string.IsNullOrWhiteSpace(package.TitleId) ? null : package.TitleId,
                            null, fullPath, size, null, null, NeedsInstall: true));
                        continue;
                    }

                    var metadataPath = fullPath;
                    if (archiveMetadataPath is not null &&
                        (package is not null || fullPath.EndsWith(".zar", StringComparison.OrdinalIgnoreCase)))
                    {
                        metadataPath = archiveMetadataPath(fullPath) ?? fullPath;
                    }

                    var (title, titleId, version, supportsPs5Pro) = ReadParamJson(metadataPath);
                    var compatibilityMode = false;
                    if (title is null && titleId is null && compatibilityInfo?.Invoke(fullPath) is { } compatibility)
                    {
                        compatibilityMode = true;
                        (title, titleId, version) = compatibility;
                    }

                    games.Add(new CatalogGame(
                        title ?? GameNameFor(metadataPath), titleId, version, fullPath, size,
                        FindCoverFor(metadataPath), FindBackgroundFor(metadataPath), compatibilityMode,
                        SupportsPs5Pro: !compatibilityMode && supportsPs5Pro));
                }
            }
            catch (Exception exception)
            {
                Console.Error.WriteLine(
                    $"[GUI][WARN] Could not scan game folder '{folder}': {exception.Message}");
            }
        }

        games.Sort((a, b) => string.Compare(a.Name, b.Name, StringComparison.OrdinalIgnoreCase));
        return games;
    }

    /// <summary>
    /// Reads the game title, title id and content version from
    /// sce_sys/param.json next to the executable, when present.
    /// </summary>
    public static (string? Title, string? TitleId, string? Version) TryReadParamJson(string ebootPath)
    {
        var (title, titleId, version, _) = ReadParamJson(ebootPath);
        return (title, titleId, version);
    }

    // PS5 Pro enhanced titles set this bit of param.json attribute3 (SharpEmu.Core's Ps5ParamJsonReader.SupportsPs5Pro).
    private const uint Ps5ProEnhancedFlag = 0x0040_0000;

    private static (string? Title, string? TitleId, string? Version, bool SupportsPs5Pro) ReadParamJson(string ebootPath)
    {
        try
        {
            var directory = Path.GetDirectoryName(ebootPath);
            if (directory is null)
            {
                return default;
            }

            var paramPath = Path.Combine(directory, "sce_sys", "param.json");
            if (!File.Exists(paramPath))
            {
                return default;
            }

            // ReadAllText handles a UTF-8 BOM, which JsonDocument rejects in
            // raw bytes.
            using var document = JsonDocument.Parse(File.ReadAllText(paramPath));
            var root = document.RootElement;

            string? titleId = null;
            if (root.TryGetProperty("titleId", out var idElement) && idElement.ValueKind == JsonValueKind.String)
            {
                titleId = idElement.GetString();
            }

            // contentVersion carries the installed app version
            // ("01.000.000"); masterVersion is the fallback on older dumps.
            string? version = null;
            if (root.TryGetProperty("contentVersion", out var versionElement) &&
                versionElement.ValueKind == JsonValueKind.String)
            {
                version = versionElement.GetString();
            }
            else if (root.TryGetProperty("masterVersion", out var masterElement) &&
                     masterElement.ValueKind == JsonValueKind.String)
            {
                version = masterElement.GetString();
            }

            string? title = null;
            if (root.TryGetProperty("localizedParameters", out var localized) &&
                localized.ValueKind == JsonValueKind.Object)
            {
                if (localized.TryGetProperty("defaultLanguage", out var language) &&
                    language.ValueKind == JsonValueKind.String &&
                    localized.TryGetProperty(language.GetString()!, out var defaultBlock) &&
                    defaultBlock.ValueKind == JsonValueKind.Object &&
                    defaultBlock.TryGetProperty("titleName", out var titleName) &&
                    titleName.ValueKind == JsonValueKind.String)
                {
                    title = titleName.GetString();
                }
                else
                {
                    foreach (var property in localized.EnumerateObject())
                    {
                        if (property.Value.ValueKind == JsonValueKind.Object &&
                            property.Value.TryGetProperty("titleName", out var anyTitleName) &&
                            anyTitleName.ValueKind == JsonValueKind.String)
                        {
                            title = anyTitleName.GetString();
                            break;
                        }
                    }
                }
            }

            return (
                string.IsNullOrWhiteSpace(title) ? null : title,
                string.IsNullOrWhiteSpace(titleId) ? null : titleId,
                string.IsNullOrWhiteSpace(version) ? null : version.Trim(),
                root.ValueKind == JsonValueKind.Object &&
                root.TryGetProperty("attribute3", out var attribute) &&
                attribute.ValueKind == JsonValueKind.Number &&
                attribute.TryGetUInt32(out var attributeValue) && (attributeValue & Ps5ProEnhancedFlag) != 0);
        }
        catch (Exception)
        {
            return default;
        }
    }

    /// <summary>
    /// Finds the cover art shipped with the game: sce_sys/icon0.png next to
    /// the executable (falling back to pic0.png).
    /// </summary>
    public static string? FindCoverFor(string ebootPath)
    {
        var directory = Path.GetDirectoryName(ebootPath);
        if (directory is null)
        {
            return null;
        }

        var sceSys = Path.Combine(directory, "sce_sys");
        foreach (var candidate in new[] { "icon0.png", "pic0.png" })
        {
            var coverPath = Path.Combine(sceSys, candidate);
            if (File.Exists(coverPath))
            {
                return coverPath;
            }
        }

        return null;
    }

    /// <summary>
    /// Finds the key art shipped with the game (sce_sys/pic0.png, falling
    /// back to pic1.png), used as the window backdrop when selected.
    /// </summary>
    public static string? FindBackgroundFor(string ebootPath)
    {
        var directory = Path.GetDirectoryName(ebootPath);
        if (directory is null)
        {
            return null;
        }

        var sceSys = Path.Combine(directory, "sce_sys");
        foreach (var candidate in new[] { "pic0.png", "pic1.png" })
        {
            var backgroundPath = Path.Combine(sceSys, candidate);
            if (File.Exists(backgroundPath))
            {
                return backgroundPath;
            }
        }

        return null;
    }

    public static string GameNameFor(string ebootPath)
    {
        var directory = Path.GetDirectoryName(ebootPath);
        var name = directory is not null ? Path.GetFileName(directory) : null;
        return string.IsNullOrEmpty(name) ? Path.GetFileName(ebootPath) : name;
    }

}
