// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
using System.Globalization;
using System.Text.Json;
namespace SharpEmu.Application;

/// <summary>Owned metadata only; image files are loaded by the selected frontend.</summary>
/// <param name="CompatibilityMode">The executable runs in the PS4 compatibility mode (GnmMode).</param>
/// <param name="SupportsPs5Pro">param.json marks the title PS5 Pro enhanced.</param>
/// <param name="IsHomebrew">param.json marks the title homebrew (an IV content id, or zero SDK and system versions):
/// it needs the shared libc module to run.</param>
public sealed record CatalogGame(string Name, string? TitleId, string? Version, string Path,
    long SizeBytes, string? CoverPath, string? BackgroundPath, bool CompatibilityMode = false,
    bool SupportsPs5Pro = false, bool IsHomebrew = false);

public static class GameCatalog
{
    /// <param name="archiveMetadataPath">
    /// When given, game archives and disk images (<c>*.zar</c>, <c>*.exfat</c>) are listed too; it maps an archive,
    /// image or package to the eboot path whose sce_sys folder holds its metadata, or null when none could be read.
    /// </param>
    /// <param name="compatibilityInfo">
    /// When given, asked about an executable without param.json metadata: it returns the title, title
    /// id and version of a PS4 (compatibility mode) executable, or null when it is not one.
    /// </param>
    /// <param name="isListedPackage">
    /// When given, game packages (<c>*.pkg</c>, PS4 and PS5, both run in place) are listed too; it reads a package's
    /// header and returns false for a patch, DLC or unreadable file, which stay hidden. A listed package has its
    /// metadata read through <paramref name="archiveMetadataPath"/>.
    /// </param>
    public static List<CatalogGame> ScanFolders(IReadOnlyList<string> folders, IReadOnlySet<string> excludedPaths,
        Func<string, string?>? archiveMetadataPath = null,
        Func<string, (string? Title, string? TitleId, string? Version)?>? compatibilityInfo = null,
        Func<string, bool>? isListedPackage = null)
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
                // A game is a folder with eboot.bin or, when the caller can read them, a .zar archive, .exfat
                // volume or .pkg package of one, run in place.
                var files = Directory.EnumerateFiles(folder, "eboot.bin", enumeration);
                if (archiveMetadataPath is not null)
                {
                    files = files
                        .Concat(Directory.EnumerateFiles(folder, "*.zar", enumeration))
                        .Concat(Directory.EnumerateFiles(folder, "*.exfat", enumeration));
                }

                if (isListedPackage is not null)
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

                    // A loose eboot.bin without sce_sys/param.json or param.sfo is not a game folder.
                    if (IsLooseExecutable(fullPath) && !HasGameParameters(fullPath))
                    {
                        continue;
                    }

                    if (isListedPackage is not null && IsPackage(fullPath) && !isListedPackage(fullPath))
                    {
                        continue;
                    }

                    games.Add(CreateGame(fullPath, archiveMetadataPath, compatibilityInfo));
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
    /// One library entry for an executable, archive, disk image or package: its size, and the metadata and art of
    /// the folder it stands for (for an archive, image or package, the folder <paramref name="archiveMetadataPath"/>
    /// unpacked its metadata into).
    /// </summary>
    public static CatalogGame CreateGame(string fullPath,
        Func<string, string?>? archiveMetadataPath = null,
        Func<string, (string? Title, string? TitleId, string? Version)?>? compatibilityInfo = null)
    {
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

        var metadataPath = fullPath;
        if (archiveMetadataPath is not null && !IsLooseExecutable(fullPath) &&
            (IsPackage(fullPath) || HasExtension(fullPath, ".zar") || HasExtension(fullPath, ".exfat")))
        {
            metadataPath = archiveMetadataPath(fullPath) ?? fullPath;
        }

        var (title, titleId, version, supportsPs5Pro, isHomebrew) = ReadParamJson(metadataPath);
        var compatibilityMode = false;
        if (title is null && titleId is null && compatibilityInfo?.Invoke(fullPath) is { } compatibility)
        {
            compatibilityMode = true;
            (title, titleId, version) = compatibility;
        }

        return new CatalogGame(
            title ?? GameNameFor(metadataPath), titleId, version, fullPath, size,
            FindCoverFor(metadataPath), FindBackgroundFor(metadataPath), compatibilityMode,
            SupportsPs5Pro: !compatibilityMode && supportsPs5Pro,
            IsHomebrew: !compatibilityMode && isHomebrew);
    }

    private static bool IsLooseExecutable(string path) =>
        Path.GetFileName(path).Equals("eboot.bin", StringComparison.OrdinalIgnoreCase);

    private static bool IsPackage(string path) => HasExtension(path, ".pkg");

    private static bool HasExtension(string path, string extension) =>
        path.EndsWith(extension, StringComparison.OrdinalIgnoreCase);

    private static bool HasGameParameters(string executablePath)
    {
        var sceSys = Path.Combine(Path.GetDirectoryName(executablePath) ?? string.Empty, "sce_sys");
        return File.Exists(Path.Combine(sceSys, "param.json")) || File.Exists(Path.Combine(sceSys, "param.sfo"));
    }

    /// <summary>
    /// Reads the game title, title id and content version from
    /// sce_sys/param.json next to the executable, when present.
    /// </summary>
    public static (string? Title, string? TitleId, string? Version) TryReadParamJson(string ebootPath)
    {
        var (title, titleId, version, _, _) = ReadParamJson(ebootPath);
        return (title, titleId, version);
    }

    // PS5 Pro enhanced titles set this bit of param.json attribute3 (SharpEmu.Core's Ps5ParamJsonReader.SupportsPs5Pro).
    private const uint Ps5ProEnhancedFlag = 0x0040_0000;

    private static (string? Title, string? TitleId, string? Version, bool SupportsPs5Pro, bool IsHomebrew) ReadParamJson(string ebootPath)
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
                attribute.TryGetUInt32(out var attributeValue) && (attributeValue & Ps5ProEnhancedFlag) != 0,
                IsHomebrew(root));
        }
        catch (Exception)
        {
            return default;
        }
    }

    // The same rule as SharpEmu.Core's Ps5ParamJsonReader.IsHomebrew (Application does not reference Core): an IV
    // (homebrew) content id, or SDK and required system software versions that are both zero.
    internal static bool IsHomebrew(JsonElement root) =>
        root.ValueKind == JsonValueKind.Object &&
        ((root.TryGetProperty("contentId", out var contentId) && contentId.ValueKind == JsonValueKind.String &&
          contentId.GetString()?.StartsWith("IV", StringComparison.Ordinal) == true) ||
         (IsZeroVersion(root, "sdkVersion") && IsZeroVersion(root, "requiredSystemSoftwareVersion")));

    private static bool IsZeroVersion(JsonElement root, string name)
    {
        if (!root.TryGetProperty(name, out var value))
            return false;
        if (value.ValueKind == JsonValueKind.Number)
            return value.TryGetUInt64(out var number) && number == 0;
        if (value.ValueKind != JsonValueKind.String || value.GetString()?.Trim() is not { Length: > 0 } text)
            return false;

        var digits = text.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? text[2..] : text;
        return digits.Length != 0 &&
            ulong.TryParse(digits, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out var parsed) && parsed == 0;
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
    /// Finds the key art shipped with the game (sce_sys/pic1.png, falling
    /// back to pic0.png), used as the window backdrop when selected.
    /// </summary>
    public static string? FindBackgroundFor(string ebootPath)
    {
        var directory = Path.GetDirectoryName(ebootPath);
        if (directory is null)
        {
            return null;
        }

        var sceSys = Path.Combine(directory, "sce_sys");
        foreach (var candidate in new[] { "pic1.png", "pic0.png" })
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
