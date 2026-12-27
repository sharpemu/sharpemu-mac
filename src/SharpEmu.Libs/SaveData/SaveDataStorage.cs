// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.Json;
using System.Text.Json.Serialization;
using SharpEmu.Logging;

namespace SharpEmu.Libs.SaveData;

/// <summary>
/// Host-side layout and metadata for PS5 save data. Saves live under
/// <c>user/savedata/&lt;titleId&gt;/&lt;dirName&gt;/</c> next to the executable (overridable via
/// <c>SHARPEMU_SAVEDATA_DIR</c>); the game's files are written directly inside a
/// slot through the mounted <c>/savedata0</c> filesystem, and the PS5 UI
/// metadata (title/subtitle/detail/userParam) plus icon live under
/// <c>&lt;slot&gt;/sce_sys/</c>. This type is pure filesystem logic with no guest
/// interop so the path and metadata handling can be unit-tested.
/// </summary>
public static class SaveDataStorage
{
    /// <summary>Root of all saves: the env override, else the portable <c>user/savedata</c> directory.</summary>
    public static string Root(string? overrideDir = null)
    {
        var configured = overrideDir ?? Environment.GetEnvironmentVariable("SHARPEMU_SAVEDATA_DIR");
        var root = string.IsNullOrWhiteSpace(configured)
            ? SharpEmuPaths.UserPath("savedata")
            : configured;
        return Path.GetFullPath(root);
    }

    /// <summary>
    /// Imports saves written by the short-lived profile layout and by the old
    /// numeric-user layout. Newer destination files are never overwritten.
    /// </summary>
    public static void MigrateLegacyLayout(string destinationRoot, string? profileRoot = null)
    {
        destinationRoot = Path.GetFullPath(destinationRoot);
        profileRoot ??= Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            "SharpEmu",
            "Saves");

        if (Directory.Exists(profileRoot) &&
            !string.Equals(Path.GetFullPath(profileRoot), destinationRoot, StringComparison.OrdinalIgnoreCase))
        {
            MergeDirectory(profileRoot, destinationRoot);
        }

        if (!Directory.Exists(destinationRoot))
        {
            return;
        }

        foreach (var userRoot in Directory.EnumerateDirectories(destinationRoot).ToArray())
        {
            if (!uint.TryParse(Path.GetFileName(userRoot), out _))
            {
                continue;
            }

            foreach (var titleRoot in Directory.EnumerateDirectories(userRoot))
            {
                MergeDirectory(titleRoot, Path.Combine(destinationRoot, Path.GetFileName(titleRoot)));
            }
        }
    }

    private static void MergeDirectory(string sourceRoot, string destinationRoot)
    {
        Directory.CreateDirectory(destinationRoot);
        foreach (var sourceFile in Directory.EnumerateFiles(sourceRoot))
        {
            var destinationFile = Path.Combine(destinationRoot, Path.GetFileName(sourceFile));
            if (!File.Exists(destinationFile) ||
                File.GetLastWriteTimeUtc(sourceFile) > File.GetLastWriteTimeUtc(destinationFile))
            {
                File.Copy(sourceFile, destinationFile, overwrite: true);
            }
        }

        foreach (var sourceDirectory in Directory.EnumerateDirectories(sourceRoot))
        {
            var destination = Path.Combine(destinationRoot, Path.GetFileName(sourceDirectory));
            // The save is not missing, it only waits to be put back. An old copy in its place would hide it for good.
            if (!HasOpenUndo(destination))
            {
                MergeDirectory(sourceDirectory, destination);
            }
        }
    }

    /// <summary>Per-title directory: <c>&lt;root&gt;/&lt;titleId&gt;</c>.</summary>
    public static string TitleRoot(string root, string titleId) =>
        Path.Combine(root, Sanitize(titleId));

    /// <summary>A single save slot: <c>&lt;titleRoot&gt;/&lt;dirName&gt;</c>.</summary>
    public static string SlotDir(string titleRoot, string dirName) =>
        Path.Combine(titleRoot, Sanitize(dirName));

    /// <summary>The directory of a SaveDataMemory slot: <c>sce_sdmemory</c>, <c>sce_sdmemory1</c>, ...</summary>
    public static string MemorySlotName(uint slotId) => slotId == 0 ? "sce_sdmemory" : $"sce_sdmemory{slotId}";

    /// <summary>The SaveDataMemory blob of a title's slot.</summary>
    public static string MemoryPath(string titleRoot, uint slotId = 0) =>
        Path.Combine(titleRoot, MemorySlotName(slotId), "memory.dat");

    public static string ParamPath(string slotDir) =>
        Path.Combine(slotDir, "sce_sys", "param.json");

    public static string IconPath(string slotDir) =>
        Path.Combine(slotDir, "sce_sys", "icon0.png");

    // Holds the states kept for an undo, next to the slots they belong to. The game's searches skip names that start with
    // "sce_". The name is longer than the 32 characters a save directory name can have, so no slot can be this folder.
    internal const string UndoFolder = "sce_undo_of_a_prepared_save_data_update";

    private static string UndoPath(string slotDir, string kind) =>
        Path.Combine(Path.GetDirectoryName(slotDir)!, UndoFolder, kind, Path.GetFileName(slotDir));

    /// <summary>Keeps the slot's present state, so that <see cref="Undo"/> can go back to it. Replaces an older one.</summary>
    public static void KeepForUndo(string slotDir)
    {
        // Both copies at once are an undo that was never finished, and the slot was created anew since. The earlier state is
        // then the only good copy of the old save, so it is not deleted.
        if (Directory.Exists(UndoPath(slotDir, "before")) && Directory.Exists(UndoPath(slotDir, "discarded")))
        {
            var aside = SetAside(slotDir, "before");
            Console.Error.WriteLine($"[SAVEDATA][WARN] The earlier state of '{slotDir}' was never put back, and there is a newer save now. The earlier one is kept in '{aside}'.");
        }

        DropUndo(slotDir);
        try
        {
            CopyDirectory(slotDir, UndoPath(slotDir, "before"));
        }
        catch
        {
            DropUndo(slotDir);
            throw;
        }
    }

    /// <summary>Puts the slot back to the state of the last <see cref="KeepForUndo"/>.</summary>
    public static void Undo(string slotDir)
    {
        var before = UndoPath(slotDir, "before");
        var discarded = UndoPath(slotDir, "discarded");
        var present = Directory.Exists(slotDir);
        if (present)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(discarded)!);
            Directory.Move(slotDir, discarded);
        }

        try
        {
            Directory.Move(before, slotDir);
        }
        catch when (present)
        {
            Directory.Move(discarded, slotDir);
            throw;
        }

        DropDiscarded(slotDir);
    }

    /// <summary>
    /// True when an <see cref="Undo"/> of the slot ended between its two renames, because the process died there or the
    /// second one failed: the slot is gone and its earlier state is still kept. A kept state without a discarded one is no
    /// such case: the slot was deleted since.
    /// </summary>
    public static bool HasOpenUndo(string slotDir) =>
        !Directory.Exists(slotDir) &&
        Directory.Exists(UndoPath(slotDir, "before")) &&
        Directory.Exists(UndoPath(slotDir, "discarded"));

    /// <summary>
    /// Finishes each open undo of a title (<see cref="HasOpenUndo"/>). Without this the save would be lost with the next
    /// update. Returns the slots that had one, each with the error that kept it from being put back, or null.
    /// </summary>
    public static IReadOnlyList<(string SlotDir, Exception? Error)> FinishInterruptedUndos(string titleRoot)
    {
        var discardedRoot = Path.Combine(titleRoot, UndoFolder, "discarded");
        if (!Directory.Exists(discardedRoot))
        {
            return [];
        }

        var slots = new List<(string, Exception?)>();
        foreach (var name in Directory.EnumerateDirectories(discardedRoot).Select(Path.GetFileName).ToArray())
        {
            var slotDir = Path.Combine(titleRoot, name!);
            if (!HasOpenUndo(slotDir))
            {
                continue;
            }

            try
            {
                Directory.Move(UndoPath(slotDir, "before"), slotDir);
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                slots.Add((slotDir, exception));
                continue;
            }

            DropDiscarded(slotDir);
            slots.Add((slotDir, null));
        }

        return slots;
    }

    /// <summary>Forgets the state <see cref="KeepForUndo"/> kept: the slot stays as it is.</summary>
    public static void DropUndo(string slotDir)
    {
        Drop(slotDir, "before");
        Drop(slotDir, "discarded");
    }

    // The save is back in its place, and a discarded copy that stays behind does not change that.
    private static void DropDiscarded(string slotDir)
    {
        try
        {
            Drop(slotDir, "discarded");
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[SAVEDATA][WARN] '{slotDir}' is back to its earlier state, but what was discarded cannot be deleted: {exception.Message}");
        }
    }

    // A copy that cannot be deleted is moved out of the way, or it would block every later update of the save.
    private static void Drop(string slotDir, string kind)
    {
        var path = UndoPath(slotDir, kind);
        if (!Directory.Exists(path))
        {
            return;
        }

        try
        {
            Directory.Delete(path, recursive: true);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            var aside = SetAside(slotDir, kind);
            Console.Error.WriteLine($"[SAVEDATA][WARN] Cannot delete an old copy of '{slotDir}', so it stays in '{aside}': {exception.Message}");
        }
    }

    // Moves a copy to where neither an update nor FinishInterruptedUndos looks for one.
    private static string SetAside(string slotDir, string kind)
    {
        var aside = $"{UndoPath(slotDir, "aside")}.{kind}.{Guid.NewGuid():N}";
        Directory.CreateDirectory(Path.GetDirectoryName(aside)!);
        Directory.Move(UndoPath(slotDir, kind), aside);
        return aside;
    }

    // File.Copy clones on APFS, so a large save costs neither time nor space there.
    private static void CopyDirectory(string source, string destination)
    {
        Directory.CreateDirectory(destination);
        foreach (var file in Directory.EnumerateFiles(source))
        {
            File.Copy(file, Path.Combine(destination, Path.GetFileName(file)));
        }

        foreach (var directory in Directory.EnumerateDirectories(source))
        {
            CopyDirectory(directory, Path.Combine(destination, Path.GetFileName(directory)));
        }

        Directory.SetLastWriteTimeUtc(destination, Directory.GetLastWriteTimeUtc(source));
    }

    /// <summary>
    /// Replaces characters that are invalid in a host path segment. Empty or
    /// all-invalid input collapses to "default" so a bad guest name can never
    /// escape the save root or produce an empty segment.
    /// </summary>
    public static string Sanitize(string value)
    {
        if (string.IsNullOrEmpty(value))
        {
            return "default";
        }

        var invalid = Path.GetInvalidFileNameChars();
        Span<char> buffer = value.Length <= 128 ? stackalloc char[value.Length] : new char[value.Length];
        for (var i = 0; i < value.Length; i++)
        {
            var ch = value[i];
            buffer[i] = Array.IndexOf(invalid, ch) >= 0 ? '_' : ch;
        }

        var sanitized = new string(buffer).Trim();
        return string.IsNullOrWhiteSpace(sanitized) ? "default" : sanitized;
    }

    /// <summary>Reads a slot's metadata, or defaults if none has been written.</summary>
    public static SaveDataMetadata ReadMetadata(string slotDir)
    {
        var path = ParamPath(slotDir);
        if (File.Exists(path))
        {
            try
            {
                var parsed = JsonSerializer.Deserialize(File.ReadAllText(path), SaveDataMetadataContext.Default.SaveDataMetadata);
                if (parsed is not null)
                {
                    return parsed;
                }
            }
            catch (Exception exception) when (exception is JsonException or IOException or UnauthorizedAccessException)
            {
                if (exception is UnauthorizedAccessException)
                {
                    SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)exception);
                }

                // Fall through to defaults on a corrupt or unreadable metadata file.
            }
        }

        return SaveDataMetadata.CreateDefault(Path.GetFileName(slotDir.TrimEnd(Path.DirectorySeparatorChar)));
    }

    /// <summary>Writes a slot's metadata, creating <c>sce_sys/</c> as needed.</summary>
    public static void WriteMetadata(string slotDir, SaveDataMetadata metadata)
    {
        var path = ParamPath(slotDir);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllText(temporary, JsonSerializer.Serialize(metadata, SaveDataMetadataContext.Default.SaveDataMetadata));
            File.Move(temporary, path, overwrite: true);
        }
        finally
        {
            File.Delete(temporary);
        }
    }
}

/// <summary>PS5 save-slot metadata surfaced by sceSaveDataGetParam / the save UI.</summary>
public sealed record SaveDataMetadata
{
    [JsonPropertyName("title")]
    public string Title { get; init; } = "Saved Data";

    [JsonPropertyName("subTitle")]
    public string SubTitle { get; init; } = string.Empty;

    [JsonPropertyName("detail")]
    public string Detail { get; init; } = string.Empty;

    [JsonPropertyName("userParam")]
    public uint UserParam { get; init; }

    [JsonPropertyName("blocks")]
    public ulong Blocks { get; init; }

    public static SaveDataMetadata CreateDefault(string dirName) =>
        new() { Title = string.IsNullOrWhiteSpace(dirName) ? "Saved Data" : dirName };
}

[JsonSerializable(typeof(SaveDataMetadata))]
[JsonSourceGenerationOptions(WriteIndented = true)]
internal sealed partial class SaveDataMetadataContext : JsonSerializerContext
{
}
