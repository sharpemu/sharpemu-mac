// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The scratch folder of a binary archive. Metal collects what is added to an archive in a folder
/// of its own, com.apple.gpuarchiver/gpuarchiver-XXXXXX in the user's cache directory, about 400 KB
/// with a single pipeline in it. Serializing the archive ends its use, the next pipeline starts
/// another folder, and neither that, nor releasing the archive, nor the end of the process removes
/// it (macOS 27.2). A title's first run writes thousands of archives, so more than a gigabyte
/// stayed behind; 180 GB had piled up in eight days on a machine that runs the tests.
///
/// The archive holds the path in an instance variable, and there is no public way to ask for it.
/// The variable is empty while every pipeline in the archive is one this process had built already:
/// serializing then makes the folder and forgets it within the call. Asking the archive for its
/// path beforehand makes the folder early, and serializing uses that one. Where a macOS has neither
/// the variable nor the question, nothing is removed and the log says so once. Only folders of our
/// own archives are ever removed: every program on the machine shares the directory.
/// </summary>
internal static partial class MetalArchiverFolder
{
    private const string PathVariable = "_archiveIDInt";
    private const string PathQuestion = "getArchiveIDWithErrorInternal:";
    private const string PathQuestionTypes = "@24@0:8^@16";
    private const string CacheFolder = "com.apple.gpuarchiver";
    private const string Prefix = "gpuarchiver-";

    private static readonly nint SelRelease = MetalNative.Selector("release");
    private static readonly nint SelPathQuestion = MetalNative.Selector(PathQuestion);
    private static int _unreadable;
    private static long _removed;
    private static long _notRemoved;

    /// <summary>Folders removed after use, and the ones that could not be; for tests and the closed line.</summary>
    internal static (long Removed, long NotRemoved) Counters => (Interlocked.Read(ref _removed), Interlocked.Read(ref _notRemoved));

    /// <summary>Called with each folder an archive is found to collect in, for tests.</summary>
    internal static Action<string>? Found { get; set; }

    /// <summary>The folder the archive collects in, or null when it has none now.</summary>
    internal static unsafe string? Of(nint archive)
    {
        if (archive == 0)
        {
            return null;
        }

        var variable = class_getInstanceVariable(object_getClass(archive), PathVariable);
        if (variable == 0 || Marshal.PtrToStringUTF8(ivar_getTypeEncoding(variable)) != "*")
        {
            WarnUnreadable();
            return null;
        }

        var path = Marshal.PtrToStringUTF8(*(nint*)(archive + ivar_getOffset(variable)));
        if (path is null || !IsScratch(path))
        {
            return null;
        }

        Found?.Invoke(path);
        return path;
    }

    /// <summary>The folder serializing the archive is going to use, made now when it has none yet.</summary>
    internal static unsafe string? ForSerializing(nint archive)
    {
        if (archive == 0)
        {
            return null;
        }

        if (Of(archive) is { } folder)
        {
            return folder;
        }

        var method = class_getInstanceMethod(object_getClass(archive), SelPathQuestion);
        if (method == 0 || Marshal.PtrToStringUTF8(method_getTypeEncoding(method)) != PathQuestionTypes)
        {
            WarnUnreadable();
            return null;
        }

        nint error = 0;
        MetalNative.SendVoid(archive, SelPathQuestion, (nint)(&error));
        return Of(archive);
    }

    /// <summary>Releases the archive and removes the folder it still collects in.</summary>
    internal static void Release(nint archive)
    {
        if (archive == 0)
        {
            return;
        }

        var folder = Of(archive);
        MetalNative.SendVoid(archive, SelRelease);
        Remove(folder);
    }

    /// <summary>Removes the folder, unless the archive collects in it still.</summary>
    internal static void RemoveUnlessUsed(nint archive, string? folder)
    {
        if (folder is not null && Of(archive) != folder)
        {
            Remove(folder);
        }
    }

    private static void Remove(string? folder)
    {
        if (folder is null)
        {
            return;
        }

        try
        {
            Directory.Delete(folder, recursive: true);
            Interlocked.Increment(ref _removed);
        }
        catch (DirectoryNotFoundException)
        {
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            if (Interlocked.Increment(ref _notRemoved) == 1)
            {
                Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] Metal's scratch folder of an archive could not be removed: {exception.Message}");
            }
        }
    }

    private static void WarnUnreadable()
    {
        if (Interlocked.Exchange(ref _unreadable, 1) == 0)
        {
            Console.Error.WriteLine(
                "[METAL-V2][ARCHIVE][WARN] This macOS does not tell where Metal collects a binary archive: " +
                "its scratch folders stay in the user's cache directory (com.apple.gpuarchiver).");
        }
    }

    // Nothing but a scratch folder of Metal's is ever removed, whatever the variable holds.
    private static bool IsScratch(string path) =>
        Path.GetFileName(path) is { } name && name.Length > Prefix.Length && name.StartsWith(Prefix, StringComparison.Ordinal) &&
        Path.GetFileName(Path.GetDirectoryName(path)) == CacheFolder;

    [LibraryImport("/usr/lib/libobjc.A.dylib")]
    private static partial nint object_getClass(nint instance);

    [LibraryImport("/usr/lib/libobjc.A.dylib", StringMarshalling = StringMarshalling.Utf8)]
    private static partial nint class_getInstanceVariable(nint type, string name);

    [LibraryImport("/usr/lib/libobjc.A.dylib")]
    private static partial nint class_getInstanceMethod(nint type, nint selector);

    [LibraryImport("/usr/lib/libobjc.A.dylib")]
    private static partial nint method_getTypeEncoding(nint method);

    [LibraryImport("/usr/lib/libobjc.A.dylib")]
    private static partial nint ivar_getOffset(nint variable);

    [LibraryImport("/usr/lib/libobjc.A.dylib")]
    private static partial nint ivar_getTypeEncoding(nint variable);
}
