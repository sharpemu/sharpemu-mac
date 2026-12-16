// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Text;
using System.Diagnostics;
using System.Globalization;
using System.IO.MemoryMappedFiles;
using System.Runtime.CompilerServices;
using System.Text;
using SharpEmu.Logging;

namespace SharpEmu.Libs.Pad;

/// <summary>The launcher's end of the live input-settings channel to one running game.</summary>
public interface ILauncherInputSettingsChannel : IDisposable
{
    /// <summary>The variable that tells the game where the channel is.</summary>
    KeyValuePair<string, string> ChildEnvironment { get; }

    void SendToGame(InputSettings settings);

    bool TryReceiveFromGame(out InputSettings? settings);

    /// <summary>Offers one line of the game's standard output; true when it carried the channel's message and must not
    /// be shown as output.</summary>
    bool OfferOutputLine(string line);
}

/// <summary>The game's end of the live input-settings channel.</summary>
public interface IGameInputSettingsChannel : IDisposable
{
    bool TryReceiveFromLauncher(out InputSettings? settings);

    void SendToLauncher(InputSettings settings);
}

/// <summary>
/// Which live input-settings channel a process uses. The launcher creates one per game; the game finds it from the
/// variable the launcher set. A Windows launcher shares a section handle (<see cref="InputSettingsChannel"/>), any other
/// shares a file (<see cref="InputSettingsFileChannel"/>), which the macOS sandbox grants the game read access to.
/// A game started without a launcher has neither and keeps the settings it was launched with.
/// </summary>
public static class InputSettingsChannels
{
    private static readonly SharpEmuLogger Log = SharpEmuLog.For("Pad");

    /// <summary>Creates the launcher's end for one game; null (logged) when it cannot be made, and changes made while
    /// the game runs then reach it at its next launch only.</summary>
    public static ILauncherInputSettingsChannel? CreateForLaunch(string dataRoot)
    {
        try
        {
            return OperatingSystem.IsWindows()
                ? InputSettingsChannel.Create()
                : InputSettingsFileChannel.Create(dataRoot);
        }
        catch (Exception exception) when (exception is InvalidOperationException or IOException or UnauthorizedAccessException)
        {
            Log.Warn($"Input settings changed while the game runs will not reach it: {exception.Message}");
            return null;
        }
    }

    /// <summary>Opens the game's end from the launcher's variable; null when the game was started without one.</summary>
    public static IGameInputSettingsChannel? OpenForGame()
    {
        if (Environment.GetEnvironmentVariable(InputSettingsFileChannel.EnvironmentVariable) is { Length: > 0 } path)
        {
            return InputSettingsFileChannel.Open(path);
        }

        return OperatingSystem.IsWindows() ? InputSettingsChannel.OpenFromEnvironment() : null;
    }
}

/// <summary>
/// One seqlock-guarded slot holding an <see cref="InputSettings"/> as JSON: an int sequence (odd while written), an int
/// length, then the bytes. One writer per slot; readers retry while it is odd or changed under them, so a reader never
/// takes a torn update, and a sequence already seen is not read again.
/// </summary>
internal static unsafe class InputSettingsSlot
{
    public const int HeaderSize = 8;
    private const int ReadAttempts = 64;
    private static readonly SharpEmuLogger Log = SharpEmuLog.For("Pad");

    public static void Write(byte* slot, int capacity, InputSettings settings)
    {
        var json = Encoding.UTF8.GetBytes(settings.Serialize());
        if (json.Length > capacity)
        {
            Log.Warn($"The input settings ({json.Length} bytes) do not fit the {capacity}-byte channel to the other process and were not sent.");
            return;
        }

        Interlocked.Increment(ref *(int*)slot);
        Unsafe.WriteUnaligned(slot + 4, json.Length);
        json.CopyTo(new Span<byte>(slot + HeaderSize, json.Length));
        Interlocked.Increment(ref *(int*)slot);
    }

    public static bool TryRead(byte* slot, int capacity, ref int sequenceSeen, out InputSettings? settings)
    {
        settings = null;
        for (var attempt = 0; attempt < ReadAttempts; attempt++)
        {
            var before = Volatile.Read(ref *(int*)slot);
            if (before == sequenceSeen)
            {
                return false;
            }

            if ((before & 1) != 0)
            {
                Thread.SpinWait(16);
                continue;
            }

            var length = Unsafe.ReadUnaligned<int>(slot + 4);
            if (length < 0 || length > capacity)
            {
                return false;
            }

            var json = new ReadOnlySpan<byte>(slot + HeaderSize, length).ToArray();
            Interlocked.MemoryBarrier();
            if (Volatile.Read(ref *(int*)slot) != before)
            {
                continue;
            }

            sequenceSeen = before;
            settings = InputSettings.Parse(Encoding.UTF8.GetString(json));
            return true;
        }

        return false;
    }
}

/// <summary>
/// The live input-settings channel off Windows. Launcher to game: a small file the launcher maps read-write and the game
/// maps read-only (the Seatbelt plan grants the game read access to that one file, <c>SandboxPlan</c>), holding one
/// <see cref="InputSettingsSlot"/> behind a magic and layout version, so updates are atomic (no torn reads) and cost the
/// game one shared-memory load per poll. Game to launcher: one checksummed line on the game's standard output, which the
/// launcher already reads, so the sandbox needs no write grant; a line that fails its length or checksum is dropped,
/// logged and counted, never parsed into settings. The file lives under <c>user/input-channel/</c>, named after the
/// launcher's process id; the launcher deletes it when the game exits, and files of launchers no longer running are
/// removed when the next one is created.
/// </summary>
public sealed unsafe class InputSettingsFileChannel : ILauncherInputSettingsChannel, IGameInputSettingsChannel
{
    public const string EnvironmentVariable = "SHARPEMU_INPUT_CHANNEL_FILE";
    public const string DirectoryName = "input-channel";
    public const int SlotCapacity = 64 * 1024;

    /// <summary>Prefix of the game-to-launcher line: record separator, tag, version.</summary>
    public const string LinePrefix = "\u001e[SHARPEMU-INPUT-SETTINGS v1] ";

    private const uint Magic = 0x43495046; // "FPIC"
    private const int LayoutVersion = 1;
    private const int FileHeaderSize = 64;
    private const int FileSize = FileHeaderSize + InputSettingsSlot.HeaderSize + SlotCapacity;

    private static readonly SharpEmuLogger Log = SharpEmuLog.For("Pad");
    private static long _rejectedLines;
    private static long _unreadableChannels;

    private readonly object _gate = new();
    private readonly Queue<InputSettings> _fromGame = new();
    private readonly bool _launcherSide;
    private readonly Action<string> _writeLine;
    private MemoryMappedFile? _file;
    private MemoryMappedViewAccessor? _view;
    private byte* _pointer;
    private int _sequenceSeen;

    private InputSettingsFileChannel(string path, MemoryMappedFile file, MemoryMappedViewAccessor view, bool launcherSide, Action<string>? writeLine)
    {
        Path = path;
        _file = file;
        _view = view;
        _launcherSide = launcherSide;
        _writeLine = writeLine ?? (line => Console.Out.WriteLine(line));
        byte* pointer = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref pointer);
        _pointer = pointer + view.PointerOffset;
    }

    /// <summary>Lines from a game that failed their length or checksum, process-wide.</summary>
    public static long RejectedLines => Interlocked.Read(ref _rejectedLines);

    /// <summary>Channel files a game could not open or that held another layout, process-wide.</summary>
    public static long UnreadableChannels => Interlocked.Read(ref _unreadableChannels);

    public string Path { get; }

    public KeyValuePair<string, string> ChildEnvironment => new(EnvironmentVariable, Path);

    /// <summary>The folder channel files live in, under the data root's <c>user</c> folder.</summary>
    public static string DirectoryFor(string dataRoot) => System.IO.Path.Combine(dataRoot, "user", DirectoryName);

    /// <summary>Creates the launcher's end: a new file in <see cref="DirectoryFor"/> owned by this process.</summary>
    public static InputSettingsFileChannel Create(string dataRoot)
    {
        var directory = DirectoryFor(dataRoot);
        Directory.CreateDirectory(directory);
        RemoveAbandoned(directory);
        var path = System.IO.Path.Combine(
            directory,
            $"{Environment.ProcessId.ToString(CultureInfo.InvariantCulture)}-{Guid.NewGuid():N}.bin");
        var stream = new FileStream(path, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.Read);
        MemoryMappedFile? file = null;
        try
        {
            stream.SetLength(FileSize);
            file = MemoryMappedFile.CreateFromFile(stream, null, FileSize, MemoryMappedFileAccess.ReadWrite, HandleInheritability.None, leaveOpen: false);
            var view = file.CreateViewAccessor(0, FileSize, MemoryMappedFileAccess.ReadWrite);
            var channel = new InputSettingsFileChannel(path, file, view, launcherSide: true, writeLine: null);
            Unsafe.WriteUnaligned(channel._pointer + 4, LayoutVersion);
            Volatile.Write(ref *(uint*)channel._pointer, Magic);
            return channel;
        }
        catch
        {
            file?.Dispose();
            stream.Dispose();
            TryDelete(path);
            throw;
        }
    }

    /// <summary>Opens the game's end read-only; null (logged, counted) when the file cannot be read or holds another layout.</summary>
    public static InputSettingsFileChannel? Open(string path, Action<string>? writeLine = null)
    {
        MemoryMappedFile? file = null;
        try
        {
            var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            if (stream.Length < FileSize)
            {
                stream.Dispose();
                return Unreadable(path, $"it is {stream.Length} bytes, not {FileSize}");
            }

            file = MemoryMappedFile.CreateFromFile(stream, null, 0, MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: false);
            var view = file.CreateViewAccessor(0, FileSize, MemoryMappedFileAccess.Read);
            var channel = new InputSettingsFileChannel(path, file, view, launcherSide: false, writeLine);
            if (Volatile.Read(ref *(uint*)channel._pointer) != Magic || Unsafe.ReadUnaligned<int>(channel._pointer + 4) != LayoutVersion)
            {
                channel.Dispose();
                return Unreadable(path, "it holds another channel layout");
            }

            return channel;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            file?.Dispose();
            return Unreadable(path, exception.Message);
        }
    }

    public void SendToGame(InputSettings settings)
    {
        lock (_gate)
        {
            if (_pointer is null || !_launcherSide)
            {
                return;
            }

            InputSettingsSlot.Write(_pointer + FileHeaderSize, SlotCapacity, settings);
        }
    }

    public bool TryReceiveFromLauncher(out InputSettings? settings)
    {
        lock (_gate)
        {
            settings = null;
            return _pointer is not null && !_launcherSide &&
                InputSettingsSlot.TryRead(_pointer + FileHeaderSize, SlotCapacity, ref _sequenceSeen, out settings);
        }
    }

    public void SendToLauncher(InputSettings settings) => _writeLine(EncodeLine(settings));

    public bool TryReceiveFromGame(out InputSettings? settings)
    {
        lock (_gate)
        {
            return _fromGame.TryDequeue(out settings);
        }
    }

    public bool OfferOutputLine(string line)
    {
        if (!line.StartsWith(LinePrefix, StringComparison.Ordinal))
        {
            return false;
        }

        if (TryDecodeLine(line, out var settings))
        {
            lock (_gate)
            {
                _fromGame.Enqueue(settings!);
            }
        }
        else
        {
            Interlocked.Increment(ref _rejectedLines);
            Log.Warn("The game sent input settings that failed their length or checksum; they were ignored.");
        }

        return true;
    }

    /// <summary>The game-to-launcher line: prefix, byte length, FNV-1a 64 checksum (hex), base64 of the JSON.</summary>
    public static string EncodeLine(InputSettings settings)
    {
        var json = Encoding.UTF8.GetBytes(settings.Serialize());
        return string.Create(CultureInfo.InvariantCulture, $"{LinePrefix}{json.Length} {Checksum(json):x16} {Convert.ToBase64String(json)}");
    }

    public static bool TryDecodeLine(string line, out InputSettings? settings)
    {
        settings = null;
        var parts = line[LinePrefix.Length..].Split(' ');
        if (parts.Length != 3 ||
            !int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out var length) ||
            length is < 0 or > SlotCapacity ||
            !ulong.TryParse(parts[1], NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out var checksum) ||
            Base64.GetMaxDecodedFromUtf8Length(parts[2].Length) < length)
        {
            return false;
        }

        var json = new byte[Base64.GetMaxDecodedFromUtf8Length(parts[2].Length)];
        if (!Convert.TryFromBase64String(parts[2], json, out var written) || written != length || Checksum(json.AsSpan(0, length)) != checksum)
        {
            return false;
        }

        settings = InputSettings.Parse(Encoding.UTF8.GetString(json, 0, length));
        return true;
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_view is null)
            {
                return;
            }

            _view.SafeMemoryMappedViewHandle.ReleasePointer();
            _view.Dispose();
            _file?.Dispose();
            _view = null;
            _file = null;
            _pointer = null;
            if (_launcherSide)
            {
                TryDelete(Path);
            }
        }
    }

    private static ulong Checksum(ReadOnlySpan<byte> bytes)
    {
        var hash = 14695981039346656037UL;
        foreach (var value in bytes)
        {
            hash = (hash ^ value) * 1099511628211UL;
        }

        return hash;
    }

    private static InputSettingsFileChannel? Unreadable(string path, string reason)
    {
        Interlocked.Increment(ref _unreadableChannels);
        Log.Warn($"The live input-settings channel {path} cannot be read ({reason}); input settings changed while the game runs will not reach it.");
        return null;
    }

    // Files named after a launcher process that no longer runs are left over from a crash.
    private static void RemoveAbandoned(string directory)
    {
        foreach (var file in Directory.EnumerateFiles(directory, "*.bin"))
        {
            var name = System.IO.Path.GetFileName(file);
            var dash = name.IndexOf('-');
            if (dash <= 0 || !int.TryParse(name.AsSpan(0, dash), NumberStyles.None, CultureInfo.InvariantCulture, out var owner) ||
                owner == Environment.ProcessId || IsRunning(owner))
            {
                continue;
            }

            TryDelete(file);
        }
    }

    private static bool IsRunning(int processId)
    {
        try
        {
            using var process = Process.GetProcessById(processId);
            return !process.HasExited;
        }
        catch (ArgumentException)
        {
            return false;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    private static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Log.Warn($"The input-settings channel file {path} could not be removed: {exception.Message}");
        }
    }
}
