// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Collections;
using System.IO.Hashing;
using System.Text;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.Pipelines;

/// <summary>
/// What a recorded compute program came to: the key of its translation in the translations folder, the key of its source in
/// the backend's archive and the hash that names the source among this session's modules.
/// </summary>
public readonly record struct ComputePrewarmResult(UInt128 LibraryKey, ulong SourceHash, string TranslationKey);

/// <summary>
/// What every recorded compute program came to, by the record's identity, beside the prewarm list. A start whose shaders are
/// all on disk decoded and planned every record again only to find out that its translation and its library are there: one
/// title's 2,580 records took six threads 33 s of its splash screen at every start, and compiled nothing. With the index a
/// start asks for the two files and is done.
/// </summary>
/// <remarks>
/// The file holds for one <see cref="Stamp"/>, everything besides the record that decides the two keys; another stamp starts
/// it empty. An entry also names the device data loads its program had learned (they change its plan). A wrong entry cannot
/// change a picture: a session derives the keys of what it runs itself. It would leave a program cold, so the prewarm checks
/// the entries of the programs it prepares behind the game, and drops the file when one differs (<see cref="Discard"/>).
/// </remarks>
public sealed class ComputePrewarmIndex
{
    public const string FileSuffix = ".results";
    private const uint Magic = 0x58495053;    // "SPIX"
    private const int HeaderBytes = 4 + 16;
    private const int KeyBytes = 32;
    // Identity, learned loads, library key, source hash, translation key, then the hash of all of it.
    private const int EntryBytes = 8 + 8 + 16 + 8 + KeyBytes + 8;

    private readonly object _gate = new();
    private readonly string _path;
    private readonly UInt128 _stamp;
    private readonly Dictionary<ulong, (ulong Learned, ComputePrewarmResult Result)> _entries = [];
    private readonly List<byte[]> _unwritten = [];
    private bool _fileIsCurrent;
    private bool _discarded;

    private ComputePrewarmIndex(string path, UInt128 stamp)
    {
        _path = path;
        _stamp = stamp;
    }

    /// <summary>SHARPEMU_SHADER_PREWARM_INDEX=0 plans every recorded program at every start again.</summary>
    public static bool Enabled { get; } = Environment.GetEnvironmentVariable("SHARPEMU_SHADER_PREWARM_INDEX") != "0";

    public int Count
    {
        get
        {
            lock (_gate) return _entries.Count;
        }
    }

    /// <summary>
    /// Everything besides a record that decides its keys: the translation cache's own key prefix, the code that plans a record
    /// and builds its request, the host's answers (<paramref name="host"/>) and every SHARPEMU_ switch that is set. The
    /// switches are taken whole rather than from a list somebody has to keep; only those that cannot decide a plan are left
    /// out, logs and paths, which differ from run to run.
    /// </summary>
    public static string Stamp(string host) => Stamp(host, Environment.GetEnvironmentVariables());

    internal static string Stamp(string host, IDictionary variables)
    {
        var stamp = new StringBuilder(host)
            .Append('|').Append(TranslationCache.KeyPrefix)
            .Append('|').Append(AssemblyCodeIdentity.Of(typeof(ComputePrewarmIndex).Assembly))
            .Append('|').Append(AssemblyCodeIdentity.Of(typeof(ShaderResourcePlan).Assembly));
        foreach (var name in variables.Keys.Cast<string>().Order(StringComparer.Ordinal))
        {
            if (name.StartsWith("SHARPEMU_", StringComparison.Ordinal) && !name.StartsWith("SHARPEMU_LOG_", StringComparison.Ordinal) &&
                variables[name] is string value && !Path.IsPathRooted(value))
            {
                stamp.Append('|').Append(name).Append('=').Append(value);
            }
        }

        return stamp.ToString();
    }

    public static ComputePrewarmIndex Open(string directory, string stamp)
    {
        var index = new ComputePrewarmIndex(
            Path.Combine(directory, ShaderPrewarmList.Stem + FileSuffix),
            XxHash128.HashToUInt128(Encoding.UTF8.GetBytes(stamp)));
        try
        {
            index.Load();
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[LOADER][WARN] Shader prewarm results could not be read: {exception.Message}");
        }

        return index;
    }

    public bool TryGet(ComputePrewarmRecord record, out ComputePrewarmResult result)
    {
        var identity = ShaderPrewarmList.Identity(record);
        lock (_gate)
        {
            if (_entries.TryGetValue(identity, out var entry) && entry.Learned == LearnedLoads(record.Hash))
            {
                result = entry.Result;
                return true;
            }
        }

        result = default;
        return false;
    }

    /// <summary>Keeps what <paramref name="record"/> came to; <see cref="Flush"/> writes it.</summary>
    /// <param name="learned"><see cref="LearnedLoads"/> of the program from before it was planned.</param>
    public void Add(ComputePrewarmRecord record, ulong learned, ComputePrewarmResult result)
    {
        if (result.TranslationKey.Length != KeyBytes * 2) return;
        var identity = ShaderPrewarmList.Identity(record);
        var bytes = new byte[EntryBytes];
        BinaryPrimitives.WriteUInt64LittleEndian(bytes, identity);
        BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(8), learned);
        BinaryPrimitives.WriteUInt128LittleEndian(bytes.AsSpan(16), result.LibraryKey);
        BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(32), result.SourceHash);
        Convert.FromHexString(result.TranslationKey, bytes.AsSpan(40, KeyBytes), out _, out _);
        BinaryPrimitives.WriteUInt64LittleEndian(bytes.AsSpan(EntryBytes - 8), XxHash3.HashToUInt64(bytes.AsSpan(0, EntryBytes - 8)));
        lock (_gate)
        {
            if (_discarded || (_entries.TryGetValue(identity, out var held) && held == (learned, result))) return;
            _entries[identity] = (learned, result);
            _unwritten.Add(bytes);
        }
    }

    /// <summary>Appends what <see cref="Add"/> kept since the last call.</summary>
    public void Flush()
    {
        lock (_gate)
        {
            if (_discarded || _unwritten.Count == 0) return;
            try
            {
                using var file = new FileStream(_path, _fileIsCurrent ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.Read);
                if (!_fileIsCurrent)
                {
                    Span<byte> header = stackalloc byte[HeaderBytes];
                    BinaryPrimitives.WriteUInt32LittleEndian(header, Magic);
                    BinaryPrimitives.WriteUInt128LittleEndian(header[4..], _stamp);
                    file.Write(header);
                }

                foreach (var entry in _unwritten) file.Write(entry);
                _fileIsCurrent = true;
                _unwritten.Clear();
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                Console.Error.WriteLine($"[LOADER][WARN] Shader prewarm results could not be written: {exception.Message}");
            }
        }
    }

    /// <summary>Deletes the file and keeps nothing more this session: an entry was not what its record came to.</summary>
    public void Discard()
    {
        lock (_gate)
        {
            if (_discarded) return;
            _discarded = true;
            _entries.Clear();
            _unwritten.Clear();
            try
            {
                File.Delete(_path);
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                Console.Error.WriteLine($"[LOADER][WARN] Shader prewarm results could not be dropped: {exception.Message}");
            }
        }
    }

    private void Load()
    {
        if (!File.Exists(_path)) return;
        var bytes = File.ReadAllBytes(_path);
        if (bytes.Length < HeaderBytes || BinaryPrimitives.ReadUInt32LittleEndian(bytes) != Magic ||
            BinaryPrimitives.ReadUInt128LittleEndian(bytes.AsSpan(4)) != _stamp)
        {
            return;
        }

        var end = HeaderBytes;
        for (; end + EntryBytes <= bytes.Length; end += EntryBytes)
        {
            var entry = bytes.AsSpan(end, EntryBytes);
            // A torn append ends the entries here; the file is cut to the whole ones below.
            if (XxHash3.HashToUInt64(entry[..^8]) != BinaryPrimitives.ReadUInt64LittleEndian(entry[^8..])) break;
            _entries[BinaryPrimitives.ReadUInt64LittleEndian(entry)] = (
                BinaryPrimitives.ReadUInt64LittleEndian(entry[8..]),
                new ComputePrewarmResult(
                    BinaryPrimitives.ReadUInt128LittleEndian(entry[16..]),
                    BinaryPrimitives.ReadUInt64LittleEndian(entry[32..]),
                    Convert.ToHexString(entry.Slice(40, KeyBytes))));
        }

        _fileIsCurrent = true;
        if (end == bytes.Length) return;
        using var file = new FileStream(_path, FileMode.Open, FileAccess.Write, FileShare.Read);
        file.SetLength(end);
    }

    /// <summary>The loads of a program that its plan leaves to the device (DeviceDataLoads), as one number; zero for none.</summary>
    public static ulong LearnedLoads(ulong hash)
    {
        if (DeviceDataLoads.For(hash) is not { Count: > 0 } loads) return 0;
        var hasher = new XxHash3();
        Span<byte> word = stackalloc byte[4];
        foreach (var load in loads.Order())
        {
            BinaryPrimitives.WriteInt32LittleEndian(word, load);
            hasher.Append(word);
        }

        return hasher.GetCurrentHashAsUInt64() | 1;
    }
}
