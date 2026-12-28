// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using Microsoft.Win32.SafeHandles;
using SharpEmu.Logging;

namespace SharpEmu.HLE.FileSystem.Pkg;

// The stored bytes of packages on slow drives, kept on the drive of the data root from one session to the next
// (SHARPEMU_PACKAGE_CACHE_GB). It sits below everything that decodes, where a package file is read: what a read brought is
// what it keeps. The folder is opened with the first package that uses it and closed with the last.
public sealed class PackageBlockCache
{
    public const string Variable = "SHARPEMU_PACKAGE_CACHE_GB";
    private const string Prefix = "[PKG][CACHE]";
    private const double MaximumGigabytes = 1024;
    private const double MinimumGigabytes = 0.125;

    private static readonly Lazy<PackageBlockCache?> FromVariable = new(static () =>
        FromSetting(Environment.GetEnvironmentVariable(Variable), SharpEmuPaths.UserPath("package_cache"), Console.Error.WriteLine));

    private readonly PackageBlockStore.Options _options;
    private readonly Func<string, string?> _volumeOf;
    private readonly Func<SafeFileHandle, long> _changeTimeOf;
    private readonly object _gate = new();
    private PackageBlockStore? _store;
    private int _users;
    private bool _refused;

    internal PackageBlockCache(PackageBlockStore.Options options, Func<string, string?>? volumeOf = null, Func<SafeFileHandle, long>? changeTimeOf = null)
    {
        _options = options;
        _volumeOf = volumeOf ?? HostVolumes.Of;
        _changeTimeOf = changeTimeOf ?? HostVolumes.ChangeTime;
    }

    // The cache SHARPEMU_PACKAGE_CACHE_GB asks for; null when it does not.
    public static PackageBlockCache? Configured => FromVariable.Value;

    // For tests: the open folder.
    internal PackageBlockStore? OpenStore
    {
        get
        {
            lock (_gate)
            {
                return _store;
            }
        }
    }

    internal static PackageBlockCache? FromSetting(string? setting, string directory, Action<string> log)
    {
        if (string.IsNullOrWhiteSpace(setting))
        {
            return null;
        }

        if (!double.TryParse(setting, NumberStyles.AllowDecimalPoint | NumberStyles.AllowLeadingWhite | NumberStyles.AllowTrailingWhite, CultureInfo.InvariantCulture, out var gigabytes) ||
            (gigabytes != 0 && !(gigabytes >= MinimumGigabytes && gigabytes <= MaximumGigabytes)))
        {
            log(string.Create(CultureInfo.InvariantCulture,
                $"{Prefix}[WARN] {Variable}={setting} is not a size from {MinimumGigabytes} to {MaximumGigabytes}: the package cache is off."));
            return null;
        }

        if (gigabytes == 0)
        {
            return null;
        }

        var cap = (long)(gigabytes * (1L << 30));
        return new PackageBlockCache(new PackageBlockStore.Options
        {
            Directory = directory,
            CapBytes = cap,
            // Small enough that what goes at the limit is a small part of it, large enough that the files stay few.
            SegmentBytes = Math.Clamp(cap / 64, 16L << 20, 1L << 30),
            Log = log,
        });
    }

    // What the package reads through, until it disposes it; null, with a line in the log, when the package gains nothing from
    // the cache or the cache cannot be used.
    internal PackageBlocks? Attach(PackageSource source, string path)
    {
        lock (_gate)
        {
            if (_refused)
            {
                return null;
            }

            var volume = _volumeOf(path);
            if (volume is null || volume == _volumeOf(_options.Directory))
            {
                _options.Log(volume is null
                    ? $"{Prefix}[WARN] Off for {path}: the host does not say which volume it is on."
                    : $"{Prefix} Off for {path}: it is on the volume of the cache ({_options.Directory}).");
                return null;
            }

            UInt128 identity;
            try
            {
                identity = source.Identity(_changeTimeOf);
            }
            catch (Exception exception) when (exception is IOException or InvalidDataException or UnauthorizedAccessException)
            {
                _options.Log($"{Prefix}[WARN] Off for {path}: {exception.Message}");
                return null;
            }

            _store ??= PackageBlockStore.TryOpen(_options);
            if (_store is null)
            {
                _refused = true;
                return null;
            }

            _users++;
            return new PackageBlocks(this, _store, _store.Package(identity));
        }
    }

    internal void Release()
    {
        lock (_gate)
        {
            if (--_users == 0)
            {
                _store!.Dispose();
                _store = null;
            }
        }
    }
}

// One package's part of the cache. Every member is safe to call from several threads at once.
internal sealed class PackageBlocks(PackageBlockCache cache, PackageBlockStore store, int package) : IDisposable
{
    private int _disposed;

    // Fills the buffer from its start as far as the cache holds the bytes at offset; returns how many.
    public int Read(long offset, Span<byte> buffer) => store.Read(package, offset, buffer);

    // Keeps bytes just read from the package, unless the cache is busy.
    public void Store(long offset, ReadOnlySpan<byte> bytes) => store.Store(package, offset, bytes);

    // Forgets the bytes, which turned out to be wrong, for this session and the later ones.
    public void Drop(long offset, int length) => store.Drop(package, offset, length);

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            cache.Release();
        }
    }
}
