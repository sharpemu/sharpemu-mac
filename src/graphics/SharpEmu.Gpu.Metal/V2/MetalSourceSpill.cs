// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Microsoft.Win32.SafeHandles;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Packed MSL sources that wait, some for the whole session, in a file of this process instead of in its heap. The file has
/// no name from the moment it is open, so it goes with the process however that ends. It starts over whenever nothing is
/// left in it. When it cannot be written the sources stay in memory, which is said once. Any thread.
/// </summary>
internal sealed class MetalSourceSpill(string folder, long limit = MetalSourceSpill.DefaultLimit) : IDisposable
{
    /// <summary>A long prewarm of an open-world title's 1,700 programs takes some 300 MB.</summary>
    internal const long DefaultLimit = 1L << 30;

    /// <summary>Where one source is: in the file, or (when <see cref="Kept"/> is set) in memory.</summary>
    internal readonly record struct Place(long Offset, int Length, byte[]? Kept);

    private readonly object _gate = new();
    private SafeFileHandle? _file;
    private bool _failed;
    private long _end;
    private int _count;
    private long _keptBytes;

    /// <summary>The bytes of the sources that are in memory after all.</summary>
    public long KeptBytes => Interlocked.Read(ref _keptBytes);

    /// <summary>The bytes the file takes.</summary>
    public long FileBytes => Interlocked.Read(ref _end);

    /// <summary>Puts a source away; null when there is no room for it.</summary>
    public Place? Put(byte[] packed)
    {
        SafeFileHandle? file;
        long offset;
        lock (_gate)
        {
            if (_end + packed.Length > limit)
            {
                return null;
            }

            file = Open();
            offset = _end;
            // In memory it takes part in the limit too.
            _end += packed.Length;
            _count++;
        }

        if (file is not null)
        {
            try
            {
                RandomAccess.Write(file, packed, offset);
                return new Place(offset, packed.Length, null);
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ObjectDisposedException)
            {
                Failed(exception);
            }
        }

        Interlocked.Add(ref _keptBytes, packed.Length);
        return new Place(offset, packed.Length, packed);
    }

    public byte[] Read(in Place place)
    {
        if (place.Kept is { } kept)
        {
            return kept;
        }

        var packed = new byte[place.Length];
        var file = Volatile.Read(ref _file) ?? throw new ObjectDisposedException(nameof(MetalSourceSpill));
        for (var read = 0; read < packed.Length;)
        {
            var count = RandomAccess.Read(file, packed.AsSpan(read), place.Offset + read);
            read += count > 0 ? count : throw new EndOfStreamException("The file of waiting MSL sources is shorter than what was written to it.");
        }

        return packed;
    }

    /// <summary>A source nobody reads again.</summary>
    public void Release(in Place place)
    {
        if (place.Kept is not null)
        {
            Interlocked.Add(ref _keptBytes, -place.Length);
        }

        lock (_gate)
        {
            if (--_count == 0)
            {
                _end = 0;
                if (_file is not null)
                {
                    RandomAccess.SetLength(_file, 0);
                }
            }
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            _file?.Dispose();
            _file = null;
            _failed = true;
        }
    }

    // Under the gate.
    private SafeFileHandle? Open()
    {
        if (_file is not null || _failed)
        {
            return _file;
        }

        try
        {
            var path = Path.Combine(folder, $"sharpemu-msl-{Environment.ProcessId}-{Guid.NewGuid():N}");
            _file = File.OpenHandle(path, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.Delete);
            File.Delete(path);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Failed(exception);
        }

        return _file;
    }

    private void Failed(Exception exception)
    {
        lock (_gate)
        {
            if (_failed)
            {
                return;
            }

            // What is in the file already is still read from it.
            _failed = true;
        }

        Console.Error.WriteLine($"[METAL-V2][ARCHIVE][WARN] MSL sources that wait to be stored stay in memory: {exception.Message}");
    }
}
