// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers;
using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;

namespace SharpEmu.Libs.Media;

/// <summary>
/// SHARPEMU_TRACE_MOVIES=1: why a movie the title decodes itself (Bink) is late, empty or missing in the picture.
/// The process that runs the title finds a movie by the header in the bytes a read returned, wherever the movie lies in an
/// archive, and reports how long that movie's reads waited and ran (<c>[MEDIA][MOVIE]</c>). The process that draws reports
/// the decoded planes a draw samples (<c>[MEDIA][PLANES]</c>): all zero or not in guest memory, and how often they changed.
/// Together: reads that wait (the file is late), reads done and no planes drawn (the decoder is late), planes drawn while
/// they are zero (empty planes), planes that change under a picture that does not (a stale image). At most
/// <see cref="MaxLines"/> lines a process. <c>SHARPEMU_TRACE_MOVIES=&lt;hash,...&gt;</c> also names the programs that draw the
/// planes, for planes whose formats or sizes are not the usual ones.
/// </summary>
public sealed class MoviePlaybackTrace(Action<string> write, Func<long> clock, Func<ulong, bool>? named = null)
{
    public const int MaxLines = 4000;
    internal const int MaxMovies = 256;
    internal const int HeaderBytes = 36;
    // The reads after each header that get a line of their own; the others are summed over ReportSeconds.
    private const int OpeningReads = 8;
    private const int ReportSeconds = 2;
    private const int IdleReportSeconds = 30;
    private const int ScanBytes = 1024 * 1024;
    private const int MaxPlanes = 64;

    public static MoviePlaybackTrace? Shared { get; internal set; } =
        Create(Environment.GetEnvironmentVariable("SHARPEMU_TRACE_MOVIES"), Console.Error.WriteLine, Stopwatch.GetTimestamp);

    internal static MoviePlaybackTrace? Create(string? value, Action<string> write, Func<long> clock)
    {
        if (string.IsNullOrWhiteSpace(value) || value == "0") return null;
        var programs = new HashSet<ulong>();
        foreach (var part in value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (part == "1") continue;
            var digits = part.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? part[2..] : part;
            if (ulong.TryParse(digits, NumberStyles.HexNumber, CultureInfo.InvariantCulture, out var hash)) programs.Add(hash);
            else write($"[MEDIA][MOVIE] SHARPEMU_TRACE_MOVIES: '{part}' is neither 1 nor a program hash");
        }

        return new MoviePlaybackTrace(write, clock, programs.Contains);
    }

    /// <summary>Reads guest memory for the trace; false when the range cannot be read.</summary>
    public delegate bool ReadMemory(ulong address, Span<byte> destination);

    internal readonly record struct Header(string Tag, uint Frames, uint Width, uint Height, double FramesPerSecond, ulong Bytes);

    private sealed class Movie
    {
        public required int Number;
        public required string File;
        public required ulong Start;
        public required Header Header;
        public int LinesLeft;
        public long Reads, Bytes, WaitTicks, LongestWait, RunTicks, LongestRun, Reported;
        public ulong Reached;
    }

    private sealed class Plane
    {
        public ulong Hash;
        public bool Zero;
        public long Draws, Changes, Reported;
    }

    private readonly object _gate = new();
    private readonly HashSet<ulong> _described = [];
    private readonly List<Movie> _movies = [];
    private readonly Dictionary<ulong, Plane> _planes = [];
    private long _scannedReads, _scannedBytes, _unreadable, _scanReported = clock();
    private int _lines;
    private bool _moviesFull, _planesFull;

    /// <summary>
    /// A read of <paramref name="bytes"/> bytes at <paramref name="offset"/> of a file has landed at
    /// <paramref name="destination"/>. <paramref name="submitted"/> is when the title asked for it and
    /// <paramref name="started"/> when its turn came (0: at once, the caller waited for it).
    /// </summary>
    public void Read(string route, string? path, ulong offset, ulong bytes, ulong destination, long submitted, long started, ReadMemory memory)
    {
        if (bytes == 0 || path is null) return;
        var now = clock();
        if (started == 0) started = now;
        if (submitted == 0) submitted = started;
        lock (_gate)
        {
            _scannedReads++;
            _scannedBytes += (long)bytes;
            // A read of a movie's first byte is a new start of it: the header is looked at again.
            var movie = _movies.Find(known => known.File == path && offset > known.Start && offset - known.Start < known.Header.Bytes);
            if (movie is null)
            {
                movie = FindHeader(path, offset, bytes, destination, memory);
                if (movie is not null)
                {
                    movie.LinesLeft = OpeningReads;
                    movie.Reached = 0;
                    var h = movie.Header;
                    Write(string.Create(CultureInfo.InvariantCulture,
                        $"[MEDIA][MOVIE] #{movie.Number} header {h.Tag} {h.Width}x{h.Height} {h.FramesPerSecond:F2} fps frames={h.Frames} mb={h.Bytes / 1048576.0:F1} file={Path.GetFileName(path)}+0x{movie.Start:X}"));
                }
            }

            if (movie is not null) Account(movie, route, offset, bytes, started - submitted, now - started, now);
            if (now - _scanReported >= IdleReportSeconds * Stopwatch.Frequency)
            {
                _scanReported = now;
                Write(string.Create(CultureInfo.InvariantCulture,
                    $"[MEDIA][MOVIE] looked at reads={_scannedReads} mb={_scannedBytes / 1048576.0:F0} unreadable={_unreadable} movies={_movies.Count}"));
            }
        }
    }

    /// <summary>Whether the switch names this program: its first texture is taken for the luma plane.</summary>
    public bool Names(ulong program) => named?.Invoke(program) == true;

    /// <summary>The textures of a named program, once.</summary>
    public void Describe(ulong program, Func<string> textures)
    {
        lock (_gate)
        {
            if (_described.Add(program)) Write($"[MEDIA][PLANES] program=0x{program:X16} textures: {textures()}");
        }
    }

    /// <summary>
    /// A draw samples the planes of a decoded picture: <paramref name="address"/> is its luma plane, one byte a pixel.
    /// Returns without reading memory once the line limit is reached.
    /// </summary>
    public void Drawn(ulong program, ulong address, uint width, uint height, ReadMemory memory)
    {
        lock (_gate)
        {
            if (_lines >= MaxLines) return;
            // 16 pieces over the whole plane: enough to tell a picture from zeros and one picture from the next.
            const int pieces = 16, pieceBytes = 256;
            Span<byte> sample = stackalloc byte[pieceBytes];
            var step = (ulong)width * height / pieces;
            var hash = 14695981039346656037UL;
            var zero = true;
            for (var i = 0UL; i < pieces; i++)
            {
                if (!memory(address + step * i + step / 2, sample))
                {
                    _unreadable++;
                    continue;
                }

                zero &= !sample.ContainsAnyExcept((byte)0);
                foreach (var word in System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ulong>(sample))
                    hash = (hash ^ word) * 1099511628211UL;
            }

            var now = clock();
            string what;
            if (!_planes.TryGetValue(address, out var plane))
            {
                if (_planes.Count >= MaxPlanes)
                {
                    if (!_planesFull) Write($"[MEDIA][PLANES] more than {MaxPlanes} luma planes: the others are not reported");
                    _planesFull = true;
                    return;
                }

                _planes[address] = plane = new Plane { Hash = hash, Zero = zero };
                what = "first draw";
            }
            else
            {
                if (plane.Hash != hash) plane.Changes++;
                what = plane.Zero == zero ? "" : zero ? "became zero" : "became a picture";
                plane.Hash = hash;
                plane.Zero = zero;
            }

            plane.Draws++;
            if (what.Length == 0 && now - plane.Reported < ReportSeconds * Stopwatch.Frequency) return;
            plane.Reported = now;
            Write(string.Create(CultureInfo.InvariantCulture,
                $"[MEDIA][PLANES] luma=0x{address:X} {width}x{height} program=0x{program:X16} zero={(zero ? 1 : 0)} draws={plane.Draws} changes={plane.Changes} unreadable={_unreadable}{(what.Length == 0 ? "" : ": ")}{what}"));
        }
    }

    internal static bool TryParseHeader(ReadOnlySpan<byte> bytes, out Header header)
    {
        header = default;
        if (bytes.Length < HeaderBytes || !(bytes.StartsWith("KB2"u8) || bytes.StartsWith("BIK"u8)) ||
            !char.IsAsciiLetterLower((char)bytes[3]))
        {
            return false;
        }

        static uint Word(ReadOnlySpan<byte> bytes, int at) => BinaryPrimitives.ReadUInt32LittleEndian(bytes[at..]);
        // The size leaves out the tag and itself.
        uint size = Word(bytes, 4), frames = Word(bytes, 8), width = Word(bytes, 0x14), height = Word(bytes, 0x18);
        uint rate = Word(bytes, 0x1C), scale = Word(bytes, 0x20);
        if (size < HeaderBytes || frames is 0 or > 1_000_000 || width is < 16 or > 16384 || height is < 16 or > 16384 ||
            rate == 0 || scale == 0 || (double)rate / scale is < 1 or > 480)
        {
            return false;
        }

        header = new Header(System.Text.Encoding.ASCII.GetString(bytes[..4]), frames, width, height, (double)rate / scale, size + 8UL);
        return true;
    }

    // The first movie header in what the read returned, as a new movie or the one that starts there already.
    private Movie? FindHeader(string path, ulong offset, ulong bytes, ulong destination, ReadMemory memory)
    {
        var buffer = ArrayPool<byte>.Shared.Rent(ScanBytes);
        try
        {
            for (var at = 0UL; at + HeaderBytes <= bytes; at += ScanBytes - HeaderBytes)
            {
                var part = buffer.AsSpan(0, (int)Math.Min(bytes - at, ScanBytes));
                if (!memory(destination + at, part))
                {
                    _unreadable++;
                    return null;
                }

                for (var from = 0; from + HeaderBytes <= part.Length; from++)
                {
                    var next = NextTag(part[from..]);
                    if (next < 0) break;
                    from += next;
                    if (!TryParseHeader(part[from..], out var header)) continue;
                    var start = offset + at + (ulong)from;
                    var movie = _movies.Find(known => known.File == path && known.Start == start);
                    if (movie is not null) return movie;
                    if (_movies.Count >= MaxMovies)
                    {
                        if (!_moviesFull) Write($"[MEDIA][MOVIE] more than {MaxMovies} movies: the others are not reported");
                        _moviesFull = true;
                        return null;
                    }

                    movie = new Movie { Number = _movies.Count + 1, File = path, Start = start, Header = header };
                    _movies.Add(movie);
                    return movie;
                }
            }

            return null;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private static int NextTag(ReadOnlySpan<byte> bytes)
    {
        int second = bytes.IndexOf("KB2"u8), first = bytes.IndexOf("BIK"u8);
        return first < 0 || (second >= 0 && second < first) ? second : first;
    }

    private void Account(Movie movie, string route, ulong offset, ulong bytes, long wait, long run, long now)
    {
        movie.Reads++;
        movie.Bytes += (long)bytes;
        movie.WaitTicks += wait;
        movie.LongestWait = Math.Max(movie.LongestWait, wait);
        movie.RunTicks += run;
        movie.LongestRun = Math.Max(movie.LongestRun, run);
        movie.Reached = Math.Max(movie.Reached, Math.Min(movie.Header.Bytes, offset + bytes - movie.Start));
        if (movie.LinesLeft > 0) movie.LinesLeft--;
        else if (now - movie.Reported < ReportSeconds * Stopwatch.Frequency) return;

        static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;
        var part = (double)movie.Reached / movie.Header.Bytes;
        // Seconds: the share of the file that is read, taken as a share of the movie.
        Write(string.Create(CultureInfo.InvariantCulture,
            $"[MEDIA][MOVIE] #{movie.Number} {route} reads={movie.Reads} mb={movie.Bytes / 1048576.0:F2} reached={part * 100:F1}% " +
            $"({part * movie.Header.Frames / movie.Header.FramesPerSecond:F1} s) wait_ms={Ms(movie.WaitTicks) / movie.Reads:F0} wait_max_ms={Ms(movie.LongestWait):F0} " +
            $"read_ms={Ms(movie.RunTicks) / movie.Reads:F0} read_max_ms={Ms(movie.LongestRun):F0}"));
        movie.Reported = now;
        movie.Reads = movie.Bytes = movie.WaitTicks = movie.LongestWait = movie.RunTicks = movie.LongestRun = 0;
    }

    private void Write(string line)
    {
        if (_lines >= MaxLines) return;
        write(++_lines == MaxLines ? $"[MEDIA][MOVIE] {MaxLines} lines written: the trace stops here" : line);
    }
}
