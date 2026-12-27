// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;
using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.HLE.GuestMemory;

/// <summary>
/// Finds in guest memory what a person drawn upside down is drawn from, while they are on screen: `set
/// SHARPEMU_POSE_SCAN=1` (another number for another scan) in the live command file searches the resident part of the
/// guest backing once, on a thread of its own, and writes pose-scan-*.txt to the logs folder. A rotation is three rows of
/// four floats whose first three are orthonormal: bone palettes (rows of 3x4 matrices, 48 bytes apart) and matrices of
/// four vectors (64 bytes) both begin with that, and in both the third row's third value is how far up "up" points.
/// Read only, and nothing runs without SHARPEMU_LIVE_CONTROL or SHARPEMU_LIVE_AB.
/// </summary>
public static unsafe class GuestPoseScan
{
    internal const int MinPaletteBones = 16;
    internal const float UpsideDown = -0.98f;
    internal const long MaxFileBytes = 16L * 1024 * 1024;
    private const int MaxScans = 8;
    private const int MaxDistinct = 65536;
    private const int MaxPalettes = 4096;
    private const int MaxAddresses = 8;
    private const int MaxContexts = 4096;
    private const int MaxContextsEach = 3;
    private const ulong ContextBytes = 256;
    private const ulong ChunkBytes = 1024 * 1024;
    private const ulong RotationBytes = 48;
    private const ulong MatrixBytes = 64;

    private static int _armed;
    private static int _running;
    private static int _scans;

    internal readonly record struct MatrixBits(UInt128 Row0, UInt128 Row1, UInt128 Row2, UInt128 Row3)
    {
        public float this[int index]
        {
            get
            {
                var row = (index >> 2) switch { 0 => Row0, 1 => Row1, 2 => Row2, _ => Row3 };
                return BitConverter.UInt32BitsToSingle((uint)(row >> ((index & 3) * 32)));
            }
        }

        /// <summary>Turned over about a level axis and nothing else: no tilt at all, as a constant gives and a clip does not.</summary>
        public bool Exact => this[10] == -1f && this[2] == 0f && this[6] == 0f && this[8] == 0f && this[9] == 0f;

        /// <summary>The level axis the half turn is about, in degrees from the first axis (0 to 180): the same read by rows or columns.</summary>
        public double AxisDegrees
        {
            get
            {
                var degrees = Math.Atan2(this[1] + this[4], this[0] - this[5]) * 90.0 / Math.PI;
                return degrees < 0 ? degrees + 180.0 : degrees;
            }
        }
    }

    /// <summary>A run of rotations one after the other. <see cref="Same"/>: how many equal the first (a rest pose has all).</summary>
    internal sealed record Palette(ulong Offset, int Bones, int Stride, int Down, int Same, float MeanX, float MeanY, float MeanZ,
        MatrixBits First);

    /// <summary>One matrix that turns its object upside down, and every place that holds it.</summary>
    internal sealed class Flipped
    {
        public readonly List<ulong> Offsets = [];
        public int Copies;
    }

    internal sealed class Result
    {
        public readonly List<Palette> Palettes = [];
        public readonly Dictionary<MatrixBits, Flipped> Matrices = [];
        public int PalettesDropped, MatricesDropped, IdentityRuns;
        public ulong Scanned, Skipped;
        public string? Error;
    }

    /// <summary>Makes the live switch start scans. Called when the guest's backing is there.</summary>
    internal static void Arm()
    {
        if (LiveAb.Enabled && Interlocked.Exchange(ref _armed, 1) == 0)
        {
            LiveSwitches.PoseScan.Subscribe(static value => Start(value));
        }
    }

    private static void Start(int number)
    {
        if (number == 0)
        {
            return;
        }

        if (OperatingSystem.IsWindows())
        {
            // There the backing is committed as it is touched, and nothing here says which pages can be read.
            Console.Error.WriteLine($"[POSE-SCAN][ERROR] n={number} refused: not supported on Windows.");
            return;
        }

        if (Volatile.Read(ref _scans) >= MaxScans || Interlocked.CompareExchange(ref _running, 1, 0) != 0)
        {
            Console.Error.WriteLine($"[POSE-SCAN][ERROR] n={number} refused: a scan is running, or {MaxScans} were made.");
            return;
        }

        Interlocked.Increment(ref _scans);
        new Thread(() => Run(number)) { IsBackground = true, Name = "pose scan", Priority = ThreadPriority.BelowNormal }.Start();
    }

    private static void Run(int number)
    {
        try
        {
            if (GuestBackingForensics.Views is not { AliasBase: not 0 } views || !views.TrySnapshotViews(out var records))
            {
                Console.Error.WriteLine($"[POSE-SCAN][ERROR] n={number} no backing views to search.");
                return;
            }

            var started = Stopwatch.GetTimestamp();
            var alias = (byte*)views.AliasBase;
            var result = Scan(views, records);
            var path = SharpEmu.Logging.SharpEmuPaths.LogsPath($"pose-scan-{Environment.ProcessId}-{number}.txt");
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            bool cut;
            using (var file = new StreamWriter(path, append: false, new UTF8Encoding(false)))
            {
                cut = Write(result, records, alias, file, MaxFileBytes, views.TryEnterLifetimeAccess, views.ExitLifetimeAccess);
            }

            Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"[POSE-SCAN]{(result.Error is null ? string.Empty : "[ERROR]")} n={number} {Summary(result)} cut={(cut ? 1 : 0)} " +
                $"ms={Stopwatch.GetElapsedTime(started).TotalMilliseconds:F0} file={path}"));
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[POSE-SCAN][ERROR] n={number} {exception.GetType().Name}: {exception.Message}");
        }
        finally
        {
            Volatile.Write(ref _running, 0);
        }
    }

    internal static string Summary(Result result) => string.Create(CultureInfo.InvariantCulture,
        $"palettes={result.Palettes.Count} palettes_upside_down={result.Palettes.Count(IsUpsideDown)} " +
        $"palettes_dropped={result.PalettesDropped} identity_runs={result.IdentityRuns} matrices_upside_down={result.Matrices.Count} " +
        $"exact={result.Matrices.Keys.Count(static bits => bits.Exact)} matrices_dropped={result.MatricesDropped} " +
        $"scanned_mb={result.Scanned / 1048576.0:F1} skipped_not_resident_mb={result.Skipped / 1048576.0:F1}" +
        $"{(result.Error is null ? string.Empty : " error=" + result.Error)}");

    // A bent back or a raised arm turns some bones: most of them have to point down.
    internal static bool IsUpsideDown(Palette palette) => palette.Down * 2 > palette.Bones;

    // The access that only keeps the alias mapped: a copy in flight neither refuses it nor waits for it. Titles copy all
    // the time, and a matrix read while it is copied is at worst missed.
    internal static Result Scan(SharedBackingViews views, IReadOnlyList<ViewRecord> records) =>
        Scan(records, (byte*)views.AliasBase, views.Size, GuestBackingForensics.IsResidentPosix,
            views.TryEnterLifetimeAccess, views.ExitLifetimeAccess);

    // enter and leave keep the alias mapped, for one chunk at a time; enter is refused once the backing goes away.
    internal static Result Scan(IReadOnlyList<ViewRecord> records, byte* alias, ulong backingSize,
        GuestBackingForensics.ResidencyQuery? residency, Func<bool>? enter = null, Action? leave = null)
    {
        var result = new Result();
        var vector = GuestBackingForensics.ResidencyVector(residency);
        // Without an answer everything would count as resident, and reading it all would page a running game out.
        var unknown = false;
        GuestBackingForensics.ResidencyQuery? asked = residency is null ? null : (start, length, pageSize, pages) =>
        {
            unknown |= !residency(start, length, pageSize, pages);
            return !unknown;
        };
        foreach (var (spanStart, spanEnd) in GuestBackingForensics.MappedSpans(records, backingSize))
        {
            // Where the last run ended: it may reach into the next chunk or batch.
            var cursor = (spanStart + 15) & ~15UL;
            for (var batchStart = spanStart; batchStart < spanEnd; batchStart += GuestBackingForensics.Batch)
            {
                var batchEnd = Math.Min(spanEnd, batchStart + GuestBackingForensics.Batch);
                var runs = GuestBackingForensics.ResidentRuns(alias, batchStart, batchEnd, asked, vector, ref result.Skipped);
                if (unknown)
                {
                    result.Error = "residency_unknown";
                    return result;
                }

                foreach (var (runStart, runEnd) in runs)
                {
                    result.Scanned += runEnd - runStart;
                    for (var chunk = runStart; chunk < runEnd; chunk += ChunkBytes)
                    {
                        if (enter is not null && !enter())
                        {
                            result.Error = "backing_gone";
                            return result;
                        }

                        try
                        {
                            cursor = Math.Max(cursor, (chunk + 15) & ~15UL);
                            ScanChunk(result, alias, ref cursor, Math.Min(runEnd, chunk + ChunkBytes), runEnd);
                        }
                        finally
                        {
                            leave?.Invoke();
                        }
                    }
                }
            }
        }

        return result;
    }

    // Matrices that begin in [cursor, end); what they read ends at limit, where the resident bytes end. Optimized from its
    // first call: a scan is over before the runtime would have replaced the first version.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScanChunk(Result result, byte* alias, ref ulong cursor, ulong end, ulong limit)
    {
        while (cursor < end && cursor + RotationBytes <= limit)
        {
            var at = (float*)(alias + cursor);
            if (!IsRotation(at))
            {
                cursor += 16;
                continue;
            }

            var narrow = CountRotations(alias, cursor, limit, RotationBytes);
            var wide = CountRotations(alias, cursor, limit, MatrixBytes);
            var (bones, stride) = narrow >= wide ? (narrow, RotationBytes) : (wide, MatrixBytes);
            if (bones >= MinPaletteBones)
            {
                AddPalette(result, alias, cursor, bones, stride, limit);
                cursor += (ulong)bones * stride;
                continue;
            }

            if (at[10] <= UpsideDown)
            {
                AddMatrix(result, Read(alias, cursor, limit), cursor);
            }

            cursor += RotationBytes;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool IsRotation(float* m)
    {
        const float Tolerance = 0.01f;
        // Written so that a NaN fails, and so that nearly everything fails at the first test.
        if (!(MathF.Abs(m[0] * m[0] + m[1] * m[1] + m[2] * m[2] - 1f) < Tolerance) ||
            !(MathF.Abs(m[4] * m[4] + m[5] * m[5] + m[6] * m[6] - 1f) < Tolerance) ||
            !(MathF.Abs(m[8] * m[8] + m[9] * m[9] + m[10] * m[10] - 1f) < Tolerance))
        {
            return false;
        }

        // The third row is the cross product of the first two: at right angles, and not mirrored.
        return MathF.Abs(m[1] * m[6] - m[2] * m[5] - m[8]) < Tolerance * 2 &&
            MathF.Abs(m[2] * m[4] - m[0] * m[6] - m[9]) < Tolerance * 2 &&
            MathF.Abs(m[0] * m[5] - m[1] * m[4] - m[10]) < Tolerance * 2;
    }

    private static int CountRotations(byte* alias, ulong offset, ulong limit, ulong stride)
    {
        var count = 0;
        for (; offset + RotationBytes <= limit && IsRotation((float*)(alias + offset)); offset += stride)
        {
            count++;
        }

        return count;
    }

    private static void AddPalette(Result result, byte* alias, ulong offset, int bones, ulong stride, ulong limit)
    {
        var first = (float*)(alias + offset);
        int down = 0, same = 0;
        float x = 0, y = 0, z = 0;
        for (var bone = 0; bone < bones; bone++)
        {
            var m = (float*)(alias + offset + (ulong)bone * stride);
            x += m[0];
            y += m[5];
            z += m[10];
            down += m[10] < -0.5f ? 1 : 0;
            var equal = true;
            for (var index = 0; index < 11 && equal; index++)
            {
                equal = (index & 3) == 3 || MathF.Abs(m[index] - first[index]) < 1e-4f;
            }

            same += equal ? 1 : 0;
        }

        if (same == bones && x > bones * 0.9999f && y > bones * 0.9999f)
        {
            result.IdentityRuns++;
            return;
        }

        var palette = new Palette(offset, bones, (int)stride, down, same, x / bones, y / bones, z / bones, Read(alias, offset, limit));
        if (result.Palettes.Count < MaxPalettes)
        {
            result.Palettes.Add(palette);
        }
        else if (IsUpsideDown(palette) && result.Palettes.FindIndex(static kept => !IsUpsideDown(kept)) is >= 0 and var upright)
        {
            // What is looked for never loses its place to what is not.
            result.Palettes[upright] = palette;
            result.PalettesDropped++;
        }
        else
        {
            result.PalettesDropped++;
        }
    }

    private static void AddMatrix(Result result, MatrixBits bits, ulong offset)
    {
        if (!result.Matrices.TryGetValue(bits, out var flipped))
        {
            if (result.Matrices.Count >= MaxDistinct)
            {
                result.MatricesDropped++;
                return;
            }

            result.Matrices.Add(bits, flipped = new Flipped());
        }

        flipped.Copies++;
        if (flipped.Offsets.Count < MaxAddresses)
        {
            flipped.Offsets.Add(offset);
        }
    }

    private static MatrixBits Read(byte* alias, ulong offset, ulong limit)
    {
        var rows = (UInt128*)(alias + offset);
        return new MatrixBits(rows[0], rows[1], rows[2], offset + MatrixBytes <= limit ? rows[3] : UInt128.Zero);
    }

    /// <summary>Writes the result, what is looked for first; true when <paramref name="maxBytes"/> cut it short.</summary>
    internal static bool Write(Result result, IReadOnlyList<ViewRecord> records, byte* alias, TextWriter output, long maxBytes,
        Func<bool>? enter = null, Action? leave = null)
    {
        const string CutLine = "cut: the file is full\n";
        var written = 0L;
        bool Line(string text)
        {
            // Every line is ASCII.
            if (written + text.Length + 1 > maxBytes - CutLine.Length)
            {
                output.Write(CutLine);
                return false;
            }

            written += text.Length + 1;
            output.Write(text);
            output.Write('\n');
            return true;
        }

        if (!Line(Summary(result)))
        {
            return true;
        }

        foreach (var palette in result.Palettes.OrderByDescending(IsUpsideDown).ThenBy(static entry => entry.Offset))
        {
            if (!Line(string.Create(CultureInfo.InvariantCulture,
                $"palette upside_down={(IsUpsideDown(palette) ? 1 : 0)} bones={palette.Bones} stride={palette.Stride} down={palette.Down} " +
                $"same={palette.Same} mean_diagonal=({palette.MeanX:F4},{palette.MeanY:F4},{palette.MeanZ:F4}) first=[{Floats(palette.First)}] " +
                $"{Addresses(records, palette.Offset)}")))
            {
                return true;
            }
        }

        // What is drawn has its matrix in more than one place (the object's, the frame's records), so copies come first.
        var contexts = 0;
        foreach (var (bits, flipped) in result.Matrices.OrderByDescending(static entry => entry.Value.Copies)
            .ThenBy(static entry => entry.Value.Offsets[0]))
        {
            if (!Line(string.Create(CultureInfo.InvariantCulture,
                $"matrix copies={flipped.Copies} exact={(bits.Exact ? 1 : 0)} axis_deg={bits.AxisDegrees:F4} m=[{Floats(bits)}] " +
                $"{string.Join(' ', flipped.Offsets.Select(offset => Addresses(records, offset)))}")))
            {
                return true;
            }

            // The lowest address may be a frame's record; the object's own surroundings say what it is.
            foreach (var offset in flipped.Offsets.Take(MaxContextsEach))
            {
                if (contexts++ < MaxContexts && !Line(Context(records, alias, offset, enter, leave)))
                {
                    return true;
                }
            }
        }

        return false;
    }

    // The bytes around the matrix as they are now, which is after the scan: a matrix that moves differs from its line.
    private static string Context(IReadOnlyList<ViewRecord> records, byte* alias, ulong offset, Func<bool>? enter, Action? leave)
    {
        foreach (var view in records)
        {
            if (offset < view.Offset || offset >= view.Offset + view.Size)
            {
                continue;
            }

            var start = Math.Max(view.Offset, offset >= ContextBytes ? offset - ContextBytes : 0);
            var end = Math.Min(view.Offset + view.Size, offset + MatrixBytes + ContextBytes);
            if (enter is not null && !enter())
            {
                break;
            }

            try
            {
                return $"  around 0x{offset:X} from -0x{offset - start:X}: {Convert.ToHexString(new ReadOnlySpan<byte>(alias + start, (int)(end - start)))}";
            }
            finally
            {
                leave?.Invoke();
            }
        }

        return $"  around 0x{offset:X}: not readable";
    }

    private static string Floats(MatrixBits bits) =>
        string.Join(' ', Enumerable.Range(0, 16).Select(index => bits[index].ToString("G9", CultureInfo.InvariantCulture)));

    private static string Addresses(IReadOnlyList<ViewRecord> records, ulong offset)
    {
        var text = new StringBuilder($"backing=0x{offset:X}");
        foreach (var view in records)
        {
            if (offset >= view.Offset && offset < view.Offset + view.Size)
            {
                text.Append(CultureInfo.InvariantCulture, $" guest=0x{view.Address + (offset - view.Offset):X}");
            }
        }

        return text.ToString();
    }
}
