// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>Where the presenter draws a frame in the drawable (and in a capture of it): the pass's viewport.</summary>
internal readonly record struct PresentViewport(double X, double Y, double Width, double Height)
{
    /// <summary>
    /// The viewport <see cref="MetalV2Presenter"/> sets for a <paramref name="frameWidth"/> x <paramref name="frameHeight"/>
    /// frame in a drawable of the given size: the whole drawable when <paramref name="fill"/> or stretched, otherwise the
    /// frame scaled by the scaling mode (fit, cover, integer) and centred.
    /// </summary>
    internal static PresentViewport For(
        double drawableWidth, double drawableHeight, double frameWidth, double frameHeight, HostScalingMode mode, bool fill)
    {
        var scaleX = drawableWidth / frameWidth;
        var scaleY = drawableHeight / frameHeight;
        var width = drawableWidth;
        var height = drawableHeight;
        if (!fill && mode != HostScalingMode.Stretch)
        {
            var scale = mode == HostScalingMode.Cover ? Math.Max(scaleX, scaleY) : Math.Min(scaleX, scaleY);
            if (mode == HostScalingMode.Integer && scale >= 1)
            {
                scale = Math.Floor(scale);
            }

            width = frameWidth * scale;
            height = frameHeight * scale;
        }

        return new PresentViewport((drawableWidth - width) * 0.5, (drawableHeight - height) * 0.5, width, height);
    }
}

/// <summary>The probe's sample grid: <see cref="Columns"/> x <see cref="Rows"/> cell centres of the presented frame.</summary>
internal sealed record PresentProbeGrid(int Columns, int Rows)
{
    internal const string EnvironmentVariable = "SHARPEMU_PRESENT_PROBE";
    internal const int MaxSide = 64;
    internal static readonly PresentProbeGrid Default = new(8, 3);

    /// <summary>
    /// <c>SHARPEMU_PRESENT_PROBE</c>: unset, empty or <c>0</c> is off; <c>1</c> is the default 8x3 grid; <c>CxR</c> (each
    /// 1..64) a grid of that size. Anything else is refused with <paramref name="error"/> set (the probe stays off).
    /// </summary>
    internal static PresentProbeGrid? Parse(string? value, out string? error)
    {
        error = null;
        value = value?.Trim();
        if (string.IsNullOrEmpty(value) || value == "0")
        {
            return null;
        }

        if (value == "1")
        {
            return Default;
        }

        var parts = value.Split('x', 'X');
        if (parts.Length == 2 &&
            int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out var columns) &&
            int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out var rows) &&
            columns is > 0 and <= MaxSide && rows is > 0 and <= MaxSide)
        {
            return new PresentProbeGrid(columns, rows);
        }

        error = $"{EnvironmentVariable}={value} is not 0, 1 or <columns>x<rows> (each 1..{MaxSide})";
        return null;
    }
}

/// <summary>The probe's samples of one presented frame, as read back from the presenter.</summary>
/// <param name="Pixels">Row by row from the top, left to right: <c>RRGGBB</c> hex, or <c>none</c> where the cell's centre
/// falls outside the read-back image (a cover-scaled frame's cropped edges).</param>
internal sealed record PresentProbeSample(
    long Sequence, int Width, int Height, bool IsHdr, PresentViewport Viewport, PresentProbeGrid Grid, string[] Pixels)
{
    /// <summary>
    /// Samples <paramref name="frame"/> (BGRA8, as <see cref="MetalFrameReadback"/> returns it) at the centre of each grid
    /// cell of the frame's own area, <paramref name="viewport"/>: cell (c, r) at
    /// <c>viewport.X + (c + 0.5) / columns * viewport.Width</c>, likewise for y; one pixel each, no filtering.
    /// </summary>
    internal static PresentProbeSample Take(CapturedFrame frame, long sequence, PresentViewport viewport, PresentProbeGrid grid)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(grid);
        var pixels = new string[grid.Columns * grid.Rows];
        for (var row = 0; row < grid.Rows; row++)
        {
            var y = (int)Math.Floor(viewport.Y + (row + 0.5) / grid.Rows * viewport.Height);
            for (var column = 0; column < grid.Columns; column++)
            {
                var x = (int)Math.Floor(viewport.X + (column + 0.5) / grid.Columns * viewport.Width);
                var index = row * grid.Columns + column;
                var offset = ((long)y * frame.Width + x) * 4;
                if (x < 0 || y < 0 || x >= frame.Width || y >= frame.Height || offset + 3 >= frame.Pixels.Length)
                {
                    pixels[index] = "none";
                    continue;
                }

                // BGRA in memory.
                pixels[index] = string.Create(CultureInfo.InvariantCulture,
                    $"{frame.Pixels[offset + 2]:X2}{frame.Pixels[offset + 1]:X2}{frame.Pixels[offset]:X2}");
            }
        }

        return new PresentProbeSample(sequence, frame.Width, frame.Height, frame.IsHdr, viewport, grid, pixels);
    }

    /// <summary>
    /// The probe's log line: <c>[METAL-V2][INFO] present_probe sequence=S presented=P grid=CxR size=WxH viewport=x,y,w,h
    /// hdr=0|1 pixels=RRGGBB,...</c>. <c>sequence</c> is the guest frame the samples come from (1 = the first adopted
    /// flip), <c>presented</c> the last guest frame the window drew (0: none).
    /// </summary>
    internal string Format(long presented)
    {
        var line = new StringBuilder();
        line.Append(CultureInfo.InvariantCulture,
            $"[METAL-V2][INFO] present_probe sequence={Sequence} presented={presented} grid={Grid.Columns}x{Grid.Rows} ");
        line.Append(CultureInfo.InvariantCulture,
            $"size={Width}x{Height} viewport={Viewport.X:0.#},{Viewport.Y:0.#},{Viewport.Width:0.#},{Viewport.Height:0.#} ");
        line.Append(CultureInfo.InvariantCulture, $"hdr={(IsHdr ? 1 : 0)} pixels=");
        line.Append(string.Join(',', Pixels));
        return line.ToString();
    }
}

/// <summary>
/// <c>SHARPEMU_PRESENT_PROBE</c>: what the window last showed of the guest, for automated checks that may not take a
/// screenshot of the screen. While on, the presenter reads back each newly adopted guest frame when its capture path is
/// free (the screenshot path: the frame drawn again with the present pipelines into a BGRA8 target of the drawable's
/// size, after tiling decode, format conversion and scaling), keeps the grid samples of the newest one, and at its end
/// prints them (<see cref="PresentProbeSample.Format"/>). Off: one null check per present pass.
/// </summary>
internal static class MetalPresentProbe
{
    private static readonly object Gate = new();
    private static PresentProbeGrid? _grid = FromEnvironment();
    private static long _attemptedSequence;
    private static PresentProbeSample? _latest;

    internal static bool Enabled => Volatile.Read(ref _grid) is not null;

    /// <summary>Window thread: whether guest frame <paramref name="sequence"/> still needs a probe readback.</summary>
    internal static bool Wants(long sequence) =>
        Enabled && sequence > 0 && sequence > Interlocked.Read(ref _attemptedSequence);

    /// <summary>Window thread: a readback of <paramref name="sequence"/> was started (it is not tried again if it fails).</summary>
    internal static void NoteAttempt(long sequence)
    {
        if (sequence > Interlocked.Read(ref _attemptedSequence))
        {
            Interlocked.Exchange(ref _attemptedSequence, sequence);
        }
    }

    /// <summary>A read-back frame of guest frame <paramref name="sequence"/>; the newest one is kept (as samples).</summary>
    internal static void Offer(CapturedFrame frame, long sequence, PresentViewport viewport)
    {
        var grid = Volatile.Read(ref _grid);
        if (grid is null || sequence <= 0)
        {
            return;
        }

        var sample = PresentProbeSample.Take(frame, sequence, viewport, grid);
        lock (Gate)
        {
            if (_latest is null || sequence >= _latest.Sequence)
            {
                _latest = sample;
            }
        }
    }

    internal static PresentProbeSample? Latest
    {
        get
        {
            lock (Gate)
            {
                return _latest;
            }
        }
    }

    /// <summary>The presenter's end: the probe line, or a warning that no guest frame was read back.</summary>
    internal static string? Report(long presented)
    {
        if (!Enabled)
        {
            return null;
        }

        var latest = Latest;
        return latest is null
            ? $"[METAL-V2][WARN] present_probe no guest frame was read back (presented={presented})."
            : latest.Format(presented);
    }

    /// <summary>Tests: turns the probe on with <paramref name="grid"/> (null: off) and forgets what it sampled.</summary>
    internal static void ConfigureForTests(PresentProbeGrid? grid)
    {
        Volatile.Write(ref _grid, grid);
        Interlocked.Exchange(ref _attemptedSequence, 0);
        lock (Gate)
        {
            _latest = null;
        }
    }

    private static PresentProbeGrid? FromEnvironment()
    {
        var grid = PresentProbeGrid.Parse(Environment.GetEnvironmentVariable(PresentProbeGrid.EnvironmentVariable), out var error);
        if (error is not null)
        {
            Console.Error.WriteLine($"[METAL-V2][WARN] present_probe refused: {error}; the probe is off.");
        }

        return grid;
    }
}
