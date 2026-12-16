// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Overlay;

/// <summary>
/// One overlay layer painted for a presentation surface: <see cref="Height"/> rows of
/// <see cref="Width"/> premultiplied BGRA pixels, to be blended over the presented frame with their
/// top-left corner at (<see cref="DrawLeft"/>, <see cref="Top"/>). Immutable once made; a presenter can
/// tell a repaint from the pixels it already uploaded by reference (<see cref="Pixels"/>): a frame that only
/// moved (<see cref="HorizontalOffset"/>, a banner sliding in) shares its pixels with the frame before.
/// </summary>
public sealed class OverlayLayerFrame
{
    public OverlayLayerFrame(
        int id, long revision, int surfaceWidth, int surfaceHeight, int left, int top, int width, int height, byte[] pixels,
        int order = 0, int horizontalOffset = 0)
    {
        ArgumentNullException.ThrowIfNull(pixels);
        if (width <= 0 || height <= 0 || pixels.Length != checked(width * height * 4))
        {
            throw new ArgumentException("An overlay layer frame's pixels must match its size.", nameof(pixels));
        }

        Id = id;
        Revision = revision;
        SurfaceWidth = surfaceWidth;
        SurfaceHeight = surfaceHeight;
        Left = left;
        Top = top;
        Width = width;
        Height = height;
        Pixels = pixels;
        Order = order;
        HorizontalOffset = horizontalOffset;
    }

    /// <summary>The layer's <see cref="OverlayLayer.LayerId"/>: stable for the layer's life, never another layer's.</summary>
    public int Id { get; }

    public long Revision { get; }

    public int SurfaceWidth { get; }

    public int SurfaceHeight { get; }

    /// <summary>Where the layer's bounds start; it is drawn <see cref="HorizontalOffset"/> further right.</summary>
    public int Left { get; }

    public int Top { get; }

    public int Width { get; }

    public int Height { get; }

    public byte[] Pixels { get; }

    /// <summary>The layer's <see cref="OverlayLayer.Order"/>: frames are drawn by it, then by id.</summary>
    public int Order { get; }

    /// <summary>How far right of <see cref="Left"/> the layer is drawn now (a banner sliding in or out).</summary>
    public int HorizontalOffset { get; }

    public int DrawLeft => Left + HorizontalOffset;

    public bool IsSystem => Order >= OverlayLayer.SystemOrder;

    /// <summary>The same pixels drawn at another offset.</summary>
    public OverlayLayerFrame WithHorizontalOffset(int horizontalOffset) =>
        horizontalOffset == HorizontalOffset
            ? this
            : new OverlayLayerFrame(Id, Revision, SurfaceWidth, SurfaceHeight, Left, Top, Width, Height, Pixels, Order,
                horizontalOffset);

    /// <summary>
    /// Whether the frame was painted for this surface, its bounds lie inside it and some of it is on it once moved: a
    /// frame slid partly off the surface is drawn clipped (<see cref="VisibleColumns"/>), not refused.
    /// </summary>
    public bool Fits(int surfaceWidth, int surfaceHeight) =>
        SurfaceWidth == surfaceWidth && SurfaceHeight == surfaceHeight && Left >= 0 && Top >= 0 &&
        (long)Left + Width <= surfaceWidth && (long)Top + Height <= surfaceHeight &&
        VisibleColumns(surfaceWidth).Width > 0;

    /// <summary>The surface columns the moved frame covers: [X, X + Width).</summary>
    public (int X, int Width) VisibleColumns(int surfaceWidth)
    {
        var first = Math.Max(0L, DrawLeft);
        var end = Math.Min(surfaceWidth, (long)DrawLeft + Width);
        return end <= first ? (0, 0) : ((int)first, (int)(end - first));
    }
}

/// <summary>Where a presenter takes the overlay layers it draws over each presented frame.</summary>
public interface IOverlayLayerSource
{
    /// <summary>
    /// Moves whenever a layer appears, changes, moves or hides: a presenter that saw it last can skip a present.
    /// </summary>
    long Version { get; }

    /// <summary>As <see cref="Version"/>, for the system layers only (what a paused presentation shows).</summary>
    long SystemVersion { get; }

    /// <summary>
    /// Adds the visible layers painted for a surface of this size to <paramref name="frames"/>, in
    /// draw order. A layer that has nothing to draw at this size is left out. With
    /// <paramref name="systemOnly"/> only the system layers (<see cref="OverlayLayer.SystemOrder"/> and up: the
    /// pause menu, its notices) are added, as a paused presentation draws them; the others keep their frames.
    /// </summary>
    void Collect(int surfaceWidth, int surfaceHeight, List<OverlayLayerFrame> frames, bool systemOnly = false);
}

/// <summary>
/// Paints the registered <see cref="OverlayLayer"/>s in this process, repainting a layer only when
/// its revision or the surface size changed. A layer is placed as the Vulkan presenter places it:
/// its bounds for the surface, the rows its render reports used centred vertically in them, drawn
/// <see cref="OverlayLayer.HorizontalOffset"/> to the right. Frames are kept by the layer's
/// <see cref="OverlayLayer.LayerId"/>, so a layer registered after the first paint takes no other layer's frame.
/// </summary>
public sealed class OverlayLayerPainter : IOverlayLayerSource
{
    private readonly object _gate = new();
    private readonly Dictionary<int, OverlayLayerFrame> _frames = new();
    private readonly HashSet<int> _seen = new();
    private readonly Func<OverlayLayer[]> _layers;

    public OverlayLayerPainter()
        : this(OverlayLayers.Snapshot)
    {
    }

    public OverlayLayerPainter(Func<OverlayLayer[]> layers)
    {
        _layers = layers;
    }

    /// <summary>
    /// The layers' state as a presenter last needs it: the registry's version and, read from each layer now, whether it
    /// shows, its revision and its offset. A banner moves and times out without telling the registry, so a presenter
    /// with nothing else to show still sees it slide and go.
    /// </summary>
    public long Version => ComputeVersion(systemOnly: false);

    public long SystemVersion => ComputeVersion(systemOnly: true);

    private long ComputeVersion(bool systemOnly)
    {
        {
            var hash = new HashCode();
            hash.Add(OverlayLayers.Version);
            foreach (var layer in _layers())
            {
                if (systemOnly && layer.Order < OverlayLayer.SystemOrder)
                {
                    continue;
                }

                var visible = layer.IsVisible;
                hash.Add(visible);
                if (visible)
                {
                    hash.Add(layer.Revision);
                    hash.Add(layer.HorizontalOffset);
                }
            }

            return hash.ToHashCode();
        }
    }

    public void Collect(int surfaceWidth, int surfaceHeight, List<OverlayLayerFrame> frames, bool systemOnly = false)
    {
        lock (_gate)
        {
            var layers = _layers();
            _seen.Clear();
            foreach (var layer in layers)
            {
                layer.AssignLayerId();
                var id = layer.LayerId;
                _seen.Add(id);
                if (systemOnly && layer.Order < OverlayLayer.SystemOrder)
                {
                    continue;
                }

                // Read before the visibility, as the Vulkan presenter does: a change in between is
                // painted again on the next collection.
                var revision = layer.Revision;
                if (!layer.IsVisible)
                {
                    _frames.Remove(id);
                    continue;
                }

                var offset = layer.HorizontalOffset;
                if (_frames.TryGetValue(id, out var frame) && frame.Revision == revision &&
                    frame.SurfaceWidth == surfaceWidth && frame.SurfaceHeight == surfaceHeight &&
                    frame.Order == layer.Order)
                {
                    frame = frame.WithHorizontalOffset(offset);
                    _frames[id] = frame;
                    frames.Add(frame);
                    continue;
                }

                var painted = Paint(id, layer, revision, surfaceWidth, surfaceHeight);
                if (painted is null)
                {
                    _frames.Remove(id);
                    continue;
                }

                _frames[id] = painted;
                frames.Add(painted);
            }

            if (_frames.Count > _seen.Count)
            {
                foreach (var stale in _frames.Keys.Where(id => !_seen.Contains(id)).ToList())
                {
                    _frames.Remove(stale);
                }
            }
        }
    }

    /// <summary>Paints one layer for a surface, or null when it has no room on it (a surface too small for it).</summary>
    public static OverlayLayerFrame? Paint(int id, OverlayLayer layer, long revision, int surfaceWidth, int surfaceHeight)
    {
        var bounds = layer.Bounds(surfaceWidth, surfaceHeight);
        if (bounds.Width <= 0 || bounds.Height <= 0 || bounds.Left < 0 || bounds.Top < 0 ||
            bounds.Right > surfaceWidth || bounds.Bottom > surfaceHeight)
        {
            return null;
        }

        var pixels = new byte[checked(bounds.Width * bounds.Height * 4)];
        var unit = OverlayStyle.UnitFor(surfaceHeight);
        var used = OverlayPainter.RenderInto(
            pixels, bounds.Width, bounds.Height, canvas => layer.Render(canvas, bounds.Width, bounds.Height, unit));
        if (used <= 0)
        {
            return null;
        }

        var rows = used == bounds.Height ? pixels : pixels.AsSpan(0, bounds.Width * used * 4).ToArray();
        return new OverlayLayerFrame(
            id, revision, surfaceWidth, surfaceHeight, bounds.Left, bounds.Top + (bounds.Height - used) / 2,
            bounds.Width, used, rows, layer.Order, layer.HorizontalOffset);
    }
}

/// <summary>
/// The presenter's side of the overlay layers: where it takes them from, and the size of the surface
/// it presents to, which the painting side needs. By default the layers of this process are painted
/// on the presenting thread; the split's GPU process takes them from the guest process instead.
/// </summary>
public static class OverlayLayerOutput
{
    private static IOverlayLayerSource _source = new OverlayLayerPainter();
    private static long _surface;

    public static IOverlayLayerSource Source
    {
        get => Volatile.Read(ref _source);
        set => Volatile.Write(ref _source, value ?? throw new ArgumentNullException(nameof(value)));
    }

    /// <summary>The presented surface's size in pixels; (0, 0) before the presenter reported one.</summary>
    public static (int Width, int Height) Surface
    {
        get
        {
            var packed = Interlocked.Read(ref _surface);
            return ((int)(packed >> 32), (int)(uint)packed);
        }
    }

    /// <summary>Raised when <see cref="ReportSurface"/> changed the size.</summary>
    public static event Action<int, int>? SurfaceChanged;

    /// <summary>Called by the presenter when its drawable takes a new size.</summary>
    public static void ReportSurface(int width, int height)
    {
        var packed = (long)(uint)width << 32 | (uint)height;
        if (Interlocked.Exchange(ref _surface, packed) != packed)
        {
            SurfaceChanged?.Invoke(width, height);
        }
    }
}
