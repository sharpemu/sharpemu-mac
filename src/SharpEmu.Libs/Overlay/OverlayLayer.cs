// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SkiaSharp;

namespace SharpEmu.Libs.Overlay;

public abstract class OverlayLayer
{
    public const int SystemOrder = 100;

    private static int _nextLayerId;
    private long _revision;

    /// <summary>
    /// The layer's identity for presenters and the split: given once, at registration, and never reused, so a layer
    /// registered later (anywhere in the draw order) never takes the frame another layer painted.
    /// </summary>
    public int LayerId { get; private set; } = -1;

    internal void AssignLayerId()
    {
        if (LayerId < 0)
        {
            LayerId = Interlocked.Increment(ref _nextLayerId);
        }
    }

    public virtual long Revision => Interlocked.Read(ref _revision);

    public virtual int Order => 0;

    internal virtual int HorizontalOffset => 0;

    public abstract bool IsVisible { get; }

    public abstract SKRectI Bounds(int surfaceWidth, int surfaceHeight);

    public abstract int Render(SKCanvas canvas, int width, int height, float unit);

    protected void Invalidate()
    {
        Interlocked.Increment(ref _revision);
        OverlayLayers.NoteChanged();
    }

    protected static SKRectI Centered(int surfaceWidth, int surfaceHeight, int width, int height) =>
        SKRectI.Create((surfaceWidth - width) / 2, (surfaceHeight - height) / 2, width, height);
}

public static class OverlayLayers
{
    private static readonly object Gate = new();
    private static OverlayLayer[] _layers = [];
    private static long _version;

    /// <summary>Moves whenever a layer is registered or changes (shown, hidden or redrawn).</summary>
    public static long Version => Interlocked.Read(ref _version);

    /// <summary>Raised after <see cref="Version"/> moved, on the thread that changed the layer.</summary>
    public static event Action? Changed;

    public static T Register<T>(T layer) where T : OverlayLayer
    {
        lock (Gate)
        {
            layer.AssignLayerId();
            var index = Array.FindIndex(_layers, existing => existing.Order > layer.Order);
            _layers = index < 0 ? [.. _layers, layer] : [.. _layers[..index], layer, .. _layers[index..]];
        }

        NoteChanged();
        return layer;
    }

    public static OverlayLayer[] Snapshot() => Volatile.Read(ref _layers);

    internal static void NoteChanged()
    {
        Interlocked.Increment(ref _version);
        Changed?.Invoke();
    }
}
