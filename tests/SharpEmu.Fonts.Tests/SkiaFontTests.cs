// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
using SharpEmu.Fonts.Abstractions;
using SharpEmu.Fonts.Skia;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Fonts.Tests;

// The Skia adapter's outlines (sceFontGenerateCharGlyph off macOS): upstream's FontFace.BuildOutline contract, in
// pixels at the scale, FreeType y up with the pen at the origin.
public sealed class SkiaFontTests(ITestOutputHelper output)
{
    [Fact]
    public void SystemFaceOutlineIsInPixelsYUpAndScalesHorizontally()
    {
        using var face = new SkiaFontFactory().CreateSystemFace(FontStyle.Normal);
        var glyph = face.GetGlyph(FontCharacter.FromUnicode('A'), 48, 48);
        Assert.True(glyph.HasGlyph, "The system face has no 'A'.");
        var outline = face.GetOutline(FontCharacter.FromUnicode('A'), 48, 48);
        var points = outline.Points;
        var tags = outline.Tags;
        var ends = outline.ContourEnds;
        // 'A' is an outer contour plus its counter; every tag is on-curve, conic or cubic.
        Assert.True(ends.Length >= 2, $"Expected at least two contours, got {ends.Length}.");
        Assert.All(tags, tag => Assert.Contains(tag, new byte[] { 0, 1, 2 }));
        var xs = Enumerable.Range(0, tags.Length).Select(i => points[i * 2]).ToArray();
        var ys = Enumerable.Range(0, tags.Length).Select(i => points[i * 2 + 1]).ToArray();
        Assert.InRange(ys.Min(), -1f, 1f); // 'A' sits on the baseline, y up
        // Skia's measured bounds (the bitmap box) sit up to about a pixel outside the path on each side.
        Assert.InRange(ys.Max(), glyph.BearingY - 2.5f, glyph.BearingY + 0.01f);
        Assert.InRange(xs.Max() - xs.Min(), glyph.Width - 4f, glyph.Width + 0.01f);

        var wide = face.GetOutline(FontCharacter.FromUnicode('A'), 96, 48);
        Assert.Equal(tags, wide.Tags);
        Assert.Equal(ends, wide.ContourEnds);
        var widePoints = wide.Points;
        for (var i = 0; i < tags.Length; i++)
        {
            Assert.Equal(points[i * 2] * 2, widePoints[i * 2], 1);
            Assert.Equal(points[i * 2 + 1], widePoints[i * 2 + 1], 1);
        }

        Assert.Empty(face.GetOutline(FontCharacter.FromUnicode(' '), 48, 48).Tags);
        Assert.Empty(face.GetOutline(FontCharacter.FromGlyphId(ushort.MaxValue), 48, 48).Tags);
        output.WriteLine($"Skia system 'A' outline: {tags.Length} points, {ends.Length} contours, y {ys.Min()}..{ys.Max()}.");
    }

    [Fact]
    public void DisposedFaceRefusesOutlines()
    {
        var face = new SkiaFontFactory().CreateSystemFace(FontStyle.Normal);
        face.Dispose();
        Assert.Throws<ObjectDisposedException>(() => face.GetOutline(FontCharacter.FromUnicode('A'), 16, 16));
    }
}
