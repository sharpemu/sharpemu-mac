// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
using SharpEmu.Fonts.Abstractions;
using SharpEmu.Fonts.CoreTextMac;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Fonts.Tests;

public sealed class CoreTextFontTests(ITestOutputHelper output)
{
    private static bool NativeRequested()
    {
        var requested = Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_NATIVE_FONTS") == "1";
        if (requested) Assert.True(OperatingSystem.IsMacOS(), "Native font qualification requires macOS; no fallback adapter.");
        return requested;
    }
    private static byte[] Arial() => File.ReadAllBytes("/System/Library/Fonts/Supplemental/Arial.ttf");
    [Theory]
    [InlineData(FontStyle.Normal)] [InlineData(FontStyle.Bold)] [InlineData(FontStyle.Italic)] [InlineData(FontStyle.Bold | FontStyle.Italic)]
    public void SystemFaceRendersOwnedAlphaCoverageAndMetrics(FontStyle style)
    {
        if (!NativeRequested()) return;
        using var face = new CoreTextFontFactory().CreateSystemFace(style);
        var metrics = face.GetMetrics(32, 32);
        Assert.True(metrics.Ascent < 0 && metrics.Descent >= 0 && metrics.Leading >= 0);
        var glyph = face.GetGlyph(FontCharacter.FromUnicode('A'), 32, 32);
        Assert.True(glyph.HasGlyph && glyph.Width > 0 && glyph.Height > 0 && glyph.Advance > 0);
        Assert.Contains(glyph.Coverage.ToArray(), value => value > 0);
        Assert.Contains(glyph.Coverage.ToArray(), value => value == 0);
        var owned = glyph.Coverage.ToArray();
        face.Dispose(); face.Dispose();
        Assert.Equal(owned, glyph.Coverage.ToArray());
        Assert.Throws<ObjectDisposedException>(() => face.GetGlyph(FontCharacter.FromUnicode('A'), 32, 32));
        output.WriteLine($"CoreText actual system style={style}: glyph={glyph.GlyphId}; {glyph.Width}x{glyph.Height}; advance={glyph.Advance}; ascent={metrics.Ascent}; owned coverage survives disposal.");
    }
    [Fact]
    public void OwnedMemoryFaceGlyphIdAndAnisotropicScalePreserveSelectedFace()
    {
        if (!NativeRequested()) return;
        var bytes = Arial();
        using var face = new CoreTextFontFactory().CreateMemoryFace(bytes, 0);
        Assert.NotNull(face);
        Array.Clear(bytes);
        var scalar = face.GetGlyph(FontCharacter.FromUnicode('F'), 48, 48);
        var byId = face.GetGlyph(FontCharacter.FromGlyphId(scalar.GlyphId), 48, 48);
        Assert.False(byId.UsedFallback);
        Assert.Equal(scalar.Coverage.ToArray(), byId.Coverage.ToArray());
        var wide = face.GetGlyph(FontCharacter.FromUnicode('F'), 96, 48);
        Assert.Equal(scalar.Advance * 2, wide.Advance, 3);
        Assert.Equal(scalar.Height, wide.Height);
        Assert.InRange(wide.Width, scalar.Width * 2 - 2, scalar.Width * 2 + 2);
        var normalMetrics = face.GetMetrics(48, 48);
        Assert.Equal(normalMetrics, face.GetMetrics(96, 48));
        // Arial F has its widest bar above its shorter middle bar and stem.
        // This checks the guest top-down scanline contract, not just nonzero bytes.
        var pixels = scalar.Coverage.ToArray();
        var top = Enumerable.Range(0, scalar.Height / 4).Sum(y => pixels.Skip(y * scalar.Width).Take(scalar.Width).Sum(b => (int)b));
        var bottom = Enumerable.Range(scalar.Height * 3 / 4, scalar.Height - scalar.Height * 3 / 4).Sum(y => pixels.Skip(y * scalar.Width).Take(scalar.Width).Sum(b => (int)b));
        Assert.True(top > bottom * 1.3, $"Expected top bar coverage > bottom stem: top={top}, bottom={bottom}.");
        output.WriteLine($"CoreText actual owned Arial bytes overwritten after creation; glyph-ID coverage exact; anisotropic advance={scalar.Advance}->{wide.Advance}; top={top}>bottom={bottom}.");
    }
    [Fact]
    public void SupplementaryUnicodeAndFallbackAreCoverageBasedWithoutGlyphIdFallback()
    {
        if (!NativeRequested()) return;
        var factory = new CoreTextFontFactory();
        using var osmanya = factory.CreateMemoryFace(File.ReadAllBytes("/System/Library/Fonts/Supplemental/NotoSansOsmanya-Regular.ttf"), 0);
        Assert.NotNull(osmanya);
        var supplementary = osmanya.GetGlyph(FontCharacter.FromUnicode(0x10480), 32, 32);
        Assert.True(supplementary.HasGlyph);
        Assert.False(supplementary.UsedFallback);
        Assert.Contains(supplementary.Coverage.ToArray(), value => value > 0);
        var fallback = osmanya.GetGlyph(FontCharacter.FromUnicode('A'), 32, 32);
        Assert.True(fallback.HasGlyph && fallback.UsedFallback);
        var missing = osmanya.GetGlyph(FontCharacter.FromGlyphId(ushort.MaxValue), 32, 32);
        Assert.False(missing.HasGlyph || missing.UsedFallback);
        output.WriteLine($"CoreText actual supplementary U+10480 glyph={supplementary.GlyphId}; coverage fallback Latin glyph={fallback.GlyphId}; out-of-range glyph-ID did not fallback.");
    }
    [Fact]
    public void SystemFaceOutlineMatchesGlyphMetricsInPixelsYUp()
    {
        if (!NativeRequested()) return;
        using var face = new CoreTextFontFactory().CreateSystemFace(FontStyle.Normal);
        var glyph = face.GetGlyph(FontCharacter.FromUnicode('A'), 48, 48);
        var outline = face.GetOutline(FontCharacter.FromUnicode('A'), 48, 48);
        var points = outline.Points;
        var tags = outline.Tags;
        var ends = outline.ContourEnds;
        // 'A' is an outer contour plus its counter; every tag is on-curve, conic or cubic.
        Assert.True(ends.Length >= 2, $"Expected at least two contours, got {ends.Length}.");
        Assert.True(tags.Length >= 6);
        Assert.All(tags, tag => Assert.Contains(tag, new byte[] { 0, 1, 2 }));
        var xs = Enumerable.Range(0, tags.Length).Select(i => points[i * 2]).ToArray();
        var ys = Enumerable.Range(0, tags.Length).Select(i => points[i * 2 + 1]).ToArray();
        // The bitmap's integer box encloses the outline: left bearing = floor(min x), top = ceil(max y) above the baseline.
        Assert.InRange(xs.Min(), glyph.BearingX - 0.01f, glyph.BearingX + 1f);
        Assert.InRange(ys.Max(), glyph.BearingY - 1f, glyph.BearingY + 0.01f);
        Assert.InRange(xs.Max() - xs.Min(), glyph.Width - 2f, glyph.Width + 0.01f);
        Assert.InRange(ys.Max() - ys.Min(), glyph.Height - 2f, glyph.Height + 0.01f);
        Assert.InRange(ys.Min(), -1f, 1f); // 'A' sits on the baseline, y up
        var wide = face.GetOutline(FontCharacter.FromUnicode('A'), 96, 48);
        Assert.Equal(tags, wide.Tags);
        Assert.Equal(ends, wide.ContourEnds);
        var widePoints = wide.Points;
        for (var i = 0; i < tags.Length; i++)
        {
            Assert.Equal(points[i * 2] * 2, widePoints[i * 2], 2);
            Assert.Equal(points[i * 2 + 1], widePoints[i * 2 + 1], 2);
        }
        Assert.Empty(face.GetOutline(FontCharacter.FromUnicode(' '), 48, 48).Tags);
        Assert.Empty(face.GetOutline(FontCharacter.FromGlyphId(ushort.MaxValue), 48, 48).Tags);
        output.WriteLine($"CoreText actual system 'A' outline: {tags.Length} points, {ends.Length} contours, x {xs.Min()}..{xs.Max()}, y {ys.Min()}..{ys.Max()}; bitmap {glyph.Width}x{glyph.Height} bearing ({glyph.BearingX}, {glyph.BearingY}).");
    }
    [Fact]
    public void TrueTypeOutlineKeepsFreeTypeWindingAndConicControls()
    {
        if (!NativeRequested()) return;
        using var face = new CoreTextFontFactory().CreateMemoryFace(Arial(), 0);
        Assert.NotNull(face);
        var outline = face.GetOutline(FontCharacter.FromUnicode('O'), 64, 64);
        var points = outline.Points;
        var tags = outline.Tags;
        var ends = outline.ContourEnds;
        Assert.Equal(2, ends.Length);
        Assert.Contains((byte)0, tags); // TrueType curves are quadratic: conic controls, no cubic ones
        Assert.DoesNotContain((byte)2, tags);
        double Area(int first, int last)
        {
            var sum = 0.0;
            for (var i = first; i <= last; i++)
            {
                var j = i == last ? first : i + 1;
                sum += points[i * 2] * points[j * 2 + 1] - points[j * 2] * points[i * 2 + 1];
            }
            return sum / 2;
        }
        var outer = Area(0, ends[0]);
        var inner = Area(ends[0] + 1, ends[1]);
        // TrueType outer contours run clockwise in FreeType's y-up space (negative area); the counter runs the other way.
        Assert.True(Math.Abs(outer) > Math.Abs(inner));
        Assert.True(outer < 0 && inner > 0, $"outer={outer}, inner={inner}");
        output.WriteLine($"CoreText actual Arial 'O' outline: {tags.Length} points, areas outer={outer:F1} inner={inner:F1}.");
    }
    [Fact]
    public void InvalidMemoryDataAndCollectionIndexNeverSubstituteSystemFont()
    {
        if (!NativeRequested()) return;
        var factory = new CoreTextFontFactory();
        Assert.Null(factory.CreateMemoryFace(new byte[32], 0));
        Assert.Null(factory.CreateMemoryFace(Arial(), 1));
        Assert.Null(factory.CreateMemoryFace(Arial(), uint.MaxValue));
        using var collection = factory.CreateMemoryFace(File.ReadAllBytes("/System/Library/Fonts/Helvetica.ttc"), 0);
        // A present valid collection is required evidence rather than an ignored missing file.
        Assert.NotNull(collection);
        Assert.True(collection.GetGlyph(FontCharacter.FromUnicode('A'), 32, 32).HasGlyph);
        output.WriteLine("CoreText actual invalid font/index rejection and TTC face0 rendering completed.");
    }
}
