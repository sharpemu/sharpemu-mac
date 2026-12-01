// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Ime;
using Xunit;

namespace SharpEmu.Libs.Tests.Ime;

public sealed class ImeKeyboardLayoutTests
{
    // The macOS app runs in globalization-invariant mode, where asking for a culture by name
    // throws; InvariantGlobalizationTests keeps such calls out of the sources. The capitals
    // below are therefore mapped by the layout itself.
    [Theory]
    [InlineData("tr")]
    [InlineData("az")]
    [InlineData(" TR ")]
    public void TheTurkishLayoutCapitalizesItsTwoLettersIAsTurkishDoes(string language)
    {
        var keys = Letters(language);

        Assert.Equal("İ", keys["i"]);
        Assert.Equal("I", keys["ı"]);
        Assert.Equal("Ğ", keys["ğ"]);
        Assert.Equal("Ş", keys["ş"]);
        Assert.Equal("Ç", keys["ç"]);
        Assert.Equal("Ö", keys["ö"]);
        Assert.Equal("Ü", keys["ü"]);
        Assert.Equal("Q", keys["q"]);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("en")]
    [InlineData("de")]
    public void OtherLayoutsCapitalizeIAsLatinDoes(string? language)
    {
        var keys = Letters(language);

        Assert.Equal("I", keys["i"]);
        Assert.DoesNotContain("ı", keys.Keys);
    }

    [Fact]
    public void TheAccentsPageCapitalizesBothLettersIAsTurkishDoes()
    {
        var keys = ImeKeyboardLayout.Rows(ImePage.Accents, null)
            .SelectMany(static row => row)
            .Where(static key => key.Kind == ImeKeyKind.Character)
            .ToDictionary(static key => key.Lower, static key => key.Upper);

        Assert.Equal("İ", keys["i"]);
        Assert.Equal("I", keys["ı"]);
        Assert.Equal("ẞ", keys["ß"]);
        Assert.Equal("Œ", keys["œ"]);
        Assert.Equal("Ə", keys["ə"]);
    }

    [Fact]
    public void TheGermanLayoutCapitalizesTheSharpS()
    {
        var keys = Letters("de");

        Assert.Equal("ẞ", keys["ß"]);
        Assert.Equal("Ü", keys["ü"]);
    }

    [Fact]
    public void EveryCharacterKeyOfEveryPageHasACapital()
    {
        foreach (var page in Enum.GetValues<ImePage>())
        {
            foreach (var language in new[] { null, "en", "de", "tr" })
            {
                foreach (var key in ImeKeyboardLayout.Rows(page, language).SelectMany(static row => row))
                {
                    if (key.Kind == ImeKeyKind.Character)
                    {
                        Assert.False(string.IsNullOrEmpty(key.Lower));
                        Assert.False(string.IsNullOrEmpty(key.Upper));
                    }
                }
            }
        }
    }

    private static Dictionary<string, string> Letters(string? language) =>
        ImeKeyboardLayout.Rows(ImePage.Letters, language)
            .SelectMany(static row => row)
            .Where(static key => key.Kind == ImeKeyKind.Character)
            .GroupBy(static key => key.Lower)
            .ToDictionary(static keys => keys.Key, static keys => keys.First().Upper);
}
