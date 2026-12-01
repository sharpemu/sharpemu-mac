// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Ime;

internal enum ImeKeyKind
{
    Character,
    Shift,
    Page,
    Space,
    Backspace,
    CursorLeft,
    CursorRight,
    Done,
}

internal enum ImePage
{
    Letters,
    Symbols,
    Accents,
}

internal sealed record ImeKey(ImeKeyKind Kind, string Lower, string Upper, float Width);

internal static class ImeKeyboardLayout
{
    internal const float Columns = 12;

    private const string AccentsRow0 = "àáâäåæçćčèéê";
    private const string AccentsRow1 = "ëęəìíîïığłñń";
    private const string AccentsRow2 = "òóôöõőøœśşšß";
    private const string AccentsRow3 = "ùúûüűiźżž";

    internal static IReadOnlyList<IReadOnlyList<ImeKey>> Rows(ImePage page, string? language)
    {
        var rows = new List<IReadOnlyList<ImeKey>>(5);
        switch (page)
        {
            case ImePage.Symbols:
                rows.Add(Characters("1234567890", Casing.Invariant));
                rows.Add(Characters("!@#$%^&*()-_", Casing.Invariant));
                rows.Add(Characters("=+/\\:;'\"?~`|", Casing.Invariant));
                rows.Add(ShiftRow("<>[]{}€£¥", Casing.Invariant));
                break;
            case ImePage.Accents:
                rows.Add(Characters(AccentsRow0, Casing.Turkish));
                rows.Add(Characters(AccentsRow1, Casing.Turkish));
                rows.Add(Characters(AccentsRow2, Casing.Turkish));
                rows.Add(ShiftRow(AccentsRow3, Casing.Turkish));
                break;
            default:
                var (top, middle, bottom, casing) = Letters(language);
                rows.Add(Characters("1234567890", Casing.Invariant));
                rows.Add(Characters(top, casing));
                rows.Add(Characters(middle, casing));
                rows.Add(ShiftRow(bottom, casing));
                break;
        }

        rows.Add(
        [
            new ImeKey(ImeKeyKind.Page, string.Empty, string.Empty, 1.5f),
            Character(",", Casing.Invariant),
            new ImeKey(ImeKeyKind.Space, " ", " ", 4),
            Character(".", Casing.Invariant),
            new ImeKey(ImeKeyKind.CursorLeft, string.Empty, string.Empty, 1),
            new ImeKey(ImeKeyKind.CursorRight, string.Empty, string.Empty, 1),
            new ImeKey(ImeKeyKind.Done, string.Empty, string.Empty, 2.5f),
        ]);
        return rows;
    }

    internal static float RowWidth(IReadOnlyList<ImeKey> row)
    {
        var width = 0f;
        foreach (var key in row)
        {
            width += key.Width;
        }

        return width;
    }

    private static (string Top, string Middle, string Bottom, Casing Casing) Letters(string? language) =>
        language?.Trim().ToLowerInvariant() switch
        {
            "tr" or "az" => ("qwertyuıopğü", "asdfghjklşi", "zxcvbnmöç", Casing.Turkish),
            "de" => ("qwertzuiopü", "asdfghjklöä", "yxcvbnmß-", Casing.Invariant),
            _ => ("qwertyuiop", "asdfghjkl", "zxcvbnm-'", Casing.Invariant),
        };

    private static List<ImeKey> Characters(string characters, Casing casing)
    {
        var keys = new List<ImeKey>(characters.Length);
        foreach (var rune in characters.EnumerateRunes())
        {
            keys.Add(Character(rune.ToString(), casing));
        }

        return keys;
    }

    private static List<ImeKey> ShiftRow(string characters, Casing casing)
    {
        var keys = new List<ImeKey> { new(ImeKeyKind.Shift, string.Empty, string.Empty, 1.5f) };
        keys.AddRange(Characters(characters, casing));
        keys.Add(new ImeKey(ImeKeyKind.Backspace, string.Empty, string.Empty, 1.5f));
        return keys;
    }

    private static ImeKey Character(string lower, Casing casing) =>
        new(ImeKeyKind.Character, lower, Upper(lower, casing), 1);

    // The app runs in globalization-invariant mode, where no culture but the invariant one
    // exists (asking for "tr-TR" throws), so the two Turkish letters whose capitals differ
    // from the invariant mapping are mapped here: dotted i to İ, dotless ı to I.
    private enum Casing
    {
        Invariant,
        Turkish,
    }

    private static string Upper(string lower, Casing casing) => lower switch
    {
        "ß" => "ẞ",
        "i" when casing == Casing.Turkish => "İ",
        "ı" => "I",
        _ => lower.ToUpperInvariant(),
    };
}
