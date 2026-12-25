// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Avalonia.Media;

namespace SharpEmu.GUI;

/// <param name="AlwaysShown">Shown whatever the search text is: it says that lines are missing.</param>
public sealed record LogLine(string Text, IBrush Brush, bool AlwaysShown = false)
{
    /// <summary>Whether the line shows for this search text; an empty one shows everything.</summary>
    public bool Matches(string search) =>
        AlwaysShown || search.Length == 0 || Text.Contains(search, StringComparison.OrdinalIgnoreCase);
}
