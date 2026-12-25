// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Application;

/// <summary>
/// The upscaling quality of PS5-mode games (<see cref="ApplicationSettings.PssrQuality"/>) and the
/// <c>SHARPEMU_PSSR_QUALITY</c> value it launches with, which <c>SuperResolutionSettings.ParseQuality</c> reads
/// (Application cannot reference Libs; a Libs test checks that the two agree).
/// </summary>
public static class PssrQualityChoices
{
    public const string Variable = "SHARPEMU_PSSR_QUALITY";

    public const string Off = "Off";
    public const string Quality = "Quality";
    public const string Dlaa = "Dlaa";

    public static IReadOnlyList<string> All { get; } = [Off, Quality, Dlaa];

    /// <summary>The variable's value for a saved setting; null leaves it unset.</summary>
    public static string? VariableValue(string? saved) =>
        All.FirstOrDefault(choice => string.Equals(choice, saved?.Trim(), StringComparison.OrdinalIgnoreCase)) switch
        {
            Quality => "quality",
            Dlaa => "dlaa",
            _ => null,
        };
}
