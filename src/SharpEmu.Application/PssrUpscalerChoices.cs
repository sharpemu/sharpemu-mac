// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Application;

/// <summary>
/// The PSSR upscaler setting (<see cref="ApplicationSettings.PssrUpscaler"/>): which choices the launcher offers on
/// each OS, what a saved value means on this OS, and the <c>SHARPEMU_PSSR_UPSCALER</c> value it launches with.
/// The values are the names of <c>SharpEmu.Libs.VideoOut.Upscaling.SuperResolutionUpscaler</c>, and the variable
/// values are what its <c>SuperResolutionSettings.Parse</c> reads (Application cannot reference Libs; a Libs test
/// checks that the two agree).
/// </summary>
public static class PssrUpscalerChoices
{
    public const string Variable = "SHARPEMU_PSSR_UPSCALER";

    public const string Auto = "Auto";
    public const string Dlss = "Dlss";
    public const string Fsr = "Fsr";
    public const string Xess = "Xess";
    public const string Basic = "Basic";
    public const string MetalFxTemporal = "MetalFxTemporal";
    public const string MetalFxSpatial = "MetalFxSpatial";

    /// <summary>Every value a settings file may hold, whichever OS saved it.</summary>
    public static IReadOnlyList<string> All { get; } = [Auto, Dlss, Fsr, Xess, Basic, MetalFxTemporal, MetalFxSpatial];

    // macOS renders through Metal, where MetalFX and the basic path are the only upscalers; DLSS, FSR and XeSS are
    // Windows/Linux runtimes and MetalFX does not exist there.
    private static readonly string[] MacChoices = [Auto, MetalFxTemporal, MetalFxSpatial, Basic];
    private static readonly string[] OtherChoices = [Auto, Dlss, Fsr, Xess, Basic];

    /// <summary>The choices the launcher lists on this OS, in display order.</summary>
    public static IReadOnlyList<string> For(bool macOS) => macOS ? MacChoices : OtherChoices;

    /// <summary>
    /// The listed choice a saved value acts as on this OS, the way the backend reads it: on macOS the Metal backend
    /// runs DLSS, FSR and XeSS requests as MetalFX temporal; elsewhere a MetalFX request is read as Auto. Unknown
    /// values are Auto, as <c>SuperResolutionSettings.Parse</c> reads them.
    /// </summary>
    public static string Effective(string? saved, bool macOS)
    {
        var value = All.FirstOrDefault(choice => string.Equals(choice, saved?.Trim(), StringComparison.OrdinalIgnoreCase)) ?? Auto;
        return macOS
            ? value is Dlss or Fsr or Xess ? MetalFxTemporal : value
            : value is MetalFxTemporal or MetalFxSpatial ? Auto : value;
    }

    /// <summary>The <c>SHARPEMU_PSSR_UPSCALER</c> value a launch on this OS passes for a saved value.</summary>
    public static string VariableValue(string? saved, bool macOS) => Effective(saved, macOS) switch
    {
        Dlss => "dlss",
        Fsr => "fsr",
        Xess => "xess",
        Basic => "basic",
        MetalFxTemporal => "metalfx",
        MetalFxSpatial => "metalfx-spatial",
        _ => "auto",
    };
}
