// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Overlay;
using SharpEmu.Libs.Pad;
using SharpEmu.Libs.VideoOut.Upscaling;

namespace SharpEmu.GUI;

/// <summary>
/// What a game takes from the launcher's own settings rather than its launch configuration: the
/// on-screen keyboard's default text, and the palette, language and strings the in-game overlays
/// (the IME keyboard, the save data list) are drawn with, so they follow the launcher's theme and language,
/// the PS5 Pro (PSSR) upscaler choice and the controller mapping (keyboard layout, per-controller profiles, mouse).
/// </summary>
public static class EmulatorLaunchVariables
{
    public static IReadOnlyDictionary<string, string?> Build(GuiSettings settings) => Build(settings, OperatingSystem.IsMacOS());

    // macOS: the value the Metal backend acts on (a DLSS/FSR/XeSS choice saved on another OS runs as MetalFX temporal);
    // elsewhere a MetalFX choice saved on a Mac runs as Auto, as the Vulkan backend reads it.
    internal static IReadOnlyDictionary<string, string?> Build(GuiSettings settings, bool macOS) =>
        new Dictionary<string, string?>(StringComparer.OrdinalIgnoreCase)
        {
            [LaunchConfiguration.DefaultProfileVariable] = GuiSettings.NormalizeDefaultProfile(settings.DefaultProfile),
            [OverlayPalette.EnvironmentVariable] = LauncherThemes.EmulatorPalette(settings),
            [OverlayText.LanguageVariable] = EmulatorOverlayText.Language(settings),
            [OverlayText.StringsVariable] = EmulatorOverlayText.Strings(settings),
            [SuperResolutionSettings.UpscalerVariable] = PssrUpscalerChoices.VariableValue(settings.PssrUpscaler, macOS),
            [SuperResolutionSettings.QualityVariable] = PssrQualityChoices.VariableValue(settings.PssrQuality),
            [SuperResolutionSettings.FrameInterpolationVariable] = macOS && settings.FrameInterpolation ? "1" : null,
            [InputSettings.EnvironmentVariable] = settings.Input.ToEnvironment(),
        };
}
