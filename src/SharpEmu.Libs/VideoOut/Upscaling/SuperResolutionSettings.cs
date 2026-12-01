// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.VideoOut.Upscaling;

public enum SuperResolutionUpscaler
{
    Auto,
    Dlss,
    Basic,
    Fsr,
    Xess,
    // Apple's MetalFX scalers, used by the Metal backend (macOS only).
    MetalFxTemporal,
    MetalFxSpatial,
}

public enum SuperResolutionBackend
{
    Dlss,
    Fsr,
    Basic,
    Xess,
    MetalFxTemporal,
    MetalFxSpatial,
}

public static class SuperResolutionSettings
{
    public const string UpscalerVariable = "SHARPEMU_PSSR_UPSCALER";

    // SHARPEMU_METAL_V2_METALFX=0 keeps the Metal backend off MetalFX: every PSSR dispatch takes the basic
    // (jitter-compensated, else plain scaled) path, whatever SHARPEMU_PSSR_UPSCALER asks for.
    public const string MetalFxVariable = "SHARPEMU_METAL_V2_METALFX";

    public static SuperResolutionUpscaler Requested => Parse(Environment.GetEnvironmentVariable(UpscalerVariable));

    public static bool MetalFxAllowed => Environment.GetEnvironmentVariable(MetalFxVariable) != "0";

    public static SuperResolutionUpscaler Parse(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        "dlss" => SuperResolutionUpscaler.Dlss,
        "fsr" => SuperResolutionUpscaler.Fsr,
        "xess" => SuperResolutionUpscaler.Xess,
        "basic" or "off" => SuperResolutionUpscaler.Basic,
        "metalfx" or "metalfx-temporal" => SuperResolutionUpscaler.MetalFxTemporal,
        "metalfx-spatial" => SuperResolutionUpscaler.MetalFxSpatial,
        _ => SuperResolutionUpscaler.Auto,
    };

    // The value SHARPEMU_PSSR_UPSCALER takes for each choice (what Parse reads back).
    public static string ToVariableValue(SuperResolutionUpscaler upscaler) => upscaler switch
    {
        SuperResolutionUpscaler.Dlss => "dlss",
        SuperResolutionUpscaler.Fsr => "fsr",
        SuperResolutionUpscaler.Xess => "xess",
        SuperResolutionUpscaler.Basic => "basic",
        SuperResolutionUpscaler.MetalFxTemporal => "metalfx",
        SuperResolutionUpscaler.MetalFxSpatial => "metalfx-spatial",
        _ => "auto",
    };

    public static SuperResolutionBackend Choose(SuperResolutionUpscaler requested, SharpEmu.Logging.HostGpuVendor vendor) =>
        Choose(requested, vendor, OperatingSystem.IsMacOS(), MetalFxAllowed);

    // metal: the host renders through the Metal backend (macOS), where only MetalFX and the basic paths exist;
    // DLSS, FSR and XeSS are Windows/Linux runtimes and are never chosen there (Begin says so for an explicit ask).
    public static SuperResolutionBackend Choose(
        SuperResolutionUpscaler requested, SharpEmu.Logging.HostGpuVendor vendor, bool metal, bool metalFxAllowed = true)
    {
        if (metal)
        {
            return !metalFxAllowed || requested == SuperResolutionUpscaler.Basic
                ? SuperResolutionBackend.Basic
                : requested == SuperResolutionUpscaler.MetalFxSpatial
                    ? SuperResolutionBackend.MetalFxSpatial
                    : SuperResolutionBackend.MetalFxTemporal;
        }

        return requested switch
        {
            SuperResolutionUpscaler.Dlss => SuperResolutionBackend.Dlss,
            SuperResolutionUpscaler.Fsr => SuperResolutionBackend.Fsr,
            SuperResolutionUpscaler.Xess => SuperResolutionBackend.Xess,
            SuperResolutionUpscaler.Basic => SuperResolutionBackend.Basic,
            // MetalFX exists only on macOS: elsewhere an explicit MetalFX choice is read as auto.
            _ => vendor switch
            {
                SharpEmu.Logging.HostGpuVendor.Nvidia or SharpEmu.Logging.HostGpuVendor.Unknown => SuperResolutionBackend.Dlss,
                // DLSS needs an NVIDIA GPU; FSR runs on any vendor (an Apple GPU off the Metal backend included).
                SharpEmu.Logging.HostGpuVendor.Amd or SharpEmu.Logging.HostGpuVendor.Intel or SharpEmu.Logging.HostGpuVendor.Apple
                    => SuperResolutionBackend.Fsr,
                _ => throw new ArgumentOutOfRangeException(nameof(vendor), vendor, "Unhandled host GPU vendor."),
            },
        };
    }

    public static SuperResolutionBackend Backend => Choose(Requested, SharpEmu.Logging.HostSystemInfo.GpuVendor);

    public static bool WantsDlss => Backend == SuperResolutionBackend.Dlss;

    public static bool WantsFsr => Backend == SuperResolutionBackend.Fsr;
}

public static class SuperResolutionStartup
{
    // The Streamline (DLSS) runtime lives in SharpEmu.Gpu.Vulkan, which Libs does not reference; the Vulkan
    // backend installs its starter here. The Metal backend runs MetalFX in its render host and needs none.
    public static Action<string>? StartDlssRuntime { get; set; }

    public static void Begin()
    {
        if (!SharpEmu.Libs.Kernel.ConsoleHardware.IsPro)
        {
            return;
        }

        var gpu = SharpEmu.Logging.HostSystemInfo.GpuName;
        var requested = SuperResolutionSettings.Requested;
        switch (SuperResolutionSettings.Backend)
        {
            case SuperResolutionBackend.Dlss:
                Console.Error.WriteLine($"[PSSR][INFO] PSSR upscaler: DLSS ({requested}, GPU: {gpu}).");
                if (StartDlssRuntime is { } start)
                {
                    start(DlssRuntimeFiles.DefaultDirectory);
                }
                else
                {
                    Console.Error.WriteLine("[PSSR][WARN] This graphics backend has no DLSS runtime; PSSR is not upscaled by DLSS.");
                }
                break;
            case SuperResolutionBackend.Fsr:
                Console.Error.WriteLine($"[PSSR][INFO] PSSR upscaler: FSR ({requested}, GPU: {gpu}).");
                break;
            case SuperResolutionBackend.Xess:
                Console.Error.WriteLine($"[PSSR][INFO] PSSR upscaler: XeSS ({requested}, GPU: {gpu}).");
                break;
            case SuperResolutionBackend.MetalFxTemporal or SuperResolutionBackend.MetalFxSpatial:
                if (requested is SuperResolutionUpscaler.Dlss or SuperResolutionUpscaler.Fsr or SuperResolutionUpscaler.Xess)
                {
                    Console.Error.WriteLine($"[PSSR][WARN] {requested} is not available on macOS; using MetalFX.");
                }

                Console.Error.WriteLine(
                    $"[PSSR][INFO] PSSR upscaler: MetalFX {(SuperResolutionSettings.Backend == SuperResolutionBackend.MetalFxSpatial ? "spatial" : "temporal")} ({requested}, GPU: {gpu}).");
                break;
            default:
                Console.Error.WriteLine(OperatingSystem.IsMacOS() && !SuperResolutionSettings.MetalFxAllowed
                    ? $"[PSSR][INFO] PSSR upscaler: basic ({SuperResolutionSettings.MetalFxVariable}=0)."
                    : "[PSSR][INFO] PSSR upscaler: basic (set in the PSSR settings).");
                break;
        }
    }
}

public static class UpscalerFolders
{
    public const string Root = "upscalers";

    public static string For(string executableDirectory, string backend) => Path.Combine(executableDirectory, Root, backend);
}

public readonly record struct DlssRuntimeFile(string Name, string Source, string Url);

public static class DlssRuntimeFiles
{
    public const string StreamlineVersion = "2.14.16";
    public const string StreamlineReleasesUrl = "https://github.com/NVIDIA-RTX/Streamline/releases/tag/v" + StreamlineVersion;
    public const string Interposer = "sl.interposer.dll";
    public const string FolderName = "streamline";

    public static IReadOnlyList<DlssRuntimeFile> Required { get; } =
    [
        new(Interposer, "Streamline SDK (bin/x64)", StreamlineReleasesUrl),
        new("sl.common.dll", "Streamline SDK (bin/x64)", StreamlineReleasesUrl),
        new("sl.dlss.dll", "Streamline SDK (bin/x64)", StreamlineReleasesUrl),
        new("nvngx_dlss.dll", "Streamline SDK (bin/x64)", StreamlineReleasesUrl),
    ];

    public static string DirectoryFor(string executableDirectory) => UpscalerFolders.For(executableDirectory, FolderName);

    public static string DefaultDirectory => DirectoryFor(AppContext.BaseDirectory);

    public static IReadOnlyList<DlssRuntimeFile> Missing(string directory) =>
        Required.Where(file => !File.Exists(Path.Combine(directory, file.Name))).ToArray();
}

public static class FsrRuntimeFiles
{
    public const string SdkVersion = "2.4.0";
    public const string SdkReleaseUrl = "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/releases/tag/v" + SdkVersion;
    public const string Loader = "amd_fidelityfx_loader_vk.dll";
    public const string Upscaler = "amd_fidelityfx_upscaler_vk.dll";

    public static IReadOnlyList<string> Required { get; } = [Loader, Upscaler];

    public static string DirectoryFor(string executableDirectory) => UpscalerFolders.For(executableDirectory, "fsr");

    public static string DefaultDirectory => DirectoryFor(AppContext.BaseDirectory);

    public static IReadOnlyList<string> Missing(string directory) =>
        Required.Where(file => !File.Exists(Path.Combine(directory, file))).ToArray();
}

public static class XessRuntimeFiles
{
    public const string SdkVersion = "3.0.2";
    public const string SdkReleaseUrl = "https://github.com/intel/xess/releases/tag/v" + SdkVersion;
    public const string Library = "libxess.dll";

    public static IReadOnlyList<string> Required { get; } = [Library];

    public static string DirectoryFor(string executableDirectory) => UpscalerFolders.For(executableDirectory, "xess");
    public static string DefaultDirectory => DirectoryFor(AppContext.BaseDirectory);
    public static IReadOnlyList<string> Missing(string directory) =>
        Required.Where(file => !File.Exists(Path.Combine(directory, file))).ToArray();
}
