// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Kernel;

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
    public const string QualityVariable = "SHARPEMU_PSSR_QUALITY";

    // SHARPEMU_METAL_V2_METALFX=0 keeps the Metal backend off MetalFX: every PSSR dispatch takes the basic
    // (jitter-compensated, else plain scaled) path, whatever SHARPEMU_PSSR_UPSCALER asks for.
    public const string MetalFxVariable = "SHARPEMU_METAL_V2_METALFX";

    // SHARPEMU_FRAME_INTERPOLATION=1: the Metal backend shows a frame made by MetalFX between every two frames of a game
    // that it upscales. Off by default: it adds half a frame of latency and pictures the game did not draw.
    public const string FrameInterpolationVariable = "SHARPEMU_FRAME_INTERPOLATION";

    public static bool FrameInterpolationRequested => Environment.GetEnvironmentVariable(FrameInterpolationVariable)?.Trim() == "1";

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

    public static SuperResolutionQuality? ParseQuality(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        "quality" => SuperResolutionQuality.Quality,
        "dlaa" => SuperResolutionQuality.Dlaa,
        _ => null,
    };

    public static SuperResolutionQuality? Quality { get; private set; }

    public static SuperResolutionPlan? Plan { get; private set; }

    public static bool Enabled => ConsoleHardware.IsPro || Quality is not null;

    /// <summary>Test hook: the quality and the plan as an earlier choice left them.</summary>
    internal static void SetForTests(SuperResolutionQuality? quality, SuperResolutionPlan? plan) => (Quality, Plan) = (quality, plan);

    /// <summary>
    /// Why PS5-mode upscaling cannot run with the basic path chosen: a plain stretch of the planned render size would
    /// only blur the game.
    /// </summary>
    internal static string BasicRefusal(bool metal, bool metalFxAllowed) => (metal, metalFxAllowed) switch
    {
        (true, false) => $"it needs MetalFX, which {MetalFxVariable}=0 turns off.",
        (true, true) => $"it needs MetalFX; {UpscalerVariable} selects the basic upscaler.",
        _ => "it needs DLSS, FSR or XeSS.",
    };

    /// <summary>
    /// Whether the scaler has nothing to do at this quality: at the full resolution there is nothing to enlarge, and MetalFX's
    /// spatial scaler reads no earlier frames that would smooth edges.
    /// </summary>
    public static bool HasNoEffect(SuperResolutionQuality? quality, SuperResolutionBackend backend) =>
        quality == SuperResolutionQuality.Dlaa && backend == SuperResolutionBackend.MetalFxSpatial;

    internal static void SelectQuality(Func<bool> gameSupportsUpscaling)
    {
        Quality = null;
        Plan = null;
        var value = Environment.GetEnvironmentVariable(QualityVariable);
        if (string.IsNullOrWhiteSpace(value))
        {
            return;
        }

        if (ParseQuality(value) is not { } quality)
        {
            Console.Error.WriteLine(
                $"[PSSR][WARN] {QualityVariable}={value.Trim()} is unknown; use quality or dlaa.");
            return;
        }

        if (ConsoleHardware.IsPro)
        {
            Console.Error.WriteLine($"[PSSR][INFO] {QualityVariable} applies to the PS5 console model; in PS5 Pro mode the game sets its resolution.");
            return;
        }

        if (!gameSupportsUpscaling())
        {
            return;
        }

        var (missing, directory) = Backend switch
        {
            SuperResolutionBackend.Dlss => (DlssRuntimeFiles.Missing(DlssRuntimeFiles.DefaultDirectory).Select(file => file.Name).ToArray(),
                DlssRuntimeFiles.DefaultDirectory),
            SuperResolutionBackend.Fsr => (FsrRuntimeFiles.Missing(FsrRuntimeFiles.DefaultDirectory), FsrRuntimeFiles.DefaultDirectory),
            SuperResolutionBackend.Xess => (XessRuntimeFiles.Missing(XessRuntimeFiles.DefaultDirectory), XessRuntimeFiles.DefaultDirectory),
            _ => ((IReadOnlyList<string>)[], string.Empty),
        };
        if (Backend == SuperResolutionBackend.Basic || missing.Count != 0)
        {
            Console.Error.WriteLine($"[PSSR][WARN] {QualityVariable} is ignored: " + (missing.Count == 0
                ? BasicRefusal(OperatingSystem.IsMacOS(), MetalFxAllowed)
                : $"{Backend} needs {string.Join(", ", missing)} in {directory}."));
            return;
        }

        if (HasNoEffect(quality, Backend))
        {
            Console.Error.WriteLine($"[PSSR][WARN] {QualityVariable}=dlaa smooths no edges with {UpscalerVariable}=metalfx-spatial, which reads no earlier frames; use metalfx.");
        }

        Quality = quality;
    }

    public static SuperResolutionPlan CreatePlan(SuperResolutionQuality quality, uint gameWidth, uint gameHeight)
    {
        var (displayWidth, displayHeight) = PlannedDisplay(HostVideoHost.QueryDisplaySize(), HostVideoHost.CurrentOptions.GuestDisplaySize);
        var plan = SuperResolutionPlan.Create(quality, displayWidth, displayHeight, gameWidth, gameHeight);
        Plan = plan;
        Console.Error.WriteLine(
            $"[PSSR][INFO] {Backend} {quality} for a {displayWidth}x{displayHeight} display: the game renders " +
            $"{plan.RenderWidth}x{plan.RenderHeight}, the upscaler outputs {plan.OutputWidth}x{plan.OutputHeight}.");
        return plan;
    }

    /// <summary>
    /// The display the upscaler works for: the screen, but not more than the game is told it has. That one is 1080p unless
    /// the user asks for more, and the pixels of a Retina screen are over three times as many.
    /// </summary>
    internal static (uint Width, uint Height) PlannedDisplay((int Width, int Height)? screen, (uint Width, uint Height) guest) =>
        screen is var (width, height)
            ? (Math.Min((uint)Math.Max(width, 1), guest.Width), Math.Min((uint)Math.Max(height, 1), guest.Height))
            : guest;
}

public static class SuperResolutionStartup
{
    // The Streamline (DLSS) runtime lives in SharpEmu.Gpu.Vulkan, which Libs does not reference; the Vulkan
    // backend installs its starter here. The Metal backend runs MetalFX in its render host and needs none.
    public static Action<string>? StartDlssRuntime { get; set; }

    public static void Begin()
    {
        if (!SuperResolutionSettings.Enabled)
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
                    : "[PSSR][INFO] PSSR upscaler: basic (set in the upscaling settings).");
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
