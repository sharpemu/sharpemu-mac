// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using Avalonia.Controls;
using SharpEmu.Libs.VideoOut.Upscaling;

namespace SharpEmu.GUI;

public partial class MainWindow
{
    private readonly LocalizedChoice[] _consoleModelChoices =
    [
        LocalizedChoice.FromKey("PS5", "Options.Console.Model.Ps5"),
        LocalizedChoice.FromKey("PS5Pro", "Options.Console.Model.Ps5Pro"),
    ];

    // The upscalers this OS has (PssrUpscalerChoices.For): MetalFX and basic on macOS, DLSS/FSR/XeSS and basic elsewhere.
    private readonly LocalizedChoice[] _pssrUpscalerChoices = PssrUpscalerChoices.For(OperatingSystem.IsMacOS())
        .Select(value => LocalizedChoice.FromKey(value, value switch
        {
            PssrUpscalerChoices.Xess => "Options.Pssr.Group.Xess",
            _ => "Options.Pssr.Upscaler." + value,
        }))
        .ToArray();

    private readonly LocalizedChoice[] _pssrQualityChoices =
    [
        LocalizedChoice.FromKey("Off", "Common.Off"),
        LocalizedChoice.FromKey("Quality", "Options.Pssr.Quality.Quality"),
        LocalizedChoice.FromKey("Dlaa", OperatingSystem.IsMacOS() ? "Options.Pssr.Quality.Dlaa.Mac" : "Options.Pssr.Quality.Dlaa"),
    ];

    private void InitializePssrControls()
    {
        ConsoleModelBox.ItemsSource = _consoleModelChoices;
        PssrUpscalerBox.ItemsSource = _pssrUpscalerChoices;
        PssrQualityBox.ItemsSource = _pssrQualityChoices;
        ConsoleModelBox.SelectionChanged += (_, _) =>
        {
            _settings.ConsoleModel = SelectedComboText(ConsoleModelBox, "PS5");
            UpdatePssrQualityNotice();
            ScheduleSettingsSave();
        };
        PssrUpscalerBox.SelectionChanged += (_, _) =>
        {
            // A value saved on another OS is shown as what it acts as here; it is only replaced when the user picks.
            var selected = SelectedComboText(PssrUpscalerBox, PssrUpscalerChoices.Auto);
            if (!string.Equals(selected, PssrUpscalerChoices.Effective(_settings.PssrUpscaler, OperatingSystem.IsMacOS()), StringComparison.Ordinal))
            {
                _settings.PssrUpscaler = selected;
                ScheduleSettingsSave();
            }

            UpdatePssrAutoChoice();
            UpdatePssrQualityNotice();
        };
        PssrQualityBox.SelectionChanged += (_, _) =>
        {
            _settings.PssrQuality = SelectedComboText(PssrQualityBox, "Off");
            UpdatePssrQualityNotice();
            ScheduleSettingsSave();
        };
        FrameInterpolationToggle.IsCheckedChanged += (_, _) =>
        {
            _settings.FrameInterpolation = FrameInterpolationToggle.IsChecked == true;
            ScheduleSettingsSave();
        };
        DlssInstallButton.Click += async (_, _) => await InstallUpscalerAsync(SuperResolutionBackend.Dlss);
        StreamlineDownloadButton.Click += (_, _) => OpenWebPage(DlssRuntimeFiles.StreamlineReleasesUrl);
        DlssFolderButton.Click += (_, _) => OpenFolder(DlssDirectory());
        DlssRefreshButton.Click += (_, _) =>
        {
            _dlssFilesCheckedAt = DateTime.Now;
            UpdateDlssFilesStatus();
        };
        FsrInstallButton.Click += async (_, _) => await InstallUpscalerAsync(SuperResolutionBackend.Fsr);
        FsrDownloadButton.Click += (_, _) => OpenWebPage(FsrRuntimeFiles.SdkReleaseUrl);
        FsrFolderButton.Click += (_, _) => OpenFolder(FsrDirectory());
        FsrRefreshButton.Click += (_, _) =>
        {
            _fsrFilesCheckedAt = DateTime.Now;
            UpdateFsrFilesStatus();
        };
        XessInstallButton.Click += async (_, _) => await InstallUpscalerAsync(SuperResolutionBackend.Xess);
        XessDownloadButton.Click += (_, _) => OpenWebPage(XessRuntimeFiles.SdkReleaseUrl);
        XessFolderButton.Click += (_, _) => OpenFolder(XessDirectory());
        XessRefreshButton.Click += (_, _) =>
        {
            _xessFilesCheckedAt = DateTime.Now;
            UpdateXessFilesStatus();
        };
        DlssInstallButton.IsVisible = FsrInstallButton.IsVisible = XessInstallButton.IsVisible = UpscalerInstaller.IsSupported;
        // macOS has MetalFX, built into the OS: no DLSS/FSR/XeSS runtimes to find, download or install.
        var vendorRuntimes = !OperatingSystem.IsMacOS();
        FrameInterpolationRow.IsVisible = OperatingSystem.IsMacOS();
        PssrDlssHeader.IsVisible = PssrDlssGroup.IsVisible = vendorRuntimes;
        PssrFsrHeader.IsVisible = PssrFsrGroup.IsVisible = vendorRuntimes;
        PssrXessHeader.IsVisible = PssrXessGroup.IsVisible = vendorRuntimes;
        if (OperatingSystem.IsMacOS())
        {
            PssrPageDescription.Bind(TextBlock.TextProperty, LocalizedBinding("Options.Page.Pssr.Desc.Mac"));
            PssrQualityRow.Bind(SettingRow.DescriptionProperty, LocalizedBinding("Options.Pssr.Quality.Desc.Mac"));
            PssrUpscalerRow.Bind(SettingRow.DescriptionProperty, LocalizedBinding("Options.Pssr.Upscaler.Desc.Mac"));
            PssrAutoChoiceRow.Bind(SettingRow.LabelProperty, LocalizedBinding("Options.Pssr.AutoChoice.Label.Mac"));
        }

        UpdateUpscalerInstallButtons();
    }

    private DateTime? _dlssFilesCheckedAt;
    private DateTime? _fsrFilesCheckedAt;
    private DateTime? _xessFilesCheckedAt;

    private void ApplyPssrSettingsToControls()
    {
        ConsoleModelBox.SelectedIndex = ChoiceIndex(_settings.ConsoleModel, _consoleModelChoices.Select(choice => choice.Value).ToArray());
        PssrUpscalerBox.SelectedIndex = ChoiceIndex(
            PssrUpscalerChoices.Effective(_settings.PssrUpscaler, OperatingSystem.IsMacOS()),
            _pssrUpscalerChoices.Select(choice => choice.Value).ToArray());
        FrameInterpolationToggle.IsChecked = _settings.FrameInterpolation;
        PssrQualityBox.SelectedIndex = ChoiceIndex(_settings.PssrQuality, _pssrQualityChoices.Select(choice => choice.Value).ToArray());
        UpdateDlssFilesStatus();
        UpdateFsrFilesStatus();
        UpdateXessFilesStatus();
    }

    private void RefreshPssrChoices()
    {
        RefreshChoices(_consoleModelChoices);
        RefreshChoices(_pssrUpscalerChoices);
        RefreshChoices(_pssrQualityChoices);
        UpdateDlssFilesStatus();
        UpdateFsrFilesStatus();
        UpdateXessFilesStatus();
    }

    private void UpdatePssrAutoChoice()
    {
        var localization = Localization.Instance;
        var gpu = SharpEmu.Logging.HostSystemInfo.GpuName;
        var vendor = SharpEmu.Logging.HostSystemInfo.GpuVendor;
        if (OperatingSystem.IsMacOS())
        {
            // The Metal backend's own choice for Auto (SuperResolutionSettings.Choose with metal: true): MetalFX
            // temporal, or basic when SHARPEMU_METAL_V2_METALFX=0. Every Apple silicon GPU has MetalFX.
            var metalBackend = SuperResolutionSettings.Choose(SuperResolutionUpscaler.Auto, vendor, metal: true, SuperResolutionSettings.MetalFxAllowed);
            var known = !string.IsNullOrWhiteSpace(gpu) && !string.Equals(gpu, "unknown", StringComparison.OrdinalIgnoreCase);
            PssrAutoChoiceRow.Description = metalBackend == SuperResolutionBackend.MetalFxTemporal
                ? localization.Format("Options.Pssr.AutoChoice.MetalFx", known ? gpu : "Apple silicon")
                : localization.Get("Options.Pssr.AutoChoice.MetalFxOff");
            PssrAutoChoiceIcon.Text = metalBackend == SuperResolutionBackend.MetalFxTemporal ? "check_circle" : "info";
            PssrAutoChoiceIcon.Foreground = metalBackend == SuperResolutionBackend.MetalFxTemporal ? SuccessLineBrush : WarningLineBrush;
            PssrAutoChoiceIcon.IsVisible = true;
            DlssVendorNotice.IsVisible = false;
            return;
        }

        var backend = SuperResolutionSettings.Choose(SuperResolutionUpscaler.Auto, vendor);
        // An Apple GPU means macOS, where Auto is MetalFX; there is no DLSS/FSR sentence for it.
        PssrAutoChoiceRow.Description = vendor is SharpEmu.Logging.HostGpuVendor.Unknown or SharpEmu.Logging.HostGpuVendor.Apple
            ? localization.Get("Options.Pssr.AutoChoice.Unknown")
            : localization.Format(backend == SuperResolutionBackend.Dlss ? "Options.Pssr.AutoChoice.Dlss" : "Options.Pssr.AutoChoice.Fsr", gpu);
        var nvidiaMissing = vendor is SharpEmu.Logging.HostGpuVendor.Amd or SharpEmu.Logging.HostGpuVendor.Intel;
        DlssVendorNotice.IsVisible = nvidiaMissing;
        if (nvidiaMissing)
        {
            DlssVendorNotice.Text = localization.Format("Options.Pssr.Dlss.NvidiaOnly", gpu);
        }
    }

    private void UpdatePssrQualityNotice()
    {
        var localization = Localization.Instance;
        var pro = _settings.ConsoleModel == "PS5Pro";
        PssrQualityBox.IsEnabled = !pro;
        var requested = RequestedUpscaler(_settings.PssrUpscaler, OperatingSystem.IsMacOS());
        var backend = SuperResolutionSettings.Choose(requested, SharpEmu.Logging.HostSystemInfo.GpuVendor);
        var filesFound = backend switch
        {
            SuperResolutionBackend.Dlss => DlssRuntimeFiles.Missing(DlssDirectory()).Count == 0,
            SuperResolutionBackend.Fsr => FsrRuntimeFiles.Missing(FsrDirectory()).Count == 0,
            SuperResolutionBackend.Xess => XessRuntimeFiles.Missing(XessDirectory()).Count == 0,
            _ => true,
        };
        // Only the missing-files text names the upscaler; the others have no placeholder.
        var notice = PssrQualityNoticeKey(pro, _settings.PssrQuality, requested, backend, filesFound) is { } key
            ? localization.Format(key, backend switch
            {
                SuperResolutionBackend.Dlss => "DLSS", SuperResolutionBackend.Fsr => "FSR", _ => "XeSS",
            })
            : null;
        PssrQualityNotice.Text = notice;
        PssrQualityNotice.IsVisible = notice is not null;
    }

    /// <summary>What a launch asks for with this saved choice: the file keeps the launcher's name, the backend reads the variable's.</summary>
    internal static SuperResolutionUpscaler RequestedUpscaler(string? saved, bool macOS) =>
        SuperResolutionSettings.Parse(PssrUpscalerChoices.VariableValue(saved, macOS));

    /// <summary>
    /// The text under the quality row: why the saved quality has no effect, or null when nothing stands in its way.
    /// Basic without having been asked for means MetalFX is switched off (macOS).
    /// </summary>
    internal static string? PssrQualityNoticeKey(
        bool pro, string? quality, SuperResolutionUpscaler requested, SuperResolutionBackend backend, bool filesFound) =>
        pro ? "Options.Pssr.Quality.ProNotice"
        : PssrQualityChoices.VariableValue(quality) is null ? null
        : backend == SuperResolutionBackend.Basic
            ? requested == SuperResolutionUpscaler.Basic ? "Options.Pssr.Quality.NeedsUpscaler" : "Options.Pssr.Quality.MetalFxOff"
        : !filesFound ? "Options.Pssr.Quality.FilesMissing"
        : SuperResolutionSettings.HasNoEffect(SuperResolutionSettings.ParseQuality(PssrQualityChoices.VariableValue(quality)), backend)
            ? "Options.Pssr.Quality.SpatialFull"
        : null;

    private string UpscalerExecutableDirectory() =>
        _emulatorExePath is { } executable && Path.GetDirectoryName(executable) is { Length: > 0 } directory
            ? directory
            : AppContext.BaseDirectory;

    private string DlssDirectory() => DlssRuntimeFiles.DirectoryFor(UpscalerExecutableDirectory());

    private string FsrDirectory() => FsrRuntimeFiles.DirectoryFor(UpscalerExecutableDirectory());

    private string XessDirectory() => XessRuntimeFiles.DirectoryFor(UpscalerExecutableDirectory());

    private void UpdateUpscalerInstallButtons()
    {
        DlssInstallButton.IsEnabled = !_isRunning && DlssRuntimeFiles.Missing(DlssDirectory()).Count != 0;
        FsrInstallButton.IsEnabled = !_isRunning && FsrRuntimeFiles.Missing(FsrDirectory()).Count != 0;
        XessInstallButton.IsEnabled = !_isRunning && XessRuntimeFiles.Missing(XessDirectory()).Count != 0;
    }

    private async Task InstallUpscalerAsync(SuperResolutionBackend backend)
    {
        if (_isRunning || !UpscalerInstaller.IsSupported || Sheets.Top is InstallProgressDialog)
        {
            return;
        }

        var (sdk, destination) = backend switch
        {
            SuperResolutionBackend.Dlss => ($"Streamline SDK {DlssRuntimeFiles.StreamlineVersion}", DlssDirectory()),
            SuperResolutionBackend.Fsr => ($"AMD FSR SDK {FsrRuntimeFiles.SdkVersion}", FsrDirectory()),
            SuperResolutionBackend.Xess => ($"Intel XeSS SDK {XessRuntimeFiles.SdkVersion}", XessDirectory()),
            _ => throw new ArgumentOutOfRangeException(nameof(backend)),
        };
        var dialog = new InstallProgressDialog(sdk, destination,
            (progress, token) => UpscalerInstaller.InstallAsync(backend, destination, progress, token));
        if (await Sheets.ShowAsync(dialog) is not true)
        {
            return;
        }

        switch (backend)
        {
            case SuperResolutionBackend.Dlss:
                _dlssFilesCheckedAt = DateTime.Now;
                UpdateDlssFilesStatus();
                break;
            case SuperResolutionBackend.Fsr:
                _fsrFilesCheckedAt = DateTime.Now;
                UpdateFsrFilesStatus();
                break;
            case SuperResolutionBackend.Xess:
                _xessFilesCheckedAt = DateTime.Now;
                UpdateXessFilesStatus();
                break;
        }
    }

    private void UpdateDlssFilesStatus()
    {
        var directory = DlssDirectory();
        var missing = DlssRuntimeFiles.Missing(directory);
        var localization = Localization.Instance;
        var found = missing.Count == 0;
        DlssInstallButton.IsEnabled = !_isRunning && !found;
        var brush = found ? SuccessLineBrush : ErrorLineBrush;
        DlssFilesStatusIcon.Text = found ? "check_circle" : "error";
        DlssFilesStatusIcon.Foreground = brush;
        DlssFilesStatusTitle.Foreground = brush;
        DlssFilesStatusTitle.Text = localization.Get(found ? "Options.Pssr.DlssFiles.FoundTitle" : "Options.Pssr.DlssFiles.MissingTitle");
        DlssFilesStatusDetails.Text = found
            ? localization.Format("Options.Pssr.DlssFiles.Found", string.Join(", ", DlssRuntimeFiles.Required.Select(file => file.Name)))
            : localization.Format("Options.Pssr.DlssFiles.Missing", directory) + Environment.NewLine +
              string.Join(Environment.NewLine, missing.Select(file => localization.Format("Options.Pssr.DlssFiles.MissingItem", file.Name, file.Source)));
        UpdatePssrAutoChoice();
        UpdatePssrQualityNotice();
        DlssFilesCheckedText.IsVisible = _dlssFilesCheckedAt is not null;
        if (_dlssFilesCheckedAt is { } checkedAt)
        {
            DlssFilesCheckedText.Text = localization.Format("Options.Pssr.DlssFiles.Checked", checkedAt.ToString("T", System.Globalization.CultureInfo.CurrentCulture));
        }
    }

    private void UpdateFsrFilesStatus()
    {
        var directory = FsrDirectory();
        var missing = FsrRuntimeFiles.Missing(directory);
        var localization = Localization.Instance;
        var found = missing.Count == 0;
        FsrInstallButton.IsEnabled = !_isRunning && !found;
        var brush = found ? SuccessLineBrush : ErrorLineBrush;
        FsrFilesStatusIcon.Text = found ? "check_circle" : "error";
        FsrFilesStatusIcon.Foreground = brush;
        FsrFilesStatusTitle.Foreground = brush;
        FsrFilesStatusTitle.Text = localization.Get(found ? "Options.Pssr.FsrFiles.FoundTitle" : "Options.Pssr.FsrFiles.MissingTitle");
        FsrFilesStatusDetails.Text = directory + Environment.NewLine +
            string.Join(Environment.NewLine, found ? FsrRuntimeFiles.Required : missing);
        UpdatePssrQualityNotice();
        FsrFilesCheckedText.IsVisible = _fsrFilesCheckedAt is not null;
        if (_fsrFilesCheckedAt is { } checkedAt)
        {
            FsrFilesCheckedText.Text = localization.Format("Options.Pssr.DlssFiles.Checked", checkedAt.ToString("T", System.Globalization.CultureInfo.CurrentCulture));
        }
    }

    private void UpdateXessFilesStatus()
    {
        var directory = XessDirectory();
        var missing = XessRuntimeFiles.Missing(directory);
        var localization = Localization.Instance;
        var found = missing.Count == 0;
        XessInstallButton.IsEnabled = !_isRunning && !found;
        var brush = found ? SuccessLineBrush : ErrorLineBrush;
        XessFilesStatusIcon.Text = found ? "check_circle" : "error";
        XessFilesStatusIcon.Foreground = brush;
        XessFilesStatusTitle.Foreground = brush;
        XessFilesStatusTitle.Text = localization.Get(found ? "Options.Pssr.XessFiles.FoundTitle" : "Options.Pssr.XessFiles.MissingTitle");
        XessFilesStatusDetails.Text = Path.Combine(directory, XessRuntimeFiles.Library);
        UpdatePssrQualityNotice();
        XessFilesCheckedText.IsVisible = _xessFilesCheckedAt is not null;
        if (_xessFilesCheckedAt is { } checkedAt)
        {
            XessFilesCheckedText.Text = localization.Format("Options.Pssr.DlssFiles.Checked", checkedAt.ToString("T", System.Globalization.CultureInfo.CurrentCulture));
        }
    }

    private void OpenWebPage(string url)
    {
        try
        {
            if (OperatingSystem.IsMacOS())
            {
                _ = MacShellOpen.Open(url);
                return;
            }

            Process.Start(new ProcessStartInfo
            {
                FileName = url,
                UseShellExecute = true,
            });
        }
        catch (Exception exception)
        {
            AppendConsoleLine(Localization.Instance.Format("Status.CouldNotOpenFolder", exception.Message), WarningLineBrush);
        }
    }
}
