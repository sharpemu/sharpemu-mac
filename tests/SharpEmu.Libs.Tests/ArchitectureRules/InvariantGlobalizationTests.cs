// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using Xunit;

namespace SharpEmu.Libs.Tests.ArchitectureRules;

/// <summary>
/// The macOS app (SharpEmu.CLI for osx-*) and the GPU host run in globalization-invariant mode:
/// no culture but the invariant one exists there, and asking for one by name throws
/// <see cref="System.Globalization.CultureNotFoundException"/>. These tests run with full
/// globalization, so such a call passes here and fails only in the app. The on-screen keyboard's
/// layout asked for "tr-TR" in a static initializer and so could not be used in the app at all.
/// This fixture therefore scans the sources the macOS app contains for the calls that name a
/// culture; one that handles the exception is listed with the reason.
/// </summary>
public sealed class InvariantGlobalizationTests
{
    private static readonly string[] ScannedDirectories =
    [
        "src/SharpEmu.Libs",
        "src/SharpEmu.HLE",
        "src/SharpEmu.Core",
        "src/SharpEmu.CLI",
        "src/SharpEmu.GUI",
        "src/SharpEmu.GpuRemote",
        "src/SharpEmu.GpuSplit",
        "src/SharpEmu.GpuHost",
        "src/SharpEmu.ShaderCompiler",
        "src/SharpEmu.ShaderCompiler.Metal",
        "src/graphics/SharpEmu.Gpu.Metal",
        "src/platforms/macos",
    ];

    // Each call that names a culture, with why it is safe in invariant mode.
    private static readonly Dictionary<string, string> AllowedFiles = new(StringComparer.Ordinal)
    {
        ["src/SharpEmu.Libs/Overlay/OverlayText.cs"] = "CultureFor catches CultureNotFoundException and uses the current culture.",
    };

    private static readonly Regex NamedCultureCall = new(
        @"\b(CultureInfo\s*\.\s*(GetCultureInfo|CreateSpecificCulture|GetCultureInfoByIetfLanguageTag)\s*\(|new\s+CultureInfo\s*\(|new\s+RegionInfo\s*\(|CompareInfo\s*\.\s*GetCompareInfo\s*\()",
        RegexOptions.CultureInvariant);

    [Fact]
    public void TheMacOsAppSourcesDoNotAskForACultureByName()
    {
        var root = FindRoot();
        var offenders = new List<string>();
        var allowedSeen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var directory in ScannedDirectories)
        {
            var path = Path.Combine(root, directory.Replace('/', Path.DirectorySeparatorChar));
            Assert.True(Directory.Exists(path), $"Scanned directory is missing: {directory}");
            foreach (var file in Directory.EnumerateFiles(path, "*.cs", SearchOption.AllDirectories))
            {
                var relative = Path.GetRelativePath(root, file).Replace(Path.DirectorySeparatorChar, '/');
                if (relative.Contains("/obj/", StringComparison.Ordinal) || relative.Contains("/bin/", StringComparison.Ordinal))
                {
                    continue;
                }

                var lines = File.ReadAllLines(file);
                for (var index = 0; index < lines.Length; index++)
                {
                    var line = lines[index];
                    var code = line.TrimStart();
                    if (code.StartsWith("//", StringComparison.Ordinal) || !NamedCultureCall.IsMatch(line))
                    {
                        continue;
                    }

                    if (AllowedFiles.ContainsKey(relative))
                    {
                        allowedSeen.Add(relative);
                        continue;
                    }

                    offenders.Add($"{relative}:{index + 1}: {code}");
                }
            }
        }

        Assert.True(offenders.Count == 0,
            "These calls name a culture, which throws in the macOS app's globalization-invariant mode:\n" +
            string.Join("\n", offenders));
        // An entry with no call left is removed, so the list stays the set of real exceptions.
        Assert.Equal(AllowedFiles.Keys.Order(StringComparer.Ordinal), allowedSeen.Order(StringComparer.Ordinal));
    }

    private static string FindRoot([CallerFilePath] string source = "")
    {
        var directory = new DirectoryInfo(Path.GetDirectoryName(source)!);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "SharpEmu.slnx")))
        {
            directory = directory.Parent;
        }

        return directory?.FullName ?? throw new InvalidOperationException("Repository root not found.");
    }
}
