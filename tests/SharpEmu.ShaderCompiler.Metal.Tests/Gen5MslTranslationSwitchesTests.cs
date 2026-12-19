// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Metal;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The Metal translation cache stamp names every SHARPEMU_ switch the MSL translator reads (upstream's
/// TranslationDiskCache keys only the SPIR-V translator's list): a switch read without being listed fails here.
/// </summary>
public sealed partial class Gen5MslTranslationSwitchesTests
{
    [GeneratedRegex("\"(SHARPEMU_[A-Z0-9_]+)\"")]
    private static partial Regex SwitchLiteral();

    private static string FindCheckoutRoot()
    {
        for (var directory = new DirectoryInfo(AppContext.BaseDirectory); directory is not null; directory = directory.Parent)
        {
            if (File.Exists(Path.Combine(directory.FullName, "SharpEmu.slnx")))
            {
                return directory.FullName;
            }
        }

        throw new DirectoryNotFoundException("The checkout root (SharpEmu.slnx) is not above the test binaries.");
    }

    [Fact]
    public void EverySwitchTheMslTranslatorReadsIsStampedOrADiagnostic()
    {
        var source = Path.Combine(FindCheckoutRoot(), "src", "SharpEmu.ShaderCompiler.Metal");
        var read = Directory.EnumerateFiles(source, "*.cs", SearchOption.AllDirectories)
            .Where(path => !path.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
            .Where(path => Path.GetFileName(path) != "Gen5MslTranslationSwitches.cs")
            .SelectMany(path => SwitchLiteral().Matches(File.ReadAllText(path)).Select(match => match.Groups[1].Value))
            .ToHashSet(StringComparer.Ordinal);
        Assert.NotEmpty(read);
        var known = Gen5MslTranslationSwitches.Translation.Concat(Gen5MslTranslationSwitches.Diagnostics).ToHashSet(StringComparer.Ordinal);
        Assert.Empty(read.Except(known).Order(StringComparer.Ordinal));
        // A listed switch nobody reads any more is dead weight in every key.
        Assert.Empty(known.Except(read).Order(StringComparer.Ordinal));
        Assert.Empty(Gen5MslTranslationSwitches.Translation.Intersect(Gen5MslTranslationSwitches.Diagnostics));
    }

    [Fact]
    public void TheStampChangesWithATranslationSwitchAndNotWithADiagnostic()
    {
        var unset = Gen5MslTranslationSwitches.Stamp(_ => null);
        Assert.Equal("msl_switches", unset);
        var fastRcp = Gen5MslTranslationSwitches.Stamp(name => name == "SHARPEMU_MSL_FASTRCP" ? "0" : null);
        var empty = Gen5MslTranslationSwitches.Stamp(name => name == "SHARPEMU_MSL_FASTRCP" ? "" : null);
        Assert.NotEqual(unset, fastRcp);
        Assert.NotEqual(unset, empty);
        Assert.NotEqual(fastRcp, empty);
        Assert.Equal(unset, Gen5MslTranslationSwitches.Stamp(name => name == "SHARPEMU_SHADER_MSL_DUMP_HASH" ? "0x1" : null));
        // The dump labels the structured blocks in the MSL it dumps, so a dump run must not take translations stored
        // without it (their released sources would re-translate to different text and kill the GPU worker).
        Assert.NotEqual(unset, Gen5MslTranslationSwitches.Stamp(name => name == "SHARPEMU_SHADER_MSL_DUMP_DIR" ? "/tmp/x" : null));
    }
}
