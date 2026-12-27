// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using Xunit;

namespace SharpEmu.Libs.Tests.ArchitectureRules;

/// <summary>
/// Metal compiles every shader of a process in one service of the system's, and a program that brings the service down fails
/// all compiles under way. The backend's calls go through MetalCompilerService, which tries such a compile again; one made
/// beside it, even of a tiny kernel, can end the game for a fault of another program's.
/// </summary>
public sealed partial class MetalCompileRouteTests
{
    // A library or a pipeline state made by a direct message, except inside the delegate MetalCompilerService.Run is given.
    [GeneratedRegex(@"(?<!=>\s*)MetalNative\.Send\(\s*\w+,\s*(?:MetalNative\.Selector\(""(?:newLibraryWithSource|new(?:Compute|Render)PipelineState)|SelNewLibrary\b|SelNewComputePipeline)")]
    private static partial Regex DirectCompile();

    [Fact]
    public void EveryCompileOfTheBackendGoesThroughTheCompilerService()
    {
        var backend = Path.Combine(RepositoryRoot().FullName, "src", "graphics", "SharpEmu.Gpu.Metal");
        var files = Directory.EnumerateFiles(backend, "*.cs", SearchOption.AllDirectories)
            .Where(static file => !file.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
            .Select(static file => (Name: Path.GetFileName(file), Text: File.ReadAllText(file))).ToArray();
        // The rule still finds what it is about.
        Assert.Contains(files, static file => file.Text.Contains("newLibraryWithSource:options:error:", StringComparison.Ordinal));
        Assert.Matches(DirectCompile(), "x = MetalNative.Send(\n    _device, MetalNative.Selector(\"newLibraryWithSource:options:error:\"), source, options, ref error);");

        Assert.Empty(files.Where(static file => DirectCompile().IsMatch(file.Text)).Select(static file => file.Name));
    }

    private static DirectoryInfo RepositoryRoot()
    {
        for (var directory = new DirectoryInfo(AppContext.BaseDirectory); directory is not null; directory = directory.Parent)
        {
            if (File.Exists(Path.Combine(directory.FullName, "SharpEmu.slnx"))) return directory;
        }

        throw new DirectoryNotFoundException("The repository root (SharpEmu.slnx) was not found above the test binaries.");
    }
}
