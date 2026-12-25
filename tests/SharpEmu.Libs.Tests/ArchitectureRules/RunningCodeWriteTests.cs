// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.Core.Cpu.Native;
using Xunit;

namespace SharpEmu.Libs.Tests.ArchitectureRules;

/// <summary>
/// The native backend writes into code pages other threads are running (patched guest code, stubs, trampolines) through
/// <c>HostMemory.WriteCode</c> only. Opening the page and storing into it instead works nearly always: under Rosetta the
/// page can be closed again between the two by a thread that runs code of it, and a fault in managed code on a guest
/// thread ends the process. This fixture scans the backend's sources for a page being opened. Memory that is new is
/// written before anyone runs it, and only closed afterwards.
/// </summary>
public sealed class RunningCodeWriteTests
{
    private static readonly Regex Opening = new(
        @"\bVirtualProtect\([^;{]*?,\s*(64u|0x40u?|PAGE_EXECUTE_READWRITE)\s*,|\bHostMemory\.Protect\([^;{]*?PAGE_EXECUTE_READWRITE",
        RegexOptions.CultureInvariant);

    // The scan of a module for TLS accesses opens all of it, so that each WriteCode changes no protection.
    private const string Scan = "if (VirtualProtect((void*)cursor, (nuint)(regionEnd - cursor), PAGE_EXECUTE_READWRITE,";

    // The idle wait hooks aim a call that threads are running at a stub. The displacement can cross a cache line, so it
    // takes a locked exchange, which WriteCode does not make. They run on Windows only, where nothing closes the page.
    private const string IdleRedirect = "if (!VirtualProtect((void*)(call + 1), sizeof(int), 64u, &protection))";

    [Fact]
    public void TheNativeBackendOpensNoCodePageToStoreIntoIt()
    {
        var root = FindRoot();
        var openings = new List<string>();
        foreach (var file in Directory.EnumerateFiles(Path.Combine(root, "src", "SharpEmu.Core", "Cpu", "Native"), "*.cs", SearchOption.AllDirectories))
        {
            var text = File.ReadAllText(file);
            foreach (Match opening in Opening.Matches(text))
            {
                var line = text.AsSpan(0, opening.Index).Count('\n') + 1;
                openings.Add($"{Path.GetFileName(file)}:{line}: {text.Split('\n')[line - 1].Trim()}");
            }
        }

        // The two that are allowed also show that the pattern still finds them.
        Assert.Equal(2, openings.Count);
        Assert.Single(openings, opening => opening.Contains(Scan, StringComparison.Ordinal));
        Assert.Single(openings, opening => opening.Contains(IdleRedirect, StringComparison.Ordinal));
    }

    [Fact]
    public void TheIdleWaitHooksThatOpenACodePageStayOffOnMacOS()
    {
        if (!OperatingSystem.IsMacOS()) return;
        Assert.False(IdleWaitHooks.IsSupported, "TryRedirectCall must write through HostMemory.WriteCode before macOS uses it.");
    }

    private static string FindRoot([System.Runtime.CompilerServices.CallerFilePath] string path = "")
    {
        for (var directory = new DirectoryInfo(Path.GetDirectoryName(path)!); directory is not null; directory = directory.Parent)
        {
            if (File.Exists(Path.Combine(directory.FullName, "SharpEmu.slnx"))) return directory.FullName;
        }

        throw new DirectoryNotFoundException("The repository root (SharpEmu.slnx) was not found above " + path);
    }
}
