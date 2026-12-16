// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using Xunit;

namespace SharpEmu.GpuSplit.Tests;

// The ad-hoc signature of a named GPU host copy, started through HostChildProcess (no fork in the x86-64 emulator).
public sealed class NamedGpuHostSigningTests
{
    private static bool AdHocSign(string path) =>
        (bool)typeof(NamedGpuHost).GetMethod("AdHocSign", BindingFlags.NonPublic | BindingFlags.Static)!
            .Invoke(null, [path])!;

    [MacOSFact]
    public void ACopiedExecutableIsSignedAndARefusalIsReported()
    {
        var directory = Directory.CreateTempSubdirectory("sharpemu-sign-");
        try
        {
            var copy = Path.Combine(directory.FullName, "true-copy");
            File.Copy("/usr/bin/true", copy);
            Assert.True(AdHocSign(copy), "codesign refused a copy of /usr/bin/true");

            var notAnExecutable = Path.Combine(directory.FullName, "not-macho");
            File.WriteAllText(notAnExecutable, "plain text");
            Assert.False(AdHocSign(notAnExecutable), "codesign's failure exit was not reported");
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }
}
