// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;

namespace SharpEmu.Tests.Shared;

/// <summary>
/// Linked into every test assembly that runs as an x86-64 process under Rosetta (CI's x64 step, local x64 runs):
/// installs <see cref="SharpEmu.GpuRemote.RosettaSafeFlush"/> before any test code of the assembly runs, in the
/// test host and in every isolated worker that loads the assembly. Without it a GC in the test host can stall in
/// Rosetta's thread_get_state for good and freeze the run. A no-op unless the process is translated (or with
/// SHARPEMU_ROSETTA_SAFE_FLUSH=0); silent, so no test output changes.
/// </summary>
internal static class RosettaSafeFlushInitializer
{
#pragma warning disable CA2255 // A module initializer is the point: before any test in this assembly runs.
    [ModuleInitializer]
#pragma warning restore CA2255
    internal static void Install()
    {
        if (OperatingSystem.IsMacOS())
        {
            _ = SharpEmu.GpuRemote.RosettaSafeFlush.Install();
        }
    }
}
