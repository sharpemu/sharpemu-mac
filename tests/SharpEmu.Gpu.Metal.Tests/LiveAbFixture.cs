// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;

namespace SharpEmu.Gpu.Metal.Tests;

internal static class LiveAbFixture
{
    // Arms the live A/B frame hooks and every delay site (SharpEmu.HLE.Diagnostics.LiveAb.TestingSwitch) before any
    // emulator type reads its static switches: the scene tests drive a controller and the delay probe through the real
    // worker. With no controller installed and every delay at 0 the hooks do nothing.
    [ModuleInitializer]
    internal static void Initialize() => AppContext.SetSwitch(SharpEmu.HLE.Diagnostics.LiveAb.TestingSwitch, true);
}
