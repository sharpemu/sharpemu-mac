// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;

namespace SharpEmu.Host.MacOS;

/// <remarks>Only emitted x86-64 code calls these functions, and the CPU here cannot run any.</remarks>
internal sealed class MacHostSymbolResolver : IHostSymbolResolver
{
    public nint GetAddress(HostRuntimeFunction function) => 0;
}
