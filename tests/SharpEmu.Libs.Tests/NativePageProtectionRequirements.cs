// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;
using Xunit;

namespace SharpEmu.Libs.Tests;

public sealed class NativePageProtectionFactAttribute : FactAttribute
{
    public NativePageProtectionFactAttribute()
    {
        if (Environment.SystemPageSize != (int)HostPage.Bytes)
            Skip = "This test requires the page size the emulator is built for.";
    }
}

public sealed class NativePageProtectionTheoryAttribute : TheoryAttribute
{
    public NativePageProtectionTheoryAttribute()
    {
        if (Environment.SystemPageSize != (int)HostPage.Bytes)
            Skip = "This test requires the page size the emulator is built for.";
    }
}
