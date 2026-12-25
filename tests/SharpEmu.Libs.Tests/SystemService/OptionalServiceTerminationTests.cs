// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Libs.Tests.SystemService;

// Text to speech keeps one session for the process, so its own tests must not run at the same time.
[Collection("TextToSpeech2State")]
public sealed class OptionalServiceTerminationTests
{
    [Theory]
    [InlineData("UOjiprYwVNw", "SoWHuVW0gpU")]
    [InlineData("kvYEw2lBndk", "9yK6Fk8mKOQ")]
    [InlineData("isruqthpYcw", "UaLjloJinow")]
    [InlineData("0GnN4QCgIfs", "+KDWny9Y-6k")]
    [InlineData("dPj4ZtRcIWk", "1xSZodB2geA")]
    [InlineData("zoxb0wEChEM", "5XLSih32qHA")]
    public void InitializedServiceCanTerminate(string initialize, string terminate)
    {
        const ulong parameterAddress = 0x10000;
        var manager = new ModuleManager();
        manager.RegisterExports(SharpEmu.Generated.SysAbiExportRegistry.CreateExports(Generation.Gen5));
        var ctx = new CpuContext(new FakeCpuMemory(parameterAddress, 4096), Generation.Gen5);
        ctx[CpuRegister.Rdi] = parameterAddress;
        Assert.True(manager.TryDispatch(initialize, ctx, out var initResult));
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, initResult);
        Assert.True(manager.TryDispatch(terminate, ctx, out var termResult));
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, termResult);
    }
}
