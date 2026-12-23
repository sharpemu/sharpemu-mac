// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Remoteplay;
using Xunit;

namespace SharpEmu.Libs.Tests.Remoteplay;

public sealed class RemoteplayExportsTests
{
    private const ulong MemoryBase = 0x1_0000_0000;
    private const ulong StatusAddress = MemoryBase + 0x100;

    private static CpuContext CreateContext(out FakeCpuMemory memory)
    {
        memory = new FakeCpuMemory(MemoryBase, 0x1000);
        return new CpuContext(memory, Generation.Gen5);
    }

    [Fact]
    public void Initialize_Succeeds()
    {
        var ctx = CreateContext(out _);

        var result = RemoteplayExports.RemoteplayInitialize(ctx);

        Assert.Equal(0, result);
    }

    [Fact]
    public void GetConnectionStatus_WritesDisconnectedStatus()
    {
        var ctx = CreateContext(out _);
        ctx[CpuRegister.Rdi] = 0x1000_0000;
        ctx[CpuRegister.Rsi] = StatusAddress;
        Assert.True(ctx.TryWriteUInt64(StatusAddress, ulong.MaxValue));
        Assert.True(ctx.TryWriteUInt64(StatusAddress + 8, ulong.MaxValue));

        var result = RemoteplayExports.RemoteplayGetConnectionStatus(ctx);

        Assert.Equal(0, result);
        // The status is one int; the caller's stack goes on right behind it.
        Assert.True(ctx.TryReadUInt64(StatusAddress, out var status));
        Assert.Equal(0xFFFFFFFF_00000000ul, status);
        Assert.True(ctx.TryReadUInt64(StatusAddress + 8, out var behind));
        Assert.Equal(ulong.MaxValue, behind);
    }

    [Fact]
    public void GetConnectionStatus_NullOutPointerStillSucceeds()
    {
        var ctx = CreateContext(out _);
        ctx[CpuRegister.Rdi] = 0x1000_0000;
        ctx[CpuRegister.Rsi] = 0;

        var result = RemoteplayExports.RemoteplayGetConnectionStatus(ctx);

        Assert.Equal(0, result);
    }
}
