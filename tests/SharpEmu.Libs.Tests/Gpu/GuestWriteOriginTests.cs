// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GpuMemory;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu;

// The writer a stalled writeback fence names: a scope per thread, nested scopes restore the outer one,
// and the GPU process acting for a guest thread names that thread, not its own.
public sealed class GuestWriteOriginTests
{
    [Fact]
    public void NestedScopesRestoreTheOuterWriter()
    {
        Assert.Equal(GuestWriteKind.Other, GuestWriteOrigin.Current);
        using (GuestWriteOrigin.Enter(GuestWriteKind.AmprRead))
        {
            Assert.Equal(GuestWriteKind.AmprRead, GuestWriteOrigin.Current);
            using (GuestWriteOrigin.Enter(GuestWriteKind.Memcpy, remoteThreadId: 7))
            {
                Assert.Equal(GuestWriteKind.Memcpy, GuestWriteOrigin.Current);
                Assert.Equal(7, GuestWriteOrigin.RemoteThreadId);
                Assert.Equal("thread=guest:7", GuestWriteOrigin.DescribeThread());
            }

            Assert.Equal(GuestWriteKind.AmprRead, GuestWriteOrigin.Current);
            Assert.Equal(0, GuestWriteOrigin.RemoteThreadId);
        }

        Assert.Equal(GuestWriteKind.Other, GuestWriteOrigin.Current);
    }

    [Fact]
    public void TheScopeBelongsToItsThread()
    {
        using var scope = GuestWriteOrigin.Enter(GuestWriteKind.FileRead);
        // A thread of its own: waiting on a pool task may run the task on the waiting thread.
        GuestWriteKind? other = null;
        var thread = new Thread(() => other = GuestWriteOrigin.Current);
        thread.Start();
        thread.Join();
        Assert.Equal(GuestWriteKind.Other, other);
        Assert.Equal(GuestWriteKind.FileRead, GuestWriteOrigin.Current);
    }

    [Fact]
    public void ALocalWriterIsNamedByItsManagedThread()
    {
        Assert.StartsWith($"thread={Environment.CurrentManagedThreadId}", GuestWriteOrigin.DescribeThread());
    }

    [Theory]
    [InlineData(GuestWriteKind.Other, "other")]
    [InlineData(GuestWriteKind.AmprRead, "ampr-read")]
    [InlineData(GuestWriteKind.FileRead, "file-read")]
    [InlineData(GuestWriteKind.Memcpy, "memcpy")]
    [InlineData(GuestWriteKind.GuestStore, "guest-store")]
    [InlineData((GuestWriteKind)99, "other")]
    public void EveryKindHasAName(GuestWriteKind kind, string name) => Assert.Equal(name, GuestWriteOrigin.Name(kind));
}
