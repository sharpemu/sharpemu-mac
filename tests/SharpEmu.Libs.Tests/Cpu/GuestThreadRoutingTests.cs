// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Cpu.Native.Platform;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

// Astro Bot's TBB workers ("tbb_thead") were sent to the native-worker path on every host. A host
// without native guest workers refused each one after ~2 s and left it blocked forever.
public sealed class GuestThreadRoutingTests
{
    [Theory]
    [InlineData(DirectExecutionCapabilities.None)]
    [InlineData(DirectExecutionCapabilities.EmittedTlsFastPath)]
    [InlineData(DirectExecutionCapabilities.EmittedTlsFastPath | DirectExecutionCapabilities.SwappableThreadStackBounds)]
    public void TbbWorkersRunInlineWithoutNativeGuestWorkers(DirectExecutionCapabilities capabilities)
    {
        Assert.False(DirectExecutionBackend.RoutesGuestThreadToNativeWorker(
            DirectExecutionBackend.TbbWorkerThreadName, capabilities));
        Assert.False(DirectExecutionBackend.RoutesGuestThreadToNativeWorker("main", capabilities));
    }

    [Fact]
    public void OnlyTbbWorkersUseNativeWorkersWhereThePlatformHasThem()
    {
        var capabilities = DirectExecutionCapabilities.NativeGuestWorkers | DirectExecutionCapabilities.EmittedTlsFastPath;
        Assert.True(DirectExecutionBackend.RoutesGuestThreadToNativeWorker("tbb_thead", capabilities));
        Assert.False(DirectExecutionBackend.RoutesGuestThreadToNativeWorker("tbb_thead_x", capabilities));
        Assert.False(DirectExecutionBackend.RoutesGuestThreadToNativeWorker("audio_output_thread", capabilities));
    }

    [Fact]
    public void RegisteredPlatformRoutesTbbWorkersOnlyWhenItHasNativeGuestWorkers()
    {
        var capabilities = DirectExecutionPlatform.Current.Capabilities;
        var hasWorkers = (capabilities & DirectExecutionCapabilities.NativeGuestWorkers) != 0;
        Assert.Equal(hasWorkers, DirectExecutionBackend.RoutesGuestThreadToNativeWorker("tbb_thead", capabilities));
        if (OperatingSystem.IsMacOS())
        {
            Assert.False(hasWorkers);
        }
    }
}
