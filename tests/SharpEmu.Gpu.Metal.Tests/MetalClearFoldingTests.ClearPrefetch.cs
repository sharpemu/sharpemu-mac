// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A fill or clear dispatch the recorder consumed through the host (TryClearImageFromBuffer, TryAbsorbDccFill,
/// TryFillDccMetadata) logs the bytes it clears in the GPU write log, so a resolution ahead of it is refused at its take
/// only when it read some of them (IConcurrentResolveHost.ImageClearWritesLogged, SHARPEMU_PREFETCH_EXACT_CLEARS).
/// </summary>
public sealed unsafe partial class MetalClearFoldingTests
{
    [Fact]
    public void AClearTakenByTheHostLogsTheBytesItClearsAndNoOthers()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        Assert.True(((IConcurrentResolveHost)host).ImageClearWritesLogged);
        using (host.BeginPreparation())
        {
            var target = rig.Target(TargetAddress);
            _ = ((IRenderHost)host).AcquireColorAttachment(in target);
        }

        var writes = (MetalGpuWriteRanges)GpuWritesOfHost.GetValue(host)!;
        var version = writes.WriteLogVersion;
        Assert.True(host.TryClearImageFromBuffer(TargetAddress, ImageBytes, 0));
        Assert.Equal(version + 1, writes.WriteLogVersion);
        Assert.True(writes.LoggedWriteSince(version, TargetAddress + 4, sizeof(uint)));
        Assert.True(writes.LoggedWriteSince(version, TargetAddress + ImageBytes - 4, sizeof(uint)));
        Assert.False(writes.LoggedWriteSince(version, TargetAddress + ImageBytes, sizeof(uint)));
        Assert.False(writes.LoggedWriteSince(version, TargetAddress - 4, sizeof(uint)));

        // One not taken (no image over exactly that range) logs nothing.
        version = writes.WriteLogVersion;
        Assert.False(host.TryClearImageFromBuffer(TargetAddress, ImageBytes / 2, 0));
        Assert.Equal(version, writes.WriteLogVersion);
    }

    // The DCC stand-ins log the metadata bytes they take the clear of, as TryClearImageFromBuffer does its image's; with
    // LogHostClears off (SHARPEMU_PREFETCH_EXACT_CLEARS=0) none of the three logs and the prefetch refuses as before.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheDccClearStandInsLogTheMetadataTheyTakeOnlyWhileClearsAreLogged(bool logged)
    {
        if (!RequireDevice()) return;
        const ulong metadata = GuestBase + 0x20000;
        const ulong metadataBytes = 0x1000;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        host.LogHostClears = logged;
        Assert.Equal(logged, ((IConcurrentResolveHost)host).ImageClearWritesLogged);
        var request = Rig.Request(TargetAddress, ImageRole.ColorTarget);
        request.Description.Metadata.Kind = MetadataKind.Dcc;
        request.Description.Metadata.Range = new GuestSpan(metadata, metadataBytes);
        request.Description.Metadata.DccAlphaMsb = true;
        using (host.BeginPreparation())
        {
            _ = host.ImageCache.FindImage(ref request);
        }

        var writes = (MetalGpuWriteRanges)GpuWritesOfHost.GetValue(host)!;
        var version = writes.WriteLogVersion;
        Assert.True(host.TryFillDccMetadata(metadata, metadataBytes, 0));
        Assert.Equal(logged ? version + 1 : version, writes.WriteLogVersion);
        Assert.Equal(logged, writes.LoggedWriteSince(version, metadata + metadataBytes - 4, sizeof(uint)));
        Assert.False(writes.LoggedWriteSince(version, metadata + metadataBytes, sizeof(uint)));

        // Metadata a lookup adopted is not a classified surface's (that takes a tiled render target): the absorb is not
        // taken, runs as written, and logs nothing.
        version = writes.WriteLogVersion;
        Assert.False(host.TryAbsorbDccFill(metadata, metadataBytes, 0));
        Assert.Equal(version, writes.WriteLogVersion);

        using (host.BeginPreparation())
        {
            var target = rig.Target(TargetAddress);
            _ = ((IRenderHost)host).AcquireColorAttachment(in target);
        }

        version = writes.WriteLogVersion;
        Assert.True(host.TryClearImageFromBuffer(TargetAddress, ImageBytes, 0));
        Assert.Equal(logged ? version + 1 : version, writes.WriteLogVersion);
    }

    [Fact]
    public void AResolutionStandsAcrossAHostClearOfBytesItDidNotReadAndNotAcrossOneOfBytesItRead()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        WriteKernelSource(rig);
        var concurrent = (IConcurrentResolveHost)host;
        var outside = ResolveWordConcurrently(host, KernelSource + 4);
        var inside = ResolveWordConcurrently(host, KernelSource + 0x2000);

        // The stand-in's log of a clear over the second page alone (what TryClearImageFromBuffer and the DCC fills log).
        ((MetalGpuWriteRanges)GpuWritesOfHost.GetValue(host)!).LogHostWrite(KernelSource + 0x2000, 0x1000);
        Assert.True(concurrent.IsStillCurrentAcrossDispatches(outside));
        Assert.False(concurrent.IsStillCurrentAcrossDispatches(inside));
        concurrent.ReleaseAssumptions(outside);
        concurrent.ReleaseAssumptions(inside);
    }
}
