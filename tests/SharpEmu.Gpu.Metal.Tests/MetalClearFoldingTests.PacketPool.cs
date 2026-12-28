// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using SharpEmu.Tests.Shared;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

public sealed unsafe partial class MetalClearFoldingTests
{
    private static ShaderProgramInfo PacketProgram()
    {
        var info = new ShaderResourceInfo();
        return new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute, Resources = new SpecializedResourceInfo { Info = info }, UserDataBase = 0,
            Bindings = new BindingLayout { UserDataRegisters = [], ShaderBaseDword = BindingLayout.NoShaderBase, MemoryOffsetDword = 8 },
        };
    }

    // The resolving thread runs a few thousand stages ahead, then the worker takes and returns them all: with room for them in
    // the pool the next run allocates none; with the pool of 512 all but those again.
    [Theory]
    [InlineData(1, 0)]
    [InlineData(0, 2488)]
    public void ARunOfPacketsComesBackFromThePool(int deep, int allocatedAgain)
    {
        if (!RequireDevice()) return;
        var previous = LiveSwitches.DeepPacketPool.Value;
        LiveSwitches.DeepPacketPool.SetNow(deep);
        try
        {
            using var rig = new Rig(Device.Value);
            var host = rig.Host;
            var program = PacketProgram();
            long RunAhead()
            {
                var before = host.PacketsAllocated;
                var stages = Enumerable.Range(0, 3000).Select(_ => new ShaderStageResources { Program = program, Resources = new ResourceSnapshot() }).ToArray();
                foreach (var stage in stages)
                {
                    ((IConcurrentResolveHost)host).PrepareBindingsAhead(in stage, dispatch: true);
                }

                var packets = stages.Select(stage => Assert.IsType<MetalBindingPacket>(stage.Resources.BindingPacket)).ToArray();
                Assert.Equal(packets.Length, packets.Distinct().Count());
                foreach (var packet in packets)
                {
                    host.RecyclePacket(packet);
                    // Unlinked from its snapshot, and holding neither it nor the program while it waits in the pool.
                    Assert.Null(packet.Snapshot);
                    Assert.Null(packet.Program);
                    Assert.Null(packet.Layout);
                }

                Assert.All(stages, stage => Assert.Null(stage.Resources.BindingPacket));
                return host.PacketsAllocated - before;
            }

            Assert.Equal(3000, RunAhead());
            // The worker hands packets back 32 at a time: the last batch may still be in its hands.
            Assert.InRange(RunAhead(), allocatedAgain, allocatedAgain + 32);
            Assert.InRange(RunAhead(), allocatedAgain, allocatedAgain + 32);
        }
        finally
        {
            LiveSwitches.DeepPacketPool.SetNow(previous);
        }
    }

    // A stage decoded ahead whose draw or dispatch never bound it: the packet goes back once and the next stages take it.
    [Fact]
    public void ThePacketOfAStageNobodyBoundGoesBackToThePool()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = (IConcurrentResolveHost)rig.Host;
        var program = PacketProgram();
        // Enough for the worker's batch of returns.
        const int stages = 64;
        long Round()
        {
            var before = rig.Host.PacketsAllocated;
            for (var index = 0; index < stages; index++)
            {
                var stage = new ShaderStageResources { Program = program, Resources = new ResourceSnapshot() };
                host.PrepareBindingsAhead(in stage, dispatch: true);
                Assert.IsType<MetalBindingPacket>(stage.Resources.BindingPacket);
                host.ReleaseBindingsAhead(in stage);
                Assert.Null(stage.Resources.BindingPacket);
                host.ReleaseBindingsAhead(in stage);
            }

            return rig.Host.PacketsAllocated - before;
        }

        Assert.InRange(Round(), 1, 33);
        Assert.Equal(0, Round());
    }

    // Asked for every indirect draw and dispatch on the worker: it must not make the closure only the command thread needs.
    [Fact]
    public void AskingForAPendingWriteAllocatesNothing()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        Assert.False(host.HasPendingGpuWrite(MemoBuffer, 16));
        Assert.Equal(0, AllocationMeasurement.LeastOnCurrentThread(() =>
        {
            for (var index = 0; index < 100; index++) host.HasPendingGpuWrite(MemoBuffer, 16);
        }));
    }
}
