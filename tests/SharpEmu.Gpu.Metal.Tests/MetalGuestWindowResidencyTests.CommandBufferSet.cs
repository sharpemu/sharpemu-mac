// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The default residency rule names a submission's guest windows in a residency set attached
/// to its command buffer alone (MetalSubmissionResidency), not on each encoder and not in the
/// queue's set. A window named that way is made resident exactly as an encoder's useResources
/// makes it: the driver wires every page of it (mincore on the backing), and a shader reads the
/// guest's bytes through a pointer into it. Without the attachment nothing names it and only
/// the page the CPU wrote is resident - which is what makes the wiring the proof.
/// </summary>
public sealed unsafe partial class MetalGuestWindowResidencyTests
{
    private const ulong WindowGranule = 1024 * Mib;
    private const ulong ReadAddress = GuestBase + (300 * Mib) + 0x40;

    private const string ReadKernelSource = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void read_through(device const ulong* addresses [[buffer(0)]], device uint* results [[buffer(1)]],
                                 uint tid [[thread_position_in_grid]])
        {
            device const uint* word = (device const uint*)addresses[tid];
            results[tid] = *word;
        }
        """;

    // A shader reads through a pointer into a 1 GiB window that only the command buffer's set names: the
    // value is the guest's and the whole window was made resident.
    [Fact]
    public void AWindowNamedOnlyInTheCommandBufferSetIsMadeResidentAndReadThroughAPointer()
    {
        if (!RequireDevice())
        {
            return;
        }

        var (value, resident) = ReadThroughCommandBufferSet(attach: true);
        output.WriteLine($"command-buffer set: read 0x{value:X8}, resident {resident / Mib} MiB of a {WindowGranule / Mib} MiB window");
        Assert.Equal(0x5EED1234u, value);
        Assert.True(resident >= WindowGranule * 3 / 4, $"resident only 0x{resident:X} with the window in the command buffer's set");
    }

    // The control: the same submission with the set not attached leaves the window unnamed, and only the page
    // the CPU wrote is resident. (The read is undefined then, so only residency is checked.)
    [Fact]
    public void WithoutTheAttachmentTheWindowIsNotMadeResident()
    {
        if (!RequireDevice())
        {
            return;
        }

        var (_, resident) = ReadThroughCommandBufferSet(attach: false);
        output.WriteLine($"no set attached: resident {resident / Mib} MiB");
        Assert.True(resident < 64 * Mib, $"resident 0x{resident:X} with nothing naming the window");
    }

    private (uint Value, ulong Resident) ReadThroughCommandBufferSet(bool attach, bool kept = false)
    {
        using var backing = new MappedBacking();
        *(uint*)(backing.Base + (nint)(ReadAddress - GuestBase)) = 0x5EED1234u;
        using var memory = new MetalGuestMemory(Device.Value, backing, new NoCpu(), WindowGranule, 1024 * Mib,
            residencyMode: MetalGuestMemory.ResidencyMode.Split, windowSetsPerCommandBuffer: true);
        Assert.True(memory.NamesWindowsPerCommandBuffer);
        using var harness = new MetalTransferHarness(Device.Value);
        var pipeline = ComputePipeline(ReadKernelSource, "read_through");
        try
        {
            memory.BeginSubmission(1, 0);
            // In place, through the window: not staged into a ring (the harness queue has no queue set).
            Assert.True(memory.TryResolveInPlace(ReadAddress, 4, out var range));
            var address = range.GpuAddress;
            var results = harness.Buffer(4);

            harness.Begin();
            var encoder = MetalNative.Send(harness.CommandBuffer, MetalNative.Selector("computeCommandEncoder"));
            MetalNative.SendVoid(encoder, MetalNative.Selector("setComputePipelineState:"), pipeline);
            MetalNative.SendSetBytes(encoder, MetalNative.Selector("setBytes:length:atIndex:"), (nint)(&address), sizeof(ulong), 0);
            MetalNative.SendSetBuffer(encoder, MetalNative.Selector("setBuffer:offset:atIndex:"), results, 0, 1);
            // The backend's naming under the rule: the submission's list into the command buffer's set, nothing on the encoder.
            var resident = memory.ResidentBuffers.ToArray();
            Assert.NotEmpty(resident);
            if (kept)
            {
                Assert.NotNull(memory.SubmissionResidency!.Kept);
                memory.NameDeviceAddressWindowsForCommandBuffer(resident);
            }
            else
            {
                memory.NameForCommandBuffer(resident);
            }

            Assert.True(memory.SubmissionResidency!.CurrentContains(resident[0]));
            MetalNative.SendDispatch(encoder, MetalNative.Selector("dispatchThreads:threadsPerThreadgroup:"),
                new MtlSize { Width = 1, Height = 1, Depth = 1 }, new MtlSize { Width = 1, Height = 1, Depth = 1 });
            MetalNative.SendVoid(encoder, MetalNative.Selector("endEncoding"));
            memory.AttachSubmissionResidency(attach ? harness.CommandBuffer : 0);
            harness.Submit();

            var value = BitConverter.ToUInt32(harness.Read(results, 0, 4));
            return (value, backing.ResidentBytes());
        }
        finally
        {
            MetalNative.SendVoid(pipeline, MetalNative.Selector("release"));
        }
    }

    // A set is emptied for reuse only once its command buffer has completed: until then a new submission
    // gets another set, and the in-flight one keeps what it named.
    [Fact]
    public void ACommandBufferSetIsReusedOnlyAfterItsSubmissionCompleted()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new MappedBacking();
        using var memory = new MetalGuestMemory(Device.Value, backing, new NoCpu(), MetalGuestMemory.DefaultGranuleBytes, 1024 * Mib,
            residencyMode: MetalGuestMemory.ResidencyMode.Split, windowSetsPerCommandBuffer: true);
        var sets = memory.SubmissionResidency!;

        memory.BeginSubmission(1, 0);
        var first = sets.Current;
        Assert.True(memory.TryResolveInPlace(GuestBase + 0x1000, 4, out _));
        var named = memory.ResidentBuffers.ToArray();
        memory.NameForCommandBuffer(named);
        memory.AttachSubmissionResidency(0);

        memory.BeginSubmission(2, 0);
        Assert.NotEqual(first, sets.Current);
        Assert.True(MetalNative.SendBool(first, MetalNative.Selector("containsAllocation:"), named[0]));
        memory.AttachSubmissionResidency(0);
        Assert.Equal((2L, 2, 0), sets.SetCounts);

        // Serial 1 completed: its set is emptied and handed to serial 3.
        memory.BeginSubmission(3, 1);
        Assert.Equal(first, sets.Current);
        Assert.False(MetalNative.SendBool(first, MetalNative.Selector("containsAllocation:"), named[0]));
        Assert.Equal((2L, 1, 0), sets.SetCounts);
    }

    // A set retains what it names, so a completion the memory is told of empties the completed submissions'
    // sets before it releases their windows: a host that stops submitting does not keep them alive.
    [Fact]
    public void ACompletionEmptiesTheCompletedSubmissionsSetWithoutANewSubmission()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new MappedBacking();
        using var memory = new MetalGuestMemory(Device.Value, backing, new NoCpu(), MetalGuestMemory.DefaultGranuleBytes, 1024 * Mib,
            residencyMode: MetalGuestMemory.ResidencyMode.Split, windowSetsPerCommandBuffer: true);
        var sets = memory.SubmissionResidency!;

        memory.BeginSubmission(1, 0);
        var first = sets.Current;
        Assert.True(memory.TryResolveInPlace(GuestBase + 0x1000, 4, out _));
        var named = memory.ResidentBuffers.ToArray();
        memory.NameForCommandBuffer(named);
        memory.AttachSubmissionResidency(0);
        memory.BeginSubmission(2, 0);
        Assert.Equal((2L, 1, 0), sets.SetCounts);

        // Not yet completed: the set keeps what it named.
        memory.NoteCompleted(0);
        Assert.True(MetalNative.SendBool(first, MetalNative.Selector("containsAllocation:"), named[0]));
        Assert.Equal((2L, 1, 0), sets.SetCounts);

        memory.NoteCompleted(1);
        Assert.False(MetalNative.SendBool(first, MetalNative.Selector("containsAllocation:"), named[0]));
        Assert.Equal((2L, 0, 1), sets.SetCounts);
    }

    // Naming a window when no command buffer's set is open (after the attach, before the next submission
    // begins) is fatal: the window would be resident for nothing, and a silent return would hide it.
    [Fact]
    public void NamingAWindowWithNoCommandBufferSetOpenIsFatal()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var backing = new MappedBacking();
        using var memory = new MetalGuestMemory(Device.Value, backing, new NoCpu(), MetalGuestMemory.DefaultGranuleBytes, 1024 * Mib,
            residencyMode: MetalGuestMemory.ResidencyMode.Split, windowSetsPerCommandBuffer: true);

        memory.BeginSubmission(1, 0);
        Assert.True(memory.TryResolveInPlace(GuestBase + 0x1000, 4, out _));
        var named = memory.ResidentBuffers.ToArray();
        Assert.NotEmpty(named);
        memory.NameForCommandBuffer(named);
        memory.AttachSubmissionResidency(0);
        Assert.Equal(0, memory.SubmissionResidency!.Current);

        // Speculatively: a fatal there throws instead of ending the test process.
        Assert.Throws<GpuFatal.AbandonedWorkException>(() => GpuFatal.Speculatively(() =>
        {
            memory.NameForCommandBuffer(named);
            return 0;
        }));
        // Nothing to name is not a naming.
        memory.NameForCommandBuffer([]);
    }

    // The host's teardown commits the command buffer it still has open: that commit attaches the set too, or
    // the last command buffer's windows are not resident when the GPU runs it.
    [Fact]
    public void DisposingAHostWithAnOpenCommandBufferAttachesItsSet()
    {
        if (!RequireDevice())
        {
            return;
        }

        var rig = new MetalPassRig(Device.Value, 256 * Mib);
        MetalGuestMemory memory;
        MetalSubmissionResidency? sets;
        try
        {
            var host = rig.Host;
            memory = host.GuestMemory;
            sets = memory.SubmissionResidency;
            if (sets is null)
            {
                output.WriteLine("Residency is switched away from per-command-buffer sets in this environment.");
                return;
            }

            var target = rig.MakeTarget(MetalPassRig.GuestBase + (32 * Mib), GpuFormat.B8G8R8A8Unorm, 64, 64);
            var pipeline = rig.Pipeline([GpuFormat.B8G8R8A8Unorm], ["float4(1.0, 0.0, 0.0, 1.0)"]);
            using (host.BeginPreparation())
            {
                rig.Draw(pipeline, [target]);
            }

            Assert.NotEqual(0, sets.Current);
            Assert.NotEmpty(memory.ResidentBuffers.ToArray());
            _ = memory.TakeResidencyCounters();
        }
        finally
        {
            rig.Dispose();
        }

        var counters = memory.TakeResidencyCounters();
        output.WriteLine(counters);
        Assert.Contains("cb_sets_attached=1 ", counters);
    }

    // Through the backend: a draw whose program reaches guest memory through device addresses names its
    // submission's windows and its device-address windows in the command buffer's set, not on the encoder,
    // and the flush attaches that set to the command buffer it commits.
    [Fact]
    public void TheBackendNamesADrawsWindowsInTheCommandBufferSetAndAttachesIt()
    {
        if (!RequireDevice())
        {
            return;
        }

        // Eight 32 MiB granule windows: the draw's target lies in one, the device-address windows are two others.
        using var rig = new MetalPassRig(Device.Value, 256 * Mib);
        var host = rig.Host;
        var memory = host.GuestMemory;
        if (!memory.NamesWindowsPerCommandBuffer)
        {
            output.WriteLine("Residency is switched away from per-command-buffer sets in this environment.");
            return;
        }

        var target = rig.MakeTarget(MetalPassRig.GuestBase + (32 * Mib), GpuFormat.B8G8R8A8Unorm, 64, 64);
        var pipeline = rig.Pipeline([GpuFormat.B8G8R8A8Unorm], ["float4(1.0, 0.0, 0.0, 1.0)"]);
        var before = host.ResidencyNamedTotals;
        var sets = memory.SubmissionResidency!;
        nint[] deviceAddressWindows;
        using (host.BeginPreparation())
        {
            rig.Draw(pipeline, [target]);
            var after = host.ResidencyNamedTotals;
            Assert.True(after.Submission > before.Submission, "the submission's windows were not named");
            var resident = memory.ResidentBuffers.ToArray();
            Assert.NotEmpty(resident);
            foreach (var buffer in resident)
            {
                Assert.True(sets.CurrentContains(buffer), $"submission resident 0x{buffer:X} is not in the command buffer's set");
            }

            // The windows of a device-address table the program reaches: windows this submission resolved nothing
            // through, as the reach set names them.
            deviceAddressWindows = [memory.WindowBuffer(6), memory.WindowBuffer(7)];
            Assert.DoesNotContain(0, deviceAddressWindows);
            foreach (var buffer in deviceAddressWindows)
            {
                Assert.DoesNotContain(buffer, resident);
                Assert.False(sets.CurrentContains(buffer));
            }

            host.NameDeviceAddressBuffersOnRenderEncoder(deviceAddressWindows, version: 1);
            Assert.Equal(after.DeviceAddress + deviceAddressWindows.Length, host.ResidencyNamedTotals.DeviceAddress);
        }

        foreach (var buffer in deviceAddressWindows)
        {
            Assert.True(sets.CurrentContains(buffer), $"device-address window 0x{buffer:X} is not in the command buffer's set");
        }

        _ = memory.TakeResidencyCounters();
        host.FlushCommandBuffer();
        var counters = memory.TakeResidencyCounters();
        output.WriteLine(counters);
        Assert.Contains("cb_sets_attached=1 ", counters);
        if (sets.Kept is not null)
        {
            Assert.Contains("kept_attached=1 ", counters);
        }

        Assert.Equal(0, sets.Current);
        rig.Read(target.Address, 16);
    }
}
