// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Abstractions;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// A draw into a subset of the open pass's targets whose program reaches memory through device
/// addresses joins the pass while a label copy is held, unless a copy binding did not order is
/// over one of the ranges it reaches: a copy over a range lands at bind time (and ends the pass
/// there), whether copies are held to the commit or to the encoder boundary, so the join has no
/// copy left to check. Off, every such draw is refused as before. The pixels and the label bytes
/// are the same every way, and a draw that reads the label through its device range sees the
/// copied word. Device work is behind the exclusive device gate.
/// </summary>
public sealed class MetalJoinDeviceRangeTests(ITestOutputHelper output)
{
    private const uint Width = 64;
    private const uint Height = 8;
    private const ulong AddressA = MetalPassRig.GuestBase + 0x10000;
    private const ulong AddressB = MetalPassRig.GuestBase + 0x20000;
    private const ulong Label = MetalPassRig.GuestBase + 0x8000;
    private const ulong Constants = MetalPassRig.GuestBase + 0x9000;

    private sealed record Outcome(
        byte[] A, byte[] B, byte[] Label, long Passes, long Joins, (long Cleared, long Overlap, long Unordered) Checks, long LandedAtBind);

    [Theory]
    // labelsAtCommit, rangeOverLabel, check, passes, cleared, overlap
    [InlineData(true, false, true, 1L, 1L, 0L)]
    [InlineData(true, false, false, 2L, 0L, 0L)]
    [InlineData(true, true, true, 2L, 0L, 0L)]
    [InlineData(false, false, true, 1L, 1L, 0L)]
    // Held to the encoder boundary, the copy over the range used to stay held into the pass and refuse the join
    // (overlap). A copy held for the open render pass now lands where a draw of the pass binds its bytes
    // (OrderAfterDeferredCopies), which ends the pass at bind time as it does held to the commit: the join then has
    // nothing to check. ADrawReadsTheWordAHeldCopyOverItsDeviceRangeWrote shows the draw reads the copied word.
    [InlineData(false, true, true, 2L, 0L, 0L)]
    [InlineData(false, true, false, 2L, 0L, 0L)]
    public void ADeviceAddressDrawJoinsUnlessAnUnorderedHeldCopyIsOverItsRanges(
        bool labelsAtCommit, bool rangeOverLabel, bool check, long passes, long cleared, long overlap)
    {
        if (!RequireDevice()) return;
        var outcome = Run(labelsAtCommit, rangeOverLabel, check);
        var reference = Run(labelsAtCommit: false, rangeOverLabel: true, check: false);

        Assert.Equal(passes, outcome.Passes);
        Assert.Equal(passes == 1 ? 1L : 0L, outcome.Joins);
        Assert.Equal((cleared, overlap, 0L), outcome.Checks);
        Assert.Equal(reference.A, outcome.A);
        Assert.Equal(reference.B, outcome.B);
        Assert.Equal(BitConverter.GetBytes(0x55AA55AA55AA55AAUL), outcome.Label);
        for (var x = 0u; x < Width; x++)
        {
            var texel = (int)(x * 4);
            // A: red on the left from the two-target draw, green on the right from the joined one.
            Assert.Equal(x < Width / 2 ? (byte)0xFF : (byte)0x00, outcome.A[texel]);
            Assert.Equal(x < Width / 2 ? (byte)0x00 : (byte)0xFF, outcome.A[texel + 1]);
        }
    }

    // The joined draw's pixel shader reads the label's first word through a device pointer into the guest window, as a
    // device-address program does, and writes blue where it holds the WRITE_DATA's word. Held to the commit or to the
    // encoder boundary, the copy over the range it reaches lands at bind time, before the draw.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADrawReadsTheWordAHeldCopyOverItsDeviceRangeWrote(bool labelsAtCommit)
    {
        if (!RequireDevice()) return;
        var outcome = Run(labelsAtCommit, rangeOverLabel: true, check: true, readsLabel: true);

        Assert.Equal(2L, outcome.Passes);
        Assert.Equal(0L, outcome.Joins);
        Assert.Equal((0L, 0L, 0L), outcome.Checks);
        Assert.Equal(1L, outcome.LandedAtBind);
        Assert.Equal(BitConverter.GetBytes(0x55AA55AA55AA55AAUL), outcome.Label);
        for (var y = 0u; y < Height; y++)
        {
            for (var x = Width / 2; x < Width; x++)
            {
                var texel = (int)((y * Width + x) * 4);
                Assert.Equal(new byte[] { 0x00, 0xFF, 0xFF, 0xFF }, outcome.A[texel..(texel + 4)]);
            }
        }
    }

    private Outcome Run(bool labelsAtCommit, bool rangeOverLabel, bool check, bool readsLabel = false)
    {
        using var rig = new MetalPassRig(Device.Value, 1024 * 1024);
        var host = rig.Host;
        host.UnionPasses = false;
        host.LabelsAtCommit = labelsAtCommit;
        host.JoinChecksDeviceRanges = check;
        var two = new[] { GpuFormat.R8G8B8A8Unorm, GpuFormat.R8G8B8A8Unorm };
        var one = new[] { GpuFormat.R8G8B8A8Unorm };
        var both = rig.Pipeline(two, ["1.0f, 0.0f, 0.0f, 1.0f", "0.0f, 0.0f, 1.0f, 1.0f"], -1f, 0f);
        var green = "0.0f, 1.0f, 0.0f, 1.0f";
        if (readsLabel)
        {
            Assert.True(host.GuestMemory.TryResolveInPlace(Label, 8, out var label));
            green = string.Create(CultureInfo.InvariantCulture,
                $"0.0f, 1.0f, (*reinterpret_cast<device const uint*>(0x{label.GpuAddress:X}ul) == 0x55AA55AAu) ? 1.0f : 0.0f, 1.0f");
        }

        var aOnly = rig.Pipeline(one, [green], 0f, 1f);
        var a = rig.MakeTarget(AddressA, GpuFormat.R8G8B8A8Unorm, Width, Height);
        var b = rig.MakeTarget(AddressB, GpuFormat.R8G8B8A8Unorm, Width, Height);
        var stage = MetalPassRig.Stage(
            deviceAddresses: true,
            deviceRanges: [(Constants, 0x100UL), rangeOverLabel ? (Label, 0x100UL) : (Constants + 0x400, 0x100UL)]);
        _ = host.TakeSubsetJoins();
        _ = host.TakeDeviceRangeJoinChecks();
        _ = host.TakeLabelLandCounts();
        var first = host.RenderPassSerial;
        using (host.BeginPreparation())
        {
            rig.Draw(both, [a, b]);
            host.RecordCommandProcessorWrite(Label, BitConverter.GetBytes(0x55AA55AA55AA55AAUL), "WRITE_DATA");
            rig.Draw(aOnly, [a], stage);
            host.EndRendering();
        }

        var passes = host.RenderPassSerial - first;
        var (joins, _) = host.TakeSubsetJoins();
        var checks = host.TakeDeviceRangeJoinChecks();
        var landedAtBind = host.TakeLabelLandCounts()[(int)MetalRenderHost.LabelLandCause.DaPlanned - 1];
        host.FlushCommandBuffer();
        var outcome = new Outcome(
            rig.Read(AddressA, Width * Height * 4), rig.Read(AddressB, Width * Height * 4), rig.Read(Label, 8), passes, joins, checks, landedAtBind);
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"labels_at_commit={labelsAtCommit} over={rangeOverLabel} check={check} passes={passes} joins={joins} checks={checks} landed_at_bind={landedAtBind}"));
        return outcome;
    }

    private bool RequireDevice()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Joins are encoded on the device only behind the exclusive device gate.");
            return false;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return true;
    }

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);
}
