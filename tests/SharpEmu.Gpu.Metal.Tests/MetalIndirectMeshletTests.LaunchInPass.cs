// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.ShaderCompiler.Metal;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Launches written inside the draw's render pass (MetalRenderHost.LaunchInPass.cs): every draw covers what its record names,
/// and no draw of a pass ends it for a launch.
/// </summary>
public sealed partial class MetalIndirectMeshletTests
{
    // One more than fit one point draw, and the draws that show something are on both sides of the border.
    private const int DrawsOfAPass = 70;

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheDrawsOfAPassStayInItWhateverTheirRecordsWereBefore(bool inPass)
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value, inPass);
        for (var frame = 0; frame < 3; frame++)
        {
            // Another number of empty records ahead of the ones that draw: no draw follows the one it followed before.
            var empty = DrawsOfAPass - Columns - frame;
            for (var record = 0; record < DrawsOfAPass; record++)
            {
                var column = record - empty;
                scene.Name(first: Math.Clamp(column, 0, Columns - 1), columns: 1, instances: column is >= 0 and < Columns ? 1u : 0u, record: record);
            }

            scene.Clear();
            var passes = scene.Host.RenderPassSerial;
            var counts = scene.Host.InPassLaunchCounts;
            for (var record = 0; record < DrawsOfAPass; record++)
            {
                scene.Record(record);
            }

            var cuts = scene.Host.RenderPassSerial - passes;
            var after = scene.Host.InPassLaunchCounts;
            var columns = scene.ReadColumns();
            Assert.DoesNotContain((byte)0, columns);
            Assert.Equal(inPass ? (2, DrawsOfAPass) : (0, 0), (after.Draws - counts.Draws, after.Launches - counts.Launches));
            if (inPass) Assert.Equal(0, cuts);
            else Assert.NotEqual(0, cuts);
        }
    }

    // The culling pass before the draws writes the instance count; the point draw reads it once that pass is done.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARecordTheGpuWroteBeforeThePassIsLaunched(bool inPass)
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value, inPass);
        for (var frame = 0; frame < 8; frame++)
        {
            scene.Name(first: 1, columns: 2, instances: 0, record: 0);
            scene.Name(first: 5, columns: 1, instances: 1, record: 1);
            scene.Host.FillGuestMemory(Scene.RecordAddress(0) + 4, sizeof(uint), 1, allowHost: false);
            scene.Host.FillGuestMemory(Scene.RecordAddress(1) + 4, sizeof(uint), 0, allowHost: false);
            scene.Clear();
            scene.Record(0);
            scene.Record(1);
            var columns = scene.ReadColumns();
            Assert.True(columns is [0, not 0, not 0, 0, 0, 0, 0, 0], $"frame {frame}: {string.Join(",", columns)}");
        }
    }

    // A write between two draws ends the pass, and with it what the second draw could have added its launch to.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ARecordTheGpuWritesBetweenTwoDrawsIsLaunchedAsWritten(bool inPass)
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value, inPass);
        scene.Name(first: 1, columns: 2, record: 0);
        scene.Name(first: 5, columns: 1, instances: 0, record: 1);
        scene.Clear();
        scene.Record(0);
        scene.Record(1);
        scene.Host.FillGuestMemory(Scene.RecordAddress(1) + 4, sizeof(uint), 1, allowHost: false);
        scene.Record(1);
        var columns = scene.ReadColumns();
        Assert.True(columns is [0, not 0, not 0, 0, 0, not 0, 0, 0], string.Join(",", columns));
    }

    // The draw right behind the point draw reads the launch it wrote. One that reads it early finds the slot the host cleared,
    // which launches nothing.
    [Fact]
    public void ADrawRightBehindItsLaunchReadsIt()
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value);
        for (var record = 0; record < Columns; record++)
        {
            scene.Name(first: record, columns: 1, record: record);
        }

        var missing = 0;
        for (var round = 0; round < 300; round++)
        {
            scene.Clear();
            for (var record = 0; record < Columns; record++)
            {
                scene.Record((round + record) % Columns);
            }

            missing += scene.ReadColumns().Count(column => column == 0);
        }

        Assert.Equal(0, missing);
    }

    // The point draw replaces the pipeline and two vertex buffer slots of the pass: the draws around it keep theirs.
    [Fact]
    public void DrawsWithCpuCountsAroundALaunchAreUnchanged()
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value);
        scene.Name(first: 2, columns: 1, record: 0);
        scene.Name(first: 6, columns: 1, record: 1);
        scene.Clear();
        var passes = scene.Host.RenderPassSerial;
        scene.DrawDirect(first: 0, columns: 1);
        scene.Record(0);
        scene.DrawDirect(first: 4, columns: 1);
        scene.Record(1);
        Assert.Equal(passes, scene.Host.RenderPassSerial);
        var columns = scene.ReadColumns();
        Assert.True(columns is [not 0, 0, not 0, 0, not 0, 0, not 0, 0], string.Join(",", columns));
    }

    // A draw into some of the pass's targets joins it as one with CPU counts does, drawn with another pipeline than the one it
    // was prepared with; with the launch ahead of the pass it never could.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ADrawIntoSomeOfThePassesTargetsLaunchesInThatPass(bool inPass)
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value, inPass);
        scene.Name(first: 3, columns: 2);
        _ = scene.Host.TakeSubsetJoins();
        for (var frame = 0; frame < 4; frame++)
        {
            scene.ClearBoth();
            scene.Record(0);
            var columns = scene.ReadColumns();
            Assert.True(columns is [0, 0, 0, not 0, not 0, 0, 0, 0], $"frame {frame}: {string.Join(",", columns)}");
        }

        Assert.Equal(inPass, scene.Host.TakeSubsetJoins().Joined != 0);
    }

    // Read before every draw: the switch moves a running game from one form to the other and back.
    [Fact]
    public void TheSwitchChangesInsideAPass()
    {
        if (!RequireDevice()) return;
        using var scene = new Scene(Device.Value);
        scene.Clear();
        for (var record = 0; record < Columns; record++)
        {
            scene.Name(first: record, columns: 1, record: record);
            scene.Host.LaunchesInPass = record % 3 != 1;
            scene.Record(record);
        }

        Assert.DoesNotContain((byte)0, scene.ReadColumns());
    }

    // No device: the vertex form is made from the kernel's text, and a kernel that no longer has a place is noticed here.
    [Fact]
    public void TheLaunchKernelHasAPlaceForEveryChangeOfItsVertexForm()
    {
        var source = MetalRenderHost.InPassLaunchSource(Gen5MslMeshLaunch.KernelSource);
        Assert.NotNull(source);
        Assert.DoesNotContain("kernel void", source, StringComparison.Ordinal);
        Assert.DoesNotContain("records", source, StringComparison.Ordinal);
        Assert.Null(MetalRenderHost.InPassLaunchSource(source));
    }
}
