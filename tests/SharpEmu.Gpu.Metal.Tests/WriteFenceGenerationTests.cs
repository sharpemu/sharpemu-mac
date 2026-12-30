// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.Tests.Scenes;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// Each command buffer signals write fences on an event object of its own (<see cref="MetalRenderHost"/>), since one
/// already signalled by an earlier command buffer costs the GPU an idle gap behind every later signal of it. A
/// generation is let go once its own command buffer has completed; this checks that a value from one that was let go
/// still reads as landed, and that generations do not pile up while a title keeps submitting.
/// </summary>
public sealed class WriteFenceGenerationTests(ITestOutputHelper output) : SceneTestBase(output)
{
    [Fact]
    public void AFenceValueFromAGenerationThatWasLetGoReadsAsLanded()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var host = rig.Host;
        host.EagerWriteFences = true;
        var word = rig.Memory.Allocate(256, 256);
        var writer = rig.Dispatch(new ScenePm4(), ScenePrograms.StoreGlobalId, Descriptors.Buffer(word, 4, 1, format: 20), 1).ToArray();

        rig.Submit(writer);
        rig.Drain();
        var firstValue = host.WriteFencesPlantedValue;
        Assert.True(firstValue >= 1, "the write planted at least one fence");
        Assert.True(host.WriteFenceReachedForTest(firstValue), "it landed: its command buffer completed");

        // Several more submissions, each its own command buffer and its own fence: enough of them that the first
        // generation is let go by the time the last one is planted.
        for (var step = 0; step < 6; step++)
        {
            rig.Submit(writer);
            rig.Drain();
        }

        Assert.True(host.WriteFenceReachedForTest(firstValue), "an old fence value from a released generation still reads as landed");
    }

    [Fact]
    public void GenerationsDoNotAccumulateAcrossManySubmissions()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var host = rig.Host;
        host.EagerWriteFences = true;
        var word = rig.Memory.Allocate(256, 256);
        var writer = rig.Dispatch(new ScenePm4(), ScenePrograms.StoreGlobalId, Descriptors.Buffer(word, 4, 1, format: 20), 1).ToArray();

        for (var step = 0; step < 20; step++)
        {
            rig.Submit(writer);
            rig.Drain();
        }

        // Every one of them completed, so all but at most the one still open must have been let go by now.
        Assert.InRange(host.WriteFenceGenerationCount, 0, 1);
    }

    [Fact]
    public void AReadOfAWordWhoseGenerationWasLetGoDoesNotHang()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var host = rig.Host;
        host.EagerWriteFences = true;
        var word = rig.Memory.Allocate(256, 256);
        var writer = rig.Dispatch(new ScenePm4(), ScenePrograms.StoreGlobalId, Descriptors.Buffer(word, 4, 1, format: 20), 1).ToArray();

        for (var step = 0; step < 10; step++)
        {
            rig.Submit(writer);
            Assert.Equal(0u ^ 0x5A5A, rig.Read<uint>(word, 1)[0]);
        }

        rig.Drain();
        Assert.Empty(rig.Fatals);
    }
}
