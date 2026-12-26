// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Non-indexed indirect draws whose final counts the host reads on the CPU, from the guest's packets: they render the same
/// whether their programs are resolved twice, carried (SHARPEMU_CARRY_AUTO_DRAW_PROGRAMS) or, for the ones that draw nothing,
/// not resolved (SHARPEMU_SKIP_EMPTY_DRAWS).
/// </summary>
public sealed class EmptyDrawSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint Size = 16;
    private const uint Red = 0xFF0000FF;

    private readonly int _carry = LiveSwitches.CarryAutoDrawPrograms.Value;
    private readonly int _skip = LiveSwitches.SkipEmptyDraws.Value;

    public void Dispose()
    {
        LiveSwitches.CarryAutoDrawPrograms.SetNow(_carry);
        LiveSwitches.SkipEmptyDraws.SetNow(_skip);
    }

    // Four stripes, one rectangle each. The records name stripes 0, none, none, 2 and, written by the GPU just before its
    // draw, 3: a record whose zero in memory is not the draw's.
    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 0)]
    [InlineData(1, 1)]
    [InlineData(0, 1)]
    [InlineData(2, 2)]
    public void RectangleListsWithFinalCountsDrawTheSame(int carry, int skip)
    {
        LiveSwitches.CarryAutoDrawPrograms.SetNow(carry);
        LiveSwitches.SkipEmptyDraws.SetNow(skip);
        using var rig = CreateRig();
        if (rig is null) return;
        var vertices = new List<SceneVertex>();
        for (var stripe = 0; stripe < 4; stripe++)
        {
            var left = -1f + (stripe / 2f);
            vertices.AddRange(
            [
                SceneVertex.At(left, -1, 0.5f, 1, 0, 0), SceneVertex.At(left + 0.5f, -1, 0.5f, 1, 0, 0), SceneVertex.At(left, 1, 0.5f, 1, 0, 0),
            ]);
        }

        var mesh = rig.UploadMesh(vertices);
        var target = rig.ColorTarget(Size, Size);
        ulong Record(params uint[] words) => rig.Memory.Upload<uint>(words, 256);
        ulong[] records = [Record(3, 1, 0, 0), Record(0, 1, 3, 0), Record(3, 0, 3, 0), Record(3, 1, 6, 0), Record(0, 0, 0, 0)];
        var pm4 = new ScenePm4();
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[4], 3, 1, 9);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size)
            .VertexShader(rig.Program(ScenePrograms.FetchVertex), mesh)
            .PixelShader(rig.Program(ScenePrograms.InterpolatedColor), []);
        state.Uconfig[Uc.VgtPrimitiveType] = Prim.RectangleList;
        state.Emit(pm4);
        pm4.NumInstances(1);
        foreach (var record in records)
        {
            pm4.DrawIndirect(record);
        }

        _ = RenderExecutor.TakeEmptyDrawCounters();
        _ = RenderExecutor.TakeProgramCarryCounters();
        _ = RenderExecutor.TakeProgramCarryVerifyCounters();
        rig.Submit(pm4);
        var (skipped, confirmed, wrong, unread) = RenderExecutor.TakeEmptyDrawCounters();
        var (carried, refused) = RenderExecutor.TakeProgramCarryCounters();
        var (same, different) = RenderExecutor.TakeProgramCarryVerifyCounters();
        Output.WriteLine($"skipped={skipped} confirmed={confirmed} wrong={wrong} unread={unread} carried={carried} refused={refused} same={same} different={different}");
        Assert.Empty(rig.Fatals);
        var pixels = rig.ReadImage<uint>(target, Size, Size);
        for (var stripe = 0; stripe < 4; stripe++)
        {
            var red = Enumerable.Range(0, (int)(Size * Size)).Count(at => at % (int)Size / 4 == stripe && pixels[at] == Red);
            Assert.True(red == (stripe == 1 ? 0 : (int)(Size * Size) / 4), $"stripe {stripe}: {red} red pixels");
        }

        // The first draw teaches that these programs' counts are read on the CPU; both empty draws come after it.
        Assert.Equal(skip == 1 ? 2 : 0, skipped);
        Assert.Equal(skip == 2 ? (2, 0, 0) : (0, 0, 0), (confirmed, wrong, unread));
        Assert.Equal((carry == 0 ? 0 : 2, 0), (carried, refused));
        Assert.Equal(carry == 2 ? (2, 0) : (0, 0), (same, different));
    }
}
