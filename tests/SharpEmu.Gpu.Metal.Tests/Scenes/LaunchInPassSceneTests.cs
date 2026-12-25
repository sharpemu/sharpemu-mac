// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Rectangle lists whose counts the GPU writes, from the guest's packets: their launches are written inside the pass
/// (MetalRenderHost.LaunchInPass.cs), and a record a vertex stage of the pass stored to is read again behind it.
/// </summary>
public sealed class LaunchInPassSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint Size = 16;
    private const uint Red = 0xFF0000FF;

    private readonly int _launchInPass = LiveSwitches.LaunchInPass.Value;

    public void Dispose() => LiveSwitches.LaunchInPass.SetNow(_launchInPass);

    /// <summary>FetchVertex, after every vertex stored s16 to record 0 (one dword) of the V# in s[20:23].</summary>
    private static readonly uint[] StoreWordFetchVertex =
    [
        0x7E0C0210,                // v_mov_b32_e32 v6, s16
        0x7E0E0280,                // v_mov_b32_e32 v7, 0
        0xE0702000, 0x80050607,    // buffer_store_dword v6, v7, s[20:23], 0 idxen
        0xE0382000, 0x80020005,    // buffer_load_dwordx4 v[0:3], v5, s[8:11], 0 idxen
        0xE0382000, 0x80030A05,    // buffer_load_dwordx4 v[10:13], v5, s[12:15], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF80008CF, 0x03020100,    // exp pos0 v0, v1, v2, v3 done
        0xF800020F, 0x0D0C0B0A,    // exp param0 v10, v11, v12, v13
        0xBF810000,                // s_endpgm
    ];

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void RectangleListsDrawWhatTheirRecordsNameAtTheirPlaceInThePass(bool inPass, bool vertexStore)
    {
        LiveSwitches.LaunchInPass.SetNow(inPass ? 1 : 0);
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
        ulong[] records = [Record(rig), Record(rig), Record(rig)];
        var stored = Descriptors.Buffer(records[2] + 4, 4, 1, 20);
        void State(ScenePm4 pm4, bool stores = false)
        {
            var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size)
                .VertexShader(rig.Program(stores ? StoreWordFetchVertex : ScenePrograms.FetchVertex), stores ? [.. mesh, 1, 0, 0, 0, .. stored] : mesh)
                .PixelShader(rig.Program(ScenePrograms.InterpolatedColor), []);
            state.Uconfig[Uc.VgtPrimitiveType] = Prim.RectangleList;
            state.Emit(pm4);
            pm4.NumInstances(1);
        }

        var pm4 = new ScenePm4();
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[0], 3, 1, 0);
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[1], 3, 0, 3);
        IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, records[2], 3, vertexStore ? 0u : 1u, 9);
        State(pm4);
        pm4.DrawIndirect(records[0]);
        pm4.DrawIndirect(records[1]);
        if (vertexStore)
        {
            // The first stripe again; its vertices store the instance count of the record drawn next.
            State(pm4, stores: true);
            pm4.DrawIndirect(records[0]);
            State(pm4);
        }

        pm4.DrawIndirect(records[2]);
        var counts = rig.Host.InPassLaunchCounts;
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        var pixels = rig.ReadImage<uint>(target, Size, Size);
        for (var stripe = 0; stripe < 4; stripe++)
        {
            var red = Enumerable.Range(0, (int)(Size * Size)).Count(at => at % (int)Size / 4 == stripe && pixels[at] == Red);
            Assert.True(red == (stripe is 0 or 3 ? (int)(Size * Size) / 4 : 0), $"stripe {stripe}: {red} red pixels");
        }

        var after = rig.Host.InPassLaunchCounts;
        Assert.Equal(!inPass ? (0, 0) : vertexStore ? (2, 4) : (1, 3), (after.Draws - counts.Draws, after.Launches - counts.Launches));
    }

    private static ulong Record(SceneRig rig) => rig.Memory.Upload<uint>([0, 0, 0, 0, 0, 0, 0, 0], 256);
}
