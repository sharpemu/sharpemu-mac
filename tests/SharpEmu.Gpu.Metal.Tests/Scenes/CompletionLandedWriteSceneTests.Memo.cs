// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The same writes read through a binding a memo serves without the full acquire: the stage's texture memo (warm after
/// earlier draws of the same binding into the same target) and the bindless heap's pass, which runs once per submission
/// while no image changed. The texture is linear, so the cache serves it as a window view (it samples guest memory in
/// place) with nothing to reload; a write into its bytes left every memo holding, and the bind skipped both the wait for
/// a completion-landed store and the landing of a held GPU copy (review-cachefix3). Rows: GPU labels off (the CPU lands
/// the store at completion), on and held to the commit, on and held to the end of the open encoder.
/// </summary>
public sealed partial class CompletionLandedWriteSceneTests
{
    private static int MemoCount(string counters, string name)
    {
        foreach (var part in counters.Split(' '))
        {
            if (part.StartsWith(name + "=", StringComparison.Ordinal))
            {
                return int.Parse(part[(name.Length + 1)..]);
            }
        }

        throw new InvalidOperationException($"no {name} in '{counters}'");
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void ADrawThroughAWarmTextureMemoSamplesTexelsACommandProcessorWriteLandedBeforeIt(bool gpuLabels, bool labelsAtCommit)
    {
        using var rig = CreateRig(gpuLabels, labelsAtCommit);
        if (rig is null) return;
        var texture = rig.Memory.Allocate(64 * Side * 4, 0x10000);
        rig.Memory.Write(texture, MemoryMarshal.AsBytes(TexelWords(Before).AsSpan()));
        var target = rig.ColorTarget(Side, Side);
        uint[] userData = [.. Descriptors.Texture(texture, Rgba8, Side, Side), .. Descriptors.Sampler(), SceneState.F(0), 0, 0, 0];
        void Draw(ScenePm4 pm4) =>
            rig.DrawMesh(pm4, new SceneState(Side, Side).ColorTarget(0, target, Side, Side), TexturedQuad(), SampleL, userData);

        var warm = new ScenePm4();
        Draw(warm);
        Draw(warm);
        Draw(warm);
        rig.Submit(warm);
        AssertSolid(rig, target, Before, "warm-up draws");
        _ = rig.Host.TakeTextureMemoCounters();

        using var gate = new StoreGate(rig.Host);
        var test = new ScenePm4();
        Busy(rig, test);
        Draw(test);
        WriteData(test, texture, TexelWords(Written));
        Draw(test);
        rig.Submit(test);
        var memo = rig.Host.TakeTextureMemoCounters();
        Output.WriteLine($"memo: {memo}");
        // The draw before the write binds through the memo, so the memo path is the one under test.
        Assert.True(MemoCount(memo, "hits") >= 1, $"the texture memo never served a bind: {memo}");
        AssertSolid(rig, target, Written, "draw after the write");
        AssertOrdered(rig, gate, gpuLabels);
        Assert.Equal(0L, rig.Host.TakeWindowViewOrderFailures());
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void ADispatchThroughAWarmBindlessHeapSamplesTexelsACommandProcessorWriteLandedBeforeIt(bool gpuLabels, bool labelsAtCommit)
    {
        using var rig = CreateRig(gpuLabels, labelsAtCommit);
        if (rig is null) return;
        Assert.True(rig.Host.SupportsBindlessHeap);
        const int lanes = BindlessHeapSceneTests.Lanes;
        var texture = rig.Memory.Allocate(0x10000, 0x10000);
        rig.Memory.Write(texture, MemoryMarshal.AsBytes(TexelWords(Before).AsSpan()));
        var table = rig.Memory.Allocate(BindlessHeapSceneTests.RecordBytes);
        rig.Memory.Write<uint>(table, Descriptors.Texture(texture, Rgba8, Side, Side));

        // A block as BindlessHeapSceneTests' program reads it: the table V# at +0x10, the output V# (the keys at
        // KeyOffset) at +0x20, the S# at +0x30. Every lane reads record 0.
        (ulong Block, ulong Output) Block()
        {
            var block = rig.Memory.Allocate(0x100);
            var output = rig.Memory.Allocate(BindlessHeapSceneTests.KeyOffset + (lanes * 4));
            rig.Memory.Write<byte>(output, new byte[BindlessHeapSceneTests.KeyOffset + (lanes * 4)]);
            rig.Memory.Write<uint>(block + 0x10, [Descriptors.Lo(table), Descriptors.Hi(table) & 0xFFFF, BindlessHeapSceneTests.RecordBytes, 0x00038FAC]);
            rig.Memory.Write<uint>(block + 0x20,
                [Descriptors.Lo(output), Descriptors.Hi(output) & 0xFFFF, BindlessHeapSceneTests.KeyOffset + (lanes * 4), 0x00038FAC]);
            rig.Memory.Write<uint>(block + 0x30, Descriptors.Sampler());
            return (block, output);
        }

        void Dispatch(ScenePm4 pm4, ulong block) =>
            rig.Dispatch(pm4, BindlessHeapSceneTests.R128Program, [Descriptors.Lo(block), Descriptors.Hi(block)], 1, threadsX: lanes);

        void AssertLanes(ulong output, uint colour, string what)
        {
            var words = rig.Read<float>(output, lanes * 4);
            float[] expected = [(colour & 0xFF) / 255f, ((colour >> 8) & 0xFF) / 255f, ((colour >> 16) & 0xFF) / 255f, (colour >> 24) / 255f];
            for (var lane = 0; lane < lanes; lane++)
            {
                for (var channel = 0; channel < 4; channel++)
                {
                    Assert.True(MathF.Abs(words[(lane * 4) + channel] - expected[channel]) <= 0.5f / 255f,
                        $"{what} lane {lane}: got ({string.Join(", ", words.AsSpan(lane * 4, 4).ToArray())}) expected ({string.Join(", ", expected)})");
                }
            }
        }

        // The first dispatch marks the record and the second reads its texture (BindlessHeapSceneTests): the heap entry
        // is resolved and stamped before the scene.
        for (var pass = 0; pass < 2; pass++)
        {
            var (warmBlock, warmOutput) = Block();
            rig.Submit(rig.Dispatch(new ScenePm4(), BindlessHeapSceneTests.R128Program,
                [Descriptors.Lo(warmBlock), Descriptors.Hi(warmBlock)], 1, threadsX: lanes));
            if (pass == 1)
            {
                AssertLanes(warmOutput, Before, "warm-up dispatch");
            }
            else
            {
                _ = rig.Read<float>(warmOutput, 4);
            }
        }

        var (first, firstOutput) = Block();
        var (second, secondOutput) = Block();
        using var gate = new StoreGate(rig.Host);
        var test = new ScenePm4();
        Busy(rig, test);
        Dispatch(test, first);
        WriteData(test, texture, TexelWords(Written));
        Dispatch(test, second);
        rig.Submit(test);
        AssertLanes(firstOutput, Before, "dispatch before the write");
        AssertLanes(secondOutput, Written, "dispatch after the write");
        AssertOrdered(rig, gate, gpuLabels);
        Assert.Equal(0L, rig.Host.TakeWindowViewOrderFailures());
    }
}
