// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// APreparationKeepsTheRingSpaceItTookWhenAStoreLandsUnderItsTarget with the store under the readers the pass before the
// preparation (IRenderHost.LandOwedStoresBeforePreparation) walks besides a stage's V#s and T#s: a bindless heap record's
// texture, a bindless image table entry's texture, and a guest index buffer. Each draw is a triangle fan (its indices
// made on the host and put in the transient ring when it acquires its index buffer) or reads the index buffer first, so a
// reader that waited inside the preparation would commit the buffer that ring space retires with; the wait seam fills
// every ring at the wait (the wrap a busy frame reaches) and a 16000-rim fan into another target follows.
public sealed partial class CompletionLandedWriteSceneTests
{
    // Arms the scene: every transient ring is filled the first time a reader waits for the store, and an end-of-pipe
    // clock the host owes (sampled when its completion runs) makes the store's completion ride the open buffer instead
    // of committing it at the WRITE_DATA (MetalRenderHost.RidesNextCommit), so the reader's wait is the one that commits.
    // Create the StoreGate first: the seam chains to its hook.
    private static StrongBox<int> ArmPreparationScene(SceneRig rig, ScenePm4 pm4)
    {
        var filled = new StrongBox<int>();
        var release = rig.Host.CompletionStoreWaitForTest;
        rig.Host.CompletionStoreWaitForTest = () =>
        {
            if (Interlocked.Exchange(ref filled.Value, 1) == 0)
            {
                rig.Host.FillTransientRingsForTest();
            }

            release?.Invoke();
        };
        _ = rig.Host.TakeCompletionStoreCommitsInPreparation();
        rig.Host.ClockSampling = EndOfPipeClockSampling.Completion;
        var clock = rig.Memory.Allocate(64, 0x100);
        pm4.Packet(0x49, 0x2Fu | (5u << 8), 3u << 29, (uint)clock, (uint)(clock >> 32), 0, 0, 0);
        return filled;
    }

    private static void AssertPreparationScene(SceneRig rig, StoreGate gate, bool gpuLabels, StrongBox<int> filled, ulong wide)
    {
        var pixels = rig.ReadImage(wide, Side, Side);
        for (uint y = 0; y < Side; y++)
        {
            for (uint x = 0; x < Side; x++)
            {
                var pixel = SceneDraws.Pixel(pixels, Side, x, y);
                Assert.True(pixel == Green, $"wide fan ({x}, {y}): {SceneDraws.Hex(pixel)}, expected {SceneDraws.Hex(Green)}");
            }
        }

        AssertOrdered(rig, gate, gpuLabels);
        Assert.Equal(0L, rig.Host.TakeCompletionStoreCommitsInPreparation());
        if (!gpuLabels)
        {
            Assert.Equal(1, Volatile.Read(ref filled.Value));
        }
    }

    // A block as BindlessHeapSceneTests.PixelProgram reads it: the table V# (8 records of recordBytes) at +0x10, the
    // key buffer's V# at +0x20 (the key, shifted left by four, at KeyOffset), the S# at +0x30. Record `key` holds `record`.
    private static uint[] BindlessBlock(SceneRig rig, uint recordBytes, uint[] record, int key)
    {
        var block = rig.Memory.Allocate(0x100);
        var table = rig.Memory.Allocate(8 * recordBytes);
        rig.Memory.Write<byte>(table, new byte[8 * recordBytes]);
        rig.Memory.Write<uint>(table + ((ulong)key * recordBytes), record);
        var keys = rig.Memory.Allocate(BindlessHeapSceneTests.KeyOffset + 4);
        rig.Memory.Write<uint>(keys + BindlessHeapSceneTests.KeyOffset, [(uint)key << 4]);
        rig.Memory.Write<uint>(block + 0x10, [Descriptors.Lo(table), Descriptors.Hi(table) & 0xFFFF, 8 * recordBytes, 0x00038FAC]);
        rig.Memory.Write<uint>(block + 0x20,
            [Descriptors.Lo(keys), Descriptors.Hi(keys) & 0xFFFF, BindlessHeapSceneTests.KeyOffset + 4, 0x00038FAC]);
        rig.Memory.Write<uint>(block + 0x30, Descriptors.Sampler());
        return [Descriptors.Lo(block), Descriptors.Hi(block)];
    }

    // An RGBA32 float target, as the bindless programs export a sampled texel.
    private static (ulong Target, SceneState State) FloatTarget(SceneRig rig, bool fan)
    {
        var target = rig.ColorTarget(Side, Side, 16);
        var state = new SceneState(Side, Side).ColorTarget(0, target, Side, Side, format: 14, numberType: 7);
        if (fan)
        {
            state.Uconfig[Uc.VgtPrimitiveType] = Prim.TriangleFan;
        }

        return (target, state);
    }

    private static void AssertTexels(SceneRig rig, ulong target, uint colour, string what, bool rightHalfOnly)
    {
        var texels = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(rig.ReadImage(target, Side, Side, 16)).ToArray();
        float[] expected = [(colour & 0xFF) / 255f, ((colour >> 8) & 0xFF) / 255f, ((colour >> 16) & 0xFF) / 255f, (colour >> 24) / 255f];
        for (uint y = 0; y < Side; y++)
        {
            for (var x = rightHalfOnly ? Side / 2 : 0; x < Side; x++)
            {
                var at = (int)((y * Side) + x) * 4;
                for (var channel = 0; channel < 4; channel++)
                {
                    Assert.True(MathF.Abs(texels[at + channel] - expected[channel]) <= 0.5f / 255f,
                        $"{what} ({x}, {y}): got ({string.Join(", ", texels.AsSpan(at, 4).ToArray())}) expected ({string.Join(", ", expected)})");
                }
            }
        }
    }

    // A bindless reader's scene: two warm-up draws (the first marks a heap record, which the completion resolves; a
    // table is resolved at its first bind) read Before, then the WRITE_DATA into the texture and a fan over the right
    // half that reads it. Returns the bindless cost counters of the warm-up.
    private (long Tables, long Descriptors) BindlessReaderScene(bool gpuLabels, bool labelsAtCommit, bool heap)
    {
        using var rig = CreateRig(gpuLabels, labelsAtCommit);
        if (rig is null) return (-1, -1);
        rig.Host.BindlessHeapOffForTest = !heap;
        Assert.Equal(heap, rig.Host.SupportsBindlessHeap);
        var program = BindlessHeapSceneTests.PixelProgram;
        var recordBytes = BindlessHeapSceneTests.RecordBytes;
        Func<ulong, uint[]> record = texture => Descriptors.Texture(texture, Rgba8, 1, 1, type: BindlessHeapSceneTests.Type2DArray);
        // A 1x1 texture (the sample reads texel 0), Before in every byte of its range.
        var texture = rig.Memory.Allocate(0x10000, 0x10000);
        rig.Memory.Write<uint>(texture, Enumerable.Repeat(Before, 0x10000 / 4).ToArray());
        var userData = BindlessBlock(rig, recordBytes, record(texture), key: 3);
        _ = rig.Host.TakeBindlessCost();
        var warmTables = 0L;
        var warmDescriptors = 0L;
        for (var pass = 0; pass < 2; pass++)
        {
            var (warm, warmState) = FloatTarget(rig, fan: false);
            rig.Submit(rig.DrawMesh(new ScenePm4(), warmState, SceneDraws.Quad(0.5f, 0, 0, 0), program, userData));
            var (_, tables, descriptors, _) = rig.Host.TakeBindlessCost();
            warmTables += tables;
            warmDescriptors += descriptors;
            if (pass == 1)
            {
                AssertTexels(rig, warm, Before, "warm-up draw", rightHalfOnly: false);
            }
            else
            {
                _ = rig.Read(warm, 16);
            }
        }

        var (target, state) = FloatTarget(rig, fan: true);
        var other = rig.ColorTarget(Side, Side);
        var pm4 = new ScenePm4();
        Busy(rig, pm4);
        using var gate = new StoreGate(rig.Host);
        var filled = ArmPreparationScene(rig, pm4);
        WriteData(pm4, texture, Written);
        rig.DrawMesh(pm4, state, Fan(0, 0, 1, (0, -1), (1, -1), (1, 1), (0, 1)), program, userData);
        rig.DrawMesh(pm4, FanState(other), WideFan(16000, 0, 1, 0));
        rig.Submit(pm4);

        AssertTexels(rig, target, Written, "fan", rightHalfOnly: true);
        AssertPreparationScene(rig, gate, gpuLabels, filled, other);
        return (warmTables, warmDescriptors);
    }

    /// <summary>
    /// A fan whose pixel shader reads a bindless heap record (BindlessHeapSceneTests.PixelProgram) whose texture a
    /// WRITE_DATA wrote. The record's texture is resolved and made current inside the preparation (PrepareHeapViews:
    /// the view acquired, its records read and resolved there), after the fan's indices took ring space; its acquire
    /// waited for the store and committed that buffer: the commit counter was 1 in every row (the pixels held in this
    /// scene). The pass before the preparation cannot know those textures, so a stage that reads the heap lands every
    /// owed store there.
    /// </summary>
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void APreparationKeepsTheRingSpaceItTookWhenAStoreLandsUnderABindlessHeapTexture(bool gpuLabels, bool labelsAtCommit) =>
        BindlessReaderScene(gpuLabels, labelsAtCommit, heap: true);

    /// <summary>
    /// The heap's program on a host that plans without the heap (as SHARPEMU_METAL_BINDLESS_HEAP=0), so the fan's pixel
    /// shader reads its texture through a bindless image table over the V#: the table's entries are resolved and
    /// acquired in BindBindlessImages, inside the preparation, after the fan's indices took ring space. The pass before
    /// the preparation walks each table descriptor as that bind resolves it. Without that walk the counter was 1.
    /// </summary>
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void APreparationKeepsTheRingSpaceItTookWhenAStoreLandsUnderABindlessTableTexture(bool gpuLabels, bool labelsAtCommit)
    {
        var (tables, descriptors) = BindlessReaderScene(gpuLabels, labelsAtCommit, heap: false);
        if (tables < 0) return;
        // The reader under test is a bindless image table, not a heap record or a plain T#.
        Assert.True(tables > 0 && descriptors > 0, $"no bindless table was bound: tables={tables} descriptors={descriptors}");
    }

    /// <summary>
    /// A triangle list whose guest index buffer a WRITE_DATA wrote: the index buffer is acquired, and the mesh path's
    /// meshlets read from its bytes on the CPU (MetalRenderHost.TryGetMeshlets, no wait of its own), inside the
    /// preparation. The pass before the preparation lands the index range, so the draw reads the written indices and
    /// nothing commits inside the preparation; without the index range in that pass the index buffer's wait committed
    /// there (counter 1).
    /// </summary>
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void APreparationReadsTheIndicesAStoreWroteWithoutCommittingInsideIt(bool gpuLabels, bool labelsAtCommit)
    {
        using var rig = CreateRig(gpuLabels, labelsAtCommit);
        if (rig is null) return;
        var target = rig.ColorTarget(Side, Side);
        var other = rig.ColorTarget(Side, Side);
        // Six zero indices draw nothing until the store writes 0..5.
        var indices = rig.Memory.Allocate(16, 16);
        rig.Memory.Write<byte>(indices, new byte[16]);
        var pm4 = new ScenePm4();
        Busy(rig, pm4);
        rig.DrawMesh(pm4, new SceneState(Side, Side).ColorTarget(0, target, Side, Side), ColourQuad(-1, 1, 1, 0, 0));
        using var gate = new StoreGate(rig.Host);
        var filled = ArmPreparationScene(rig, pm4);
        WriteData(pm4, indices, 0u | (1u << 16), 2u | (3u << 16), 4u | (5u << 16));
        var state = new SceneState(Side, Side).ColorTarget(0, target, Side, Side);
        state.VertexShader(rig.Program(ScenePrograms.FetchVertex), rig.UploadMesh(ColourQuad(0, 1, 0, 0, 1)));
        state.PixelShader(rig.Program(ScenePrograms.InterpolatedColor));
        state.Emit(pm4);
        pm4.NumInstances(1);
        pm4.IndexType(0).DrawIndexed(indices, 6, 6);
        rig.DrawMesh(pm4, FanState(other), WideFan(16000, 0, 1, 0));
        rig.Submit(pm4);

        var image = rig.ReadImage(target, Side, Side);
        for (uint y = 0; y < Side; y++)
        {
            for (uint x = 0; x < Side; x++)
            {
                var expected = x >= Side / 2 ? Drawn : Before;
                var pixel = SceneDraws.Pixel(image, Side, x, y);
                Assert.True(pixel == expected, $"indexed ({x}, {y}): {SceneDraws.Hex(pixel)}, expected {SceneDraws.Hex(expected)}");
            }
        }

        AssertPreparationScene(rig, gate, gpuLabels, filled, other);
    }
}
