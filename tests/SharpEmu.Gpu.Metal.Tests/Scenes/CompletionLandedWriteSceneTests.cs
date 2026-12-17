// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A command-processor write (WRITE_DATA) that the host lands on the CPU when its submission completes (GPU labels off, or
/// a host label still owed), followed by work that reads its bytes: a sampled texture, a colour target a later draw loads,
/// a storage buffer, a DMA copy's source. On the PS5 the store lands before any later packet of the stream reads the bytes
/// (upstream stores it on the CPU at the packet, GpuCommandInterpreter.WriteBytes), so the later work sees it. Each scene
/// holds the CPU store back until a reader waits for it or a later submission has finished on the GPU, which is the order
/// a reader recorded without the wait gets (MetalRenderHost.OrderAfterCompletionStores). With GPU labels on the store is a
/// GPU copy ordered by the stream; those rows check the same results on that path.
/// </summary>
public sealed partial class CompletionLandedWriteSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Rgba8 = 56;
    private const uint Side = 8;
    private const uint Before = 0xFF0000FF;
    private const uint Written = 0xFF00FF00;
    private const uint Drawn = 0xFFFF0000;

    // image_sample_l of the T# in s[0:7] with the S# in s[8:11] at the interpolated (u, v), lod s12 (TextureSceneTests).
    private static readonly uint[] SampleL =
    [
        0xBEFC0310,                // s_mov_b32 m0, s16
        0xC8080000,                // v_interp_p1_f32_e32 v2, v0, attr0.x
        0xC8090001,                // v_interp_p2_f32_e32 v2, v1, attr0.x
        0xC80C0100,                // v_interp_p1_f32_e32 v3, v0, attr0.y
        0xC80D0101,                // v_interp_p2_f32_e32 v3, v1, attr0.y
        0x7E08020C,                // v_mov_b32_e32 v4, s12
        0xF0900F08, 0x00400802,    // image_sample_l v[8:11], v[2:4], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x0B0A0908,    // exp mrt0 v8, v9, v10, v11 done vm
        0xBF810000,                // s_endpgm
    ];

    private SceneRig? CreateRig(bool gpuLabels, bool labelsAtCommit = true)
    {
        var rig = CreateRig();
        if (rig is not null)
        {
            rig.Host.GpuTimedLabels = gpuLabels;
            // Off: a GPU-copied write is held to the end of the open encoder instead of the commit.
            rig.Host.LabelsAtCommit = labelsAtCommit;
        }

        return rig;
    }

    private static void WriteData(ScenePm4 stream, ulong address, params uint[] words) =>
        stream.Packet(ScenePm4.OpWriteData, [1u << 8, (uint)address, (uint)(address >> 32), .. words]);

    // DMA_DATA: a copy of `bytes` from `source` to `destination`, both memory through L2 (selector 3).
    private static void DmaCopy(ScenePm4 stream, ulong destination, ulong source, uint bytes) =>
        stream.Packet(0x50, (3u << 20) | (3u << 29), (uint)source, (uint)(source >> 32), (uint)destination,
            (uint)(destination >> 32), bytes);

    /// <summary>
    /// Holds every completion-landed store until a reader waits for one, or a submission after the store's has finished
    /// on the GPU. Dispose takes the hooks away; <see cref="LandedAtDeadline"/> counts stores the gate let go after 10 s.
    /// </summary>
    internal sealed class StoreGate : IDisposable
    {
        private readonly MetalRenderHost _host;
        private readonly ManualResetEventSlim _readerWaits = new();
        private int _landedAtDeadline;

        public StoreGate(MetalRenderHost host)
        {
            _host = host;
            host.CompletionStoreWaitForTest = _readerWaits.Set;
            host.CompletionStoreLandingForTest = () =>
            {
                var completed = host.Completions.SignaledValue;
                var deadline = Environment.TickCount64 + 10_000;
                while (!_readerWaits.Wait(1) && host.Completions.SignaledValue <= completed)
                {
                    if (Environment.TickCount64 > deadline)
                    {
                        Interlocked.Increment(ref _landedAtDeadline);
                        return;
                    }
                }
            };
            _ = host.TakeCompletionStoreWaits();
            _ = host.TakeCompletionStoreOrderFailures();
        }

        public int LandedAtDeadline => Volatile.Read(ref _landedAtDeadline);

        public void Dispose()
        {
            _host.CompletionStoreLandingForTest = null;
            _host.CompletionStoreWaitForTest = null;
            _readerWaits.Dispose();
        }
    }

    private static void AssertOrdered(SceneRig rig, StoreGate gate, bool gpuLabels)
    {
        Assert.Empty(rig.Fatals);
        Assert.Equal(0, gate.LandedAtDeadline);
        Assert.Equal(0L, rig.Host.TakeCompletionStoreOrderFailures());
        if (!gpuLabels)
        {
            Assert.True(rig.Host.TakeCompletionStoreWaits() >= 1, "no reader waited for the completion-landed store");
        }
    }

    // A full quad whose attribute 0 is the texture coordinate.
    private static SceneVertex[] TexturedQuad()
    {
        static SceneVertex V(float x, float y, float u, float v) => SceneVertex.At(x, y, 0.5f, u, v, 0, 1);
        return [V(-1, -1, 0, 1), V(1, -1, 1, 1), V(-1, 1, 0, 0), V(-1, 1, 0, 0), V(1, -1, 1, 1), V(1, 1, 1, 0)];
    }

    // A quad from x0 to x1 (all rows) whose attribute 0 is the texture coordinate.
    private static SceneVertex[] TexturedQuad(float x0, float x1)
    {
        static SceneVertex V(float x, float y, float u, float v) => SceneVertex.At(x, y, 0.5f, u, v, 0, 1);
        var u0 = (x0 + 1) / 2;
        var u1 = (x1 + 1) / 2;
        return [V(x0, -1, u0, 1), V(x1, -1, u1, 1), V(x0, 1, u0, 0), V(x0, 1, u0, 0), V(x1, -1, u1, 1), V(x1, 1, u1, 0)];
    }

    // A quad from x0 to x1 (all rows) in one colour.
    private static SceneVertex[] ColourQuad(float x0, float x1, float r, float g, float b)
    {
        SceneVertex C(float x, float y) => SceneVertex.At(x, y, 0.5f, r, g, b, 1);
        return [C(x0, -1), C(x1, -1), C(x0, 1), C(x0, 1), C(x1, -1), C(x1, 1)];
    }

    // GPU work ahead of the write in its submission, so its completion is queued rather than run at once: with nothing in
    // flight the host lands the store as it records it, which keeps the order trivially.
    private static void Busy(SceneRig rig, ScenePm4 pm4)
    {
        var scratch = rig.Memory.Allocate(256, 0x100);
        rig.Memory.Write(scratch, new byte[256]);
        rig.Dispatch(pm4, ComputeScenePrograms.AtomicAdd, Descriptors.Buffer(scratch, 4, 4, 20), 1);
        pm4.Event(ScenePm4.EventCsPartialFlush);
    }

    private static uint[] TexelWords(uint colour) => Enumerable.Repeat(colour, (int)(64 * Side)).ToArray();

    // Draws a quad sampling the texture into a new RGBA8 target; returns the target.
    private static ulong SampleInto(SceneRig rig, ScenePm4 pm4, ulong texture)
    {
        var target = rig.ColorTarget(Side, Side);
        var state = new SceneState(Side, Side).ColorTarget(0, target, Side, Side);
        uint[] userData = [.. Descriptors.Texture(texture, Rgba8, Side, Side), .. Descriptors.Sampler(), SceneState.F(0), 0, 0, 0];
        rig.DrawMesh(pm4, state, TexturedQuad(), SampleL, userData);
        return target;
    }

    private static void AssertSolid(SceneRig rig, ulong target, uint expected, string what)
    {
        var image = rig.ReadImage(target, Side, Side);
        for (uint y = 0; y < Side; y++)
        {
            for (uint x = 0; x < Side; x++)
            {
                var pixel = SceneDraws.Pixel(image, Side, x, y);
                Assert.True(pixel == expected, $"{what} ({x}, {y}): {SceneDraws.Hex(pixel)}, expected {SceneDraws.Hex(expected)}");
            }
        }
    }

    /// <summary>
    /// A texture sampled once (so the cache holds it), then rewritten whole by WRITE_DATA, then sampled again: the second
    /// draw reads the written texels. Without the wait the second bind found the cached texture valid (the cache learnt of
    /// the store only when it landed) and sampled the old texels.
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void ADrawSamplesTexelsACommandProcessorWriteLandedBeforeIt(bool gpuLabels, bool laterSubmission)
    {
        using var rig = CreateRig(gpuLabels);
        if (rig is null) return;
        var texture = rig.Memory.Allocate(64 * Side * 4, 0x10000);
        rig.Memory.Write(texture, MemoryMarshal.AsBytes(TexelWords(Before).AsSpan()));
        var pm4 = new ScenePm4();
        var first = SampleInto(rig, pm4, texture);
        if (laterSubmission)
        {
            rig.Submit(pm4);
            pm4 = new ScenePm4();
        }

        ulong second;
        using (var gate = new StoreGate(rig.Host))
        {
            Busy(rig, pm4);
            WriteData(pm4, texture, TexelWords(Written));
            second = SampleInto(rig, pm4, texture);
            rig.Submit(pm4);
            AssertSolid(rig, first, Before, "first draw");
            AssertSolid(rig, second, Written, "draw after the write");
            AssertOrdered(rig, gate, gpuLabels);
        }
    }

    /// <summary>
    /// The same in one render pass: a draw samples the texture into the left half of a target, WRITE_DATA rewrites the
    /// texture, a draw into the same target samples it into the right half. The texture is linear, so the cache serves
    /// it as a view of guest memory (a window view) with nothing to reload; with GPU labels on, the write is a copy held
    /// to the commit (or, with labelsAtCommit off, to the end of the open encoder) and the second draw sampled the
    /// window before it landed. The bind now lands it first (MetalImageCache.OrderWindowViewAfterHeldWrites).
    /// </summary>
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void ADrawInTheSamePassSamplesTexelsACommandProcessorWriteLandedBeforeIt(bool gpuLabels, bool labelsAtCommit)
    {
        using var rig = CreateRig(gpuLabels, labelsAtCommit);
        if (rig is null) return;
        var texture = rig.Memory.Allocate(64 * Side * 4, 0x10000);
        rig.Memory.Write(texture, MemoryMarshal.AsBytes(TexelWords(Before).AsSpan()));
        var target = rig.ColorTarget(Side, Side);
        uint[] userData = [.. Descriptors.Texture(texture, Rgba8, Side, Side), .. Descriptors.Sampler(), SceneState.F(0), 0, 0, 0];
        using var gate = new StoreGate(rig.Host);
        var pm4 = new ScenePm4();
        Busy(rig, pm4);
        rig.DrawMesh(pm4, new SceneState(Side, Side).ColorTarget(0, target, Side, Side), TexturedQuad(-1, 0), SampleL, userData);
        WriteData(pm4, texture, TexelWords(Written));
        rig.DrawMesh(pm4, new SceneState(Side, Side).ColorTarget(0, target, Side, Side), TexturedQuad(0, 1), SampleL, userData);
        rig.Submit(pm4);

        var image = rig.ReadImage(target, Side, Side);
        for (uint y = 0; y < Side; y++)
        {
            for (uint x = 0; x < Side; x++)
            {
                var expected = x < Side / 2 ? Before : Written;
                var pixel = SceneDraws.Pixel(image, Side, x, y);
                Assert.True(pixel == expected, $"({x}, {y}): {SceneDraws.Hex(pixel)}, expected {SceneDraws.Hex(expected)}");
            }
        }

        AssertOrdered(rig, gate, gpuLabels);
        Assert.Equal(0L, rig.Host.TakeWindowViewOrderFailures());
    }

    /// <summary>
    /// WRITE_DATA rewrites an indirect dispatch's arguments (1 group to 3) in the submission that dispatches them: three
    /// groups run, each thread storing a record of the output.
    /// </summary>
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void AnIndirectDispatchRunsTheGroupsACommandProcessorWriteLandedBeforeIt(bool gpuLabels, bool labelsAtCommit)
    {
        const uint threads = 64;
        using var rig = CreateRig(gpuLabels, labelsAtCommit);
        if (rig is null) return;
        var arguments = rig.Memory.Upload<uint>([1u, 1u, 1u, 0u], 256);
        var output = rig.Memory.Allocate(threads * 8 * 8, 256);
        rig.Memory.Write<uint>(output, Enumerable.Repeat(0xFFFFFFFFu, (int)(threads * 8 * 2)).ToArray());
        using var gate = new StoreGate(rig.Host);
        var pm4 = new ScenePm4();
        Busy(rig, pm4);
        WriteData(pm4, arguments, 3, 1, 1);
        rig.ComputeSetup(pm4, ComputeScenePrograms.MultiDimX,
            [.. Descriptors.Buffer(output, 8, threads * 8, 20), threads * 8, 1u, threads, 1u, 1u], threads);
        pm4.DispatchIndirect(arguments);
        rig.Submit(pm4);

        var words = rig.Read<uint>(output, (int)(threads * 8 * 2));
        var ran = Enumerable.Range(0, (int)(threads * 8)).Count(index => words[index * 2] != 0xFFFFFFFF);
        Assert.Equal((int)(3 * threads), ran);
        AssertOrdered(rig, gate, gpuLabels);
    }

    /// <summary>
    /// WRITE_DATA rewrites an indirect draw's vertex count (0 to 6) after a draw into the same target, in one submission:
    /// the indirect draw covers the target.
    /// </summary>
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void AnIndirectDrawDrawsTheVerticesACommandProcessorWriteLandedBeforeIt(bool gpuLabels, bool labelsAtCommit)
    {
        using var rig = CreateRig(gpuLabels, labelsAtCommit);
        if (rig is null) return;
        var arguments = rig.Memory.Upload<uint>([0u, 1u, 0u, 0u], 256);
        var target = rig.ColorTarget(Side, Side);
        using var gate = new StoreGate(rig.Host);
        var pm4 = new ScenePm4();
        Busy(rig, pm4);
        rig.DrawMesh(pm4, new SceneState(Side, Side).ColorTarget(0, target, Side, Side), ColourQuad(-1, 0, 0, 0, 1));
        WriteData(pm4, arguments, 6);
        rig.DrawMeshIndirect(pm4, new SceneState(Side, Side).ColorTarget(0, target, Side, Side), ColourQuad(0, 1, 1, 0, 0),
            arguments);
        rig.Submit(pm4);

        var image = rig.ReadImage(target, Side, Side);
        for (uint y = 0; y < Side; y++)
        {
            for (uint x = 0; x < Side; x++)
            {
                var expected = x < Side / 2 ? Drawn : Before;
                var pixel = SceneDraws.Pixel(image, Side, x, y);
                Assert.True(pixel == expected, $"({x}, {y}): {SceneDraws.Hex(pixel)}, expected {SceneDraws.Hex(expected)}");
            }
        }

        AssertOrdered(rig, gate, gpuLabels);
    }

    /// <summary>
    /// A colour target a draw filled, then WRITE_DATA into its first four texels, then a draw into its right half that
    /// keeps the rest: the written texels stay, the rest of the left half is the first draw's. Without the fix the target
    /// stayed the GPU's (the cache learnt of the store only when it landed), so the second draw loaded the first draw's
    /// texels and the target's writeback put them back over the store.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADrawLoadsAColourTargetACommandProcessorWroteInto(bool gpuLabels)
    {
        using var rig = CreateRig(gpuLabels);
        if (rig is null) return;
        var target = rig.ColorTarget(Side, Side);
        var state = new SceneState(Side, Side).ColorTarget(0, target, Side, Side);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, state, ColourQuad(-1, 1, 1, 0, 0));
        using var gate = new StoreGate(rig.Host);
        WriteData(pm4, target, Written, Written, Written, Written);
        rig.DrawMesh(pm4, new SceneState(Side, Side).ColorTarget(0, target, Side, Side), ColourQuad(0, 1, 0, 0, 1));
        rig.Submit(pm4);

        var image = rig.ReadImage(target, Side, Side);
        for (uint y = 0; y < Side; y++)
        {
            for (uint x = 0; x < Side; x++)
            {
                var expected = x >= Side / 2 ? Drawn : y == 0 ? Written : Before;
                var pixel = SceneDraws.Pixel(image, Side, x, y);
                Assert.True(pixel == expected, $"({x}, {y}): {SceneDraws.Hex(pixel)}, expected {SceneDraws.Hex(expected)}");
            }
        }

        AssertOrdered(rig, gate, gpuLabels);
    }

    /// <summary>
    /// WRITE_DATA sets a word to 100, then 64 compute threads each add one to it through a storage buffer: 164. Without
    /// the wait the dispatch ran on the old word (64) and the store then landed over its result (100).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStorageBufferReadsAWordACommandProcessorWriteLandedBeforeIt(bool gpuLabels)
    {
        using var rig = CreateRig(gpuLabels);
        if (rig is null) return;
        var word = rig.Memory.Allocate(256, 0x100);
        rig.Memory.Write(word, new byte[256]);
        using var gate = new StoreGate(rig.Host);
        var pm4 = new ScenePm4();
        Busy(rig, pm4);
        WriteData(pm4, word, 100);
        rig.Dispatch(pm4, ComputeScenePrograms.AtomicAdd, Descriptors.Buffer(word, 4, 4, 20), 1);
        pm4.Event(ScenePm4.EventCsPartialFlush);
        rig.Submit(pm4);

        Assert.Equal(164u, BitConverter.ToUInt32(rig.Read(word, 4)));
        AssertOrdered(rig, gate, gpuLabels);
    }

    /// <summary>
    /// WRITE_DATA into a range a DMA_DATA copy then reads: the copy's destination holds the written words. Without the wait
    /// the GPU copy read the source before the store landed.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADmaCopyReadsASourceACommandProcessorWriteLandedBeforeIt(bool gpuLabels)
    {
        using var rig = CreateRig(gpuLabels);
        if (rig is null) return;
        var source = rig.Memory.Allocate(256, 0x100);
        var destination = rig.Memory.Allocate(256, 0x100);
        rig.Memory.Write(source, new byte[256]);
        rig.Memory.Write(destination, new byte[256]);
        using var gate = new StoreGate(rig.Host);
        var pm4 = new ScenePm4();
        uint[] words = [0xC0DE0001, 0xC0DE0002, 0xC0DE0003, 0xC0DE0004];
        Busy(rig, pm4);
        WriteData(pm4, source, words);
        DmaCopy(pm4, destination, source, 16);
        rig.Submit(pm4);

        Assert.Equal(words, MemoryMarshal.Cast<byte, uint>(rig.Read(destination, 16)).ToArray());
        AssertOrdered(rig, gate, gpuLabels);
    }
}
