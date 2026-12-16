// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// Dispatches the host performs itself (RenderRecorder.TryConsume) or decodes on the CPU after a WRITE_DATA
// into the bytes they read: the store lands on the CPU when its submission completes, and each shortcut has to see it.
public sealed partial class CompletionLandedWriteSceneTests
{
    private const ulong Row = 0x100;
    private const uint SwizzledTileMode = 24; // 64KB_Z_X: the texture is an image the cache owns, not a window view
    private const ulong SwizzledBytes = 0x10000;

    // if (gid < cb[0]) dst[gid] = src[gid & cb[1]] (HostKernelCopySceneTests.MaskedCopy).
    private static readonly uint[] MaskedCopy =
    [
        0xBEFC03FF, 0x94E6DD39, 0xBF960000, 0xBFA00003, 0xD7460000, 0x04010C0C, 0xF4201A84, 0xFA000000,
        0xBF8CC07F, 0x7DA8006A, 0xBF880009, 0xF4201A84, 0xFA000004, 0xBF8CC07F, 0x3602006A, 0xE0002000,
        0x80000101, 0xBF8C3F70, 0xE0102000, 0x80010100, 0xBF810000,
    ];

    // Draws a quad sampling the 8x8 RGBA8 texture (linear or 64KB_Z_X) into a new target; returns the target.
    private static ulong SampleInto(SceneRig rig, ScenePm4 pm4, ulong texture, uint tileMode)
    {
        var target = rig.ColorTarget(Side, Side);
        var state = new SceneState(Side, Side).ColorTarget(0, target, Side, Side);
        uint[] userData = [.. Descriptors.Texture(texture, Rgba8, Side, Side, tileMode: tileMode), .. Descriptors.Sampler(), SceneState.F(0), 0, 0, 0];
        rig.DrawMesh(pm4, state, TexturedQuad(), SampleL, userData);
        return target;
    }

    // The owed EOP clock (sampled at completion) makes the next WRITE_DATA's completion ride the open buffer, with GPU
    // labels on as well, so every row takes the completion-landed store (round 7).
    private static void OweClock(SceneRig rig, ScenePm4 pm4)
    {
        rig.Host.ClockSampling = EndOfPipeClockSampling.Completion;
        var clock = rig.Memory.Allocate(64, 0x100);
        pm4.Packet(0x49, 0x2Fu | (5u << 8), 3u << 29, (uint)clock, (uint)(clock >> 32), 0, 0, 0);
    }

    /// <summary>
    /// A kernel copy of one cached texture onto another of the same layout, recorded after a WRITE_DATA into every texel
    /// of the source. The host takes the copy as a texture copy (MetalRenderHost.TryInterceptKernelCopy): it brings the
    /// source up to date with guest memory under the cache lock and copies it on the GPU. That ran before the pass that
    /// lands owed stores for a dispatch (it consumes the dispatch first), and nothing else waited for the store over the
    /// source, so the destination took the bytes from before the store (round 9: 0xFF0000FF). A linear source is read in
    /// place (a window view); a 64KB_Z_X one is an image the cache owns, whose refresh is an upload under the lock: before
    /// the fix that upload read the bytes early (counted, TakeCompletionStoreEarlyUploads), and the destination kept the
    /// old bytes either way. Now the recorder lands the store over the copy's ranges before the host takes it
    /// (RenderRecorder.LandOwedStoresBeforeConsume), so no upload reads early.
    /// </summary>
    [Theory]
    [InlineData(false, true, false)]
    [InlineData(true, true, false)]
    [InlineData(true, false, false)]
    [InlineData(false, true, true)]
    [InlineData(true, true, true)]
    [InlineData(true, false, true)]
    public void AKernelCopyOfATextureCopiesTheStoreLandedBeforeIt(bool gpuLabels, bool labelsAtCommit, bool swizzled)
    {
        using var rig = CreateRig(gpuLabels, labelsAtCommit);
        if (rig is null) return;
        var tileMode = swizzled ? SwizzledTileMode : 0u;
        var bytes = swizzled ? SwizzledBytes : Side * Row;
        var words = (uint)(bytes / 4);
        var source = rig.Memory.Allocate(bytes, 0x10000);
        var destination = rig.Memory.Allocate(bytes, 0x10000);
        rig.Memory.Write(source, MemoryMarshal.AsBytes(TexelWords(Before).AsSpan()));
        rig.Memory.Write(destination, MemoryMarshal.AsBytes(TexelWords(Drawn).AsSpan()));
        var constants = rig.Memory.Upload<uint>([words, 0xFFFF]);
        var pm4 = new ScenePm4();
        _ = SampleInto(rig, pm4, source, tileMode);
        _ = SampleInto(rig, pm4, destination, tileMode);
        rig.Submit(pm4);
        _ = rig.Host.TakeKernelFillCounters();

        using var gate = new StoreGate(rig.Host);
        pm4 = new ScenePm4();
        Busy(rig, pm4);
        OweClock(rig, pm4);
        // Every texel: the 8 pitch rows of the linear texture, the first 256 bytes (the 8x8 Z-order block) of the swizzled one.
        WriteData(pm4, source, Enumerable.Repeat(Written, (int)((swizzled ? Row : Side * Row) / 4)).ToArray());
        rig.Dispatch(pm4, MaskedCopy,
            [.. Descriptors.Buffer(source, 4, words, 20), .. Descriptors.Buffer(destination, 4, words, 20),
                .. Descriptors.Buffer(constants, 4, 2, 20)], words / 64);
        pm4.Event(ScenePm4.EventCsPartialFlush);
        var fromSource = SampleInto(rig, pm4, source, tileMode);
        var fromDestination = SampleInto(rig, pm4, destination, tileMode);
        rig.Submit(pm4);

        var earlyUploads = rig.Host.TakeCompletionStoreEarlyUploads();
        Assert.Contains(" copy_kernels=1 ", rig.Host.TakeKernelFillCounters());
        AssertSolid(rig, fromSource, Written, $"source gpuLabels={gpuLabels} swizzled={swizzled}");
        AssertSolid(rig, fromDestination, Written, $"destination gpuLabels={gpuLabels} swizzled={swizzled}");
        AssertOrdered(rig, gate, gpuLabels: false);
        Assert.Equal(0L, earlyUploads);
    }

    /// <summary>
    /// A word copy between two buffers no image holds, recorded after a WRITE_DATA into its source; the destination
    /// already holds the source's words from before the store. The host's identical-copy check (RenderRecorder.TryConsume
    /// -> MetalRenderHost.TryCopyWordsOnHost) read the source on the CPU before the store landed, found the copy's result
    /// already there and left it out; the recorder now lands the store over the copy's ranges first
    /// (RenderRecorder.LandOwedStoresBeforeConsume).
    /// </summary>
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void AWordCopyCopiesTheStoreLandedIntoItsSource(bool gpuLabels, bool labelsAtCommit)
    {
        using var rig = CreateRig(gpuLabels, labelsAtCommit);
        if (rig is null) return;
        const uint words = 64;
        var source = rig.Memory.Upload<uint>(Enumerable.Repeat(Before, (int)words).ToArray());
        var destination = rig.Memory.Upload<uint>(Enumerable.Repeat(Before, (int)words).ToArray());
        var constants = rig.Memory.Upload<uint>([words, 0xFFFF]);
        CopyAfterStore(rig, source, destination, constants, words, source, Enumerable.Repeat(Written, (int)words).ToArray());

        AssertWords(rig, destination, words, Written, "destination");
    }

    /// <summary>
    /// The same copy, with the WRITE_DATA into its constants instead: the count goes from 32 words to 64, and the first
    /// 32 destination words already hold the source. The executor reads the count on the CPU to recognise the copy
    /// (RenderExecutor.TryReadFillWord, through MetalRenderHost.TryReadGuest), and the host's identical-copy check
    /// (SHARPEMU_METAL_V2_HOST_KERNEL_COPY=identical, the default) found the 32 words it was told of already there and
    /// left the copy out: the other 32 kept their old words. The read now waits for the store.
    /// </summary>
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void AWordCopyCopiesTheCountAStoreWroteIntoItsConstants(bool gpuLabels, bool labelsAtCommit)
    {
        using var rig = CreateRig(gpuLabels, labelsAtCommit);
        if (rig is null) return;
        const uint words = 64;
        var source = rig.Memory.Upload<uint>(Enumerable.Repeat(Written, (int)words).ToArray());
        var destination = rig.Memory.Upload<uint>(
            [.. Enumerable.Repeat(Written, (int)words / 2), .. Enumerable.Repeat(Drawn, (int)words / 2)]);
        var constants = rig.Memory.Upload<uint>([words / 2, 0xFFFF]);
        CopyAfterStore(rig, source, destination, constants, words, constants, [words]);

        AssertWords(rig, destination, words, Written, "destination");
    }

    private static void CopyAfterStore(SceneRig rig, ulong source, ulong destination, ulong constants, uint words, ulong stored, uint[] storedWords)
    {
        using var gate = new StoreGate(rig.Host);
        var pm4 = new ScenePm4();
        Busy(rig, pm4);
        OweClock(rig, pm4);
        WriteData(pm4, stored, storedWords);
        rig.Dispatch(pm4, MaskedCopy,
            [.. Descriptors.Buffer(source, 4, words, 20), .. Descriptors.Buffer(destination, 4, words, 20),
                .. Descriptors.Buffer(constants, 4, 2, 20)], 1);
        pm4.Event(ScenePm4.EventCsPartialFlush);
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        Assert.Equal(0, gate.LandedAtDeadline);
        Assert.Equal(0L, rig.Host.TakeCompletionStoreOrderFailures());
    }

    private static void AssertWords(SceneRig rig, ulong address, uint words, uint expected, string what)
    {
        var bytes = rig.Read(address, (int)(words * 4));
        for (var word = 0; word < words; word++)
        {
            var value = BitConverter.ToUInt32(bytes, word * 4);
            Assert.True(value == expected, $"{what} word {word}: 0x{value:X8}, expected 0x{expected:X8}");
        }
    }
}
