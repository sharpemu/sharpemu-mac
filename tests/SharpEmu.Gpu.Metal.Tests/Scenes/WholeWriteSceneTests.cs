// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The image-cache notes the shared engine gives about a compute fill or bounded word copy it left to run as a dispatch
/// (upstream #1210/#1240, IRenderHost.NoteWholeWrite and NoteGpuWordCopy; MetalImageCache.WholeWrites.cs): a GPU-written
/// image entirely inside a whole write takes the dispatch's bytes instead of publishing its own over them, and a GPU
/// word copy over HTile words ends a masked HTILE depth clear recorded there.
/// </summary>
public sealed class WholeWriteSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Width = 64;
    private const uint Height = 4;

    private static ulong DrawTarget(SceneRig rig)
    {
        var target = rig.ColorTarget(Width, Height);
        var state = new SceneState(Width, Height).ColorTarget(0, target, Width, Height);
        var pm4 = new ScenePm4();
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, 1f, 0f, 1f, 0f));
        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        return target;
    }

    [Fact]
    public void AnImageInsideAWholeWriteTakesTheWrittenBytes()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var target = DrawTarget(rig);
        var size = SceneDraws.LinearPitchBytes(Width, 4) * Height;
        Assert.True(rig.Host.ImageCache.HasGpuModifiedImageBytes(target, size));

        // The dispatch's bytes, as its kernel stores them; the note comes before it runs.
        rig.Host.NoteWholeWrite(target - 256, size + 512);
        Assert.Equal(1, rig.Host.ImageCache.WholeWriteTakes);
        Assert.False(rig.Host.ImageCache.HasGpuModifiedImageBytes(target, size));
        var written = new byte[size];
        Array.Fill(written, (byte)0x5a);
        rig.Memory.Write(target, written);

        // A synchronised read would have retiled the drawn texels over the dispatch's bytes.
        Assert.Equal(new byte[] { 0x5a, 0x5a, 0x5a, 0x5a }, rig.ReadImage(target, Width, Height)[..4]);
    }

    [Fact]
    public void AnImageTheWholeWriteCoversInPartKeepsItsContents()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var target = DrawTarget(rig);
        var size = SceneDraws.LinearPitchBytes(Width, 4) * Height;
        rig.Host.NoteWholeWrite(target, size / 2);
        Assert.Equal(0, rig.Host.ImageCache.WholeWriteTakes);
        Assert.True(rig.Host.ImageCache.HasGpuModifiedImageBytes(target, size));
        Assert.Equal(new byte[] { 0xff, 0x00, 0xff, 0x00 }, rig.ReadImage(target, Width, Height)[..4]);
    }

    [Fact]
    public void AGpuWordCopyOverHtileWordsEndsAMaskedDepthClear()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var htile = rig.Memory.Allocate(0x1000, 0x1000);
        rig.Host.NoteMaskedHtileDepthClear(htile, 0x1000, 0.25f);
        Assert.Equal(1, rig.Host.ImageCache.MaskedHtileDepthClearCount);

        // A copy elsewhere leaves it; one over its words ends it.
        rig.Host.NoteGpuWordCopy(htile + 0x1000, 64);
        Assert.Equal(1, rig.Host.ImageCache.MaskedHtileDepthClearCount);
        rig.Host.NoteGpuWordCopy(htile + 0x200, 16);
        Assert.Equal(0, rig.Host.ImageCache.MaskedHtileDepthClearCount);
    }
}
