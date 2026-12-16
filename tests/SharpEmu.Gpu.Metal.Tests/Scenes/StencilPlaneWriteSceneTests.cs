// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A GPU or command-processor write into a depth target's stencil plane while the depth image holds that plane. Upstream
/// keeps the plane as its own record in the page index (GuestImageCache.AssociateStencilRange), so the write finds it like
/// any image: InvalidateMemoryFromGpu publishes it first when the write covers part of it (PublishPartlyWrittenImages,
/// TryDownloadStencilToBuffer), then takes its GPU ownership away and marks it buffer-modified, and the next stencil bind
/// uploads the plane again (RefreshStencilPlane). Metal keeps the plane inside the depth texture, so the write has to find
/// the depth image through its stencil plane (MetalImageCache.StencilPlaneWrites.cs).
/// </summary>
public sealed class StencilPlaneWriteSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Size = 32;
    private const int Texels = (int)(Size * Size);
    private const uint BufferFormat = 20;
    private const byte Passed = 0x11;
    private const byte Written = 0x77;
    private const byte Guest = 0x5A;
    private const int PlaneBytes = 0x10000;

    private static void WriteData(ScenePm4 stream, ulong address, params uint[] words) =>
        stream.Packet(ScenePm4.OpWriteData, [1u << 8, (uint)address, (uint)(address >> 32), .. words]);

    // A stencil pass: every texel's stencil becomes `value`, nothing else is written.
    private static void FillStencil(DepthRig d, ScenePm4 pm4, byte value)
    {
        var state = d.State().DepthControl(false, false, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Always);
        DepthSceneTests.SetStencil(state, new StencilFace(0, 3, 3, Ref: value));
        state.Context[Cx.CbTargetMask] = 0;
        d.Rig.DrawMesh(pm4, state, d.Full(0.5f, 0, 0, 0));
    }

    // The write into the plane's first 16 bytes: a WRITE_DATA packet, or a compute shader's buffer atomic (64 threads add
    // one each to the plane's first word, which a written storage binding over the plane names).
    private static void WriteIntoPlane(SceneRig rig, ScenePm4 pm4, ulong plane, bool compute)
    {
        if (!compute)
        {
            var word = Written * 0x0101_0101u;
            WriteData(pm4, plane, word, word, word, word);
            return;
        }

        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(ComputeScenePrograms.AtomicAdd), 64, 1, 1,
            Descriptors.Buffer(plane, 4, 4, BufferFormat), true, false, false, 0, 0);
        state.Emit(pm4).DispatchDirect(1, 1, 1);
        pm4.Event(ScenePm4.EventCsPartialFlush);
    }

    private static DepthRig NewRig(SceneRig rig)
    {
        var d = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        var guest = new byte[PlaneBytes];
        Array.Fill(guest, Guest);
        rig.Memory.Write(d.Stencil, guest);
        return d;
    }

    // (a) The stencil pass's plane is still owed to guest memory when the write lands: it goes out before the write, so
    // the write's bytes are what guest memory holds after the next sync point, and the pass's stencil everywhere else.
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void AWriteIntoAPlaneAStencilPassStillOwesIsWhatGuestMemoryKeeps(bool compute, bool laterSubmission)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var cache = rig.Host.ImageCache;
        var d = NewRig(rig);
        FillStencil(d, d.Pm4, Passed);
        var pm4 = d.Pm4;
        if (laterSubmission)
        {
            rig.Submit(pm4);
            pm4 = new ScenePm4();
        }

        _ = cache.TakeStencilPlaneWritePublishes();
        _ = cache.TakeStencilPlaneWritesUnordered();
        WriteIntoPlane(rig, pm4, d.Stencil, compute);
        // A depth-only draw after the write: the depth image is GPU-written again and owes its depth plane.
        rig.DrawMesh(pm4, d.State().DepthControl(true, true, CompareFunc.Always), d.Full(0.25f, 0, 0, 1));
        rig.Submit(pm4);

        var depthValues = rig.Read<float>(d.Depth, Texels);
        var bytes = rig.Read(d.Stencil, PlaneBytes);
        Assert.Empty(rig.Fatals);
        Assert.Equal(0.25f, depthValues[0]);
        if (compute)
        {
            // The atomics added to the pass's stencil, not to the guest's older bytes.
            Assert.Equal(0x1111_1111u + 64, BitConverter.ToUInt32(bytes, 0));
            Assert.Equal(12, bytes.AsSpan(4, 12).Count(Passed));
        }
        else
        {
            Assert.Equal(16, bytes.AsSpan(0, 16).Count(Written));
        }

        Assert.Equal(Texels - 16, bytes.AsSpan(16).Count(Passed));
        Assert.Equal(1L, cache.TakeStencilPlaneWritePublishes());
        Assert.Equal(0L, cache.TakeStencilPlaneWritesUnordered());
    }

    // (b) A stencil test after the write reads the write's bytes: the plane in the texture went stale with the write.
    // The pass is in the same submission as the write, in an earlier one, or already published at a sync point.
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void AStencilTestAfterAWriteIntoThePlaneReadsTheWrite(int passBefore)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = NewRig(rig);
        if (passBefore == 0)
        {
            FillStencil(d, d.Pm4, Passed);
        }
        else
        {
            var pass = new ScenePm4();
            FillStencil(d, pass, Passed);
            rig.Submit(pass);
            if (passBefore == 2)
            {
                _ = rig.Read<float>(d.Depth, 1);
            }
        }

        WriteIntoPlane(rig, d.Pm4, d.Stencil, compute: false);
        var stencil = d.QueueStencilReadback();
        rig.Submit(d.Pm4);

        var values = stencil();
        Assert.Empty(rig.Fatals);
        var histogram = string.Join(' ', values.GroupBy(value => value).Select(group => $"{group.Key:X2}x{group.Count()}"));
        Assert.True(values.Count(value => value == Written) == 16, histogram);
        Assert.Equal(Texels - 16, values.Count(value => value == Passed));
    }

    // The pending stencil cannot be published before the write (its writeback records nothing): it is dropped, counted,
    // and no writeback puts it over the write later.
    [Fact]
    public void AWriteIntoAPlaneWhosePublishRecordsNothingDropsThePendingStencil()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var cache = rig.Host.ImageCache;
        var d = NewRig(rig);
        FillStencil(d, d.Pm4, Passed);
        rig.Submit(d.Pm4);
        _ = cache.TakeStencilPlaneWritePublishesFailed();
        _ = cache.TakeStencilPlaneWritePublishes();

        cache.RefuseWritebackForTest = image => image.Description.Data.Address == d.Depth;
        var pm4 = new ScenePm4();
        WriteIntoPlane(rig, pm4, d.Stencil, compute: false);
        rig.Submit(pm4);
        cache.RefuseWritebackForTest = null;

        // The depth image is still GPU-written (its writeback went out only now): the depth plane, not the dropped stencil.
        _ = rig.Read<float>(d.Depth, Texels);
        var bytes = rig.Read(d.Stencil, PlaneBytes);
        Assert.Empty(rig.Fatals);
        Assert.Equal(16, bytes.AsSpan(0, 16).Count(Written));
        Assert.Equal(0, bytes.AsSpan(16).Count(Passed));
        Assert.Equal(1L, cache.TakeStencilPlaneWritePublishesFailed());
        Assert.Equal(0L, cache.TakeStencilPlaneWritePublishes());
    }

    // (c) Nothing owed: the pass's stencil already went out at a sync point. The write is not published over, no
    // writeback is counted for it, and a depth-only bind after it does not put the older stencil back.
    [Fact]
    public void AWriteIntoAPlaneNothingOwesIsLeftAlone()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var cache = rig.Host.ImageCache;
        var d = NewRig(rig);
        FillStencil(d, d.Pm4, Passed);
        rig.Submit(d.Pm4);
        _ = rig.Read<float>(d.Depth, 1);
        Assert.Equal(Texels, rig.Read(d.Stencil, PlaneBytes).Count(Passed));

        _ = cache.TakeStencilPlaneWritePublishes();
        _ = cache.TakeStencilPlaneWritesUnordered();
        _ = cache.TakeStencilPlanesOverwritten();
        var pm4 = new ScenePm4();
        WriteIntoPlane(rig, pm4, d.Stencil, compute: false);
        rig.DrawMesh(pm4, d.State().DepthControl(true, true, CompareFunc.Always), d.Full(0.25f, 0, 0, 1));
        rig.Submit(pm4);

        var depthValues = rig.Read<float>(d.Depth, Texels);
        var bytes = rig.Read(d.Stencil, PlaneBytes);
        Assert.Empty(rig.Fatals);
        Assert.Equal(0.25f, depthValues[0]);
        Assert.Equal(16, bytes.AsSpan(0, 16).Count(Written));
        Assert.Equal(Texels - 16, bytes.AsSpan(16).Count(Passed));
        Assert.Equal(0L, cache.TakeStencilPlaneWritePublishes());
        Assert.Equal(0L, cache.TakeStencilPlaneWritesUnordered());
        Assert.Equal(1L, cache.TakeStencilPlanesOverwritten());
    }
}
