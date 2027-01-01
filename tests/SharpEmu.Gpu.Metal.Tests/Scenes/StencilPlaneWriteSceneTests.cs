// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.GpuCommands;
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
    private static void FillStencil(DepthRig d, ScenePm4 pm4, byte value) => FillStencil(d, pm4, value, d.Depth);

    // The same pass through another depth image at `depth` whose stencil plane is d's.
    private static void FillStencil(DepthRig d, ScenePm4 pm4, byte value, ulong depth)
    {
        var state = DepthState(d, depth).DepthControl(false, false, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Always);
        DepthSceneTests.SetStencil(state, new StencilFace(0, 3, 3, Ref: value));
        state.Context[Cx.CbTargetMask] = 0;
        d.Rig.DrawMesh(pm4, state, d.Full(0.5f, 0, 0, 0));
    }

    private static SceneState DepthState(DepthRig d, ulong depth) =>
        new SceneState(Size, Size).ColorTarget(0, d.Color, Size, Size).DepthTarget(depth, Size, Size, d.ZFormat, d.Stencil);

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

    private SceneRig? CreateRig(bool gpuLabels)
    {
        var rig = CreateRig();
        if (rig is not null)
        {
            rig.Host.GpuTimedLabels = gpuLabels;
        }

        return rig;
    }

    private static DepthRig NewRig(SceneRig rig)
    {
        var d = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        var guest = new byte[PlaneBytes];
        Array.Fill(guest, Guest);
        rig.Memory.Write(d.Stencil, guest);
        return d;
    }

    // A fill of every byte of a plane a stencil pass still owes: the pass's stencil is gone, so it is not written back
    // first, and the next stencil test reads the fill. A fill of half of its texels leaves the others to the pass.
    [Theory]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    public void AFillOfAPlaneAStencilPassStillOwesReplacesIt(bool whole, bool laterSubmission)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.ImageCache.ReplacedRunsEnabled = true;
        var d = NewRig(rig);
        FillStencil(d, d.Pm4, Passed);
        var pm4 = d.Pm4;
        if (laterSubmission)
        {
            rig.Submit(pm4);
            pm4 = new ScenePm4();
        }

        var size = whole ? PlaneBytes : Texels / 2;
        // DMA_DATA with a data source: a fill.
        pm4.Packet(0x50, 2u << 29, Written * 0x0101_0101u, 0u, (uint)d.Stencil, (uint)(d.Stencil >> 32), (uint)size);
        // Red where the stencil is the fill's.
        var test = DepthState(d, d.Depth).DepthControl(false, false, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Equal);
        DepthSceneTests.SetStencil(test, new StencilFace(0, 0, 0, Ref: Written));
        rig.DrawMesh(pm4, test, d.Full(0.5f, 1, 0, 0));
        rig.Submit(pm4);

        var plane = rig.Read(d.Stencil, PlaneBytes);
        var colour = rig.ReadImage<uint>(d.Color, Size, Size);
        Assert.Empty(rig.Fatals);
        Assert.All(plane[..size], value => Assert.Equal(Written, value));
        Assert.Equal(whole ? 0 : Texels - size, plane.AsSpan(size).Count(Passed));
        Assert.Equal(whole ? 1 : 0, rig.Host.ImageCache.ReplacedRuns.Planes);
        Assert.Equal(whole ? Texels : Texels / 2, colour.Count(value => (value & 0xFF) == 0xFF));
    }

    // (a) The stencil pass's plane is still owed to guest memory when the write lands: it goes out before the write, so
    // the write's bytes are what guest memory holds after the next sync point, and the pass's stencil everywhere else.
    // gpuLabels false: the command processor's store is not encoded on the GPU but stored by the CPU when the submission
    // completes (MetalCommandStream.RecordCommandProcessorWrite's completion path: GPU labels off, an ordered write while
    // earlier host labels are owed, no window, no staging), the path the frame-overlap probe and SHARPEMU_METAL_V2_GPU_LABELS=0
    // take.
    [Theory]
    [InlineData(false, false, true)]
    [InlineData(false, true, true)]
    [InlineData(true, false, true)]
    [InlineData(true, true, true)]
    [InlineData(false, false, false)]
    [InlineData(false, true, false)]
    [InlineData(true, false, false)]
    [InlineData(true, true, false)]
    public void AWriteIntoAPlaneAStencilPassStillOwesIsWhatGuestMemoryKeeps(bool compute, bool laterSubmission, bool gpuLabels)
    {
        using var rig = CreateRig(gpuLabels);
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
    [InlineData(0, true)]
    [InlineData(1, true)]
    [InlineData(2, true)]
    [InlineData(0, false)]
    [InlineData(1, false)]
    [InlineData(2, false)]
    public void AStencilTestAfterAWriteIntoThePlaneReadsTheWrite(int passBefore, bool gpuLabels)
    {
        using var rig = CreateRig(gpuLabels);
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

    // (b) with GPU labels off and the CPU's store held back until a later submission has finished on the GPU: the order in
    // which (b) without a gate failed about half the time. The write marks the plane stale when it is recorded, and the
    // stencil test's bind reloads it from guest memory; the store lands only when the write's submission completes, so the
    // reload has to wait for that completion (MetalRenderHost.LandCompletionStores). Without the wait the gate opens only
    // once the readback's submission has finished, so the reload reads the published pass (Passed everywhere).
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStencilTestReadsAWriteTheCpuLandsAfterTheBindWasRecorded(bool laterSubmission)
    {
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        var host = rig.Host;
        var d = NewRig(rig);
        if (laterSubmission)
        {
            var pass = new ScenePm4();
            FillStencil(d, pass, Passed);
            rig.Submit(pass);
        }
        else
        {
            FillStencil(d, d.Pm4, Passed);
        }

        using var bindWaits = new ManualResetEventSlim();
        var landedAtDeadline = 0;
        host.CompletionStoreWaitForTest = bindWaits.Set;
        host.CompletionStoreLandingForTest = () =>
        {
            // Until the bind waits for this store, or a submission after this one has finished on the GPU.
            var completed = host.Completions.SignaledValue;
            var deadline = Environment.TickCount64 + 10_000;
            while (!bindWaits.Wait(1) && host.Completions.SignaledValue <= completed)
            {
                if (Environment.TickCount64 > deadline)
                {
                    Interlocked.Increment(ref landedAtDeadline);
                    return;
                }
            }
        };
        _ = host.TakeCompletionStoreWaits();

        WriteIntoPlane(rig, d.Pm4, d.Stencil, compute: false);
        var stencil = d.QueueStencilReadback();
        rig.Submit(d.Pm4);

        var values = stencil();
        host.CompletionStoreLandingForTest = null;
        host.CompletionStoreWaitForTest = null;
        Assert.Empty(rig.Fatals);
        var histogram = string.Join(' ', values.GroupBy(value => value).Select(group => $"{group.Key:X2}x{group.Count()}"));
        Assert.True(values.Count(value => value == Written) == 16, histogram);
        Assert.Equal(Texels - 16, values.Count(value => value == Passed));
        Assert.True(host.TakeCompletionStoreWaits() >= 1);
        Assert.Equal(0, landedAtDeadline);
    }

    // The pending stencil cannot be published before the write (its writeback records nothing): it is dropped, counted,
    // and no writeback puts it over the write later.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AWriteIntoAPlaneWhosePublishRecordsNothingDropsThePendingStencil(bool gpuLabels)
    {
        using var rig = CreateRig(gpuLabels);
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
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AWriteIntoAPlaneNothingOwesIsLeftAlone(bool gpuLabels)
    {
        using var rig = CreateRig(gpuLabels);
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

    // Two depth images whose stencil planes are the same bytes (upstream: one plane record, AssociateStencilRange
    // re-associates it with the depth image that binds it, so only the newest pass's stencil is ever owed). Each runs a
    // stencil pass, the second one last; then a write covers part of the plane. The bytes the write does not cover are the
    // newer pass's, whichever of the two images the cache lists first.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TwoDepthImagesOverOnePlaneLeaveTheNewerPassesStencilAroundAWrite(bool otherFirst)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = NewRig(rig);
        var other = rig.Memory.Allocate(0x100000, 0x10000);
        var (first, second) = otherFirst ? (other, d.Depth) : (d.Depth, other);
        const byte Newer = 0x33;
        // The image made first writes last: neither creation order nor the order the cache lists them is GPU order.
        FillStencil(d, d.Pm4, Passed, first);
        FillStencil(d, d.Pm4, 0x22, second);
        FillStencil(d, d.Pm4, Newer, first);
        WriteIntoPlane(rig, d.Pm4, d.Stencil, compute: false);
        rig.Submit(d.Pm4);

        _ = rig.Read<float>(d.Depth, 1);
        _ = rig.Read<float>(other, 1);
        var bytes = rig.Read(d.Stencil, PlaneBytes);
        Assert.Empty(rig.Fatals);
        Assert.Equal(16, bytes.AsSpan(0, 16).Count(Written));
        Assert.Equal(Texels - 16, bytes.AsSpan(16, Texels - 16).Count(Newer));
    }

    // The older pass's image binds its plane again after the other image's pass: a stencil test there reads the newer
    // stencil (upstream refreshes the re-associated plane record), whether that pass was published at a sync point or not.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADepthImageReadsTheStencilAnotherImageWroteIntoTheSamePlane(bool syncBetween)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = NewRig(rig);
        var other = rig.Memory.Allocate(0x100000, 0x10000);
        const byte Newer = 0x22;
        var first = new ScenePm4();
        FillStencil(d, first, Passed);
        rig.Submit(first);
        if (syncBetween)
        {
            _ = rig.Read<float>(d.Depth, 1);
        }

        var pm4 = new ScenePm4();
        FillStencil(d, pm4, Newer, other);
        rig.Submit(pm4);
        var stencil = d.QueueStencilReadback();
        rig.Submit(d.Pm4);

        var values = stencil();
        Assert.Empty(rig.Fatals);
        var histogram = string.Join(' ', values.GroupBy(value => value).Select(group => $"{group.Key:X2}x{group.Count()}"));
        Assert.True(values.Count(value => value == Newer) == Texels, histogram);
    }

    // The guest unmaps the plane while the depth image still owes it (upstream drops the plane's record at Unregister):
    // whatever is mapped there next is not overwritten by the old stencil when the depth image is written back.
    [Fact]
    public void AnUnmappedPlaneIsNotWrittenBackIntoTheMemoryMappedThereNext()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var cache = rig.Host.ImageCache;
        var d = NewRig(rig);
        FillStencil(d, d.Pm4, Passed);
        // A depth draw too: the depth image still owes its depth plane after the unmap, so a writeback follows.
        rig.DrawMesh(d.Pm4, d.State().DepthControl(true, true, CompareFunc.Always), d.Full(0.25f, 0, 0, 1));
        rig.Submit(d.Pm4);

        const byte Remapped = 0x33;
        ((SharpEmu.HLE.GpuMemory.IGuestImageStore)cache).Unregister(d.Stencil, PlaneBytes);
        var remapped = new byte[PlaneBytes];
        Array.Fill(remapped, Remapped);
        rig.Memory.Write(d.Stencil, remapped);

        var depthValues = rig.Read<float>(d.Depth, Texels);
        Assert.Empty(rig.Fatals);
        Assert.Equal(0.25f, depthValues[0]);
        Assert.Equal(PlaneBytes, rig.Memory.ReadRaw(d.Stencil, PlaneBytes).Count(Remapped));
    }

    // A managed guest store into a plane the depth image still owes (upstream: the plane's record is watched like any
    // image, and a CPU write makes it CPU-dirty, so the next stencil bind uploads it): the pass's stencil reaches guest memory
    // before the store lands (as every GPU-written image does, MetalImageCache.CpuStores.cs), the store's bytes are what a
    // stencil test reads next, and no writeback puts the pass's stencil back over them.
    [Fact]
    public void AGuestStoreIntoAPlaneKeepsTheStoreAndThePassesStencilAroundIt()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var store = (SharpEmu.HLE.GpuMemory.IGuestImageStore)rig.Host.ImageCache;
        rig.Host.ImageCache.StorePublishTakeTimeoutMilliseconds = 2000;
        var d = NewRig(rig);
        var pass = new ScenePm4();
        FillStencil(d, pass, Passed);
        rig.Submit(pass);

        store.MarkPreciseCpuWrite(d.Stencil, 16);
        var written = new byte[16];
        Array.Fill(written, Written);
        rig.Memory.Write(d.Stencil, written);
        store.MarkCpuWriteLanded(d.Stencil, 16);

        var stencil = d.QueueStencilReadback();
        rig.Submit(d.Pm4);
        var values = stencil();
        _ = rig.Read<float>(d.Depth, 1);
        var bytes = rig.Memory.ReadRaw(d.Stencil, PlaneBytes);
        Assert.Empty(rig.Fatals);
        var histogram = string.Join(' ', values.GroupBy(value => value).Select(group => $"{group.Key:X2}x{group.Count()}"));
        Assert.True(values.Count(value => value == Written) == 16, histogram);
        Assert.Equal(Texels - 16, values.Count(value => value == Passed));
        Assert.Equal(16, bytes.AsSpan(0, 16).Count(Written));
        Assert.Equal(Texels - 16, bytes.AsSpan(16, Texels - 16).Count(Passed));
    }

    // A posted word copy into a plane, taken as a host store on an idle GPU (MetalRenderHost.PostedWordCopy.cs): while the
    // depth image owes the plane the store is refused (left to its dispatch, which publishes first) and no byte changes;
    // once nothing is owed it is stored, and a stencil test after it reads the stored bytes.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void APostedWordCopyIntoAPlaneIsStoredOnlyWhenNothingIsOwedAndIsReadByTheNextStencilTest(bool owed)
    {
        var saved = MetalRenderHost.PostedWordCopyHostStore;
        MetalRenderHost.PostedWordCopyHostStore = true;
        try
        {
            using var rig = CreateRig();
            if (rig is null) return;
            var d = NewRig(rig);
            var word = Written * 0x0101_0101u;
            var source = rig.Memory.Upload<uint>([word, word, word, word]);
            var pass = new ScenePm4();
            FillStencil(d, pass, Passed);
            rig.Submit(pass);
            if (!owed)
            {
                _ = rig.Read<float>(d.Depth, 1);
            }

            rig.Drain();
            var stored = ((IRenderHost)rig.Host).TryPostWordCopy(d.Stencil, source, 4, 4);
            var raw = rig.Memory.ReadRaw(d.Stencil, 16);
            var stencil = d.QueueStencilReadback();
            rig.Submit(d.Pm4);
            var values = stencil();
            var bytes = rig.Read(d.Stencil, PlaneBytes);
            Assert.Empty(rig.Fatals);
            var expected = stored ? 16 : 0;
            Assert.Equal(expected, raw.Count(Written));
            var histogram = string.Join(' ', values.GroupBy(value => value).Select(group => $"{group.Key:X2}x{group.Count()}"));
            Assert.True(values.Count(value => value == Written) == expected, histogram);
            Assert.True(values.Count(value => value == Passed) == Texels - expected, histogram);
            Assert.Equal(expected, bytes.AsSpan(0, 16).Count(Written));
            Assert.Equal(Texels - expected, bytes.AsSpan(0, Texels).Count(Passed));
            Assert.Equal(!owed, stored);
        }
        finally
        {
            MetalRenderHost.PostedWordCopyHostStore = saved;
        }
    }

    // An end-of-pipe label (RELEASE_MEM) into a plane the depth image still owes: the stencil goes out ahead of the label
    // (MetalCommandStream's label copy, the CPU store at completion with GPU labels off), so guest memory keeps the label
    // and the pass's stencil around it, and the next stencil test reads both.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnEndOfPipeLabelIntoAnOwedPlaneLandsAfterThePassesStencil(bool gpuLabels)
    {
        using var rig = CreateRig(gpuLabels);
        if (rig is null) return;
        var d = NewRig(rig);
        var pass = new ScenePm4();
        FillStencil(d, pass, Passed);
        rig.Submit(pass);
        rig.Drain();

        rig.Host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write32, 1, d.Stencil, Written * 0x0101_0101u));
        rig.Host.FlushAndWaitForGpu();
        rig.Drain();
        var stencil = d.QueueStencilReadback();
        rig.Submit(d.Pm4);
        var values = stencil();
        _ = rig.Read<float>(d.Depth, 1);
        var bytes = rig.Read(d.Stencil, PlaneBytes);
        Assert.Empty(rig.Fatals);
        Assert.Equal(4, bytes.AsSpan(0, 4).Count(Written));
        Assert.Equal(Texels - 4, bytes.AsSpan(4, Texels - 4).Count(Passed));
        var histogram = string.Join(' ', values.GroupBy(value => value).Select(group => $"{group.Key:X2}x{group.Count()}"));
        Assert.True(values.Count(value => value == Written) == 4, histogram);
        Assert.True(values.Count(value => value == Passed) == Texels - 4, histogram);
    }

    // A synchronized read of a plane the depth image still owes, with nothing read from the depth plane first: the read
    // publishes the pass's stencil (upstream's plane record is in the page index, GuestImageCache.Overlap.cs
    // AssociateStencilRange, so PublishImagesUnderRead finds it). MetalImageCache.MayOwn named the page index only, and the
    // read took guest memory's older bytes. The stencil stays owed after the read: a later stencil test still reads it.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AReadOfAPlaneTheDepthImageOwesPublishesThePassesStencil(bool laterSubmission)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var d = NewRig(rig);
        var pass = new ScenePm4();
        FillStencil(d, pass, Passed);
        rig.Submit(pass);
        if (laterSubmission)
        {
            rig.Drain();
        }

        Assert.True(rig.Host.ImageCache.MayOwn(d.Stencil, 16));
        var bytes = rig.Read(d.Stencil, PlaneBytes);
        var stencil = d.QueueStencilReadback();
        rig.Submit(d.Pm4);
        var values = stencil();
        Assert.Empty(rig.Fatals);
        Assert.Equal(Texels, bytes.AsSpan(0, Texels).Count(Passed));
        var histogram = string.Join(' ', values.GroupBy(value => value).Select(group => $"{group.Key:X2}x{group.Count()}"));
        Assert.True(values.Count(value => value == Passed) == Texels, histogram);
    }

    // One 64-thread group; thread t copies record t of the V# in s[0:3] to record t of the one in s[4:7].
    private static readonly uint[] CopyWords =
    [
        0xE0302000, 0x80000100,    // buffer_load_dword v1, v0, s[0:3], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xE0702000, 0x80010100,    // buffer_store_dword v1, v0, s[4:7], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    // A shader reads the plane through a read-only buffer binding while nothing owes it, twice, so that the binding is
    // answered from the one before it (MetalReadBindingMemoV2; ranges: false, MetalReadBindingMemo). A stencil pass then
    // makes the depth image owe the plane: no image is added and none newly goes GPU-modified, which is all the memos
    // looked at, and the next read took guest memory's bytes from before the pass.
    [Theory]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    public void AShaderReadsThePassesStencilThroughABindingItMadeBeforeThePass(bool ranges, bool laterSubmission)
    {
        const byte second = 0x33;
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.ReadBindingMemoRanges = ranges;
        var d = NewRig(rig);
        var output = rig.Memory.Allocate(4 * 0x100, 0x10000);
        var pm4 = new ScenePm4();
        void Next()
        {
            if (!laterSubmission) return;
            rig.Submit(pm4);
            pm4 = new ScenePm4();
        }

        void Copy(uint slot)
        {
            pm4.Event(ScenePm4.EventCsPartialFlush);
            rig.Dispatch(pm4, CopyWords,
                [.. Descriptors.Buffer(d.Stencil, 4, 64), .. Descriptors.Buffer(output + slot * 0x100, 4, 64)], 1);
            pm4.Event(ScenePm4.EventCsPartialFlush);
        }

        FillStencil(d, pm4, Passed);
        WriteData(pm4, d.Stencil, [.. Enumerable.Repeat(Written * 0x0101_0101u, 64)]);
        Next();
        Copy(0);
        Copy(1);
        Next();
        FillStencil(d, pm4, second);
        Next();
        Copy(2);
        rig.Submit(pm4);
        var words = rig.Read<uint>(output, 3 * 64);
        Assert.Empty(rig.Fatals);
        Assert.All(words[..128], word => Assert.Equal(Written * 0x0101_0101u, word));
        Assert.All(words[128..], word => Assert.Equal(second * 0x0101_0101u, word));
    }

    // The binding is older than the depth image: a pass that adds the image moves what the memo asks its page owners by, and
    // the plane, which lies in pages no image is listed for, has to be asked for then too.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AShaderReadsThePassesStencilThroughABindingOlderThanTheDepthImage(bool ranges)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.ReadBindingMemoRanges = ranges;
        var d = NewRig(rig);
        var output = rig.Memory.Allocate(4 * 0x100, 0x10000);
        var pm4 = new ScenePm4();
        void Copy(uint slot)
        {
            pm4.Event(ScenePm4.EventCsPartialFlush);
            rig.Dispatch(pm4, CopyWords,
                [.. Descriptors.Buffer(d.Stencil, 4, 64), .. Descriptors.Buffer(output + slot * 0x100, 4, 64)], 1);
            pm4.Event(ScenePm4.EventCsPartialFlush);
        }

        Copy(0);
        Copy(1);
        FillStencil(d, pm4, Passed);
        Copy(2);
        rig.Submit(pm4);
        var words = rig.Read<uint>(output, 3 * 64);
        Assert.Empty(rig.Fatals);
        Assert.All(words[..128], word => Assert.Equal(Guest * 0x0101_0101u, word));
        Assert.All(words[128..], word => Assert.Equal(Passed * 0x0101_0101u, word));
    }
}
