// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A compute dispatch whose written storage buffer covers a depth image's stencil plane, after a pass that wrote both
/// planes, then a pass that samples the depth and tests the stencil: the stencil plane alone goes out ahead of the write
/// and comes back after it (MetalImageCache.StencilPlaneAlone.cs), where both planes used to. The depth texels and the
/// stencil texels on the device, and both planes in guest memory, have to be the same with the switch on and off.
/// </summary>
public sealed class StencilPlaneAloneSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint BufferFormat = 20;

    private sealed record Outcome(float[] SampledDepth, byte[] TestedStencil, byte[] GuestDepth, byte[] GuestStencil,
        long AlonePublishes, long AloneReloads, long Refused);

    // Rectangles with their own depth and stencil, from the seed: every texel gets some pair, most get several over it.
    private static (int X0, int Y0, int X1, int Y1, float Z, byte Stencil)[] Pattern(int seed, uint width, uint height)
    {
        var random = new Random(seed);
        var rects = new (int, int, int, int, float, byte)[12];
        rects[0] = (0, 0, (int)width, (int)height, 0.5f, 0x11);
        for (var index = 1; index < rects.Length; index++)
        {
            var x0 = random.Next(0, (int)width - 1);
            var y0 = random.Next(0, (int)height - 1);
            rects[index] = (x0, y0, random.Next(x0 + 1, (int)width + 1), random.Next(y0 + 1, (int)height + 1),
                (float)random.Next(1, 1000) / 1024f, (byte)random.Next(1, 255));
        }

        return rects;
    }

    private Outcome Run(bool alone, uint width, uint height, int seed, bool compute)
    {
        using var rig = CreateRig()!;
        var cache = rig.Host.ImageCache;
        cache.StencilPlaneAlone = alone;
        var d = new DepthRig(rig, width, height, zFormat: 3, stencil: true);
        var guest = new byte[0x100000];
        Array.Fill(guest, (byte)0x5A);
        rig.Memory.Write(d.Stencil, guest);

        // One pass writes both planes: each rectangle replaces depth and stencil.
        foreach (var (x0, y0, x1, y1, z, stencil) in Pattern(seed, width, height))
        {
            var state = d.State().DepthControl(true, true, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Always);
            DepthSceneTests.SetStencil(state, new StencilFace(0, 3, 3, Ref: stencil));
            state.Context[Cx.CbTargetMask] = 0;
            d.Draw(state, d.Rect(z, 0, 0, 0, x0, y0, x1, y1));
        }

        _ = cache.TakeStencilAloneCounters();
        var publishesBefore = cache.StencilAlonePublishesForTest;
        var reloadsBefore = cache.StencilAloneReloadsForTest;
        if (compute)
        {
            // 64 threads add one each to the plane's first word: a written storage binding over the whole plane.
            var state = new SceneState(1, 1);
            state.Context.Clear();
            state.Uconfig.Clear();
            state.ComputeShader(rig.Program(ComputeScenePrograms.AtomicAdd), 64, 1, 1,
                Descriptors.Buffer(d.Stencil, 4, (uint)(width * height / 4), BufferFormat), true, false, false, 0, 0);
            state.Emit(d.Pm4).DispatchDirect(1, 1, 1);
            d.Pm4.Event(ScenePm4.EventCsPartialFlush);
        }

        // The pass after: samples the depth (a texture bind of the image) and tests every stencil bit.
        var depth = d.QueueDepthReadback();
        var stencilTexels = d.QueueStencilReadback();
        rig.Submit(d.Pm4);
        var sampled = depth();
        var tested = stencilTexels();
        var publishes = cache.StencilAlonePublishesForTest - publishesBefore;
        var reloads = cache.StencilAloneReloadsForTest - reloadsBefore;
        var refused = 0L;
        foreach (var reason in Enum.GetValues<MetalImageCache.StencilAloneRefusal>())
        {
            if (reason != MetalImageCache.StencilAloneRefusal.Count)
            {
                refused += cache.StencilAloneRefusedForTest(reason);
            }
        }

        var guestDepth = rig.Read(d.Depth, (int)(width * height * 4));
        var guestStencil = rig.Read(d.Stencil, (int)(width * height));
        Assert.Empty(rig.Fatals);
        return new Outcome(sampled, tested, guestDepth, guestStencil, publishes, reloads, refused);
    }

    // The texels the pattern left, with the atomics added to the first four bytes of the plane in guest (tiled) order:
    // what the stencil test has to read back is checked against the switch-off run instead, which reloads both planes.
    [Theory]
    [InlineData(32u, 32u, 1)]
    [InlineData(64u, 64u, 2)]
    [InlineData(128u, 64u, 3)]
    [InlineData(64u, 128u, 4)]
    [InlineData(256u, 256u, 5)]
    [InlineData(96u, 80u, 6)]
    public void AComputeWriteIntoTheStencilPlaneLeavesBothPlanesAsTheWholeRoundTripDoes(uint width, uint height, int seed)
    {
        using (var probe = CreateRig())
        {
            if (probe is null) return;
        }

        for (var attempt = 0; attempt < 4; attempt++)
        {
            var tried = seed * 16 + attempt;
            var off = Run(alone: false, width, height, tried, compute: true);
            var on = Run(alone: true, width, height, tried, compute: true);

            // The device's view: depth sampled through a texture, stencil tested bit by bit.
            Assert.Equal(off.SampledDepth, on.SampledDepth);
            Assert.Equal(off.TestedStencil, on.TestedStencil);
            // Guest memory after the readback published both.
            Assert.Equal(off.GuestDepth, on.GuestDepth);
            Assert.Equal(off.GuestStencil, on.GuestStencil);

            // The pattern is there (not two equally wrong answers): the first rectangle covers everything.
            Assert.DoesNotContain(on.SampledDepth, value => value <= 0f || value > 1f);
            Assert.Equal(64u + BitConverter.ToUInt32(Run(alone: true, width, height, tried, compute: false).GuestStencil, 0),
                BitConverter.ToUInt32(on.GuestStencil, 0));

            Assert.Equal(1L, on.AlonePublishes);
            Assert.True(on.AloneReloads >= 1, $"reloads={on.AloneReloads}");
            Assert.Equal(0L, off.AlonePublishes);
            Assert.Equal(0L, off.AloneReloads);
        }
    }

    // A read of the plane (here the host's) publishes the whole image as before: a stencil published alone would leave
    // the image owing it (the plane is not stale after a read), so every later read would publish it again.
    [Fact]
    public void AReadOfThePlanePublishesTheWholeImageOnce()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var cache = rig.Host.ImageCache;
        cache.StencilPlaneAlone = true;
        var d = new DepthRig(rig, 64, 64, zFormat: 3, stencil: true);
        var state = d.State().DepthControl(true, true, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Always);
        DepthSceneTests.SetStencil(state, new StencilFace(0, 3, 3, Ref: 0x3C));
        d.Draw(state, d.Full(0.25f, 0, 0, 0));
        rig.Submit(d.Pm4);
        var before = cache.StencilAlonePublishesForTest;
        var refusedBefore = cache.StencilAloneRefusedForTest(MetalImageCache.StencilAloneRefusal.Read);

        var first = rig.Read(d.Stencil, 64 * 64);
        var second = rig.Read(d.Stencil, 64 * 64);
        var depth = rig.Read<float>(d.Depth, 64 * 64);
        Assert.Empty(rig.Fatals);
        Assert.Equal(64 * 64, first.Count(value => value == 0x3C));
        Assert.Equal(first, second);
        Assert.All(depth, value => Assert.Equal(0.25f, value));
        Assert.Equal(before, cache.StencilAlonePublishesForTest);
        Assert.True(cache.StencilAloneRefusedForTest(MetalImageCache.StencilAloneRefusal.Read) > refusedBefore);
    }

    // Guest memory holds newer depth bytes too (a CPU store into the depth plane): the whole reload takes both planes, and
    // the stencil is not reloaded alone first only to be reloaded again.
    [Fact]
    public void ADepthPlaneTheCpuRewroteIsReloadedWholeWithTheStencil()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var cache = rig.Host.ImageCache;
        cache.StencilPlaneAlone = true;
        const uint Size = 64;
        var d = new DepthRig(rig, Size, Size, zFormat: 3, stencil: true);
        var state = d.State().DepthControl(true, true, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Always);
        DepthSceneTests.SetStencil(state, new StencilFace(0, 3, 3, Ref: 0x3C));
        var pass = new ScenePm4();
        rig.DrawMesh(pass, state, d.Full(0.25f, 0, 0, 0));
        rig.Submit(pass);
        // Published at this sync point; then the CPU rewrites the whole depth plane.
        var published = rig.Read(d.Depth, (int)(Size * Size * 4));
        var rewritten = new byte[published.Length];
        for (var index = 0; index < rewritten.Length; index += 4)
        {
            BitConverter.TryWriteBytes(rewritten.AsSpan(index), 0.75f);
        }

        rig.WriteGuest(d.Depth, rewritten);
        var reloadsBefore = cache.StencilAloneReloadsForTest;
        var dirtyBefore = cache.StencilAloneRefusedForTest(MetalImageCache.StencilAloneRefusal.CpuDirty);

        var pm4 = d.Pm4;
        var compute = new SceneState(1, 1);
        compute.Context.Clear();
        compute.Uconfig.Clear();
        compute.ComputeShader(rig.Program(ComputeScenePrograms.AtomicAdd), 64, 1, 1,
            Descriptors.Buffer(d.Stencil, 4, Size * Size / 4, BufferFormat), true, false, false, 0, 0);
        compute.Emit(pm4).DispatchDirect(1, 1, 1);
        pm4.Event(ScenePm4.EventCsPartialFlush);
        var depth = d.QueueDepthReadback();
        var stencil = d.QueueStencilReadback();
        rig.Submit(pm4);

        Assert.Empty(rig.Fatals);
        Assert.All(depth(), value => Assert.Equal(0.75f, value));
        var values = stencil();
        // The atomics added 64 to the plane's first word: one texel's byte becomes 0x7C, the rest keep the pass's 0x3C.
        Assert.Equal((int)(Size * Size) - 1, values.Count(value => value == 0x3C));
        Assert.Equal(1, values.Count(value => value == 0x7C));
        Assert.Equal(reloadsBefore, cache.StencilAloneReloadsForTest);
        Assert.True(cache.StencilAloneRefusedForTest(MetalImageCache.StencilAloneRefusal.CpuDirty) > dirtyBefore);
    }

    // Without the write, nothing moves alone: the plane is not stale and the pass after binds the texture as it is.
    [Fact]
    public void WithoutAWriteIntoThePlaneNothingMovesAlone()
    {
        using (var probe = CreateRig())
        {
            if (probe is null) return;
        }

        var on = Run(alone: true, 64, 64, 7, compute: false);
        Assert.Equal(0L, on.AlonePublishes);
        Assert.Equal(0L, on.AloneReloads);
    }
}
