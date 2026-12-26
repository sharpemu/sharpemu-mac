// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.VideoOut;
using Xunit;
using Native = SharpEmu.Gpu.Metal.MetalNative;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// How the presenter shows a flip that brings a generated frame (SHARPEMU_FRAME_INTERPOLATION): the generated one first,
/// the flip half an interval later, never a frame older than the one on screen, and no texture kept or let go too early.
/// </summary>
[Collection(MetalSystemUiCollection.Name)]
public sealed class MetalGeneratedFramePresentationTests : IDisposable
{
    private const uint Size = 16;
    private static readonly Lazy<nint> Device = new(Native.MTLCreateSystemDefaultDevice);
    private static readonly long Frame = Stopwatch.Frequency / 30;
    private readonly List<nint> _textures = [];
    private readonly (long Generated, long Shown, long Dropped) _before = MetalV2Presenter.GeneratedFrameCountsForTests;
    private long _now = Stopwatch.Frequency;

    public MetalGeneratedFramePresentationTests() => MetalV2Presenter.PromotionClock = () => _now;

    public void Dispose()
    {
        MetalV2Presenter.ShowPausedFrame(null);
        MetalV2Presenter.ResetFramesForTests();
        MetalV2Presenter.PromotionClock = Stopwatch.GetTimestamp;
        foreach (var texture in _textures) Native.SendVoid(texture, Native.Selector("release"));
    }

    private static bool HasDevice => OperatingSystem.IsMacOS() && Device.Value != 0;

    // One reference stays here, so a texture the presenter let go can still be asked for its count.
    private nint Texture()
    {
        var descriptor = Native.SendTextureDescriptor(
            Native.Class("MTLTextureDescriptor"), Native.Selector("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"),
            (nuint)MtlFormat.Bgra8Unorm, Size, Size, false);
        var texture = Native.Send(Device.Value, Native.Selector("newTextureWithDescriptor:"), descriptor);
        Assert.NotEqual(0, texture);
        _textures.Add(texture);
        return texture;
    }

    private static nint References(nint texture) => Native.Send(texture, Native.Selector("retainCount"));

    // A flip as the worker publishes it: the presenter takes a reference to each texture.
    private static void Publish(nint texture, nint generated = 0)
    {
        Native.Send(texture, Native.Selector("retain"));
        if (generated != 0) Native.Send(generated, Native.Selector("retain"));
        MetalV2Presenter.PublishGuestFrameForTests(texture, Size, Size, generated);
    }

    private (long Generated, long Shown, long Dropped) Counts()
    {
        var now = MetalV2Presenter.GeneratedFrameCountsForTests;
        return (now.Generated - _before.Generated, now.Shown - _before.Shown, now.Dropped - _before.Dropped);
    }

    [Fact]
    public void TheGeneratedFrameComesFirstAndTheFlipHalfAnIntervalLater()
    {
        if (!HasDevice) return;
        var (first, second, between) = (Texture(), Texture(), Texture());
        Publish(first);
        Assert.Equal(first, MetalV2Presenter.PresentedTextureForTests);

        _now += Frame;
        Publish(second, between);
        Assert.Equal(between, MetalV2Presenter.PresentedTextureForTests);
        Assert.True(MetalV2Presenter.IsFlipCopyHeld(second), "the held flip's texture was given back to the pool");
        Assert.Equal(1, References(first));

        _now += Frame / 2 - 1;
        MetalV2Presenter.AdoptPendingFrameForTests();
        Assert.Equal(between, MetalV2Presenter.PresentedTextureForTests);
        _now += 1;
        MetalV2Presenter.AdoptPendingFrameForTests();
        Assert.Equal(second, MetalV2Presenter.PresentedTextureForTests);
        Assert.False(MetalV2Presenter.IsFlipCopyHeld(between));
        Assert.Equal(1, References(between));
        Assert.Equal((1, 1, 0), Counts());
    }

    [Fact]
    public void AFlipThatIsStillHeldWhenTheNextOneComesIsNeverShownAfterIt()
    {
        if (!HasDevice) return;
        var (first, second, third) = (Texture(), Texture(), Texture());
        var (beforeSecond, beforeThird) = (Texture(), Texture());
        Publish(first);
        _now += Frame;
        Publish(second, beforeSecond);
        // The next flip comes a third of a frame later: the second one never got its turn.
        _now += Frame / 3;
        Publish(third, beforeThird);
        Assert.Equal(beforeThird, MetalV2Presenter.PresentedTextureForTests);
        Assert.Equal(1, References(second));
        Assert.False(MetalV2Presenter.IsFlipCopyHeld(second));
        _now += Frame;
        MetalV2Presenter.AdoptPendingFrameForTests();
        Assert.Equal(third, MetalV2Presenter.PresentedTextureForTests);
        Assert.Equal((2, 1, 1), Counts());
    }

    [Fact]
    public void AfterAPauseInTheFlipsTheRealFrameIsShownAtOnce()
    {
        if (!HasDevice) return;
        var (first, second, between) = (Texture(), Texture(), Texture());
        // The first flip of all, then one two seconds later: half of either wait is no time to hold a frame.
        Publish(first, between);
        Assert.Equal(first, MetalV2Presenter.PresentedTextureForTests);
        Assert.Equal(1, References(between));
        _now += 60 * Frame;
        Publish(second, between);
        Assert.Equal(second, MetalV2Presenter.PresentedTextureForTests);
        Assert.Equal(1, References(between));
        Assert.Equal((0, 0, 0), Counts());
    }

    [Fact]
    public void AHeldFlipWaitsWhileTheSystemMenuIsOpen()
    {
        if (!HasDevice) return;
        var (first, second, between) = (Texture(), Texture(), Texture());
        Publish(first);
        _now += Frame;
        Publish(second, between);
        MetalV2Presenter.ShowPausedFrame(new PausedFrame(new byte[16], 2, 2, false));
        _now += 10 * Frame;
        MetalV2Presenter.AdoptPendingFrameForTests();
        Assert.Equal(between, MetalV2Presenter.PresentedTextureForTests);
        MetalV2Presenter.ShowPausedFrame(null);
        MetalV2Presenter.AdoptPendingFrameForTests();
        Assert.Equal(second, MetalV2Presenter.PresentedTextureForTests);
        MetalV2Presenter.ResetFramesForTests();
        Assert.All(_textures, texture => Assert.Equal(1, References(texture)));
    }

    // The pool hands a generated frame a texture of its own, and never the flip's, which nobody holds yet.
    [Fact]
    public void TheGeneratedFrameNeverGetsTheFlipsTexture()
    {
        if (!HasDevice) return;
        var identity = new MtlTextureSwizzleChannels { Red = 2, Green = 3, Blue = 4, Alpha = 5 };
        for (var size = 8u; size < 8 + 3 * MetalFlipCopyPool.InterpolatingCapacity; size++)
        {
            // A new size each time: the pool is full after a few and takes back what is not in use.
            Assert.True(MetalFlipCopyPool.TryAcquire(Device.Value, MtlFormat.Bgra8Unorm, size, size, identity, out _, out var flip, out _));
            Assert.True(MetalFlipCopyPool.TryAcquireGenerated(Device.Value, MtlFormat.Bgra8Unorm, size, size, flip, out var generated));
            Assert.NotEqual(flip, generated);
            Assert.Equal(size, (uint)Native.Send(flip, Native.Selector("width")));
            Assert.Equal(size, (uint)Native.Send(generated, Native.Selector("width")));
        }
    }

    // With every other texture still read by the GPU, the flip's is the only one left to take back.
    [Fact]
    public void WithNoOtherTextureFreeThereIsNoGeneratedFrame()
    {
        if (!HasDevice) return;
        var identity = new MtlTextureSwizzleChannels { Red = 2, Green = 3, Blue = 4, Alpha = 5 };
        var queue = MetalQueue.Create(Device.Value);
        var reading = queue.NewCommandBuffer();
        try
        {
            const uint size = 200;
            for (var held = 0; held < MetalFlipCopyPool.InterpolatingCapacity - 1; held++)
            {
                Assert.True(MetalFlipCopyPool.TryAcquireGenerated(Device.Value, MtlFormat.Bgra8Unorm, size, size, 0, out var texture));
                MetalFlipCopyPool.NoteSampled(texture, reading);
            }

            Assert.True(MetalFlipCopyPool.TryAcquire(Device.Value, MtlFormat.Bgra8Unorm, size, size, identity, out _, out var flip, out _));
            Assert.False(MetalFlipCopyPool.TryAcquireGenerated(Device.Value, MtlFormat.Bgra8Unorm, size, size, flip, out _));
            Assert.Equal(size, (uint)Native.Send(flip, Native.Selector("width")));

            reading.Commit();
            reading.WaitUntilCompleted();
            Assert.True(MetalFlipCopyPool.TryAcquireGenerated(Device.Value, MtlFormat.Bgra8Unorm, size, size, flip, out var generated));
            Assert.NotEqual(flip, generated);
        }
        finally
        {
            queue.Release();
        }
    }
}
