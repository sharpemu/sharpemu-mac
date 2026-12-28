// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

// A flip with a generated frame (MetalRenderHost.FrameInterpolation.cs) is shown in two steps. When video-out lets the flip
// reach the display, the generated frame goes on screen and the guest is told its flip did; the flip itself follows half a
// frame later, from its copy, which the guest cannot write. If the next flip is due first, the held one is dropped: the
// frames on screen never go back in time.
internal static partial class MetalV2Presenter
{
    private readonly record struct HeldFrame(nint Texture, uint Width, uint Height, bool IsHdr, long DueAt);

    private static HeldFrame? _heldFrame;
    private static long _previousPromotion;
    private static long _generatedFramesShown;
    private static long _heldFramesShown;
    private static long _heldFramesDropped;

    // Caller holds the frame gate, and hands over its references to the frame's textures.
    private static void ShowPromotedLocked(in PendingFrame frame)
    {
        var now = PromotionClock();
        var hold = frame.Generated == 0
            ? 0
            : MetalInterpolationCadence.HoldFor(
                _previousPromotion == 0 ? 0 : now - _previousPromotion, System.Diagnostics.Stopwatch.Frequency);
        _previousPromotion = now;
        DropHeldFrameLocked();
        if (hold > 0)
        {
            ShowFrameLocked(frame.Generated, frame.Width, frame.Height, frame.IsHdr);
            _heldFrame = new HeldFrame(frame.Texture, frame.Width, frame.Height, frame.IsHdr, now + hold);
            Interlocked.Increment(ref _generatedFramesShown);
            SignalFlipPacer();
            return;
        }

        if (frame.Generated != 0)
        {
            MetalNative.SendVoid(frame.Generated, MetalNative.Selector("release"));
        }

        ShowFrameLocked(frame.Texture, frame.Width, frame.Height, frame.IsHdr);
    }

    // Caller holds the frame gate. While the system menu shows its paused frame, the held one waits as the flips do.
    private static void ShowHeldFrameIfDueLocked()
    {
        if (_heldFrame is not { } held || Volatile.Read(ref _pausedFrame) is not null || PromotionClock() < held.DueAt)
        {
            return;
        }

        _heldFrame = null;
        ShowFrameLocked(held.Texture, held.Width, held.Height, held.IsHdr);
        Interlocked.Increment(ref _heldFramesShown);
    }

    private static void DropHeldFrameLocked()
    {
        if (_heldFrame is not { } held)
        {
            return;
        }

        _heldFrame = null;
        MetalNative.SendVoid(held.Texture, MetalNative.Selector("release"));
        Interlocked.Increment(ref _heldFramesDropped);
    }

    // Caller holds the frame gate: the window thread draws this frame from now on.
    private static void ShowFrameLocked(nint texture, uint width, uint height, bool isHdr)
    {
        if (_presentTexture != 0)
        {
            MetalNative.SendVoid(_presentTexture, MetalNative.Selector("release"));
        }

        _presentTexture = texture;
        _presentWidth = width;
        _presentHeight = height;
        _presentIsHdr = isHdr;
        Interlocked.Increment(ref _adoptedGuestFrameSequence);
    }

    // The clock flips are shown by (tests replace it).
    internal static Func<long> PromotionClock { get; set; } = System.Diagnostics.Stopwatch.GetTimestamp;

    internal static (long Generated, long Shown, long Dropped) GeneratedFrameCountsForTests =>
        (Interlocked.Read(ref _generatedFramesShown), Interlocked.Read(ref _heldFramesShown), Interlocked.Read(ref _heldFramesDropped));

    // Generated frames shown this interval, and what became of the flips behind them.
    private static string TakeGeneratedFrameReport()
    {
        var generated = Interlocked.Exchange(ref _generatedFramesShown, 0);
        var shown = Interlocked.Exchange(ref _heldFramesShown, 0);
        var dropped = Interlocked.Exchange(ref _heldFramesDropped, 0);
        return generated + shown + dropped == 0
            ? ""
            : $" generated_frames={generated} held_shown={shown} held_dropped={dropped}";
    }
}
