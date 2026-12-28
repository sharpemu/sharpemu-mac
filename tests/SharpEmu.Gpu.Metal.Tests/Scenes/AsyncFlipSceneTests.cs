// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.VideoOut;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// SHARPEMU_METAL_V2_ASYNC_FLIP (MetalRenderHost.FlipCopy.cs), the Metal counterpart of upstream's AsyncFlipTests:
/// a GPU flip's id is taken on the command thread and its capture is posted to the worker at the flip's place in
/// the stream, so the parser reads on; frame boundaries are acknowledged from the worker. Every case runs the
/// whole stack (PM4 flip packets through the interpreter, the command thread, the worker, the image cache, the
/// flip copy) against a recorded video-out (the backend bridge, as the GPU process of the split sees video-out)
/// and a flip target that reads each published frame back once the GPU finished it.
/// </summary>
public sealed partial class AsyncFlipSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const int Handle = 1;
    private const uint Side = 128; // one 64 KiB render-target block of 32-bit texels
    private const uint DisplayBytes = Side * Side * 4;
    private const ulong DisplayFormat = 0x8000000022000000UL;

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    // Frame f's draw colour: distinct per frame, exact in 8-bit unorm.
    private static (byte R, byte G, byte B) Shade(int frame) =>
        ((byte)(51 * (frame % 6)), (byte)(255 - 51 * ((frame + 2) % 6)), (byte)(51 * ((frame + 4) % 6)));

    // The frame f fill: distinct per frame, opaque.
    private static uint Color(int frame) => 0xFF000000u | ((uint)(frame + 1) * 0x0013_3757u & 0x00FF_FFFFu);

    [Fact]
    public void EachFlipCapturesItsFrameAndTheSwitchDoesNotChangeTheImage()
    {
        const int frames = 6;
        var blocking = RunFrames(asyncFlip: false, frames, out var blockingPosts);
        if (blocking is null) return;
        var posted = RunFrames(asyncFlip: true, frames, out var postedFlips)!;
        Assert.Equal(frames, postedFlips);
        Assert.Equal(0, blockingPosts);
        Assert.Equal(frames, posted.Count);
        Assert.Equal(frames, blocking.Count);
        for (var frame = 0; frame < frames; frame++)
        {
            Assert.Equal(blocking[frame], posted[frame]);
        }
    }

    // Each frame draws a full-screen quad into the display buffer (a 64KB_R_X colour target over it, as a game
    // renders its frame) and flips it, and the next frame's draw into the same buffer follows the flip at once in
    // the same submission. The captured frame must be the draw before its flip, pixel for pixel.
    private List<byte[]>? RunFrames(bool asyncFlip, int frames, out long postedFlips)
    {
        postedFlips = -1;
        using var session = Open(asyncFlip);
        if (session is null) return null;
        // A slow worker: the parser runs ahead of the captures whenever it can.
        session.Target.DelayMilliseconds = 20;
        var state = new SceneState(Side, Side).ColorTarget(0, session.Display, Side, Side, format: 10, tileMode: 27);
        var pm4 = new ScenePm4();
        for (var frame = 0; frame <= frames; frame++)
        {
            var (r, g, b) = Shade(frame);
            session.Rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, r / 255f, g / 255f, b / 255f));
            if (frame < frames) Flip(pm4, 0, frame + 1);
        }

        var submitted = Stopwatch.GetTimestamp();
        session.Rig.Submit(pm4);

        var published = session.Target.Frames;
        Assert.Equal(frames, published.Count);
        // A captured frame ends what the heap relief takes for a frame that stands still.
        var sinceFrame = ManagedHeapRelief.SinceFrame;
        Assert.True(sinceFrame < Stopwatch.GetElapsedTime(submitted), $"last frame {sinceFrame} ago");
        var reservations = session.VideoOut.Reservations;
        Assert.Equal(Enumerable.Range(1, frames).Select(argument => (long)argument), reservations.Select(r => r.Argument));
        Assert.Equal(reservations.Select(r => r.Id), published.Select(frame => frame.RequestId));
        Assert.True(published.Zip(published.Skip(1)).All(pair => pair.First.RequestId < pair.Second.RequestId));
        for (var frame = 0; frame < frames; frame++)
        {
            // The texture keeps the target's channel order (R,G,B,A or B,G,R,A in memory, per the view): the
            // frame's own colour either way, the same order for every frame.
            var (r, g, b) = Shade(frame);
            var bytes = published[frame].Bytes;
            byte[] rgba = [r, g, b, 0xFF];
            byte[] bgra = [b, g, r, 0xFF];
            var expected = bytes.AsSpan(0, 4).SequenceEqual(bgra) ? bgra : rgba;
            for (var texel = 0; texel < bytes.Length; texel += 4)
            {
                if (!bytes.AsSpan(texel, 4).SequenceEqual(expected))
                {
                    Assert.Fail($"async={asyncFlip} frame {frame} texel {texel / 4}: " +
                        $"{Convert.ToHexString(bytes, texel, 4)}, expected {Convert.ToHexString(expected)} (frame {frame}'s draw).");
                }
            }
        }

        AssertEveryFlipCompletedOnceInOrder(session, frames);
        postedFlips = session.Rig.Host.PostedFlips;
        if (asyncFlip)
        {
            // The ids came from the command thread; the reservations and captures ran on the worker.
            Assert.All(session.VideoOut.Allocations, allocation => Assert.NotEqual(session.WorkerThread, allocation.Thread));
            Assert.All(reservations, reservation => Assert.Equal(session.WorkerThread, reservation.Thread));
        }
        else
        {
            Assert.Empty(session.VideoOut.Allocations);
        }

        Output.WriteLine($"async={asyncFlip} posted={postedFlips} most_uncaptured_at_a_slot_check={session.Target.MostReserved}");
        return published.Select(frame => frame.Bytes).ToList();
    }

    // Native AGC flips (upstream #1210): sceAgcDcbSetFlip reserves the flip in video-out and records a release-memory
    // packet naming it; the interpreter releases it at its stream position and the host captures it under that request
    // (MetalRenderHost.PrepareRecordedGpuFlip). Each recorded flip must capture the same frame the NOP flip packet
    // captures, posted to the worker with SHARPEMU_METAL_V2_ASYNC_FLIP and at once without it, under its own request
    // (no second reservation, no id taken), completing once and in order.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void RecordedFlipsCaptureTheFramesTheNopFlipCaptures(bool asyncFlip)
    {
        const int frames = 6;
        var reference = RunFrames(asyncFlip: false, frames, out _);
        if (reference is null) return;
        using var session = Open(asyncFlip)!;
        session.Target.DelayMilliseconds = 20;
        var state = new SceneState(Side, Side).ColorTarget(0, session.Display, Side, Side, format: 10, tileMode: 27);
        var pm4 = new ScenePm4();
        var recorded = new List<ulong>();
        for (var frame = 0; frame <= frames; frame++)
        {
            var (r, g, b) = Shade(frame);
            session.Rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, r / 255f, g / 255f, b / 255f));
            if (frame < frames)
            {
                var id = session.VideoOut.ReserveRecorded(Handle, 0, mode: 1, argument: frame + 1);
                recorded.Add(id);
                RecordedFlip(pm4, id, RecordedVideoOut.LabelBase);
            }
        }

        session.Rig.Submit(pm4);

        var published = session.Target.Frames;
        Assert.Equal(recorded, published.Select(frame => frame.RequestId));
        Assert.Equal(reference, published.Select(frame => frame.Bytes));
        Assert.Empty(session.VideoOut.Reservations);
        Assert.Empty(session.VideoOut.Allocations);
        Assert.Equal(recorded, session.VideoOut.Released.Select(release => release.Id));
        Assert.Equal(Enumerable.Range(1, frames).Select(order => (ulong)order), session.VideoOut.Released.Select(release => release.Order));
        var completions = session.VideoOut.Completions;
        Assert.Equal(recorded, completions.Select(completion => completion.Id));
        Assert.Equal(asyncFlip ? frames : 0, session.Rig.Host.PostedFlips);
        Assert.Empty(session.VideoOut.Cancelled);
    }

    // A recorded flip the packet does not name (another label, or one released already) is no flip: the packet is an
    // ordinary release-memory and nothing is captured or reserved.
    [Fact]
    public void ARecordedFlipPacketThatNamesNoReservationIsAnOrdinaryRelease()
    {
        using var session = Open(asyncFlip: true);
        if (session is null) return;
        var id = session.VideoOut.ReserveRecorded(Handle, 0, mode: 1, argument: 7);
        var pm4 = new ScenePm4();
        Fill(pm4, session.Display, DisplayBytes, Color(0));
        RecordedFlip(pm4, id, RecordedVideoOut.LabelBase + 8);
        session.Rig.Submit(pm4);
        Assert.Empty(session.Target.Frames);
        Assert.Empty(session.VideoOut.Released);
        Assert.Empty(session.VideoOut.Completions);
    }

    // A flip to buffer -2 blanks the display (upstream's PresentSpecialFlip): a black frame the size of the last flipped
    // frame follows the frames before it while the blank flip's presentation is pending; -1, or a blank flip already
    // presented, shows nothing new.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ABlankFlipShowsBlackWhileItsPresentationIsPending(bool asyncFlip)
    {
        using var session = Open(asyncFlip);
        if (session is null) return;
        session.VideoOut.PresentationPending = true;
        var pm4 = new ScenePm4();
        Fill(pm4, session.Display, DisplayBytes, Color(1));
        var shown = session.VideoOut.ReserveRecorded(Handle, 0, mode: 1, argument: 1);
        RecordedFlip(pm4, shown, RecordedVideoOut.LabelBase);
        var blank = session.VideoOut.ReserveRecorded(Handle, -2, mode: 1, argument: 2);
        RecordedFlip(pm4, blank, label: 0); // a flip naming no buffer has no buffer label
        var keep = session.VideoOut.ReserveRecorded(Handle, -1, mode: 1, argument: 3);
        RecordedFlip(pm4, keep, label: 0); // a flip naming no buffer has no buffer label
        session.Rig.Submit(pm4);

        var frames = session.Target.Frames;
        Assert.Equal([shown, 0UL], frames.Select(frame => frame.RequestId));
        var black = frames[1].Bytes;
        Assert.Equal((int)DisplayBytes, black.Length);
        for (var pixel = 0; pixel < black.Length; pixel += 4)
        {
            Assert.True(black[pixel] == 0 && black[pixel + 1] == 0 && black[pixel + 2] == 0 && black[pixel + 3] == 0xFF,
                $"pixel {pixel / 4} is not opaque black");
        }

        Assert.Equal(1, session.Rig.Host.BlankFlipsPresented);
        Assert.Equal([shown, blank, keep], session.VideoOut.Released.Select(release => release.Id));

        // Presented already: the blank flip leaves the screen as it is.
        session.VideoOut.PresentationPending = false;
        var again = new ScenePm4();
        var late = session.VideoOut.ReserveRecorded(Handle, -2, mode: 1, argument: 4);
        RecordedFlip(again, late, label: 0); // a flip naming no buffer has no buffer label
        session.Rig.Submit(again);
        Assert.Equal(2, session.Target.Frames.Count);
        Assert.Equal(1, session.Rig.Host.BlankFlipsPresented);
    }

    // The frame pacer (SHARPEMU_MIN_GUEST_FPS) starts with the command thread and polls the host's shared event from its own
    // thread: disposing the host stops it first, even without StopCommandThread (the scene rig disposes the host directly).
    [Fact]
    public void DisposingTheHostStopsTheFramePacer()
    {
        using var session = Open(asyncFlip: true);
        if (session is null) return;
        var pm4 = new ScenePm4();
        Fill(pm4, session.Display, DisplayBytes, Color(0));
        session.Rig.Submit(pm4);
        Assert.Equal(SharpEmu.Libs.VideoOut.GuestFramePacer.MinGuestFps > 0, session.Rig.Host.FramePacerRunning);
        session.Rig.Host.Dispose();
        Assert.False(session.Rig.Host.FramePacerRunning);
    }

    [Fact]
    public void ABurstOfPostedFlipsCompletesEveryFlipOnceInOrder()
    {
        const int flips = 24;
        using var session = Open(asyncFlip: true);
        if (session is null) return;
        session.Target.ReadBack = false;
        var pm4 = new ScenePm4();
        for (var flip = 0; flip < flips; flip++)
        {
            Fill(pm4, session.Display, DisplayBytes, Color(flip));
            Flip(pm4, 0, flip + 1);
        }

        // What the guest polls (the flip status' count) never goes back and ends at every flip.
        var observed = new List<int>();
        using var stop = new ManualResetEventSlim();
        var poller = new Thread(() =>
        {
            var last = -1;
            while (!stop.IsSet)
            {
                var count = session.VideoOut.CompletedCount;
                if (count != last)
                {
                    observed.Add(count);
                    last = count;
                }

                Thread.SpinWait(64);
            }

            var final = session.VideoOut.CompletedCount;
            if (final != last) observed.Add(final);
        }) { IsBackground = true };
        poller.Start();
        session.Rig.Submit(pm4);
        stop.Set();
        Assert.True(poller.Join(10_000));

        Assert.Equal(flips, session.Rig.Host.PostedFlips);
        Assert.Equal(flips, session.Target.Frames.Count);
        AssertEveryFlipCompletedOnceInOrder(session, flips);
        Assert.True(observed.Zip(observed.Skip(1)).All(pair => pair.First < pair.Second), string.Join(",", observed));
        Assert.Equal(flips, observed[^1]);
        Assert.True(session.VideoOut.IsFlipDone(Handle, 0));
        Assert.Equal(0, session.Rig.Host.UncapturedFlipCount);
        Output.WriteLine($"polled counts: {string.Join(",", observed)}; most uncaptured at a slot check: {session.Target.MostReserved}");
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void EachFrameBoundaryRetiresOnceAfterItsFrame(bool asyncFlip)
    {
        const int frames = 5;
        using var session = Open(asyncFlip);
        if (session is null) return;
        session.Target.ReadBack = false;
        var queue = session.Rig.Host.CommandStream;
        var startFrame = queue.FrameNumber;
        var tickets = new List<long>();
        for (var frame = 0; frame < frames; frame++)
        {
            var pm4 = new ScenePm4();
            Fill(pm4, session.Display, DisplayBytes, Color(frame));
            Flip(pm4, 0, frame + 1);
            session.Rig.Enqueue(pm4.ToArray());
            Assert.Equal(IdleOutcome.Completed, queue.BeginDone(out var ticket));
            Assert.NotEqual(0, ticket);
            tickets.Add(ticket);
        }

        // The guest's half of Done, on a thread of its own as the guest calls it.
        IdleOutcome[]? outcomes = null;
        var guest = new Thread(() => outcomes = tickets.Select(queue.WaitDone).ToArray()) { IsBackground = true };
        guest.Start();
        session.Rig.Drain();
        Assert.True(guest.Join(TimeSpan.FromSeconds(20)), "a frame boundary was never retired");
        Assert.All(outcomes!, outcome => Assert.Equal(IdleOutcome.Completed, outcome));
        Assert.Equal(startFrame + frames, queue.FrameNumber);
        Assert.Equal(asyncFlip ? frames : 0, session.Rig.Host.DeferredFrameBoundaries);
        Assert.Equal(frames, session.Target.Frames.Count);
    }

    [Fact]
    public void ThePostingParserRunsAheadOfAnIdleWorkerAndShutdownDrainsItsFlips()
    {
        const int flips = 12;
        using var session = Open(asyncFlip: true);
        if (session is null) return;
        session.Target.ReadBack = false;
        var pm4 = new ScenePm4();
        for (var flip = 0; flip < flips; flip++)
        {
            Fill(pm4, session.Display, DisplayBytes, Color(flip));
            Flip(pm4, 0, flip + 1);
        }

        // Only the worker captures, and one Step runs the command thread's items for up to 10 ms: on a fast host
        // long enough to capture all 12 flips once they are posted, so a check after the step raced it. If the
        // step reaches a capture, the worker is held inside it until the parser has posted every flip and the
        // state is read there; if it does not, the worker is idle once the step returns and the state is read
        // after the parser has posted every flip. Either way only the parser can have moved.
        var held = false;
        long postedWhileHeld = 0;
        var uncapturedWhileHeld = -1;
        var flipDoneWhileHeld = true;
        session.Target.OnPublish = () =>
        {
            if (held) return;
            held = true;
            SpinWait.SpinUntil(() => session.Rig.Host.PostedFlips == flips, 10_000);
            postedWhileHeld = session.Rig.Host.PostedFlips;
            uncapturedWhileHeld = session.Rig.Host.UncapturedFlipCount;
            flipDoneWhileHeld = session.VideoOut.IsFlipDone(Handle, 0);
        };
        session.Rig.Enqueue(pm4.ToArray());
        // One worker pass starts the command thread. The parser posts every flip without waiting for the worker
        // (the blocking path would park on the first flip's capture, so the hold above would time out).
        session.Rig.Step();
        session.Target.OnPublish = null;
        if (!held)
        {
            SpinWait.SpinUntil(() => session.Rig.Host.PostedFlips == flips, 10_000);
            postedWhileHeld = session.Rig.Host.PostedFlips;
            uncapturedWhileHeld = session.Rig.Host.UncapturedFlipCount;
            flipDoneWhileHeld = session.VideoOut.IsFlipDone(Handle, 0);
        }

        Output.WriteLine($"worker step reached a capture: {held}");
        Assert.True(postedWhileHeld == flips, $"posted {postedWhileHeld} of {flips} while the worker was held or idle");
        // A capture leaves the uncaptured set after its frame is published, so even a held one is still in it.
        Assert.Equal(flips, uncapturedWhileHeld);
        // Every posted buffer is still being flipped for video-out.
        Assert.False(flipDoneWhileHeld);

        // The worker's shutdown: the stream stops, the command thread's items run to the end.
        var host = session.Rig.Host;
        host.CommandStream.StopAccepting();
        host.CommandStream.DiscardAll();
        var stopwatch = Stopwatch.StartNew();
        host.StopCommandThread();
        host.FlushAndWaitForGpu();
        host.PollGpuCompletions();
        Output.WriteLine($"stopped in {stopwatch.Elapsed.TotalMilliseconds:F1} ms; cancelled={host.UncapturedFlipsCancelled}");
        Assert.Equal(0, host.UncapturedFlipCount);
        Assert.Empty(session.VideoOut.Unpublished);
        // Each posted id ended exactly once: captured (reserved) or cancelled, none both, none lost.
        var allocated = session.VideoOut.Allocations.Select(allocation => allocation.Id).ToHashSet();
        var reserved = session.VideoOut.Reservations.Select(reservation => reservation.Id).ToHashSet();
        var cancelled = session.VideoOut.Cancelled.ToHashSet();
        Assert.Equal(flips, allocated.Count);
        Assert.Empty(reserved.Intersect(cancelled));
        Assert.True(allocated.SetEquals(reserved.Union(cancelled)));
        Assert.Equal(reserved.Count, session.Target.Frames.Count);
    }

    // Upstream's command-thread HostCompileStall scope (CommandThread.Run): a command thread waiting for the
    // worker counts as a frame waiting for a compile, so the guest's long sleeps are held meanwhile.
    [Fact]
    public void ACommandThreadWaitingForTheWorkerOpensACompileStallScope()
    {
        using var session = Open(asyncFlip: false);
        if (session is null) return;
        var recorder = new StallRecorder();
        var previous = HostCompileStall.Shared.Publisher;
        HostCompileStall.Shared.Publisher = recorder;
        try
        {
            // The scope count is the process's: a scope an earlier host left open is not this case's.
            Assert.True(recorder.Last.Active == 0, $"a compile-stall scope was open before the case: active={recorder.Last.Active}");
            long activeDuringCapture = -1;
            // With the switch off the command thread waits in PrepareFlip while the worker captures.
            session.Target.OnPublish = () => activeDuringCapture = recorder.Last.Active;
            var pm4 = new ScenePm4();
            Fill(pm4, session.Display, DisplayBytes, Color(0));
            Flip(pm4, 0, 1);
            session.Rig.Submit(pm4);
            Assert.True(activeDuringCapture >= 1, $"active={activeDuringCapture}");
            Assert.Equal(0, recorder.Last.Active);
        }
        finally
        {
            HostCompileStall.Shared.Publisher = previous;
        }
    }

    // A case that fails while its command thread waits for the worker (a timed-out Drain) disposes the host with the
    // compile-stall scope of that wait still open. The scope count is process-wide: a disposed host that left it open
    // held every later long guest sleep and failed the next case that counts scopes. The host's dispose runs the
    // waited-for item, so the scope closes with the host.
    [Fact]
    public void AHostDisposedWhileItsCommandThreadWaitsForTheWorkerClosesTheCompileStallScope()
    {
        var recorder = new StallRecorder();
        var previous = HostCompileStall.Shared.Publisher;
        HostCompileStall.Shared.Publisher = recorder;
        try
        {
            using (var session = Open(asyncFlip: false))
            {
                if (session is null) return;
                Assert.True(recorder.Last.Active == 0, $"a compile-stall scope was open before the case: active={recorder.Last.Active}");
                var pm4 = new ScenePm4();
                Fill(pm4, session.Display, DisplayBytes, Color(0));
                Flip(pm4, 0, 1);
                session.Rig.Enqueue(pm4.ToArray());
                // One worker pass starts the command thread and runs only the items queued when it began: the flip's
                // waits for the worker come after it, and nothing serves them until the host is disposed.
                session.Rig.Step();
                Assert.True(SpinWait.SpinUntil(() => recorder.Last.Active >= 1, 10_000), "the command thread never waited for the worker");
            }

            Assert.Equal(0, recorder.Last.Active);
        }
        finally
        {
            HostCompileStall.Shared.Publisher = previous;
        }
    }

    /// <summary>
    /// The only throughput evidence without a title: a recorded stream of frames (draws into an offscreen target,
    /// a fill and a flip of the display buffer, a frame boundary) timed with the switch on and off, alternating.
    /// A synthetic stream's wall time, not a game's frame rate. SHARPEMU_BENCH_ASYNC_FLIP=1 runs it.
    /// </summary>
    [Fact]
    public void PostedFlipThroughputBench()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_BENCH_ASYNC_FLIP") != "1")
        {
            Output.WriteLine("SHARPEMU_BENCH_ASYNC_FLIP=1 runs the timed stream.");
            return;
        }

        const int frames = 60;
        const int drawsPerFrame = 24;
        const int runsPerArm = 6;
        var times = new Dictionary<bool, List<double>> { [true] = [], [false] = [] };
        for (var run = -1; run < runsPerArm; run++)
        {
            foreach (var asyncFlip in run % 2 == 0 ? new[] { true, false } : new[] { false, true })
            {
                var milliseconds = TimeStream(asyncFlip, frames, drawsPerFrame);
                if (milliseconds < 0) return;
                if (run >= 0) times[asyncFlip].Add(milliseconds); // run -1 warms both arms
            }
        }

        foreach (var (asyncFlip, list) in times)
        {
            list.Sort();
            var mean = list.Average();
            var spread = Math.Sqrt(list.Sum(value => (value - mean) * (value - mean)) / (list.Count - 1));
            Output.WriteLine(
                $"async={(asyncFlip ? "on " : "off")} runs={list.Count} frames={frames} draws/frame={drawsPerFrame} " +
                $"mean={mean:F2} ms sd={spread:F2} min={list[0]:F2} median={list[list.Count / 2]:F2} max={list[^1]:F2} " +
                $"per_frame={mean / frames:F3} ms all=[{string.Join(", ", list.Select(value => value.ToString("F1")))}]");
        }
    }

    private double TimeStream(bool asyncFlip, int frames, int drawsPerFrame)
    {
        using var session = Open(asyncFlip);
        if (session is null) return -1;
        session.Target.ReadBack = false;
        var rig = session.Rig;
        var target = rig.ColorTarget(Side, Side);
        var state = new SceneState(Side, Side).ColorTarget(0, target, Side, Side);
        var frame = new ScenePm4();
        for (var draw = 0; draw < drawsPerFrame; draw++)
        {
            var shade = draw / (float)drawsPerFrame;
            rig.DrawMesh(frame, state, SceneDraws.Quad(0.5f, shade, 1 - shade, 0.25f));
        }

        Fill(frame, session.Display, DisplayBytes, Color(0));
        Flip(frame, 0, 1);
        var words = frame.ToArray();
        // Warm the programs and pipelines outside the timed part.
        rig.Submit(words);
        var queue = rig.Host.CommandStream;
        var stopwatch = Stopwatch.StartNew();
        for (var index = 0; index < frames; index++)
        {
            rig.Enqueue(words);
            Assert.Equal(IdleOutcome.Completed, queue.BeginDone(out _));
        }

        rig.Drain();
        var elapsed = stopwatch.Elapsed.TotalMilliseconds;
        Assert.Equal(frames + 1, session.Target.Frames.Count);
        return elapsed;
    }

    private static void AssertEveryFlipCompletedOnceInOrder(Session session, int flips)
    {
        var completions = session.VideoOut.Completions;
        Assert.Equal(flips, completions.Count);
        Assert.Equal(flips, completions.Select(completion => completion.Id).Distinct().Count());
        Assert.Equal(session.VideoOut.Reservations.Select(reservation => reservation.Id), completions.Select(completion => completion.Id));
        Assert.True(completions.Zip(completions.Skip(1)).All(pair => pair.First.Timestamp <= pair.Second.Timestamp));
    }

    // A frame is drawn into the display buffer, then WRITE_DATA rewrites every byte of it, then the buffer is flipped;
    // a later submission flips it again with nothing new drawn. Both captures are the write (upstream stores it at the
    // packet, before the flip reads the buffer). With GPU labels off the CPU lands the store when its submission
    // completes: the flip's refresh of the display image read guest memory before that, presented the bytes from
    // before the write and left the image clean over them, so the second flip showed them too. The refresh now waits
    // for the store (MetalImageCache.RefreshImage -> LandCompletionStoresUnder).
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFlipAfterACommandProcessorWriteIntoTheDisplayBufferShowsTheWrite(bool gpuLabels)
    {
        using var session = Open(asyncFlip: false);
        if (session is null) return;
        session.Rig.Host.GpuTimedLabels = gpuLabels;
        const uint written = 0xFF00FF00; // green and opaque: the same bytes in RGBA and BGRA order
        var state = new SceneState(Side, Side).ColorTarget(0, session.Display, Side, Side, format: 10, tileMode: 27);
        using var gate = new CompletionLandedWriteSceneTests.StoreGate(session.Rig.Host);
        var pm4 = new ScenePm4();
        session.Rig.DrawMesh(pm4, state, SceneDraws.Quad(0.5f, 1, 0, 0));
        const uint chunkWords = 4096;
        for (uint offset = 0; offset < DisplayBytes; offset += chunkWords * 4)
        {
            var address = session.Display + offset;
            pm4.Packet(ScenePm4.OpWriteData, [1u << 8, (uint)address, (uint)(address >> 32), .. Enumerable.Repeat(written, (int)chunkWords)]);
        }

        Flip(pm4, 0, 1);
        session.Rig.Submit(pm4);
        var again = new ScenePm4();
        Flip(again, 0, 2);
        session.Rig.Submit(again);

        var published = session.Target.Frames;
        Assert.Equal(2, published.Count);
        for (var frame = 0; frame < published.Count; frame++)
        {
            var bytes = published[frame].Bytes;
            for (var texel = 0; texel < bytes.Length; texel += 4)
            {
                var value = BitConverter.ToUInt32(bytes, texel);
                Assert.True(value == written,
                    $"gpuLabels={gpuLabels} flip {frame} texel {texel / 4}: 0x{value:X8}, expected 0x{written:X8} (the write)");
            }
        }

        Assert.Equal(0, gate.LandedAtDeadline);
        Assert.Equal(0L, session.Rig.Host.TakeCompletionStoreOrderFailures());
        Assert.Equal(0L, session.Rig.Host.TakeCompletionStoreEarlyUploads());
    }

    private static void Fill(ScenePm4 pm4, ulong address, uint bytes, uint value) =>
        pm4.Packet(0x50, 2u << 29, value, 0u, (uint)address, (uint)(address >> 32), bytes);

    private static void Flip(ScenePm4 pm4, int index, long argument) =>
        pm4.Raw(PacketHeader.Make(6, PacketOpcode.Nop, PacketCustomCode.Flip),
            (uint)Handle, (uint)index, 1u, (uint)argument, (uint)((ulong)argument >> 32));

    // The release-memory packet sceAgcDcbSetFlip records (AgcExports.Events.cs): end-of-pipe, label destination, data
    // 1, interrupt context 0x08000000 | the flip id's low byte.
    private static void RecordedFlip(ScenePm4 pm4, ulong id, ulong label) =>
        pm4.Raw(PacketHeader.Make(8, PacketOpcode.ReleaseMemory),
            0x06200504u, label == 0 ? 0x02010000u : 0x42010000u, (uint)label, (uint)(label >> 32),
            label == 0 ? 0u : 1u, 0u, 0x08000000u | (uint)(id & 255));

    private Session? Open(bool asyncFlip)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Scenes run on the device only behind the exclusive device gate (SHARPEMU_TEST_REQUIRE_DEVICE=1).");
            return null;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return new Session(Device.Value, asyncFlip);
    }

    private sealed class Session : IDisposable
    {
        private readonly IVideoOutBackendBridge? _previousBridge;

        public Session(nint device, bool asyncFlip)
        {
            _previousBridge = VideoOutBackendServices.Bridge;
            Target = new RecordingFlipTarget(device);
            Rig = new SceneRig(device, Target);
            Rig.Host.AsyncFlip = asyncFlip;
            Target.Host = Rig.Host;
            Display = Rig.Memory.Allocate(DisplayBytes, 0x10000);
            VideoOut = new RecordedVideoOut(Display);
            VideoOutBackendServices.Bridge = VideoOut;
            WorkerThread = Environment.CurrentManagedThreadId;
        }

        public SceneRig Rig { get; }

        public RecordingFlipTarget Target { get; }

        public RecordedVideoOut VideoOut { get; }

        public ulong Display { get; }

        // The rig runs the worker on the test's thread.
        public int WorkerThread { get; }

        public void Dispose()
        {
            try
            {
                Rig.Dispose();
            }
            finally
            {
                VideoOutBackendServices.Bridge = _previousBridge;
            }
        }
    }

    private sealed class StallRecorder : IHostCompileStallChannel
    {
        private HostCompileStallState _last;

        public HostCompileStallState Last => _last;

        public void Publish(in HostCompileStallState state) => _last = state;

        public HostCompileStallState Read() => _last;
    }

    /// <summary>The presenter's seam: each published frame is read back once the GPU finished the copy.</summary>
    internal sealed class RecordingFlipTarget(nint device) : IMetalFlipTarget
    {
        private readonly object _gate = new();
        private readonly List<(ulong RequestId, byte[] Bytes)> _frames = [];

        public MetalRenderHost? Host { get; set; }

        public bool ReadBack { get; set; } = true;

        public int DelayMilliseconds { get; set; }

        public Action? OnPublish { get; set; }

        public int MostReserved { get; private set; }

        public List<(ulong RequestId, byte[] Bytes)> Frames
        {
            get
            {
                lock (_gate) return [.. _frames];
            }
        }

        public bool HasFlipSlot() => true;

        public bool HasFlipSlot(int reserved)
        {
            lock (_gate) MostReserved = Math.Max(MostReserved, reserved);
            return true;
        }

        // Per published frame, the one generated in front of it, if any.
        public List<byte[]?> Generated { get; } = [];

        public void PublishGuestFrame(
            nint texture, uint width, uint height, ulong requestId, ulong serial, bool isHdr, nint generated = 0)
        {
            OnPublish?.Invoke();
            if (DelayMilliseconds > 0) Thread.Sleep(DelayMilliseconds);
            var bytes = Array.Empty<byte>();
            if (ReadBack)
            {
                // The copy is in the committed buffer of this serial: read it once that finished, before the worker
                // records anything after the flip.
                var deadline = Stopwatch.GetTimestamp() + 10 * Stopwatch.Frequency;
                while (Host!.Completions.SignaledValue < serial)
                {
                    Assert.True(Stopwatch.GetTimestamp() < deadline, $"serial {serial} never completed");
                    Thread.Yield();
                }

                bytes = ReadTexture(device, texture, width, height);
            }

            var between = ReadBack && generated != 0 ? ReadTexture(device, generated, width, height) : null;
            lock (_gate)
            {
                _frames.Add((requestId, bytes));
                Generated.Add(between);
            }
        }
    }

    /// <summary>Video-out as the backend bridge reaches it: every flip step recorded, with its thread.</summary>
    internal sealed class RecordedVideoOut(ulong display) : IVideoOutBackendBridge
    {
        private readonly object _gate = new();
        private readonly Dictionary<ulong, (int Handle, int Index)> _unpublished = [];
        private readonly Dictionary<ulong, (int Handle, int Index)> _pending = [];
        private readonly List<(ulong Id, int Thread)> _allocations = [];
        private readonly List<(ulong Id, long Argument, int Thread)> _reservations = [];
        private readonly List<(ulong Id, long Timestamp)> _completions = [];
        private readonly List<ulong> _cancelled = [];
        private ulong _next = 1000;
        private int _completed;

        public int CompletedCount => Volatile.Read(ref _completed);

        // Buffer 1, for the tests that register one.
        public ulong SecondDisplay { get; set; }

        public List<(ulong Id, int Thread)> Allocations { get { lock (_gate) return [.. _allocations]; } }

        public List<(ulong Id, long Argument, int Thread)> Reservations { get { lock (_gate) return [.. _reservations]; } }

        public List<(ulong Id, long Timestamp)> Completions { get { lock (_gate) return [.. _completions]; } }

        public List<ulong> Cancelled { get { lock (_gate) return [.. _cancelled]; } }

        public List<ulong> Unpublished { get { lock (_gate) return [.. _unpublished.Keys]; } }

        public bool IsHdrOutputRequested => false;

        public bool CanPresentFlip(ulong requestId, long timestamp) => true;

        public long NextFlipPresentTimestamp(ulong requestId, long timestamp) => timestamp;

        public void CancelFlip(ulong requestId)
        {
            lock (_gate)
            {
                var known = _unpublished.Remove(requestId) | _pending.Remove(requestId);
                if (known) _cancelled.Add(requestId);
            }
        }

        public void CancelOutstandingFlips()
        {
            lock (_gate)
            {
                _cancelled.AddRange(_unpublished.Keys);
                _cancelled.AddRange(_pending.Keys);
                _unpublished.Clear();
                _pending.Clear();
            }
        }

        public void CompleteFlip(ulong requestId) => CompleteFlipOnGpu(requestId);

        public void CompleteFlipOnGpu(ulong requestId)
        {
            lock (_gate)
            {
                _pending.Remove(requestId);
                _completions.Add((requestId, Stopwatch.GetTimestamp()));
                _completed++;
            }
        }

        public void DiscardFlip(ulong requestId)
        {
            lock (_gate) _pending.Remove(requestId);
        }

        public string GetApplicationTitleId() => "TEST00000";

        public int GetFlipEventCount(ulong requestId) => 0;

        public string GetWindowTitle() => "test";

        public bool IsFlipDone(int handle, int bufferIndex)
        {
            lock (_gate)
            {
                return !_unpublished.ContainsValue((handle, bufferIndex)) && !_pending.ContainsValue((handle, bufferIndex));
            }
        }

        // Whether a flip's presentation is still pending (a blank flip shows black only then).
        public bool PresentationPending { get; set; }

        public bool IsFlipPresentationPending(ulong requestId) => PresentationPending;

        public void MarkFlipPresented(ulong requestId)
        {
        }

        public void NoteFlipRecorded(ulong requestId)
        {
        }

        public void NotifyPresentationWindowClosed()
        {
        }

        public bool ReleaseNoBufferFlip(int bufferIndex, ulong requestId) => bufferIndex is -1 or -2;

        // Where video-out keeps the display buffers' labels (VideoOutExports.TryGetAgcBufferLabel): one qword per buffer.
        public const ulong LabelBase = 0x7000_0000;

        private readonly Dictionary<ulong, (int Handle, int Index, int Mode, long Argument)> _recorded = [];
        private readonly Dictionary<ulong, ulong> _releaseOrders = [];
        private readonly List<(ulong Id, ulong Order, int Thread)> _released = [];
        private ulong _order;

        public List<(ulong Id, ulong Order, int Thread)> Released { get { lock (_gate) return [.. _released]; } }

        // sceAgcDcbSetFlip in the guest process: a GPU-queued flip reserved before the packet is submitted.
        public ulong ReserveRecorded(int handle, int index, int mode, long argument)
        {
            lock (_gate)
            {
                var id = ++_next;
                _recorded.Add(id, (handle, index, mode, argument));
                _pending.Add(id, (handle, index));
                return id;
            }
        }

        public ulong FindAgcFlip(uint context, ulong label)
        {
            lock (_gate)
            {
                foreach (var (id, flip) in _recorded)
                {
                    var expected = flip.Index < 0 ? 0 : LabelBase + (ulong)flip.Index * 8;
                    if (!_releaseOrders.ContainsKey(id) && context == (0x08000000u | (uint)(id & 255)) && label == expected)
                        return id;
                }

                return 0;
            }
        }

        public bool ReleaseAgcFlip(ulong requestId, out VideoOutExports.FlipRequestInfo info)
        {
            lock (_gate)
            {
                info = default;
                if (!_recorded.TryGetValue(requestId, out var flip) || _releaseOrders.ContainsKey(requestId)) return false;
                _releaseOrders.Add(requestId, ++_order);
                _released.Add((requestId, _order, Environment.CurrentManagedThreadId));
                info = new VideoOutExports.FlipRequestInfo(flip.Handle, flip.Index, flip.Mode, flip.Argument);
                return true;
            }
        }

        public ulong CurrentEopOrder { get { lock (_gate) return _order; } }

        public bool IsAgcBufferSafe(int handle, int index, ulong before, ulong order)
        {
            lock (_gate)
            {
                foreach (var (id, slot) in _pending)
                {
                    if (slot != (handle, index)) continue;
                    if (_recorded.ContainsKey(id)
                        ? _releaseOrders.TryGetValue(id, out var released) && released <= order
                        : id < before)
                        return false;
                }

                return !_unpublished.Any(pair => pair.Key < before && pair.Value == (handle, index));
            }
        }

        public void ReportPresentedFrame()
        {
        }

        public void SetSelectedGpuName(string gpuName)
        {
        }

        public void TraceGpuFlip(int handle, int bufferIndex, int flipMode, long flipArg, ulong address, ulong requestId)
        {
        }

        public bool TryGetDisplayBufferInfo(int handle, int bufferIndex, out VideoOutExports.DisplayBufferInfo info)
        {
            info = new VideoOutExports.DisplayBufferInfo(bufferIndex == 1 ? SecondDisplay : display, DisplayFormat, 0, Side, Side, Side);
            return handle == Handle && (bufferIndex == 0 || (bufferIndex == 1 && SecondDisplay != 0));
        }

        public int TryReserveFlipRequest(int handle, int bufferIndex, int flipMode, long flipArg, bool gpuQueued, out ulong requestId) =>
            TryReserveFlipRequest(handle, bufferIndex, flipMode, flipArg, gpuQueued, out requestId, 0);

        public ulong AllocateGpuFlipId(int handle, int bufferIndex)
        {
            lock (_gate)
            {
                var id = ++_next;
                _unpublished.Add(id, (handle, bufferIndex));
                _allocations.Add((id, Environment.CurrentManagedThreadId));
                return id;
            }
        }

        public int TryReserveFlipRequest(int handle, int bufferIndex, int flipMode, long flipArg, bool gpuQueued, out ulong requestId,
            ulong allocatedId)
        {
            lock (_gate)
            {
                requestId = 0;
                if (allocatedId != 0 && !_unpublished.Remove(allocatedId))
                {
                    return unchecked((int)0x8029_0001);
                }

                requestId = allocatedId != 0 ? allocatedId : ++_next;
                _pending.Add(requestId, (handle, bufferIndex));
                _reservations.Add((requestId, flipArg, Environment.CurrentManagedThreadId));
                return 0;
            }
        }
    }

    private static byte[] ReadTexture(nint device, nint texture, uint width, uint height)
    {
        var bytes = (nuint)(width * height * 4);
        var queue = MetalQueue.Create(device);
        var buffer = MetalNative.SendNewBuffer(device, MetalNative.Selector("newBufferWithLength:options:"), bytes, 0);
        try
        {
            var commandBuffer = queue.NewCommandBuffer();
            var blit = commandBuffer.BlitEncoder();
            blit.CopyTextureToBuffer(
                texture, 0, 0, default, new MtlSize { Width = width, Height = height, Depth = 1 },
                buffer, 0, width * 4, bytes, 0);
            blit.EndEncoding();
            commandBuffer.Commit();
            commandBuffer.WaitUntilCompleted();
            var result = new byte[bytes];
            Marshal.Copy(MetalNative.Send(buffer, MetalNative.Selector("contents")), result, 0, result.Length);
            return result;
        }
        finally
        {
            MetalNative.SendVoid(buffer, MetalNative.Selector("release"));
            queue.Release();
        }
    }
}
