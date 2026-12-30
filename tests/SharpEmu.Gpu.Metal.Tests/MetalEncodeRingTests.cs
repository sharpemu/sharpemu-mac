// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Reflection;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The ring the worker's encoder calls go through (<see cref="MetalEncodeRing"/>): the same work in the same order from
/// either thread and into either Metal API, objects that live until what names them was played, drains that no parked
/// thread can hold up, and an end that leaves nothing behind.
/// </summary>
public sealed unsafe class MetalEncodeRingTests(ITestOutputHelper output)
{
    private const string Kernels = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void chain(device uint* out [[buffer(0)]], constant uint& amount [[buffer(1)]], uint i [[thread_position_in_grid]])
        {
            out[i] = out[i] * 3u + amount;
        }
        kernel void sum(device uint* out [[buffer(0)]], constant uint* amounts [[buffer(1)]], constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]])
        {
            uint total = 0;
            for (uint k = 0; k < count; k++) total = total * 5u + amounts[k];
            out[i] = out[i] * 3u + total;
        }
        struct Out { float4 position [[position]]; };
        vertex Out corner(uint v [[vertex_id]]) { return { float4(v == 1 ? 3 : -1, v == 2 ? 3 : -1, 0, 1) }; }
        fragment float4 shade(constant float4& color [[buffer(0)]]) { return color; }
        """;

    private const uint Values = 256;
    private const int Small = 128 << 10;

    public static TheoryData<bool, int> Everywhere => new()
    {
        { false, MetalEncodeRing.OnWorker }, { false, MetalEncodeRing.OnThread },
        { true, MetalEncodeRing.OnWorker }, { true, MetalEncodeRing.OnThread },
    };

    public static TheoryData<bool> BothApis => new() { false, true };

    [Theory]
    [MemberData(nameof(Everywhere))]
    public void RecordedWorkIsTheWorkEncodedDirectly(bool metal4, int mode)
    {
        using var rig = Rig.TryCreate(output, metal4);
        if (rig is null) return;

        var direct = Work(rig, null);
        using var ring = new Recorder(mode);
        Assert.Equal(direct, Work(rig, ring.Ring));
        Assert.True(ring.Ring.Counters.Records > 100);
        Assert.False(ring.Ring.HasUnplayed);
    }

    // Compute, copies, a pass and an event, with an encoder of a second command buffer open beside the first one's (as an
    // upload prelude's is).
    private static byte[] Work(Rig rig, MetalEncodeRing? ring)
    {
        var values = rig.Buffer(Values * 4);
        var beside = rig.Buffer(Values * 4);
        var copied = rig.Buffer(64 * 64 * 4);
        var target = rig.Texture(64, 64);
        var done = rig.Own(MetalNative.Send(rig.Device, Selector("newSharedEvent")));
        for (var submission = 0u; submission < 6; submission++)
        {
            var commands = rig.NewCommandBuffer(ring);
            var extra = rig.NewCommandBuffer(ring);
            var ahead = extra.BlitEncoder();
            for (var pass = 0u; pass < 4; pass++)
            {
                var encoder = pass % 2 == 0 ? commands.ComputeEncoder() : commands.ComputeEncoderWithDispatchType(0);
                rig.Chain(encoder, values, (submission * 10) + pass);
                ahead.FillBuffer(beside, new NsRange { Location = pass * 16, Length = 16 }, (byte)(submission + pass + 1));
                encoder.EndEncoding();
            }

            var draws = commands.RenderEncoder(rig.Pass(target), default);
            draws.SetRenderPipelineState(rig.RenderPipeline);
            for (var index = 0u; index < 8; index++)
            {
                var color = stackalloc float[4] { submission / 8f, index / 8f, 0.5f, 1 };
                draws.SetScissorRect(new MtlScissorRect { X = index * 8, Y = 0, Width = 8, Height = 64 });
                draws.SetBytes(MetalStage.Fragment, (nint)color, 16, 0);
                draws.Draw(3, 0, 3);
            }

            draws.EndEncoding();
            var blit = commands.BlitEncoder();
            blit.CopyTextureToBuffer(target, 0, 0, default, new MtlSize { Width = 64, Height = 64, Depth = 1 }, copied, 0, 256, 256 * 64);
            blit.EndEncoding();
            ahead.EndEncoding();
            extra.Commit();
            commands.SignalEvent(done, submission + 1);
            commands.Commit();
            extra.Release();
            if (submission == 5)
            {
                commands.WaitUntilCompleted();
                Assert.Equal(MetalCommandBuffer.StatusCompleted, commands.Status());
            }

            commands.Release();
        }

        Assert.Equal(6ul, MetalV2Native.SendValue64(done, Selector("signaledValue")));
        return [.. Bytes(values, (int)Values * 4), .. Bytes(beside, 64), .. Bytes(copied, 64 * 64 * 4)];
    }

    // The player cannot be woken, so whatever is waiting stays so until the test has it played.
    [Theory]
    [MemberData(nameof(BothApis))]
    public void WhatIsReleasedLivesUntilTheWorkThatNamesItWasPlayed(bool metal4)
    {
        using var rig = Rig.TryCreate(output, metal4);
        if (rig is null) return;

        using var ring = new Recorder(MetalEncodeRing.OnThread);
        ring.HoldPlayer();
        var mine = rig.Buffer(Values * 4);
        var theirs = rig.Buffer(Values * 4);
        // A Metal 4 queue keeps references of its own to what it has seen: it has seen both before anything is counted.
        var seen = rig.NewCommandBuffer(null);
        foreach (var buffer in new[] { mine, theirs })
        {
            var encoder = seen.ComputeEncoder();
            rig.Chain(encoder, buffer, 0);
            encoder.EndEncoding();
        }

        seen.Commit();
        seen.WaitUntilCompleted();
        seen.Release();
        var commands = rig.NewCommandBuffer(ring.Ring);
        foreach (var buffer in new[] { mine, theirs })
        {
            var encoder = commands.ComputeEncoder();
            rig.Chain(encoder, buffer, 7);
            encoder.EndEncoding();
        }

        commands.Commit();
        MetalNative.SendVoid(mine, Selector("retain"));
        MetalNative.SendVoid(theirs, Selector("retain"));
        var before = (References(mine), References(theirs));
        MetalNative.SendVoid(mine, Selector("release"));
        var other = new Thread(() => MetalNative.SendVoid(theirs, Selector("release")));
        other.Start();
        other.Join();
        Assert.True(ring.Ring.HasUnplayed);
        Assert.Equal(before, (References(mine), References(theirs)));
        Assert.Equal((1L, 1L), (ring.Ring.Counters.ReleasesInOrder, ring.Ring.Counters.ReleasesElsewhere));

        commands.WaitUntilCompleted();
        commands.Release();
        Assert.True(
            SpinWait.SpinUntil(() => (References(mine), References(theirs)) == (before.Item1 - 1, before.Item2 - 1), 5000),
            $"{before} is {(References(mine), References(theirs))}");
        Assert.All(Contents(mine), value => Assert.Equal(7u, value));
        Assert.All(Contents(theirs), value => Assert.Equal(7u, value));

        // With nothing waiting a release is made at once.
        MetalNative.SendVoid(mine, Selector("retain"));
        MetalNative.SendVoid(mine, Selector("release"));
        Assert.Equal(before.Item1 - 1, References(mine));
        Assert.Equal((1L, 1L), (ring.Ring.Counters.ReleasesInOrder, ring.Ring.Counters.ReleasesElsewhere));
    }

    // The last reference goes while the work that names the object waits, the way a retired view's does.
    [Theory]
    [MemberData(nameof(BothApis))]
    public void AnObjectReleasedForGoodBeforeItsWorkIsPlayedStillServesIt(bool metal4)
    {
        using var rig = Rig.TryCreate(output, metal4);
        if (rig is null) return;

        using var ring = new Recorder(MetalEncodeRing.OnThread);
        ring.HoldPlayer();
        var kept = rig.Buffer(Values * 4);
        var commands = rig.NewCommandBuffer(ring.Ring);
        var blit = commands.BlitEncoder();
        for (var index = 0u; index < 64; index++)
        {
            var passing = MetalNative.SendNewBuffer(rig.Device, Selector("newBufferWithLength:options:"), 4096, 0);
            blit.FillBuffer(passing, new NsRange { Location = 0, Length = 16 }, (byte)(index + 1));
            blit.CopyBuffer(passing, 0, kept, index * 16, 16);
            MetalNative.SendVoid(passing, Selector("release"));
        }

        blit.EndEncoding();
        commands.Commit();
        commands.WaitUntilCompleted();
        commands.Release();
        Assert.Equal(64, ring.Ring.Counters.ReleasesInOrder);
        Assert.Equal(Enumerable.Range(0, 1024).Select(at => (byte)((at / 16) + 1)), Bytes(kept, 1024));
    }

    [Theory]
    [MemberData(nameof(BothApis))]
    public void ADrainNeedsNoPlayer(bool metal4)
    {
        using var rig = Rig.TryCreate(output, metal4);
        if (rig is null) return;

        using var ring = new Recorder(MetalEncodeRing.OnThread);
        ring.HoldPlayer();
        var buffer = rig.Buffer(Values * 4);
        var expected = 0u;
        for (var turn = 1u; turn <= 5; turn++)
        {
            var commands = rig.NewCommandBuffer(ring.Ring);
            var encoder = commands.ComputeEncoder();
            rig.Chain(encoder, buffer, turn);
            // Metal's own encoder is asked for with work behind it unplayed.
            Assert.NotEqual(0, encoder.Handle);
            rig.Chain(encoder, buffer, turn + 100);
            encoder.EndEncoding();
            commands.Commit();
            expected = (((expected * 3) + turn) * 3) + turn + 100;
            Assert.True(ring.Ring.HasUnplayed);
            Assert.True(ring.Ring.IsParked);
            commands.WaitUntilCompleted();
            commands.Release();
            Assert.All(Contents(buffer), value => Assert.Equal(expected, value));
        }

        Assert.Equal(5, ring.Ring.Drains(MetalDrainCause.Object));
        Assert.Equal(5, ring.Ring.Drains(MetalDrainCause.Wait));
        Assert.Equal(0, ring.Ring.Counters.PlayMs);
    }

    [Theory]
    [MemberData(nameof(BothApis))]
    public void AFullRingIsPlayedByWhoeverNeedsRoom(bool metal4)
    {
        using var rig = Rig.TryCreate(output, metal4);
        if (rig is null) return;

        using var ring = new Recorder(MetalEncodeRing.OnThread, Small);
        ring.HoldPlayer();
        var buffer = rig.Buffer(Values * 4);
        var commands = rig.NewCommandBuffer(ring.Ring);
        var expected = 0u;
        for (var turn = 1u; turn <= 3000; turn++)
        {
            var encoder = commands.ComputeEncoder();
            rig.Chain(encoder, buffer, turn);
            encoder.EndEncoding();
            expected = (expected * 3) + turn;
        }

        commands.Commit();
        Assert.True(ring.Ring.Drains(MetalDrainCause.Room) > 1);
        commands.WaitUntilCompleted();
        commands.Release();
        Assert.All(Contents(buffer), value => Assert.Equal(expected, value));
    }

    // A release is made under locks the player takes too (a residency set's, the Metal 4 queue's), so it can neither wait
    // for the player nor play.
    [Theory]
    [MemberData(nameof(BothApis))]
    public void AReleaseNeitherWaitsForThePlayerNorPlays(bool metal4)
    {
        using var rig = Rig.TryCreate(output, metal4);
        if (rig is null) return;

        using var ring = new Recorder(MetalEncodeRing.OnThread, Small);
        ring.HoldPlayer();
        var buffer = rig.Buffer(Values * 4);
        var commands = rig.NewCommandBuffer(ring.Ring);
        var encoder = commands.ComputeEncoder();
        rig.Chain(encoder, buffer, 3);
        while (ring.Ring.Room >= 32)
        {
            encoder.MemoryBarrier(Mtl.BarrierScopeBuffers);
        }

        // Two have no room in the ring, and one that plays holds the lock.
        const int Releases = 6;
        for (var index = 0; index < Releases; index++) MetalNative.SendVoid(buffer, Selector("retain"));
        var references = References(buffer);
        using var held = new ManualResetEventSlim();
        using var done = new ManualResetEventSlim();
        var inTime = false;
        var player = new Thread(() =>
        {
            lock (ring.Ring.PlayGate)
            {
                held.Set();
                inTime = done.Wait(5000);
            }
        });
        player.Start();
        held.Wait();
        for (var index = 0; index < Releases; index++) MetalNative.SendVoid(buffer, Selector("release"));
        done.Set();
        player.Join();
        Assert.True(inTime, "A release waited for the player.");
        Assert.Equal(references, References(buffer));
        Assert.True(ring.Ring.Counters.ReleasesElsewhere >= Releases - 1);
        Assert.Equal(Releases, ring.Ring.Counters.ReleasesElsewhere + ring.Ring.Counters.ReleasesInOrder);

        encoder.EndEncoding();
        commands.Commit();
        commands.WaitUntilCompleted();
        commands.Release();
        // A Metal 4 queue keeps two of its own.
        var left = references - Releases + (metal4 ? 2u : 0u);
        Assert.True(SpinWait.SpinUntil(() => References(buffer) <= left, 5000), $"{References(buffer)} references, not {left}");
        Assert.All(Contents(buffer), value => Assert.Equal(3u, value));
    }

    // Playing at once is the worker's own business in this mode, but not from inside a release.
    // A commit that is being played holds the sets' gate for as long as Metal takes. The worker names its next windows
    // meanwhile and must not wait for it, and what it names, clears and names again happens in that order.
    [Fact]
    public void AChangeOfAResidencySetIsMadeInItsPlaceAndNeverWaitsForThePlayer()
    {
        using var rig = Rig.TryCreate(output, metal4: true);
        if (rig is null || !MetalResidencySets.AreSupportedBy(rig.Device)) return;

        using var ring = new Recorder(MetalEncodeRing.OnThread);
        using var residency = MetalSubmissionResidency.TryCreate(rig.Device, keepsDeviceAddressWindows: false)!;
        var first = rig.Buffer(4096);
        var second = rig.Buffer(8192);
        var commands = rig.NewCommandBuffer(ring.Ring);
        ring.HoldPlayer();
        residency.Ring = ring.Ring;
        using var held = new ManualResetEventSlim();
        using var letGo = new ManualResetEventSlim();
        var holder = new Thread(() =>
        {
            lock (MetalResidencySets.Gate)
            {
                held.Set();
                letGo.Wait();
            }
        });
        holder.Start();
        held.Wait();
        try
        {
            residency.Begin(1, 0);
            var set = residency.Current;
            residency.Add([first]);
            Assert.False(residency.CurrentContains(first));
            Assert.Equal((1UL, 4096UL), residency.Attach(commands));

            // Its serial has completed, as far as this class is told: the same set serves again.
            residency.Begin(2, 1);
            Assert.Equal(set, residency.Current);
            residency.Add([second]);
            Assert.Equal(0, ring.Ring.Counters.PlayMs + ring.Ring.Counters.PlayElsewhereMs);
        }
        finally
        {
            letGo.Set();
            holder.Join();
        }

        commands.Commit();
        commands.WaitUntilCompleted();
        Assert.True(residency.CurrentContains(second));
        Assert.False(residency.CurrentContains(first));
        commands.Release();

        // Another thread writes nothing into the ring: it empties the completed set itself, at once.
        Assert.Equal(default, residency.Attach(default));
        ring.Ring.Settle();
        Assert.True(residency.SetCounts.InFlight == 1);
        var records = ring.Ring.Counters.Records;
        var recycler = new Thread(() => residency.RecycleCompleted(2));
        recycler.Start();
        recycler.Join();
        Assert.Equal(records, ring.Ring.Counters.Records);
        Assert.False(ring.Ring.HasUnplayed);
        Assert.Equal((1L, 0, 1), residency.SetCounts);
    }

    [Fact]
    public void AReleaseDoesNotPlayWhatTheWorkerIsToPlay()
    {
        using var rig = Rig.TryCreate(output, metal4: false);
        if (rig is null) return;

        using var ring = new Recorder(MetalEncodeRing.OnWorker);
        var buffer = rig.Buffer(Values * 4);
        var commands = rig.NewCommandBuffer(ring.Ring);
        var encoder = commands.ComputeEncoder();
        rig.Chain(encoder, buffer, 3);
        const int Releases = 4000;
        for (var index = 0; index < Releases; index++) MetalNative.SendVoid(buffer, Selector("retain"));
        var references = References(buffer);
        for (var index = 0; index < Releases; index++) MetalNative.SendVoid(buffer, Selector("release"));
        Assert.Equal(references, References(buffer));
        Assert.Equal(0, ring.Ring.Counters.PlayElsewhereMs);
        encoder.EndEncoding();
        commands.Commit();
        Assert.True(References(buffer) <= references - Releases + 2);
        commands.WaitUntilCompleted();
        commands.Release();
        Assert.All(Contents(buffer), value => Assert.Equal(3u, value));
    }

    [Theory]
    [MemberData(nameof(BothApis))]
    public void StoppingPlaysAFullRingAndEndsTheThread(bool metal4)
    {
        using var rig = Rig.TryCreate(output, metal4);
        if (rig is null) return;

        var ring = new Recorder(MetalEncodeRing.OnThread, Small);
        ring.HoldPlayer();
        var buffer = rig.Buffer(Values * 4);
        var late = rig.Buffer(16);
        var commands = rig.NewCommandBuffer(ring.Ring);
        var expected = 0u;
        for (var turn = 1u; ring.Ring.Drains(MetalDrainCause.Room) == 0; turn++)
        {
            var encoder = commands.ComputeEncoder();
            rig.Chain(encoder, buffer, turn);
            encoder.EndEncoding();
            expected = (expected * 3) + turn;
        }

        commands.Commit();
        // One nobody commits, which Metal is not to hear of again.
        var dropped = rig.NewCommandBuffer(ring.Ring);
        dropped.Release();
        MetalNative.SendVoid(late, Selector("retain"));
        var references = References(late);
        MetalNative.SendVoid(late, Selector("release"));
        Assert.True(ring.Ring.HasUnplayed);

        Assert.True(ring.Ring.Stop());
        Assert.False(ring.Ring.HasUnplayed);
        Assert.Equal(references - 1, References(late));
        commands.WaitUntilCompleted();
        Assert.Equal(MetalCommandBuffer.StatusCompleted, commands.Status());
        commands.Release();
        Assert.All(Contents(buffer), value => Assert.Equal(expected, value));
        Assert.True(ring.Ring.Stop());
    }

    // A playback that hangs in Metal (a dead driver, a worker stuck behind it) does not take the shutdown with it. What its
    // records name stays, for it may still get to them.
    [Fact]
    public void StoppingDoesNotWaitForEverForAPlaybackThatHangs()
    {
        using var rig = Rig.TryCreate(output, metal4: false);
        if (rig is null) return;

        var ring = new MetalEncodeRing(Small);
        ring.SetMode(MetalEncodeRing.OnThread);
        Assert.True(SpinWait.SpinUntil(() => ring.IsParked, 5000));
        ring.HoldsWakes = true;
        var buffer = rig.Buffer(Values * 4);
        var commands = rig.NewCommandBuffer(ring);
        var encoder = commands.ComputeEncoder();
        rig.Chain(encoder, buffer, 3);
        encoder.EndEncoding();
        commands.Commit();
        MetalNative.SendVoid(buffer, Selector("retain"));
        var references = References(buffer);
        using var held = new ManualResetEventSlim();
        using var let = new ManualResetEventSlim();
        var hung = new Thread(() =>
        {
            lock (ring.PlayGate)
            {
                held.Set();
                let.Wait();
            }
        });
        hung.Start();
        held.Wait();
        var watch = Stopwatch.StartNew();
        Assert.False(ring.Stop());
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(8), $"{watch.Elapsed}");
        MetalNative.SendVoid(buffer, Selector("release"));
        Assert.Equal(references, References(buffer));

        // It comes back after all: its thread plays what is left and ends.
        let.Set();
        hung.Join();
        commands.WaitUntilCompleted();
        commands.Release();
        Assert.All(Contents(buffer), value => Assert.Equal(3u, value));
        Assert.True(SpinWait.SpinUntil(() => References(buffer) < references, 5000));
    }

    // Records of every size across the ring's end many times over, with other threads letting go of things and waiting for
    // the GPU meanwhile.
    [Theory]
    [MemberData(nameof(BothApis))]
    public void ManyWritersOfReleasesAndAWrappingRingKeepTheOrder(bool metal4)
    {
        using var rig = Rig.TryCreate(output, metal4);
        if (rig is null) return;

        using var ring = new Recorder(MetalEncodeRing.OnThread, Small);
        var random = new Random(20261228);
        var buffer = rig.Buffer(Values * 4);
        var expected = 0u;
        var handed = new System.Collections.Concurrent.BlockingCollection<nint>(256);
        var releasers = Enumerable.Range(0, 3).Select(_ => new Thread(() =>
        {
            foreach (var handle in handed.GetConsumingEnumerable())
            {
                MetalNative.SendVoid(handle, Selector("release"));
            }
        })).ToArray();
        foreach (var thread in releasers) thread.Start();
        var amounts = stackalloc uint[1000];
        var last = default(MetalCommandBuffer);
        var watch = Stopwatch.StartNew();
        var submissions = 0;
        while (watch.Elapsed < TimeSpan.FromSeconds(4))
        {
            using var pool = MetalAutoreleasePool.Enter();
            var commands = rig.NewCommandBuffer(ring.Ring);
            var encoders = random.Next(1, 6);
            for (var index = 0; index < encoders; index++)
            {
                var passing = MetalNative.SendNewBuffer(rig.Device, Selector("newBufferWithLength:options:"), 256, 0);
                var blit = commands.BlitEncoder();
                blit.FillBuffer(passing, new NsRange { Location = 0, Length = 16 }, 1);
                blit.EndEncoding();
                var encoder = commands.ComputeEncoder();
                for (var dispatch = random.Next(1, 30); dispatch > 0; dispatch--)
                {
                    var count = (uint)random.Next(1, 1000);
                    var total = 0u;
                    for (var at = 0u; at < count; at++)
                    {
                        amounts[at] = (uint)random.Next();
                        total = (total * 5) + amounts[at];
                    }

                    encoder.SetComputePipelineState(rig.Pipeline("sum"));
                    encoder.SetBuffer(MetalStage.Compute, buffer, 0, 0);
                    encoder.SetBytes(MetalStage.Compute, (nint)amounts, count * 4, 1);
                    encoder.SetBytes(MetalStage.Compute, (nint)(&count), 4, 2);
                    encoder.DispatchThreads(Threads(Values), Threads(64));
                    expected = (expected * 3) + total;
                }

                encoder.EndEncoding();
                if (index % 2 == 0)
                {
                    handed.Add(passing);
                }
                else
                {
                    MetalNative.SendVoid(passing, Selector("release"));
                }
            }

            commands.Commit();
            if (++submissions % 16 == 0)
            {
                commands.WaitUntilCompleted();
                Assert.All(Contents(buffer), value => Assert.Equal(expected, value));
            }

            if (!last.IsNull) last.Release();
            last = commands;
        }

        handed.CompleteAdding();
        foreach (var thread in releasers) thread.Join();
        last.WaitUntilCompleted();
        last.Release();
        Assert.All(Contents(buffer), value => Assert.Equal(expected, value));
        var counters = ring.Ring.Counters;
        output.WriteLine($"{submissions} submissions, {counters}");
        Assert.True(counters.Bytes > 20L * Small, $"{counters.Bytes} bytes never went round the ring");
    }

    [Theory]
    [InlineData(MetalEncodeRing.OnWorker)]
    [InlineData(MetalEncodeRing.OnThread)]
    public void WhatFailsInTheRingIsReportedWithItsProgram(int mode)
    {
        using var rig = Rig.TryCreate(output, metal4: false);
        if (rig is null) return;

        var hook = typeof(GpuFatal).GetField("OnFatal", BindingFlags.Static | BindingFlags.NonPublic)!;
        var saved = hook.GetValue(null);
        var fatals = new System.Collections.Concurrent.ConcurrentQueue<string>();
        hook.SetValue(null, (Action<string>)(message =>
        {
            fatals.Enqueue(message);
            throw new InvalidOperationException(message);
        }));
        try
        {
            using var ring = new Recorder(mode);
            var commands = rig.NewCommandBuffer(ring.Ring);
            var encoder = commands.ComputeEncoder();
            encoder.NameProgram(0x1234_5678_9ABC_DEF0);
            // Only a Metal 4 encoder has it.
            encoder.UpdateScalerFence(rig.Buffer(16));
            var thrown = Record.Exception(() =>
            {
                encoder.EndEncoding();
                commands.Commit();
                Assert.True(SpinWait.SpinUntil(() => fatals.Count >= 2, 5000));
                ring.Ring.PlayAll(MetalDrainCause.Wait);
            });
            Assert.NotNull(thrown);
            Assert.Contains(fatals, message =>
                message.Contains("program=0x123456789ABCDEF0", StringComparison.Ordinal) &&
                message.Contains("call=UpdateScalerFence", StringComparison.Ordinal));
            // Whoever comes next hears of it too, instead of recording into nothing.
            var again = Assert.ThrowsAny<Exception>(() => ring.Ring.PlayAll(MetalDrainCause.Wait));
            Assert.Contains("program=0x123456789ABCDEF0", again.Message, StringComparison.Ordinal);
            // Metal ends the process over an encoder let go of open.
            MetalNative.SendVoid(ring.Ring.PlayedEncoder(0), Selector("endEncoding"));
        }
        finally
        {
            hook.SetValue(null, saved);
        }
    }

    [Fact]
    public void AnEncoderIsNotUsedAfterItEnded()
    {
        using var rig = Rig.TryCreate(output, metal4: false);
        if (rig is null) return;

        var hook = typeof(GpuFatal).GetField("OnFatal", BindingFlags.Static | BindingFlags.NonPublic)!;
        var saved = hook.GetValue(null);
        hook.SetValue(null, (Action<string>)(message => throw new InvalidOperationException(message)));
        try
        {
            using var ring = new Recorder(MetalEncodeRing.OnThread);
            var commands = rig.NewCommandBuffer(ring.Ring);
            var ended = commands.BlitEncoder();
            ended.EndEncoding();
            var next = commands.BlitEncoder();
            Assert.Throws<InvalidOperationException>(() => ended.UpdateFence(1));
            next.EndEncoding();
            commands.Commit();
            Assert.Throws<InvalidOperationException>(() => commands.BlitEncoder());
            commands.WaitUntilCompleted();
            commands.Release();
        }
        finally
        {
            hook.SetValue(null, saved);
        }
    }

    // SHARPEMU_ENCODE_RING_BENCH=1: what a frame of 4,300 dispatches and 6,000 draws costs to encode directly, to write into
    // the ring and to play from it. The calls of a dispatch and a draw are the binding pattern of the render host.
    [Theory]
    [MemberData(nameof(Everywhere))]
    public void MeasureAFrameWhenRequested(bool metal4, int mode)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_ENCODE_RING_BENCH") != "1") return;
        using var rig = Rig.TryCreate(output, metal4);
        if (rig is null) return;

        var buffers = Enumerable.Range(0, 512).Select(_ => rig.Buffer(4096)).ToArray();
        var target = rig.Texture(64, 64);
        using var ring = new Recorder(mode);
        _ = Frame(rig, null, buffers, target);
        _ = Frame(rig, ring.Ring, buffers, target);
        var direct = new List<double>();
        var recorded = new List<double>();
        var start = ring.Ring.Counters;
        const int Rounds = 12;
        for (var round = 0; round < Rounds; round++)
        {
            direct.Add(Frame(rig, null, buffers, target));
            recorded.Add(Frame(rig, ring.Ring, buffers, target));
        }

        var end = ring.Ring.Counters;
        output.WriteLine(
            $"metal4={metal4} mode={mode} direct_ms={Median(direct):F2} worker_ms={Median(recorded):F2} " +
            $"write_ms={(end.WriteMs - start.WriteMs) / Rounds:F2} play_ms={(end.PlayMs - start.PlayMs) / Rounds:F2} " +
            $"worker_play_ms={(end.PlayElsewhereMs - start.PlayElsewhereMs) / Rounds:F2} wake_ms={(end.WakeMs - start.WakeMs) / Rounds:F2} " +
            $"wakes={(end.Wakes - start.Wakes) / Rounds} records={(end.Records - start.Records) / Rounds} kb={(end.Bytes - start.Bytes) / Rounds / 1024}");

        static double Median(List<double> values) => values.Order().ElementAt(values.Count / 2);
    }

    // The writing thread's time for the frame, the waits for the GPU left out.
    private static double Frame(Rig rig, MetalEncodeRing? ring, nint[] buffers, nint target)
    {
        using var pool = MetalAutoreleasePool.Enter();
        const int Buffers = 20;
        var ticks = 0L;
        var made = new List<MetalCommandBuffer>();
        var arguments = stackalloc uint[16];
        var used = stackalloc nint[8];
        for (var submission = 0; submission < Buffers; submission++)
        {
            var started = Stopwatch.GetTimestamp();
            var commands = rig.NewCommandBuffer(ring);
            made.Add(commands);
            for (var pass = 0; pass < 10; pass++)
            {
                var encoder = commands.ComputeEncoderWithDispatchType(0);
                for (var index = 0; index < 4300 / Buffers / 10; index++)
                {
                    encoder.SetComputePipelineState(rig.Pipeline(index % 2 == 0 ? "chain" : "sum"));
                    for (var slot = 0; slot < 4; slot++)
                    {
                        encoder.SetBuffer(MetalStage.Compute, buffers[((index * 7) + slot) & 511], 0, (nuint)slot);
                    }

                    encoder.SetBytes(MetalStage.Compute, (nint)arguments, 16, 1);
                    encoder.SetBytes(MetalStage.Compute, (nint)arguments, 64, 2);
                    for (var at = 0; at < 8; at++) used[at] = buffers[((index * 3) + at) & 511];
                    encoder.UseResources(used, 8, 1);
                    encoder.DispatchThreadgroups(Threads(1), Threads(1));
                }

                encoder.EndEncoding();
            }

            for (var pass = 0; pass < 3; pass++)
            {
                var encoder = commands.RenderEncoder(rig.Pass(target), default);
                for (var index = 0; index < 6000 / Buffers / 3; index++)
                {
                    encoder.SetRenderPipelineState(rig.RenderPipeline);
                    encoder.SetViewport(new MtlViewport { Width = 64, Height = 64, ZFar = 1 });
                    encoder.SetScissorRect(new MtlScissorRect { Width = 1, Height = 1 });
                    encoder.SetCullMode((nuint)(index & 1));
                    for (var slot = 1; slot < 5; slot++)
                    {
                        encoder.SetBuffer(MetalStage.Vertex, buffers[((index * 5) + slot) & 511], 0, (nuint)slot);
                        encoder.SetBuffer(MetalStage.Fragment, buffers[((index * 11) + slot) & 511], 0, (nuint)slot);
                    }

                    encoder.SetBytes(MetalStage.Vertex, (nint)arguments, 64, 0);
                    encoder.SetBytes(MetalStage.Fragment, (nint)arguments, 64, 0);
                    for (var at = 0; at < 8; at++) used[at] = buffers[((index * 3) + at) & 511];
                    encoder.UseResources(used, 8, 1, 3);
                    encoder.Draw(3, 0, 3);
                }

                encoder.EndEncoding();
            }

            commands.Commit();
            ticks += Stopwatch.GetTimestamp() - started;
        }

        made[^1].WaitUntilCompleted();
        foreach (var commands in made) commands.Release();
        return ticks * 1000.0 / Stopwatch.Frequency;
    }

    private static nint Selector(string name) => MetalNative.Selector(name);

    private static MtlSize Threads(uint count) => new() { Width = count, Height = 1, Depth = 1 };

    private static ulong References(nint handle) => MetalV2Native.SendValue(handle, Selector("retainCount"));

    private static byte[] Bytes(nint buffer, int count) =>
        new ReadOnlySpan<byte>((void*)MetalNative.Send(buffer, Selector("contents")), count).ToArray();

    private static uint[] Contents(nint buffer) =>
        new ReadOnlySpan<uint>((void*)MetalNative.Send(buffer, Selector("contents")), (int)Values).ToArray();

    // A ring and its end.
    private sealed class Recorder : IDisposable
    {
        public Recorder(int mode, int capacity = MetalEncodeRing.DefaultCapacity)
        {
            Ring = new MetalEncodeRing(capacity);
            Ring.SetMode(mode);
        }

        public MetalEncodeRing Ring { get; }

        public void HoldPlayer()
        {
            Assert.True(SpinWait.SpinUntil(() => Ring.IsParked, 5000), "The player never parked.");
            Ring.HoldsWakes = true;
        }

        public void Dispose() => Assert.True(Ring.Stop());
    }

    private sealed class Rig : IDisposable
    {
        private readonly List<nint> _owned = [];
        private readonly nint _pool = MetalNative.objc_autoreleasePoolPush();
        private readonly Dictionary<string, nint> _pipelines = [];

        private Rig(nint device, bool metal4)
        {
            Device = device;
            Queue = MetalQueue.Create(device, metal4: metal4);
            var descriptor = MetalNative.Send(MetalNative.Class("MTLRenderPipelineDescriptor"), Selector("new"));
            MetalNative.SendVoid(descriptor, Selector("setVertexFunction:"), Function("corner"));
            MetalNative.SendVoid(descriptor, Selector("setFragmentFunction:"), Function("shade"));
            var color = MetalNative.SendAtIndex(
                MetalNative.Send(descriptor, Selector("colorAttachments")), Selector("objectAtIndexedSubscript:"), 0);
            // MTLPixelFormatRGBA8Unorm.
            MetalV2Native.SendVoidValue(color, Selector("setPixelFormat:"), 70);
            nint error = 0;
            RenderPipeline = Own(MetalNative.Send(
                Device, Selector("newRenderPipelineStateWithDescriptor:error:"), descriptor, ref error));
            MetalNative.SendVoid(descriptor, Selector("release"));
        }

        public nint Device { get; }

        public MetalQueue Queue { get; }

        public nint RenderPipeline { get; }

        public static Rig? TryCreate(ITestOutputHelper output, bool metal4)
        {
            if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
            {
                output.WriteLine("The encoder ring runs on the device only behind the exclusive device gate.");
                return null;
            }

            var device = MetalNative.MTLCreateSystemDefaultDevice();
            Assert.NotEqual(0, device);
            if (metal4 && !Metal4Native.IsSupportedBy(device))
            {
                output.WriteLine("This macOS has no Metal 4.");
                return null;
            }

            return new Rig(device, metal4);
        }

        public MetalCommandBuffer NewCommandBuffer(MetalEncodeRing? ring)
        {
            var real = Queue.NewCommandBuffer();
            return (ring is null ? real : ring.Record(real)).Retain();
        }

        public nint Own(nint handle)
        {
            Assert.NotEqual(0, handle);
            _owned.Add(handle);
            return handle;
        }

        public nint Buffer(nuint length)
        {
            var buffer = Own(MetalNative.SendNewBuffer(Device, Selector("newBufferWithLength:options:"), length, 0));
            new Span<byte>((void*)MetalNative.Send(buffer, Selector("contents")), (int)length).Clear();
            return buffer;
        }

        public nint Texture(nuint width, nuint height)
        {
            var descriptor = MetalNative.SendTextureDescriptor(
                MetalNative.Class("MTLTextureDescriptor"),
                Selector("texture2DDescriptorWithPixelFormat:width:height:mipmapped:"), 70, width, height, false);
            MetalV2Native.SendVoidValue(descriptor, Selector("setUsage:"), 4);
            MetalV2Native.SendVoidValue(descriptor, Selector("setStorageMode:"), Mtl.StorageModeShared);
            return Own(MetalNative.Send(Device, Selector("newTextureWithDescriptor:"), descriptor));
        }

        /// <summary>A pass that clears the texture and stores it, let go of with the rig.</summary>
        public nint Pass(nint target)
        {
            var pass = Queue.NewRenderPass();
            var color = MetalNative.SendAtIndex(
                MetalNative.Send(pass, Selector("colorAttachments")), Selector("objectAtIndexedSubscript:"), 0);
            MetalNative.SendVoid(color, Selector("setTexture:"), target);
            MetalV2Native.SendVoidValue(color, Selector("setLoadAction:"), 2);
            MetalV2Native.SendVoidValue(color, Selector("setStoreAction:"), 1);
            _passes.Add(pass);
            return pass;
        }

        private readonly List<nint> _passes = [];

        private nint Function(string name)
        {
            nint error = 0;
            var library = MetalNative.Send(
                Device, Selector("newLibraryWithSource:options:error:"), MetalNative.NsString(Kernels), 0, ref error);
            Assert.True(library != 0, MetalNative.DescribeError(error));
            Own(library);
            return Own(MetalNative.Send(library, Selector("newFunctionWithName:"), MetalNative.NsString(name)));
        }

        public nint Pipeline(string name)
        {
            if (!_pipelines.TryGetValue(name, out var pipeline))
            {
                nint error = 0;
                pipeline = Own(MetalNative.Send(
                    Device, Selector("newComputePipelineStateWithFunction:error:"), Function(name), ref error));
                _pipelines.Add(name, pipeline);
            }

            return pipeline;
        }

        public void Chain(MetalEncoder encoder, nint buffer, uint amount)
        {
            encoder.SetComputePipelineState(Pipeline("chain"));
            encoder.SetBuffer(MetalStage.Compute, buffer, 0, 0);
            encoder.SetBytes(MetalStage.Compute, (nint)(&amount), 4, 1);
            encoder.DispatchThreads(Threads(Values), Threads(64));
        }

        public void Dispose()
        {
            Queue.Release();
            foreach (var handle in _passes.Concat(_owned))
            {
                MetalNative.SendVoid(handle, Selector("release"));
            }

            MetalNative.objc_autoreleasePoolPop(_pool);
        }
    }
}
