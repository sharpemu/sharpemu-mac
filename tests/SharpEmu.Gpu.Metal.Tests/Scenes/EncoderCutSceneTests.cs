// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Where the backend cuts encoders. Each scene runs with the switch under test on and off and compares the bytes the GPU
/// leaves in guest memory, and counts the encoders (the fence-ordered encoder ends, and the compute encoders opened), so the
/// layout change is visible offline and the result is not.
/// </summary>
public sealed class EncoderCutSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private static readonly nint SelNewSharedEvent = MetalNative.Selector("newSharedEvent");
    private static readonly nint SelSetSignaledValue = MetalNative.Selector("setSignaledValue:");
    private static readonly nint SelEncodeWaitForEvent = MetalNative.Selector("encodeWaitForEvent:value:");
    private static readonly nint SelRelease = MetalNative.Selector("release");

    private const int WatchdogMilliseconds = 30_000;
    private const uint Words = 64;
    private const uint LaterGroups = 16;
    private const uint W = 16;
    private const uint H = 16;

    internal readonly record struct Layout(long ComputeEncoders, long OrderedEncoders);

    // Two coalesced compute submissions that each write guest memory no read has waited on: the eager fence between
    // them used to end the compute encoder they share. Lazy, it waits for the next encoder end (here the commit, which
    // drops it), and the two share one encoder. The bytes are the same either way.
    [Fact]
    public void AnEagerWriteFenceNoLongerEndsTheComputeEncoderTwoSubmissionsShare()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var host = rig.Host;
        Assert.True(host.WriteFences && host.EagerWriteFences, "eager write fences are on by default");
        var (word, later, writer, consumer) = WriterAndLater(rig);

        var results = new Dictionary<bool, (Layout Layout, byte[] Bytes)>();
        foreach (var lazy in new[] { false, true })
        {
            host.LazyWriteFences = lazy;
            rig.Memory.Write(word, new byte[Words * 4]);
            rig.Memory.Write(later, new byte[Words * 4 * LaterGroups]);
            var deferredBefore = host.LazyWriteFenceCounters.Deferred;
            var layout = Measure(host, () =>
            {
                RunBoth(rig, writer, consumer);
                rig.Drain();
            });
            var bytes = Snapshot(rig, (word, Words * 4), (later, Words * 4 * LaterGroups));
            Output.WriteLine($"lazy={lazy} compute_encoders={layout.ComputeEncoders} ordered_encoders={layout.OrderedEncoders} " +
                $"deferred={host.LazyWriteFenceCounters.Deferred - deferredBefore} counters={host.WriteFenceCounters}");
            results[lazy] = (layout, bytes);
            if (lazy)
            {
                Assert.True(host.LazyWriteFenceCounters.Deferred > deferredBefore, "the boundary's fence was not left for later");
            }
        }

        Assert.Equal(2, results[false].Layout.ComputeEncoders);
        Assert.Equal(1, results[true].Layout.ComputeEncoders);
        Assert.True(results[true].Layout.OrderedEncoders < results[false].Layout.OrderedEncoders,
            $"ordered encoders lazy={results[true].Layout.OrderedEncoders} eager={results[false].Layout.OrderedEncoders}");
        Assert.Equal(results[false].Bytes, results[true].Bytes);
        AssertStored(results[true].Bytes, 0, Words);
        AssertStored(results[true].Bytes, (int)(Words * 4), Words * LaterGroups);
        Assert.Empty(rig.Fatals);
    }

    // The lazy fence is planted where the compute encoder ends anyway: here a draw in the next submission opens a pass.
    // A read of the writer's word then waits for that fence only, while the GPU is held right after it, before the draw.
    // afterDenseAlias: a dense alias copy (a compute encoder the tiler opens through the host's submission context) ran
    // in an earlier command buffer. It used to end its encoder without telling the host, which then counted a context
    // encoder open for good and never planted a lazy fence again.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ALazyWriteFencePlantedAtTheNextEncoderEndServesAReadOfTheWord(bool afterDenseAlias)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var host = rig.Host;
        host.LazyWriteFences = true;
        // The two submissions share one command buffer whatever the machine's load: the 2 ms age limit would commit
        // between them on a slow step and drop the deferred fence there.
        host.CoalesceMaxTicks = long.MaxValue / 4;
        var word = rig.Memory.Allocate(Words * 4, 256);
        var writer = rig.Dispatch(new ScenePm4(), ScenePrograms.StoreGlobalId, Descriptors.Buffer(word, 4, Words, format: 20), 1).ToArray();
        var target = rig.ColorTarget(W, H);
        var draw = rig.DrawMesh(new ScenePm4(), new SceneState(W, H).ColorTarget(0, target, W, H),
            SceneDraws.Quad(0.5f, 1f, 0f, 0f)).ToArray();
        // Compiled first, so neither submission parks on a pipeline below.
        rig.Submit(writer);
        rig.Submit(draw);
        rig.Memory.Write(word, new byte[Words * 4]);
        rig.Memory.Write(target, new byte[SceneDraws.LinearPitchBytes(W, 4) * H]);
        if (afterDenseAlias)
        {
            EncodeDenseAliasThroughTheHost(host);
        }

        var plantedBefore = host.WriteFenceCounters;
        var lazyBefore = host.LazyWriteFenceCounters;
        var causesBefore = host.StreamCommitReasonSnapshot;

        var gate = MetalNative.Send(DeviceOf(host), SelNewSharedEvent);
        Assert.NotEqual(0, gate);
        var released = 0;
        using var watchdog = Watchdog(gate, () => Interlocked.Exchange(ref released, 1));
        try
        {
            host.WriteFencePlantedHook = buffer => MetalV2Native.SendEventValue(buffer, SelEncodeWaitForEvent, gate, 1);
            RunBoth(rig, writer, draw);
            host.WriteFencePlantedHook = null;
            Assert.True(host.WriteFenceCounters.Planted > plantedBefore.Planted,
                $"no fence was planted where the compute encoder ended: before={plantedBefore} after={host.WriteFenceCounters} " +
                $"lazy={lazyBefore}->{host.LazyWriteFenceCounters} open={host.ContextEncodersOpen} imbalances={host.ContextEncoderImbalances} causes {causesBefore} -> {host.StreamCommitReasonSnapshot}");

            Assert.Equal(5u ^ 0x5A5A, ReadWord(host, word + 5 * 4));
            Assert.Equal(0, Volatile.Read(ref released));
            // The draw is behind the gate: its target is still the zeros written above.
            Assert.Equal(0u, BitConverter.ToUInt32(rig.Memory.ReadRaw(target, 4)));
            var counters = host.WriteFenceCounters;
            Assert.True(counters.Waits + counters.Reads > plantedBefore.Waits + plantedBefore.Reads, $"fence counters {counters}");
        }
        finally
        {
            host.WriteFencePlantedHook = null;
            MetalNative.SendVoid(gate, SelSetSignaledValue, (nint)1);
        }

        rig.Drain();
        Assert.Equal(0xFF0000FFu, rig.ReadImage<uint>(target, W, H)[(H / 2 * W) + (W / 2)]);
        watchdog.Dispose();
        MetalNative.SendVoid(gate, SelRelease);
        Assert.Empty(rig.Fatals);
    }

    private static void EncodeDenseAliasThroughTheHost(MetalRenderHost host)
    {
        using var harness = new MetalTransferHarness(DeviceOf(host));
        // A reshaping alias: no blit can do it, so it takes the dense compute path.
        var source = MetalImageTransferTests.AliasDescription(SharpEmu.Libs.Gpu.Images.GuestTileMode.RenderTarget, 256, 256, 16);
        var target = MetalImageTransferTests.AliasDescription(SharpEmu.Libs.Gpu.Images.GuestTileMode.Linear, 512, 512, 4);
        Assert.Equal(source.Data.Size, target.Data.Size);
        var sourceTexture = harness.Texture(harness.Transfer.ShapeFor(source));
        var targetTexture = harness.Texture(harness.Transfer.ShapeFor(target));
        var imbalancesBefore = host.ContextEncoderImbalances;
        Assert.True(harness.Transfer.TryEncodeFusedAlias(host, source, sourceTexture, target, targetTexture, out var refusal), refusal);
        Assert.Equal(0, host.ContextEncodersOpen);
        host.FlushAndWaitForGpu();
        host.PollGpuCompletions();
        Assert.Equal(imbalancesBefore, host.ContextEncoderImbalances);
    }

    // A write after the remembered boundary, in the encoder whose end plants the lazy fence, is not stamped with that
    // fence (only records noted up to the boundary are): a read of the word it rewrote waits for the whole buffer and
    // sees the second write, not the first.
    [Fact]
    public void AWriteRecordedAfterTheRememberedBoundaryReadsAsTheLaterWrite()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var host = rig.Host;
        var word = rig.Memory.Allocate(Words * 4, 256);
        var first = rig.Dispatch(new ScenePm4(), ScenePrograms.StoreGlobalId, Descriptors.Buffer(word, 4, Words, format: 20), 1).ToArray();
        // The same words again, one further on, then a draw in the same submission ends the shared compute encoder.
        var target = rig.ColorTarget(W, H);
        var second = rig.DrawMesh(
            rig.Dispatch(new ScenePm4(), ScenePrograms.StoreGlobalId, Descriptors.Buffer(word + 4, 4, Words - 1, format: 20), 1),
            new SceneState(W, H).ColorTarget(0, target, W, H), SceneDraws.Quad(0.5f, 0f, 1f, 0f)).ToArray();
        rig.Submit(first);
        rig.Submit(second);
        rig.Memory.Write(word, new byte[Words * 4]);
        var before = host.WriteFenceCounters;

        RunBoth(rig, first, second);
        // word + 4 * 5 holds the second dispatch's thread 4.
        Assert.Equal(4u ^ 0x5A5A, ReadWord(host, word + 5 * 4));
        Output.WriteLine($"fence counters before={before} after={host.WriteFenceCounters} lazy={host.LazyWriteFenceCounters}");
        rig.Drain();
        Assert.Equal(0u ^ 0x5A5A, BitConverter.ToUInt32(rig.Memory.ReadRaw(word, 4)));
        Assert.Equal(4u ^ 0x5A5A, BitConverter.ToUInt32(rig.Memory.ReadRaw(word + 5 * 4, 4)));
        Assert.Empty(rig.Fatals);
    }

    // Occlusion prefix sums owed at a commit: with a guest compute encoder open they go at its end, with a pass open
    // (the encoder that ended last) they ride the label landing's scatter encoder. Either way one encoder fewer per
    // landing, and the dumped counts and the dispatch's words are the same.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void OwedOcclusionSumsLandInAnEncoderThatIsOpenedAnyway(bool computeLast)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var host = rig.Host;
        host.NativeOcclusionEnabled = true;
        const uint size = 32;
        var target = rig.ColorTarget(size, size);
        var query = rig.Memory.Allocate(256, 64);
        var word = rig.Memory.Allocate(Words * 4, 256);
        var state = new SceneState(size, size).ColorTarget(0, target, size, size);
        state.Context[Cx.DbCountControl] = 1u << 8;
        var pm4 = new ScenePm4();
        pm4.EventWithAddress(ScenePm4.EventPixelPipeStatDump, 1, query);
        rig.DrawMesh(pm4, state, SceneDraws.Quad(0.1f, 1, 0, 0));
        pm4.EventWithAddress(ScenePm4.EventPixelPipeStatDump, 1, query + 8);
        if (computeLast)
        {
            rig.Dispatch(pm4, ScenePrograms.StoreGlobalId, Descriptors.Buffer(word, 4, Words, format: 20), 1);
        }

        var words = pm4.ToArray();
        rig.Submit(words);

        var results = new Dictionary<bool, (Layout Layout, byte[] Bytes, long Folded, long Riding)>();
        foreach (var fold in new[] { false, true })
        {
            host.OcclusionSumsInEncoder = fold;
            rig.Memory.Write(query, new byte[256]);
            rig.Memory.Write(word, new byte[Words * 4]);
            rig.Memory.Write(target, new byte[SceneDraws.LinearPitchBytes(size, 4) * size]);
            var folded = host.OcclusionSumsFoldedInEncoder;
            var riding = host.OcclusionSumsWithLabels;
            var layout = Measure(host, () => rig.Submit(words));
            // The dumps carry the queue's running count, which every run raises: the pair's difference is what is compared.
            var dumped = rig.Memory.ReadRaw(query, 16);
            var begin = BitConverter.ToUInt64(dumped, 0);
            var end = BitConverter.ToUInt64(dumped, 8);
            const ulong ready = 1UL << 63;
            Assert.Equal(ready, begin & ready);
            Assert.Equal(ready, end & ready);
            Assert.Equal((ulong)size * size, (end & ~ready) - (begin & ~ready));
            var bytes = Snapshot(rig, (query + 16, 240), (word, Words * 4), (target, SceneDraws.LinearPitchBytes(size, 4) * size));
            results[fold] = (layout, bytes, host.OcclusionSumsFoldedInEncoder - folded, host.OcclusionSumsWithLabels - riding);
            Output.WriteLine($"fold={fold} compute_last={computeLast} compute_encoders={layout.ComputeEncoders} " +
                $"ordered_encoders={layout.OrderedEncoders} folded={results[fold].Folded} riding={results[fold].Riding}");
        }

        var on = results[true];
        var off = results[false];
        Assert.Equal(0, off.Folded + off.Riding);
        Assert.Equal(1, computeLast ? on.Folded : on.Riding);
        Assert.Equal(off.Layout.OrderedEncoders - 1, on.Layout.OrderedEncoders);
        Assert.Equal(off.Bytes, on.Bytes);
        if (computeLast)
        {
            AssertStored(on.Bytes, 240, Words);
        }

        Assert.Empty(rig.Fatals);
    }

    internal static Layout Measure(MetalRenderHost host, Action run)
    {
        _ = host.TakeEncoderBarriers();
        var compute = host.ComputeEncodersOpenedForTest;
        run();
        return new Layout(host.ComputeEncodersOpenedForTest - compute, host.TakeEncoderBarriers());
    }

    internal static byte[] Snapshot(SceneRig rig, params (ulong Address, uint Size)[] ranges)
    {
        var bytes = new List<byte>();
        foreach (var (address, size) in ranges)
        {
            bytes.AddRange(rig.Memory.ReadRaw(address, (int)size));
        }

        return [.. bytes];
    }

    private static void AssertStored(byte[] bytes, int offset, uint count)
    {
        for (var index = 0u; index < count; index++)
        {
            Assert.Equal(index ^ 0x5A5A, BitConverter.ToUInt32(bytes, offset + (int)(index * 4)));
        }
    }

    private static (ulong Word, ulong Later, uint[] Writer, uint[] Consumer) WriterAndLater(SceneRig rig)
    {
        var word = rig.Memory.Allocate(Words * 4, 256);
        var later = rig.Memory.Allocate(Words * 4 * LaterGroups, 0x10000);
        var writer = rig.Dispatch(new ScenePm4(), ScenePrograms.StoreGlobalId, Descriptors.Buffer(word, 4, Words, format: 20), 1).ToArray();
        var consumer = rig.Dispatch(new ScenePm4(), ScenePrograms.StoreGlobalId,
            Descriptors.Buffer(later, 4, Words * LaterGroups, format: 20), LaterGroups).ToArray();
        rig.Submit(writer);
        rig.Submit(consumer);
        return (word, later, writer, consumer);
    }

    private static void RunBoth(SceneRig rig, uint[] first, uint[] second)
    {
        rig.Enqueue(first);
        rig.Enqueue(second);
        rig.RecordPending();
        Assert.False(rig.Host.CommandStream.HasPending);
    }

    private static uint ReadWord(MetalRenderHost host, ulong address)
    {
        Span<byte> bytes = stackalloc byte[4];
        Assert.True(host.TryReadGuest(address, bytes));
        return BitConverter.ToUInt32(bytes);
    }

    private static nint DeviceOf(MetalRenderHost host) => ((IMetalImageCacheOwner)host).Device;

    private static IDisposable Watchdog(nint gate, Action fired)
    {
        var cancel = new CancellationTokenSource();
        var thread = new Thread(() =>
        {
            if (!cancel.Token.WaitHandle.WaitOne(WatchdogMilliseconds))
            {
                fired();
                MetalNative.SendVoid(gate, SelSetSignaledValue, (nint)1);
            }
        }) { IsBackground = true };
        thread.Start();
        return new WatchdogStop(cancel, thread);
    }

    private sealed class WatchdogStop(CancellationTokenSource cancel, Thread thread) : IDisposable
    {
        private int _stopped;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _stopped, 1) != 0)
            {
                return;
            }

            cancel.Cancel();
            thread.Join();
            cancel.Dispose();
        }
    }
}
