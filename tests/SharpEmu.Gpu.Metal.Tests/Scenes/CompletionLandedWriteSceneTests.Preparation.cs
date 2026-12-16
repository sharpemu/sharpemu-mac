// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

public sealed partial class CompletionLandedWriteSceneTests
{
    private const uint Green = 0xFF00FF00;

    // A triangle fan in one colour: the hub, then the rim in order (each rim pair and the hub is a triangle).
    private static SceneVertex[] Fan(float r, float g, float b, params (float X, float Y)[] points) =>
        [.. points.Select(point => SceneVertex.At(point.X, point.Y, 0.5f, r, g, b, 1))];

    // A fan over the whole viewport with `rim` rim vertices along its edge: 3 * (rim - 1) generated indices.
    private static SceneVertex[] WideFan(int rim, float r, float g, float b)
    {
        var points = new (float X, float Y)[rim + 1];
        points[0] = (0, 0);
        for (var index = 0; index < rim; index++)
        {
            // Around the square's edge, the last rim vertex back on the first.
            var t = 4f * index / (rim - 1);
            var side = Math.Min((int)t, 3);
            var along = -1 + (2 * (t - side));
            points[index + 1] = side switch
            {
                0 => (along, -1f),
                1 => (1f, along),
                2 => (-along, 1f),
                _ => (-1f, -along),
            };
        }

        return Fan(r, g, b, points);
    }

    private static SceneState FanState(ulong target)
    {
        var state = new SceneState(Side, Side).ColorTarget(0, target, Side, Side);
        state.Uconfig[Uc.VgtPrimitiveType] = Prim.TriangleFan;
        return state;
    }

    /// <summary>
    /// A triangle fan into a colour target WRITE_DATA wrote into. The fan's indices are made on the host and uploaded to
    /// the transient ring when the draw acquires its index buffer, before it acquires the target; the target's reader
    /// waits for the store (GPU labels off). The rings are full when it waits (the wrap a busy frame reaches), so the next
    /// reservation recycles one the GPU is done with. A second, larger fan follows into another target. Without the pass
    /// before the preparation the wait committed the buffer the first fan's indices were reserved in and waited for it,
    /// so the ring holding them counted as free while the fan, recorded into the next buffer, had not drawn yet: the
    /// next reservations (the fan's own argument and push data, the second fan's indices) went over them and the first
    /// fan drew nothing of the right half; with the rings left as they were the same run kept the picture and only the
    /// commit counter told. Now the store lands before the first fan's preparation opens (IRenderHost.LandOwedStoresBeforePreparation)
    /// and its indices are reserved in the buffer that draws it. The owed clock label holds the write behind it on the
    /// host path with GPU labels on as well, so every row takes the completion-landed store.
    /// </summary>
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void APreparationKeepsTheRingSpaceItTookWhenAStoreLandsUnderItsTarget(bool gpuLabels, bool labelsAtCommit)
    {
        using var rig = CreateRig(gpuLabels, labelsAtCommit);
        if (rig is null) return;
        var target = rig.ColorTarget(Side, Side);
        var other = rig.ColorTarget(Side, Side);
        var pm4 = new ScenePm4();
        Busy(rig, pm4);
        rig.DrawMesh(pm4, new SceneState(Side, Side).ColorTarget(0, target, Side, Side), ColourQuad(-1, 1, 1, 0, 0));
        using var gate = new StoreGate(rig.Host);
        var release = rig.Host.CompletionStoreWaitForTest;
        var filled = 0;
        rig.Host.CompletionStoreWaitForTest = () =>
        {
            if (Interlocked.Exchange(ref filled, 1) == 0)
            {
                rig.Host.FillTransientRingsForTest();
            }

            release?.Invoke();
        };
        _ = rig.Host.TakeCompletionStoreCommitsInPreparation();
        // A clock the host owes (sampled when its completion runs): while one is owed the store's completion rides the
        // open buffer instead of committing it at the packet (MetalRenderHost.RidesNextCommit), so the reader's wait is
        // the one that commits.
        rig.Host.ClockSampling = EndOfPipeClockSampling.Completion;
        var clock = rig.Memory.Allocate(64, 0x100);
        pm4.Packet(0x49, 0x2Fu | (5u << 8), 3u << 29, (uint)clock, (uint)(clock >> 32), 0, 0, 0);
        WriteData(pm4, target, Written, Written, Written, Written);
        // The right half: two triangles round the hub at its bottom-left corner.
        rig.DrawMesh(pm4, FanState(target), Fan(0, 0, 1, (0, -1), (1, -1), (1, 1), (0, 1)));
        rig.DrawMesh(pm4, FanState(other), WideFan(16000, 0, 1, 0));
        rig.Submit(pm4);

        var image = rig.ReadImage(target, Side, Side);
        var wide = rig.ReadImage(other, Side, Side);
        for (uint y = 0; y < Side; y++)
        {
            for (uint x = 0; x < Side; x++)
            {
                var expected = x >= Side / 2 ? Drawn : y == 0 && x < 4 ? Written : Before;
                var pixel = SceneDraws.Pixel(image, Side, x, y);
                Assert.True(pixel == expected, $"fan ({x}, {y}): {SceneDraws.Hex(pixel)}, expected {SceneDraws.Hex(expected)}");
                pixel = SceneDraws.Pixel(wide, Side, x, y);
                Assert.True(pixel == Green, $"wide fan ({x}, {y}): {SceneDraws.Hex(pixel)}, expected {SceneDraws.Hex(Green)}");
            }
        }

        AssertOrdered(rig, gate, gpuLabels);
        Assert.Equal(0L, rig.Host.TakeCompletionStoreCommitsInPreparation());
        if (!gpuLabels)
        {
            Assert.Equal(1, Volatile.Read(ref filled));
        }
    }

    private static int Lines(string text, string phrase) =>
        text.Split('\n').Count(line => line.Contains(phrase, StringComparison.Ordinal));

    /// <summary>
    /// The order-failure error lines (a reader the completion queue stopping left unordered, a window view bound over a
    /// held write, a reader that commits inside a draw's preparation, an image upload that read a store's bytes before it
    /// landed) are printed once per host and counted every time:
    /// a queue stopping with stores pending reaches every reader, and a line per reader flooded the log.
    /// </summary>
    [Fact]
    public void EachOrderFailureErrorLineIsPrintedOncePerHostAndCountedEveryTime()
    {
        const string unlanded = "was recorded before the command-processor store";
        const string windowView = "was bound before a held GPU write";
        const string inPreparation = "inside a draw's preparation commits";
        const string earlyUpload = "An image upload read guest bytes before";
        using var rig = CreateRig(gpuLabels: false);
        if (rig is null) return;
        using var other = CreateRig(gpuLabels: false)!;
        foreach (var (host, notes) in new[] { (rig.Host, 3), (other.Host, 1) })
        {
            var lines = new StringWriter();
            host.ErrorLines = lines;
            _ = host.TakeCompletionStoreOrderFailures();
            _ = host.TakeWindowViewOrderFailures();
            _ = host.TakeCompletionStoreCommitsInPreparation();
            _ = host.TakeCompletionStoreEarlyUploads();
            IMetalImageCacheOwner owner = host;
            for (var note = 0; note < notes; note++)
            {
                host.NoteUnlandedAfterWait(0x10000, 4, 0x10000, 4, 7);
                owner.NoteWindowViewOverHeldWrite(0x20000, 64);
                host.NoteCommitInsidePreparation(0x30000, 16, 9);
                host.NoteUploadBeforeCompletionStore(0x40000, 256, 0x40000, 4, 11);
            }

            var text = lines.ToString();
            Assert.Equal(1, Lines(text, unlanded));
            Assert.Equal(1, Lines(text, windowView));
            Assert.Equal(1, Lines(text, inPreparation));
            Assert.Equal(1, Lines(text, earlyUpload));
            Assert.Equal(notes, host.TakeCompletionStoreOrderFailures());
            Assert.Equal(notes, host.TakeWindowViewOrderFailures());
            Assert.Equal(notes, host.TakeCompletionStoreCommitsInPreparation());
            Assert.Equal(notes, host.TakeCompletionStoreEarlyUploads());
        }
    }
}
