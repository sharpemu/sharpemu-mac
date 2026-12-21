// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// The race the global encoder fence closed (MetalRenderHost.EncoderOrdering; Black Myth: Wukong's black blocks, commits
/// 24cd3ace1 and 4ab174d18): a compute encoder reads, through an untracked guest window, what the compute encoder two
/// encoders before it wrote, with a small render pass between them in the same command buffer. Without an ordering Metal
/// lets the reader start while the writer's last groups are still storing. Any scheme that narrows the fence (per-resource
/// fences, a vertex stage that waits only on a real dependency) has to keep this scene exact; with the ordering off it
/// is the reproduction, and the counts it prints are what a narrower scheme must keep at zero.
/// </summary>
public sealed class EncoderFenceRaceSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint BufferFormat = 20;
    // 32 MiB of stores: long enough that the reader, two encoders later, could start before the writer ends.
    private const uint WriterGroups = 131072;
    private const uint ReaderThreads = 128;
    private const int Rounds = 32;
    private const uint Size = 16;

    // pass: a small render pass between writer and reader; otherwise the two are coalesced guest submissions and an
    // eager write fence (SHARPEMU_METAL_V2_LAZY_WRITE_FENCES=0) ends the writer's compute encoder between them.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AReaderInTheEncoderAfterItsWriterSeesEveryStoreWithTheFence(bool pass)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        Assert.Equal(MetalRenderHost.EncoderOrderingMode.Fence, rig.Host.EncoderOrdering);
        var stale = RunRace(rig, pass);
        Output.WriteLine($"fence pass={pass}: stale reader words in {stale.Rounds}/{Rounds} rounds, {stale.Words} words");
        Assert.Equal(0, stale.Words);
        Assert.Empty(rig.Fatals);
    }

    // The reproduction. It is a measurement, not a gate: whether the GPU overlaps the encoders depends on the device and
    // its load, so it asserts only that the scene ran; SHARPEMU_TEST_EXPECT_ENCODER_RACE=1 turns it into a gate that
    // requires the race to show (what a change claiming to keep the race closed must be checked against first).
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void WithoutAnEncoderOrderingTheReaderCanSeeTheWriterUnfinished(bool pass)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.EncoderOrdering = MetalRenderHost.EncoderOrderingMode.None;
        var stale = RunRace(rig, pass);
        Output.WriteLine($"none pass={pass}: stale reader words in {stale.Rounds}/{Rounds} rounds, {stale.Words} words");
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_EXPECT_ENCODER_RACE") == "1")
        {
            Assert.True(stale.Rounds > 0, "the reader never saw the writer unfinished with the encoder ordering off");
        }

        Assert.Empty(rig.Fatals);
    }

    private (int Rounds, long Words) RunRace(SceneRig rig, bool pass)
    {
        var words = WriterGroups * 64;
        // The reader's stores land 1 KiB past what it loads, so the buffer has that much room after the writer's records.
        var data = rig.Memory.Allocate((ulong)words * 4 + 1024, 0x10000);
        var returned = rig.Memory.Allocate(ReaderThreads * 4, 256);
        var target = rig.ColorTarget(Size, Size);
        // The writer's last groups are the ones the reader loads.
        var tail = data + (ulong)(words - ReaderThreads) * 4;
        var writer = rig.Dispatch(new ScenePm4(), ScenePrograms.StoreGlobalId, Descriptors.Buffer(data, 4, words, BufferFormat), WriterGroups);
        var reader = pass
            ? rig.DrawMesh(writer, new SceneState(Size, Size).ColorTarget(0, target, Size, Size), SceneDraws.Quad(0.5f, 0f, 0f, 1f))
            : new ScenePm4();
        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(ComputeScenePrograms.GlobalLoadStore), 64, 1, 1,
            [Descriptors.Lo(tail), Descriptors.Hi(tail), 0, 0, .. Descriptors.Buffer(returned, 4, ReaderThreads, BufferFormat)], true);
        state.Emit(reader).DispatchDirect(ReaderThreads / 64, 1, 1);
        var writerStream = writer.ToArray();
        var readerStream = reader.ToArray();
        rig.Host.LazyWriteFences = pass;
        // Compiled once first, so no round parks on a pipeline.
        Run(rig, pass, writerStream, readerStream);

        var staleRounds = 0;
        var staleWords = 0L;
        var zeros = new byte[(ulong)words * 4 + 1024];
        for (var round = 0; round < Rounds; round++)
        {
            rig.Memory.Write(data, zeros);
            rig.Memory.Write(returned, new byte[ReaderThreads * 4]);
            Run(rig, pass, writerStream, readerStream);
            var values = rig.Memory.ReadRaw(returned, (int)ReaderThreads * 4);
            var stale = 0;
            for (var index = 0u; index < ReaderThreads; index++)
            {
                var expected = ((words - ReaderThreads + index) ^ 0x5A5Au) + 1000u;
                if (BitConverter.ToUInt32(values, (int)(index * 4)) != expected)
                {
                    stale++;
                }
            }

            // The writer itself always completes: only the reader's view of it can be early.
            Assert.Equal((words - 1) ^ 0x5A5Au, BitConverter.ToUInt32(rig.Memory.ReadRaw(data + (ulong)(words - 1) * 4, 4)));
            if (stale != 0)
            {
                staleRounds++;
                staleWords += stale;
            }

        }

        return (staleRounds, staleWords);
    }

    // With the pass the writer's stream holds the draw and the reader: one submission. Without, two submissions coalesced
    // into one command buffer.
    private static void Run(SceneRig rig, bool pass, uint[] writer, uint[] reader)
    {
        if (pass)
        {
            rig.Submit(writer);
            return;
        }

        rig.Enqueue(writer);
        rig.Enqueue(reader);
        rig.RecordPending();
        rig.Drain();
    }
}
