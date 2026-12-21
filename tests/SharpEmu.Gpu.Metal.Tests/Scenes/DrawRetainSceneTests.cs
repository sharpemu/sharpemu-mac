// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Retained draw records (SHARPEMU_DRAW_RETAIN, RenderRecorder.Retain.cs, MetalRenderHost.Retain.cs) over a
/// Demon's Souls-shaped stream: every draw alternates with a draw of other programs (so the adjacent replay never takes
/// it), reads its colour from a flattened table or samples a cached texture, and the same draws come again frame after
/// frame, each frame in a command buffer of its own. Retain on, off and under verify render the same target bytes
/// after every frame, also in frames where an input of a retained draw changes under it: a texture the CPU rewrites
/// (refused: images), a table that moves to another address with the same words (a hit, the pointer patched), a table
/// word that changes (no entry: another key), user data that changes (a hit with the new user data), and a texture
/// the GPU writes (refused: images).
/// </summary>
public sealed partial class DrawRetainSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private static readonly bool EngineReplayOff = Environment.GetEnvironmentVariable("SHARPEMU_DRAW_REPLAY") == "0";

    private const uint Width = 16;
    private const uint Rgba8 = 56;
    private const uint TextureSize = 8;
    private const uint TiledMode = 27;
    private const uint TextureBytes = 0x10000;
    private const int StripeCount = 8;

    // MRT0 = the four user-data words s[0:3] as floats.
    private static readonly uint[] ConstantColor =
    [
        0x7E040200, 0x7E060201, 0x7E080202, 0x7E0A0203,
        0xF800180F, 0x05040302,
        0xBF810000,
    ];

    // MRT0 = the 2D image T# s[0:7] sampled through S# s[8:11] at PARAM0.xy (m0 is s16).
    private static readonly uint[] Sample =
    [
        0xBEFC0310, 0xC8080000, 0xC8090001, 0xC80C0100, 0xC80D0101, 0xC8100200, 0xC8110201,
        0xF0800F08, 0x00400802,
        0xBF8C3F70,
        0xF800180F, 0x0B0A0908,
        0xBF810000,
    ];

    // MRT0 = the four words the table at s[4:5] holds, as floats.
    private static readonly uint[] TableColour =
    [
        0xF4080202, 0xFA000000,
        0xBF8CC07F,
        0x7E040208, 0x7E060209, 0x7E08020A, 0x7E0A020B,
        0xF800180F, 0x05040302,
        0xBF810000,
    ];

    private static readonly SceneVertex[] Quad =
    [
        SceneVertex.At(-1, -1, 0.5f, 0, 1, 0, 1), SceneVertex.At(1, -1, 0.5f, 1, 1, 0, 1),
        SceneVertex.At(-1, 1, 0.5f, 0, 0, 0, 1), SceneVertex.At(-1, 1, 0.5f, 0, 0, 0, 1),
        SceneVertex.At(1, -1, 0.5f, 1, 1, 0, 1), SceneVertex.At(1, 1, 0.5f, 1, 0, 0, 1),
    ];

    private static uint[] Colour(float r, float g, float b) => [SceneState.F(r), SceneState.F(g), SceneState.F(b), SceneState.F(1)];

    private static readonly Regex CounterPattern = new(@"(?<name>[a-z_]+)[:=](?<value>\d+)", RegexOptions.Compiled);

    private sealed class RetainMode : IDisposable
    {
        private readonly DrawRetain.RetainMode _previous = DrawRetain.Mode;

        public RetainMode(DrawRetain.RetainMode mode)
        {
            DrawRetain.Mode = mode;
            _ = DrawRetain.TakeReport();
        }

        public void Dispose() => DrawRetain.Mode = _previous;
    }

    // The scene's inputs, changed between frames by the frame plan.
    private sealed class World
    {
        public required SceneRig Rig;
        public required uint[] Mesh;
        public required ulong Vertex;
        public required ulong Target;
        public required SceneState State;
        public required ulong[] Tables;
        public required ulong Texture;
        public int Table;
        public float Constant = 0.25f;
    }

    private static void FillTexture(SceneRig rig, ulong address, uint abgr)
    {
        var texels = new uint[TextureBytes / 4];
        Array.Fill(texels, abgr);
        rig.Memory.Write(address, MemoryMarshal.AsBytes(texels.AsSpan()));
    }

    private static void Draw(World world, ScenePm4 pm4, int stripe, uint[] program, uint[] userData)
    {
        stripe %= StripeCount;
        world.State.ScreenScissor(stripe * 2, 0, stripe * 2 + 2, (int)Width);
        world.State.VertexShader(world.Vertex, world.Mesh);
        world.State.PixelShader(world.Rig.Program(program), userData);
        world.State.Emit(pm4);
        pm4.NumInstances(1);
        pm4.DrawAuto((uint)Quad.Length);
    }

    // One frame: stripes alternate a table draw, a texture draw and a constant-colour draw, so no draw has the programs
    // of the draw before it.
    private static void Frame(World world, int draws = StripeCount, bool settle = false)
    {
        var pm4 = new ScenePm4();
        var table = world.Tables[world.Table];
        for (var stripe = 0; stripe < draws; stripe++)
        {
            switch (stripe % 3)
            {
                case 0:
                    Draw(world, pm4, stripe, TableColour, [0, 0, 0, 0, (uint)table, (uint)(table >> 32)]);
                    break;
                case 1:
                    Draw(world, pm4, stripe, Sample,
                        [.. Descriptors.Texture(world.Texture, Rgba8, TextureSize, TextureSize, tileMode: TiledMode), .. Descriptors.Sampler(), 0, 0, 0, 0]);
                    break;
                default:
                    Draw(world, pm4, stripe, ConstantColor, Colour(world.Constant, 0.5f, 1));
                    break;
            }
        }

        if (settle)
        {
            // The command thread and the resolver run the frame ahead before the worker records it, so the worker's
            // time per draw holds no wait for a resolution (the game's resolver is ahead of most draws).
            world.Rig.Enqueue(pm4.ToArray());
            Thread.Sleep(40);
            world.Rig.Drain();
        }
        else
        {
            world.Rig.Submit(pm4);
        }

        // Each frame in a command buffer of its own, as the game's frames are.
        world.Rig.Host.FlushAndWaitForGpu();
    }

    private World CreateWorld(SceneRig rig)
    {
        var tables = new ulong[2];
        for (var index = 0; index < tables.Length; index++)
        {
            tables[index] = rig.Memory.Allocate(256, 256);
            rig.Memory.Write<uint>(tables[index], Colour(1, 0, 0));
        }

        var texture = rig.Memory.Allocate(TextureBytes, 0x10000);
        FillTexture(rig, texture, 0xFF00FF00);
        var target = rig.ColorTarget(Width, Width, 16, 0xFF);
        return new World
        {
            Rig = rig,
            Mesh = rig.UploadMesh(Quad),
            Vertex = rig.Program(ScenePrograms.FetchVertex),
            Target = target,
            State = new SceneState(Width, Width).ColorTarget(0, target, Width, Width, format: 14, numberType: 7),
            Tables = tables,
            Texture = texture,
        };
    }

    // SHARPEMU_DRAW_RETAIN_BENCH=1: wall time per draw of frames of 600 alternating draws, retain off and on in ABBA
    // order (the whole recording path of the scene rig, so an upper bound of what a hit saves on the worker).
    [Fact]
    public void Bench()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_DRAW_RETAIN_BENCH") != "1" || EngineReplayOff)
        {
            return;
        }

        const int draws = 600;
        const int frames = 30;
        double Arm(DrawRetain.RetainMode mode)
        {
            using var retain = new RetainMode(mode);
            using var rig = CreateRig()!;
            var world = CreateWorld(rig);
            for (var warm = 0; warm < 5; warm++)
            {
                Frame(world, draws);
            }

            var watch = System.Diagnostics.Stopwatch.StartNew();
            for (var frame = 0; frame < frames; frame++)
            {
                Frame(world, draws);
            }

            var us = watch.Elapsed.TotalMicroseconds / (frames * draws);
            Output.WriteLine($"{mode}: {us:F2} us/draw {DrawRetain.TakeReport()} host={rig.Host.RetainCounts}");
            Assert.Empty(rig.Fatals);
            return us;
        }

        _ = Arm(DrawRetain.RetainMode.Off);
        var off = new List<double>();
        var on = new List<double>();
        for (var round = 0; round < 2; round++)
        {
            off.Add(Arm(DrawRetain.RetainMode.Off));
            on.Add(Arm(DrawRetain.RetainMode.On));
            on.Add(Arm(DrawRetain.RetainMode.On));
            off.Add(Arm(DrawRetain.RetainMode.Off));
        }

        off.Sort();
        on.Sort();
        Output.WriteLine($"bench: off median={(off[1] + off[2]) / 2:F2} on median={(on[1] + on[2]) / 2:F2} us/draw " +
            $"(off=[{string.Join(' ', off.Select(value => value.ToString("F2")))}] on=[{string.Join(' ', on.Select(value => value.ToString("F2")))}])");
    }

    // SHARPEMU_DRAW_RETAIN_SPLIT=1: the worker's time per draw item (DrawCostSplit; with SHARPEMU_DIAG_DRAW_COST=steps
    // split into the steps a retained hit passes) and, with SHARPEMU_PROFILE_RENDER=1, the self time per render phase
    // per draw, over frames of 600 alternating draws, retain off and on in ABBA order. Each frame is handed to the
    // command thread and resolver 40 ms before the worker records it, so the worker's time holds no resolver wait. On,
    // almost every draw of a measured frame is a retained hit.
    [Fact]
    public void HitCostSplit()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_DRAW_RETAIN_SPLIT") != "1" || EngineReplayOff)
        {
            return;
        }

        const int draws = 600;
        const int frames = 40;
        var phases = Enum.GetValues<SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase>()
            .Where(phase => phase != SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.Count).ToArray();
        var phaseTicks = typeof(SharpEmu.Libs.VideoOut.RenderPhaseProfile)
            .GetMethod("PhaseTicks", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)!
            .CreateDelegate<Func<SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase, long>>();
        void Arm(DrawRetain.RetainMode mode)
        {
            using var retain = new RetainMode(mode);
            using var rig = CreateRig()!;
            var world = CreateWorld(rig);
            for (var warm = 0; warm < 5; warm++)
            {
                Frame(world, draws);
            }

            _ = DrawCostSplit.TakeReport();
            _ = DrawRetain.TakeReport();
            var before = phases.Select(phaseTicks).ToArray();
            var watch = System.Diagnostics.Stopwatch.StartNew();
            for (var frame = 0; frame < frames; frame++)
            {
                Frame(world, draws, settle: true);
            }

            var us = watch.Elapsed.TotalMicroseconds / (frames * draws);
            var split = string.Join(" ", phases.Select((phase, index) =>
                    (phase, us: (phaseTicks(phase) - before[index]) * 1e6 /
                        System.Diagnostics.Stopwatch.Frequency / (frames * draws)))
                .Where(pair => pair.us >= 0.01).OrderByDescending(pair => pair.us).Select(pair => $"{pair.phase}={pair.us:F3}"));
            Output.WriteLine($"{mode}: wall {us:F2} us/draw {DrawCostSplit.TakeReport()} {DrawRetain.TakeReport()}");
            Output.WriteLine($"{mode}: phases us/draw {split}");
            Assert.Empty(rig.Fatals);
        }

        Arm(DrawRetain.RetainMode.Off);
        for (var round = 0; round < 2; round++)
        {
            Arm(DrawRetain.RetainMode.Off);
            Arm(DrawRetain.RetainMode.On);
            Arm(DrawRetain.RetainMode.On);
            Arm(DrawRetain.RetainMode.Off);
        }
    }

    // The frame plan: what changes before each frame. Returns the target bytes after each frame and the counters.
    private List<byte[]> RenderFrames(DrawRetain.RetainMode mode, out Dictionary<string, long> counters, out long served,
        int liveAt = -1, DrawRetain.RetainMode liveTo = DrawRetain.RetainMode.Off)
    {
        using var retain = new RetainMode(mode);
        // A live change (DrawRetainSceneTests.Live.cs) goes through the live switch, from the mode the run starts in.
        using var live = liveAt >= 0 ? new LiveMode(mode) : null;
        using var rig = CreateRig()!;
        var tables = new ulong[2];
        for (var index = 0; index < tables.Length; index++)
        {
            tables[index] = rig.Memory.Allocate(256, 256);
            rig.Memory.Write<uint>(tables[index], Colour(1, 0, 0));
        }

        var texture = rig.Memory.Allocate(TextureBytes, 0x10000);
        FillTexture(rig, texture, 0xFF00FF00);
        var target = rig.ColorTarget(Width, Width, 16, 0xFF);
        var world = new World
        {
            Rig = rig,
            Mesh = rig.UploadMesh(Quad),
            Vertex = rig.Program(ScenePrograms.FetchVertex),
            Target = target,
            State = new SceneState(Width, Width).ColorTarget(0, target, Width, Width, format: 14, numberType: 7),
            Tables = tables,
            Texture = texture,
        };

        var images = new List<byte[]>();
        Action[] plan =
        [
            () => { },
            () => { },
            // A texture the CPU rewrites under retained draws.
            () =>
            {
                FillTexture(rig, texture, 0xFFFF0000);
                rig.Host.ImageCache.InvalidateMemory(texture, TextureBytes);
            },
            () => { },
            // The table moves to another address with the same words (relocated).
            () => world.Table = 1,
            // A table word changes.
            () => rig.Memory.Write<uint>(tables[1], Colour(0, 0, 1)),
            // The user data of the constant draws changes.
            () => world.Constant = 0.75f,
            () => { },
        ];
        var frameIndex = 0;
        foreach (var change in plan)
        {
            if (frameIndex++ == liveAt)
            {
                // The worker's frame boundary (the rig runs the worker on this thread): the commit LiveAb.WorkerFrame makes.
                SharpEmu.HLE.Diagnostics.LiveSwitches.DrawRetain.SetNow((int)liveTo);
            }

            change();
            Frame(world);
            images.Add(rig.ReadImage(target, Width, Width, 16));
        }

        var lastImage = images[^1];
        float[] Pixel(int stripe) =>
            MemoryMarshal.Cast<byte, float>(lastImage.AsSpan()).Slice((int)((8 * Width + (uint)(stripe * 2 + 1)) * 4), 4).ToArray();
        AssertColour($"{mode} table", Pixel(0), 0, 0, 1);
        AssertColour($"{mode} texture", Pixel(1), 0, 0, 1);
        AssertColour($"{mode} constant", Pixel(2), 0.75f, 0.5f, 1);

        var report = DrawRetain.TakeReport();
        Output.WriteLine($"{mode}: {report} host={rig.Host.RetainCounts}");
        counters = new Dictionary<string, long>();
        foreach (Match match in CounterPattern.Matches(report))
        {
            counters[match.Groups["name"].Value] = long.Parse(match.Groups["value"].Value);
        }

        served = rig.Host.RetainCounts.Served;
        Assert.Empty(rig.Fatals);
        return images;
    }

    private static void AssertColour(string what, float[] actual, float r, float g, float b)
    {
        float[] expected = [r, g, b, 1];
        for (var channel = 0; channel < 4; channel++)
        {
            Assert.True(MathF.Abs(actual[channel] - expected[channel]) <= 0.01f,
                $"{what}: channel {channel} is {actual[channel]}, expected {expected[channel]}");
        }
    }

    private static long Count(Dictionary<string, long> counters, string name) => counters.TryGetValue(name, out var value) ? value : 0;

    // Retain on and off render the same bytes after every frame; on, draws of later frames are bound from the retained
    // captures of earlier ones, and each changed input is refused by name or found by its new key.
    [Fact]
    public void RetainedDrawsRenderAsTheFullPathAcrossFramesWhoseInputsChange()
    {
        if (EngineReplayOff)
        {
            Output.WriteLine("SHARPEMU_DRAW_REPLAY=0: the engine replays (and retains) nothing.");
            return;
        }

        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        var off = RenderFrames(DrawRetain.RetainMode.Off, out _, out var offServed);
        var on = RenderFrames(DrawRetain.RetainMode.On, out var counters, out var served);
        Assert.Equal(0, offServed);
        Assert.True(served >= 8, $"only {served} draws were bound from retained captures");
        Assert.Equal(served, Count(counters, "hits"));
        Assert.True(Count(counters, "images") >= 1, "the rewritten texture did not refuse its retained draws");
        Assert.True(Count(counters, "no_entry") >= 1, "the changed table word found an entry");
        for (var frame = 0; frame < off.Count; frame++)
        {
            Assert.True(off[frame].AsSpan().SequenceEqual(on[frame]), $"frame {frame}: retain on renders other bytes than off");
        }
    }

    // Under verify every draw a retained capture would serve takes the full path and the host compares what it bound
    // (argument bytes, push data, vertex buffers) with what the capture would have bound: no difference, and the
    // same bytes as off.
    [Fact]
    public void VerifyFindsNoDifferenceBetweenRetainedAndFullBindings()
    {
        if (EngineReplayOff)
        {
            return;
        }

        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        var off = RenderFrames(DrawRetain.RetainMode.Off, out _, out _);
        var verify = RenderFrames(DrawRetain.RetainMode.Verify, out var counters, out var served);
        Assert.Equal(0, served);
        Assert.True(Count(counters, "verified") >= 8, $"only {Count(counters, "verified")} retained draws were verified");
        for (var frame = 0; frame < off.Count; frame++)
        {
            Assert.True(off[frame].AsSpan().SequenceEqual(verify[frame]), $"frame {frame}: verify renders other bytes than off");
        }
    }
    // Verify is not vacuous: when what a retained capture would bind differs from what the full path bound (here one
    // argument byte of the capture's expectation flipped), the draw is refused loudly with the difference named.
    [Fact]
    public void VerifyRefusesARetainedDrawWhoseBindingsDiffer()
    {
        if (EngineReplayOff)
        {
            return;
        }

        using var retain = new RetainMode(DrawRetain.RetainMode.Verify);
        using var rig = CreateRig();
        if (rig is null) return;
        rig.Host.RetainExpectedArgumentsProbe = bytes => bytes[^1] ^= 0xFF;
        var world = CreateWorld(rig);
        Exception? thrown = null;
        for (var frame = 0; frame < 4 && rig.Fatals.Count == 0; frame++)
        {
            try
            {
                Frame(world);
            }
            catch (Exception exception)
            {
                thrown = exception;
            }
        }

        _ = DrawRetain.TakeReport();
        Assert.True(rig.Fatals.Count > 0, $"no refusal (thrown: {thrown?.Message ?? "nothing"})");
        Assert.Contains(rig.Fatals, message => message.Contains("differs from the full path", StringComparison.Ordinal));
    }

    // Verify keeps the capture a hit would have served instead of recapturing every verified draw: over frames whose
    // inputs do not change, verify makes exactly the captures =1 makes (the draws no capture serves), so it keeps
    // comparing the old captures =1 would serve.
    [Fact]
    public void VerifyKeepsComparingTheCaptureRetainWouldServe()
    {
        if (EngineReplayOff)
        {
            return;
        }

        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        var on = StableFrameCounters(DrawRetain.RetainMode.On);
        var verify = StableFrameCounters(DrawRetain.RetainMode.Verify);
        Assert.True(Count(verify, "verified") >= 6, $"only {Count(verify, "verified")} verified");
        Assert.True(Count(on, "hits") >= 6, $"only {Count(on, "hits")} hits");
        Assert.Equal(Count(on, "captures"), Count(verify, "captures"));
    }

    private Dictionary<string, long> StableFrameCounters(DrawRetain.RetainMode mode)
    {
        using var retain = new RetainMode(mode);
        using var rig = CreateRig()!;
        var world = CreateWorld(rig);
        Frame(world);
        Frame(world);
        _ = DrawRetain.TakeReport();
        for (var frame = 0; frame < 6; frame++)
        {
            Frame(world);
        }

        var report = DrawRetain.TakeReport();
        Output.WriteLine($"{mode}: {report}");
        Assert.Empty(rig.Fatals);
        return CounterPattern.Matches(report).ToDictionary(match => match.Groups["name"].Value, match => long.Parse(match.Groups["value"].Value));
    }

    // Verify counts a draw as verified only once its bindings compared equal. When the command buffer is committed
    // between the expectation and the full path's binds (here right after the expectation), the expected argument bytes
    // name the committed buffer's uploads and are not comparable: the comparison is skipped and counted, not refused.
    [Fact]
    public void VerifySkipsAComparisonACommitCameBetween()
    {
        if (EngineReplayOff)
        {
            return;
        }

        using var retain = new RetainMode(DrawRetain.RetainMode.Verify);
        using var rig = CreateRig();
        if (rig is null) return;
        var world = CreateWorld(rig);
        Frame(world);
        Frame(world);
        _ = DrawRetain.TakeReport();
        var skippedBefore = rig.Host.RetainVerifySkipped;
        rig.Host.RetainExpectedProbe = () => rig.Host.FlushCommandBuffer();
        Frame(world);
        rig.Host.RetainExpectedProbe = null;
        var report = DrawRetain.TakeReport();
        Output.WriteLine(report);
        var counters = CounterPattern.Matches(report).ToDictionary(match => match.Groups["name"].Value, match => long.Parse(match.Groups["value"].Value));
        Assert.Empty(rig.Fatals);
        Assert.True(Count(counters, "verify_skipped") >= 1, report);
        Assert.Equal(0, Count(counters, "verified"));
        Assert.Equal(Count(counters, "verify_skipped"), rig.Host.RetainVerifySkipped - skippedBefore);

        // Without a commit between, the same draws compare and count as verified.
        Frame(world);
        var after = CounterPattern.Matches(DrawRetain.TakeReport()).ToDictionary(match => match.Groups["name"].Value, match => long.Parse(match.Groups["value"].Value));
        Assert.True(Count(after, "verified") >= 1);
        Assert.Equal(0, Count(after, "verify_skipped"));
        Assert.Empty(rig.Fatals);
    }

    // A capture holds sampler handles; once the host's samplers are released and made anew (the sampler generation
    // moves), a retained draw is refused (samplers) and the full path binds the current ones.
    [Fact]
    public void ARetainedDrawIsRefusedOnceTheSamplersWereReleased()
    {
        if (EngineReplayOff)
        {
            return;
        }

        using var retain = new RetainMode(DrawRetain.RetainMode.On);
        using var rig = CreateRig();
        if (rig is null) return;
        var world = CreateWorld(rig);
        Frame(world);
        Frame(world);
        Assert.True(rig.Host.RetainCounts.Served > 0, "nothing was served from a retained capture");
        _ = DrawRetain.TakeReport();

        rig.Host.AdvanceSamplerGenerationForTest();
        Frame(world);
        var report = DrawRetain.TakeReport();
        Output.WriteLine(report);
        var counters = CounterPattern.Matches(report).ToDictionary(match => match.Groups["name"].Value, match => long.Parse(match.Groups["value"].Value));
        // Each capture made under the released samplers is refused once and its key captured again by the full path;
        // later draws of that key in the frame hit the new capture.
        Assert.True(Count(counters, "samplers") >= 1, report);
        Assert.True(Count(counters, "captures") >= Count(counters, "samplers"), report);
        Assert.Empty(rig.Fatals);
    }

    // A host movie that gains a frame after a draw was captured: the full path may now swap the draw's texture for a
    // decoded plane, so a retained draw is refused (host_movie) and the full path decides.
    [Fact]
    public void ARetainedDrawIsRefusedWhileAHostMovieHasAFrame()
    {
        if (EngineReplayOff)
        {
            return;
        }

        using var retain = new RetainMode(DrawRetain.RetainMode.On);
        using var rig = CreateRig();
        if (rig is null) return;
        var world = CreateWorld(rig);
        Frame(world);
        Frame(world);
        var servedBefore = rig.Host.RetainCounts.Served;
        Assert.True(servedBefore > 0, "nothing was served from a retained capture before the movie");
        _ = DrawRetain.TakeReport();

        rig.Host.AcceptHostMovieFrameForTest(new byte[64 * 64 * 4], 64, 64, 1);
        Frame(world);
        var report = DrawRetain.TakeReport();
        Output.WriteLine(report);
        var counters = CounterPattern.Matches(report).ToDictionary(match => match.Groups["name"].Value, match => long.Parse(match.Groups["value"].Value));
        Assert.True(Count(counters, "host_movie") >= 1, report);
        Assert.Equal(0, Count(counters, "hits"));
        Assert.Equal(servedBefore, rig.Host.RetainCounts.Served);
        Assert.Empty(rig.Fatals);
    }
}
