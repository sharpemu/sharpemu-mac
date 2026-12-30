// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Draw repeat (SHARPEMU_DRAW_REPEAT, DrawRepeat): an indexed draw issued right after another of its kind (direct, or
/// indirect with a final record) under the same registers is drawn again from the previous draw's bound state with its
/// own index range and counts, and renders exactly what the full path renders. Each condition the fast path checks
/// refuses it by name, and the draw takes the full path.
/// </summary>
public sealed partial class DrawRepeatSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Width = 16;
    private const int Stripes = 8;

    // MRT0 = the four user-data words s[0:3] as floats.
    private static readonly uint[] ConstantColor =
    [
        0x7E040200,                // v_mov_b32_e32 v2, s0
        0x7E060201,                // v_mov_b32_e32 v3, s1
        0x7E080202,                // v_mov_b32_e32 v4, s2
        0x7E0A0203,                // v_mov_b32_e32 v5, s3
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    // Every fragment stores s4 to record 0 of the V# in s[0:3], then MRT0 = green.
    private static readonly uint[] StoringGreen =
    [
        0x7E0C0204,                // v_mov_b32_e32 v6, s4
        0x7E0E0280,                // v_mov_b32_e32 v7, 0
        0xE0702000, 0x80000607,    // buffer_store_dword v6, v7, s[0:3], 0 idxen
        0x7E040280,                // v_mov_b32_e32 v2, 0
        0x7E0602F2,                // v_mov_b32_e32 v3, 1.0
        0x7E080280,                // v_mov_b32_e32 v4, 0
        0x7E0A02F2,                // v_mov_b32_e32 v5, 1.0
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    private static uint[] Colour(float r, float g, float b) => [SceneState.F(r), SceneState.F(g), SceneState.F(b), SceneState.F(1)];

    // Eight vertical stripes of two pixels, each a quad of its own four vertices; stripe s is indices 6s..6s+5.
    private sealed class StripeMesh
    {
        private readonly SceneRig _rig;
        private readonly List<SceneVertex> _vertices;
        private readonly uint[] _mesh;
        private readonly ulong _vertex;
        private readonly SceneState _state;

        public StripeMesh(SceneRig rig)
        {
            _rig = rig;
            var vertices = new List<SceneVertex>();
            var indices = new List<ushort>();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                var (left, right) = (-1f + stripe / 4f, -1f + (stripe + 1) / 4f);
                var first = (ushort)vertices.Count;
                vertices.Add(SceneVertex.At(left, -1, 0.5f, 0, 0, 0));
                vertices.Add(SceneVertex.At(right, -1, 0.5f, 0, 0, 0));
                vertices.Add(SceneVertex.At(left, 1, 0.5f, 0, 0, 0));
                vertices.Add(SceneVertex.At(right, 1, 0.5f, 0, 0, 0));
                indices.AddRange([first, (ushort)(first + 1), (ushort)(first + 2), (ushort)(first + 2), (ushort)(first + 1), (ushort)(first + 3)]);
            }

            _vertices = vertices;
            _mesh = rig.UploadMesh([.. vertices]);
            Indices = rig.Memory.Upload<ushort>([.. indices], 256);
            _vertex = rig.Program(ScenePrograms.FetchVertex);
            Target = rig.ColorTarget(Width, Width, 16, 0xFF);
            _state = new SceneState(Width, Width).ColorTarget(0, Target, Width, Width, format: 14, numberType: 7);
        }

        public ulong Target { get; }

        public ulong Indices { get; }

        // The registers of a run: programs, user data, targets.
        public void Registers(ScenePm4 pm4, float r, float g, float b)
        {
            _state.VertexShader(_vertex, _mesh);
            _state.PixelShader(_rig.Program(ConstantColor), Colour(r, g, b));
            _state.Emit(pm4);
            pm4.NumInstances(1);
            pm4.IndexType(0);
        }

        // The registers of draws with a pixel program and user data of the caller's.
        public void Programs(ScenePm4 pm4, uint[] program, uint[] userData)
        {
            _state.VertexShader(_vertex, _mesh);
            _state.PixelShader(_rig.Program(program), userData);
            _state.Emit(pm4);
            pm4.NumInstances(1);
            pm4.IndexType(0);
        }

        // The same with a vertex program and user data of the caller's.
        public void Programs(ScenePm4 pm4, ulong vertex, uint[] vertexUserData, uint[] program, uint[] userData)
        {
            _state.VertexShader(vertex, vertexUserData);
            _state.PixelShader(_rig.Program(program), userData);
            _state.Emit(pm4);
            pm4.NumInstances(1);
            pm4.IndexType(0);
        }

        // The stripes' vertices, four each, as the float4 positions of a vertex buffer.
        public float[] Positions => [.. _vertices.SelectMany(vertex => new[] { vertex.X, vertex.Y, vertex.Z, 1f })];

        // The stripes as triangle lists of six vertices each, as float4 positions.
        public float[] ListPositions => [.. Enumerable.Range(0, Stripes).SelectMany(stripe => new[] { 0, 1, 2, 2, 1, 3 }.Select(corner => _vertices[(stripe * 4) + corner]))
            .SelectMany(vertex => new[] { vertex.X, vertex.Y, vertex.Z, 1f })];

        // Its vertex programs are primitive shaders from here on.
        public void DrawPrimitiveShaders() => _state.PassthroughPrimitiveShader();

        // The same stripes in other buffers, each quad's upper vertices at another height.
        public uint[] MeshWithTop(float top) =>
            _rig.UploadMesh([.. _vertices.Select((vertex, index) => index % 4 < 2 ? vertex : SceneVertex.At(_vertices[index].X, top, 0.5f, 0, 0, 0))]);

        // Half a stripe: its first or its second triangle.
        public void Triangle(ScenePm4 pm4, int stripe, int triangle) =>
            pm4.DrawIndexed(Indices + (ulong)((stripe * 6) + (triangle * 3)) * 2, (uint)((Stripes * 6) - (stripe * 6) - (triangle * 3)), 3);

        // The runs over a depth target too: the colour draws of Registers, and depth-only draws with the same mesh.
        public void Depth(ulong address, CompareFunc function, bool write)
        {
            _state.DepthTarget(address, Width, Width, zFormat: 3).DepthControl(test: true, write, function);
        }

        public void DepthOnlyRegisters(ScenePm4 pm4, ulong address)
        {
            var state = new SceneState(Width, Width).DepthTarget(address, Width, Width, zFormat: 3)
                .DepthControl(test: true, write: true, CompareFunc.Always);
            state.Context[Cx.CbTargetMask] = 0;
            state.Context[Cx.CbShaderMask] = 0;
            state.Context[Cx.SpiShaderColFormat] = 0;
            state.VertexShader(_vertex, _mesh);
            state.PixelShader(0);
            state.Emit(pm4);
            pm4.NumInstances(1);
            pm4.IndexType(0);
        }

        // Green stripes whose fragments also store a word to guest memory.
        public void StoringRegisters(ScenePm4 pm4, ulong output)
        {
            _state.VertexShader(_vertex, _mesh);
            _state.PixelShader(_rig.Program(StoringGreen), [.. Descriptors.Buffer(output, 4, 1, 20), 7u]);
            _state.Emit(pm4);
            pm4.NumInstances(1);
            pm4.IndexType(0);
        }

        // One stripe (or its first triangle) as a draw packet that writes no register.
        public void Stripe(ScenePm4 pm4, int stripe, uint count = 6) =>
            pm4.DrawIndexed(Indices + (ulong)stripe * 12, (uint)(Stripes * 6 - stripe * 6), count);

        public float[] Pixel(int x, int y = 8)
        {
            var pixels = MemoryMarshal.Cast<byte, float>(_rig.ReadImage(Target, Width, Width, 16));
            return pixels.Slice((int)(((uint)y * Width + (uint)x) * 4), 4).ToArray();
        }

        public byte[] Image() => _rig.ReadImage(Target, Width, Width, 16);
    }

    private static readonly (float R, float G, float B)[] RunColours = [(1, 0, 0), (0, 1, 0), (0, 0, 1)];

    // Stripes 0-2 red, 3-4 green, 5-7 blue, each colour one run of draws under one register state; stripe 7 is drawn as
    // its first triangle only (the lower right half stays clear).
    private static void EmitRuns(StripeMesh mesh, ScenePm4 pm4)
    {
        int[][] runs = [[0, 1, 2], [3, 4], [5, 6, 7]];
        for (var run = 0; run < runs.Length; run++)
        {
            var (r, g, b) = RunColours[run];
            mesh.Registers(pm4, r, g, b);
            foreach (var stripe in runs[run])
            {
                mesh.Stripe(pm4, stripe, stripe == 7 ? 3u : 6u);
            }
        }
    }

    private static readonly Regex CounterPattern = new(@"(?<name>[a-z_]+)=(?<value>\d+)", RegexOptions.Compiled);

    // What an arm refusal is made of (arm_stores_by, arm_emission_by): its names are those of refusals too.
    private static readonly Regex SplitPattern = new(@"arm_[a-z]+_by=\([^)]*\)", RegexOptions.Compiled);

    // The DrawRepeat counters since the last take: repeated, candidates and each refusal by name.
    private Dictionary<string, long> TakeCounters(string what)
    {
        var report = DrawRepeat.TakeReport();
        Output.WriteLine($"{what}: {report}");
        return CounterPattern.Matches(SplitPattern.Replace(report, string.Empty)).ToDictionary(match => match.Groups["name"].Value, match => long.Parse(match.Groups["value"].Value));
    }

    private sealed class RepeatMode : IDisposable
    {
        private readonly DrawRepeat.RepeatMode _previous = DrawRepeat.Mode;

        public RepeatMode(DrawRepeat.RepeatMode mode)
        {
            DrawRepeat.Mode = mode;
            _ = DrawRepeat.TakeReport();
        }

        public void Dispose() => DrawRepeat.Mode = _previous;
    }

    private byte[] RenderRuns(DrawRepeat.RepeatMode mode, out Dictionary<string, long> counters, bool staged = false)
    {
        using var repeat = new RepeatMode(mode);
        using var rig = CreateRig()!;
        // Without binding replay every full path resolves its buffers, as one whose replay is refused does.
        rig.Host.DrawReplayEnabled = !staged;
        var savedStage = MetalGuestMemory.StageEverything;
        var copies = rig.Host.GuestMemory.RingFallbacks;
        var mesh = new StripeMesh(rig);
        var pm4 = new ScenePm4();
        EmitRuns(mesh, pm4);
        try
        {
            MetalGuestMemory.StageEverything = staged;
            rig.Submit(pm4);
        }
        finally
        {
            MetalGuestMemory.StageEverything = savedStage;
        }

        copies = rig.Host.GuestMemory.RingFallbacks - copies;
        Assert.True(!staged || copies >= (mode == DrawRepeat.RepeatMode.On ? 3u : 8u), $"mode={mode}: {copies} staged copies");
        counters = TakeCounters($"mode={mode}");
        Assert.Empty(rig.Fatals);
        int[] colourOf = [0, 0, 0, 1, 1, 2, 2, 2];
        for (var stripe = 0; stripe < Stripes; stripe++)
        {
            var (r, g, b) = RunColours[colourOf[stripe]];
            // Stripe 7's first triangle covers its lower left corner (y = 15 is the bottom row, x = 14 its left column).
            var pixel = stripe == 7 ? mesh.Pixel(14, 15) : mesh.Pixel(stripe * 2);
            Assert.True(MathF.Abs(pixel[0] - r) < 0.01f && MathF.Abs(pixel[1] - g) < 0.01f && MathF.Abs(pixel[2] - b) < 0.01f,
                $"mode={mode} stripe {stripe}: ({pixel[0]}, {pixel[1]}, {pixel[2]}) is not ({r}, {g}, {b})");
        }

        return mesh.Image();
    }

    // The runs render byte for byte the same with the fast path on, off and verified, and on it repeats the draws after
    // the first of each run (5 of the 8): the verify mode finds no difference between a repeat and the full path.
    [Fact]
    public void RunsOfDrawsUnderOneRegisterStateRepeatAndRenderAsTheFullPath()
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        var off = RenderRuns(DrawRepeat.RepeatMode.Off, out var offCounters);
        var on = RenderRuns(DrawRepeat.RepeatMode.On, out var onCounters);
        var verified = RenderRuns(DrawRepeat.RepeatMode.Verify, out var verifyCounters);
        Assert.Equal(off, on);
        Assert.Equal(off, verified);
        Assert.Equal(0, offCounters.GetValueOrDefault("repeated"));
        Assert.Equal(5, onCounters["repeated"]);
        Assert.Equal(5, verifyCounters["verified"]);
    }

    // The performance overlay takes the draw counter too: the in-run A/B windows still count every draw.
    [Fact]
    public void TheLiveTotalsKeepTheDrawsTheOverlayTook()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var pm4 = new ScenePm4();
        EmitRuns(new StripeMesh(rig), pm4);
        var before = rig.Host.LiveCounters().Draws;
        rig.Submit(pm4);
        Assert.Equal(before + 8, rig.Host.LiveCounters().Draws);
        Assert.True(rig.Host.ReadAndResetPerfCounters().Draws >= 8);
        Assert.Equal(before + 8, rig.Host.LiveCounters().Draws);
    }

    // What the background shader precompile's pause rule reads (PrecompileHeadroom): the wait for a submission and the idle
    // time leave the worker's core free, the GPU's time grows, and the periodic line's reset takes none of it back.
    [Fact]
    public void TheHeadroomCountsAWaitForTheGpuAsFreeTime()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var pm4 = new ScenePm4();
        EmitRuns(new StripeMesh(rig), pm4);
        var before = rig.Host.HeadroomCounters();
        rig.Submit(pm4);
        rig.Host.FlushAndWaitForGpu();
        var waited = rig.Host.HeadroomCounters();
        Assert.True(waited.FreeTicks > before.FreeTicks, $"free {before.FreeTicks} -> {waited.FreeTicks}");
        rig.Host.NoteIdle(1000);
        var idled = rig.Host.HeadroomCounters();
        Assert.Equal(waited.FreeTicks + 1000, idled.FreeTicks);

        typeof(MetalRenderHost).GetField("_statsTimestamp", BindingFlags.Instance | BindingFlags.NonPublic)!.SetValue(rig.Host, 1L);
        rig.Host.ReportCounters();
        Assert.Equal(idled, rig.Host.HeadroomCounters());
    }

    // A buffer no window covers is staged again by every full path: verify compares the copies' bytes, not where they lie.
    [Fact]
    public void AStagedBufferIsComparedByItsBytes()
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        var off = RenderRuns(DrawRepeat.RepeatMode.Off, out _, staged: true);
        var on = RenderRuns(DrawRepeat.RepeatMode.On, out var onCounters, staged: true);
        var verified = RenderRuns(DrawRepeat.RepeatMode.Verify, out var verifyCounters, staged: true);
        Assert.Equal(off, on);
        Assert.Equal(off, verified);
        Assert.Equal(5, onCounters["repeated"]);
        Assert.Equal(5, verifyCounters["verified"]);
    }

    // Census counts the draws that would repeat and takes the full path for every one.
    [Fact]
    public void CensusCountsTheRepeatsAndDrawsEveryOneInFull()
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        var off = RenderRuns(DrawRepeat.RepeatMode.Off, out _);
        var census = RenderRuns(DrawRepeat.RepeatMode.Census, out var counters);
        Assert.Equal(off, census);
        Assert.Equal(5, counters["repeated"]);
        Assert.Equal(5, counters["candidates"]);
    }

    // One draw pair per refusal the engine names: the second draw of each pair takes the full path for that reason.
    public static TheoryData<string> EngineRefusals => new()
    {
        "not_adjacent", "other_banks", "other_kind", "indirect", "automatic", "arguments", "zero_count", "no_template",
    };

    [Theory]
    [MemberData(nameof(EngineRefusals))]
    public void TheSecondDrawRefusesTheRepeatByName(string refusal)
    {
        using var repeat = new RepeatMode(DrawRepeat.RepeatMode.On);
        using var nonIndexed = new NonIndexedMode(refusal == "automatic" ? 0 : 1);
        using var rig = CreateRig();
        if (rig is null) return;
        var mesh = new StripeMesh(rig);
        var pm4 = new ScenePm4();
        mesh.Registers(pm4, 1, 0, 0);
        switch (refusal)
        {
            case "not_adjacent":
                // The first draw of the stream has no draw before it.
                mesh.Stripe(pm4, 0);
                break;
            case "other_banks":
                mesh.Stripe(pm4, 0);
                mesh.Registers(pm4, 0, 1, 0);
                mesh.Stripe(pm4, 1);
                break;
            case "other_kind":
                mesh.Stripe(pm4, 0);
                pm4.DrawAuto(3);
                break;
            case "indirect":
            {
                var arguments = rig.Memory.Upload<uint>([6, 1, 6, 0, 0, 0, 0, 0], 256);
                mesh.Stripe(pm4, 0);
                pm4.Raw(ScenePm4.Header(4, ScenePm4.OpSetBase), 1u, (uint)arguments, (uint)(arguments >> 32));
                pm4.Packet(ScenePm4.OpIndexBase, (uint)mesh.Indices, (uint)(mesh.Indices >> 32)).Packet(ScenePm4.OpIndexBufferSize, 48u);
                pm4.Packet(ScenePm4.OpDrawIndexIndirect, 0u, 0u, 0u, 0u);
                break;
            }
            case "automatic":
                pm4.DrawAuto(3);
                pm4.DrawAuto(6);
                break;
            case "arguments":
                // Another instance count: NUM_INSTANCES writes no register, the draw's arguments differ.
                mesh.Stripe(pm4, 0);
                pm4.NumInstances(2);
                mesh.Stripe(pm4, 1);
                break;
            case "zero_count":
                mesh.Stripe(pm4, 0);
                mesh.Stripe(pm4, 1, 0);
                break;
            case "no_template":
                // An 8-bit index draw is drawn from indices the executor expanded (host data): it arms no template.
                pm4.IndexType(2);
                mesh.Stripe(pm4, 0);
                mesh.Stripe(pm4, 1);
                break;
        }

        rig.Submit(pm4);
        var counters = TakeCounters(refusal);
        Assert.Empty(rig.Fatals);
        Assert.True(counters.GetValueOrDefault(refusal) >= 1, $"no draw was refused for {refusal}");
        Assert.Equal(0, counters.GetValueOrDefault("repeated"));
    }

    // One per host condition: between the first draw and the second, the probe moves what that condition watches.
    public static TheoryData<string> HostRefusals => new()
    {
        "host_relay", "host_serial", "host_pass", "host_images", "host_pipeline", "host_bindings", "host_owed_stores",
    };

    [Theory]
    [MemberData(nameof(HostRefusals))]
    public void WhatMovesUnderTheArmedDrawRefusesTheRepeatByName(string refusal)
    {
        using var repeat = new RepeatMode(DrawRepeat.RepeatMode.On);
        using var rig = CreateRig();
        if (rig is null) return;
        var mesh = new StripeMesh(rig);
        var probed = false;
        rig.Host.DrawRepeatProbe = () =>
        {
            if (probed) return;
            probed = true;
            switch (refusal)
            {
                case "host_relay":
                    // A command another thread posted to the worker waits to run before the next draw.
                    // A thread of its own: a task waited for here may run on this thread, the worker, which posts nothing.
                    var other = new Thread(() => rig.Relay.Post(() => { }));
                    other.Start();
                    other.Join();
                    break;
                case "host_serial":
                    rig.Host.FlushCommandBuffer();
                    break;
                case "host_pass":
                    // The pass ends with its command buffer still open.
                    rig.Host.EndRendering();
                    break;
                case "host_images":
                    // An image a binding of the draw resolves to changed.
                    rig.Host.ImageCache.Epochs.NoteBindingChanged();
                    break;
                case "host_pipeline":
                    // The encoder no longer holds the sealed pipeline as far as the host knows.
                    typeof(MetalRenderHost).GetField("_boundGraphicsPipeline", BindingFlags.Instance | BindingFlags.NonPublic)!
                        .SetValue(rig.Host, null);
                    break;
                case "host_owed_stores":
                    // A command-processor store that lands at a completion is still owed; its count drops after the submission.
                    Interlocked.Increment(ref rig.Host.ImageCache.PendingCompletionStores);
                    break;
                case "host_bindings":
                    // A binding reset moves the acquisitions the sealed bindings stood on.
                    ((IRenderHost)rig.Host).ResetBindings();
                    break;
            }
        };
        var pm4 = new ScenePm4();
        mesh.Registers(pm4, 0, 0, 1);
        mesh.Stripe(pm4, 0);
        mesh.Stripe(pm4, 1);
        try
        {
            rig.Submit(pm4);
        }
        finally
        {
            if (probed && refusal == "host_owed_stores")
            {
                Interlocked.Decrement(ref rig.Host.ImageCache.PendingCompletionStores);
            }
        }

        var counters = TakeCounters(refusal);
        Assert.True(probed, "the second draw never checked the armed draw");
        Assert.Empty(rig.Fatals);
        Assert.True(counters.GetValueOrDefault(refusal) >= 1, $"no draw was refused for {refusal}");
        Assert.Equal(0, counters.GetValueOrDefault("repeated"));
        // The refused draw took the full path: both stripes are drawn.
        Assert.True(mesh.Pixel(0)[2] > 0.99f && mesh.Pixel(2)[2] > 0.99f, "a stripe was not drawn");
    }

    // A fragment store of the open pass whose pass end is deferred: the draws after it take the full path, which checks what
    // they read against it.
    [Fact]
    public void ADeferredFragmentStoreOfTheOpenPassRefusesTheRepeat()
    {
        using var repeat = new RepeatMode(DrawRepeat.RepeatMode.On);
        using var rig = CreateRig();
        if (rig is null) return;
        var mesh = new StripeMesh(rig);
        var output = rig.Memory.Allocate(0x1000, 0x1000);
        var pm4 = new ScenePm4();
        mesh.StoringRegisters(pm4, output);
        mesh.Stripe(pm4, 0);
        mesh.Registers(pm4, 0, 0, 1);
        mesh.Stripe(pm4, 1);
        mesh.Stripe(pm4, 2);
        rig.Submit(pm4);
        var counters = TakeCounters("a deferred fragment store");
        Assert.Empty(rig.Fatals);
        Assert.Equal(1, counters.GetValueOrDefault("pending_stores"));
        Assert.Equal(0, counters.GetValueOrDefault("repeated"));
        Assert.Equal(7u, rig.Read<uint>(output, 1)[0]);
        Assert.True(mesh.Pixel(0)[1] > 0.99f && mesh.Pixel(2)[2] > 0.99f && mesh.Pixel(4)[2] > 0.99f, "a stripe was not drawn");
    }

    // Obtaining the second draw's index range may move the host's state (a staged copy, an upload): the draw is checked again
    // after it.
    [Fact]
    public void AnIndexRangeThatMovesTheHostsStateRefusesTheRepeat()
    {
        using var repeat = new RepeatMode(DrawRepeat.RepeatMode.On);
        using var rig = CreateRig();
        if (rig is null) return;
        var mesh = new StripeMesh(rig);
        var checks = 0;
        rig.Host.DrawRepeatProbe = () =>
        {
            // The first check is the one before the index range, the second the one after it.
            if (++checks == 2)
            {
                ((IRenderHost)rig.Host).ResetBindings();
            }
        };
        var pm4 = new ScenePm4();
        mesh.Registers(pm4, 0, 0, 1);
        mesh.Stripe(pm4, 0);
        mesh.Stripe(pm4, 1);
        rig.Submit(pm4);
        var counters = TakeCounters("a moved index range");
        Assert.Empty(rig.Fatals);
        Assert.Equal(2, checks);
        Assert.Equal(1, counters.GetValueOrDefault("index_moved"));
        Assert.Equal(0, counters.GetValueOrDefault("repeated"));
        Assert.True(mesh.Pixel(0)[2] > 0.99f && mesh.Pixel(2)[2] > 0.99f, "a stripe was not drawn");
    }
}
