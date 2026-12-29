// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Draw recipes (SHARPEMU_DIRECT_DRAWS: DrawRecipes, RenderRecorder.Recipes.cs, MetalRenderHost.Recipes.cs): draws of four
/// programs take turns, so that none repeats the draw before it, and come again frame after frame, each frame in a command
/// buffer of its own. Between the frames everything a recipe stands on changes. Off, on and verify render the same bytes.
/// </summary>
public sealed class DrawRecipeSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint Size = 32;
    private const uint Rgba8 = 56;
    private const uint TextureSize = 8;
    private const uint TiledMode = 27;
    private const int TextureBytes = 0x10000;
    private const int Rounds = 3;
    private const uint BlendAdd = 1u | (1u << 8) | (1u << 30); // ONE, ONE, ADD, enabled

    private readonly DrawRecipes.RecipeMode _mode = DrawRecipes.Mode;

    // MRT0 = the four user-data words s[0:3] as floats.
    private static readonly uint[] ConstantColour =
    [
        0x7E040200, 0x7E060201,    // v_mov_b32_e32 v2, s0 ; v3, s1
        0x7E080202, 0x7E0A0203,    // v_mov_b32_e32 v4, s2 ; v5, s3
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    // MRT0 = the 2D image T# s[0:7] sampled through S# s[8:11] at PARAM0.xy (the primitive mask is s16).
    private static readonly uint[] Sample =
    [
        0xBEFC0310, 0xC8080000, 0xC8090001, 0xC80C0100, 0xC80D0101, 0xC8100200, 0xC8110201,
        0xF0800F08, 0x00400802,
        0xBF8C3F70,
        0xF800180F, 0x0B0A0908,
        0xBF810000,
    ];

    // MRT0 = the four words the table at s[4:5] holds (a scalar load materialized into the flattened resource table).
    private static readonly uint[] TableColour =
    [
        0xF4080202, 0xFA000000,    // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x7E040208, 0x7E060209,    // v_mov_b32_e32 v2, s8 ; v3, s9
        0x7E08020A, 0x7E0A020B,    // v_mov_b32_e32 v4, s10 ; v5, s11
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    // MRT0 = the four words of record 1 of the V# in s[0:3], so the stride counts.
    private static readonly uint[] BufferColour =
    [
        0x7E020281,                // v_mov_b32_e32 v1, 1
        0xE0382000, 0x80000201,    // buffer_load_dwordx4 v[2:5], v1, s[0:3], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    // Position and PARAM0 = vertex attribute 0 through an embedded fetch, which the emulator replaces by a vertex buffer of
    // its own (EmbeddedVertexFetchDetector). The table of vertex buffers is at s[8:9].
    private static readonly uint[] AttributeVertex =
    [
        0xF4080304, 0xFA000000,    // s_load_dwordx4 s[12:15], s[8:9], 0x0
        0x02020B08,                // v_cndmask_b32_e32 v1, v8, v5, vcc_lo
        0xE00C2000, 0x80031401,    // buffer_load_format_xyzw v[20:23], v1, s[12:15], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF80008CF, 0x17161514,    // exp pos0 v20, v21, v22, v23 done
        0xF800020F, 0x17161514,    // exp param0 v20, v21, v22, v23
        0xBF810000,                // s_endpgm
    ];

    private static readonly SceneVertex[] Quad =
    [
        SceneVertex.At(-1, -1, 0.5f, 0, 1, 0, 1), SceneVertex.At(1, -1, 0.5f, 1, 1, 0, 1),
        SceneVertex.At(-1, 1, 0.5f, 0, 0, 0, 1), SceneVertex.At(-1, 1, 0.5f, 0, 0, 0, 1),
        SceneVertex.At(1, -1, 0.5f, 1, 1, 0, 1), SceneVertex.At(1, 1, 0.5f, 1, 0, 0, 1),
    ];

    private static readonly Regex CounterPattern = new(@"(?<name>[a-z_]+)[:=](?<value>\d+)", RegexOptions.Compiled);

    private static bool EngineReplayOff => Environment.GetEnvironmentVariable("SHARPEMU_DRAW_REPLAY") == "0";

    public void Dispose() => DrawRecipes.Mode = _mode;

    private static uint[] Colour(float r, float g, float b, float a = 1) => [SceneState.F(r), SceneState.F(g), SceneState.F(b), SceneState.F(a)];

    private Dictionary<string, long> TakeCounters(string what)
    {
        var report = DrawRecipes.TakeReport();
        Output.WriteLine($"{what}: {report}");
        return CounterPattern.Matches(report).ToDictionary(match => match.Groups["name"].Value, match => long.Parse(match.Groups["value"].Value));
    }

    // What the draws of a frame read; a step of a plan changes it before its frame.
    private sealed class World
    {
        public const int SampleKind = 0;
        public const int TableKind = 1;
        public const int ConstantKind = 2;
        public const int BufferKind = 3;

        public readonly SceneRig Rig;
        public readonly SceneState State;
        public readonly ulong[] Targets;
        // Tiled textures, and one that is a linear colour target too.
        public readonly ulong[] Textures;
        public readonly ulong Paint;
        public readonly ulong[] Tables;
        public readonly ulong[] Buffers;
        public readonly uint[] Mesh;
        public uint[] Texture;
        public uint[] Sampler = Descriptors.Sampler();
        // The first draw of a frame opens its pass and takes the full path, so it is not one that samples.
        public int[] Kinds = [ConstantKind, TableKind, SampleKind, BufferKind];
        public int FirstTable;
        public ulong? BufferOver;
        public float Constant = 0.25f;
        public uint Vertices = (uint)Quad.Length;
        public bool TakesTurnsOnTargets;
        public bool DrawsConstantsTwice;
        // Before the draw of this number: a colour for the paint texture, drawn into it.
        public (int Draw, uint[] Colour)[] Paints = [];

        public World(SceneRig rig)
        {
            Rig = rig;
            Targets = [rig.ColorTarget(Size, Size, 4, 0x20), rig.ColorTarget(Size, Size, 4, 0x20)];
            Textures = [rig.Memory.Allocate(TextureBytes, 0x10000), rig.Memory.Allocate(TextureBytes, 0x10000)];
            Fill(Textures[0], 0xFF00FF00);
            Fill(Textures[1], 0xFF00FFFF);
            Paint = rig.ColorTarget(TextureSize, TextureSize, 4, 0x40);
            Tables = [.. Enumerable.Range(0, 4).Select(index => rig.Memory.Upload<uint>(Colour(1, index / 4f, 0), 256))];
            Buffers = [.. Enumerable.Range(0, 2).Select(index => rig.Memory.Upload<uint>([0, 0, 0, 0, .. Colour(0, index / 2f, 1)], 256))];
            Mesh = rig.UploadMesh(Quad);
            Texture = Tiled(0);
            State = new SceneState(Size, Size);
        }

        public static uint[] Tiled(ulong address) => Descriptors.Texture(address, Rgba8, TextureSize, TextureSize, tileMode: TiledMode);

        public uint[] Tiled(int texture) => Tiled(Textures[texture]);

        public uint[] Painted => Descriptors.Texture(Paint, Rgba8, TextureSize, TextureSize);

        public void Fill(ulong address, uint abgr)
        {
            var texels = new uint[TextureBytes / 4];
            Array.Fill(texels, abgr);
            Rig.WriteGuest(address, MemoryMarshal.AsBytes(texels.AsSpan()));
        }

        public void Emit(ScenePm4 pm4, uint[] program, uint[] userData, uint vertices)
        {
            State.VertexShader(Rig.Program(ScenePrograms.FetchVertex), Mesh);
            State.PixelShader(Rig.Program(program), userData);
            State.Emit(pm4);
            pm4.NumInstances(1);
            pm4.DrawAuto(vertices);
        }

        public ScenePm4 Frame(int rounds = Rounds)
        {
            var pm4 = new ScenePm4();
            var draws = Kinds.Length * rounds;
            for (var draw = 0; draw < draws; draw++)
            {
                foreach (var (at, colour) in Paints)
                {
                    if (at != draw) continue;
                    State.ColorTarget(0, Paint, TextureSize, TextureSize).Viewport(0, 0, TextureSize, TextureSize)
                        .ScreenScissor(0, 0, (int)TextureSize, (int)TextureSize);
                    var blend = State.Context[Cx.CbBlend0Control];
                    State.Context[Cx.CbBlend0Control] = 0;
                    Emit(pm4, ConstantColour, colour, (uint)Quad.Length);
                    State.Context[Cx.CbBlend0Control] = blend;
                }

                var round = draw / Kinds.Length;
                State.ColorTarget(0, Targets[TakesTurnsOnTargets ? round % 2 : 0], Size, Size).Viewport(0, 0, Size, Size)
                    .ScreenScissor(draw % 16 * 2, 0, (draw % 16 * 2) + 2, (int)Size);
                switch (Kinds[draw % Kinds.Length])
                {
                    case SampleKind:
                        Emit(pm4, Sample, [.. Texture, .. Sampler, 0, 0, 0, 0], Vertices);
                        break;
                    case TableKind:
                        var table = Tables[FirstTable + ((draw + round) % 2)];
                        Emit(pm4, TableColour, [0, 0, 0, 0, Descriptors.Lo(table), Descriptors.Hi(table)], Vertices);
                        break;
                    case ConstantKind:
                        Emit(pm4, ConstantColour, Colour(Constant, round / 4f, 0.5f), Vertices);
                        if (DrawsConstantsTwice) pm4.DrawAuto(Vertices);
                        break;
                    default:
                        Emit(pm4, BufferColour, [.. Descriptors.Buffer(BufferOver ?? Buffers[(draw + round) % 2], 16, 2), 0, 0, 0, 0], Vertices);
                        break;
                }
            }

            return pm4;
        }

        public byte[] Render()
        {
            Rig.Submit(Frame());
            Assert.Empty(Rig.Fatals);
            return [.. Rig.ReadImage(Targets[0], Size, Size), .. Rig.ReadImage(Targets[1], Size, Size)];
        }
    }

    // A change before a frame. Refusal: what the counters name when a recipe that stood on it is asked for. Plays: the least
    // number of draws of the frame's twelve played from recipes. Seen: whether the change shows.
    private sealed record Step(string Name, Action<World> Change, int Plays, string? Refusal = null, bool Seen = true);

    // A frame's first draw opens its pass, so eleven at most.
    private static readonly Step[] Plan =
    [
        new("first frame", _ => { }, 3),
        new("the same again", _ => { }, 11, Seen: false),
        new("the CPU rewrites the texture", world => world.Fill(world.Textures[0], 0xFFFF0000), 10, "images"),
        new("and nothing more", _ => { }, 11, Seen: false),
        new("other tables of other words", world => world.FirstTable = 2, 11),
        new("words of a table change", world => world.Rig.WriteGuest(world.Tables[2], MemoryMarshal.AsBytes<uint>(Colour(0, 0, 1))), 11),
        new("words of a buffer change", world => world.Rig.WriteGuest(world.Buffers[0] + 16, MemoryMarshal.AsBytes<uint>(Colour(1, 1, 0))), 11),
        new("other user data", world => world.Constant = 0.75f, 11),
        new("another texture", world => world.Texture = world.Tiled(1), 9),
        new("the first texture again", world => world.Texture = world.Tiled(0), 10),
        new("another swizzle of it", world => world.Texture = Descriptors.Texture(world.Textures[0], Rgba8, TextureSize, TextureSize,
            tileMode: TiledMode, dstSelect: 0xE2E), 9),
        new("another sampler", world =>
        {
            world.Texture = world.Tiled(0);
            world.Sampler = Descriptors.Sampler(magFilter: 1, minFilter: 1);
        }, 9),
        new("half of each quad", world =>
        {
            world.Constant = 0.5f;
            world.Vertices = 3;
        }, 11),
        new("blending", world =>
        {
            world.Vertices = (uint)Quad.Length;
            world.State.Context[Cx.CbBlend0Control] = BlendAdd;
        }, 11),
        new("draws repeated right after a recipe", world => world.DrawsConstantsTwice = true, 11),
        new("the kinds in pairs", world =>
        {
            world.State.Context[Cx.CbBlend0Control] = 0;
            world.DrawsConstantsTwice = false;
            world.Kinds = [World.BufferKind, World.BufferKind, World.TableKind, World.TableKind];
        }, 5),
        new("two targets", world =>
        {
            world.Kinds = [World.ConstantKind, World.TableKind, World.SampleKind, World.BufferKind];
            world.TakesTurnsOnTargets = true;
        }, 8),
        // What the GPU draws into a texture is in the texture the recipe names, so there is nothing to refuse.
        new("a texture the GPU draws", world =>
        {
            world.TakesTurnsOnTargets = false;
            world.Texture = world.Painted;
            world.Paints = [(0, Colour(1, 0, 1))];
        }, 9),
        new("and draws again", world => world.Paints = [(0, Colour(0, 1, 1))], 11),
        new("and between the draws that sample it", world => world.Paints = [(1, Colour(1, 1, 0)), (5, Colour(0.5f, 0, 0))], 9),
        new("a buffer over what the GPU drew", world =>
        {
            // 0x3F800000 a texel: 1.0 when read as a word.
            world.Paints = [(6, Colour(0, 0, 128 / 255f, 63 / 255f))];
            world.BufferOver = world.Paint;
        }, 5, "rebind"),
    ];

    private List<(byte[] Image, Dictionary<string, long> Counters)> RenderPlan(DrawRecipes.RecipeMode mode)
    {
        DrawRecipes.Mode = mode;
        using var rig = CreateRig()!;
        var world = new World(rig);
        world.Texture = world.Tiled(0);
        _ = DrawRecipes.TakeReport();
        var frames = new List<(byte[], Dictionary<string, long>)>();
        foreach (var step in Plan)
        {
            step.Change(world);
            var image = world.Render();
            frames.Add((image, TakeCounters($"{mode}, {step.Name}")));
        }

        return frames;
    }

    [Fact]
    public void ARepeatedDrawPlaysItsRecipeAndRendersWhatTheFullPathDoes()
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        if (EngineReplayOff) return;
        var off = RenderPlan(DrawRecipes.RecipeMode.Off);
        var on = RenderPlan(DrawRecipes.RecipeMode.On);
        var verify = RenderPlan(DrawRecipes.RecipeMode.Verify);
        Assert.Multiple([.. Plan.Select((step, index) => (Action)(() =>
        {
            var before = index == 0 ? null : off[index - 1].Image;
            if (step.Seen) Assert.False(before is not null && before.AsSpan().SequenceEqual(off[index].Image), $"{step.Name}: changes nothing that shows");
            Assert.True(off[index].Image.AsSpan().SequenceEqual(on[index].Image), $"{step.Name}: a recipe renders other bytes");
            Assert.True(off[index].Image.AsSpan().SequenceEqual(verify[index].Image), $"{step.Name}: verify renders other bytes");
            Assert.Equal(0, off[index].Counters["lookups"]);
            Assert.True(on[index].Counters["plays"] >= step.Plays, $"{step.Name}: {on[index].Counters["plays"]} plays, {step.Plays} expected");
            Assert.Equal(0, verify[index].Counters["plays"]);
            Assert.True(verify[index].Counters["verified"] >= Math.Min(step.Plays, 1), $"{step.Name}: nothing verified");
            if (step.Refusal is { } refusal)
            {
                Assert.True(on[index].Counters.GetValueOrDefault(refusal) >= 1, $"{step.Name}: no recipe was refused for its {refusal}");
            }
        }))]);
    }

    // Warm: every recipe made and played.
    private World Warm(SceneRig rig)
    {
        var world = new World(rig);
        world.Texture = world.Tiled(0);
        world.Render();
        world.Render();
        _ = DrawRecipes.TakeReport();
        world.Render();
        Assert.Equal(11, TakeCounters("warm")["plays"]);
        return world;
    }

    // A draw counts the bindings of its textures that keep statistics (T# MIP_STATS_ENABLE), which alone does not mark the
    // title as a reader of the counters, whichever way it is recorded: in full, as a replay of the draw before it, from a recipe, or as a repeat
    // with another index range.
    [Theory]
    [InlineData(DrawRecipes.RecipeMode.Off)]
    [InlineData(DrawRecipes.RecipeMode.On)]
    public void EveryDrawCountsTheMipStatisticsOfItsTextures(DrawRecipes.RecipeMode mode)
    {
        const uint slot = 0x5A;
        using var rig = CreateRig();
        if (rig is null) return;
        DrawRecipes.Mode = mode;
        var world = new World(rig) { Kinds = [World.ConstantKind, World.SampleKind, World.SampleKind, World.TableKind] };
        world.Texture[5] |= 1u << 25;
        world.Texture[6] = slot;
        var latch = typeof(MipStatistics).GetField("s_titleUsesCounters", BindingFlags.Static | BindingFlags.NonPublic)!;
        var (latched, repeat) = (latch.GetValue(null), DrawRepeat.Mode);
        try
        {
            world.Render();
            world.Render();
            latch.SetValue(null, 0);
            _ = TakeBindings();
            _ = DrawRecipes.TakeReport();
            world.Render();
            Assert.Equal(2u * Rounds, TakeBindings());
            Assert.False(MipStatistics.TitleUsesCounters);
            var plays = TakeCounters($"{mode}")["plays"];
            Assert.True(mode == DrawRecipes.RecipeMode.Off ? plays == 0 : plays >= Rounds, $"{plays} plays");

            // Four draws of one register state: the last three write no register between them.
            DrawRepeat.Mode = DrawRepeat.RepeatMode.On;
            _ = DrawRepeat.TakeReport();
            var indices = rig.Memory.Upload<ushort>([0, 1, 2, 3, 4, 5], 256);
            var pm4 = new ScenePm4();
            world.State.PixelShader(rig.Program(Sample), [.. world.Texture, .. world.Sampler, 0, 0, 0, 0]);
            world.State.Emit(pm4);
            pm4.NumInstances(1);
            pm4.IndexType(0);
            for (var draw = 0; draw < 4; draw++)
            {
                pm4.DrawIndexed(indices, 6, draw % 2 == 0 ? 6u : 3u);
            }

            rig.Submit(pm4);
            Assert.Empty(rig.Fatals);
            Assert.Equal(4u, TakeBindings());
            Assert.Contains("repeated=3", DrawRepeat.TakeReport(), StringComparison.Ordinal);
        }
        finally
        {
            DrawRepeat.Mode = repeat;
            latch.SetValue(null, latched);
        }

        // The report a slot's bindings make, 0x10000 samples each; taking it starts a new count.
        static uint TakeBindings()
        {
            var report = new byte[MipStatistics.ReportBytes];
            Assert.True(MipStatistics.Shared.TryWriteReport(report));
            return (BitConverter.ToUInt32(report, (int)(MipStatistics.FirstCounterOffset + (slot * 8))) & 0xFFFFFF) >> 16;
        }
    }

    // What takes recipes away or stops them, each once over a warm world: the image stays, the counters name the reason, and
    // the frame after it plays again unless the reason is still there.
    [Theory]
    [InlineData("generation", "memo", true)]
    [InlineData("generation", "samplers", true)]
    [InlineData("rendering", "commit", true)]
    [InlineData("host_movie", "movie", false)]
    public void ARecipeIsRefusedByNameWhenWhatItStandsOnIsGone(string refusal, string cause, bool playsAgain)
    {
        using var rig = CreateRig();
        if (rig is null || EngineReplayOff) return;
        DrawRecipes.Mode = DrawRecipes.RecipeMode.On;
        var world = Warm(rig);
        var before = world.Render();
        _ = DrawRecipes.TakeReport();
        switch (cause)
        {
            case "memo":
                rig.Host.ClearTextureMemo();
                break;
            case "samplers":
                rig.Host.AdvanceSamplerGenerationForTest();
                break;
            case "commit":
                rig.Host.RecipeProbe = () =>
                {
                    rig.Host.RecipeProbe = null;
                    rig.Host.FlushCommandBuffer();
                };
                break;
            default:
                rig.Host.AcceptHostMovieFrameForTest(new byte[64 * 64 * 4], 64, 64, 1);
                break;
        }

        Assert.Equal(before, world.Render());
        Assert.True(TakeCounters(cause).GetValueOrDefault(refusal) >= 1);
        Assert.Equal(before, world.Render());
        Assert.Equal(playsAgain ? 11 : 0, TakeCounters("after")["plays"]);
    }

    // The switch flipped in a run (LiveSwitches): nothing kept from before the flip is played after it.
    // A draw that repeats plays a recipe and prepares nothing: the movie trace has to see it all the same.
    [Fact]
    public void TheMovieTraceSeesEveryDrawOfAPlane()
    {
        using var rig = CreateRig();
        if (rig is null || EngineReplayOff) return;
        DrawRecipes.Mode = DrawRecipes.RecipeMode.On;
        var world = Warm(rig);
        var before = world.Render();
        _ = DrawRecipes.TakeReport();
        var lines = new List<string>();
        var clock = 0L;
        // Three seconds between two draws, so each has its line.
        rig.Host.MovieTrace = new SharpEmu.Libs.Media.MoviePlaybackTrace(lines.Add, () => clock += 3 * System.Diagnostics.Stopwatch.Frequency, _ => true);
        Assert.Equal(before, world.Render());
        Assert.Equal(0, TakeCounters("traced")["plays"]);
        var luma = $"[MEDIA][PLANES] luma=0x{world.Textures[0]:X} {TextureSize}x{TextureSize} ";
        Assert.Equal(1 + Rounds, lines.Count);
        Assert.Contains($"textures: 0x{world.Textures[0]:X}:{TextureSize}x{TextureSize}:format=", lines[0]);
        Assert.All(lines[1..], line => Assert.StartsWith(luma, line));
        Assert.EndsWith("zero=0 draws=3 changes=0 unreadable=0", lines[^1]);

        world.Fill(world.Textures[0], 0);
        world.Render();
        Assert.Contains(lines, line => line.EndsWith("zero=1 draws=4 changes=1 unreadable=0: became zero"));
    }

    [Fact]
    public void AFlipOfTheSwitchStartsWithoutRecipes()
    {
        using var rig = CreateRig();
        if (rig is null || EngineReplayOff) return;
        DrawRecipes.Mode = DrawRecipes.RecipeMode.On;
        var world = Warm(rig);
        DrawRecipes.Mode = DrawRecipes.RecipeMode.Off;
        world.Render();
        Assert.Equal(0, TakeCounters("off")["lookups"]);
        DrawRecipes.Mode = DrawRecipes.RecipeMode.On;
        world.Render();
        var counters = TakeCounters("on again");
        Assert.True(counters["unknown"] >= 8, "recipes from before the flip were found");
        Assert.Equal(4, counters["made"]);
    }

    [Fact]
    public void VerifyRefusesARecipeThatWouldBindSomethingElse()
    {
        using var rig = CreateRig();
        if (rig is null || EngineReplayOff) return;
        DrawRecipes.Mode = DrawRecipes.RecipeMode.Verify;
        rig.Host.RecipeExpectedProbe = expected => expected[^1] = (expected[^1].Name, "another");
        var world = new World(rig);
        world.Texture = world.Tiled(0);
        Exception? thrown = null;
        for (var frame = 0; frame < 3 && rig.Fatals.Count == 0; frame++)
        {
            thrown = Record.Exception(() => rig.Submit(world.Frame()));
        }

        Assert.True(rig.Fatals.Count > 0, $"no refusal (thrown: {thrown?.Message ?? "nothing"})");
        Assert.Contains(rig.Fatals, message => message.Contains("differs from its recipe", StringComparison.Ordinal));
        _ = DrawRecipes.TakeReport();
    }

    // A commit between the expectation and the full path's bindings leaves other uploads behind the same words: counted
    // apart, neither verified nor refused.
    [Fact]
    public void VerifyComparesNothingACommitCameBetween()
    {
        using var rig = CreateRig();
        if (rig is null || EngineReplayOff) return;
        DrawRecipes.Mode = DrawRecipes.RecipeMode.Verify;
        var world = new World(rig);
        world.Texture = world.Tiled(0);
        var before = world.Render();
        world.Render();
        _ = DrawRecipes.TakeReport();
        rig.Host.RecipeExpectedProbe = _ => rig.Host.FlushCommandBuffer();
        Assert.Equal(before, world.Render());
        var counters = TakeCounters("commits between");
        Assert.True(counters["verify_apart"] >= 1);
        Assert.Equal(0, counters["verified"]);
        rig.Host.RecipeExpectedProbe = null;
        Assert.Equal(before, world.Render());
        Assert.True(TakeCounters("none between")["verified"] >= 11);
    }

    // The texture's memory unmapped, and mapped again with other contents.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ARecipeNoticesATextureMappedAnew(bool recipes)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null || EngineReplayOff) return;
        DrawRecipes.Mode = recipes ? DrawRecipes.RecipeMode.On : DrawRecipes.RecipeMode.Off;
        var world = new World(rig);
        world.Texture = world.Tiled(0);
        for (var frame = 0; frame < 3; frame++) world.Render();
        Assert.Equal(0xFF00FF00, SceneDraws.Pixel(world.Render(), Size, 5, 8));
        _ = DrawRecipes.TakeReport();
        rig.UnmapRange(world.Textures[0], TextureBytes);
        rig.MapRange(world.Textures[0], TextureBytes);
        world.Fill(world.Textures[0], 0xFF0000FF);
        var image = world.Render();
        for (var round = 0; round < Rounds; round++)
        {
            Assert.Equal(0xFF0000FF, SceneDraws.Pixel(image, Size, (uint)(round * 8) + 5, 8));
        }

        Assert.Equal(recipes, TakeCounters("mapped anew").GetValueOrDefault("images") >= 1);
    }

    // An indexed draw whose final record has no instances plays its recipe and encodes nothing, so nothing is named for the
    // encoder. The same draw with an instance is a plain replay of it and has to name the texture: it sampled one the encoder
    // had not been told of.
    [Fact]
    public void AReplayAfterARecipeThatDrewNothingNamesItsTexture()
    {
        using var rig = CreateRig();
        if (rig is null || EngineReplayOff || LiveSwitches.DirectFinalRecords.Value == 0) return;
        DrawRecipes.Mode = DrawRecipes.RecipeMode.On;
        var world = new World(rig);
        var indices = rig.Memory.Upload<ushort>([0, 1, 2, 3, 4, 5], 256);
        var nothing = rig.Memory.Upload<uint>([6, 0, 0, 0, 0], 256);
        var quad = rig.Memory.Upload<uint>([6, 1, 0, 0, 0], 256);
        ScenePm4 Frame(ulong first)
        {
            var pm4 = new ScenePm4();
            world.State.ColorTarget(0, world.Targets[0], Size, Size).Viewport(0, 0, Size, Size).ScreenScissor(0, 0, 4, (int)Size);
            world.Emit(pm4, ConstantColour, Colour(0.25f, 0, 0.5f), 6);
            world.State.ScreenScissor(4, 0, 8, (int)Size).VertexShader(rig.Program(ScenePrograms.FetchVertex), world.Mesh)
                .PixelShader(rig.Program(Sample), [.. world.Texture, .. world.Sampler, 0, 0, 0, 0]).Emit(pm4);
            pm4.NumInstances(1).IndexType(0).Packet(ScenePm4.OpIndexBase, (uint)indices, (uint)(indices >> 32))
                .Packet(ScenePm4.OpIndexBufferSize, 6u);
            pm4.DrawIndexIndirect(first).DrawIndexIndirect(quad);
            world.State.ScreenScissor(8, 0, 12, (int)Size);
            world.Emit(pm4, ConstantColour, Colour(0.25f, 0, 0.5f), 6);
            return pm4;
        }

        for (var frame = 0; frame < 3; frame++) rig.Submit(Frame(quad));
        _ = DrawRecipes.TakeReport();
        // Asked at each recipe: the pass's first draw, the sampling one, and the draw after the replay.
        var named = new List<bool>();
        rig.Host.RecipeProbe = () => named.Add(rig.Host.EncoderNamesForTest(world.Textures[0], TextureBytes));
        rig.Submit(Frame(nothing));
        rig.Host.RecipeProbe = null;
        Assert.Empty(rig.Fatals);
        Assert.Equal(2, TakeCounters("nothing first")["plays"]);
        Assert.Equal([false, true], named[^2..]);
        Assert.Equal(0xFF00FF00, SceneDraws.Pixel(rig.ReadImage(world.Targets[0], Size, Size), Size, 5, 8));
    }

    // Vertex buffers are the drawing draw's: two meshes through vertex attributes, by turns with a draw of another pixel
    // program.
    [Fact]
    public void ARecipeDrawsWithTheVertexBuffersOfItsDraw()
    {
        if (CreateRig() is not { } probe) return;
        probe.Dispose();
        if (EngineReplayOff) return;
        var off = DrawMeshes(DrawRecipes.RecipeMode.Off);
        Assert.Equal(off, DrawMeshes(DrawRecipes.RecipeMode.On));
        Assert.True(TakeCounters("on")["plays"] >= 10);
        Assert.Equal(off, DrawMeshes(DrawRecipes.RecipeMode.Verify));
        Assert.True(TakeCounters("verify")["verified"] >= 10);

        for (var y = 0u; y < Size; y += 5)
        {
            Output.WriteLine(string.Join(' ', Enumerable.Range(0, 8).Select(x => SceneDraws.Hex(SceneDraws.Pixel(off, Size, (uint)x * 4, y)))));
        }

        // The left half and the right half, each drawn last by the program of its turn.
        Assert.NotEqual(SceneDraws.Pixel(off, Size, 8, 16), SceneDraws.Pixel(off, Size, 24, 16));
        Assert.NotEqual(0x20202020u, SceneDraws.Pixel(off, Size, 8, 16));
        Assert.NotEqual(0x20202020u, SceneDraws.Pixel(off, Size, 24, 16));
    }

    private byte[] DrawMeshes(DrawRecipes.RecipeMode mode)
    {
        DrawRecipes.Mode = mode;
        using var rig = CreateRig()!;
        _ = DrawRecipes.TakeReport();
        ulong Table(float left, float right)
        {
            float[] positions =
            [
                left, -1, 0.5f, 1, right, -1, 0.5f, 1, left, 1, 0.5f, 1,
                left, 1, 0.5f, 1, right, -1, 0.5f, 1, right, 1, 0.5f, 1,
            ];
            return rig.Memory.Upload<uint>(Descriptors.Buffer(rig.Memory.Upload<float>(positions), 16, 6), 16);
        }

        ulong[] tables = [Table(-1, 0), Table(0, 1)];
        var attributes = rig.Memory.Upload<uint>([0u], 16);
        // The vertex buffer table is in user data 0/1 and the attribute table in 2/3; semantic 0 is v20, four elements.
        var resources = new ushort[11];
        Array.Fill(resources, (ushort)0xFFFF);
        (resources[8], resources[10]) = (0, 2);
        var vertex = rig.RegisterShader(AttributeVertex, [(4u << 16) | (20u << 8)], resources);
        var target = rig.ColorTarget(Size, Size, 4, 0x20);
        var state = new SceneState(Size, Size).ColorTarget(0, target, Size, Size);
        var pm4 = new ScenePm4();
        for (var draw = 0; draw < 16; draw++)
        {
            // Each program draws both meshes: 0 left, 1 left, 0 right, 1 right.
            var table = tables[draw / 2 % 2];
            state.VertexShader(vertex, (uint)table, (uint)(table >> 32), (uint)attributes, (uint)(attributes >> 32));
            if (draw % 2 == 0)
            {
                state.PixelShader(rig.Program(ConstantColour), Colour(1, draw / 16f, 0));
            }
            else
            {
                state.PixelShader(rig.Program(ScenePrograms.InterpolatedColor));
            }

            state.ScreenScissor(0, draw % 2 * 8, (int)Size, (int)Size);
            state.Emit(pm4);
            pm4.NumInstances(1);
            pm4.DrawAuto(6);
        }

        rig.Submit(pm4);
        Assert.Empty(rig.Fatals);
        return rig.ReadImage(target, Size, Size);
    }

    // SHARPEMU_DRAW_RECIPE_BENCH=1: the instructions and cycles the GPU worker takes to record a draw, in frames of 600 draws
    // of which none has the programs of the one before it. Counted for the worker's passes only, so neither the wait for the
    // command thread nor other work on the machine is in it, which a clock shows as +-20%. The switch is flipped every few
    // frames (off, on, on, off) and the medians of the frames are compared. Two kinds of frame: the plan's, whose draws
    // sample one texture at most, and materials of eight textures behind a table. The command thread and the resolver get
    // each frame 30 ms ahead, so no resolution is waited for; the GPU's work is waited for outside the measurement.
    [Fact]
    public void Bench()
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_DRAW_RECIPE_BENCH") != "1" || EngineReplayOff) return;
        using var rig = CreateRig()!;
        var world = new World(rig);
        world.Texture = world.Tiled(0);
        var submission = 1_000_000UL;
        Compare("plan", world.Kinds.Length * 150, world.Frame(150));
        var materials = new MaterialFrames(world);
        Compare("materials", 600, materials.Frame(600));

        void Compare(string name, int draws, ScenePm4 frame)
        {
            const int repeats = 6;
            const int framesPerArm = 10;
            uint[] words = [.. frame.ToArray()];
            var commands = rig.Memory.Upload<uint>(words, 256);
            var times = new Dictionary<DrawRecipes.RecipeMode, List<(double Instructions, double Cycles)>> { [DrawRecipes.RecipeMode.Off] = [], [DrawRecipes.RecipeMode.On] = [] };
            _ = DrawRecipes.TakeReport();
            // The first repeats are the runtime's own warm-up.
            for (var repeat = -3; repeat < repeats; repeat++)
            {
                DrawRecipes.RecipeMode[] order = [DrawRecipes.RecipeMode.Off, DrawRecipes.RecipeMode.On, DrawRecipes.RecipeMode.On, DrawRecipes.RecipeMode.Off];
                foreach (var mode in order)
                {
                    DrawRecipes.Mode = mode;
                    for (var index = 0; index < framesPerArm; index++)
                    {
                        rig.Host.CommandStream.EnqueueGraphics(commands, (uint)words.Length, submission++, null);
                        Thread.Sleep(30);
                        ulong instructions = 0, cycles = 0;
                        rig.RecordPending(pass =>
                        {
                            var before = ThreadCounts();
                            pass();
                            var after = ThreadCounts();
                            instructions += after.Instructions - before.Instructions;
                            cycles += after.Cycles - before.Cycles;
                        });
                        rig.Drain();
                        // The first frames after a flip learn the recipes.
                        if (repeat >= 0 && index >= 2) times[mode].Add(((double)instructions / draws, (double)cycles / draws));
                    }
                }
            }

            Assert.Empty(rig.Fatals);
            foreach (var (mode, values) in times)
            {
                Output.WriteLine($"{name} {mode} per draw: instructions {Spread(values.Select(value => value.Instructions))} cycles {Spread(values.Select(value => value.Cycles))} of {values.Count} frames");
            }

            Output.WriteLine($"{name} recipes: {DrawRecipes.TakeReport()}");
        }
    }

    private static string Spread(IEnumerable<double> values)
    {
        double[] sorted = [.. values.Order()];
        return FormattableString.Invariant($"median={sorted[sorted.Length / 2]:F0} p25={sorted[sorted.Length / 4]:F0} p75={sorted[sorted.Length * 3 / 4]:F0}");
    }

    // What this thread has run so far (THSC_CPI).
    private static unsafe (ulong Instructions, ulong Cycles) ThreadCounts()
    {
        var counts = stackalloc ulong[2];
        Assert.Equal(0, ReadThreadCounts(1, counts, 2 * sizeof(ulong)));
        return (counts[0], counts[1]);
    }

    [DllImport("libSystem.dylib", EntryPoint = "thread_selfcounts")]
    private static extern unsafe int ReadThreadCounts(uint type, void* counts, nuint size);

    // Draws of three materials taking turns. Each samples eight textures whose descriptors, with their sampler, stand in a
    // table of its own.
    private sealed class MaterialFrames
    {
        private const int TexturesPerMaterial = 8;
        private readonly World _world;
        private readonly uint[][] _programs = [Material(0x0B0A0908), Material(0x0B08090A), Material(0x0B09080A)];
        private readonly ulong[] _tables;

        public MaterialFrames(World world)
        {
            _world = world;
            var textures = Enumerable.Range(0, TexturesPerMaterial * _programs.Length).Select(index =>
            {
                var address = world.Rig.Memory.Allocate(TextureBytes, 0x10000);
                world.Fill(address, 0xFF000000 | (uint)index);
                return address;
            }).ToArray();
            _tables = [.. _programs.Select((_, material) => world.Rig.Memory.Upload<uint>(
                [.. textures.Skip(material * TexturesPerMaterial).Take(TexturesPerMaterial).SelectMany(World.Tiled), .. Descriptors.Sampler()], 256))];
        }

        // MRT0 = the sum of eight 2D textures at PARAM0.xy, their T# at s[4:5] + 32 * i and one S# after them.
        private static uint[] Material(uint export)
        {
            List<uint> code = [0xBEFC0310];                                          // s_mov_b32 m0, s16
            for (var index = 0u; index < TexturesPerMaterial; index++)
                code.AddRange([0xF40C0002 | ((16 + (8 * index)) << 6), 0xFA000000 | (32 * index)]); // s_load_dwordx8 s[16+8i:], s[4:5], 32i
            code.AddRange([0xF4080002 | (80 << 6), 0xFA000000 | (32 * TexturesPerMaterial)]);       // s_load_dwordx4 s[80:83], s[4:5], 256
            code.Add(0xBF8CC07F);                                                    // s_waitcnt lgkmcnt(0)
            code.AddRange([0xC8080000, 0xC8090001, 0xC80C0100, 0xC80D0101]);         // v2, v3 = PARAM0.xy
            for (var index = 0u; index < TexturesPerMaterial; index++)
                code.AddRange([0xF0800F08, (20u << 21) | ((4 + (2 * index)) << 16) | ((8 + (4 * index)) << 8) | 2]); // image_sample v[8+4i:], v[2:3], s[16+8i:], s[80:83]
            code.Add(0xBF8C3F70);                                                    // s_waitcnt vmcnt(0)
            for (var index = 1u; index < TexturesPerMaterial; index++)
                for (var channel = 8u; channel < 12; channel++)
                    code.Add(0x06000100 | (channel << 17) | (channel << 9) | (channel + (4 * index))); // v_add_f32 vc, v(c+4i), vc
            code.AddRange([0xF800180F, export, 0xBF810000]);                         // exp mrt0 ... done vm ; s_endpgm
            return [.. code];
        }

        public ScenePm4 Frame(int draws)
        {
            var pm4 = new ScenePm4();
            for (var draw = 0; draw < draws; draw++)
            {
                var material = draw % _programs.Length;
                _world.State.ColorTarget(0, _world.Targets[0], Size, Size).Viewport(0, 0, Size, Size)
                    .ScreenScissor(draw % 16 * 2, 0, (draw % 16 * 2) + 2, (int)Size);
                _world.Emit(pm4, _programs[material], [0, 0, 0, 0, Descriptors.Lo(_tables[material]), Descriptors.Hi(_tables[material])], (uint)Quad.Length);
            }

            return pm4;
        }
    }
}
