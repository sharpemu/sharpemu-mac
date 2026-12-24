// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;
using ResourceSnapshot = SharpEmu.ShaderCompiler.Resources.ResourceSnapshot;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

// The recorder's half of draw recipes (RenderRecorder.Recipes.cs): which draw finds which recipe, when one is made, and how
// long a refused one is left alone. What a recipe binds is the host's (DrawRecipeSceneTests of the Metal backend).
[Collection(SchedulingStateCollection.Name)]
public sealed class DrawRecipeTests : IDisposable
{
    private static readonly uint[][] FirstImages = [[0x1000, 0, 0, 0, 0, 0, 0, 0]];
    private static readonly uint[][] SecondImages = [[0x2000, 0, 0, 0, 0, 0, 0, 0]];
    private static readonly ShaderProgramInfo Vertex = ReplayableProgram(ShaderStageKind.Vertex, 0x4EC1_0001);
    private static readonly ShaderProgramInfo Pixel = ReplayableProgram(ShaderStageKind.Pixel, 0x4EC1_0002);
    private static readonly ShaderProgramInfo OtherPixel = ReplayableProgram(ShaderStageKind.Pixel, 0x4EC1_0003);

    private readonly RecordingRenderHost _host = new()
    {
        AcceptDrawReplay = true, ReplaysTableDraws = true, RebindsReplayedStages = true, KeepsReboundDraw = true, KeepsDrawRecipes = true,
        Scope = new DrawScopeToken(1, 0, 0),
    };

    private readonly DrawRecipes.RecipeMode _mode = DrawRecipes.Mode;
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderRecorder _recorder;
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();
    private readonly RegisterBanks _banks = Banks();
    private long _sequence;

    public DrawRecipeTests()
    {
        DrawRecipes.Mode = DrawRecipes.RecipeMode.On;
        var pendingWrites = new PendingGpuWrites();
        var pool = new RecordPool();
        _recorder = new RenderRecorder(_host, _pipelines, strictDrawResources: true, pendingWrites, pool);
        _executor = new RenderExecutor(_host, _pipelines, _recorder, pendingWrites, pool);
        // The first draw acquires the targets: it can join no pass, so it asks for no recipe and leaves none.
        Draw(images: [[0x7000, 0, 0, 0, 0, 0, 0, 0]]);
        Assert.Equal((0, 0), _recorder.RecipeCounts);
        _host.Calls.Clear();
        _ = DrawRecipes.TakeReport();
    }

    public void Dispose()
    {
        DrawRecipes.Mode = _mode;
        _fatal.Dispose();
    }

    private static ShaderProgramInfo ReplayableProgram(ShaderStageKind stage, ulong hash)
    {
        var info = new ShaderResourceInfo();
        return new ShaderProgramInfo
        {
            Stage = stage,
            Hash = hash,
            ParameterExportMask = 1,
            Resources = new SpecializedResourceInfo { Info = info },
            Bindings = BindingLayout.Allocate(info, [], usesGlobalDataShare: false, usesFlattenedTable: false, usesShaderBase: false),
        };
    }

    // One draw of 3 vertices by the first or the second pixel program, which samples these images.
    private void Draw(bool other = false, uint[][]? images = null, uint[][]? samplers = null, uint[]? userData = null, VertexInputBuffer[]? vertexBuffers = null)
    {
        var program = other ? OtherPixel : Pixel;
        var programs = Programs(vertexBuffers: vertexBuffers, vertexStage: new ShaderStageResources(Vertex, new ResourceSnapshot()),
            pixelStage: new ShaderStageResources(program,
                new ResourceSnapshot { Images = images ?? FirstImages, Samplers = samplers ?? [], UserData = userData ?? [] }));
        _pipelines.Graphics = new GraphicsPrograms(programs.VertexInput, programs.PixelInput) { Vertex = programs.Vertex, Pixel = new ShaderProgram(other ? 0x44u : 0x22u) };
        _banks.MarkWritten(1u << (int)RegisterStamp.ShaderPrograms);
        _host.ItemSequence = ++_sequence;
        _executor.DrawAuto(1, _banks, Auto(3));
    }

    // The two programs by turns.
    private void Turns(int turns)
    {
        for (var turn = 0; turn < turns; turn++)
        {
            Draw();
            Draw(other: true);
        }
    }

    private int Count(string prefix) => _host.Calls.Count(call => call.StartsWith(prefix, StringComparison.Ordinal));

    private static Dictionary<string, long> Counters() =>
        Regex.Matches(DrawRecipes.TakeReport(), @"([a-z_]+)[:=](\d+)").ToDictionary(match => match.Groups[1].Value, match => long.Parse(match.Groups[2].Value));

    [Fact]
    public void DrawsOfTwoProgramsByTurnsPlayRecipesFromTheThirdTurnOn()
    {
        Turns(5);

        Assert.Equal(10, Count("draw 3 1 0 0"));
        Assert.Equal(4, Count("commit Graphics"));
        Assert.Equal(2, Count("keep_recipe Count"));
        Assert.Equal(6, Count("load_recipe Count"));
        Assert.Equal(6, Count("replay_rebound vertex=True pixel=True"));
        Assert.Equal((2, 2), _recorder.RecipeCounts);
        var counters = Counters();
        Assert.Equal((10, 4, 6, 2), (counters["lookups"], counters["unknown"], counters["plays"], counters["made"]));
    }

    [Theory]
    [InlineData(0, true)]
    [InlineData(1, false)]
    public void NoRecipeIsLookedUpWhenTheSwitchIsOffOrTheHostKeepsNone(int mode, bool keeps)
    {
        DrawRecipes.Mode = (DrawRecipes.RecipeMode)mode;
        _host.KeepsDrawRecipes = keeps;
        Turns(4);

        Assert.Equal(8, Count("commit Graphics"));
        Assert.Equal(0, Count("keep_recipe") + Count("load_recipe"));
        Assert.Equal(0, Counters()["lookups"]);
    }

    // A draw that repeats the one before it is the replay's, also when that one played a recipe.
    [Fact]
    public void TheReplayTakesTheDrawAfterARecipe()
    {
        Turns(3);
        Draw(other: true);

        Assert.Equal(2, Count("load_recipe Count"));
        Assert.Equal(1, Count("replay_draw"));
        Assert.Equal(7, Count("draw 3 1 0 0"));
    }

    [Fact]
    public void AnotherImageOrSamplerIsAnotherRecipe()
    {
        uint[][] samplers = [[1, 2, 3, 4]];
        Turns(3);
        _ = DrawRecipes.TakeReport();
        Draw(images: SecondImages);
        Draw(other: true);
        Draw(samplers: samplers);

        var counters = Counters();
        Assert.Equal((2, 1), (counters["unknown"], counters["plays"]));
        Assert.Equal((2, 4), _recorder.RecipeCounts);
    }

    // User data and vertex buffers are the drawing draw's; the recipe's own replay comes before its vertex buffers.
    [Fact]
    public void ARecipeIsPlayedWithTheUserDataAndVertexBuffersOfItsDraw()
    {
        Turns(2);
        _host.Calls.Clear();
        Draw(userData: [7], vertexBuffers: [new VertexInputBuffer(VertexBase, 16, 4, false)]);

        Assert.Equal(1, Count("load_recipe Count"));
        Assert.Equal(0, Count("commit Graphics"));
        var replay = _host.Calls.FindIndex(call => call.StartsWith("replay_rebound", StringComparison.Ordinal));
        var bind = _host.Calls.FindIndex(call => call.StartsWith("bind_vertex ", StringComparison.Ordinal));
        Assert.True(replay >= 0 && bind > replay, string.Join('\n', _host.Calls));
        Assert.NotEqual("bind_vertex ", _host.Calls[bind]);
    }

    // The first refusal costs nothing but itself; the next ones leave the recipe alone for 2, 6, 14... of its draws.
    [Fact]
    public void ARecipeRefusedAgainAndAgainIsAskedLessAndLess()
    {
        Turns(2);
        _host.RecipeRefusal = DrawRecipes.Refusal.Images;
        _ = DrawRecipes.TakeReport();
        Turns(12);

        // Asked at its draws 1, 2, 5 and 12.
        var counters = Counters();
        Assert.Equal((8, 16, 0), (counters["images"], counters["waiting"], counters["plays"]));
        Assert.Equal(28, Count("commit Graphics"));

        // One that plays again is asked every time again.
        _host.RecipeRefusal = DrawRecipes.Refusal.Count;
        Turns(20);
        counters = Counters();
        Assert.Equal((28, 12), (counters["waiting"], counters["plays"]));
        Turns(3);
        Assert.Equal(6, Counters()["plays"]);
    }

    // A pass the draw could not join says nothing about its recipe.
    [Fact]
    public void ARefusalOfTheMomentLeavesTheRecipeAsked()
    {
        Turns(2);
        _host.RecipeRefusal = DrawRecipes.Refusal.Rendering;
        Turns(6);
        Assert.Equal(12, Counters()["rendering"]);
    }

    // What the recipe names was dropped by the host: it is made anew by the draw that found that out.
    [Fact]
    public void ARecipeOfAnEarlierGenerationIsMadeAnew()
    {
        Turns(2);
        _host.RecipeRefusal = DrawRecipes.Refusal.Generation;
        Turns(1);
        Assert.Equal((0, 2), _recorder.RecipeCounts);
        _host.RecipeRefusal = DrawRecipes.Refusal.Count;
        _ = DrawRecipes.TakeReport();
        Turns(2);
        var counters = Counters();
        Assert.Equal((2, 2), (counters["made"], counters["plays"]));
    }

    [Fact]
    public void ADrawTheHostCannotKeepIsAskedAboutLessAndLess()
    {
        _host.RecipeCaptureRefusal = DrawRecipes.CaptureRefusal.ImageNotMemoised;
        Turns(16);
        // Of each program's draws the 2nd, 4th, 8th and 16th.
        Assert.Equal(8, Count("keep_recipe ImageNotMemoised"));
        Assert.Equal(32, Count("commit Graphics"));
        Assert.Equal(8, Counters()["image_not_memoised"]);
    }

    [Fact]
    public void AFlipOfTheSwitchDropsEveryRecipe()
    {
        Turns(3);
        Assert.Equal((2, 2), _recorder.RecipeCounts);
        LiveSwitches.DirectDraws.SetNow((int)DrawRecipes.RecipeMode.Off);
        Assert.Equal((0, 0), _recorder.RecipeCounts);
    }

    // Draws that never come again fill a generation, and one that keeps coming outlives it.
    [Fact]
    public void TheTableIsBoundedAndKeepsWhatIsUsed()
    {
        Turns(2);
        for (var draw = 0; draw < DrawRecipes.Capacity * 3; draw++)
        {
            Draw(images: [[(uint)draw + 0x9000, 0, 0, 0, 0, 0, 0, 0]]);
            if (draw % 1000 == 0) Draw(other: true);
        }

        var (recipes, entries) = _recorder.RecipeCounts;
        Assert.InRange(entries, 1, DrawRecipes.Capacity * 2);
        Assert.Equal(1, recipes);
        _ = DrawRecipes.TakeReport();
        Draw(other: true);
        Assert.Equal(1, Counters()["plays"]);
    }
}
