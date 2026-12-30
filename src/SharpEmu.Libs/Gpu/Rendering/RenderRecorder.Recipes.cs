// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.Libs.Gpu.Rendering;

// Draw recipes (DrawRecipes): the recorder's half. A draw the replay cannot take, because the draw before it had other
// programs or images, is looked up by its own. One found is drawn as a replay whose buffers and tables all differ
// (TryReplayDraw), from the recipe the host puts in the place of the sealed draw.
//
// The key compares the descriptor arrays by reference. The resource materializer hands every draw whose descriptors
// evaluate the same the same arrays, and a published snapshot's arrays are never written, so equal references are equal
// words; the key holds them, so no other array can take their place. An array of other identity but equal words is only
// not found. What the arrays point to (image contents, residency, sampler views) is the host's to confirm at every play.
internal sealed partial class RenderRecorder
{
    internal readonly struct RecipeKey : IEquatable<RecipeKey>
    {
        private static readonly uint[][] NoWords = [];

        private readonly ShaderProgram _vertex;
        private readonly ShaderProgram _pixel;
        private readonly StageKey _vertexStage;
        private readonly StageKey _pixelStage;
        private readonly int _hash;

        private readonly record struct StageKey(ShaderProgramInfo? Program, ulong ShaderBase, uint[][] Images, uint[][] Samplers)
        {
            public static StageKey Of(in ShaderStageResources stage) => new(stage.Program, stage.ShaderBase,
                stage.Resources.Images is { Length: > 0 } images ? images : NoWords,
                stage.Resources.Samplers is { Length: > 0 } samplers ? samplers : NoWords);

            public bool Same(in StageKey other) =>
                ReferenceEquals(Program, other.Program) && ShaderBase == other.ShaderBase &&
                ReferenceEquals(Images, other.Images) && ReferenceEquals(Samplers, other.Samplers);

            public uint Hash() =>
                ((uint)RuntimeHelpers.GetHashCode(Program) * 0x9E3779B1u) ^ ((uint)RuntimeHelpers.GetHashCode(Images) * 0x85EBCA77u) ^
                ((uint)RuntimeHelpers.GetHashCode(Samplers) * 0xC2B2AE3Du) ^ (uint)(ShaderBase >> 8);
        }

        // pixel: default when the draw has no active pixel stage.
        internal RecipeKey(ShaderProgram vertexProgram, ShaderProgram pixelProgram, in ShaderStageResources vertex, in ShaderStageResources pixel)
        {
            _vertex = vertexProgram;
            _pixel = pixelProgram;
            _vertexStage = StageKey.Of(in vertex);
            _pixelStage = pixel.Program is null ? new StageKey(null, 0, NoWords, NoWords) : StageKey.Of(in pixel);
            var hash = (_vertexStage.Hash() * 31) ^ _pixelStage.Hash() ^ ((uint)vertexProgram.Id * 0x27D4EB2Fu) ^ ((uint)pixelProgram.Id * 0x165667B1u);
            _hash = (int)(hash ^ (hash >> 15));
        }

        public bool Equals(RecipeKey other) =>
            _hash == other._hash && _vertex == other._vertex && _pixel == other._pixel &&
            _vertexStage.Same(in other._vertexStage) && _pixelStage.Same(in other._pixelStage);

        public override bool Equals(object? obj) => obj is RecipeKey other && Equals(other);

        public override int GetHashCode() => _hash;
    }

    private sealed class DrawRecipe
    {
        // The host's part (IRenderHost.KeepDrawRecipe); null until the draw has come twice, so that one that never comes
        // again costs an entry and no copy.
        public object? Kept;
        public int Seen;
        // Plays refused in a row, and the draws that do not ask again because of them.
        public int Failures;
        public int Skip;
    }

    private const int DrawsBeforeRecipe = 2;
    private const int MostFailures = 6;

    private Dictionary<RecipeKey, DrawRecipe> _recipes = new();
    private Dictionary<RecipeKey, DrawRecipe> _recipesOld = new();
    private DrawRecipe? _recipeToLearn;
    private bool _recipeExpected;

    /// <summary>Recipes and draws seen once, for tests.</summary>
    internal (int Recipes, int Entries) RecipeCounts =>
        (_recipes.Values.Count(static recipe => recipe.Kept is not null) + _recipesOld.Values.Count(static recipe => recipe.Kept is not null),
            _recipes.Count + _recipesOld.Count);

    // A flip of the switch starts empty, so that both arms of a live comparison pay for their own.
    private void WatchRecipeSwitch() => LiveSwitches.DirectDraws.Subscribe(this, static (recorder, _) => recorder.ClearRecipes());

    internal void ClearRecipes()
    {
        _recipes.Clear();
        _recipesOld.Clear();
        _recipeToLearn = null;
        _recipeExpected = false;
    }

    // The recipe of a draw the replay does not take, or null: then the draw takes the full path, which may leave one
    // (LearnRecipe). The conditions are the replay's (IsReplayCandidate, SealReplay) but those on the draw before it.
    private DrawRecipe? FindRecipe(ResolvedDraw record, in DrawState state, bool inPlace, VertexInputInfo vertexInput, PixelInputInfo pixelInput)
    {
        if (!_host.KeepsDrawRecipes || DrawRecipes.Mode == DrawRecipes.RecipeMode.Off || !DrawReplayEnabled || !inPlace ||
            record.Kind != ResolvedDrawKind.Draw || StoresMemory(record) || record.WriteStages != GpuPipelineStage.None ||
            record.IndirectOffsets is not null || record.IndexedTrace is not null || vertexInput.Tessellation is not null ||
            MeshDrawTrace.Active || _host.CurrentItemSequence == 0 || !IsRecipeStage(vertexInput.StageRef) ||
            (state.PixelActive && !IsRecipeStage(pixelInput.StageRef)))
        {
            return null;
        }

        DrawRecipes.NoteLookup();
        var key = new RecipeKey(state.Programs.Vertex, state.PixelActive ? state.Programs.Pixel : default,
            vertexInput.StageRef, PixelStageOf(state.PixelActive, pixelInput));
        var recipe = RecipeOf(in key);
        if (recipe.Kept is null)
        {
            DrawRecipes.NoteUnknown();
            _recipeToLearn = recipe;
            return null;
        }

        if (recipe.Skip > 0)
        {
            recipe.Skip--;
            DrawRecipes.NoteWaiting();
            return null;
        }

        return recipe;
    }

    // Everything a stage binds is in its key or bound by the draw that plays the recipe, which needs a host that binds the
    // buffers of a replayed stage again.
    private bool IsRecipeStage(in ShaderStageResources stage) =>
        IsDrawReplayable(stage.Program) && _host.RebindsReplayedStages(stage.Program) && stage.ThreadLimits is null && !stage.GpuThreadLimits && stage.MeshDraw is null &&
        stage.TessellationData is not { Length: > 0 } && stage.CallArguments is not { Length: > 0 } &&
        (stage.Resources.DeviceAddressRanges.Length == 0 || ReplaysPointerReads) && stage.Resources.BindlessImages.Length == 0 && stage.Resources.Heaps.Length == 0;

    private DrawRecipe RecipeOf(in RecipeKey key)
    {
        if (_recipes.TryGetValue(key, out var recipe))
        {
            return recipe;
        }

        if (!_recipesOld.Remove(key, out recipe))
        {
            recipe = new DrawRecipe();
        }

        if (_recipes.Count >= DrawRecipes.Capacity)
        {
            (_recipesOld, _recipes) = (_recipes, _recipesOld);
            _recipes.Clear();
            DrawRecipes.NoteTurnover();
        }

        _recipes.Add(key, recipe);
        return recipe;
    }

    // After the full path of a draw without a recipe left a sealed replay.
    private void LearnRecipe()
    {
        if (_recipeToLearn is not { } recipe)
        {
            return;
        }

        _recipeToLearn = null;
        if (++recipe.Seen < DrawsBeforeRecipe)
        {
            return;
        }

        recipe.Kept = _host.KeepDrawRecipe(out var refusal);
        if (recipe.Kept is null)
        {
            DrawRecipes.Refuse(refusal);
            // One that cannot be kept now may be later, but is not asked about at every draw.
            recipe.Failures = Math.Min(recipe.Failures + 1, MostFailures);
            recipe.Seen = DrawsBeforeRecipe - (1 << recipe.Failures);
            return;
        }

        recipe.Failures = 0;
        DrawRecipes.NoteCapture();
    }

    // False: the draw takes the full path.
    private static bool RefuseRecipe(DrawRecipe recipe, DrawRecipes.Refusal refusal)
    {
        DrawRecipes.Refuse(refusal);
        if (refusal == DrawRecipes.Refusal.Generation)
        {
            recipe.Kept = null;
            recipe.Seen = DrawsBeforeRecipe - 1;
            return false;
        }

        // The rest say something about this moment, not about the recipe.
        if (refusal is not (DrawRecipes.Refusal.Images or DrawRecipes.Refusal.SamplerClass or DrawRecipes.Refusal.Rebind))
        {
            return false;
        }

        // The first refusal is most often the last: the full path renews what the recipe names. After that it waits for
        // 2, 6, 14... draws.
        recipe.Failures = Math.Min(recipe.Failures + 1, MostFailures);
        recipe.Skip = (1 << recipe.Failures) - 2;
        return false;
    }

    // The draw is what the next one is compared with, as after SealReplay.
    private void SealRecipe(in DrawState state, VertexInputInfo vertexInput, PixelInputInfo pixelInput)
    {
        _replayVertex = vertexInput.StageRef;
        _replayPixel = PixelStageOf(state.PixelActive, pixelInput);
        _replayVertexBuffers = vertexInput.Buffers;
        _replayVertexAttributes = vertexInput.Attributes;
        _replayPixelActive = state.PixelActive;
        _replayVertexProgram = state.Programs.Vertex;
        _replayPixelProgram = state.PixelActive ? state.Programs.Pixel : default;
        _replayCanShareRun = false;
        _replayValid = true;
    }

    // SHARPEMU_DIRECT_DRAWS=verify, inside the open preparation: what the recipe would bind, for VerifyRecipe.
    private void ExpectRecipe(DrawRecipe recipe, in DrawState state, VertexInputInfo vertexInput, PixelInputInfo pixelInput)
    {
        var refusal = _host.ExpectDrawRecipe(recipe.Kept!, vertexInput.StageRef, PixelStageOf(state.PixelActive, pixelInput), state.PixelActive);
        if (refusal != DrawRecipes.Refusal.Count)
        {
            RefuseRecipe(recipe, refusal);
            return;
        }

        recipe.Failures = 0;
        _recipeExpected = true;
    }

    // Right after the full path committed its bindings.
    private void VerifyRecipe(in DrawState state)
    {
        if (!_recipeExpected)
        {
            return;
        }

        _recipeExpected = false;
        if (_host.CompareDrawRecipe(out var compared) is { } difference)
        {
            throw _host.Fatal(
                $"{(DrawRecipes.Mode == DrawRecipes.RecipeMode.Verify ? "SHARPEMU_DIRECT_DRAWS" : "SHARPEMU_DRAW_REPLAY_POINTER_READS")}=verify: a draw differs from its recipe: vertex=0x{state.Programs.VertexInput.StageRef.Program?.Hash ?? 0:X16} " +
                $"pixel=0x{(state.PixelActive ? state.Programs.PixelInput.StageRef.Program?.Hash ?? 0 : 0):X16}: {difference}.");
        }

        DrawRecipes.NoteVerified(compared);
    }
}
