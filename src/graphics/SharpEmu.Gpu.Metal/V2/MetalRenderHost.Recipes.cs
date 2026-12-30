// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Draw recipes on the Metal host (DrawRecipes, RenderRecorder.Recipes.cs): the draw replay's capture
/// (MetalRenderHost.Replay.cs) kept beyond its draw, submission and pass, for any later draw with the same programs, images
/// and samplers. Loading one makes it the sealed draw with nothing of its buffers left, and
/// <see cref="TryReplayDrawTables"/> does the rest: it binds the draw's own buffers, writes its shader data, argument buffers
/// and push data into this command buffer, and refuses when that moved what the draw stands on.
///
/// What is kept, and why it may be bound again:
/// <list type="bullet">
/// <item>Textures: not kept themselves but as their texture memo entries. An entry changes in place for its own key only
/// (RememberTexture), so it is what a lookup of the same T# and shape finds until the memo is cleared, which the memo's
/// generation tells. Every play confirms each entry's stamp as BindResources does (ReacquireMemoRun), which also touches the
/// image and names it to this submission. An image that changed, moved, lost residency or became a target fails its stamp.</item>
/// <item>Samplers: their handles, valid while the sampler cache is not cleared (its generation) and each sampler's view
/// class is the same, which is worked out again from the entries' requests.</item>
/// <item>The stage objects are the recipe's own: the host's, one per stage kind, are prepared again by the next full draw.</item>
/// </list>
/// The ranges of a stage that reads through device addresses are the draw's own, bound as at any replay (BindPointerStages).
/// Never kept: what the replay's capture refuses (CaptureStage: storage images, written buffers, bindless tables and heaps,
/// device-address stores, movie planes). While the host movie has a frame, no recipe plays: which texture it stands in for
/// follows the movie, and no stamp shows it.
/// </summary>
internal sealed partial class MetalRenderHost
{
    private sealed class KeptStage
    {
        public MetalStageBindings Bindings = null!;
        public int StageIndex;
        public bool HasTable;
        public bool Pointers;
        public TextureMemoEntry[] Entries = [];
    }

    private sealed class KeptDraw
    {
        public KeptStage[] Stages = [];
        public long MemoGeneration;
        public long SamplerGeneration;
    }

    // The stage objects the draw now recorded binds: the host's own (PrepareBindings), or those of a replay or a recipe.
    private readonly MetalStageBindings?[] _drawStages = new MetalStageBindings?[StageCount];

    private MetalStageBindings DrawStage(int stageIndex) => _drawStages[stageIndex] ?? _stageBindings[stageIndex];

    /// <summary>Tests: runs before a recipe is loaded or worked out, as work between two draws would.</summary>
    internal Action? RecipeProbe { get; set; }

    /// <summary>Tests: changes what a recipe is expected to bind (verify), as a recipe that is wrong would.</summary>
    internal Action<List<(string Name, object? Value)>>? RecipeExpectedProbe { get; set; }

    /// <summary>Tests: the samplers released and made anew, as far as recipes and stage plans can tell.</summary>
    internal void AdvanceSamplerGenerationForTest() => _samplerGeneration++;

    /// <summary>Tests: whether the open encoder was told of a texture over the guest range (useResource).</summary>
    internal bool EncoderNamesForTest(ulong address, ulong size) =>
        _imageCache.ImagesOverForTest(address, size).Any(image =>
            _encoderResidentResources.AsSpan(0, _encoderResidentCount).Contains(image.Texture));

    bool IRenderHost.KeepsDrawRecipes => DrawReplayEnabled;

    object? IRenderHost.KeepDrawRecipe(out DrawRecipes.CaptureRefusal refusal)
    {
        var capture = _drawReplay;
        if (!capture.Sealed || capture.Commit != _replayCommits || capture.Serial != _submissionSerial)
        {
            refusal = DrawRecipes.CaptureRefusal.Unsealed;
            return null;
        }

        var kept = new KeptDraw
        {
            Stages = new KeptStage[capture.StageCount],
            MemoGeneration = _textureMemoGeneration,
            SamplerGeneration = _samplerGeneration,
        };
        for (var position = 0; position < capture.StageCount; position++)
        {
            var stage = capture.Stages[position];
            var bindings = stage.Bindings;
            var entries = new TextureMemoEntry[bindings.ImageCount];
            for (var index = 0; index < entries.Length; index++)
            {
                // The entry the binding was found in, or the one its acquire made (CaptureStage: every image has one).
                var entry = bindings.MemoHits[index] ?? (_textureMemo.TryGetValue(bindings.MemoKeys[index], out var made) ? made : null);
                if (entry is null || entry.Texture != bindings.Textures[index] || entry.ResourceId != bindings.TextureIds[index] ||
                    bindings.MipTextures[index] is not null)
                {
                    refusal = DrawRecipes.CaptureRefusal.ImageNotMemoised;
                    return null;
                }

                entries[index] = entry;
            }

            kept.Stages[position] = new KeptStage
            {
                Bindings = CopyForRecipe(bindings, entries),
                StageIndex = stage.StageIndex,
                HasTable = stage.HasTable,
                Pointers = stage.Pointers,
                Entries = entries,
            };
        }

        refusal = DrawRecipes.CaptureRefusal.Count;
        return kept;
    }

    // The stage object of a recipe, its arrays no longer than the stage needs (the host's keep the largest any stage did). It
    // has no Requests: RequestAt reads the memo entries'.
    private static MetalStageBindings CopyForRecipe(MetalStageBindings source, TextureMemoEntry[] entries)
    {
        var copy = new MetalStageBindings
        {
            StageResources = source.StageResources,
            Program = source.Program,
            Plan = source.Plan,
            ImageCount = source.ImageCount,
            SamplerCount = source.SamplerCount,
            BufferCount = source.BufferCount,
            Textures = new nint[source.ImageCount],
            TextureIds = new ulong[source.ImageCount],
            MipTextures = new nint[]?[source.ImageCount],
            MipTextureIds = new ulong[]?[source.ImageCount],
            Images = new ResourceSlotIdentifier[source.ImageCount],
            IsStorage = new bool[source.ImageCount],
            MemoHits = new TextureMemoEntry?[source.ImageCount],
            Samplers = source.Samplers[..source.SamplerCount],
            SamplerIds = source.SamplerIds[..source.SamplerCount],
            SamplerViewClasses = source.SamplerViewClasses[..source.SamplerCount],
            Buffers = new MetalGuestRange[source.BufferCount],
            BufferLengths = new uint[source.BufferCount],
            ShaderData = new uint[source.Program.Bindings!.ShaderDataDwordCount],
        };
        entries.CopyTo(copy.MemoHits, 0);
        return copy;
    }

    DrawRecipes.Refusal IRenderHost.LoadDrawRecipe(object recipe)
    {
        var kept = (KeptDraw)recipe;
        var capture = _drawReplay;
        capture.Sealed = false;
        // Before the images are confirmed: confirming one may move them, and TryReplayDrawTables asks again.
        var epoch = _imageCache.Epochs.Binding;
        var imageSet = _imageCache.ImageSetVersion;
        var refusal = ConfirmRecipe(kept);
        if (refusal != DrawRecipes.Refusal.Count)
        {
            return refusal;
        }

        for (var position = 0; position < kept.Stages.Length; position++)
        {
            var stage = kept.Stages[position];
            var loaded = capture.Stages[position];
            loaded.Bindings = stage.Bindings;
            loaded.StageIndex = stage.StageIndex;
            loaded.Prepares = _stagePrepares[stage.StageIndex];
            loaded.BindingEpoch = epoch;
            loaded.ImageSet = imageSet;
            // The argument buffer is written for this draw (RecaptureReboundStage).
            loaded.ArgumentBuffer = 0;
            loaded.ArgumentOffset = 0;
            loaded.ArgumentValid = false;
            loaded.UsesDeviceAddresses = false;
            loaded.HasTable = stage.HasTable;
            loaded.Pointers = stage.Pointers;
            loaded.PointerTable = 0;
            loaded.Layout = stage.Bindings.Program.Bindings!;
            loaded.UserDataBase = stage.Bindings.Program.UserDataBase;
            loaded.ReadCount = 0;
            loaded.WrittenCount = 0;
        }

        capture.StageCount = kept.Stages.Length;
        // Writing the argument buffers names the textures (WriteTextureField); the seal keeps them for the replays after it.
        capture.UsedCount = 0;
        // The draw binds its own vertex buffers after the replay; the seal reads where they came from.
        capture.VertexCount = 0;
        capture.ObtainCount = 0;
        capture.OwnVertexBuffers = true;
        _replayClampCount = 0;
        _replayObtainCount = 0;
        _replayRecordsOverflowed = false;
        capture.Commit = _replayCommits;
        capture.Serial = _submissionSerial;
        capture.PassSerial = _renderPassSerial;
        capture.Sealed = true;
        return DrawRecipes.Refusal.Count;
    }

    // Everything of the recipe is what a full path would find now; the stage objects then hold the textures it would bind.
    private DrawRecipes.Refusal ConfirmRecipe(KeptDraw kept)
    {
        RecipeProbe?.Invoke();
        if (_commandBuffer.IsNull || !_renderingActive)
        {
            return DrawRecipes.Refusal.Rendering;
        }

        if (!ReadBindingTracesOff || !ReadBindingMemoEnabled)
        {
            return DrawRecipes.Refusal.Traces;
        }

        if (_bindlessDeclarations.Count != 0)
        {
            return DrawRecipes.Refusal.Bindless;
        }

        // The trace looks at the planes of every draw, which a recipe would not prepare.
        if (_hostMovie.HasFrame || MovieTrace is not null)
        {
            return DrawRecipes.Refusal.HostMovie;
        }

        if (kept.MemoGeneration != _textureMemoGeneration || kept.SamplerGeneration != _samplerGeneration)
        {
            return DrawRecipes.Refusal.Generation;
        }

        Span<byte> classes = stackalloc byte[64];
        foreach (var stage in kept.Stages)
        {
            var bindings = stage.Bindings;
            if (bindings.ImageCount != 0 && ReacquireMemoRun(bindings, 0) != bindings.ImageCount)
            {
                return DrawRecipes.Refusal.Images;
            }

            for (var index = 0; index < stage.Entries.Length; index++)
            {
                bindings.Images[index] = stage.Entries[index].Image;
            }

            if (bindings.SamplerCount == 0)
            {
                continue;
            }

            var current = bindings.SamplerCount <= classes.Length ? classes[..bindings.SamplerCount] : new byte[bindings.SamplerCount];
            MetalSamplerViewClasses.Resolve(bindings.Program.Resources!.Info.SampledPairs, bindings, current);
            for (var index = 0; index < current.Length; index++)
            {
                // Only this class of a sampler's views chooses its handle (PrepareBindings).
                if (current[index] == MetalSamplerViewClasses.AllInteger != (bindings.SamplerViewClasses[index] == MetalSamplerViewClasses.AllInteger))
                {
                    return DrawRecipes.Refusal.SamplerClass;
                }
            }
        }

        return DrawRecipes.Refusal.Count;
    }

    // ---- SHARPEMU_DIRECT_DRAWS=verify ----

    private readonly List<(string Name, object? Value)> _recipeExpected = [];
    private long _recipeExpectedCommits;
    private ulong _recipeExpectedSerial;

    DrawRecipes.Refusal IRenderHost.ExpectDrawRecipe(object recipe, in ShaderStageResources vertex, in ShaderStageResources pixel, bool pixelActive)
    {
        var kept = (KeptDraw)recipe;
        _recipeExpected.Clear();
        var refusal = ConfirmRecipe(kept);
        if (refusal != DrawRecipes.Refusal.Count)
        {
            return refusal;
        }

        if (kept.Stages.Length != (pixelActive ? 2 : 1))
        {
            throw Fatal($"A draw recipe has {kept.Stages.Length} stages for a draw with pixelActive={pixelActive}.");
        }

        var serial = _submissionSerial;
        foreach (var stage in kept.Stages)
        {
            var captured = new ReplayStage { Bindings = stage.Bindings, StageIndex = stage.StageIndex, Layout = stage.Bindings.Program.Bindings! };
            ref readonly var resources = ref stage.StageIndex == StageFragment ? ref pixel : ref vertex;
            if (!RebindStageBuffers(captured, in resources))
            {
                return DrawRecipes.Refusal.Rebind;
            }

            WriteReboundShaderData(captured, in resources);
        }

        // All of them before any argument buffer takes the address table, which binding a range may write again.
        foreach (var stage in kept.Stages)
        {
            if (stage.Pointers)
            {
                BindDeviceAddressRanges(stage.Bindings, stage.Bindings.Program.Resources!.Info, stage.Bindings.StageResources.Resources);
            }
        }

        if (serial != _submissionSerial)
        {
            return DrawRecipes.Refusal.Rebind;
        }

        foreach (var stage in kept.Stages)
        {
            var index = stage.StageIndex;
            var before = (_stageArgumentBuffers[index], _stageArgumentOffsets[index], _stageArgumentValid[index], _stageUsesDeviceAddresses[index]);
            WriteArgumentBuffer(stage.Bindings, index);
            DescribeRecipeStage(_recipeExpected, stage.Bindings, index);
            (_stageArgumentBuffers[index], _stageArgumentOffsets[index], _stageArgumentValid[index], _stageUsesDeviceAddresses[index]) = before;
        }

        _recipeExpectedCommits = _replayCommits;
        _recipeExpectedSerial = serial;
        RecipeExpectedProbe?.Invoke(_recipeExpected);
        return DrawRecipes.Refusal.Count;
    }

    // The argument buffer by field, the shader data the push data is made of, and the images, by which a pass is joined.
    private void DescribeRecipeStage(List<(string Name, object? Value)> state, MetalStageBindings stage, int stageIndex)
    {
        DescribeArguments(state, stageIndex, stage);
        state.Add(($"shader_data[{stageIndex}]",
            Convert.ToHexString(MemoryMarshal.AsBytes(stage.ShaderData.AsSpan(0, (int)stage.Program.Bindings!.ShaderDataDwordCount)))));
        for (var index = 0; index < stage.ImageCount; index++)
        {
            state.Add(($"image[{stageIndex}][{index}]", (stage.Images[index], stage.Textures[index], stage.IsStorage[index])));
        }

        if (stage.Program.UsesDeviceAddresses)
        {
            state.Add(($"device_ranges[{stageIndex}]", DescribeDeviceRanges(stage)));
        }
    }

    string? IRenderHost.CompareDrawRecipe(out bool compared)
    {
        compared = _recipeExpectedCommits + 1 == _replayCommits && _recipeExpectedSerial == _submissionSerial;
        if (!compared)
        {
            return null;
        }

        var actual = new List<(string Name, object? Value)>();
        for (var position = 0; position < _replayCommitStageCount; position++)
        {
            var stage = _replayCommitStages[position]!;
            DescribeRecipeStage(actual, stage, StageIndexOf(stage.Program.Stage));
        }

        return BindingDifferences(actual, _recipeExpected);
    }

    private static string? BindingDifferences(List<(string Name, object? Value)> actual, List<(string Name, object? Value)> expected)
    {
        var differences = new List<string>();
        if (actual.Count != expected.Count)
        {
            differences.Add($"entries {actual.Count} != {expected.Count}");
        }

        for (var index = 0; index < Math.Min(actual.Count, expected.Count); index++)
        {
            if (actual[index].Name != expected[index].Name || !Equals(actual[index].Value, expected[index].Value))
            {
                differences.Add($"{actual[index].Name}={actual[index].Value} != {expected[index].Name}={expected[index].Value}");
            }
        }

        return differences.Count == 0 ? null : string.Join("; ", differences);
    }
}
