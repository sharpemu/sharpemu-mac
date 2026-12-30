// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// A draw whose registers are those of an earlier draw takes that draw's programs for its own user data
// (ShaderPipelineCache.ResolveShapes). The caches verify: each such answer is resolved in full as well and must be equal.
public sealed partial class KeptStageInputsTests
{
    private const ulong LoadingVertexAddress = PipelineTestGuest.MemoryBase + 0x4000;
    private const ulong LoadingVertexHeader = PipelineTestGuest.MemoryBase + 0x8300;
    private const ulong ContinuationAddress = PipelineTestGuest.MemoryBase + 0x4800;
    private const ulong ContinuationHeader = PipelineTestGuest.MemoryBase + 0x8400;
    // Four V#s, each of another buffer.
    private const ulong ShapeDescriptors = PipelineTestGuest.MemoryBase + 0xE000;

    private static ulong ShapeDescriptor(int index) => ShapeDescriptors + (ulong)index * 0x40;

    private static uint ShapeBuffer(int index) => unchecked((uint)(StreamBase + (ulong)index * 0x100));

    // A vertex program without vertex tables that loads a V# through the pointer in its first two user data words (s[8:9]) and
    // reads through it, with the pixel program that does the same.
    private ShaderPipelineCache ShapeCache(ResolveMemoMode mode = ResolveMemoMode.Verify)
    {
        for (var index = 0; index < 4; index++)
        {
            _guest.WriteWords(ShapeDescriptor(index), PipelineTestGuest.BufferDescriptor(StreamBase + (ulong)index * 0x100, 16, 4, Format32x4Float));
        }

        UseLoadingPixelProgram(ShapeDescriptor(0));
        _guest.RegisterProgram(LoadingVertexAddress, LoadingVertexHeader, [0xF4080004, 0xFA000000, 0xE0000000, 0x80000000, 0xBF810000],
            PixelUserDataBlock);
        _banks.Shader.Vertex.ExportAddress = LoadingVertexAddress;
        PointVertexAt(ShapeDescriptor(0));
        var cache = MemoCache(mode, admitSeen: true);
        GraphicsResolveShapes.TakeReport();
        Report();
        return cache;
    }

    private void PointVertexAt(ulong descriptor)
    {
        _banks.Shader.Vertex.GeometryUserScalars.Set(0, (uint)descriptor, UserScalarKind.Unknown);
        _banks.Shader.Vertex.GeometryUserScalars.Set(1, (uint)(descriptor >> 32), UserScalarKind.Unknown);
        _banks.MarkWritten(1u << (int)RegisterStamp.VertexUserData);
    }

    private GraphicsPrograms ShapeDraw(ShaderPipelineCache cache, int vertex, int pixel, bool pixelActive = true)
    {
        PointVertexAt(ShapeDescriptor(vertex));
        PointPixelAt(ShapeDescriptor(pixel));
        var programs = Programs(cache, pixelActive);
        Assert.Contains(programs.VertexInput.Stage.Resources.Buffers, words => words[0] == ShapeBuffer(vertex));
        if (pixelActive)
        {
            Assert.Contains(programs.PixelInput.Stage.Resources.Buffers, words => words[0] == ShapeBuffer(pixel));
        }

        return programs;
    }

    private static string Shapes() => GraphicsResolveShapes.TakeReport();

    [Fact]
    public void ResolveShape_AnswersADrawThatDiffersInUserDataAsTheFullResolutionWould()
    {
        var cache = ShapeCache();
        var first = ShapeDraw(cache, 0, 0);
        Assert.Equal(ShaderPipelineCache.ResolvePath.DrawFull, ShaderPipelineCache.t_resolvePath);
        Assert.Contains("taken=0,kept=1,", Shapes());

        var compilations = _guest.Compiler.Compilations;
        var pixelOnly = ShapeDraw(cache, 0, 1);
        var vertexOnly = ShapeDraw(cache, 2, 0);
        var both = ShapeDraw(cache, 3, 3);
        Assert.Contains("taken=3,kept=0,", Shapes());
        var report = Report();
        Assert.Contains("verify_checked=3,", report);
        Assert.Contains("verify_raced=(changed=0,came_and_went=0,superseded=0)", report);
        Assert.Contains("user_data_only=3,", report);
        Assert.Equal(compilations, _guest.Compiler.Compilations);
        Assert.All(new[] { pixelOnly, vertexOnly, both }, programs =>
        {
            Assert.Equal(first.Vertex, programs.Vertex);
            Assert.Equal(first.Pixel, programs.Pixel);
            Assert.NotSame(first.VertexInput, programs.VertexInput);
        });

        // What the first draw was handed is still its own.
        Assert.Contains(first.VertexInput.Stage.Resources.Buffers, words => words[0] == ShapeBuffer(0));
        Assert.Contains(first.PixelInput.Stage.Resources.Buffers, words => words[0] == ShapeBuffer(0));
    }

    [Fact]
    public void ResolveShape_ReadsTheDescriptorWordsAgainAtEveryDraw()
    {
        var cache = ShapeCache();
        ShapeDraw(cache, 0, 0);
        _guest.WriteWords(ShapeDescriptor(1), PipelineTestGuest.BufferDescriptor(StreamBase + 0x900, 16, 4, Format32x4Float));
        PointPixelAt(ShapeDescriptor(1));
        var programs = Programs(cache, pixelActive: true);
        Assert.Contains("taken=1,", Shapes());
        Assert.Contains(programs.PixelInput.Stage.Resources.Buffers, words => words[0] == unchecked((uint)(StreamBase + 0x900)));
    }

    // A key that comes back is answered from the shape once more and kept in the memo, which then answers it, and misses once
    // a word changes.
    [Fact]
    public void ResolveShape_KeepsTheAnswerForAKeySeenBeforeInTheMemo()
    {
        var cache = ShapeCache();
        ShapeDraw(cache, 0, 0);
        ShapeDraw(cache, 1, 1);
        Assert.Contains("taken=1,", Shapes());
        var kept = ShapeDraw(cache, 1, 1);
        Assert.Equal(ShaderPipelineCache.ResolvePath.DrawShaped, ShaderPipelineCache.t_resolvePath);
        Assert.Contains("taken=1,", Shapes());
        Assert.Same(kept, ShapeDraw(cache, 1, 1));
        Assert.Equal(ShaderPipelineCache.ResolvePath.DrawHit, ShaderPipelineCache.t_resolvePath);
        Assert.Contains("taken=0,", Shapes());
        var report = Report();
        Assert.Contains("hits=1,", report);
        Assert.Contains("verify_checked=3,", report);

        _guest.WriteWords(ShapeDescriptor(1), PipelineTestGuest.BufferDescriptor(StreamBase + 0x900, 16, 4, Format32x4Float));
        var changed = Programs(cache, pixelActive: true);
        Assert.NotSame(kept, changed);
        Assert.Contains(changed.VertexInput.Stage.Resources.Buffers, words => words[0] == unchecked((uint)(StreamBase + 0x900)));
        Assert.Contains("words=1", Report());
    }

    // The first of a key's draws had no shape to take: the full resolution of the second is kept as both.
    [Fact]
    public void ResolveShape_IsKeptFromAResolutionTheMemoKeepsAsWell()
    {
        var saved = LiveSwitches.ResolveShapes.Value;
        try
        {
            var cache = ShapeCache();
            LiveSwitches.ResolveShapes.SetNow(0);
            ShapeDraw(cache, 0, 0);
            LiveSwitches.ResolveShapes.SetNow(1);
            var kept = ShapeDraw(cache, 0, 0);
            Assert.Contains("taken=0,kept=1,", Shapes());
            Assert.Same(kept, ShapeDraw(cache, 0, 0));
            ShapeDraw(cache, 1, 1);
            Assert.Contains("taken=1,kept=0,", Shapes());
        }
        finally
        {
            LiveSwitches.ResolveShapes.SetNow(saved);
        }
    }

    // Other registers are another shape: each input is in the half of the key before the user data
    // (GraphicsResolveMemoKeyTests holds every register to the key).
    [Fact]
    public void ResolveShape_TellsRegistersAndUserDataCountsApart()
    {
        var cache = ShapeCache();
        ShapeDraw(cache, 0, 0);
        Assert.Contains("kept=1,", Shapes());

        WriteContext(ContextRegisterOffset.CbShaderMask, 0x0000_000F);
        ShapeDraw(cache, 0, 1);
        Assert.Contains("taken=0,kept=1,", Shapes());

        // One register more: the number of words is in a program's lookup key.
        _banks.Shader.Pixel.UserScalars.Set(5, 1, UserScalarKind.Unknown);
        ShapeDraw(cache, 0, 2);
        Assert.Contains("taken=0,kept=1,", Shapes());

        ShapeDraw(cache, 0, 3, pixelActive: false);
        Assert.Contains("taken=0,kept=1,", Shapes());
        ShapeDraw(cache, 1, 3, pixelActive: false);
        ShapeDraw(cache, 1, 3);
        Assert.Contains("taken=2,kept=0,", Shapes());
        Assert.Contains("verify_checked=2,", Report());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ResolveShape_IsMadeAgainOnceAProgramIsRegisteredOrRewritten(bool vertex)
    {
        var cache = ShapeCache();
        ShapeDraw(cache, 0, 0);
        Shapes();
        uint[] words = vertex
            ? [0xBF800000, 0xF4080004, 0xFA000000, 0xE0000000, 0x80000000, 0xBF810000]
            : [0xBF800000, 0xF4080000, 0xFA000000, 0xE0000000, 0x80000000, 0xBF810000];
        _guest.RegisterProgram(vertex ? LoadingVertexAddress : LoadingPixelAddress, vertex ? LoadingVertexHeader : LoadingPixelHeader, words,
            PixelUserDataBlock);
        ShapeDraw(cache, 1, 1);
        var report = Shapes();
        Assert.Contains("taken=0,kept=1,", report);
        Assert.Contains("header=1,", report);
        ShapeDraw(cache, 2, 2);
        Assert.Contains("taken=1,", Shapes());
    }

    [Fact]
    public void ResolveShape_IsMadeAgainOnceADeviceDataLoadIsLearned()
    {
        var cache = ShapeCache();
        ShapeDraw(cache, 0, 0);
        Shapes();
        DeviceDataLoads.Learn(0x5EED_0001_0000_0000UL | (ulong)Environment.TickCount64, [3]);
        ShapeDraw(cache, 1, 1);
        var report = Shapes();
        Assert.Contains("taken=0,kept=1,", report);
        Assert.Contains("stale=1,", report);
        ShapeDraw(cache, 2, 2);
        Assert.Contains("taken=1,", Shapes());
    }

    // Words that specialize a program otherwise pick another permutation, which only the shared tier translates; once made,
    // draws of either are answered from the one shape.
    [Fact]
    public void ResolveShape_ResolvesInFullForAPermutationNotMadeYet()
    {
        var cache = ShapeCache();
        _guest.WriteWords(ShapeDescriptor(1), PipelineTestGuest.BufferDescriptor(StreamBase + 0x100, 32, 4, Format32x4Float));
        _guest.WriteWords(ShapeDescriptor(2), PipelineTestGuest.BufferDescriptor(StreamBase + 0x200, 32, 4, Format32x4Float));
        var narrow = ShapeDraw(cache, 0, 0);
        Shapes();
        var wide = ShapeDraw(cache, 0, 1);
        var report = Shapes();
        Assert.Contains("taken=0,kept=0,", report);
        Assert.Contains("permutation=1,", report);
        Assert.NotEqual(narrow.Pixel, wide.Pixel);
        Assert.Equal(wide.Pixel, ShapeDraw(cache, 0, 2).Pixel);
        Assert.Equal(narrow.Pixel, ShapeDraw(cache, 0, 3).Pixel);
        Assert.Contains("taken=2,", Shapes());
        Assert.Contains("verify_raced=(changed=0,came_and_went=0,superseded=0)", Report());
    }

    // A fused program run as a primitive shader reads its user data behind the pointer in s[0:1], which is a register.
    [Fact]
    public void ResolveShape_PutsTheGeometryPointerBeforeTheUserDataOfAFusedProgram()
    {
        _guest.Compiler.SupportsPrimitiveShaderMeshPipelines = true;
        var cache = ShapeCache();
        // The back half loads its V# through s[8:9], the first two words behind the pointer, and synchronizes the subgroup.
        _guest.RegisterFusedProgram(LoadingVertexAddress, LoadingVertexHeader, [0xBF800000, 0xBE802000], ContinuationAddress, ContinuationHeader,
            [0xF4080204, 0xFA000000, 0xE00C2000, 0x80020401, 0xBF8A0000, 0xBF810000], entryUserDataAddress: PixelUserDataBlock);
        _banks.Context.ShaderStages = 0x00C02030;
        _banks.Context.ShaderInterface.MaxOutputPerSubgroup = 0x40;
        _banks.Context.ShaderInterface.GeometryMaxVerticesOut = 3;
        _banks.Context.ShaderInterface.GeometryOutputPrimitiveType = 2;
        _banks.Shader.Vertex.GeometryAddress = LoadingVertexAddress;
        _banks.Shader.Vertex.GeometryUserDataAddress = PipelineTestGuest.MemoryBase + 0x9000;
        var first = ShapeDraw(cache, 0, 0);
        Assert.Contains("kept=1,", Shapes());
        var request = _guest.Compiler.Requests.Single(static request => request.PrimitiveShader is not null);
        Assert.Equal(0u, request.UserDataBase);

        var other = ShapeDraw(cache, 1, 1);
        Assert.Contains("taken=1,", Shapes());
        Assert.Contains("verify_checked=1,", Report());
        Assert.Equal(first.Vertex, other.Vertex);
        var words = other.VertexInput.Stage.Resources.UserData;
        Assert.Equal(unchecked((uint)(PipelineTestGuest.MemoryBase + 0x9000)), words[0]);
        Assert.Equal((uint)ShapeDescriptor(1), words[8]);

        // Another pointer is another set of registers.
        _banks.Shader.Vertex.GeometryUserDataAddress = PipelineTestGuest.MemoryBase + 0x9100;
        ShapeDraw(cache, 2, 2);
        Assert.Contains("taken=0,kept=1,", Shapes());
    }

    // An amplified primitive shader outputs only the params its pixel program reads, so its program is looked up by what the
    // pixel permutation of the draw reads. Its shape keeps one vertex program for each set of params.
    private void UseAmplifiedVertexStage()
    {
        _guest.Compiler.SupportsPrimitiveShaderMeshPipelines = true;
        _banks.Context.ShaderStages = 0x00002030;
        var shaderInterface = _banks.Context.ShaderInterface;
        shaderInterface.PrimitiveShaderSubgroupControl = 128;
        shaderInterface.GeometryOnChipControl = 1;
        shaderInterface.GeometryMaxVerticesOut = 128;
        shaderInterface.MaxOutputPerSubgroup = 128;
        shaderInterface.GeometryOutputPrimitiveType = 2;
        _banks.MarkWritten(1u << (int)RegisterStamp.ShaderInterface);
    }

    [Fact]
    public void ResolveShape_PicksTheAmplifiedProgramOfTheParamsThePixelPermutationReads()
    {
        var pixels = 0;
        _guest.Compiler.InputLocations = request => request.Stage == ShaderStage.Pixel ? 1u << pixels++ : null;
        var cache = ShapeCache();
        UseAmplifiedVertexStage();
        // V#s 1 and 2 have another stride, which specializes the pixel program otherwise.
        _guest.WriteWords(ShapeDescriptor(1), PipelineTestGuest.BufferDescriptor(StreamBase + 0x100, 32, 4, Format32x4Float));
        _guest.WriteWords(ShapeDescriptor(2), PipelineTestGuest.BufferDescriptor(StreamBase + 0x200, 32, 4, Format32x4Float));
        var narrow = ShapeDraw(cache, 0, 0);
        Assert.Contains(_guest.Compiler.Requests, static request =>
            request.PrimitiveShader is { AmplifiedVerticesOut: 128 } && request.MeshOutputLocationMask == 1u);
        Assert.Contains("taken=0,kept=1,", Shapes());
        Assert.Equal(narrow.Vertex, ShapeDraw(cache, 3, 3).Vertex);
        Assert.Contains("taken=1,kept=0,", Shapes());

        // The permutation is new, then the vertex program for the params it reads is.
        var wide = ShapeDraw(cache, 0, 1);
        Assert.Contains("permutation=1,", Shapes());
        Assert.NotEqual(narrow.Vertex, wide.Vertex);
        ShapeDraw(cache, 3, 1);
        var report = Shapes();
        Assert.Contains("taken=0,kept=1,", report);
        Assert.Contains("outputs=1", report);

        // From then on each draw takes the program of its own permutation, whichever was kept last.
        var compilations = _guest.Compiler.Compilations;
        Assert.Equal(wide.Vertex, ShapeDraw(cache, 0, 2).Vertex);
        Assert.Equal(narrow.Vertex, ShapeDraw(cache, 3, 0).Vertex);
        Assert.Equal(wide.Vertex, ShapeDraw(cache, 3, 2).Vertex);
        Assert.Contains("taken=3,kept=0,", Shapes());
        Assert.Equal(compilations, _guest.Compiler.Compilations);
        var verified = Report();
        Assert.Contains("verify_checked=4,", verified);
        Assert.Contains("verify_raced=(changed=0,came_and_went=0,superseded=0)", verified);
    }

    [Fact]
    public void ResolveShape_OfAnAmplifiedShaderWithoutAPixelStageOutputsNoParams()
    {
        var cache = ShapeCache();
        UseAmplifiedVertexStage();
        ShapeDraw(cache, 0, 0, pixelActive: false);
        Assert.Contains("taken=0,kept=1,", Shapes());
        ShapeDraw(cache, 1, 0, pixelActive: false);
        Assert.Contains("taken=1,kept=0,", Shapes());
        Assert.Contains("verify_checked=1,", Report());
        Assert.Equal(0u, _guest.Compiler.Requests.Single(static request => request.PrimitiveShader is not null).MeshOutputLocationMask);
    }

    [Fact]
    public void ResolveShape_OffResolvesEveryFirstMissInFull() => WithLeanTakes(1, () =>
    {
        var saved = LiveSwitches.ResolveShapes.Value;
        try
        {
            var cache = ShapeCache(ResolveMemoMode.On);
            LiveSwitches.ResolveShapes.SetNow(0);
            var first = ShapeDraw(cache, 0, 0);
            var second = ShapeDraw(cache, 1, 1);
            Assert.Contains("taken=0,kept=0,", Shapes());

            LiveSwitches.ResolveShapes.SetNow(1);
            ShapeDraw(cache, 2, 2);
            var shaped = ShapeDraw(cache, 3, 3);
            Assert.Contains("taken=1,kept=1,", Shapes());
            Assert.Equal(first.Vertex, shaped.Vertex);
            Assert.Equal(second.Pixel, shaped.Pixel);
            Assert.Contains("verify_checked=0,", Report());

            // The switch verifies on its own as well.
            LiveSwitches.ResolveShapes.SetNow(2);
            _guest.WriteWords(ShapeDescriptor(0), PipelineTestGuest.BufferDescriptor(StreamBase, 16, 5, Format32x4Float));
            PointPixelAt(ShapeDescriptor(0));
            PointVertexAt(ShapeDescriptor(3));
            Programs(cache, pixelActive: true);
            Assert.Contains("taken=1,", Shapes());
            Assert.Contains("verify_checked=1,", Report());
        }
        finally
        {
            LiveSwitches.ResolveShapes.SetNow(saved);
        }
    });

    // With two resolvers a draw answered from its shape does not take the shared tier. A draw's user data is in its route
    // (ResolveShards.DrawRoute), so the draws of one shape go to both shards and each learns the shape once.
    [Fact]
    public void ResolveShape_StaysOffTheSharedTierWithTwoShards() => WithLeanTakes(1, () =>
    {
        const int draws = 8;
        var cache = ShapeCache(ResolveMemoMode.On);
        cache.ResolveShardCount = 2;
        ShaderPipelineCache.TakeShardReport();
        var learned = new HashSet<int>();
        for (var draw = 0; draw < draws; draw++)
        {
            ShapeDraw(cache, draw % 4, draw / 4);
            var first = learned.Add(ResolveShards.ShardOf(ResolveShards.DrawRoute(_banks, pixelActive: true), 2));
            Assert.Equal(first ? ShaderPipelineCache.ResolvePath.DrawFull : ShaderPipelineCache.ResolvePath.DrawShaped, ShaderPipelineCache.t_resolvePath);
            Assert.Contains(first ? "shared_takes=1 " : "shared_takes=0 ", ShaderPipelineCache.TakeShardReport());
        }

        Assert.Equal(2, learned.Count);
        Assert.Contains($"taken={draws - 2},kept=2,", Shapes());
    });

    [Fact]
    public void ResolveShapes_DropsAllWhenFullAndTellsEqualHashesApart()
    {
        var cache = ShapeCache();
        var programs = ShapeDraw(cache, 0, 0);
        var entry = ShaderProgramCache.LastEntry!;
        var source = _guest.Source(LoadingVertexAddress, ShaderStage.Vertex, [0, 0]);
        GraphicsResolveShapes.Shape Shape(params byte[] key) => new()
        {
            Key = key, Template = programs, VertexEntry = entry, VertexSource = source, GeometryPointer = false,
        };

        var shapes = new GraphicsResolveShapes();
        var held = Shape(1, 2);
        shapes.Store(7, held);
        Assert.Same(held, shapes.Find(7, [1, 2]));
        Assert.Null(shapes.Find(7, [1, 3]));
        Assert.Null(shapes.Find(8, [1, 2]));
        for (var hash = 8UL; shapes.Count < GraphicsResolveShapes.Capacity; hash++)
        {
            shapes.Store(hash, held);
        }

        shapes.Store(7, Shape(3, 4));
        Assert.Equal(GraphicsResolveShapes.Capacity, shapes.Count);
        shapes.Store(ulong.MaxValue, held);
        Assert.Equal(1, shapes.Count);
    }

    // The vertex programs of one set of registers stay beside each other, as long as what a draw checks of one stands for all.
    [Fact]
    public void ResolveShapes_KeepsTheVertexProgramsOfOneSetOfRegisters()
    {
        var cache = ShapeCache();
        var programs = ShapeDraw(cache, 0, 0);
        var entry = ShaderProgramCache.LastEntry!;
        var source = _guest.Source(LoadingVertexAddress, ShaderStage.Vertex, [0, 0]);
        GraphicsResolveShapes.Shape Variant(uint? mask, long epoch = 1) => new()
        {
            Key = [1, 2], Template = programs, VertexEntry = entry, VertexSource = source, GeometryPointer = false, ContentEpoch = epoch,
            OutputsFollowPixel = true, OutputMask = mask,
        };

        var shapes = new GraphicsResolveShapes();
        var variants = new uint?[] { null, 0, 1, 2 }.Select(mask => Variant(mask)).ToArray();
        foreach (var variant in variants)
        {
            shapes.Store(7, variant);
        }

        Assert.All(variants, variant => Assert.Same(variant, shapes.Find(7, [1, 2])!.With([], variant.OutputMask)));
        Assert.Null(shapes.Find(7, [1, 2])!.With([], 3));

        // The same params again replace their variant alone.
        var again = Variant(1);
        shapes.Store(7, again);
        Assert.Same(again, shapes.Find(7, [1, 2])!.With([], 1));
        Assert.Same(variants[3], shapes.Find(7, [1, 2])!.With([], 2));
        Assert.Null(shapes.Find(7, [1, 2])!.With([9], 2));

        // Past the most kept, the one kept longest ago goes.
        for (var mask = 100u; mask < 100 + GraphicsResolveShapes.MaxVariants - 1; mask++)
        {
            shapes.Store(7, Variant(mask));
        }

        Assert.Same(again, shapes.Find(7, [1, 2])!.With([], 1));
        Assert.Null(shapes.Find(7, [1, 2])!.With([], 2));

        // A program replaced since: none of the older ones stands.
        var later = Variant(5, epoch: 2);
        shapes.Store(7, later);
        Assert.Same(later, shapes.Find(7, [1, 2]));
        Assert.Null(later.Next);
    }
}
