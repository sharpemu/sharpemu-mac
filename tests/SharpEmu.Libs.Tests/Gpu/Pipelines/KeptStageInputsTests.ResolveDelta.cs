// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// A draw that differs from the draw job before it in its user data words alone, made from that job's programs
// (ShaderPipelineCache.TryResolveGraphicsDelta): each answer is compared with the draw's usual resolution.
public sealed partial class KeptStageInputsTests
{
    private ResolveDeltaBase DeltaBase(ShaderPipelineCache cache, GraphicsPrograms programs, long index = 0)
    {
        var last = new ResolveDeltaBase();
        last.Keep(index, programs, new GraphicsProgramInputs { PixelActive = true }, cache.ProgramState, delta: false);
        return last;
    }

    private GraphicsPrograms Delta(ShaderPipelineCache cache, ResolveDeltaBase last)
    {
        var programs = cache.TryResolveGraphicsDelta(_banks, last, out var refusal);
        Assert.Equal(ResolveDeltaRefusal.Count, refusal);
        Assert.NotNull(programs);
        Assert.Null(GraphicsProgramsComparer.Difference(programs, Programs(cache, pixelActive: true)));
        return programs;
    }

    private void AssertRefused(ShaderPipelineCache cache, ResolveDeltaBase last, ResolveDeltaRefusal expected)
    {
        Assert.Null(cache.TryResolveGraphicsDelta(_banks, last, out var refusal));
        Assert.Equal(expected, refusal);
    }

    [Fact]
    public void ResolveDelta_HandsOutTheBaseWhenTheWordsReachWhatItHolds()
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        var first = ShapeDraw(cache, 0, 0);
        var last = DeltaBase(cache, first);
        PointPixelAt(ShapeDescriptor(0));
        Assert.Same(first, Delta(cache, last));

        // The second such draw reads through the proof the first left, and allocates nothing.
        PointVertexAt(ShapeDescriptor(0));
        _ = cache.TryResolveGraphicsDelta(_banks, last, out _);
        var before = GC.GetAllocatedBytesForCurrentThread();
        var again = cache.TryResolveGraphicsDelta(_banks, last, out _);
        var allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Same(first, again);
        Assert.Equal(0, allocated);
    }

    // The V# each stage loads through its user data pointer: another constant buffer, and other words in the flattened table.
    [Fact]
    public void ResolveDelta_TakesTheBuffersOfItsOwnWords()
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        var first = ShapeDraw(cache, 0, 0);
        var last = DeltaBase(cache, first);
        PointPixelAt(ShapeDescriptor(1));
        var pixel = Delta(cache, last);
        Assert.Contains(pixel.PixelInput.Stage.Resources.Buffers, words => words[0] == ShapeBuffer(1));
        Assert.Same(first.VertexInput, pixel.VertexInput);
        Assert.Same(first.PixelInput.InterpolatorSettings, pixel.PixelInput.InterpolatorSettings);

        // A delta of the delta, in the other stage.
        last.Keep(1, pixel, last.Inputs, cache.ProgramState, delta: true);
        PointVertexAt(ShapeDescriptor(2));
        var vertex = Delta(cache, last);
        Assert.Contains(vertex.VertexInput.Stage.Resources.Buffers, words => words[0] == ShapeBuffer(2));
        Assert.Same(pixel.PixelInput, vertex.PixelInput);
        Assert.Contains(first.PixelInput.Stage.Resources.Buffers, words => words[0] == ShapeBuffer(0));
    }

    [Fact]
    public void ResolveDelta_ReadsTheDescriptorsOfUnchangedWordsAgain()
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        var last = DeltaBase(cache, ShapeDraw(cache, 0, 0));
        _guest.WriteWords(ShapeDescriptor(0), PipelineTestGuest.BufferDescriptor(StreamBase + 0x900, 16, 4, Format32x4Float));
        PointPixelAt(ShapeDescriptor(0));
        var moved = Delta(cache, last);
        Assert.Contains(moved.PixelInput.Stage.Resources.Buffers, words => words[0] == unchecked((uint)(StreamBase + 0x900)));
        Assert.Contains(moved.VertexInput.Stage.Resources.Buffers, words => words[0] == unchecked((uint)(StreamBase + 0x900)));
    }

    [Fact]
    public void ResolveDelta_DecodesTheVertexTablesItsWordsPointAt()
    {
        var cache = TableShapeCache(ResolveMemoMode.On);
        var first = TableDraw(cache, AttributeTable, BufferTable, 0);
        var last = DeltaBase(cache, first);
        // Tables elsewhere that hold the same.
        WriteStream(MovedAttributeTable, MovedBufferTable, 0);
        PointAtTables(MovedAttributeTable, MovedBufferTable);
        var same = Delta(cache, last);
        Assert.Same(first.VertexInput.Buffers, same.VertexInput.Buffers);

        WriteStream(MovedAttributeTable, MovedBufferTable, 1, records: 7);
        var moved = Delta(cache, last);
        AssertStream(moved, 1, records: 7);
        Assert.Equal(first.Vertex, moved.Vertex);
        AssertStream(first, 0);

        // Attributes the vertex program is not built for.
        WriteStream(MovedAttributeTable, MovedBufferTable, 1, stride: 32);
        AssertRefused(cache, last, ResolveDeltaRefusal.Layout);
    }

    [Theory]
    [InlineData(AttributeTable)]
    [InlineData(BufferTable)]
    public void ResolveDelta_LeavesTablesWithAPendingWriteToTheUsualResolution(ulong table)
    {
        var cache = TableShapeCache(ResolveMemoMode.On);
        var last = DeltaBase(cache, TableDraw(cache, AttributeTable, BufferTable, 0));
        _guest.Host.GpuOwned = (table, 4);
        AssertRefused(cache, last, ResolveDeltaRefusal.Tables);
    }

    [Fact]
    public void ResolveDelta_RefusesWhatAsksForAnotherProgram()
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        var last = DeltaBase(cache, ShapeDraw(cache, 0, 0));
        _guest.WriteWords(ShapeDescriptor(1), PipelineTestGuest.BufferDescriptor(StreamBase + 0x100, 32, 4, Format32x4Float));
        PointPixelAt(ShapeDescriptor(1));
        AssertRefused(cache, last, ResolveDeltaRefusal.Specialization);

        PointPixelAt(ShapeDescriptor(0));
        _banks.Shader.Pixel.UserScalars.Set(5, 1, UserScalarKind.Unknown);
        AssertRefused(cache, last, ResolveDeltaRefusal.WordCount);
    }

    [Fact]
    public void ResolveDelta_RefusesCodeWrittenSinceTheBase()
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        var last = DeltaBase(cache, ShapeDraw(cache, 0, 0));
        Assert.NotNull(cache.TryResolveGraphicsDelta(_banks, last, out _));
        // Rewritten where it is, with no registration.
        _guest.WriteWords(LoadingPixelAddress, 0xBF800000, 0xBF810000);
        AssertRefused(cache, last, ResolveDeltaRefusal.Identity);
    }

    [Fact]
    public void ResolveDelta_RefusesAStateThatMoved()
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        var last = DeltaBase(cache, ShapeDraw(cache, 0, 0));
        ShaderHeaderRegistry.NoteRegistration();
        AssertRefused(cache, last, ResolveDeltaRefusal.ProgramState);
    }

    // The words of a fused program stand behind the geometry pointer.
    [Fact]
    public void ResolveDelta_KeepsTheGeometryPointerBeforeTheUserDataOfAFusedProgram()
    {
        _guest.Compiler.SupportsPrimitiveShaderMeshPipelines = true;
        var cache = ShapeCache(ResolveMemoMode.On);
        _guest.RegisterFusedProgram(LoadingVertexAddress, LoadingVertexHeader, [0xBF800000, 0xBE802000], ContinuationAddress, ContinuationHeader,
            [0xF4080204, 0xFA000000, 0xE00C2000, 0x80020401, 0xBF8A0000, 0xBF810000], entryUserDataAddress: PixelUserDataBlock);
        _banks.Context.ShaderStages = 0x00C02030;
        _banks.Context.ShaderInterface.MaxOutputPerSubgroup = 0x40;
        _banks.Context.ShaderInterface.GeometryMaxVerticesOut = 3;
        _banks.Context.ShaderInterface.GeometryOutputPrimitiveType = 2;
        _banks.Shader.Vertex.GeometryAddress = LoadingVertexAddress;
        _banks.Shader.Vertex.GeometryUserDataAddress = PipelineTestGuest.MemoryBase + 0x9000;
        var last = DeltaBase(cache, ShapeDraw(cache, 0, 0));
        PointVertexAt(ShapeDescriptor(1));
        var words = Delta(cache, last).VertexInput.Stage.Resources.UserData;
        Assert.Equal(unchecked((uint)(PipelineTestGuest.MemoryBase + 0x9000)), words[0]);
        Assert.Equal((uint)ShapeDescriptor(1), words[8]);
    }

    private const uint Format8x4Unorm = 71;

    // MRT0 = T#0.xy, T#1.xy sampled at PARAM0.xy, the T#s and the S# in the user data (NullSlotPermutationTests).
    private static readonly uint[] TwoImageProgram =
    [
        0xBEFC0314, 0xC8080000, 0xC8090001, 0xC80C0100, 0xC80D0101, 0xF0800F08, 0x00800402, 0xF0800F08, 0x00820802, 0xBF8C3F70, 0xF800180F,
        0x09080504, 0xBF810000,
    ];

    private void BindImages(uint first, uint second, uint secondFormat = Format8x4Unorm)
    {
        var words = new uint[21];
        void Write(int at, uint baseAddress, uint format)
        {
            if (baseAddress == 0) return;
            words[at] = baseAddress;
            words[at + 1] = format << 20;
            words[at + 2] = (63u << 14) | 63u;
            words[at + 3] = (9u << 28) | Gen5ShaderTranslator.IdentityImageDstSelect;
        }

        Write(0, first, Format8x4Unorm);
        Write(8, second, secondFormat);
        _banks.Shader.Pixel.UserScalars.SetRange(0, words, UserScalarKind.Unknown);
        _banks.MarkWritten(1u << (int)RegisterStamp.PixelUserData);
    }

    private ShaderPipelineCache ImageCache()
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        _guest.Host.GraphicsImageDescriptorLimits = MetalStableImagePrewarmTests.MetalLimits;
        _guest.RegisterProgram(LoadingPixelAddress, LoadingPixelHeader, TwoImageProgram, PixelUserDataBlock);
        return cache;
    }

    [Fact]
    public void ResolveDelta_TakesTheTexturesOfItsOwnWords()
    {
        var cache = ImageCache();
        BindImages(0x20, 0x40);
        var last = DeltaBase(cache, Programs(cache, pixelActive: true));
        BindImages(0x20, 0x60);
        Assert.Contains(Delta(cache, last).PixelInput.Stage.Resources.Images, words => words[0] == 0x60);
        BindImages(0x20, 0x60, GuestImageFormat.Format32Uint);
        AssertRefused(cache, last, ResolveDeltaRefusal.Specialization);
        // A null slot asks for the program of a 2D float image, which this one is: another such image takes it too.
        BindImages(0x20, 0);
        last.Keep(1, Delta(cache, last), last.Inputs, cache.ProgramState, delta: true);
        BindImages(0x20, 0x40);
        Assert.Contains(Delta(cache, last).PixelInput.Stage.Resources.Images, words => words[0] == 0x40);
    }

    // The program of an integer image, handed to a draw with a null slot there, is not one for a float image.
    [Fact]
    public void ResolveDelta_RefusesAnImageInTheNullSlotItsProgramWasPickedFor()
    {
        var cache = ImageCache();
        BindImages(0x20, 0x40, GuestImageFormat.Format32Uint);
        var integer = Programs(cache, pixelActive: true);
        BindImages(0x20, 0);
        var empty = Programs(cache, pixelActive: true);
        Assert.Equal(integer.Pixel, empty.Pixel);
        var last = DeltaBase(cache, empty);
        BindImages(0x20, 0x40);
        AssertRefused(cache, last, ResolveDeltaRefusal.NullSlot);
    }

    [Fact]
    public void ResolveDelta_VerifyPassesARightAnswerAndStopsAtAWrongOne()
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        var first = ShapeDraw(cache, 0, 0);
        var last = DeltaBase(cache, first);
        ResolveDelta.TakeReport();
        PointPixelAt(ShapeDescriptor(1));
        GraphicsPrograms Usual() => Programs(cache, pixelActive: true);
        var delta = cache.TryResolveGraphicsDelta(_banks, last, out _)!;
        Assert.Same(delta, cache.VerifyGraphicsDelta(_banks, last, delta, Usual));
        Assert.Contains("verified=1,verify_raced=0,", ResolveDelta.TakeReport());

        // The words moved after the delta: the usual answer is the later one.
        _guest.WriteWords(ShapeDescriptor(1), PipelineTestGuest.BufferDescriptor(StreamBase + 0x900, 16, 4, Format32x4Float));
        var usual = cache.VerifyGraphicsDelta(_banks, last, delta, Usual);
        Assert.Contains(usual.PixelInput.Stage.Resources.Buffers, words => words[0] == unchecked((uint)(StreamBase + 0x900)));
        Assert.Contains("verified=1,verify_raced=1,", ResolveDelta.TakeReport());

        // The words came and went: the usual resolution made again agrees with the delta.
        delta = cache.TryResolveGraphicsDelta(_banks, last, out _)!;
        var asked = 0;
        Assert.Same(delta, cache.VerifyGraphicsDelta(_banks, last, delta, () => asked++ == 0 ? first : Usual()));
        Assert.Contains("verified=1,verify_raced=1,", ResolveDelta.TakeReport());

        // A base with another program than its registers pick.
        var wrong = DeltaBase(cache, new GraphicsPrograms(first.VertexInput, first.PixelInput)
        {
            Vertex = first.Vertex, Pixel = new ShaderProgram(first.Pixel.Id + 1000), PositionStream = first.PositionStream,
        });
        delta = cache.TryResolveGraphicsDelta(_banks, wrong, out _)!;
        var fatal = Assert.ThrowsAny<Exception>(() => cache.VerifyGraphicsDelta(_banks, wrong, delta, Usual));
        Assert.Contains("[GPU][RESOLVE_DELTA] verify mismatch", fatal.Message);
        Assert.Contains("verified=1,verify_raced=0,", ResolveDelta.TakeReport());
    }

    // The delta made again is refused. It is a race only when what refuses it is read from guest memory: the same checks let the
    // delta through a moment ago, so whatever follows from the registers and the base cannot refuse it now.
    [Fact]
    public void ResolveDelta_VerifyTakesARefusedSecondDeltaForARaceOnlyWhenGuestMemoryMoved()
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        var last = DeltaBase(cache, ShapeDraw(cache, 0, 0));
        ResolveDelta.TakeReport();
        PointPixelAt(ShapeDescriptor(1));
        var delta = cache.TryResolveGraphicsDelta(_banks, last, out _)!;
        GraphicsPrograms Usual() => Programs(cache, pixelActive: true);

        // The program cache state moved: the take refuses the job, and it is no race.
        var other = ShapeDraw(cache, 0, 2);
        PointPixelAt(ShapeDescriptor(1));
        GraphicsPrograms Replanned()
        {
            ShaderHeaderRegistry.NoteRegistration();
            return other;
        }

        Assert.Same(other, cache.VerifyGraphicsDelta(_banks, last, delta, Replanned));
        Assert.Contains("verified=1,verify_raced=0,verify_replanned=1,", ResolveDelta.TakeReport());

        // Another number of user data words: nothing in guest memory says so.
        last = DeltaBase(cache, Usual());
        delta = last.Programs!;
        _banks.Shader.Pixel.UserScalars.Set(5, 1, UserScalarKind.Unknown);
        AssertRefused(cache, last, ResolveDeltaRefusal.WordCount);
        var fatal = Assert.ThrowsAny<Exception>(() => cache.VerifyGraphicsDelta(_banks, last, delta, Usual));
        Assert.Contains("refused_WordCount", fatal.Message);
        Assert.Contains("verified=1,verify_raced=0,verify_replanned=0,", ResolveDelta.TakeReport());
    }

    [Fact]
    public void ResolveDelta_VerifyTakesCodeWrittenAfterTheDeltaForARace()
    {
        var cache = ShapeCache(ResolveMemoMode.On);
        var last = DeltaBase(cache, ShapeDraw(cache, 0, 0));
        ResolveDelta.TakeReport();
        PointPixelAt(ShapeDescriptor(1));
        var delta = cache.TryResolveGraphicsDelta(_banks, last, out _)!;
        _guest.WriteWords(LoadingPixelAddress, 0xBF800000, 0xBF810000);
        var usual = cache.VerifyGraphicsDelta(_banks, last, delta, () => Programs(cache, pixelActive: true));
        Assert.NotEqual(delta.Pixel, usual.Pixel);
        Assert.Contains("verified=1,verify_raced=1,verify_replanned=0,", ResolveDelta.TakeReport());
    }

    // The memo's rebuild asks the same question (ResourceMaterializer.FillsNullSlot): a program picked for a null slot alone is not
    // kept once an image is there whose own specialization is what the null slot asked for.
    [Fact]
    public void ResolveMemo_ARebuildThatFillsANullSlotIsResolvedInFull()
    {
        const ulong table = PipelineTestGuest.MemoryBase + 0xE800;
        var cache = ShapeCache(ResolveMemoMode.On);
        cache.ResolveMemoAdmitSeen = false;
        _guest.Host.GraphicsImageDescriptorLimits = MetalStableImagePrewarmTests.MetalLimits;
        // s_load_dwordx8 s[8:15], s[0:1], 0 before the sample; the S# in s[16:19] stays in the user data.
        _guest.RegisterProgram(LoadingPixelAddress, LoadingPixelHeader, [0xF40C0200, 0xFA000000, 0xBEFC0314, 0xC8080000, 0xC8090001, 0xC80C0100,
            0xC80D0101, 0xF0800F08, 0x00820402, 0xBF8C3F70, 0xF800180F, 0x07060504, 0xBF810000], PixelUserDataBlock);
        void Image(uint baseAddress, uint format) => _guest.WriteWords(table, baseAddress == 0
            ? new uint[8]
            : [baseAddress, format << 20, (63u << 14) | 63u, (9u << 28) | Gen5ShaderTranslator.IdentityImageDstSelect, 0, 0, 0, 0]);
        var words = new uint[21];
        words[0] = unchecked((uint)table);
        words[1] = (uint)(table >> 32);
        _banks.Shader.Pixel.UserScalars.SetRange(0, words, UserScalarKind.Unknown);
        _banks.MarkWritten(1u << (int)RegisterStamp.PixelUserData);
        ShaderProgram Draw() => Programs(cache, pixelActive: true).Pixel;

        Image(0x40, GuestImageFormat.Format32Uint);
        var integer = Draw();
        Image(0, 0);
        Assert.Equal(integer, Draw());
        Report();
        Image(0x60, Format8x4Unorm);
        var colour = Draw();
        Assert.NotEqual(integer, colour);
        Assert.Contains("specialization=0,null_slot=1,", Report());

        // With the program of a float image picked for the null slot, one that fills it is rebuilt.
        Image(0, 0);
        Assert.Equal(colour, Draw());
        Report();
        Image(0x80, Format8x4Unorm);
        Assert.Equal(colour, Draw());
        var report = Report();
        Assert.Contains("null_slot=0,", report);
        Assert.Contains("words_rebuilt=1,", report);
    }
}
