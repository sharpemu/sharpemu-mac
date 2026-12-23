// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// What the translator proves for the host's colour-load elision: the clip position of a
/// vertex program that makes it from the vertex index alone, how one that fetches it makes it,
/// and a pixel program whose valid mask is the entry EXEC and so cannot discard.
/// </summary>
public sealed class Gen5MslLoadElisionTests
{
    private const uint Pos0 = 12;
    private const uint Exec = 126;

    // ---- constant positions ----

    [Fact]
    public void PrimitiveShaderQuadPositionsComeFromTheVertexIndex()
    {
        // Demon's Souls' present vertex program: EXEC is all-ones shifted by a count read
        // from s3, and x = 2 * (id & 1) - 1, y = 1 - 2 * (id >> 1).
        var shader = CompileVertex(PresentQuad());

        var positions = Assert.IsType<float[]>(shader.ConstantPositions);
        Assert.Equal(Gen5MslShader.ConstantPositionVertexCount * 4, positions.Length);
        Assert.Equal([-1f, 1f, 1f, 1f], positions[0..4]);
        Assert.Equal([1f, 1f, 1f, 1f], positions[4..8]);
        Assert.Equal([-1f, -1f, 1f, 1f], positions[8..12]);
        Assert.Equal([1f, -1f, 1f, 1f], positions[12..16]);
    }

    [Fact]
    public void HostClipSpaceTransformAppliesToConstantPositions()
    {
        var shader = CompileVertex(
            PresentQuad(),
            new ShaderClipSpaceTransform(false, 0, 0, 0, 0, 0, 0) { PositionYDown = true, DepthNegativeOneToOne = true });

        var positions = Assert.IsType<float[]>(shader.ConstantPositions);
        Assert.Equal([-1f, -1f, 1f, 1f], positions[0..4]);
    }

    [Theory]
    [InlineData(ShaderDepthPlanes.Far)]
    [InlineData(ShaderDepthPlanes.Far | ShaderDepthPlanes.NearAtZero)]
    [InlineData(ShaderDepthPlanes.NearAtNegativeW)]
    public void DepthPlanesThatKeepEveryCornerLeaveThePositionsKnown(ShaderDepthPlanes planes)
    {
        // Demon's Souls clips the far plane (w - z) on its full-screen passes; z = w = 1 keeps
        // every corner on the plane, so nothing is clipped.
        var shader = CompileVertex(PresentQuad(), new ShaderClipSpaceTransform(false, 0, 0, 0, 0, 0, 0) { DepthPlanes = planes });

        Assert.Contains("sharpemu_clip_distance", shader.Source, StringComparison.Ordinal);
        var positions = Assert.IsType<float[]>(shader.ConstantPositions);
        Assert.Equal([-1f, 1f, 1f, 1f], positions[0..4]);
        Assert.Equal([1f, -1f, 1f, 1f], positions[12..16]);
    }

    [Fact]
    public void AUserPlaneThatCutsACornerLeavesThePositionsUnknown()
    {
        // x >= 0.5: the left corners are outside.
        var shader = CompileVertex(
            PresentQuad(), new ShaderClipSpaceTransform(false, 0, 0, 0, 0, 0, 0) { UserClipPlanes = [1f, 0f, 0f, -0.5f] });

        Assert.Null(shader.ConstantPositions);
    }

    [Fact]
    public void AUserPlaneThatKeepsEveryCornerLeavesThePositionsKnown()
    {
        // x >= -2 keeps the whole quad.
        var shader = CompileVertex(
            PresentQuad(), new ShaderClipSpaceTransform(false, 0, 0, 0, 0, 0, 0) { UserClipPlanes = [1f, 0f, 0f, 2f] });

        Assert.NotNull(shader.ConstantPositions);
    }

    [Fact]
    public void PositionReadFromMemoryIsNotConstant()
    {
        // The same program with x taken from a scalar load of user data.
        var instructions = PresentQuad().Instructions.ToList();
        var export = instructions.FindIndex(static instruction => instruction.Control is Gen5ExportControl { Target: Pos0 });
        instructions.Insert(export, Instruction(
            instructions[export].Pc, "VMovB32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Scalar(20)], [Gen5Operand.Vector(3)]));
        var shader = CompileVertex(Renumber(instructions));

        Assert.Null(shader.ConstantPositions);
    }

    [Fact]
    public void BranchingVertexProgramIsNotEvaluated()
    {
        var instructions = PresentQuad().Instructions.ToList();
        instructions.Insert(0, new Gen5ShaderInstruction(
            0, Gen5ShaderEncoding.Sopp, "SCbranchScc0", [0xBF850000u], [], [], null));
        var shader = CompileVertex(Renumber(instructions));

        Assert.Null(shader.ConstantPositions);
    }

    [Fact]
    public void PixelProgramHasNoConstantPositions()
    {
        var shader = CompilePixel(RestoredEntryExecPixel(kill: false));

        Assert.Null(shader.ConstantPositions);
    }

    // ---- fetched positions ----

    [Fact]
    public void AScaledAttributePositionIsDescribed()
    {
        // Unreal's full-screen vertex program: x = 2a.x - 1, y = 1 - 2a.y, z and w plain numbers.
        var shader = CompileFetching(FetchedQuad(scaledByConstants: false));

        Assert.Null(shader.ConstantPositions);
        var position = Assert.IsType<Gen5MslVertexPosition>(shader.FetchedPosition);
        Assert.True(position.IsWellFormed());
        // The texture coordinate made from the other attribute is no part of it.
        Assert.DoesNotContain(position.Nodes, static node =>
            node is { Operation: Gen5MslVertexPosition.Operation.Attribute, A: 1 });

        var inputs = new Inputs([[0f, 0f], [1f, 0.25f]], []);
        Span<float> positions = stackalloc float[8];
        Assert.True(position.TryEvaluate(ref inputs, 2, positions));
        Assert.Equal([-1f, 1f, 0f, 1f, 1f, 0.5f, 0f, 1f], positions.ToArray());
    }

    [Fact]
    public void APositionScaledByAConstantBufferIsDescribed()
    {
        // Unreal's DrawRectangle: (a * scale + bias) * inverse target size, then to clip space, y
        // negated by flipping its sign bit.
        var shader = CompileFetching(FetchedQuad(scaledByConstants: true));

        var position = Assert.IsType<Gen5MslVertexPosition>(shader.FetchedPosition);
        var inputs = new Inputs([[0f, 0f], [1f, 1f]], new()
        {
            [(0, 0)] = 1280f, [(0, 4)] = 720f, [(0, 8)] = 0f, [(0, 12)] = 0f,
            [(0, 32)] = 1f / 1280f, [(0, 36)] = 1f / 720f,
        });
        Span<float> positions = stackalloc float[8];
        Assert.True(position.TryEvaluate(ref inputs, 2, positions));
        Assert.Equal([-1f, 1f, 0f, 1f, 1f, -1f, 0f, 1f], positions.ToArray());
        // Each constant is read once for the draw, not for every vertex.
        Assert.Equal(6, inputs.WordReads);

        // A constant that cannot be read leaves the positions unknown.
        inputs = new Inputs([[0f, 0f], [1f, 1f]], new() { [(0, 0)] = 1280f });
        Assert.False(position.TryEvaluate(ref inputs, 2, positions));
    }

    // A move or a multiply-add of -y, in either encoding that carries the sign.
    public static TheoryData<string, Gen5InstructionControl> SignFlips => new()
    {
        { "VMovB32", new Gen5SdwaControl(6, 0, 6, 6, false, false, 0, 1, 0, false, null) },
        { "VMovB32", new Gen5Vop3Control(0, 1, 0, false, 0, null) },
        { "VMadF32", new Gen5Vop3Control(0, 1, 0, false, 0, null) },
        { "VMulF32", new Gen5SdwaControl(6, 0, 6, 6, false, false, 0, 1, 0, false, null) },
    };

    [Theory]
    [MemberData(nameof(SignFlips))]
    public void AMinusSignOnASourceIsPartOfTheDescription(string opcode, Gen5InstructionControl control)
    {
        // Unreal's DrawRectangle turns its y over with V_MOV_B32 v1, -v1.
        var encoding = control is Gen5Vop3Control ? Gen5ShaderEncoding.Vop3 : opcode == "VMovB32" ? Gen5ShaderEncoding.Vop1 : Gen5ShaderEncoding.Vop2;
        Gen5Operand[] sources = opcode switch
        {
            "VMovB32" => [Gen5Operand.Vector(7)],
            "VMulF32" => [Gen5Operand.Vector(7), Literal(Bits(1f))],
            _ => [Gen5Operand.Vector(7), Literal(Bits(1f)), Literal(Bits(0f))],
        };
        var shader = CompileFetching(WithBeforeExport(
            FetchedQuad(scaledByConstants: false), Instruction(0, opcode, encoding, sources, [Gen5Operand.Vector(7)], control)));

        var position = Assert.IsType<Gen5MslVertexPosition>(shader.FetchedPosition);
        var inputs = new Inputs([[0f, 0f], [1f, 0.25f]], []);
        Span<float> positions = stackalloc float[8];
        Assert.True(position.TryEvaluate(ref inputs, 2, positions));
        Assert.Equal([-1f, -1f, 0f, 1f, 1f, -0.5f, 0f, 1f], positions.ToArray());
    }

    [Theory]
    [InlineData(5u, 6u, 0u, 0u, false)]
    [InlineData(6u, 5u, 0u, 0u, false)]
    [InlineData(6u, 6u, 1u, 0u, false)]
    [InlineData(6u, 6u, 0u, 1u, false)]
    [InlineData(6u, 6u, 0u, 0u, true)]
    public void AModifierThatIsNotModelledLeavesThePositionUnknown(uint destination, uint source, uint absolute, uint scale, bool clamp)
    {
        var shader = CompileFetching(WithBeforeExport(
            FetchedQuad(scaledByConstants: false),
            Instruction(0, "VMovB32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Vector(7)], [Gen5Operand.Vector(7)],
                new Gen5SdwaControl(destination, 0, source, 6, false, false, absolute, 1, scale, clamp, null))));

        Assert.Null(shader.FetchedPosition);
    }

    [Fact]
    public void AMinusSignOnAnIntegerOperationLeavesThePositionUnknown()
    {
        var shader = CompileFetching(WithBeforeExport(
            FetchedQuad(scaledByConstants: false),
            Instruction(0, "VAndB32", Gen5ShaderEncoding.Vop3, [Literal(uint.MaxValue), Literal(1)], [Gen5Operand.Vector(7)],
                new Gen5Vop3Control(0, 1, 0, false, 0, null))));

        Assert.Null(shader.FetchedPosition);
    }

    [Fact]
    public void HostClipSpaceTransformAndPlanesApplyToAFetchedPosition()
    {
        var shader = CompileFetching(FetchedQuad(scaledByConstants: false), clip: new ShaderClipSpaceTransform(false, 0, 0, 0, 0, 0, 0)
        {
            PositionYDown = true,
            DepthNegativeOneToOne = true,
            UserClipPlanes = [1f, 0f, 0f, 2f],
        });

        var position = Assert.IsType<Gen5MslVertexPosition>(shader.FetchedPosition);
        Span<float> positions = stackalloc float[4];
        var inputs = new Inputs([[0f, 0f]], []);
        Assert.True(position.TryEvaluate(ref inputs, 1, positions));
        Assert.Equal([-1f, -1f, 0.5f, 1f], positions.ToArray());

        // x = -3 is on the clipped side of x + 2w >= 0.
        inputs = new Inputs([[-1f, 0f]], []);
        Assert.False(position.TryEvaluate(ref inputs, 1, positions));
    }

    [Fact]
    public void APositionMadeAnyOtherWayIsNotDescribed()
    {
        // An attribute fetched once per instance, or as an integer.
        var program = FetchedQuad(scaledByConstants: false);
        Assert.Null(CompileFetching(program, static input => input with { PerInstance = true }).FetchedPosition);
        Assert.Null(CompileFetching(program, static input => input with { NumberFormat = 4 }).FetchedPosition);

        // A term of the vertex index, and an operation that is not described.
        Assert.Null(CompileFetching(WithBeforeExport(program,
            Instruction(0, "VCvtF32U32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Vector(5)], [Gen5Operand.Vector(9)]),
            Instruction(0, "VAddF32", Gen5ShaderEncoding.Vop2, [Gen5Operand.Vector(9), Gen5Operand.Vector(6)], [Gen5Operand.Vector(6)])))
            .FetchedPosition);
        Assert.Null(CompileFetching(WithBeforeExport(program,
            Instruction(0, "VRcpF32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Vector(6)], [Gen5Operand.Vector(6)])))
            .FetchedPosition);

        // Registers swapped by an index of M0: any of them may hold the position now.
        Assert.Null(CompileFetching(WithBeforeExport(program,
            Instruction(0, "VSwaprelB32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Vector(11)], [Gen5Operand.Vector(12)])))
            .FetchedPosition);

        // More arithmetic than a full-screen program has.
        var many = Enumerable.Range(0, Gen5MslVertexPosition.MaxNodes).Select(static _ =>
            Instruction(0, "VAddF32", Gen5ShaderEncoding.Vop2, [Gen5Operand.Vector(6), Gen5Operand.Vector(6)], [Gen5Operand.Vector(6)]));
        Assert.Null(CompileFetching(WithBeforeExport(program, [.. many])).FetchedPosition);

        // A position from the vertex index alone keeps its own description.
        Assert.Null(CompileVertex(PresentQuad()).FetchedPosition);
    }

    // ---- valid mask ----

    [Fact]
    public void AProgramThatNeverTouchesExecCannotDiscard()
    {
        var program = RestoredEntryExecPixel(kill: false);
        var plain = program.Instructions.Where(static instruction => !instruction.Opcode.Contains("B64", StringComparison.Ordinal)).ToList();
        var shader = CompilePixel(Renumber(plain));

        Assert.True(shader.CannotDiscard);
        Assert.Contains("pixel_valid_mask_active = true;", shader.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void WholeQuadModeWithoutTheSavedMaskKeepsTheDiscard()
    {
        // EXEC widened and never put back: not the entry mask.
        var program = RestoredEntryExecPixel(kill: false);
        var widened = program.Instructions.Where(static instruction => instruction.Opcode != "SMovB64").ToList();
        var shader = CompilePixel(Renumber(widened));

        Assert.False(shader.CannotDiscard);
    }

    [Fact]
    public void RestoredEntryExecValidMaskCannotDiscard()
    {
        var shader = CompilePixel(RestoredEntryExecPixel(kill: false));

        Assert.True(shader.CannotDiscard);
        Assert.Contains("pixel_valid_mask_active = true;", shader.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("pixel_valid_mask_active = exec;", shader.Source, StringComparison.Ordinal);
        Assert.Equal(1u, shader.ColorOutputMask);
    }

    [Fact]
    public void KillThroughTheSavedMaskKeepsTheDiscard()
    {
        // S_ANDN2_B64 on the saved copy is a real kill: the restored EXEC is no longer the
        // entry mask.
        var shader = CompilePixel(RestoredEntryExecPixel(kill: true));

        Assert.False(shader.CannotDiscard);
        Assert.Contains("pixel_valid_mask_active = exec;", shader.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ValidMaskWithoutRestoreKeepsTheDiscard()
    {
        // V_CMPX narrows EXEC after the restore: the export publishes the narrowed mask.
        var instructions = RestoredEntryExecPixel(kill: false).Instructions.ToList();
        var export = instructions.FindIndex(static instruction => instruction.Control is Gen5ExportControl);
        instructions.Insert(export, Instruction(
            instructions[export].Pc, "VCmpxGtF32", Gen5ShaderEncoding.Vopc,
            [Gen5Operand.Vector(0), Gen5Operand.Vector(1)], []));
        var shader = CompilePixel(Renumber(instructions));

        Assert.False(shader.CannotDiscard);
        Assert.Contains("pixel_valid_mask_active = exec;", shader.Source, StringComparison.Ordinal);
    }

    // ---- programs ----

    internal static Gen5ShaderProgram PresentQuad()
    {
        var instructions = new List<Gen5ShaderInstruction>();
        void Add(string opcode, Gen5ShaderEncoding encoding, Gen5Operand[] sources, Gen5Operand[] destinations,
            Gen5InstructionControl? control = null) =>
            instructions.Add(Instruction((uint)instructions.Count * 4, opcode, encoding, sources, destinations, control));

        var vop3 = new Gen5Vop3Control(0, 0, 0, false, 0, null);
        Add("SBfeU32", Gen5ShaderEncoding.Sop2, [Gen5Operand.Scalar(3), Literal(0x00080008)], [Gen5Operand.Scalar(107)]);
        Add("SLshlB32", Gen5ShaderEncoding.Sop2, [Gen5Operand.Scalar(107), Inline(12)], [Gen5Operand.Scalar(106)]);
        Add("SAndB32", Gen5ShaderEncoding.Sop2, [Gen5Operand.Scalar(3), Literal(0xFF)], [Gen5Operand.Scalar(0)]);
        Add("SOrB32", Gen5ShaderEncoding.Sop2, [Gen5Operand.Scalar(0), Gen5Operand.Scalar(106)], [Gen5Operand.Scalar(124)]);
        Add("SSubI32", Gen5ShaderEncoding.Sop2, [Inline(64), Gen5Operand.Scalar(107)], [Gen5Operand.Scalar(106)]);
        Add("SLshrB64", Gen5ShaderEncoding.Sop2, [NegativeInline(1), Gen5Operand.Scalar(106)],
            [Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(Exec + 1)]);
        Add("SSubI32", Gen5ShaderEncoding.Sop2, [Inline(64), Gen5Operand.Scalar(0)], [Gen5Operand.Scalar(106)]);
        Add("SLshrB64", Gen5ShaderEncoding.Sop2, [NegativeInline(1), Gen5Operand.Scalar(106)],
            [Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(Exec + 1)]);
        Add("VLshrrevB32", Gen5ShaderEncoding.Vop2, [Inline(1), Gen5Operand.Vector(5)], [Gen5Operand.Vector(4)]);
        Add("VAndB32", Gen5ShaderEncoding.Vop2, [Inline(1), Gen5Operand.Vector(5)], [Gen5Operand.Vector(2)]);
        Add("VMovB32", Gen5ShaderEncoding.Vop1, [new Gen5Operand(Gen5OperandKind.EncodedConstant, 242)], [Gen5Operand.Vector(0)]);
        Add("VMovB32", Gen5ShaderEncoding.Vop1, [Inline(0)], [Gen5Operand.Vector(1)]);
        Add("VMulLoU32", Gen5ShaderEncoding.Vop3, [NegativeInline(2), Gen5Operand.Vector(4), Gen5Operand.Scalar(0)],
            [Gen5Operand.Vector(5)], vop3);
        Add("VLshlAddU32", Gen5ShaderEncoding.Vop3, [Gen5Operand.Vector(2), Inline(1), NegativeInline(1)],
            [Gen5Operand.Vector(3)], vop3);
        Add("VCvtF32I32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Vector(2)], [Gen5Operand.Vector(2)]);
        Add("VCvtF32I32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Vector(4)], [Gen5Operand.Vector(4)]);
        Add("VAddI32", Gen5ShaderEncoding.Vop2, [Inline(1), Gen5Operand.Vector(5)], [Gen5Operand.Vector(5)]);
        Add("VCvtF32I32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Vector(3)], [Gen5Operand.Vector(3)]);
        Add("VCvtF32I32", Gen5ShaderEncoding.Vop1, [Gen5Operand.Vector(5)], [Gen5Operand.Vector(5)]);
        Add("Exp", Gen5ShaderEncoding.Exp,
            [Gen5Operand.Vector(3), Gen5Operand.Vector(5), Gen5Operand.Vector(0), Gen5Operand.Vector(0)], [],
            new Gen5ExportControl(Pos0, 0xF, false, true, false));
        Add("Exp", Gen5ShaderEncoding.Exp,
            [Gen5Operand.Vector(2), Gen5Operand.Vector(4), Gen5Operand.Vector(1), Gen5Operand.Vector(1)], [],
            new Gen5ExportControl(32, 0xF, false, false, false));
        Add("SEndpgm", Gen5ShaderEncoding.Sopp, [], []);
        return new Gen5ShaderProgram(0, instructions);
    }

    private const uint PositionFetchPc = 4;

    /// <summary>A program that fetches a position (location 0) and a texture coordinate (location 1),
    /// takes the position from [0, 1] to clip space and exports both. With
    /// <paramref name="scaledByConstants"/> a constant buffer at s8 scales it first.</summary>
    private static Gen5ShaderProgram FetchedQuad(bool scaledByConstants)
    {
        var instructions = new List<Gen5ShaderInstruction>();
        void Add(string opcode, Gen5ShaderEncoding encoding, Gen5Operand[] sources, Gen5Operand[] destinations,
            Gen5InstructionControl? control = null) =>
            instructions.Add(Instruction((uint)instructions.Count * 4, opcode, encoding, sources, destinations, control));

        static Gen5BufferMemoryControl Fetch(uint count, uint destination) =>
            new(count, 5, destination, 0, 0, IndexEnabled: true, OffsetEnabled: false, Glc: false, Slc: false);

        void Load(uint offset, uint destination)
        {
            var destinations = Enumerable.Range(0, 4).Select(index => Gen5Operand.Scalar(destination + (uint)index)).ToArray();
            Add("SBufferLoadDwordx4", Gen5ShaderEncoding.Smem, [Gen5Operand.Scalar(8)], destinations,
                new Gen5ScalarMemoryControl(4, (int)offset, null));
        }

        Add("SNop", Gen5ShaderEncoding.Sopp, [], []);
        Add("BufferLoadFormatXy", Gen5ShaderEncoding.Mubuf, [], [], Fetch(2, 0));
        Add("BufferLoadFormatXy", Gen5ShaderEncoding.Mubuf, [], [], Fetch(2, 2));
        var mad = new Gen5Vop3Control(0, 0, 0, false, 0, null);
        if (scaledByConstants)
        {
            Load(0, 12);
            Load(32, 16);
            Add("VMadF32", Gen5ShaderEncoding.Vop3, [Gen5Operand.Vector(0), Gen5Operand.Scalar(12), Gen5Operand.Scalar(14)], [Gen5Operand.Vector(0)], mad);
            Add("VMadF32", Gen5ShaderEncoding.Vop3, [Gen5Operand.Vector(1), Gen5Operand.Scalar(13), Gen5Operand.Scalar(15)], [Gen5Operand.Vector(1)], mad);
            Add("VMulF32", Gen5ShaderEncoding.Vop2, [Gen5Operand.Scalar(16), Gen5Operand.Vector(0)], [Gen5Operand.Vector(0)]);
            Add("VMulF32", Gen5ShaderEncoding.Vop2, [Gen5Operand.Scalar(17), Gen5Operand.Vector(1)], [Gen5Operand.Vector(1)]);
            Add("VMadF32", Gen5ShaderEncoding.Vop3, [Gen5Operand.Vector(1), Literal(Bits(2f)), Literal(Bits(-1f))], [Gen5Operand.Vector(7)], mad);
            Add("VXorB32", Gen5ShaderEncoding.Vop2, [Literal(0x80000000), Gen5Operand.Vector(7)], [Gen5Operand.Vector(7)]);
        }
        else
        {
            Add("VFmaF32", Gen5ShaderEncoding.Vop3, [Gen5Operand.Vector(1), Literal(Bits(-2f)), Literal(Bits(1f))], [Gen5Operand.Vector(7)], mad);
        }

        Add("VMadF32", Gen5ShaderEncoding.Vop3, [Gen5Operand.Vector(0), Literal(Bits(2f)), Literal(Bits(-1f))], [Gen5Operand.Vector(6)], mad);
        Add("VMovB32", Gen5ShaderEncoding.Vop1, [Inline(0)], [Gen5Operand.Vector(8)]);
        Add("VMovB32", Gen5ShaderEncoding.Vop1, [Literal(Bits(1f))], [Gen5Operand.Vector(10)]);
        Add("VMulF32", Gen5ShaderEncoding.Vop2, [Literal(Bits(0.5f)), Gen5Operand.Vector(2)], [Gen5Operand.Vector(2)]);
        Add("Exp", Gen5ShaderEncoding.Exp,
            [Gen5Operand.Vector(6), Gen5Operand.Vector(7), Gen5Operand.Vector(8), Gen5Operand.Vector(10)], [],
            new Gen5ExportControl(Pos0, 0xF, false, true, false));
        Add("Exp", Gen5ShaderEncoding.Exp,
            [Gen5Operand.Vector(2), Gen5Operand.Vector(3), Gen5Operand.Vector(8), Gen5Operand.Vector(8)], [],
            new Gen5ExportControl(32, 0xF, false, false, false));
        Add("SEndpgm", Gen5ShaderEncoding.Sopp, [], []);
        return new Gen5ShaderProgram(0, instructions);
    }

    private static Gen5ShaderProgram WithBeforeExport(Gen5ShaderProgram program, params Gen5ShaderInstruction[] added)
    {
        var instructions = program.Instructions.ToList();
        instructions.InsertRange(instructions.FindIndex(static instruction => instruction.Control is Gen5ExportControl), added);
        return Renumber(instructions);
    }

    private static Gen5MslShader CompileFetching(
        Gen5ShaderProgram program, Func<ShaderVertexInput, ShaderVertexInput>? change = null, ShaderClipSpaceTransform clip = default)
    {
        var userData = new uint[16];
        userData[8] = 0x200000;
        userData[8 + 2] = 0x1000;
        userData[8 + 3] = DescriptorConstants.IdentityDestinationSelect;
        var plan = ShaderResourcePlan.Extract(
            program, ShaderStage.Vertex, 1, 0, 16, new HashSet<uint> { PositionFetchPc, PositionFetchPc + 4 });
        var snapshot = new ResourceSnapshot();
        var specialization = ResourceSpecialization.Default(plan.Info);
        Assert.True(ResourceMaterializer.Materialize(
            plan, new ResourceRuntimeInputs { UserData = userData }, ref snapshot, ref specialization, out var failure), $"{failure}");
        var resources = ResourceMaterializer.ApplyTo(plan, specialization);
        var layout = BindingLayout.Allocate(
            resources.Info, BindingLayout.CollectUserDataRegisters(program, 0, 16, 0), false, false, false);
        change ??= static input => input;
        var request = new ShaderCompileRequest(plan, resources, layout)
        {
            ClipSpace = clip,
            VertexInputs =
            [
                change(new ShaderVertexInput(PositionFetchPc, 0, 2, 7, false, [])),
                new ShaderVertexInput(PositionFetchPc + 4, 1, 2, 7, false, []),
            ],
        };
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        return shader;
    }

    private struct Inputs(float[][] vertices, Dictionary<(uint Buffer, uint Offset), float> words) : Gen5MslVertexPosition.IInputs
    {
        public int WordReads { get; private set; }

        public readonly bool TryReadAttribute(int vertex, uint location, uint component, out uint bits)
        {
            Assert.Equal(0u, location);
            bits = Bits(vertices[vertex][component]);
            return true;
        }

        public bool TryReadBufferWord(uint buffer, uint byteOffset, out uint bits)
        {
            WordReads++;
            var found = words.TryGetValue((buffer, byteOffset), out var value);
            bits = Bits(value);
            return found;
        }
    }

    /// <summary>Save EXEC, widen it for whole-quad mode, put the copy back and export MRT0
    /// with VM — the shape of the present pixel program. With <paramref name="kill"/> the
    /// saved copy loses the lanes VCC names before it is restored.</summary>
    private static Gen5ShaderProgram RestoredEntryExecPixel(bool kill)
    {
        var instructions = new List<Gen5ShaderInstruction>();
        void Add(string opcode, Gen5ShaderEncoding encoding, Gen5Operand[] sources, Gen5Operand[] destinations,
            Gen5InstructionControl? control = null) =>
            instructions.Add(Instruction((uint)instructions.Count * 4, opcode, encoding, sources, destinations, control));

        Add("SMovB64", Gen5ShaderEncoding.Sop1, [Gen5Operand.Scalar(Exec)], [Gen5Operand.Scalar(34), Gen5Operand.Scalar(35)]);
        Add("SWqmB64", Gen5ShaderEncoding.Sop1, [Gen5Operand.Scalar(Exec)], [Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(Exec + 1)]);
        Add("VMovB32", Gen5ShaderEncoding.Vop1, [Literal(Bits(0.25f))], [Gen5Operand.Vector(0)]);
        Add("VMovB32", Gen5ShaderEncoding.Vop1, [Literal(Bits(0.5f))], [Gen5Operand.Vector(1)]);
        if (kill)
        {
            Add("VCmpGtF32", Gen5ShaderEncoding.Vopc, [Gen5Operand.Vector(0), Gen5Operand.Vector(1)],
                [Gen5Operand.Scalar(106), Gen5Operand.Scalar(107)]);
            Add("SAndn2B64", Gen5ShaderEncoding.Sop2, [Gen5Operand.Scalar(34), Gen5Operand.Scalar(106)],
                [Gen5Operand.Scalar(34), Gen5Operand.Scalar(35)]);
        }

        Add("SMovB64", Gen5ShaderEncoding.Sop1, [Gen5Operand.Scalar(34)], [Gen5Operand.Scalar(Exec), Gen5Operand.Scalar(Exec + 1)]);
        Add("Exp", Gen5ShaderEncoding.Exp,
            [Gen5Operand.Vector(0), Gen5Operand.Vector(1), Gen5Operand.Vector(0), Gen5Operand.Vector(1)], [],
            new Gen5ExportControl(0, 0xF, false, true, true));
        Add("SEndpgm", Gen5ShaderEncoding.Sopp, [], []);
        return new Gen5ShaderProgram(0, instructions);
    }

    private static Gen5MslShader CompileVertex(Gen5ShaderProgram program, ShaderClipSpaceTransform clip = default)
    {
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Vertex, clipSpace: clip);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        Assert.Equal(Gen5MslStage.Vertex, shader.Stage);
        return shader;
    }

    private static Gen5MslShader CompilePixel(Gen5ShaderProgram program)
    {
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Pixel);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        Assert.Equal(Gen5MslStage.Pixel, shader.Stage);
        return shader;
    }

    private static Gen5ShaderProgram Renumber(List<Gen5ShaderInstruction> instructions) =>
        new(0, instructions.Select(static (instruction, index) => instruction with { Pc = (uint)index * 4 }).ToList());

    private static Gen5ShaderInstruction Instruction(
        uint pc, string opcode, Gen5ShaderEncoding encoding, Gen5Operand[] sources, Gen5Operand[] destinations,
        Gen5InstructionControl? control = null) =>
        new(pc, encoding, opcode, [0u], sources, destinations, control);

    private static uint Bits(float value) => BitConverter.SingleToUInt32Bits(value);

    private static Gen5Operand Literal(uint value) => new(Gen5OperandKind.LiteralConstant, value);

    private static Gen5Operand Inline(uint value) => new(Gen5OperandKind.EncodedConstant, 128 + value);

    private static Gen5Operand NegativeInline(uint value) => new(Gen5OperandKind.EncodedConstant, 192 + value);
}
