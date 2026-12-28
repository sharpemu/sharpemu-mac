// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests;

public sealed class Gen5ManualInterpolationTests
{
    // PERSP_CENTER only: I in v0, J in v1.
    private const uint PerspectiveCenter = 1u << 1;

    // Slot 0 reads param 3 and is custom-interpolated.
    private static readonly uint[] Controls = [3];
    private const uint Custom = 1;

    [Theory]
    [InlineData(false, Gen5InterpolantKind.HalfLow)]
    [InlineData(true, Gen5InterpolantKind.HalfHigh)]
    public void HalfPairInterpolatedByHand_BecomesOneHostInterpolant(bool high, Gen5InterpolantKind kind)
    {
        var plan = Analyze([.. HalfInterpolation(high, result: 20), Export(20)], out _);

        Assert.NotNull(plan);
        Assert.Equal(1u, plan!.Attributes);
        var rewrite = Assert.Single(plan.Rewrites);
        Assert.Equal(new Gen5InterpolationRewrite(0x20, 20, 3, 1, kind, 1f, 0f, false), rewrite);
        Assert.Equal([new Gen5Interpolant(3, kind, 1)], plan.Interpolants);
    }

    [Fact]
    public void ScaledByteInterpolation_KeepsTheScale()
    {
        // b_k = ubyte1(P_k); r = (P0 + I (P1 - P0) + J (P2 - P0)) / 255 with the scale
        // applied to the deltas and the origin first.
        const uint inverse255 = 0x3B808081;
        var plan = Analyze(
            Mov(0x00, 10, 2), Mov(0x04, 11, 0), Mov(0x08, 12, 1),
            Vop1(0x0C, "VCvtF32Ubyte1", 13, V(10)),
            Vop1(0x10, "VCvtF32Ubyte1", 14, V(11)),
            Vop1(0x14, "VCvtF32Ubyte1", 15, V(12)),
            Vop2(0x18, "VSubF32", 16, V(14), V(13)),
            Vop2(0x1C, "VSubF32", 17, V(15), V(13)),
            Vop2(0x20, "VMulF32", 13, V(13), Literal(inverse255)),
            Vop2(0x24, "VMulF32", 16, V(16), Literal(inverse255)),
            Vop2(0x28, "VMulF32", 17, V(17), Literal(inverse255)),
            Vop3(0x2C, "VFmaF32", 18, V(0), V(16), V(13)),
            Vop3(0x34, "VMadF32", 19, V(1), V(17), V(18)) with { Control = new Gen5Vop3Control(0, 0, 0, true, 0, null) },
            Export(19));

        Assert.NotNull(plan);
        var rewrite = Assert.Single(plan!.Rewrites);
        Assert.Equal(0x34u, rewrite.Pc);
        Assert.Equal(19u, rewrite.Register);
        Assert.Equal(Gen5InterpolantKind.Byte1, rewrite.Kind);
        Assert.Equal(BitConverter.UInt32BitsToSingle(inverse255), rewrite.Scale, 6);
        Assert.True(rewrite.Clamp);
    }

    [Fact]
    public void RawVertexValueReadElsewhere_KeepsPerVertexInputs()
    {
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20), Export(11)],
            out var reason);

        Assert.Null(plan);
        Assert.Contains("reads a vertex value", reason);
    }

    [Fact]
    public void UnfinishedInterpolation_KeepsPerVertexInputs()
    {
        // Only P0 + I (P1 - P0), then exported.
        var instructions = HalfInterpolation(false, result: 20).Take(5).Append(Export(14)).ToArray();

        Assert.Null(Analyze(instructions, out _));
    }

    [Fact]
    public void ProductOfVertexValues_KeepsPerVertexInputs()
    {
        var plan = Analyze(
            [Mov(0x00, 10, 2), Mov(0x04, 11, 0), Mov(0x08, 12, 1),
             Vop2(0x0C, "VMulF32", 13, V(11), V(12)), Export(13)],
            out var reason);

        Assert.Null(plan);
        Assert.StartsWith("product of vertex values at ", reason);
    }

    [Fact]
    public void InterpolationInsideNarrowedExec_IsKept()
    {
        var plan = Analyze(
            [SaveExec(0x00), .. HalfInterpolation(false, result: 20, pc: 0x10), RestoreExec(0x80), Export(20)],
            out _);

        Assert.NotNull(plan);
        Assert.Single(plan!.Rewrites);
    }

    [Fact]
    public void DeltaFromNarrowedExecReadAfterRestore_KeepsPerVertexInputs()
    {
        // d1 is computed for the lanes of a narrowed EXEC and combined after EXEC is full again.
        var instructions = HalfInterpolation(false, result: 20, pc: 0x10);
        var plan = Analyze(
            [SaveExec(0x00), .. instructions.Take(5), RestoreExec(0x80), .. instructions.Skip(5), Export(20)],
            out var reason);

        Assert.Null(plan);
        Assert.StartsWith("lane mixture of a vertex value at ", reason);
    }

    [Fact]
    public void BarycentricOverwrittenUnderNarrowedExec_IsReadByTheSameLanes()
    {
        // v0 (I) is overwritten for the lanes of a narrowed EXEC; those lanes may read it,
        // the others still hold I.
        HalfInterpolationThen(
            [Vop2(0x40, "VMulF32", 0, V(20), V(20)), Vop2(0x44, "VAddF32", 21, V(0), V(20)), Export(21)],
            expectPlan: true);
        var plan = Analyze(
            [SaveExec(0x00), .. HalfInterpolation(false, result: 20, pc: 0x10),
             Vop2(0x40, "VMulF32", 0, V(20), V(20)), RestoreExec(0x44), Vop2(0x48, "VMulF32", 21, V(0), V(0)), Export(21)], out var reason);

        // The input VGPRs then have to hold them.
        Assert.True(plan is not null, reason);
        Assert.Equal(PerspectiveCenter, plan!.Barycentrics);
    }

    [Theory]
    [InlineData(12u, 0u)]
    [InlineData(14u, PerspectiveCenter)]
    public void ExecRestoredInsideTheWholeQuadMask_ReadsWhatThatMaskWrote(uint restored, uint barycentrics)
    {
        // s[12:13] = EXEC; EXEC = WQM(EXEC); ...; discard; EXEC = WQM(s[12:13]); v0 overwritten;
        // EXEC = s[12:13] (inside the whole-quad mask) exports v0. A scalar load in between
        // leaves s[12:13] alone.
        var plan = Analyze(
            [Sop1(0x00, "SMovB64", 12, 126), Sop1(0x04, "SWqmB64", 126, 126),
             .. HalfInterpolation(false, result: 20, pc: 0x10),
             new(0x40, Gen5ShaderEncoding.Sop2, "SAndn2B64", [0], [Gen5Operand.Scalar(12), Gen5Operand.Scalar(106)],
                 [Gen5Operand.Scalar(12)], null),
             Sop1(0x44, "SWqmB64", 126, 12),
             new(0x48, Gen5ShaderEncoding.Smem, "SLoadDwordx8", [0], [Gen5Operand.Scalar(16)],
                 [.. Enumerable.Range(0, 8).Select(register => Gen5Operand.Scalar((uint)register))],
                 new Gen5ScalarMemoryControl(8, 0, null)),
             Vop2(0x50, "VMulF32", 0, V(20), V(20)),
             Sop1(0x54, "SMovB64", 126, restored),
             Export(0)],
            out var reason);

        // The lanes of another mask can read what v0 came with, which it then has to hold.
        Assert.True(plan is not null, reason);
        Assert.Equal(barycentrics, plan!.Barycentrics);
    }

    [Fact]
    public void ExportWithNoChannelEnabled_ReadsNothing()
    {
        var nullExport = new Gen5ShaderInstruction(0xFF08, Gen5ShaderEncoding.Exp, "Exp", [0], [V(11)], [],
            new Gen5ExportControl(9, 0, false, true, true));

        Assert.NotNull(Analyze([.. HalfInterpolation(false, result: 20), Export(20), nullExport], out _));
    }

    [Fact]
    public void ProgramWithoutPerVertexReads_HasNoPlan()
    {
        var plan = Analyze([Mov(0x00, 10, 2), Export(10)], out var reason);

        Assert.Null(plan);
        Assert.Equal("no per-vertex input", reason);
    }

    [Theory]
    [InlineData(2u, true)]
    [InlineData(3u, false)]
    [InlineData(5u, false)]
    public void ByteWrittenOverARawVertexValue_IsNoLongerAVertexValue(uint readSelect, bool expectPlan)
    {
        // The DS G-buffer idiom (ps 0x708EBDAD at 0x334/0x364): byte 2 of the register holding
        // P1 is overwritten (SDWA dst_sel BYTE_2, UNUSED_PRESERVE) while its low half still feeds
        // the interpolation, then a shift reads byte 2 alone. Bytes 0, 1 and 3 still hold P1.
        var instructions = HalfInterpolation(false, result: 20);
        var plan = Analyze(
            [.. instructions.Take(3), SdwaByteWrite(0x0A, 11, 2), .. instructions.Skip(3),
             SdwaShift(0x30, 21, 11, readSelect), Export(21), Export(20)],
            out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        if (expectPlan)
        {
            Assert.Single(plan!.Rewrites);
        }
        else
        {
            Assert.StartsWith("VLshlrevB32 at 0x30 reads a vertex value", reason);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void A16BitAccumulateIntoAVertexValue_ReadsIt(bool highHalf)
    {
        // v_fmac_f16 v11, 1.0, v40 writes one half of v11 from that same half (the accumulator), which holds
        // P1: the result depends on the vertex value, so a later read of that half must refuse. The VOP3 form
        // with op_sel[3] writes (and accumulates into) the high half.
        var fmac = highHalf
            ? new Gen5ShaderInstruction(0x30, Gen5ShaderEncoding.Vop3, "VFmacF16", [0], [Inline(242), V(40)], [V(11)],
                new Gen5Vop3Control(0, 0, 0, false, 8, null))
            : new Gen5ShaderInstruction(0x30, Gen5ShaderEncoding.Vop2, "VFmacF16", [0], [Inline(242), V(40)], [V(11)], null);
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20), fmac, SdwaShift(0x34, 21, 11, highHalf ? 5u : 4u), Export(21), Export(20)],
            out var reason);

        Assert.Null(plan);
        Assert.StartsWith("VFmacF16 at 0x30 accumulates into a vertex value", reason);

        // The same accumulate into a register that holds no vertex value is no read of one.
        var fresh = fmac with { Destinations = [V(41)] };
        Assert.NotNull(Analyze(
            [.. HalfInterpolation(false, result: 20), fresh, SdwaShift(0x34, 21, 41, highHalf ? 5u : 4u), Export(21), Export(20)],
            out reason));
    }

    // v_mac_f32 v11, 1.0, v40 dst_sel:WORD_1 dst_unused:PRESERVE reads all of v11, whose low half is still P1.
    [Theory]
    [InlineData("VMacF32")]
    [InlineData("VFmacF32")]
    public void AnSdwaAccumulateReadsTheWholeRegister(string opcode)
    {
        var mac = new Gen5ShaderInstruction(0x34, Gen5ShaderEncoding.Vop2, opcode, [0], [Inline(242), V(40)], [V(11)],
            new Gen5SdwaControl(5, 2, 6, 6, false, false, 0, 0, 0, false, null));
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20), SdwaByteWrite(0x30, 11, 5), mac, SdwaShift(0x38, 21, 11, 5), Export(21), Export(20)],
            out var reason);
        Assert.True(plan is null, $"plan found, reason={reason}");
    }

    [Theory]
    [InlineData(0x24u, "BufferLoadShortD16")]
    [InlineData(0x25u, "BufferLoadShortD16Hi")]
    public void AHalfRegisterBufferLoadKeepsTheVertexValueInItsOtherHalf(uint op, string opcode)
    {
        // buffer_load_short_d16[_hi] v11, v40, s[4:7], 0 offen, through the decoder: it fills one half of v11,
        // which holds P1, and keeps the other, so exporting v11 exports part of a vertex value.
        var load = DecodeHarness.Decode(0xE0001000u | (op << 18), 0x80010B28u, 0xBF810000u).Instructions[0];
        Assert.Equal(opcode, load.Opcode);
        var plan = Analyze([.. HalfInterpolation(false, result: 20), load with { Pc = 0x30 }, Export(11), Export(20)], out var reason);

        Assert.Null(plan);
        Assert.StartsWith($"{opcode} at 0x30 keeps part of a vertex value", reason);

        // A full-register load over it is a new value.
        var full = DecodeHarness.Decode(0xE0301000u, 0x80010B28u, 0xBF810000u).Instructions[0];
        Assert.Equal("BufferLoadDword", full.Opcode);
        Assert.NotNull(Analyze([.. HalfInterpolation(false, result: 20), full with { Pc = 0x30 }, Export(11), Export(20)], out reason));
    }

    [Fact]
    public void WithThePreciseAnalysisOff_AByteWriteRefusesAndNsaPaddingIsRead()
    {
        var instructions = HalfInterpolation(false, result: 20);
        var sample = new Gen5ShaderInstruction(0x40, Gen5ShaderEncoding.Mimg, "ImageSample", [0],
            [V(20), V(20), V(0), Gen5Operand.Scalar(4), Gen5Operand.Scalar(8)], [V(30)],
            new Gen5ImageControl(1, 20, [20, 20, 0], 30, 4, 8, 1, false, false, false, false, false));
        Gen5ShaderInstruction[] byteIdiom =
            [.. instructions.Take(3), SdwaByteWrite(0x0A, 11, 2), .. instructions.Skip(3), SdwaShift(0x30, 21, 11, 2), Export(21)];
        Gen5ShaderInstruction[] nsa = [.. instructions, sample, Export(30)];
        Assert.NotNull(Analyze(byteIdiom, out _));
        Assert.Equal(0u, Analyze(nsa, out _)!.Barycentrics);

        Gen5ManualInterpolation.Precise = false;
        try
        {
            Assert.Null(Analyze(byteIdiom, out var byteReason));
            Assert.StartsWith("VLshlrevB32 at 0x30 reads a vertex value", byteReason);
            // The unused address byte names v0, the I barycentric.
            Assert.Equal(PerspectiveCenter, Analyze(nsa, out _)!.Barycentrics);
        }
        finally
        {
            Gen5ManualInterpolation.Precise = true;
        }
    }

    [Theory]
    [InlineData(2u, 0u)]
    [InlineData(4u, PerspectiveCenter)]
    public void ByteWrittenOverABarycentric_IsNoLongerAVertexValue(uint readSelect, uint barycentrics)
    {
        // The same over v1 (J) after its last use (ps 0x8F38439B at 0x370/0x400).
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20), SdwaByteWrite(0x2A, 1, 2), SdwaShift(0x30, 21, 1, readSelect),
             Export(21), Export(20)],
            out var reason);

        Assert.True(plan is not null, reason);
        Assert.Equal(barycentrics, plan!.Barycentrics);
    }

    [Fact]
    public void ByteWrittenOverABarycentricUnderNarrowedExec_StaysOneForTheOtherLanes()
    {
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20), SaveExec(0x28), SdwaByteWrite(0x2C, 1, 2), RestoreExec(0x30),
             SdwaShift(0x34, 21, 1, 2), Export(21), Export(20)],
            out var reason);

        Assert.True(plan is not null, reason);
        Assert.Equal(PerspectiveCenter, plan!.Barycentrics);
    }

    [Theory]
    [InlineData(new uint[] { 20, 21, 0, 0, 0 }, true)]
    [InlineData(new uint[] { 20, 11, 0, 0, 0 }, false)]
    public void NsaImageAddress_ReadsOnlyTheRegistersTheInstructionUses(uint[] addresses, bool expectPlan)
    {
        // An NSA sample lists every address byte of its encoding; the unused ones decode as v0,
        // which holds I. A 2D sample reads two.
        var sample = new Gen5ShaderInstruction(0x40, Gen5ShaderEncoding.Mimg, "ImageSample", [0],
            [.. addresses.Select(V), Gen5Operand.Scalar(4), Gen5Operand.Scalar(8)], [V(30)],
            new Gen5ImageControl(1, addresses[0], addresses, 30, 4, 8, 1, false, false, false, false, false));
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20), Vop2(0x30, "VMulF32", 21, V(20), V(20)), sample, Export(30)],
            out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        if (!expectPlan)
        {
            Assert.StartsWith("ImageSample at 0x40 reads a vertex value", reason);
        }
    }

    [Theory]
    // The dimension (5: 2D array, 7: 2D MSAA array), the opcode and how many address registers it reads. The slice and the
    // fragment are among the coordinates.
    [InlineData(5u, "ImageSample", 3)]
    [InlineData(5u, "ImageSampleD", 7)]
    [InlineData(5u, "ImageLoadMip", 4)]
    [InlineData(6u, "ImageMsaaLoad", 3)]
    [InlineData(7u, "ImageMsaaLoad", 4)]
    public void AnArrayImageAddress_ReadsItsSliceOnce(uint dimension, string opcode, int count)
    {
        // The registers it reads, then the encoding's padding: v0, which holds I.
        foreach (var (read, expected) in new[] { (count, 0u), (count - 1, PerspectiveCenter) })
        {
            uint[] addresses = [.. Enumerable.Repeat(21u, read), 0, 0, 0, 0];
            var image = new Gen5ShaderInstruction(0x40, Gen5ShaderEncoding.Mimg, opcode, [0],
                [.. addresses.Select(V), Gen5Operand.Scalar(4), Gen5Operand.Scalar(8)], [V(30)],
                new Gen5ImageControl(1, addresses[0], addresses, 30, 4, 8, dimension, dimension is 5 or 7, false, false, false, false));
            var plan = Analyze(
                [.. HalfInterpolation(false, result: 20), Vop2(0x30, "VMulF32", 21, V(20), V(20)), image, Export(30)],
                out var reason);

            Assert.True(plan is not null, $"{read} of {count}: {reason}");
            Assert.Equal(expected, plan!.Barycentrics);
        }
    }

    [Fact]
    public void ACompareThatWritesExec_OnlyTakesLanesAway()
    {
        // v0 (I) is overwritten under a narrowed EXEC; V_CMPX narrows that further, so its lanes read the new value.
        var plan = Analyze(
            [SaveExec(0x00), .. HalfInterpolation(false, result: 20, pc: 0x10),
             Vop2(0x40, "VMulF32", 0, V(20), V(20)),
             Compare(0x44),
             Vop2(0x48, "VAddF32", 21, V(0), V(20)), Export(21)], out var reason);

        Assert.True(plan is not null, reason);
    }

    [Theory]
    [InlineData(true, false, true)]
    [InlineData(false, false, false)] // the lanes the narrower EXEC left out still hold the vertex value
    [InlineData(true, true, false)] // and so do those outside the EXEC of the default
    public void ADefaultRefinedUnderANarrowerExec_HoldsNoVertexValue(bool writesDefault, bool restoresAll, bool expectPlan)
    {
        // v21 is a vertex value, then 0 under an EXEC, then v20 * v20 where that EXEC's lanes pass a V_CMPX.
        var plan = Analyze(
            [Mov(0x00, 21, 0), SaveExec(0x04), Sop1(0x08, "SMovB64", 8, 126),
             .. HalfInterpolation(false, result: 20, pc: 0x10),
             Vop1(0x34, writesDefault ? "VMovB32" : "VNop", writesDefault ? 21u : 23u, Inline(128)),
             Compare(0x38), Branch(0x3C, "SCbranchExecz", 0x44),
             Vop2(0x40, "VMulF32", 21, V(20), V(20)),
             restoresAll ? RestoreExec(0x44) : Sop1(0x44, "SMovB64", 126, 8),
             Vop2(0x48, "VMulF32", 22, V(20), V(21)), Export(22)], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        if (!expectPlan)
        {
            Assert.Contains("vertex value", reason);
        }
    }

    [Theory]
    [InlineData(11u, false)]
    [InlineData(0u, true)]
    public void ALoopThatWidensItsExec_DoesNotTakeAnEarlierIterationsLanesForItsOwn(uint value, bool isABarycentric)
    {
        // One way round leaves v21 a vertex value but in the lanes of a V_CMPX, the other restores the EXEC of all of them.
        var plan = Analyze(
            [SaveExec(0x00), Sop1(0x04, "SMovB64", 8, 126), .. HalfInterpolation(false, result: 20, pc: 0x10),
             Vop1(0x34, "VMovB32", 21, Inline(128)),
             Branch(0x38, "SCbranchVccz", 0x58),
             Branch(0x3C, "SCbranchScc0", 0x50),
             Vop1(0x40, "VMovB32", 21, V(value)), Compare(0x44), Vop1(0x48, "VMovB32", 21, Inline(128)),
             Branch(0x4C, "SBranch", 0x38),
             Sop1(0x50, "SMovB64", 126, 8),
             Branch(0x54, "SBranch", 0x38),
             Vop2(0x58, "VMulF32", 22, V(20), V(21)), Export(22)], out var reason);

        if (isABarycentric)
        {
            Assert.Equal(PerspectiveCenter, plan?.Barycentrics);
            return;
        }

        Assert.Null(plan);
        Assert.StartsWith("lane mixture of a vertex value", reason);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void TheHalfInstructions_BecomeOneHostInterpolant(bool high, bool highDestination)
    {
        // v20 = P0.h + I P10.h (f32); one half of v20 = f16(v20 + J P20.h), read by a 16-bit operation.
        var plan = AnalyzeSmooth(
            [.. HalfInstructions(20, 20, high, highDestination), ReadHalf(0x18, 21, 20, highDestination), Export(21)], out var reason);

        Assert.True(plan is not null, reason);
        Assert.Equal(1u, plan!.Attributes);
        var kind = high ? Gen5InterpolantKind.HalfHigh : Gen5InterpolantKind.HalfLow;
        Assert.Equal(
            new Gen5InterpolationRewrite(0x10, 20, 3, 1, kind, 1f, 0f, false, highDestination ? 0xCu : 0x3u),
            Assert.Single(plan.Rewrites));
        Assert.Equal([new Gen5Interpolant(3, kind, 1)], plan.Interpolants);
    }

    [Fact]
    public void TheHalfInstructionsFromAMovedOrigin_BecomeOneHostInterpolant()
    {
        // V_INTERP_P1LV takes P0 from the same half of a register.
        var plan = AnalyzeSmooth(
            [Mov(0x00, 9, 2), HalfPhase(0x08, "VInterpP1lvF16", 20, 0, high: true, V(9)),
             HalfPhase(0x10, "VInterpP2F16", 20, 1, high: true, V(20)), ReadHalf(0x18, 21, 20, high: false), Export(21)],
            out var reason);

        Assert.True(plan is not null, reason);
        Assert.Equal(Gen5InterpolantKind.HalfHigh, Assert.Single(plan!.Rewrites).Kind);
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void TheHalfNextToAnInterpolatedOne_IsStillTheFirstPhase(bool readHigh, bool expectPlan)
    {
        var plan = AnalyzeSmooth(
            [.. HalfInstructions(20, 20, high: false, highDestination: false), ReadHalf(0x18, 21, 20, readHigh), Export(21)], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        if (!expectPlan)
        {
            Assert.Contains("VCvtF32F16 at 0x18 reads the first phase in v20", reason);
        }

        // An export reads both.
        Assert.Null(AnalyzeSmooth([.. HalfInstructions(20, 20, false, false), Export(20)], out reason));
        Assert.Contains("reads a vertex value", reason);
    }

    [Fact]
    public void TwoInterpolatedHalvesOfOneRegister_LeaveNothingOfTheFirstPhases()
    {
        var plan = AnalyzeSmooth(
            [.. HalfInstructions(20, 20, high: false, highDestination: false), .. HalfInstructions(22, 20, high: true, highDestination: true, pc: 0x20),
             Export(20)], out var reason);

        Assert.True(plan is not null, reason);
        Assert.Equal([0x3u, 0xCu], plan!.Rewrites.Select(static rewrite => rewrite.Bytes));
        Assert.Equal(2, plan.Interpolants.Count);
    }

    [Theory]
    // V_ADD_F16, its VOP3 form with op_sel on the first source, V_PACK_B32_F16, V_CVT_F16_F32 (a 32-bit source).
    [InlineData("VAddF16", Gen5ShaderEncoding.Vop2, 0u, true)]
    [InlineData("VAddF16", Gen5ShaderEncoding.Vop3, 0u, true)]
    [InlineData("VAddF16", Gen5ShaderEncoding.Vop3, 1u, false)]
    [InlineData("VPackB32F16", Gen5ShaderEncoding.Vop3, 0u, true)]
    [InlineData("VCvtF16F32", Gen5ShaderEncoding.Vop1, 0u, false)]
    [InlineData("VPkFmacF16", Gen5ShaderEncoding.Vop2, 0u, false)]
    [InlineData("VSatPkU8I16", Gen5ShaderEncoding.Vop1, 0u, false)]
    [InlineData("VSadU16", Gen5ShaderEncoding.Vop3, 0u, false)]
    [InlineData("VCmpClassF16", Gen5ShaderEncoding.Vop3, 0u, true)]
    [InlineData("VMadU32U16", Gen5ShaderEncoding.Vop3, 0u, true)]
    public void A16BitOperandReadsOneHalf(string opcode, Gen5ShaderEncoding encoding, uint operandSelect, bool expectPlan)
    {
        var plan = AnalyzeSmooth(
            [.. HalfInstructions(20, 20, high: false, highDestination: false),
             new(0x18, encoding, opcode, [0], encoding == Gen5ShaderEncoding.Vop1 ? [V(20)] : [V(20), V(30), V(31)], [V(21)],
                 encoding == Gen5ShaderEncoding.Vop3 ? new Gen5Vop3Control(0, 0, 0, false, operandSelect, null) : null),
             Export(30)], out var reason);

        Assert.True(expectPlan == plan is not null, $"{opcode}: {reason}");
    }

    [Theory]
    // op_sel, op_sel_hi: which half of the first source each of the two operations reads.
    [InlineData("VPkMulF16", 0u, 0u, true)]
    [InlineData("VPkMulF16", 0u, 1u, false)]
    [InlineData("VPkMulF16", 1u, 0u, false)]
    // op_sel_hi makes a mix operand an f16.
    [InlineData("VFmaMixloF16", 0u, 1u, true)]
    [InlineData("VFmaMixloF16", 1u, 1u, false)]
    [InlineData("VFmaMixloF16", 0u, 0u, false)]
    public void APackedOperandReadsTheHalvesItsSelectsName(string opcode, uint opSel, uint opSelHi, bool expectPlan)
    {
        var plan = AnalyzeSmooth(
            [.. HalfInstructions(20, 20, high: false, highDestination: false),
             new(0x18, Gen5ShaderEncoding.Vop3p, opcode, [0], [V(20), V(30), V(31)], [V(21)], new Gen5Vop3pControl(opSel, opSelHi, 0, 0, false)),
             Export(30)], out var reason);

        Assert.True(expectPlan == plan is not null, $"{opcode}: {reason}");
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void AHalfInterpolatedUnderNarrowedExec_IsReadByTheSameLanes(bool restoreFirst, bool expectPlan)
    {
        Gen5ShaderInstruction[] body = [SaveExec(0x08), .. HalfInstructions(20, 20, high: false, highDestination: false, pc: 0x10)];
        var read = ReadHalf(0x44, 21, 20, high: false);

        // v20 held the I barycentric before, which the other lanes keep.
        var plan = AnalyzeSmooth(
            [Vop1(0x04, "VMovB32", 20, V(0)), .. body,
             .. restoreFirst ? new[] { RestoreExec(0x40), read } : [read, RestoreExec(0x48)], Export(21)], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Fact]
    public void AFlatSlotOfHalves_NeedsNoVertexValues()
    {
        // SPI_PS_INPUT_CNTL.FLAT_SHADE: P10 and P20 are zero, so there is nothing to interpolate.
        Assert.Null(Analyze([.. HalfInstructions(20, 20, false, false), ReadHalf(0x18, 21, 20, false), Export(21)],
            [3 | (1u << 10)], customMask: 0, out var reason));
        Assert.Equal("no per-vertex input", reason);
    }

    [Fact]
    public void ASecondPhaseWithoutItsFirst_KeepsPerVertexInputs()
    {
        Assert.Null(AnalyzeSmooth(
            [HalfPhase(0x10, "VInterpP2F16", 20, 1, high: false, V(9)), ReadHalf(0x18, 21, 20, false), Export(21)], out _));
        Assert.Null(AnalyzeSmooth(
            [HalfPhase(0x10, "VInterpP2F16", 20, 1, high: false, Inline(128)), ReadHalf(0x18, 21, 20, false), Export(21)], out var reason));
        Assert.StartsWith("half of a partial interpolation", reason);
    }

    [Theory]
    // Both arms give v20 another value, only the if, only the else.
    [InlineData(true, true, true)]
    [InlineData(true, false, false)]
    [InlineData(false, true, false)]
    public void ARegisterBothArmsOfAnIfElseWrite_HoldsNoVertexValueAfterIt(bool ifWrites, bool elseWrites, bool expectPlan)
    {
        foreach (var wave32 in new[] { false, true })
        {
            var plan = Analyze(IfElse(ifWrites, elseWrites, branches: true, wave32), Controls, 0, out var reason, wave32);
            Assert.True(expectPlan == plan is not null, $"wave32 {wave32}: {reason}");

            plan = Analyze(IfElse(ifWrites, elseWrites, branches: false, wave32), Controls, 0, out reason, wave32);
            Assert.True(expectPlan == plan is not null, $"wave32 {wave32} without branches: {reason}");
        }
    }

    [Fact]
    public void MasksOfTheOtherWaveSize_SayNothingOfExec()
    {
        // Half of the EXEC of a wave64.
        Assert.Null(Analyze(IfElse(true, true, branches: true, wave32: true), Controls, 0, out _, wave32: false));
    }

    [Fact]
    public void AnElseOfAnotherMask_IsNotTheRestOfTheIf()
    {
        // The second arm's lanes are s[0:1] without s[4:5]; the lanes of both that the if left out keep the vertex value.
        var instructions = IfElse(true, true, branches: true, wave32: false);
        var index = Array.FindIndex(instructions, static instruction => instruction.Opcode == "SAndn2B64");
        instructions[index] = instructions[index] with { Sources = [Gen5Operand.Scalar(0), Gen5Operand.Scalar(4)] };

        Assert.Null(Analyze(instructions, Controls, 0, out _));
    }

    [Fact]
    public void AnIfWhoseLanesGrowInALoop_IsNotCoveredByAnEarlierTurn()
    {
        // The if of the first turn may have had no lane; v20 becomes a vertex value again in every turn, and only the lanes
        // of that turn's if lose it.
        Assert.Null(AnalyzeSmooth(
        [
            SaveExec(0x00),
            Branch(0x04, "SCbranchExecz", 0x10),
            Vop1(0x08, "VMovB32", 20, Inline(128)),
            HalfPhase(0x10, "VInterpP1llF16", 20, 0, high: false),
            SaveExec(0x18) with { Destinations = [Gen5Operand.Scalar(2)] },
            Vop1(0x1C, "VMovB32", 20, Inline(128)),
            Sop1(0x20, "SMovB64", 126, 2),
            Branch(0x24, "SCbranchScc1", 0x10),
            ReadHalf(0x28, 21, 20, high: false),
            Export(21),
        ], out _));
    }

    [Theory]
    // s_and_b64 s[12:13], s[12:13], vcc takes lanes away; s_or_b64 or another mask may bring some back.
    [InlineData("SAndB64", 12u, true)]
    [InlineData("SAndn2B64", 12u, true)]
    [InlineData("SOrB64", 12u, false)]
    [InlineData("SAndB64", 30u, false)]
    public void ADiscardOnOnePath_LeavesTheMaskInsideTheLanesThatWereLive(string opcode, uint source, bool expectPlan)
    {
        // The copy of EXEC is narrowed where a branch says so, and then the export runs for it: v20 lost its first phase in
        // the lanes that were live before, whichever way it went.
        var plan = AnalyzeSmooth(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
            Sop1(0x10, "SMovB64", 126, 2),
            Sop1(0x14, "SMovB64", 12, 126),
            Branch(0x18, "SCbranchVccz", 0x20),
            new(0x1C, Gen5ShaderEncoding.Sop2, opcode, [0], [Gen5Operand.Scalar(source), Gen5Operand.Scalar(106)],
                [Gen5Operand.Scalar(12)], null),
            Vop1(0x20, "VMovB32", 20, Inline(128)),
            Sop1(0x24, "SMovB64", 126, 12),
            ReadHalf(0x28, 21, 20, high: false),
            ReadHalf(0x30, 24, 22, high: false),
            Export(21), Export(24) with { Pc = 0xFF08 },
        ], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    public enum LoopWrite
    {
        BeforeTheTest,
        AfterTheTest,
        OnlyForOtherLanes,
        AgainAVertexValue,
    }

    [Theory]
    // for (;; ) { v20 = 0; if (!(0 < v26)) break; ... } read v20: a lane has the 0 of its last turn.
    [InlineData(LoopWrite.BeforeTheTest, true)]
    // The lanes that leave in the first turn never had it.
    [InlineData(LoopWrite.AfterTheTest, false)]
    [InlineData(LoopWrite.OnlyForOtherLanes, false)]
    // What is left of the lanes gets a first phase again, and leaves with it.
    [InlineData(LoopWrite.AgainAVertexValue, false)]
    public void ARegisterEveryTurnOfALoopWrites_HoldsNoVertexValueAfterIt(LoopWrite write, bool expectPlan)
    {
        Gen5ShaderInstruction Clear(uint pc, bool here) => here ? Vop1(pc, "VMovB32", 20, Inline(128)) : Vop1(pc, "VMovB32", 25, Inline(128));
        var plan = AnalyzeSmooth(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
            Sop1(0x10, "SMovB64", 30, 126),
            // The loop.
            write == LoopWrite.OnlyForOtherLanes ? CompareTo(0x14, 27) : Clear(0x14, false),
            Clear(0x18, write is not LoopWrite.AfterTheTest),
            CompareTo(0x1C, 26),
            Branch(0x20, "SCbranchExecz", 0x34),
            Clear(0x24, write is LoopWrite.AfterTheTest),
            write == LoopWrite.AgainAVertexValue ? HalfPhase(0x28, "VInterpP1llF16", 20, 0, high: false) : Clear(0x28, false),
            CompareTo(0x2C, 28),
            Branch(0x30, "SBranch", write == LoopWrite.AgainAVertexValue ? 0x1Cu : 0x14u),
            Sop1(0x34, "SMovB64", 126, 30),
            ReadHalf(0x38, 21, 20, high: false),
            ReadHalf(0x40, 24, 22, high: false),
            Export(21), Export(24) with { Pc = 0xFF08 },
        ], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    public enum SecondTest
    {
        Same,
        Opposite,
        BeforeAnotherWrite,
        AfterAnotherWrite,
        InALoopWithTheWrite,
        InALoopThatWritesItLast,
    }

    [Theory]
    // if (s8 >= 0) v20 = 0; ... if (s8 >= 0) read v20: v20 held a first phase, which only the other way leaves there.
    [InlineData(SecondTest.Same, true)]
    [InlineData(SecondTest.Opposite, false)]
    // s8 is reused only after both, and tested again.
    [InlineData(SecondTest.BeforeAnotherWrite, true)]
    // s8 is another number by then.
    [InlineData(SecondTest.AfterAnotherWrite, false)]
    // Every turn sets s8, tests it twice, and so finds what this turn wrote.
    [InlineData(SecondTest.InALoopWithTheWrite, true)]
    // The first turn reads what was written before the loop, for another s8 than the later turns test.
    [InlineData(SecondTest.InALoopThatWritesItLast, false)]
    public void AConditionTestedTwice_HoldsBothTimesOrNeither(SecondTest second, bool expectPlan)
    {
        var plan = AnalyzeSmooth(ConditionTestedTwice(second), out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        if (expectPlan)
        {
            Assert.Equal(0x08u, Assert.Single(plan!.Rewrites).Pc);
        }
    }

    [Fact]
    public void AFirstPhaseLeftBesideAnotherValue_IsNoVertexValueToTheReadsAfterTheJoin()
    {
        // v20 = P0 + I P10; v22 = v20 + J P20; if (scc) v20 = 0; read v20.
        var plan = AnalyzeLeft(
            [.. HalfInstructions(20, 22, false, false), Branch(0x1C, "SCbranchScc0", 0x24), Vop1(0x20, "VMovB32", 20, Inline(128)),
             Vop2(0x24, "VMaxF32", 21, V(20), V(20)), Export(21), Export(22) with { Pc = 0xFF08 }], out var reason);

        Assert.True(plan is not null, reason);
        Assert.True(plan!.LeavesFirstPhases);
        Assert.Equal(0x10u, Assert.Single(plan.Rewrites).Pc);
        Assert.Equal("1 interpolations, first phases left in registers (VMaxF32 at 0x24 reads a vertex value)", reason);
    }

    [Theory]
    [InlineData("VMovB32", true)]
    [InlineData("VInterpP1llF16", false)]
    public void AFirstPhaseLeftInOtherLanes_NeedsAValueOfTheProgramsOwnInSome(string opcode, bool expectPlan)
    {
        // The lanes of an if have another value in v20, or another first phase; all lanes read it.
        var plan = AnalyzeLeft(
            [.. HalfInstructions(20, 22, false, false), SaveExec(0x20),
             opcode == "VMovB32" ? Vop1(0x24, opcode, 20, Inline(128)) : HalfPhase(0x24, opcode, 20, 0, high: true),
             RestoreExec(0x2C), Vop2(0x30, "VMulF32", 21, V(20), V(20)), Export(21), Export(22) with { Pc = 0xFF08 }], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        Assert.Contains(expectPlan ? "first phases left in registers" : "VMulF32 at 0x30 reads the first phase in v20", reason);
    }

    [Fact]
    public void AFirstPhaseTheSecondTakesFromAJoin_HasNoPlan()
    {
        // if (scc) v20 = 0; v22 = v20 + J P20.
        var instructions = HalfInstructions(20, 22, false, false);

        Assert.Null(AnalyzeLeft(
            [instructions[0], Branch(0x0C, "SCbranchScc0", 0x10) with { Pc = 0x0C }, Vop1(0x0E, "VMovB32", 20, Inline(128)),
             instructions[1], Export(22)], out _));
    }

    [Fact]
    public void ACopyOfAFirstPhaseLeftBesideAnotherValue_IsOneToo()
    {
        var plan = AnalyzeLeft(
            [.. HalfInstructions(20, 22, false, false), Vop1(0x18, "VMovB32", 23, V(20)), Branch(0x1C, "SCbranchScc0", 0x24),
             Vop1(0x20, "VMovB32", 23, Inline(128)), Vop2(0x24, "VMaxF32", 21, V(23), V(22)), Export(21)], out var reason);

        Assert.True(plan is { LeavesFirstPhases: true }, reason);
    }

    [Theory]
    // V_INTERP_P1LL_F16 v23 = P0 + weight * P10, V_INTERP_P1LV_F16 v23 = 0 + I P10: sums of the program's own, but for the first.
    [InlineData("I", true)]
    [InlineData("J", false)]
    [InlineData("I+J", false)]
    [InlineData("0.5-I", false)]
    [InlineData("-I", false)]
    [InlineData("I clamped", false)]
    [InlineData("I without P0", false)]
    public void OnlyP0AndIP10IsAFirstPhase(string sum, bool expectPlan)
    {
        var own = sum == "I without P0"
            ? HalfPhase(0x24, "VInterpP1lvF16", 23, 0, high: false, Inline(128))
            : HalfPhase(0x24, "VInterpP1llF16", 23, sum switch { "J" => 1u, "I+J" or "0.5-I" => 5u, _ => 0u }, high: false);
        own = own with
        {
            Control = ((Gen5InterpolationControl)own.Control!) with
            {
                Modifiers = new Gen5Vop3Control(0, sum == "-I" ? 2u : 0u, 0, sum == "I clamped", 0, null),
            },
        };
        var plan = AnalyzeLeft(
            [.. HalfInstructions(20, 22, false, false),
             sum == "0.5-I" ? Vop2(0x20, "VSubF32", 5, Inline(240), V(0)) : Vop2(0x20, "VAddF32", 5, V(0), V(1)), own,
             Branch(0x2C, "SCbranchScc0", 0x34), Vop1(0x30, "VMovB32", 23, Inline(128)),
             Vop2(0x34, "VMaxF32", 21, V(23), V(23)), Export(21), Export(22) with { Pc = 0xFF08 }], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Theory]
    // DPP leaves out the lanes its masks name, and with FI and BOUND_CTRL clear those whose source lane is off or outside the row.
    [InlineData(0xE4u, 0xFu, 0xFu, true, true, true)]
    [InlineData(0xE4u, 0xFu, 0xFu, true, false, true)]
    [InlineData(0xE4u, 0xFu, 0xFu, false, true, true)]
    [InlineData(0x101u, 0xFu, 0xFu, false, true, false)]
    [InlineData(0xE4u, 0xFu, 0xFu, false, false, false)]
    [InlineData(0xE4u, 0x1u, 0xFu, true, true, false)]
    [InlineData(0xE4u, 0xFu, 0x3u, true, true, false)]
    public void ADppWrite_LeavesAVertexValueInTheLanesItSkips(
        uint control, uint rowMask, uint bankMask, bool boundControl, bool fetchInactive, bool expectPlan)
    {
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20),
             Vop1(0x28, "VMovB32", 11, V(20)) with { Control = new Gen5DppControl(control, fetchInactive, boundControl, 0, 0, bankMask, rowMask) },
             Vop2(0x30, "VMulF32", 21, V(11), V(20)), Export(21)], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Theory]
    // S_BITREPLICATE_B64_B32 writes two registers: the condition's is the second.
    [InlineData("SBitreplicateB64B32", 8u, false)]
    [InlineData("SMovB64", 8u, false)]
    [InlineData("SMovB32", 8u, true)]
    [InlineData("SMovB32", 9u, false)]
    public void AConditionWhoseRegisterAPairWrites_IsAnotherOne(string opcode, uint destination, bool expectPlan)
    {
        // v11 = P1; if (s9 >= 0) v11 = 0; s[8:9] = ...; if (s9 >= 0) read v11.
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20), CompareScalar(0x28, 9), Branch(0x2C, "SCbranchScc0", 0x34),
             Vop1(0x30, "VMovB32", 11, Inline(128)), Sop1(0x34, opcode, destination, 4), CompareScalar(0x38, 9),
             Branch(0x3C, "SCbranchScc0", 0x44), Vop2(0x40, "VMulF32", 21, V(11), V(20)), Vop1(0x44, "VMovB32", 24, V(20)),
             Export(21), Export(24) with { Pc = 0xFF08 }], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        if (!expectPlan)
        {
            Assert.StartsWith("lane mixture of a vertex value at 0x40", reason);
        }
    }

    [Fact]
    public void AVertexValueLeftBesideAnotherValue_HasNoPlan()
    {
        // The program's own steps of an interpolation (V_INTERP_MOV of P1) are no first phase of the hardware's.
        Assert.Null(AnalyzeProgram(
            [.. HalfInterpolation(false, result: 20), Branch(0x24, "SCbranchScc0", 0x2C), Vop1(0x28, "VMovB32", 11, Inline(128)),
             Vop2(0x2C, "VMulF32", 21, V(11), V(20)), Export(21)], Controls, Custom, out _));
    }

    [Theory]
    [InlineData(SecondTest.Same, false)]
    [InlineData(SecondTest.AfterAnotherWrite, true)]
    [InlineData(SecondTest.InALoopThatWritesItLast, true)]
    // The read only runs where nothing replaced the first phase: following the condition says so.
    [InlineData(SecondTest.Opposite, null)]
    public void AFirstPhaseLeftByACondition_IsReadAloneOnlyWhereTheConditionSaysSo(SecondTest second, bool? leavesFirstPhases)
    {
        var plan = AnalyzeLeft(ConditionTestedTwice(second), out var reason);

        Assert.True(leavesFirstPhases == plan?.LeavesFirstPhases, reason);
        if (plan is null)
        {
            Assert.Contains("VCvtF32F16 at 0x2C reads the first phase in v20", reason);
        }
    }

    [Theory]
    // One half is the finished interpolation, the other what is left of its first phase: a move or select takes both.
    [InlineData("VCndmaskB32", true)]
    [InlineData("VMaxF16", true)]
    public void TheHalfOfAFirstPhaseNextToAnotherValue_GoesAlong(string opcode, bool expectPlan)
    {
        var plan = AnalyzeLeft(
            [.. HalfInstructions(20, 20, false, false), Vop2(0x18, opcode, 21, V(20), V(20)), Export(21)], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        Assert.Equal(opcode == "VCndmaskB32", plan!.LeavesFirstPhases);
    }

    [Theory]
    // A lane whose source lane is off keeps what it has, unless FI (1) or BOUND_CTRL (2) says otherwise.
    [InlineData(0u, false)]
    [InlineData(1u, true)]
    [InlineData(2u, true)]
    [InlineData(3u, true)]
    public void ALaneExchange_KeepsItsDestinationOnlyWithoutFetchInactiveAndBoundControl(uint operandSelect, bool expectPlan)
    {
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20),
             Vop3(0x28, "VPermlanex16B32", 11, V(20), Inline(193), Inline(193)) with
             {
                 Control = new Gen5Vop3Control(0, 0, 0, false, operandSelect, null),
             }, Export(11)], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        if (!expectPlan)
        {
            Assert.StartsWith("VPermlanex16B32 at 0x28 keeps part of a vertex value", reason);
        }
    }

    [Theory]
    // The size of a level takes the level only, whatever the dimension.
    [InlineData("ImageGetResinfo", true)]
    [InlineData("ImageLoad", false)]
    public void AnImageSizeQuery_ReadsOneAddressRegister(string opcode, bool expectPlan)
    {
        // v10 is the level, v11 a vertex value.
        var query = new Gen5ShaderInstruction(0x40, Gen5ShaderEncoding.Mimg, opcode, [0],
            [V(10), Gen5Operand.Scalar(4)], [V(30)],
            new Gen5ImageControl(1, 10, [], 30, 4, 8, 1, false, false, false, false, false));
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20), Vop1(0x30, "VMovB32", 10, Inline(128)), query, Export(30), Export(20) with { Pc = 0xFF08 }],
            out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Theory]
    // A program out of SGPRs keeps the tested number in a half of VCC, which it tests again as long as nothing writes VCC.
    [InlineData(106u, "VMovB32", true)]
    [InlineData(107u, "VMovB32", true)]
    // These write VCC without naming it.
    [InlineData(106u, "VCmpLtF32", false)]
    [InlineData(107u, "VCmpLtF32", false)]
    [InlineData(107u, "VAddCoCiU32", false)]
    // V_CMPX writes EXEC only, and M0 is no number to test twice.
    [InlineData(107u, "VCmpxLtF32", true)]
    [InlineData(124u, "VMovB32", false)]
    public void AConditionOfAHalfOfVccTestedTwice_HoldsUntilVccIsWritten(uint register, string between, bool expectPlan)
    {
        Gen5ShaderInstruction other = between switch
        {
            "VMovB32" => Vop1(0x20, between, 25, Inline(128)),
            "VAddCoCiU32" => new(0x20, Gen5ShaderEncoding.Vop2, between, [0], [Inline(128), V(26)], [V(25)], null),
            _ => new(0x20, Gen5ShaderEncoding.Vopc, between, [0], [Inline(128), V(26)], [], null),
        };
        var plan = AnalyzeSmooth(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
            Sop1(0x10, "SMovB32", register, 9),
            CompareScalar(0x14, register),
            Branch(0x18, "SCbranchScc0", 0x20),
            Vop1(0x1C, "VMovB32", 20, Inline(128)),
            other,
            CompareScalar(0x24, register),
            Branch(0x28, "SCbranchScc0", 0x34),
            ReadHalf(0x2C, 21, 20, high: false),
            ReadHalf(0x34, 24, 22, high: false),
            Export(21), Export(24) with { Pc = 0xFF08 },
        ], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        if (expectPlan)
        {
            Assert.Equal(0x08u, Assert.Single(plan!.Rewrites).Pc);
        }
    }

    [Theory]
    [InlineData(9u, true)]
    // v21 is read where s8 >= 0, and was only written where s9 >= 0.
    [InlineData(8u, false)]
    public void TwoConditionsTestedTwice_AreTakenApartOneInTheOther(uint lastTested, bool expectPlan)
    {
        var plan = AnalyzeSmooth(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP1llF16", 21, 0, high: false),
            HalfPhase(0x10, "VInterpP2F16", 22, 1, high: false, V(20)),
            HalfPhase(0x18, "VInterpP2F16", 23, 1, high: false, V(21)),
            CompareScalar(0x20),
            Branch(0x24, "SCbranchScc0", 0x2C),
            Vop1(0x28, "VMovB32", 20, Inline(128)),
            CompareScalar(0x2C, 9),
            Branch(0x30, "SCbranchScc0", 0x38),
            Vop1(0x34, "VMovB32", 21, Inline(128)),
            CompareScalar(0x38),
            Branch(0x3C, "SCbranchScc0", 0x48),
            ReadHalf(0x40, 24, 20, high: false),
            CompareScalar(0x48, lastTested),
            Branch(0x4C, "SCbranchScc0", 0x58),
            ReadHalf(0x50, 25, 21, high: false),
            ReadHalf(0x58, 26, 22, high: false),
            ReadHalf(0x60, 27, 23, high: false),
            Export(24), Export(25) with { Pc = 0xFF08 }, Export(26) with { Pc = 0xFF10 }, Export(27) with { Pc = 0xFF18 },
        ], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        if (expectPlan)
        {
            Assert.Equal([0x10u, 0x18u], plan!.Rewrites.Select(static rewrite => rewrite.Pc));
            Assert.Equal(1u, plan.UnreadAttributes);
        }
    }

    [Theory]
    // The f16 result is v20's low half; the high one keeps the first phase's.
    [InlineData("VCmpGeF16", 6u, true)]
    [InlineData("VCmpGeF16", 4u, true)]
    [InlineData("VCmpGeF16", 5u, false)]
    [InlineData("VCmpGeF32", 6u, false)]
    public void AnF16OperandOfAnSdwaDword_IsItsLowHalf(string opcode, uint select, bool expectPlan)
    {
        var plan = AnalyzeSmooth(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 20, 1, high: false, V(20)),
            new(0x10, Gen5ShaderEncoding.Vopc, opcode, [0], [Gen5Operand.Scalar(8), V(20)], [],
                new Gen5SdwaControl(6, 0, 6, select, false, false, 0, 0, 0, false, 6)),
            ReadHalf(0x18, 21, 20, high: false),
            Export(21),
        ], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Theory]
    // Whole quads hold the lanes of s2, saved just before them; not all of s0, saved before the if.
    [InlineData(2u, true)]
    [InlineData(0u, false)]
    public void AMaskSavedBeforeWholeQuads_IsInsideThem(uint restored, bool expectPlan)
    {
        var plan = AnalyzeSmooth(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
            SaveExec(0x10),
            Sop1(0x14, "SMovB64", 2, 126),
            Sop1(0x18, "SWqmB64", 126, 126),
            Vop1(0x1C, "VMovB32", 20, Inline(128)),
            Sop1(0x20, "SMovB64", 126, restored),
            ReadHalf(0x24, 21, 20, high: false),
            ReadHalf(0x2C, 24, 22, high: false),
            Export(21), Export(24) with { Pc = 0xFF08 },
        ], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Theory]
    // v20 = 0 in the lanes of s2; v21 = s2 ? v20 : 0 in all of them.
    [InlineData(2u, true)]
    [InlineData(106u, true)]
    // Another mask may have more lanes, where v20 is a first phase still.
    [InlineData(4u, false)]
    public void AConditionalMove_ReadsItsSecondSourceInTheLanesOfItsMask(uint mask, bool expectPlan)
    {
        Gen5ManualInterpolationPlan? Analyze(bool swapped, out string reason)
        {
            // The VOP2 encoding selects by VCC without naming it.
            Gen5Operand[] sources = swapped ? [V(20), Inline(128)] : [Inline(128), V(20)];
            return AnalyzeSmooth(
            [
                HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
                HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
                SaveExec(0x10),
                Sop1(0x14, "SMovB64", mask == 106 ? 106u : 2u, 126),
                Vop1(0x18, "VMovB32", 20, Inline(128)),
                Sop1(0x1C, "SMovB64", 126, 0),
                mask == 106 ? Vop2(0x20, "VCndmaskB32", 21, sources[0], sources[1])
                    : Vop3(0x20, "VCndmaskB32", 21, sources[0], sources[1], Gen5Operand.Scalar(mask)),
                ReadHalf(0x28, 24, 22, high: false),
                Export(21), Export(24) with { Pc = 0xFF08 },
            ], out reason);
        }

        var plan = Analyze(swapped: false, out var reason);
        Assert.True(expectPlan == plan is not null, reason);
        // The first source is read in the other lanes.
        Assert.Null(Analyze(swapped: true, out _));
    }

    [Theory]
    [InlineData(126u, true)]
    // EXEC | ~s4 has some lanes only.
    [InlineData(4u, false)]
    public void AWriteInAWholeWaveSection_ReachesEveryLane(uint source, bool expectPlan)
    {
        var plan = Analyze(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
            SaveExec(0x10) with { Opcode = "SAndSaveexecB32" },
            Sop1(0x14, "SOrn2SaveexecB32", 2, source),
            Vop1(0x18, "VMovB32", 20, Inline(128)),
            Sop1(0x1C, "SMovB32", 126, 2),
            Sop1(0x20, "SMovB32", 126, 0),
            ReadHalf(0x24, 21, 20, high: false),
            ReadHalf(0x2C, 24, 22, high: false),
            Export(21), Export(24) with { Pc = 0xFF08 },
        ], Controls, 0, out var reason, wave32: true);

        Assert.True(expectPlan == plan is not null, reason);
    }

    public enum SpilledMask
    {
        Kept,
        NextLaneWritten,
        LaneWritten,
        LaneWrittenOnOnePath,
        SomeLaneWritten,
        RegisterWritten,
        AnotherLaneRead,
        SomeLaneRead,
    }

    [Theory]
    [InlineData(SpilledMask.Kept, true)]
    [InlineData(SpilledMask.NextLaneWritten, true)]
    [InlineData(SpilledMask.LaneWritten, false)]
    [InlineData(SpilledMask.LaneWrittenOnOnePath, false)]
    [InlineData(SpilledMask.SomeLaneWritten, false)]
    [InlineData(SpilledMask.RegisterWritten, false)]
    [InlineData(SpilledMask.AnotherLaneRead, false)]
    [InlineData(SpilledMask.SomeLaneRead, false)]
    public void AMaskKeptInALaneOfAVgpr_IsTheSameWhenReadBack(SpilledMask spilled, bool expectPlan)
    {
        // v20 = 0 in the lanes of an if, whose mask goes through v40[3].
        var between = spilled switch
        {
            SpilledMask.NextLaneWritten => WriteLane(0x28, 40, Inline(132), 9),
            SpilledMask.LaneWritten or SpilledMask.LaneWrittenOnOnePath => WriteLane(0x28, 40, Inline(131), 9),
            SpilledMask.SomeLaneWritten => WriteLane(0x28, 40, Gen5Operand.Scalar(10), 9),
            SpilledMask.RegisterWritten => Vop1(0x28, "VMovB32", 40, Inline(128)),
            _ => Vop1(0x28, "VMovB32", 41, Inline(128)),
        };
        var lane = spilled switch
        {
            SpilledMask.AnotherLaneRead => Inline(132),
            SpilledMask.SomeLaneRead => Gen5Operand.Scalar(10),
            _ => Inline(131),
        };
        var plan = Analyze(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
            SaveExec(0x10) with { Opcode = "SAndSaveexecB32" },
            Sop1(0x14, "SMovB32", 2, 126),
            WriteLane(0x18, 40, Inline(131), 2),
            Vop1(0x20, "VMovB32", 20, Inline(128)),
            Branch(0x24, spilled == SpilledMask.LaneWrittenOnOnePath ? "SCbranchVccz" : "SNop", 0x30),
            between,
            Sop1(0x30, "SMovB32", 126, 0),
            Sop1(0x34, "SMovB32", 2, 9),
            ReadLane(0x38, 2, 40, lane),
            Sop1(0x40, "SMovB32", 126, 2),
            ReadHalf(0x44, 21, 20, high: false),
            Sop1(0x4C, "SMovB32", 126, 0),
            ReadHalf(0x50, 24, 22, high: false),
            Export(21), Export(24) with { Pc = 0xFF08 },
        ], Controls, 0, out var reason, wave32: true);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Fact]
    public void AMaskOfAWave64KeptInTwoLanes_IsNotFollowed()
    {
        // The lanes hold a half of the mask each, and the second one here is of another mask.
        Assert.Null(AnalyzeSmooth(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
            SaveExec(0x10),
            Sop1(0x14, "SMovB64", 2, 126),
            WriteLane(0x18, 40, Inline(131), 2),
            WriteLane(0x20, 40, Inline(132), 9),
            Vop1(0x28, "VMovB32", 20, Inline(128)),
            Sop1(0x2C, "SMovB64", 126, 0),
            ReadLane(0x30, 2, 40, Inline(131)),
            ReadLane(0x38, 3, 40, Inline(132)),
            Sop1(0x40, "SMovB64", 126, 2),
            ReadHalf(0x44, 21, 20, high: false),
            Sop1(0x4C, "SMovB64", 126, 0),
            ReadHalf(0x50, 24, 22, high: false),
            Export(21), Export(24) with { Pc = 0xFF08 },
        ], out _));
    }

    [Theory]
    // Whole quads around the lanes of s4 hold those of the copy of s4 in v40[3], but not after s4 is another mask.
    [InlineData(4u, 11u, true)]
    [InlineData(4u, 4u, false)]
    [InlineData(5u, 11u, false)]
    public void ACopyInALane_IsInsideTheWholeQuadsOfItsMask(uint quads, uint written, bool expectPlan)
    {
        var plan = Analyze(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
            Sop1(0x10, "SMovB32", 0, 126),
            WriteLane(0x14, 40, Inline(131), 4),
            Sop1(0x1C, "SMovB32", written, 9),
            Sop1(0x20, "SWqmB32", 126, quads),
            Vop1(0x24, "VMovB32", 20, Inline(128)),
            ReadLane(0x28, 6, 40, Inline(131)),
            Sop1(0x30, "SMovB32", 126, 6),
            ReadHalf(0x34, 21, 20, high: false),
            Sop1(0x3C, "SMovB32", 126, 0),
            ReadHalf(0x40, 24, 22, high: false),
            Export(21), Export(24) with { Pc = 0xFF08 },
        ], Controls, 0, out var reason, wave32: true);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Theory]
    [InlineData("VCosF32", true)]
    // Writes EXEC only, though its SDWA encoding names VCC.
    [InlineData("VCmpxNltF32", true)]
    [InlineData("VCmpNltF32", false)]
    [InlineData("VAddCoU32", false)]
    [InlineData("VSubCoCiU32", false)]
    public void ExecSavedInVcc_LastsUntilVccIsWritten(string opcode, bool expectPlan)
    {
        Gen5ShaderInstruction between = opcode.StartsWith("VCmp", StringComparison.Ordinal)
            ? new(0x1C, Gen5ShaderEncoding.Vopc, opcode, [0], [V(30), Gen5Operand.Scalar(8)], [],
                new Gen5SdwaControl(6, 0, 6, 6, false, false, 0, 0, 0, false, 106))
            : opcode == "VCosF32" ? Vop1(0x1C, opcode, 31, V(30)) : Vop2(0x1C, opcode, 31, V(30), V(30));
        var plan = AnalyzeSmooth(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
            SaveExec(0x10),
            Sop1(0x14, "SMovB64", 106, 126),
            Vop1(0x18, "VMovB32", 20, Inline(128)),
            between,
            Sop1(0x24, "SMovB64", 126, 106),
            ReadHalf(0x28, 21, 20, high: false),
            ReadHalf(0x30, 24, 22, high: false),
            Export(21), Export(24) with { Pc = 0xFF08 },
        ], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Theory]
    [InlineData(0x3B808081u, true)]
    [InlineData(0x3C008081u, false)]
    public void AnInterpolationTheConditionChanges_HasNoOneRewrite(uint otherScale, bool expectPlan)
    {
        // ScaledByteInterpolation_KeepsTheScale with the scale from v30, which a condition tested twice decides.
        var plan = Analyze(
        [
            Vop1(0x00, "VMovB32", 30, Literal(0x3B808081)),
            CompareScalar(0x08),
            Branch(0x0C, "SCbranchScc0", 0x18),
            Vop1(0x10, "VMovB32", 30, Literal(otherScale)),
            CompareScalar(0x18),
            Mov(0x20, 10, 2), Mov(0x24, 11, 0), Mov(0x28, 12, 1),
            Vop1(0x2C, "VCvtF32Ubyte1", 13, V(10)),
            Vop1(0x30, "VCvtF32Ubyte1", 14, V(11)),
            Vop1(0x34, "VCvtF32Ubyte1", 15, V(12)),
            Vop2(0x38, "VSubF32", 16, V(14), V(13)),
            Vop2(0x3C, "VSubF32", 17, V(15), V(13)),
            Vop2(0x40, "VMulF32", 13, V(13), V(30)),
            Vop2(0x44, "VMulF32", 16, V(16), V(30)),
            Vop2(0x48, "VMulF32", 17, V(17), V(30)),
            Vop3(0x4C, "VFmaF32", 18, V(0), V(16), V(13)),
            Vop3(0x54, "VFmaF32", 19, V(1), V(17), V(18)),
            Export(19),
        ], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Theory]
    [InlineData("SCbranchExecz", true)]
    // The branch is taken with lanes left, which skip the write.
    [InlineData("SCbranchVccz", false)]
    public void APathWithoutLanes_KeepsNoVertexValue(string branch, bool expectPlan)
    {
        var plan = AnalyzeSmooth(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
            SaveExec(0x10),
            Branch(0x14, branch, 0x20),
            Vop1(0x18, "VMovB32", 20, Inline(128)),
            ReadHalf(0x20, 21, 20, high: false),
            Export(21),
        ], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Theory]
    [InlineData("VReadfirstlaneB32", false)]
    [InlineData("VMovB32", true)]
    public void AnInstructionWithoutLanes_ReadsNothingButAFirstLane(string opcode, bool expectPlan)
    {
        // 0x20 is reached by the branch only.
        var plan = AnalyzeSmooth(
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
            SaveExec(0x10),
            Branch(0x14, "SCbranchExecz", 0x20),
            Branch(0x18, "SBranch", 0x24),
            new(0x20, Gen5ShaderEncoding.Vop1, opcode, [0], [V(20)],
                [opcode == "VMovB32" ? V(21) : Gen5Operand.Scalar(9)], null),
            ReadHalf(0x24, 21, 22, high: false),
            Export(21),
        ], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Fact]
    public void ABarycentricReadForItself_IsAskedForInItsRegisters()
    {
        Gen5ShaderInstruction[] interpolated =
            [.. HalfInstructions(20, 20, false, false), ReadHalf(0x18, 21, 20, false), Export(21)];
        Assert.Equal(0u, AnalyzeSmooth(interpolated, out _)!.Barycentrics);

        // I itself, and 1 - I - J.
        var plan = AnalyzeSmooth(
        [
            .. interpolated[..^1],
            Vop2(0x20, "VSubF32", 23, Inline(242), V(0)),
            Vop2(0x24, "VSubF32", 23, V(23), V(1)),
            Export(21), Export(0) with { Pc = 0xFF08 }, Export(23) with { Pc = 0xFF10 },
        ], out var reason);
        Assert.True(plan is not null, reason);
        Assert.Equal(PerspectiveCenter, plan!.Barycentrics);

        // PERSP_CENTER in v0 and v1, LINEAR_CENTER in v2 and v3: Metal has one barycentric input.
        plan = Analyze([.. interpolated, Export(2) with { Pc = 0xFF08 }], Controls, 0, out reason,
            inputAddress: PerspectiveCenter | (1u << 5));
        Assert.True(plan is not null, reason);
        Assert.Equal(1u << 5, plan!.Barycentrics);
        Assert.Null(Analyze([.. interpolated, Export(2) with { Pc = 0xFF08 }, Export(1) with { Pc = 0xFF10 }], Controls, 0,
            out reason, inputAddress: PerspectiveCenter | (1u << 5)));
        Assert.Equal("reads the perspective and the linear barycentrics", reason);
    }

    [Theory]
    [InlineData(30u, true)]  // v30..v33: an array the program filled itself
    [InlineData(16u, true)]  // v16..v19: nothing wrote them
    [InlineData(9u, false)]  // v9..v12: v11 and v12 hold P1 and P2 (v10 holds P0, which a flat input gives)
    [InlineData(12u, false)] // v12 is the first of the four
    public void ARelativeReadWithAKnownRange_ReadsNoOtherRegister(uint first, bool expectPlan)
    {
        // m0 = a two-bit field of s8; v21 = v[first + m0].
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20),
             .. Enumerable.Range(0, 4).Select(index => Vop1(0x40 + 4 * (uint)index, "VMovB32", 30 + (uint)index, Inline(242))),
             IndexField(0x50), Relative(0x58, "VMovrelsB32", 21, V(first)), Export(20), Export(21) with { Pc = 0xFF08 }],
            out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        Assert.Equal(expectPlan ? "1 interpolations" : "VMovrelsB32 at 0x58 reads a vertex value", reason);
        Assert.Equal(0u, plan?.Barycentrics ?? 0);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void ARelativeReadWithoutAKnownRange_ReadsEveryRegister(bool overwritten, bool expectPlan)
    {
        // m0 = s8, which the draw sets. v11..v15 still hold vertex values unless the program wrote them over; v0 and v1 are
        // the barycentrics, which such a read can reach as well.
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20),
             .. Enumerable.Range(0, overwritten ? 6 : 0).Select(index => Vop1(0x40 + 4 * (uint)index, "VMovB32", 10 + (uint)index, Inline(242))),
             Sop1(0x58, "SMovB32", 124, 8), Relative(0x5C, "VMovrelsB32", 21, V(30)), Export(20), Export(21) with { Pc = 0xFF08 }],
            out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        if (expectPlan)
        {
            Assert.Equal(PerspectiveCenter, plan!.Barycentrics);
        }
        else
        {
            Assert.Equal("VMovrelsB32 at 0x5C can read the vertex value in v11: nothing bounds M0", reason);
        }
    }

    [Theory]
    [InlineData(30u, 132u, true)]  // v30..v33
    [InlineData(6u, 132u, true)]   // v6..v9
    [InlineData(6u, 134u, false)]  // v6..v11: v11 holds P1
    [InlineData(30u, 8u, false)]   // below another number the draw sets: any register
    public void ARelativeReadPastATestOfItsIndex_ReadsNoOtherRegister(uint first, uint bound, bool expectPlan)
    {
        // if (s8 < bound) v21 = v[first + s8], with s8 loaded; v11..v15 hold vertex values.
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20),
             CompareScalar(0x50) with { Opcode = "SCmpLtU32", Sources = [Gen5Operand.Scalar(8), bound == 8 ? Gen5Operand.Scalar(9) : Inline(bound)] },
             Branch(0x54, "SCbranchScc0", 0x60),
             Sop1(0x58, "SMovB32", 124, 8), Relative(0x5C, "VMovrelsB32", 21, V(first)),
             Export(20) with { Pc = 0x60 }, Export(21) with { Pc = 0xFF08 }],
            out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        Assert.Equal(0u, plan?.Barycentrics ?? 0);
        Assert.Equal(expectPlan ? "1 interpolations"
            : bound == 8 ? "VMovrelsB32 at 0x5C can read the vertex value in v11: nothing bounds M0"
            : "VMovrelsB32 at 0x5C reads a vertex value", reason);
    }

    [Theory]
    [InlineData(0u, false, true)]  // v[10 + 1] = 1.0: v11 is P1 no more
    [InlineData(0u, true, false)]  // v[10 + 0..3] = 1.0: v11 may still be
    [InlineData(20u, true, true)]  // v[30 + 0..3] = 1.0: v11 is, and is not read
    public void ARelativeWrite_ReplacesOnlyARegisterItIsKnownToReach(uint above, bool ranged, bool expectPlan)
    {
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20),
             ranged ? IndexField(0x50) : Sop1(0x50, "SMovB32", 124, 0) with { Sources = [Inline(129)] },
             Relative(0x58, "VMovreldB32", 10 + above, Inline(242)),
             Export(20), Export(above == 0 ? 11u : 31u) with { Pc = 0xFF08 }],
            out var reason);

        Assert.True(expectPlan == plan is not null, reason);
    }

    [Fact]
    public void ARelativeWriteOfAVertexValue_KeepsPerVertexInputs()
    {
        Assert.Null(Analyze(
            [.. HalfInterpolation(false, result: 20), IndexField(0x50), Relative(0x58, "VMovreldB32", 30, V(11)), Export(20)], out var reason));
        Assert.Equal("VMovreldB32 at 0x58 reads a vertex value", reason);
    }

    [Theory]
    [InlineData(0x0000_0002u, true)]  // v[9 + 2] is P1
    [InlineData(0x0002_0000u, false)] // v[29 + 2] = v9, which nothing wrote
    public void AMoveBetweenTwoRelativeRegisters_TakesTheHalvesOfM0(uint m0, bool readsVertexValue)
    {
        var plan = Analyze(
            [.. HalfInterpolation(false, result: 20), Sop1(0x50, "SMovB32", 124, 0) with { Sources = [Literal(m0)] },
             Relative(0x58, "VMovrelsd2B32", 29, V(9)), Export(20), Export(31) with { Pc = 0xFF08 }],
            out var reason);

        Assert.True(readsVertexValue == plan is null, reason);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AWaterfallOverAPerLaneIndex_ReadsTheRegistersOfItsValues(bool wave32)
    {
        // v31 = 3 * a two-bit field of v30. Until no lane is left: m0 = v31 of the first lane, exec = the lanes with that
        // value, v21 = v[first + m0]. v40, v43, v46 and v49 are the only ones it reaches; v41 is a vertex value.
        var size = wave32 ? "B32" : "B64";
        Gen5ShaderInstruction[] Program(uint first) =>
        [
            .. HalfInterpolation(false, result: 20),
            Mov(0x40, 41, 0),
            Vop3(0x44, "VBfeU32", 31, V(30), Inline(132), Inline(130)) with { Control = null },
            Vop2(0x4C, "VMulU32U24", 31, Inline(131), V(31)),
            Sop1(0x50, "SMov" + size, 2, 126),
            new(0x54, Gen5ShaderEncoding.Vop1, "VReadfirstlaneB32", [0], [V(31)], [Gen5Operand.Scalar(4)], null),
            new(0x58, Gen5ShaderEncoding.Vopc, "VCmpxEqU32", [0], [Gen5Operand.Scalar(4), V(31)], [], null),
            Sop1(0x5C, "SMovB32", 124, 4),
            Relative(0x60, "VMovrelsB32", 21, V(first)),
            new(0x64, Gen5ShaderEncoding.Sop2, "SAndn2" + size, [0], [Gen5Operand.Scalar(2), Gen5Operand.Scalar(126)], [Gen5Operand.Scalar(2)], null),
            Sop1(0x68, "SMov" + size, 126, 2),
            Branch(0x6C, "SCbranchScc1", 0x54),
            Export(20),
        ];

        Assert.NotNull(Analyze(Program(40), Controls, Custom, out var reason, wave32));
        Assert.Equal("1 interpolations", reason);
        Assert.Null(Analyze(Program(41), Controls, Custom, out reason, wave32));
        Assert.Equal("VMovrelsB32 at 0x60 reads a vertex value", reason);
    }

    [Fact]
    public void EncodedInterpolant_RoundTrips()
    {
        var interpolant = new Gen5Interpolant(17, Gen5InterpolantKind.Byte2, 5);

        Assert.Equal((17u, Gen5InterpolantKind.Byte2), Gen5Interpolant.Decode(interpolant.Encoded));
        Assert.Equal((17u, Gen5InterpolantKind.Byte2), Gen5Interpolant.Decode(interpolant.EncodedFor(0)));
        Assert.False(Gen5Interpolant.IsEncodedAsHalves(interpolant.Encoded));
        Assert.True(Gen5Interpolant.IsEncodedAsHalves(interpolant.EncodedFor(0)));
    }

    [Theory]
    [InlineData(Gen5InterpolantKind.HalfLow, 1u, true, true)]
    [InlineData(Gen5InterpolantKind.HalfHigh, 5u, true, true)]
    [InlineData(Gen5InterpolantKind.Byte3, 1u, true, true)]
    // Read with interpolate_at_offset at sample 0, which rounds a half's interpolation to f16.
    [InlineData(Gen5InterpolantKind.HalfLow, 0u, true, false)]
    [InlineData(Gen5InterpolantKind.HalfLow, 4u, true, false)]
    // An f16 does not hold these exactly.
    [InlineData(Gen5InterpolantKind.Float, 1u, false, false)]
    [InlineData(Gen5InterpolantKind.UInt, 1u, false, false)]
    [InlineData(Gen5InterpolantKind.Int, 1u, false, false)]
    public void AnInterpolantTravelsAsHalves_WhereThatLosesNothing(
        Gen5InterpolantKind kind, uint barycentric, bool halves, bool halvesAtSampleZero)
    {
        var interpolant = new Gen5Interpolant(3, kind, barycentric);

        Assert.Equal(halves, interpolant.TravelsAsHalves(0));
        // The programmed locations alone (LocationMask) move nothing.
        Assert.Equal(halves, interpolant.TravelsAsHalves(PixelSampleZero.PositionFlag | 0x11223344));
        Assert.Equal(halvesAtSampleZero, interpolant.TravelsAsHalves(PixelSampleZero.BarycentricsFlag));
    }

    [Fact]
    public void AParamThatOnlyFeedsInterpolations_IsUnread()
    {
        var interpolated = HalfInterpolation(false, result: 20);
        Assert.Equal(1u, Analyze([.. interpolated, Export(20)], out _)!.UnreadAttributes);

        // The f16 instructions, whose P0 is inside the first phase.
        Assert.Equal(1u, AnalyzeSmooth(
            [.. HalfInstructions(20, 20, false, false), ReadHalf(0x18, 21, 20, false), Export(21)], out _)!.UnreadAttributes);

        // P0 (v10) exported as well: the flat input gives it.
        var read = Analyze([.. interpolated, Export(20), Export(10) with { Pc = 0xFF08 }], out var reason);
        Assert.True(read is not null, reason);
        Assert.Equal(1u, read!.Attributes);
        Assert.Equal(0u, read.UnreadAttributes);

        // Channel 2's P0 is read alone, beside the interpolated channel 1.
        read = Analyze([.. interpolated, Mov(0x40, 30, 2, channel: 2), Export(20), Export(30) with { Pc = 0xFF08 }], out reason);
        Assert.True(read is not null, reason);
        Assert.Equal(0u, read!.UnreadAttributes);
    }

    [Theory]
    [InlineData(false, 0u)] // the lanes outside the EXEC of the write still hold P0
    [InlineData(true, 1u)]
    public void AP0OverwrittenForSomeLanes_IsStillReadByTheOthers(bool writesEveryLane, uint unread)
    {
        var plan = Analyze(
        [
            .. HalfInterpolation(false, result: 20),
            SaveExec(0x40),
            Vop1(0x44, "VMovB32", 10, Inline(128)),
            RestoreExec(0x48),
            .. writesEveryLane ? new[] { Vop1(0x4C, "VMovB32", 10, Inline(128)) } : [],
            Export(20), Export(10) with { Pc = 0xFF08 },
        ], out var reason);

        Assert.True(plan is not null, reason);
        Assert.Equal(unread, plan!.UnreadAttributes);
    }

    [Fact]
    public void AJoinWaitsForTheWaysIntoIt()
    {
        // Of n registers that hold 1.0 each: if (scc) { n empty blocks; v[n] = 0 }. A join taken with the short way into it,
        // and again with the long one, takes everything after it again as well, once per join before it: for this many that
        // is more than the analysis has turns.
        const uint count = 210, first = 40;
        List<Gen5ShaderInstruction> instructions = [];
        uint Pc() => 4 * (uint)instructions.Count;
        for (var index = 0u; index < count; index++)
        {
            instructions.Add(Vop1(Pc(), "VMovB32", first + index, Inline(242)));
        }

        for (var index = 0u; index < count; index++)
        {
            instructions.Add(Branch(Pc(), "SCbranchScc0", Pc() + 4 * (index + 2)));
            for (var block = 0u; block < index; block++)
            {
                instructions.Add(Branch(Pc(), "SCbranchScc0", Pc() + 4));
            }

            instructions.Add(Vop1(Pc(), "VMovB32", first + index, Inline(128)));
        }

        var plan = Analyze([.. instructions, .. HalfInterpolation(false, result: 20, pc: Pc()), Export(20)], out var reason);

        Assert.True(plan is not null, reason);
        Assert.Single(plan!.Rewrites);
    }

    [Fact]
    public void UnreadParams_AreFoundOneByOne()
    {
        // Slot 1 (param 5) interpolated the same way after slot 0 (param 3), and its P0 exported.
        static Gen5ShaderInstruction OfSlot1(Gen5ShaderInstruction instruction) => instruction.Control is Gen5InterpolationControl control
            ? instruction with { Control = control with { Attribute = 1 } }
            : instruction;
        Gen5ShaderInstruction[] both =
            [.. HalfInterpolation(false, result: 20), .. HalfInterpolation(true, result: 21, pc: 0x40).Select(OfSlot1), Export(20)];
        uint[] controls = [3, 5];

        var plan = Analyze([.. both, Export(21) with { Pc = 0xFF08 }], controls, customMask: 3, out var reason);
        Assert.True(plan is not null, reason);
        Assert.Equal(3u, plan!.Attributes);
        Assert.Equal(3u, plan.UnreadAttributes);

        plan = Analyze([.. both, Export(10) with { Pc = 0xFF08 }], controls, customMask: 3, out reason);
        Assert.True(plan is not null, reason);
        Assert.Equal(1u, plan!.UnreadAttributes);
        Assert.Equal([3u, 5u], plan.Rewrites.Select(static rewrite => rewrite.Location));
    }

    [Fact]
    public void AParamAnotherSlotReads_IsNotUnread()
    {
        // Slot 1 reads P0 of the same param: it takes the flat input slot 0 shares.
        var other = Mov(0x40, 30, 2) with { Control = new Gen5InterpolationControl(1, 1) { Parameter = 2 } };
        var plan = Analyze([.. HalfInterpolation(false, result: 20), other, Export(20), Export(30) with { Pc = 0xFF08 }],
            [3, 3], customMask: 1, out var reason);

        Assert.True(plan is not null, reason);
        Assert.Equal(1u, plan!.Attributes);
        Assert.Equal(0u, plan.UnreadAttributes);
    }

    // The DS idiom: raw vertex MOVs of channel 1, then
    //   d1 = P1.h - P0.h, d2 = P2.h - P0.h (V_FMA_MIX_F32 1.0, Pk.h, -P0.h)
    //   a = I * d1 + P0.h (V_FMA_MIX_F32), r = J * d2 + a (V_MAC_F32) into v[result].
    private static Gen5ShaderInstruction[] HalfInterpolation(bool high, uint result, uint pc = 0)
    {
        var select = high ? 6u : 0u;
        return
        [
            Mov(pc + 0x00, 10, 2, channel: 1),
            Mov(pc + 0x04, 11, 0, channel: 1),
            Mov(pc + 0x08, 12, 1, channel: 1),
            Mix(pc + 0x0C, 13, Inline(242), V(11), V(10), select, 7, negate: 4),
            Mix(pc + 0x14, 14, V(0), V(13), V(10), high ? 4u : 0u, 4, negate: 0),
            Mix(pc + 0x18, 15, Inline(242), V(12), V(10), select, 7, negate: 4),
            Vop3(pc + 0x1C, "VMovB32", result, V(14)) with { Control = null, Sources = [V(14)] },
            new(pc + 0x20, Gen5ShaderEncoding.Vop2, "VMacF32", [0], [V(15), V(1)], [V(result)], null),
        ];
    }

    // v20 holds a first phase; if (vcc) v20 = 0; else v20 = 1; then all lanes read v20 and interpolate
    // once more, for which the barycentrics have to be there still. The masks are in s0 (s[0:1]).
    private static Gen5ShaderInstruction[] IfElse(bool ifWrites, bool elseWrites, bool branches, bool wave32)
    {
        var size = wave32 ? "B32" : "B64";
        Gen5ShaderInstruction?[] instructions =
        [
            HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
            HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
            SaveExec(0x10) with { Opcode = "SAndSaveexec" + size },
            branches ? Branch(0x14, "SCbranchExecz", 0x20) : null,
            ifWrites ? Vop1(0x18, "VMovB32", 20, Inline(128)) : null,
            new(0x20, Gen5ShaderEncoding.Sop2, "SAndn2" + size, [0],
                [Gen5Operand.Scalar(0), Gen5Operand.Scalar(126)], [Gen5Operand.Scalar(126)], null),
            branches ? Branch(0x24, "SCbranchExecz", 0x30) : null,
            elseWrites ? Vop1(0x28, "VMovB32", 20, Inline(242)) : null,
            Sop1(0x30, "SMov" + size, 126, 0),
            ReadHalf(0x34, 21, 20, high: false),
            HalfPhase(0x3C, "VInterpP1llF16", 23, 0, high: false),
            HalfPhase(0x44, "VInterpP2F16", 23, 1, high: false, V(23)),
            ReadHalf(0x4C, 24, 23, high: false),
            Export(21), Export(24) with { Pc = 0xFF08 },
        ];
        return instructions.OfType<Gen5ShaderInstruction>().ToArray();
    }

    // v20 holds a first phase; if (s8 >= 0) v20 = 0; ... if (s8 >= 0) read v20.
    private static Gen5ShaderInstruction[] ConditionTestedTwice(SecondTest second) =>
    [
        HalfPhase(0x00, "VInterpP1llF16", 20, 0, high: false),
        HalfPhase(0x08, "VInterpP2F16", 22, 1, high: false, V(20)),
        Sop1(0x10, "SMovB32", 8, 9),
        CompareScalar(0x14),
        Branch(0x18, "SCbranchScc0", 0x20),
        Vop1(0x1C, "VMovB32", 20, Inline(128)),
        Sop1(0x20, "SMovB32", second == SecondTest.AfterAnotherWrite ? 8u : 11u, 10),
        CompareScalar(0x24),
        Branch(0x28, second == SecondTest.Opposite ? "SCbranchScc1" : "SCbranchScc0", 0x34),
        ReadHalf(0x2C, 21, 20, high: false),
        Sop1(0x34, "SMovB32", second == SecondTest.InALoopThatWritesItLast ? 8u : 11u, 10),
        Branch(0x38, "SCbranchVccz", second switch
        {
            SecondTest.InALoopWithTheWrite => 0x10u,
            SecondTest.InALoopThatWritesItLast => 0x20u,
            _ => 0x3Cu,
        }),
        ReadHalf(0x3C, 24, 22, high: false),
        Sop1(0x44, "SMovB32", second == SecondTest.BeforeAnotherWrite ? 8u : 11u, 10),
        CompareScalar(0x48),
        Export(21), Export(24) with { Pc = 0xFF08 },
    ];

    // The half interpolation inside a narrowed EXEC, followed by the given instructions.
    private static void HalfInterpolationThen(Gen5ShaderInstruction[] tail, bool expectPlan)
    {
        var plan = Analyze([SaveExec(0x00), .. HalfInterpolation(false, result: 20, pc: 0x10), .. tail], out var reason);

        Assert.True(expectPlan == plan is not null, reason);
        if (!expectPlan)
        {
            Assert.StartsWith("lane mixture of a vertex value", reason);
        }
    }

    private static Gen5ShaderInstruction Sop1(uint pc, string opcode, uint destination, uint source) =>
        new(pc, Gen5ShaderEncoding.Sop1, opcode, [0], [Gen5Operand.Scalar(source)], [Gen5Operand.Scalar(destination)], null);

    private static Gen5ManualInterpolationPlan? Analyze(params Gen5ShaderInstruction[] instructions) =>
        Analyze(instructions, out _);

    private static Gen5ManualInterpolationPlan? Analyze(Gen5ShaderInstruction[] instructions, out string reason) =>
        Analyze(instructions, Controls, Custom, out reason);

    // Slot 0 as the hardware interpolates it: P10 and P20 are differences.
    private static Gen5ManualInterpolationPlan? AnalyzeSmooth(Gen5ShaderInstruction[] instructions, out string reason) =>
        Analyze(instructions, Controls, customMask: 0, out reason);

    private static Gen5ManualInterpolationPlan? Analyze(
        Gen5ShaderInstruction[] instructions, uint[] controls, uint customMask, out string reason, bool wave32 = false,
        uint inputAddress = PerspectiveCenter)
    {
        var plan = AnalyzeProgram(instructions, controls, customMask, out reason, wave32, inputAddress);
        if (plan is not { LeavesFirstPhases: true })
        {
            return plan;
        }

        // What the analysis can tell of the lanes and ways by itself is the subject here: it had no plan so far, for this reason.
        reason = reason[(reason.IndexOf('(', StringComparison.Ordinal) + 1)..^1];
        return null;
    }

    // Slot 0 as the hardware interpolates it, with the plans that leave first phases in registers.
    private static Gen5ManualInterpolationPlan? AnalyzeLeft(Gen5ShaderInstruction[] instructions, out string reason) =>
        AnalyzeProgram(instructions, Controls, customMask: 0, out reason);

    private static Gen5ManualInterpolationPlan? AnalyzeProgram(
        Gen5ShaderInstruction[] instructions, uint[] controls, uint customMask, out string reason, bool wave32 = false,
        uint inputAddress = PerspectiveCenter)
    {
        var program = new Gen5ShaderProgram(0, [.. instructions, new(0xFFF0, Gen5ShaderEncoding.Sopp, "SEndpgm", [0], [], [], null)]);
        return Gen5ManualInterpolation.Analyze(program, controls, customMask, inputAddress, wave32, out reason);
    }

    // V_INTERP_P1LL_F16 v[first] = P0 + I P10, then V_INTERP_P2_F16 v[result].half = v[first] + J P20.
    private static Gen5ShaderInstruction[] HalfInstructions(uint first, uint result, bool high, bool highDestination, uint pc = 0) =>
    [
        HalfPhase(pc + 0x08, "VInterpP1llF16", first, 0, high),
        HalfPhase(pc + 0x10, "VInterpP2F16", result, 1, high, V(first)) is var second && highDestination
            ? second with { Control = ((Gen5InterpolationControl)second.Control!) with { HighDestination = true } }
            : second,
    ];

    private static Gen5ShaderInstruction HalfPhase(
        uint pc, string opcode, uint destination, uint barycentric, bool high, params Gen5Operand[] addend) =>
        new(pc, Gen5ShaderEncoding.Vop3, opcode, [0, 0], [V(barycentric), .. addend], [V(destination)],
            new Gen5InterpolationControl(0, 1, high) { Modifiers = new Gen5Vop3Control(0, 0, 0, false, 0, null) });

    // V_CVT_F32_F16 of one half.
    private static Gen5ShaderInstruction ReadHalf(uint pc, uint destination, uint source, bool high) =>
        Vop3(pc, "VCvtF32F16", destination, V(source)) with { Control = new Gen5Vop3Control(0, 0, 0, false, high ? 1u : 0u, null) };

    private static Gen5Operand V(uint register) => Gen5Operand.Vector(register);

    private static Gen5Operand Inline(uint encoded) => new(Gen5OperandKind.EncodedConstant, encoded);

    private static Gen5Operand Literal(uint bits) => new(Gen5OperandKind.LiteralConstant, bits);

    private static Gen5ShaderInstruction Mov(uint pc, uint destination, uint parameter, uint channel = 1) =>
        new(pc, Gen5ShaderEncoding.Vintrp, "VInterpMovF32", [0], [V(parameter)], [V(destination)],
            new Gen5InterpolationControl(0, channel) { Parameter = parameter });

    private static Gen5ShaderInstruction Mix(uint pc, uint destination, Gen5Operand a, Gen5Operand b, Gen5Operand c,
        uint opSel, uint opSelHi, uint negate) =>
        new(pc, Gen5ShaderEncoding.Vop3p, "VFmaMixF32", [0], [a, b, c], [V(destination)],
            new Gen5Vop3pControl(opSel, opSelHi, negate, 0, false));

    private static Gen5ShaderInstruction Vop1(uint pc, string opcode, uint destination, Gen5Operand source) =>
        new(pc, Gen5ShaderEncoding.Vop1, opcode, [0], [source], [V(destination)], null);

    private static Gen5ShaderInstruction Vop2(uint pc, string opcode, uint destination, Gen5Operand a, Gen5Operand b) =>
        new(pc, Gen5ShaderEncoding.Vop2, opcode, [0], [a, b], [V(destination)], null);

    private static Gen5ShaderInstruction Vop3(uint pc, string opcode, uint destination, params Gen5Operand[] sources) =>
        new(pc, Gen5ShaderEncoding.Vop3, opcode, [0], sources, [V(destination)], new Gen5Vop3Control(0, 0, 0, false, 0, null));

    // v_cvt_u32_f32 v[register] (byte select only), 1.0 with SDWA dst_sel BYTE_n, UNUSED_PRESERVE.
    private static Gen5ShaderInstruction SdwaByteWrite(uint pc, uint register, uint select) =>
        new(pc, Gen5ShaderEncoding.Vop1, "VCvtU32F32", [0], [Inline(242)], [V(register)],
            new Gen5SdwaControl(select, 2, 6, 6, false, false, 0, 0, 0, false, null));

    // v_lshlrev_b32 v[destination], 8, v[source] with SDWA src1_sel (BYTE_0..3, WORD_0/1, DWORD).
    private static Gen5ShaderInstruction SdwaShift(uint pc, uint destination, uint source, uint select) =>
        new(pc, Gen5ShaderEncoding.Vop2, "VLshlrevB32", [0], [Inline(136), V(source)], [V(destination)],
            new Gen5SdwaControl(6, 0, 6, select, false, false, 0, 0, 0, false, null));

    private static Gen5ShaderInstruction Export(uint register) =>
        new(0xFF00, Gen5ShaderEncoding.Exp, "Exp", [0], [V(register)], [], new Gen5ExportControl(0, 1, false, true, true));

    // s_and_saveexec_b64 s[0:1], vcc and s_or_b64 exec, exec, s[0:1].
    private static Gen5ShaderInstruction SaveExec(uint pc) =>
        new(pc, Gen5ShaderEncoding.Sop1, "SAndSaveexecB64", [0], [Gen5Operand.Scalar(106)], [Gen5Operand.Scalar(0)], null);

    // v_cmpx_lt_f32 0, v20.
    private static Gen5ShaderInstruction Compare(uint pc) =>
        new(pc, Gen5ShaderEncoding.Vopc, "VCmpxLtF32", [0], [Inline(128), V(20)], [], null);

    // v_cmpx_lt_f32 0, v[register].
    private static Gen5ShaderInstruction CompareTo(uint pc, uint register) =>
        Compare(pc) with { Sources = [Inline(128), V(register)] };

    // s_cmp_ge_i32 s[register], 0.
    private static Gen5ShaderInstruction CompareScalar(uint pc, uint register = 8) =>
        new(pc, Gen5ShaderEncoding.Sopc, "SCmpGeI32", [0], [Gen5Operand.Scalar(register), Inline(128)], [], null);

    // s_bfe_u32 m0, s8, 2 bits from bit 0.
    private static Gen5ShaderInstruction IndexField(uint pc) =>
        new(pc, Gen5ShaderEncoding.Sop2, "SBfeU32", [0], [Gen5Operand.Scalar(8), Literal(2u << 16)], [Gen5Operand.Scalar(124)], null);

    private static Gen5ShaderInstruction Relative(uint pc, string opcode, uint destination, Gen5Operand source) =>
        Vop1(pc, opcode, destination, source) with { Sources = opcode == "VMovrelsB32" ? [source, Gen5Operand.Scalar(124)] : [source] };

    // v_writelane_b32 v[register], s[source], lane and v_readlane_b32 s[destination], v[register], lane.
    private static Gen5ShaderInstruction WriteLane(uint pc, uint register, Gen5Operand lane, uint source) =>
        Vop3(pc, "VWritelaneB32", register, Gen5Operand.Scalar(source), lane);

    private static Gen5ShaderInstruction ReadLane(uint pc, uint destination, uint register, Gen5Operand lane) =>
        Vop3(pc, "VReadlaneB32", 0, V(register), lane) with { Destinations = [Gen5Operand.Scalar(destination)] };

    private static Gen5ShaderInstruction Branch(uint pc, string opcode, uint target) =>
        new(pc, Gen5ShaderEncoding.Sopp, opcode, [(ushort)((int)(target - pc - 4) / 4)], [], [], null);

    private static Gen5ShaderInstruction RestoreExec(uint pc) =>
        new(pc, Gen5ShaderEncoding.Sop2, "SOrB64", [0], [Gen5Operand.Scalar(126), Gen5Operand.Scalar(0)], [Gen5Operand.Scalar(126)], null);
}
