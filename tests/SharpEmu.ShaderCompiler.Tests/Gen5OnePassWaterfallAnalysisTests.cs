// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests;

/// <summary>
/// The image loops of Gen5OnePassWaterfallAnalysis, and what it says about each loop. The forms with buffers and relative moves, and
/// the loops that stay, are decoded from guest words in the Metal suite (MslOnePassWaterfallTests), which also runs them.
/// </summary>
public sealed class Gen5OnePassWaterfallAnalysisTests
{
    private const uint Exec = 126;

    private readonly List<Gen5ShaderInstruction> _program = [];
    private readonly List<string> _refused = [];

    private uint Add(string opcode, Gen5ShaderEncoding encoding, Gen5Operand[] destinations, Gen5Operand[] sources, Gen5InstructionControl? control = null,
        uint word = 0)
    {
        var pc = (uint)_program.Count * 4;
        _program.Add(new Gen5ShaderInstruction(pc, encoding, opcode, [word], sources, destinations, control));
        return pc;
    }

    private static Gen5Operand S(uint register) => Gen5Operand.Scalar(register);

    private static Gen5Operand V(uint register) => Gen5Operand.Vector(register);

    private void Sample(string opcode, uint data, params uint[] addresses) =>
        Add(opcode, Gen5ShaderEncoding.Mimg, [V(data)], [.. addresses.Select(V), S(8), S(20)],
            new Gen5ImageControl(Dmask: 1, addresses[0], addresses, data, ScalarResource: 8, ScalarSampler: 20, Dimension: 1, IsArray: false,
                Glc: false, Slc: false, A16: false, D16: false));

    // s106 = v5's first lane; the lanes that match load the T# at s106 * 32 and run the body.
    private void ImageLoop(Action body, bool wide = false)
    {
        var suffix = wide ? "B64" : "B32";
        var head = Add("VReadfirstlaneB32", Gen5ShaderEncoding.Vop1, [S(106)], [V(5)]);
        Add("VCmpEqU32", Gen5ShaderEncoding.Vop3, [], [S(106), V(5)], new Gen5Vop3Control(0, 0, 0, false, 0, ScalarDestination: 58));
        Add("SAndSaveexec" + suffix, Gen5ShaderEncoding.Sop1, [S(60)], [S(58)]);
        Add("SLshlB32", Gen5ShaderEncoding.Sop2, [S(106)], [S(106), new Gen5Operand(Gen5OperandKind.EncodedConstant, 133)]);
        Add("SBufferLoadDwordx8", Gen5ShaderEncoding.Smem, [.. Enumerable.Range(8, 8).Select(static register => S((uint)register))], [S(28), S(106)],
            new Gen5ScalarMemoryControl(8, 0, 106));
        body();
        Add("SAndn2" + suffix, Gen5ShaderEncoding.Sop2, [S(Exec)], [S(60), S(58)]);
        var branch = (uint)_program.Count * 4;
        Add("SCbranchExecnz", Gen5ShaderEncoding.Sopp, [], [], word: 0xBF890000u | (ushort)(short)(((int)head - (int)branch - 4) / 4));
    }

    private IReadOnlyList<Gen5OnePassWaterfall> Analyze(bool? wave32 = true)
    {
        Add("SEndpgm", Gen5ShaderEncoding.Sopp, [], []);
        return Gen5OnePassWaterfallAnalysis.Analyze(new Gen5ShaderProgram(0x1000, _program), wave32, singleMasks: true, static instruction =>
        {
            UInt128 reads = 0;
            for (var index = 0; index < instruction.Sources.Count; index++)
            {
                if (instruction.Sources[index] is { Kind: Gen5OperandKind.ScalarRegister, Value: var register })
                {
                    reads |= ((UInt128.One << (int)Gen5SourceOperands.Width(instruction, index)) - 1) << (int)register;
                }
            }

            return reads;
        }, (_, reason) => _refused.Add(reason));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnImageLoopRunsOnce(bool wave32)
    {
        ImageLoop(() => Sample("ImageSampleLz", 9, 33, 34), wide: !wave32);
        var loop = Assert.Single(Analyze(wave32));
        Assert.Empty(_refused);
        Assert.Equal(0u, loop.HeadPc);
        Assert.Equal(Gen5WaterfallKinds.Image, loop.Kinds);
        Assert.Equal([0u], loop.FirstLanes);
        Assert.Equal([4u, 8u], loop.RemovedPcs);
        Assert.Equal(6 * 4u, loop.ClearPc);
        Assert.Equal(7 * 4u, loop.BranchPc);
    }

    [Fact]
    public void MasksOfTheOtherWidthStay()
    {
        ImageLoop(() => Sample("ImageSampleLz", 9, 33, 34), wide: true);
        Assert.Empty(Analyze(wave32: true));
        Assert.Single(_refused);
    }

    // A vertex program does not say how wide its wave is: its masks do.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnUnknownWaveIsAsWideAsTheMasksOfTheLoop(bool wide)
    {
        ImageLoop(() => Sample("ImageSampleLz", 9, 33, 34), wide);
        Assert.Single(Analyze(wave32: null));
    }

    [Fact]
    public void TwoLoopsInARowBothRunOnce()
    {
        ImageLoop(() => Sample("ImageSampleLz", 9, 33, 34));
        ImageLoop(() => Sample("ImageSampleLz", 10, 33, 34));
        Assert.Equal(2, Analyze().Count);
    }

    // An implicit derivative reads the address in lanes that already ran. Written there, it is another one than in a single pass.
    [Theory]
    [InlineData("ImageSample", 33u, false)]
    [InlineData("ImageSample", 9u, true)]
    [InlineData("ImageSampleLz", 33u, true)]
    public void AnImplicitDerivativeNeedsItsAddressUntouched(string opcode, uint written, bool once)
    {
        ImageLoop(() =>
        {
            Sample("ImageSampleLz", written, 40, 41);
            Sample(opcode, 10, 33, 34);
        });
        Assert.Equal(once ? 1 : 0, Analyze().Count);
        Assert.Equal(once ? [] : ["an implicit derivative of an address the loop writes"], _refused);
    }

    // Neither can be given a derivative that was taken before the lanes part.
    [Theory]
    [InlineData("ImageGather4")]
    [InlineData("ImageGetLod")]
    public void AQuadsLevelThatIsNotASamplesStays(string opcode)
    {
        ImageLoop(() => Sample(opcode, 9, 33, 34));
        Assert.Empty(Analyze());
        Assert.Equal(["a level of the quad that is not a sample's"], _refused);
    }

    [Theory]
    [InlineData("ImageStore")]
    [InlineData("ImageAtomicAdd")]
    public void AnImageWriteStays(string opcode)
    {
        ImageLoop(() => Sample(opcode, 9, 33, 34));
        Assert.Empty(Analyze());
        Assert.Equal([opcode + " in the body"], _refused);
    }

    [Fact]
    public void ADescriptorReadAfterTheLoopStays()
    {
        ImageLoop(() => Sample("ImageSampleLz", 9, 33, 34));
        Sample("ImageSampleLz", 10, 33, 34);
        Assert.Empty(Analyze());
        Assert.Equal(["a scalar of the last pass that is read after the loop"], _refused);
    }
}
