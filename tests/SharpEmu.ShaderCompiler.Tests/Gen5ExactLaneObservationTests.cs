// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Ir;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests;

/// <summary>
/// The exactLanes rules of <see cref="Gen5LaneObservationAnalysis"/>: exact register sets for image, buffer and DPP
/// instructions, saved masks EXEC covers, and masks followed through mask operations - what each frees, and the
/// neighbouring program that must keep its guard.
/// </summary>
public sealed class Gen5ExactLaneObservationTests
{
    private const uint Exec = 126;
    private const uint Vcc = 106;
    private const uint RowRor1 = 0x121;

    private readonly List<Gen5ShaderInstruction> _instructions = [];
    private uint _pc;

    private uint Add(Gen5ShaderInstruction instruction)
    {
        var pc = _pc;
        _instructions.Add(instruction with { Pc = pc });
        _pc += 8;
        return pc;
    }

    private void BranchTo(string opcode, uint target) =>
        Add(Branch(0, opcode, checked((short)(((long)target - (_pc + 4)) / 4))));

    private bool Unobserved(uint pc, uint register, bool exact = true)
    {
        var plan = Gen5LaneObservationAnalysis.Analyze(Program([.. _instructions, EndProgram(_pc)]), wave32: false,
            trackLaneSpills: true, trackWholeWave: true, nestedMasks: true, exactLanes: exact);
        Assert.NotNull(plan);
        return plan.UnobservedWrites(pc).Contains(register);
    }

    private void Narrow(uint register = 1) => Add(Vopc(0, "VCmpxLeU32", Operand(20), register));

    private void Save(uint mask) => Add(Sop1(0, "SMovB64", mask, Gen5Operand.Scalar(Exec)));

    private void Restore(uint mask) => Add(Sop1(0, "SMovB64", Exec, Gen5Operand.Scalar(mask)));

    private uint Write(uint register, uint source = 2) => Add(Vop2(0, "VAddU32", register, Operand(1), Gen5Operand.Vector(source)));

    private void Read(uint register) => Write(9, register);

    private uint Image(string opcode, uint dmask, uint address, uint data, uint dimension = 1, uint[]? registers = null, bool d16 = false,
        bool tfe = false, bool lwe = false) =>
        Add(new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Mimg, opcode, [0u, 0u],
            [Gen5Operand.Vector(address), Gen5Operand.Scalar(40), Gen5Operand.Scalar(48)], [Gen5Operand.Vector(data)],
            new Gen5ImageControl(dmask, address, registers ?? [], data, 40, 48, dimension, false, Glc: false, Slc: false, A16: false, D16: d16)
            {
                Tfe = tfe,
                Lwe = lwe,
            }));

    private uint Buffer(string opcode, uint count, uint address, uint data, bool offset = false, bool tfe = false) =>
        Add(new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Mubuf, opcode, [0u, 0u],
            [Gen5Operand.Vector(address), Gen5Operand.Scalar(40)], [Gen5Operand.Vector(data)],
            new Gen5BufferMemoryControl(count, address, data, 40, 0, IndexEnabled: true, OffsetEnabled: offset, Glc: false, Slc: false, Tfe: tfe)));

    private uint Dpp(uint destination, uint source, bool fetchInactive = false, bool boundControl = true, uint rows = 0xF, uint banks = 0xF) =>
        Add(new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Vop1, "VMovB32", [0u, 0u],
            [Gen5Operand.Vector(source)], [Gen5Operand.Vector(destination)],
            new Gen5DppControl(RowRor1, fetchInactive, boundControl, 0, 0, banks, rows)));

    private uint Dpp8(uint destination, uint source, bool fetchInactive) =>
        Add(new Gen5ShaderInstruction(0, Gen5ShaderEncoding.Vop1, "VMovB32", [0u, 0u],
            [Gen5Operand.Vector(source)], [Gen5Operand.Vector(destination)],
            new Gen5Dpp8Control(7 | (6 << 3) | (5 << 6) | (4 << 9) | (3 << 12) | (2 << 15) | (1 << 18), fetchInactive)));

    // ---- Exact register sets ----

    // The write under test sits in an inner region; every lane of the outer one then runs the instruction and reads
    // what it defines or never touched.
    [Theory]
    [InlineData("ImageLoad", 0x1u, 10u, true)]         // replaced
    [InlineData("ImageLoad", 0x1u, 11u, true)]         // past the one component it returns, and read by nobody
    [InlineData("ImageSampleLz", 0x7u, 12u, true)]
    [InlineData("ImageLoad", 0x1u, 4u, false)]         // its address
    [InlineData("ImageLoad", 0x1u, 5u, false)]
    [InlineData("ImageLoad", 0x1u, 6u, true)]          // past a 2D load's two coordinates
    [InlineData("ImageSampleCLz", 0x1u, 6u, false)]    // reference, u, v
    [InlineData("ImageSampleD", 0x1u, 9u, false)]      // four gradients, u, v
    [InlineData("ImageStore", 0xFu, 13u, false)]
    public void AnImageInstruction_ReadsItsOperandsOnly_AndALoadReplacesItsResult(string opcode, uint dmask, uint register, bool free)
    {
        Save(20);
        Narrow();
        var write = Write(register, 2);
        Restore(20);
        Image(opcode, dmask, 4, 10);

        Assert.Equal(free, Unobserved(write, register));
        Assert.False(Unobserved(write, register, exact: false));
    }

    // An NSA instruction's spare address slots hold v0 and are not operands.
    [Fact]
    public void ASpareNsaSlot_IsNotRead()
    {
        Save(20);
        Narrow();
        var write = Write(3);
        Restore(20);
        Image("ImageLoad", 1, 4, 10, registers: [4, 7, 3, 3, 3]);

        Assert.True(Unobserved(write, 3));
    }

    [Fact]
    public void AHalfRegisterLoad_KeepsTheOtherHalf()
    {
        Save(20);
        Narrow();
        var write = Write(10);
        Restore(20);
        Image("ImageLoad", 1, 4, 10, d16: true);
        Read(10);

        Assert.False(Unobserved(write, 10));
    }

    [Theory]
    [InlineData("BufferLoadDword", 10u, true)]
    [InlineData("BufferLoadDword", 5u, true)]           // no offset operand
    [InlineData("BufferLoadDword", 4u, false)]
    [InlineData("BufferLoadShortD16", 10u, false)]
    public void ABufferLoad_ReadsItsAddressOnly_AndReplacesWholeRegisters(string opcode, uint register, bool free)
    {
        Save(20);
        Narrow();
        var write = Write(register);
        Restore(20);
        Buffer(opcode, 1, 4, 10);
        Read(10);

        Assert.Equal(free, Unobserved(write, register));
        Assert.False(Unobserved(write, register, exact: false));
    }

    [Theory]
    [InlineData("BufferLoadDword", 1u, true, 5u, false)]        // its offset operand
    [InlineData("BufferLoadDword", 1u, true, 6u, true)]
    [InlineData("BufferStoreDwordx2", 2u, false, 11u, false)]   // its second data dword
    [InlineData("BufferStoreDwordx2", 2u, false, 12u, true)]
    public void ABufferInstruction_ReadsEveryOperandItHas(string opcode, uint count, bool offset, uint register, bool free)
    {
        Save(20);
        Narrow();
        var write = Write(register);
        Restore(20);
        Buffer(opcode, count, 4, 10, offset);

        Assert.Equal(free, Unobserved(write, register));
    }

    // A status dword follows the data under TFE and LWE. A lane may keep what the register held, so it counts as read.
    [Theory]
    [InlineData("ImageLoad", false, false, true)]
    [InlineData("ImageLoad", true, false, false)]
    [InlineData("ImageLoad", false, true, false)]
    [InlineData("BufferLoadDword", false, false, true)]
    [InlineData("BufferLoadDword", true, false, false)]
    public void AStatusDword_KeepsWhatItsRegisterHeld(string opcode, bool tfe, bool lwe, bool free)
    {
        Save(20);
        Narrow();
        var write = Write(11);
        Restore(20);
        if (opcode == "ImageLoad")
        {
            Image(opcode, 1, 4, 10, tfe: tfe, lwe: lwe);
        }
        else
        {
            Buffer(opcode, 1, 4, 10, tfe: tfe);
        }

        Assert.Equal(free, Unobserved(write, 11));
    }

    [Theory]
    [InlineData("GlobalLoadDword", true)]
    [InlineData("GlobalLoadShortD16", false)]
    [InlineData("GlobalLoadUbyteD16Hi", false)]
    public void AGlobalLoad_ReplacesWholeRegisters_UnlessItLoadsAHalf(string opcode, bool free)
    {
        Save(20);
        Narrow();
        var write = Write(10);
        Restore(20);
        Add(GlobalMemory(0, opcode, 40, 4, 10, 0));
        Read(10);

        Assert.Equal(free, Unobserved(write, 10));
    }

    // Without an SADDR (null, or a FLAT form) the address is a pair of VGPRs and the operand names the first; with one it is
    // a single offset, so the next register is free.
    [Theory]
    [InlineData(125u, false)]
    [InlineData(127u, false)]
    [InlineData(40u, true)]
    public void AGlobalLoadWithoutAScalarAddress_ReadsBothAddressRegisters(uint scalarAddress, bool free)
    {
        Save(20);
        Narrow();
        var low = Write(4);
        var high = Write(5);
        Restore(20);
        var load = GlobalMemory(0, "GlobalLoadDword", scalarAddress, 4, 10, 0);
        Add(load with { Sources = [Gen5Operand.Vector(4), Gen5Operand.Scalar(scalarAddress)] });

        Assert.False(Unobserved(low, 4));
        Assert.Equal(free, Unobserved(high, 5));
    }

    // A load's own result under a narrowed EXEC is planned like an ALU write.
    [Fact]
    public void ALoadsResultNoOtherLaneReads_IsUnobserved_AndAMergedOneIsNot()
    {
        Save(20);
        Narrow();
        var consumed = Image("ImageSampleLz", 1, 4, 10);
        Read(10);
        var merged = Image("ImageSampleLz", 1, 4, 11);
        Restore(20);
        Read(11);

        Assert.True(Unobserved(consumed, 10));
        Assert.False(Unobserved(merged, 11));
    }

    // A DPP operand without FI comes from a lane EXEC has on; with FI from any lane.
    [Theory]
    [InlineData(false, false, true)]
    [InlineData(false, true, false)]
    [InlineData(true, false, true)]
    [InlineData(true, true, false)]
    public void ADppOperand_IsReadFromRunningLanesOnly_WithoutFetchInactive(bool dpp8, bool fetchInactive, bool free)
    {
        Narrow();
        var write = Write(6);
        if (dpp8)
        {
            Dpp8(7, 6, fetchInactive);
        }
        else
        {
            Dpp(7, 6, fetchInactive);
        }

        Assert.Equal(free, Unobserved(write, 6));
    }

    [Theory]
    [InlineData(true, 0xFu, 0xFu, true)]
    [InlineData(false, 0xFu, 0xFu, false)]   // a source that is off leaves the destination
    [InlineData(true, 0x3u, 0xFu, false)]    // two rows leave it
    [InlineData(true, 0xFu, 0x7u, false)]    // a bank leaves it
    public void ADppWrite_ReplacesItsDestination_WhenEveryLaneWrites(bool boundControl, uint rows, uint banks, bool free)
    {
        Save(20);
        Narrow();
        var write = Write(7);
        Restore(20);
        Dpp(7, 6, boundControl: boundControl, rows: rows, banks: banks);
        Read(7);

        Assert.Equal(free, Unobserved(write, 7));
    }

    // Under DPP too an accumulator reads its destination and a 16-bit operation keeps the other half.
    [Theory]
    [InlineData("VAddF32", true)]
    [InlineData("VMacF32", false)]
    [InlineData("VAddF16", false)]
    public void ADppWriteOfPartOfItsDestination_DoesNotReplaceIt(string opcode, bool free)
    {
        Save(20);
        Narrow();
        var write = Write(7);
        Restore(20);
        Add(Vop2(0, opcode, 7, Gen5Operand.Vector(6), Gen5Operand.Vector(5)) with
        {
            Control = new Gen5DppControl(RowRor1, false, true, 0, 0, 0xF, 0xF),
        });
        Read(7);

        Assert.Equal(free, Unobserved(write, 7));
    }

    // ---- Masks EXEC covers ----

    // for (...) { sum += x; if (c) { ... } }: EXEC is the loop's mask where the sum is written, so no lane that
    // reads it on the next trip is off.
    [Fact]
    public void ALoopCarriedWriteUnderTheLoopsOwnMask_IsUnobserved()
    {
        Narrow();
        Save(20);
        var head = _pc;
        var sum = Add(Vop2(0, "VAddU32", 6, Gen5Operand.Vector(5), Gen5Operand.Vector(6)));
        Narrow(3);
        var inner = Add(Vop2(0, "VAddU32", 5, Gen5Operand.Vector(5), Gen5Operand.Vector(4)));
        Restore(20);
        Add(Sopc(0, "SCmpLgU32", Gen5Operand.Scalar(30), Operand(0)));
        BranchTo("SCbranchScc1", head);
        Read(6);

        Assert.True(Unobserved(sum, 6));
        Assert.False(Unobserved(sum, 6, exact: false));
        // Under the inner mask the other lanes of the loop keep the old v5 for the next trip.
        Assert.False(Unobserved(inner, 5));
    }

    // Lanes that left the loop read the sum after it: the loop's mask shrinks, so EXEC no longer covers the outer one.
    [Fact]
    public void ALoopCarriedWrite_StaysGuarded_WhenLanesLeaveTheLoopEarly()
    {
        Narrow();
        Save(20);
        var head = _pc;
        var sum = Add(Vop2(0, "VAddU32", 6, Gen5Operand.Vector(5), Gen5Operand.Vector(6)));
        Narrow(3);
        BranchTo("SCbranchExecnz", head);
        Restore(20);
        Read(6);

        Assert.False(Unobserved(sum, 6));
    }

    // An inner save of a covered outer mask covers it too: restoring the inner mask wakes every lane of the outer one.
    [Fact]
    public void ARestoreFromACopyOfTheMask_CoversTheMask()
    {
        Narrow();
        Save(20);
        var head = _pc;
        Save(22);
        Narrow(3);
        Write(5);
        Restore(22);
        var sum = Add(Vop2(0, "VAddU32", 6, Gen5Operand.Vector(5), Gen5Operand.Vector(6)));
        Narrow(4);
        Write(5);
        Restore(20);
        Add(Sopc(0, "SCmpLgU32", Gen5Operand.Scalar(30), Operand(0)));
        BranchTo("SCbranchScc1", head);
        Read(6);

        Assert.True(Unobserved(sum, 6));
    }

    // Two paths to one block: the mask is covered only where both leave it so.
    [Fact]
    public void AMaskCoveredOnOnePathOnly_IsNotCoveredAfterTheyMeet()
    {
        Narrow();
        Save(20);
        Add(Sopc(0, "SCmpLgU32", Gen5Operand.Scalar(30), Operand(0)));
        BranchTo("SCbranchScc1", _pc + 16);
        Narrow(3);
        var write = Write(6);
        Restore(20);
        Read(6);

        Assert.False(Unobserved(write, 6));
    }

    // ---- Masks followed through mask operations ----

    // The restore's mask is made from another one between the write and the restore.
    [Theory]
    [InlineData("SAndn2B64", 20u, Vcc, true)]     // lanes of s20, which the write's region covers
    [InlineData("SAndB64", Vcc, 20u, true)]       // within both, so within s20
    [InlineData("SAndB64", Vcc, 24u, false)]      // neither is known to hold running lanes only
    [InlineData("SOrB64", 20u, 24u, false)]       // lanes of s24 may be off
    [InlineData("SNandB64", 20u, 20u, false)]
    public void AMaskMadeOfASavedMask_BoundsTheLanesByIt(string opcode, uint left, uint right, bool free)
    {
        Narrow();
        Save(20);
        var write = Write(6);
        Add(Sop2(0, opcode, 22, Gen5Operand.Scalar(left), Gen5Operand.Scalar(right)));
        Narrow(3);
        Write(5);
        Restore(22);
        Read(6);

        Assert.Equal(free, Unobserved(write, 6));
        Assert.False(Unobserved(write, 6, exact: false));
    }

    // A constant may hold any lane, but 0 holds none.
    [Theory]
    [InlineData("SMovB64", 193u, false)]      // -1
    [InlineData("SMovB64", 128u, true)]
    [InlineData("SOrB64", 193u, false)]
    [InlineData("SOrB64", 128u, true)]
    [InlineData("SCselectB64", 193u, false)]
    [InlineData("SCselectB64", 128u, true)]
    public void AMaskMadeOfAConstant_MayWakeAnyLane_UnlessItIsZero(string opcode, uint constant, bool free)
    {
        Narrow();
        Save(20);
        var write = Write(6);
        var value = new Gen5Operand(Gen5OperandKind.EncodedConstant, constant);
        Add(opcode == "SMovB64" ? Sop1(0, opcode, 22, value) : Sop2(0, opcode, 22, Gen5Operand.Scalar(20), value));
        Narrow(3);
        Write(5);
        Restore(22);
        Read(6);

        Assert.Equal(free, Unobserved(write, 6));
    }

    // EXEC covers the mask s[20:21] held before the instruction. One that also writes that pair, as a carry-out does,
    // puts another mask there, and the rule says nothing about its lanes.
    [Theory]
    [InlineData(24u, true)]
    [InlineData(20u, false)]
    public void AWriteThatReplacesTheCoveredMask_StaysGuarded(uint carry, bool free)
    {
        Narrow();
        Save(20);
        var write = Add(Vop3(0, "VAddCoU32", 6, Operand(1), Gen5Operand.Vector(2)) with
        {
            Control = new Gen5Vop3Control(0, 0, 0, false, 0, ScalarDestination: carry),
        });
        Narrow(3);
        Write(5);
        Restore(20);
        Read(6);

        Assert.Equal(free, Unobserved(write, 6));
    }

    // A compare that names its destination leaves VCC as it was.
    [Theory]
    [InlineData(false, 24u, true)]
    [InlineData(false, Vcc, false)]
    [InlineData(true, 24u, true)]
    [InlineData(true, Vcc, false)]
    public void ACompareIntoANamedPair_BoundsThatPairOnly(bool sdwa, uint restored, bool free)
    {
        Narrow();
        var write = Write(6);
        Add(Vopc(0, "VCmpLeU32", Operand(3), 2) with
        {
            Control = sdwa
                ? new Gen5SdwaControl(6, 0, 6, 6, false, false, 0, 0, 0, false, ScalarDestination: 24)
                : new Gen5Vop3Control(0, 0, 0, false, 0, ScalarDestination: 24),
        });
        Narrow(3);
        Write(5);
        Restore(restored);
        Read(6);

        Assert.Equal(free, Unobserved(write, 6));
    }

    // A compare writes 0 for a lane EXEC has off, so its mask wakes only lanes that ran it; the nested rules did
    // not know that. Under DPP it may keep a lane's old bit.
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void AComparesMask_HoldsRunningLanesOnly(bool dpp, bool free)
    {
        Narrow();
        var write = Write(6);
        var compare = Vopc(0, "VCmpLeU32", Operand(3), 2);
        Add(dpp ? compare with { Control = new Gen5DppControl(RowRor1, false, false, 0, 0, 0xF, 0xF) } : compare);
        Narrow(3);
        Write(5);
        Restore(Vcc);
        Read(6);

        Assert.Equal(free, Unobserved(write, 6));
    }

    // s22 keeps what the instruction leaves of the outer lanes and s24; the write then runs in s24 and s22 reads it.
    [Theory]
    [InlineData("SAndSaveexecB64", true)]
    [InlineData("SAndn2SaveexecB64", true)]
    [InlineData("SAndn1SaveexecB64", false)]   // the other branch: the lanes outside s24
    [InlineData("SOrSaveexecB64", false)]
    [InlineData("SXorSaveexecB64", false)]
    [InlineData("SOrn2SaveexecB64", false)]
    [InlineData("SNandSaveexecB64", false)]
    public void ASaveexec_LeavesLanesOfItsMaskOnly_WhenItMasksWithIt(string opcode, bool free)
    {
        Save(20);
        Narrow();
        Save(24);
        Restore(20);
        Add(Sop1(0, opcode, 28, Gen5Operand.Scalar(24)));
        Save(22);
        Restore(24);
        var write = Write(6);
        Restore(22);
        Read(6);

        Assert.Equal(free, Unobserved(write, 6));
    }

    // ---- The address layout ----

    [Theory]
    [InlineData("ImageLoad", 1u, false, 2)]
    [InlineData("ImageLoad", 5u, false, 3)]
    [InlineData("ImageLoadMip", 5u, false, 4)]
    [InlineData("ImageLoad", 6u, false, 3)]            // 2D MSAA: the sample index
    [InlineData("ImageLoad", 5u, true, 2)]
    [InlineData("ImageSampleLz", 1u, false, 2)]
    [InlineData("ImageSampleL", 3u, false, 4)]
    [InlineData("ImageSampleCLz", 5u, false, 4)]
    [InlineData("ImageSampleD", 1u, false, 6)]
    [InlineData("ImageSampleDG16", 1u, false, 4)]
    [InlineData("ImageSampleD", 2u, false, 9)]
    [InlineData("ImageSampleDG16", 0u, false, 3)]      // each direction's gradients fill whole dwords
    [InlineData("ImageSampleDG16", 2u, false, 7)]
    [InlineData("ImageSampleCBClO", 5u, false, 7)]
    [InlineData("ImageGather4CLzO", 1u, false, 4)]
    [InlineData("ImageGetResinfo", 5u, false, 1)]
    public void AddressDwords_FollowsTheOperandOrder(string opcode, uint dimension, bool a16, int dwords)
    {
        var image = new Gen5ImageControl(1, 4, [], 10, 40, 48, dimension, false, Glc: false, Slc: false, A16: a16, D16: false);
        Assert.Equal(dwords, Gen5ImageOpcodes.AddressDwords(opcode, image));
    }
}
