// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.Libs.Tests.Gpu.Buffers;

/// <summary>What a host binds for a pointer with a run-time offset: the bytes the proofs of the address windows leave.</summary>
public sealed class DeviceAddressBandsTests
{
    private const ulong AddressSpace = 1ul << 40;
    private readonly List<(ulong, ulong)> _windows = [];
    private readonly List<DeviceAddressBands.Entry> _entries = [];

    private static ShaderProgramInfo Module(ShaderResourcePlan plan, uint[]? registers = null, bool writes = false) =>
        new() { Stage = ShaderStageKind.Compute, Plan = plan, UserDataCount = 64, WritesDeviceAddresses = writes,
            Bindings = new() { UsesFlattenedTable = registers is null, UserDataRegisters = registers ?? [] },
            DeviceAddressReadsWindowed = plan.DeviceAddressReadsWindowed, DeviceAddressWindowBytes = plan.DeviceAddressWindowBytes };

    // s30 = *(s[0:1] + s4 * s5)
    private static ShaderResourcePlan ScaledLoad() => Extract(Program(Sop2(0, "SMulI32", 18, Gen5Operand.Scalar(4), Gen5Operand.Scalar(5)),
        ScalarLoad(4, 0, 30, dynamicOffsetRegister: 18), EndProgram(12)));

    [Fact]
    public void AnOffsetFromUserDataBindsTheWordItReads()
    {
        var plan = ScaledLoad();
        uint[] registers = [0, 1, 4, 5];
        const ulong pointer = 0x2_0000_4000;
        const uint offset = 0x300_0000;
        uint[] data = [0x4000, 2, 0x100, 0x3_0000];
        var ranges = DeviceAddressRangePlanner.Evaluate(plan, Inputs([0x4000, 2]));
        Assert.True(DeviceAddressBands.IsWide(Assert.Single(ranges)));

        Assert.True(DeviceAddressBands.TryNarrow(Module(plan, registers), ranges, data, [], AddressSpace, _windows, _entries));
        var entry = Assert.Single(_entries);
        Assert.True(entry.Band);
        Assert.True(entry.Range is { Planned: true, Written: false });
        Assert.True(entry.Range.Base <= pointer + offset && entry.Range.Base + entry.Range.Size >= pointer + offset + 4);
        Assert.True(entry.Range.Size <= 16);

        // Another pointer than the one the range was evaluated from, a program that stores by address: the range stays.
        Assert.False(DeviceAddressBands.TryNarrow(Module(plan, registers), ranges, [0x4010, 2, 0x100, 0x3_0000], [], AddressSpace, _windows, _entries));
        Assert.False(DeviceAddressBands.TryNarrow(Module(plan, registers, writes: true), ranges, data, [], AddressSpace, _windows, _entries));
        // Past the address space nothing is mapped: nothing to bind.
        Assert.True(DeviceAddressBands.TryNarrow(Module(plan, registers), ranges, data, [], pointer, _windows, _entries));
        Assert.Empty(_entries);
    }

    // Two loads of neighbouring words are one range to bind and to compare, one further on is its own.
    [Theory]
    [InlineData(4, 1)]
    [InlineData(0x1000, 2)]
    public void BandsThatMeetAreOne(int distance, int bands)
    {
        var plan = Extract(Program(Sop2(0, "SMulI32", 18, Gen5Operand.Scalar(4), Gen5Operand.Scalar(5)),
            ScalarLoad(4, 0, 30, dynamicOffsetRegister: 18), ScalarLoad(12, 0, 31, immediateOffset: distance, dynamicOffsetRegister: 18), EndProgram(20)));
        const ulong read = 0x2_0000_4000 + 0x300_0000;
        var ranges = DeviceAddressRangePlanner.Evaluate(plan, Inputs([0x4000, 2]));

        Assert.True(DeviceAddressBands.TryNarrow(Module(plan, [0, 1, 4, 5]), ranges, [0x4000, 2, 0x100, 0x3_0000], [], AddressSpace, _windows, _entries));
        Assert.Equal(bands, _entries.Count);
        foreach (var word in new[] { read, read + (ulong)distance })
        {
            Assert.Contains(_entries, entry => entry.Range.Base <= word && entry.Range.Base + entry.Range.Size >= word + 4);
        }

        Assert.True(_entries.Aggregate(0UL, static (sum, entry) => sum + entry.Range.Size) <= 32);
    }

    // The words the host binds first in the stage's shader data are the snapshot's user data, so the bands are known before
    // anything is bound: to the pass that lands the stores under them and to the check that orders the dispatches.
    [Fact]
    public void TheSnapshotGivesTheBandsOfTheShaderDataTheHostBinds()
    {
        var plan = ScaledLoad();
        var program = Module(plan, [0, 1, 4, 5]);
        var ranges = DeviceAddressRangePlanner.Evaluate(plan, Inputs([0x4000, 2]));
        ResourceSnapshot Snapshot(params uint[] userData) => new() { UserData = userData, DeviceAddressRanges = ranges };
        Assert.True(DeviceAddressBands.TryNarrow(program, ranges, [0x4000, 2, 0x100, 0x3_0000], [], AddressSpace, _windows, _entries));
        var bound = _entries.ToArray();

        Assert.True(DeviceAddressBands.TryNarrow(program, Snapshot(0x4000, 2, 0xAAAA, 0xBBBB, 0x100, 0x3_0000), AddressSpace, _windows, _entries));
        Assert.Equal(bound, _entries);
        // A word the snapshot does not hold, no wide range, the switch: the ranges as they are.
        Assert.False(DeviceAddressBands.TryNarrow(program, Snapshot(0x4000, 2, 0xAAAA, 0xBBBB, 0x100), AddressSpace, _windows, _entries));
        Assert.False(DeviceAddressBands.TryNarrow(program, new ResourceSnapshot
        {
            UserData = [0x4000, 2, 0, 0, 0x100, 0x3_0000], DeviceAddressRanges = [ranges[0] with { Size = 64 }],
        }, AddressSpace, _windows, _entries));
        Assert.Empty(_entries);
    }

    // What the 16 MiB of a pointer nothing bounds leave out: the rest of the window its reads stay in, or every address.
    [Fact]
    public void TheTailOfARangeCutAtTheCapIsTheRestOfItsWindow()
    {
        const ulong pointer = 0x2_0000_4000;
        var plan = ScaledLoad();
        Assert.True(plan.DeviceAddressWindowBytes >= 1UL << 32);
        var cut = new DeviceAddressRange(0, pointer, DeviceAddressRangePlanner.MaxRangeBytes, Planned: true, Written: false);
        Assert.True(DeviceAddressBands.TryGetTail(Module(plan), cut, out var tail));
        Assert.Equal((pointer + DeviceAddressRangePlanner.MaxRangeBytes, pointer + plan.DeviceAddressWindowBytes), (tail.Address, tail.End));

        // Read through no window, or written: anywhere.
        var unwindowed = new ShaderProgramInfo { Stage = ShaderStageKind.Compute, UsesDeviceAddresses = true };
        Assert.True(DeviceAddressBands.TryGetTail(unwindowed, cut, out tail));
        Assert.Equal((0UL, ulong.MaxValue), (tail.Address, tail.End));
        Assert.True(DeviceAddressBands.TryGetTail(Module(plan), cut with { Written = true }, out tail));
        Assert.Equal((0UL, ulong.MaxValue), (tail.Address, tail.End));

        // All the handle reaches: a shorter range, and one the plan bounds however long.
        Assert.False(DeviceAddressBands.TryGetTail(Module(plan), cut with { Size = 0x1000 }, out _));
        var bounded = Extract(Program(Vop1(0, "VMovB32", 1, Gen5Operand.Source(128)),
            GlobalMemory(4, "GlobalLoadDword", 0, 1, 30, 0, 8, dwords: 1), EndProgram(12)));
        Assert.True(Assert.Single(bounded.DeviceAddressRanges).Bounded);
        Assert.False(DeviceAddressBands.TryGetTail(Module(bounded), cut, out _));
    }

    [Fact]
    public void AHandleWithoutAProofKeepsItsRangeBesideOneWithBands()
    {
        static Gen5ShaderInstruction Load(uint pc, uint address, uint index) =>
            GlobalMemory(pc, "GlobalLoadDwordx2", address, index, 30, 0, -4, dwords: 2);
        var plan = Extract(Program(ScalarLoad(0, 2, 18, count: 4), Load(8, 18, 1), ReadFirstLane(16, 9, 4),
            Sop2(20, "SLshlB32", 106, Gen5Operand.Scalar(9), Gen5Operand.Source(141)),
            ScalarLoad(24, 18, 40, count: 4, immediateOffset: 7, dynamicOffsetRegister: 106),
            Vop3(32, "VCndmaskB32", 4, Gen5Operand.Source(128), Gen5Operand.Source(193), Gen5Operand.Scalar(6)),
            Vop2(40, "VLshlrevB32", 7, Gen5Operand.Source(132), Gen5Operand.Vector(4)), Load(44, 20, 7), EndProgram(52)));
        var table = new uint[plan.TableReads.Count];
        var ranges = plan.DeviceAddressRanges.Select(handle =>
        {
            table[handle.BaseLow.Payload] = 0x2000u + (handle.Handle * 0x1000u);
            table[handle.BaseHigh.Payload] = 2;
            var start = (ulong)(0x2_0000_0000L + table[handle.BaseLow.Payload] + Math.Min(0, handle.FirstByte));
            return new DeviceAddressRange(handle.Handle, start, DeviceAddressRangePlanner.MaxRangeBytes, true, false);
        }).ToArray();
        Assert.Equal(2, ranges.Length);

        Assert.True(DeviceAddressBands.TryNarrow(Module(plan), ranges, [], table, AddressSpace, _windows, _entries));
        var second = ranges[1].Base;
        Assert.Equal([(ranges[0].Base, DeviceAddressRangePlanner.MaxRangeBytes, false), (second, 8, true), (second + 0xFFFF_FFF0, 8, true)],
            _entries.Select(static entry => (entry.Range.Base, entry.Range.Size, entry.Band)));
    }
}
