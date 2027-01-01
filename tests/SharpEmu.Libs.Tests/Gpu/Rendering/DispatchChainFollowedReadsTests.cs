// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.Libs.Tests.Gpu.Rendering.RenderExecutorFixtures;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

/// <summary>
/// Marked dispatches of two programs that take turns, each over buffers of its own and a list of objects it walks through
/// pointers (DispatchChain.FollowedReads.cs, SHARPEMU_DISPATCH_OVERLAP_FOLLOW): beside each other while what one writes is
/// none of what another reads, a pointer on the way included, and in order as soon as it is or cannot be told.
/// </summary>
[Collection(SchedulingStateCollection.Name)]
public sealed class DispatchChainFollowedReadsTests : IDisposable
{
    // The outputs behind the tables: inside the 16 MiB the planner gives a table pointer, whose offset it does not bound.
    private const ulong Tables = RecordingRenderHost.MemoryBase + 0x70_0000;
    private const ulong Objects = RecordingRenderHost.MemoryBase + 0x71_0000;
    private const ulong Buffers = RecordingRenderHost.MemoryBase + 0x72_0000;
    private const ulong Outputs = RecordingRenderHost.MemoryBase + 0x73_0000;
    private static readonly ShaderResourcePlan Plan = Extract(Walker(), userDataCount: 2);

    private readonly RecordingRenderHost _host;
    private readonly FakePipelineProvider _pipelines = new();
    private readonly RenderExecutor _executor;
    private readonly FatalScope _fatal = new();
    private readonly int _saved = LiveSwitches.OverlapFollowedReads.Value;
    private ulong _submit;

    public DispatchChainFollowedReadsTests()
    {
        _host = new RecordingRenderHost { DeferBarriers = true };
        _executor = new RenderExecutor(_host, _pipelines);
        LiveSwitches.OverlapFollowedReads.SetNow(1);
        // Eight objects with a V# each, and a table for each of eight dispatches that lists two of them.
        for (var index = 0u; index < 8; index++)
        {
            Put(Objects + (index * 0x100) + 0x88, Low(Buffers) + (index * 0x100), 1u | (16u << 16), 16, 0);
            Put(Tables + (index * 0x100) + 0x10, 2);
            List(index, 0, index);
            List(index, 1, (index + 1) % 8);
        }

        _ = DispatchChainTally.TakeOverlapReport();
    }

    public void Dispose()
    {
        LiveSwitches.OverlapFollowedReads.SetNow(_saved);
        _fatal.Dispose();
    }

    private void Put(ulong address, params uint[] words)
    {
        var bytes = new byte[words.Length * sizeof(uint)];
        for (var index = 0; index < words.Length; index++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(index * sizeof(uint)), words[index]);
        }

        _host.WriteGuest(address, bytes);
    }

    private static uint Low(ulong address) => unchecked((uint)address);

    private void List(uint table, uint slot, uint item) =>
        Put(Tables + (table * 0x100) + 0x18 + (slot * 8), Low(Objects) + (item * 0x100), 1);

    // for (s3 = 0; s3 < [table + 0x10]; s3++) { object = [table + 0x18 + s3 * 8]; load from the V# at object + 0x88; }
    private static Gen5ShaderProgram Walker() => Program(
        MoveScalar(0, 3, 0),
        ScalarLoad(4, 0, destination: 10, immediateOffset: 0x10),
        Sopc(12, "SCmpLtU32", Gen5Operand.Scalar(3), Gen5Operand.Scalar(10)),
        Branch(16, "SCbranchScc0", 9),
        Sop2(20, "SLshl3AddU32", 12, Gen5Operand.Scalar(3), Operand(0x18)),
        ScalarLoad(24, 0, destination: 14, count: 2, dynamicOffsetRegister: 12),
        ScalarLoad(32, 14, destination: 4, count: 4, immediateOffset: 0x88),
        ScalarBufferLoad(40, 4, destination: 20),
        Sop2(48, "SAddU32", 3, Gen5Operand.Scalar(3), Operand(1)),
        Branch(52, "SBranch", -13),
        EndProgram(56));

    private static uint[] Output(uint index) => BufferDescriptor(Outputs + (index * 0x100), 4, 64);

    // One dispatch of a program over a table, writing one buffer.
    private void Dispatch(ulong hash, uint table, uint[] output)
    {
        uint[] userData = [Low(Tables) + (table * 0x100), (uint)(Tables >> 32)];
        var program = new ShaderProgramInfo
        {
            Stage = ShaderStageKind.Compute,
            Hash = hash,
            Plan = Plan,
            Buffers = [new BufferResourceInfo(false, true, false, false, false, 4)],
            UserDataCount = 2,
            UsesDeviceAddresses = true,
            DeviceAddressReadsBounded = Plan.DeviceAddressReadsBounded,
            Bindings = new BindingLayout { UsesFlattenedTable = true },
        };
        _pipelines.Compute = ComputeProgram(new ShaderStageResources(program, new ResourceSnapshot
        {
            Buffers = [output],
            UserData = userData,
            DeviceAddressRanges = DeviceAddressRangePlanner.Evaluate(Plan, Inputs(userData, Word)),
        }));
        _executor.Dispatch(++_submit, Banks(), 1, 1, 1, 0x41 | RenderExecutor.DispatchMayOverlapBit);
    }

    private bool Word(ulong address, out uint word)
    {
        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        var read = _host.GuestMemory.TryRead(address, bytes);
        word = BinaryPrimitives.ReadUInt32LittleEndian(bytes);
        return read;
    }

    private void TakeTurns(uint count)
    {
        for (var index = 0u; index < count; index++)
        {
            Dispatch(0xA + (index & 1), index, Output(index));
        }
    }

    [Theory]
    [InlineData(1, true)]
    [InlineData(0, false)]
    [InlineData(2, false)]
    public void ProgramsThatWalkListsRunBesideEachOtherWhileTheirBuffersAreApart(int mode, bool overlaps)
    {
        LiveSwitches.OverlapFollowedReads.SetNow(mode);
        TakeTurns(6);

        Assert.Equal([true, overlaps, overlaps, overlaps, overlaps, overlaps], _host.DispatchOverlaps);
        var report = DispatchChainTally.TakeOverlapReport();
        Assert.Contains(mode == 1 ? "unknown:0]" : "unknown:5]", report);
        Assert.Contains(mode == 0 ? "followed_reads=[resolved:0,refused:0," : "followed_reads=[resolved:6,refused:0,", report);
        // Verify orders as the switch off does, and says what the rule would have done.
        Assert.Contains(mode == 2 ? "apart:5,meet:0,changed:0,looked:5,dropped:0]" : "apart:0,meet:0,changed:0,looked:0,dropped:0]", report);
    }

    public enum Meeting
    {
        BufferBefore,
        BufferAfter,
        PointerAfter,
        DescriptorBefore,
        ListAfter,
    }

    // One of the two writes what the other reads: a buffer of its list, the V# that names it, the pointer, on either side.
    [Theory]
    [InlineData(Meeting.BufferBefore)]
    [InlineData(Meeting.BufferAfter)]
    [InlineData(Meeting.PointerAfter)]
    [InlineData(Meeting.DescriptorBefore)]
    [InlineData(Meeting.ListAfter)]
    public void AWriteOfWhatTheListReachesIsOrdered(Meeting meeting)
    {
        var (first, second) = meeting switch
        {
            Meeting.BufferBefore => (BufferDescriptor(Buffers + 0x100, 4, 4), Output(1)), // Object 1's buffer, listed by table 1.
            Meeting.BufferAfter => (Output(0), BufferDescriptor(Buffers + 0xF0, 4, 4)), // The end of object 0's, listed by table 0.
            Meeting.PointerAfter => (Output(0), BufferDescriptor(Objects + 0x88, 4, 4)),
            Meeting.DescriptorBefore => (BufferDescriptor(Objects + 0x288, 4, 4), Output(1)), // Object 2, listed by table 1.
            _ => (Output(0), BufferDescriptor(Tables + 0x20, 4, 2)),
        };
        Dispatch(0xA, 0, first);
        Dispatch(0xB, 1, second);
        Assert.Equal([true, false], _host.DispatchOverlaps);
    }

    // A pointer the GPU has yet to write says nothing yet.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void AWordTheGpuHasYetToWriteLeavesTheOrder(int mode)
    {
        LiveSwitches.OverlapFollowedReads.SetNow(mode);
        _host.NotLandedYet = static address => address is >= Tables + 0x200 and < Tables + 0x240;
        TakeTurns(4);

        // The third cannot be told, so it is ordered, and so is the one behind it.
        Assert.Equal(mode == 1 ? [true, true, false, false] : new[] { true, false, false, false }, _host.DispatchOverlaps);
        Assert.Contains("resolved:3,refused:1,", DispatchChainTally.TakeOverlapReport());
    }

    // Verify looks at the pointers again once a dispatch's own output has landed.
    [Fact]
    public void VerifyTellsAPointerThatWasAnotherOneWhenTheDispatchRan()
    {
        LiveSwitches.OverlapFollowedReads.SetNow(2);
        var landed = false;
        _host.NotLandedYet = address => !landed && address is >= Outputs and < Outputs + 0x1000;
        TakeTurns(2);
        List(table: 0, slot: 1, item: 5);
        TakeTurns(2);
        Assert.Contains("changed:0,looked:0,dropped:0]", DispatchChainTally.TakeOverlapReport());
        landed = true;
        TakeTurns(1);
        // The first of the four walked the list as it was before.
        Assert.Contains("changed:1,looked:4,dropped:0]", DispatchChainTally.TakeOverlapReport());
    }

    // The last dispatches before verify goes off are left: their memory is another list's when it comes back.
    [Fact]
    public void WhatIsLeftWhenVerifyGoesOffIsNotLookedAtLater()
    {
        LiveSwitches.OverlapFollowedReads.SetNow(2);
        TakeTurns(3);
        LiveSwitches.OverlapFollowedReads.SetNow(1);
        TakeTurns(1);
        List(table: 2, slot: 0, item: 7);
        LiveSwitches.OverlapFollowedReads.SetNow(2);
        TakeTurns(2);
        Assert.Contains("changed:0,looked:3,dropped:1]", DispatchChainTally.TakeOverlapReport());
    }

    // Outputs that never count as landed, for another write of the same bytes is always under way.
    [Fact]
    public void AnAuditThatCannotBeMadeIsCountedAsDropped()
    {
        LiveSwitches.OverlapFollowedReads.SetNow(2);
        _host.NotLandedYet = static address => address is >= Outputs and < Outputs + 0x100;
        for (var round = 0; round < 260; round++) TakeTurns(4);
        var report = DispatchChainTally.TakeOverlapReport();
        Assert.Matches("changed:0,looked:[0-9]+,dropped:[1-9][0-9]*]", report);
    }

    [Fact]
    public void WordsAreReadALineAtATimeAndAloneWhereTheLineCannotBe()
    {
        var asked = new List<(ulong, int)>();
        var words = new LandedWords((address, destination) =>
        {
            asked.Add((address, destination.Length));
            if (address + (ulong)destination.Length > 0x1050) return false;
            for (var at = 0; at < destination.Length; at += 4) BinaryPrimitives.WriteUInt32LittleEndian(destination[at..], (uint)address + (uint)at);
            return true;
        });
        Assert.True(words.Read(0x1008, out var first));
        Assert.True(words.Read(0x103C, out var second));
        Assert.True(words.Read(0x1044, out var third));
        Assert.False(words.Read(0x1050, out _));
        Assert.Equal((0x1008u, 0x103Cu, 0x1044u), (first, second, third));
        Assert.Equal([(0x1000, 64), (0x1040, 64), (0x1044, 4), (0x1040, 64), (0x1050, 4)], asked);
        Assert.Equal([(0x1008, 0x1008u), (0x103C, 0x103Cu)], words.Used());
    }
}
