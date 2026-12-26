// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using SharpEmu.ShaderCompiler.Tests.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// ShaderProgramInfo.DeviceWritesOnlyThroughTables: a program whose only device stores go through device-descriptor tables
// the planner evaluates per dispatch. When a dispatch's tables add no written range (every V# empty), the Metal host then
// knows the stores were dropped instead of treating the dispatch as writing anywhere.
public sealed class DeviceWritesOnlyThroughTablesTests
{
    // A loop that runs no iteration for this dispatch adds no written range either: nothing is stored.
    [Fact]
    public void ALoopIndexedTableStoreIsOnlyThroughTables()
    {
        var plan = Extract(DeviceDescriptorTableTests.BinningProgram());
        Assert.NotEmpty(plan.DeviceDescriptorTables);
        Assert.True(plan.Info.WritesDeviceAddresses);
        Assert.True(ShaderProgramCache.DeviceWritesOnlyThroughTables(plan));
        var ranges = DeviceAddressRangePlanner.Evaluate(
            plan, Inputs([(uint)DeviceDescriptorTableTests.Table, 0], DeviceDescriptorTableTests.TableMemory(0).Read));
        Assert.DoesNotContain(ranges, range => range.Written);
    }

    // A loop the guard does not bound leaves its stores unplanned: those can land anywhere.
    [Fact]
    public void UnplannedTableStoresAreNot()
    {
        var plan = Extract(DeviceDescriptorTableTests.BinningProgram(guardRegister: 7));
        Assert.True(plan.UnplannedDeviceDescriptorWrites);
        Assert.False(ShaderProgramCache.DeviceWritesOnlyThroughTables(plan));
    }

    // A store through a flat address handle is not a table store.
    [Fact]
    public void AnAddressHandleStoreIsNot()
    {
        var plan = Extract(Program(
            ScalarLoad(0, 0, 10, 2),
            Vop1(8, "VMovB32", 0, Operand(0)),
            GlobalAccess(12, "GlobalStoreDword", 10),
            EndProgram(20)), userDataCount: 4);
        Assert.True(plan.Info.WritesDeviceAddresses);
        Assert.False(ShaderProgramCache.DeviceWritesOnlyThroughTables(plan));
    }

    // A table whose V# is empty adds no written range for the dispatch: the stores are dropped, as the hardware drops them.
    [Fact]
    public void AnEmptyDirectVSharpAddsNoWrittenRange()
    {
        var plan = Extract(Program(
            Sop2(0, "SMulI32", 12, Gen5Operand.Scalar(2), Operand(32)),
            ScalarLoad(4, 0, destination: 4, count: 4, dynamicOffsetRegister: 12),
            BufferStore(12, 4),
            EndProgram(20)));
        if (plan.DeviceDescriptorTables.Count == 0)
        {
            Assert.False(plan.Info.WritesDeviceAddresses);
            return;
        }

        Assert.True(ShaderProgramCache.DeviceWritesOnlyThroughTables(plan));
        var memory = DeviceDescriptorTableTests.TableMemory(0);
        // User data word 2 = 3 selects the fourth 32-byte slot: zeros, an empty V#.
        var ranges = DeviceAddressRangePlanner.Evaluate(plan, Inputs([(uint)DeviceDescriptorTableTests.Table, 0, 3], memory.Read));
        Assert.DoesNotContain(ranges, range => range.Written);
    }
}
