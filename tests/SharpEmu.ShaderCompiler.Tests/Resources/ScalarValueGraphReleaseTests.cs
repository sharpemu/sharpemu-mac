// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

public sealed class ScalarValueGraphReleaseTests
{
    // A buffer whose descriptor is loaded through the pointer in s0 and s1.
    private static ShaderResourcePlan Plan() => ShaderResourcePlan.Extract(
        Program(ScalarLoad(0, 0, 4, 4), BufferLoad(8, 4), EndProgram(16)), ShaderStage.Compute, Hash, 0, 2);

    [Fact]
    public void ReleasingKeepsTheLoadsThroughUserDataAndTheCount()
    {
        var graph = Plan().Graph;
        var count = graph.Values.Count;
        var loads = graph.Values.Where(static value =>
            value.Kind is ScalarValueKind.ScalarAddressWord or ScalarValueKind.ScalarBufferWord &&
            value.Operands[0].Operands[0].Kind == ScalarValueKind.UserData).ToArray();
        Assert.NotEmpty(loads);
        Assert.Equal(loads, graph.UserDataLoads);

        graph.ReleasePlanningTables();
        graph.ReleasePlanningTables();

        Assert.Equal(loads, graph.UserDataLoads);
        Assert.Equal(count, graph.ValueCount);
        Assert.True(graph.Equivalent(loads[0], loads[0]));
        Assert.Same(loads[0], graph.ResolveInvariantPhi(loads[0]));
    }

    [Fact]
    public void AReleasedGraphTakesNoMoreValues()
    {
        var graph = Plan().Graph;
        graph.ReleasePlanningTables();

        Assert.Throws<InvalidOperationException>(() => graph.Values);
        Assert.Throws<InvalidOperationException>(() => graph.Constant(1u));
        Assert.Throws<InvalidOperationException>(() => graph.Undefined(ScalarValueType.U32));
    }

    [Fact]
    public void AValueThatOnlyTheGraphListedIsCollected()
    {
        var graph = Plan().Graph;
        var value = AddUnusedValue(graph);
        GC.Collect();
        Assert.True(value.IsAlive);

        graph.ReleasePlanningTables();
        GC.Collect();
        Assert.False(value.IsAlive);
        GC.KeepAlive(graph);
    }

    [Fact]
    public void TheAccessesAndPerInstructionTablesGoWithThePlanningTables()
    {
        var graph = Plan().Graph;
        var tables = Tables(graph);

        graph.ReleasePlanningTables();
        GC.Collect();

        Assert.All(tables, static table => Assert.False(table.IsAlive));
        Assert.Throws<InvalidOperationException>(() => graph.Accesses);
        Assert.Throws<InvalidOperationException>(() => graph.BranchConditions);
        Assert.Throws<InvalidOperationException>(() => graph.CallRecordArguments);
        Assert.Throws<InvalidOperationException>(() => graph.ConditionalMaskResults);
        Assert.Throws<InvalidOperationException>(() => graph.UnsignedMedianSources);
        GC.KeepAlive(graph);
    }

    // Not the access table: the plan keeps the one its own accesses use.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference[] Tables(ScalarValueGraph graph) =>
        [new(graph.BranchConditions), new(graph.CallRecordArguments), new(graph.ConditionalMaskResults), new(graph.UnsignedMedianSources)];

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference AddUnusedValue(ScalarValueGraph graph) => new(graph.Constant(0x1234_5678u));
}
