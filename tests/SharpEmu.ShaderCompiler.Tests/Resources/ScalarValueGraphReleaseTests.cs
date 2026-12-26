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

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference AddUnusedValue(ScalarValueGraph graph) => new(graph.Constant(0x1234_5678u));
}
