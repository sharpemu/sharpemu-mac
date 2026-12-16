// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using static SharpEmu.ShaderCompiler.Tests.Resources.ResourceTestProgram;

namespace SharpEmu.ShaderCompiler.Tests.Resources;

[Collection("ScalarValueAllocation")]
public sealed class ScalarValueInterningTests
{
    private static ScalarValueGraph Graph() => ScalarValueGraph.Build(Program(EndProgram(0)), 0, 0);

    [Fact]
    public void IdentityIncludesTypesOriginsAndOperandOrder()
    {
        var graph = Graph();
        Assert.NotSame(graph.Constant(1u), graph.Constant(1ul));
        Assert.NotSame(graph.Constant(1u), graph.Constant(true));
        var left = graph.UserData(0);
        var right = graph.UserData(1);
        var pair = graph.Handle(ScalarValueKind.AddressHandle, left, right);
        Assert.Same(pair, graph.Handle(ScalarValueKind.AddressHandle, left, right));
        Assert.NotSame(pair, graph.Handle(ScalarValueKind.AddressHandle, right, left));
        Assert.NotSame(pair, graph.Handle(ScalarValueKind.BufferHandle, left, right));
        Assert.NotSame(graph.MemoryRead(ScalarValueKind.ScalarAddressWord, pair, left, 0),
            graph.MemoryRead(ScalarValueKind.ScalarAddressWord, pair, left, 1));

        graph.BuilderInstruction = default;
        var unknown = graph.Undefined(ScalarValueType.U32);
        graph.BuilderInstruction = (0, "unknown");
        var atZero = graph.Undefined(ScalarValueType.U32);
        Assert.NotSame(unknown, atZero);
        graph.BuilderInstruction = (4, "unknown");
        Assert.NotSame(atZero, graph.Undefined(ScalarValueType.U32));
        graph.BuilderInstruction = (0, "unknown");
        Assert.Same(atZero, graph.Undefined(ScalarValueType.U32));
        Assert.NotSame(graph.FindLowestSetBit(left, 0), graph.FindLowestSetBit(left, 4));
        Assert.NotSame(graph.FindLowestSetBit(left, 0),
            graph.Operation(ScalarOperation.FindLowestBit32, ScalarValueType.U32, left));
    }

    [Fact]
    public void RetainedOperandsAreIndependentOfCallerScratch()
    {
        var graph = Graph();
        var operands = Enumerable.Range(0, 12).Select(i => graph.UserData((uint)i)).ToArray();
        var saved = operands.ToArray();
        var handle = graph.Handle(ScalarValueKind.ImageHandle, operands);
        operands[11] = graph.Constant(99u);
        Assert.Same(handle, graph.Handle(ScalarValueKind.ImageHandle, saved));
        Assert.NotSame(handle, graph.Handle(ScalarValueKind.ImageHandle, operands));
        Assert.Same(saved[11], handle.Operands[11]);
    }

    [Fact]
    public void RepeatedLookupsAndFoldedOperationsAllocateNothing()
    {
        var graph = Graph();
        void Lookup()
        {
            var left = graph.UserData(0);
            var right = graph.Constant(12u);
            var sum = graph.Operation(ScalarOperation.IAdd32, ScalarValueType.U32, left, right);
            var address = graph.Handle(ScalarValueKind.AddressHandle, sum, graph.Constant(0u));
            _ = graph.MemoryRead(ScalarValueKind.ScalarAddressWord, address, right, 7);
            _ = graph.Operation(ScalarOperation.And32, ScalarValueType.U32, sum, graph.Constant(0u));
        }
        for (var i = 0; i < 1000; i++) Lookup();
        // Collection can charge unused thread allocation space to the byte counter. A collection during the region
        // (another thread of the test process induced it or used up the budget) says nothing about the lookups: the
        // measurement is taken again.
        const int attempts = 5;
        for (var attempt = 1; ; attempt++)
        {
            EndNoGcRegion();
            Assert.True(GC.TryStartNoGCRegion(64 * 1024 * 1024), "The allocation measurement could not start.");
            try
            {
                var bytes = GC.GetAllocatedBytesForCurrentThread();
                for (var i = 0; i < 10000; i++) Lookup();
                bytes = GC.GetAllocatedBytesForCurrentThread() - bytes;
                if (GCSettings.LatencyMode == GCLatencyMode.NoGCRegion)
                {
                    Assert.Equal(0, bytes);
                    return;
                }

                Assert.True(attempt < attempts,
                    $"Collection invalidated the allocation measurement in each of {attempts} attempts.");
            }
            finally
            {
                EndNoGcRegion();
            }
        }
    }

    private static void EndNoGcRegion()
    {
        try
        {
            GC.EndNoGCRegion();
        }
        catch (InvalidOperationException)
        {
            // No region is open, or a collection already ended it.
        }
    }
}

[CollectionDefinition("ScalarValueAllocation", DisableParallelization = true)]
public sealed class ScalarValueAllocationCollection;
