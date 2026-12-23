// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal;

// The clip position of a vertex program that fetches it.
//
// Many engines draw their full-screen passes from a small vertex buffer: the program fetches a
// position and scales it, by plain numbers (x * 2 - 1) or by a target size out of a constant
// buffer. The evaluator that finds positions made from the vertex index alone
// (Gen5MslTranslator.ConstantPosition.cs) runs such a program too, with each float attribute and
// each constant-buffer dword standing for itself: float arithmetic on them is written down
// instead of performed (Gen5MslVertexPosition), and a host evaluates it with the draw's data.
//
// The same limits apply: straight-line programs, EXEC known at the export, and a value made any
// other way is unknown. A program whose position needs more than Gen5MslVertexPosition.MaxNodes
// values - a mesh under a matrix - is not described.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        /// <summary>How the program makes its clip position out of attributes and constants;
        /// null when it does it any other way.</summary>
        private Gen5MslVertexPosition? DescribeFetchedPosition()
        {
            if (_vertexInputsByPc.Count == 0)
            {
                return null;
            }

            var graph = new PositionGraph(_vertexInputsByPc, _request.Memory);
            if (!TryRunPosition(_request.Program.Instructions, vertex: null, graph, out var exported))
            {
                return null;
            }

            Span<int> components = stackalloc int[4];
            for (var component = 0; component < 4; component++)
            {
                components[component] = graph.NodeOf(exported[component]);
                if (components[component] < 0)
                {
                    return null;
                }
            }

            var description = graph.Describe(components[0], components[1], components[2], components[3], _request.ClipSpace);
            return description.Nodes.Count <= Gen5MslVertexPosition.MaxNodes ? description : null;
        }

        /// <summary>The values a run of the program makes out of its inputs, each written once.</summary>
        private sealed class PositionGraph(
            IReadOnlyDictionary<uint, ShaderVertexInput> vertexInputs,
            MemoryAccessTable memory)
        {
            private readonly List<Gen5MslVertexPosition.Node> _nodes = [];
            private readonly Dictionary<Gen5MslVertexPosition.Node, int> _indices = [];

            public Gen5MslVertexPosition Describe(int x, int y, int z, int w, ShaderClipSpaceTransform clip)
            {
                // Values the position does not use (texture coordinates made the same way) are left out.
                var used = new bool[_nodes.Count];
                used[x] = used[y] = used[z] = used[w] = true;
                for (var index = _nodes.Count - 1; index >= 0; index--)
                {
                    if (used[index])
                    {
                        var node = _nodes[index];
                        var operands = Gen5MslVertexPosition.OperandsOf(node.Operation);
                        if (operands > 0) used[node.A] = true;
                        if (operands > 1) used[node.B] = true;
                        if (operands > 2) used[node.C] = true;
                    }
                }

                var moved = new int[_nodes.Count];
                var kept = new List<Gen5MslVertexPosition.Node>();
                for (var index = 0; index < _nodes.Count; index++)
                {
                    if (!used[index])
                    {
                        continue;
                    }

                    var node = _nodes[index];
                    var operands = Gen5MslVertexPosition.OperandsOf(node.Operation);
                    moved[index] = kept.Count;
                    kept.Add(node with
                    {
                        A = operands > 0 ? (uint)moved[node.A] : node.A,
                        B = operands > 1 ? (uint)moved[node.B] : node.B,
                        C = operands > 2 ? (uint)moved[node.C] : node.C,
                    });
                }

                return new Gen5MslVertexPosition(kept, moved[x], moved[y], moved[z], moved[w], clip);
            }

            /// <summary>The node of a whole known dword or of one a node makes; -1 for any other.</summary>
            public int NodeOf(KnownBits value) =>
                value.Node != 0 ? value.Node - 1
                : value.IsConstant ? Add(new Gen5MslVertexPosition.Node(Gen5MslVertexPosition.Operation.Constant, value.Value))
                : -1;

            public KnownBits Combine(Gen5MslVertexPosition.Operation operation, KnownBits a, KnownBits b, KnownBits c)
            {
                var operands = Gen5MslVertexPosition.OperandsOf(operation);
                var first = NodeOf(a);
                var second = operands > 1 ? NodeOf(b) : 0;
                var third = operands > 2 ? NodeOf(c) : 0;
                return first < 0 || second < 0 || third < 0
                    ? KnownBits.Unknown
                    : Value(new Gen5MslVertexPosition.Node(operation, (uint)first, (uint)second, (uint)third));
            }

            /// <summary>Takes a vertex attribute fetch or a constant-buffer load whose every
            /// destination it can name; false leaves the instruction to the caller.</summary>
            public bool TryLoad(Gen5ShaderInstruction instruction, KnownBits[] scalars, KnownBits[] vectors)
            {
                switch (instruction.Control)
                {
                    case Gen5BufferMemoryControl fetch when vertexInputs.TryGetValue(instruction.Pc, out var input):
                        return TryFetch(fetch, input, scalars, vectors);
                    case Gen5ScalarMemoryControl load:
                        return TryLoadScalars(instruction, load, scalars);
                    default:
                        return false;
                }
            }

            // As TryEmitVertexInputFetch: the destination select picks a component, zero or one.
            private bool TryFetch(
                Gen5BufferMemoryControl fetch, ShaderVertexInput input, KnownBits[] scalars, KnownBits[] vectors)
            {
                if (input.PerInstance || input.NumberFormat is 4u or 5u || fetch.DwordCount is 0 or > 4 ||
                    scalars[ExecLoRegister].Bit0 != true || fetch.VectorData + fetch.DwordCount > VectorRegisterFileCount)
                {
                    return false;
                }

                Span<KnownBits> values = stackalloc KnownBits[4];
                for (uint component = 0; component < fetch.DwordCount; component++)
                {
                    var selector = (input.DestinationSelect >> (int)(component * 3)) & 0x7u;
                    if (selector is not (0 or 1 or >= 4 and <= 7) || (selector >= 4 && selector - 4 >= input.ComponentCount))
                    {
                        return false;
                    }

                    values[(int)component] = selector switch
                    {
                        0 => KnownBits.Of(0),
                        1 => KnownBits.Of(0x3F800000u),
                        _ => Value(new Gen5MslVertexPosition.Node(
                            Gen5MslVertexPosition.Operation.Attribute, input.Location, selector - 4)),
                    };
                }

                for (uint component = 0; component < fetch.DwordCount; component++)
                {
                    vectors[fetch.VectorData + component] = values[(int)component];
                }

                return true;
            }

            // As TryEmitLayoutScalarMemory's plain read of a bound buffer; the offset has to be known.
            private bool TryLoadScalars(Gen5ShaderInstruction instruction, Gen5ScalarMemoryControl load, KnownBits[] scalars)
            {
                var dynamicOffset = load.DynamicOffsetRegister is { } register
                    ? register < ScalarRegisterFileCount ? scalars[register] : KnownBits.Unknown
                    : KnownBits.Of(0);
                if (!dynamicOffset.IsConstant)
                {
                    return false;
                }

                foreach (var destination in instruction.Destinations)
                {
                    if (destination.Kind != Gen5OperandKind.ScalarRegister || destination.Value >= ScalarRegisterFileCount)
                    {
                        return false;
                    }
                }

                for (var component = 0; component < instruction.Destinations.Count; component++)
                {
                    var value = KnownBits.Unknown;
                    if (memory.TryGetIndex(instruction.Pc, (uint)component, out var index) &&
                        memory[index] is { PlanningOnly: false, Kind: MemoryResourceKind.ScalarBuffer, DeviceDescriptor: false } record &&
                        record.Resource != MemoryAccessInfo.NoResource)
                    {
                        value = Value(new Gen5MslVertexPosition.Node(
                            Gen5MslVertexPosition.Operation.BufferWord,
                            record.Resource,
                            unchecked(dynamicOffset.Value + (uint)load.ImmediateOffsetBytes + ((uint)component * sizeof(uint)))));
                    }

                    StoreScalarValue(scalars, instruction.Destinations[component].Value, value);
                }

                return true;
            }

            private KnownBits Value(Gen5MslVertexPosition.Node node) => new(0, 0, Add(node) + 1);

            private int Add(Gen5MslVertexPosition.Node node)
            {
                if (!_indices.TryGetValue(node, out var index))
                {
                    index = _nodes.Count;
                    _nodes.Add(node);
                    _indices.Add(node, index);
                }

                return index;
            }
        }
    }
}
