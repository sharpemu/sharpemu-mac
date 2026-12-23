// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler;

namespace SharpEmu.ShaderCompiler.Metal;

/// <summary>
/// How a vertex program works its clip position out of float vertex attributes and constant
/// buffer dwords: the arithmetic alone, in program order, for a host that wants the positions of
/// a small draw before it encodes it (a full-screen draw overwrites its target, which then need
/// not be loaded). Unlike <see cref="Gen5MslShader.ConstantPositions"/> the values are the
/// draw's, so the host reads them from guest memory and evaluates.
/// </summary>
/// <param name="Nodes">The values, each made from earlier ones.</param>
/// <param name="X">The node of the guest position's x; <paramref name="Y"/>, <paramref name="Z"/>
/// and <paramref name="W"/> are its others.</param>
/// <param name="Clip">The clip-space transform the program applies to the guest position.</param>
public sealed record Gen5MslVertexPosition(
    IReadOnlyList<Gen5MslVertexPosition.Node> Nodes,
    int X,
    int Y,
    int Z,
    int W,
    ShaderClipSpaceTransform Clip)
{
    /// <summary>The most nodes a program's position is described with: a full-screen program
    /// needs some twenty, a matrix transform far more.</summary>
    public const int MaxNodes = 64;

    public enum Operation : byte
    {
        /// <summary>The dword A.</summary>
        Constant,

        /// <summary>Component B of the vertex attribute at location A, before any destination select.</summary>
        Attribute,

        /// <summary>The dword at byte offset B of the stage's guest buffer A.</summary>
        BufferWord,

        /// <summary>A + B.</summary>
        Add,

        /// <summary>A - B.</summary>
        Subtract,

        /// <summary>A * B.</summary>
        Multiply,

        /// <summary>A * B + C, rounded once.</summary>
        FusedMultiplyAdd,

        /// <summary>A with its sign flipped.</summary>
        Negate,
    }

    /// <summary>One value; A, B and C are earlier nodes for the arithmetic operations.</summary>
    public readonly record struct Node(Operation Operation, uint A, uint B = 0, uint C = 0);

    /// <summary>Where a draw's inputs come from. A read that fails leaves the positions unknown.</summary>
    public interface IInputs
    {
        /// <summary>One component of an attribute of the draw's <paramref name="vertex"/>th vertex, as a float's bits.</summary>
        bool TryReadAttribute(int vertex, uint location, uint component, out uint bits);

        bool TryReadBufferWord(uint buffer, uint byteOffset, out uint bits);
    }

    /// <summary>
    /// The host clip-space positions of the draw's first <paramref name="vertexCount"/> vertices,
    /// four floats each; false when an input cannot be read or the program clips one of them.
    /// </summary>
    public bool TryEvaluate<TInputs>(ref TInputs inputs, int vertexCount, Span<float> positions)
        where TInputs : IInputs, allows ref struct
    {
        if (Nodes.Count > MaxNodes || positions.Length < vertexCount * 4)
        {
            return false;
        }

        Span<float> values = stackalloc float[MaxNodes];
        Span<float> guest = stackalloc float[4];
        for (var vertex = 0; vertex < vertexCount; vertex++)
        {
            for (var index = 0; index < Nodes.Count; index++)
            {
                var node = Nodes[index];
                switch (node.Operation)
                {
                    case Operation.Constant:
                        values[index] = BitConverter.UInt32BitsToSingle(node.A);
                        break;
                    case Operation.Attribute:
                        if (!inputs.TryReadAttribute(vertex, node.A, node.B, out var attribute))
                        {
                            return false;
                        }

                        values[index] = BitConverter.UInt32BitsToSingle(attribute);
                        break;
                    case Operation.BufferWord:
                        // The same dword for every vertex: read for the first.
                        if (vertex == 0)
                        {
                            if (!inputs.TryReadBufferWord(node.A, node.B, out var word))
                            {
                                return false;
                            }

                            values[index] = BitConverter.UInt32BitsToSingle(word);
                        }

                        break;
                    case Operation.Add:
                        values[index] = values[(int)node.A] + values[(int)node.B];
                        break;
                    case Operation.Subtract:
                        values[index] = values[(int)node.A] - values[(int)node.B];
                        break;
                    case Operation.Multiply:
                        values[index] = values[(int)node.A] * values[(int)node.B];
                        break;
                    case Operation.FusedMultiplyAdd:
                        values[index] = MathF.FusedMultiplyAdd(values[(int)node.A], values[(int)node.B], values[(int)node.C]);
                        break;
                    case Operation.Negate:
                        values[index] = -values[(int)node.A];
                        break;
                    default:
                        return false;
                }
            }

            guest[0] = values[X];
            guest[1] = values[Y];
            guest[2] = values[Z];
            guest[3] = values[W];
            if (!Gen5MslTranslator.TryHostClipPosition(guest, Clip, positions.Slice(vertex * 4, 4)))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>How many of a node's A, B and C name earlier nodes; -1 for an unknown operation.</summary>
    public static int OperandsOf(Operation operation) => operation switch
    {
        Operation.Constant or Operation.Attribute or Operation.BufferWord => 0,
        Operation.Negate => 1,
        Operation.Add or Operation.Subtract or Operation.Multiply => 2,
        Operation.FusedMultiplyAdd => 3,
        _ => -1,
    };

    /// <summary>Whether every node refers to earlier ones and the position to existing ones, as a
    /// stored description has to before it is evaluated.</summary>
    public bool IsWellFormed()
    {
        if (Nodes.Count is 0 or > MaxNodes)
        {
            return false;
        }

        for (var index = 0; index < Nodes.Count; index++)
        {
            var node = Nodes[index];
            var operands = OperandsOf(node.Operation);
            if (operands < 0 || (operands > 0 && node.A >= index) || (operands > 1 && node.B >= index) ||
                (operands > 2 && node.C >= index))
            {
                return false;
            }
        }

        return (uint)X < Nodes.Count && (uint)Y < Nodes.Count && (uint)Z < Nodes.Count && (uint)W < Nodes.Count;
    }

    public bool Equals(Gen5MslVertexPosition? other) =>
        other is not null && X == other.X && Y == other.Y && Z == other.Z && W == other.W &&
        Clip with { UserClipPlanes = null } == other.Clip with { UserClipPlanes = null } &&
        (Clip.UserClipPlanes ?? []).AsSpan().SequenceEqual(other.Clip.UserClipPlanes ?? []) &&
        Nodes.SequenceEqual(other.Nodes);

    public override int GetHashCode() => HashCode.Combine(Nodes.Count, X, Y, Z, W);
}
