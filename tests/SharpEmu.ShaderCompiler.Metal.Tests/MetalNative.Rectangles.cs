// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Rectangle-list draws for <see cref="TryRenderVertices"/>'s draw callback, set up the way the v2 render host draws
/// them: the program's rectangle-list form (Gen5MslRectangleList), two triangles per rectangle, with the draw block and
/// the index buffer in their slots.
/// </summary>
internal static partial class MetalNative
{
    /// <summary>The slot <see cref="DrawRectangles"/> binds its positions at.</summary>
    public const uint RectanglePositionSlot = 2;

    /// <summary>Draws <paramref name="rectangles"/> rectangles. <paramref name="indices"/> makes it an indexed draw;
    /// <paramref name="positions"/> (x, y per vertex) are bound at <see cref="RectanglePositionSlot"/>;
    /// <paramref name="vertexBase"/> is the automatic draw's first vertex.</summary>
    public static Action<nint> DrawRectangles(uint rectangles, uint vertexBase, ushort[]? indices, float[]? positions) => encoder =>
    {
        var setVertexBuffer = Selector("setVertexBuffer:offset:atIndex:");
        if (positions is not null)
        {
            var bytes = new byte[positions.Length * sizeof(float)];
            Buffer.BlockCopy(positions, 0, bytes, 0, bytes.Length);
            SendSetBuffer(encoder, setVertexBuffer, DrawBuffer(bytes), 0, RectanglePositionSlot);
        }

        // Gen5RectDraw: vertex_base, vertex_offset, index_type, first_index, base_vertex.
        var block = indices is null ? Words(vertexBase, 0, 0, 0, vertexBase) : Words(0, 0, 1, 0, 0);
        SendSetBuffer(encoder, setVertexBuffer, DrawBuffer(block), 0, Gen5MslRectangleList.DrawInfoBufferIndex);
        SendSetBuffer(encoder, setVertexBuffer, IndexBuffer(indices ?? []), 0, Gen5MslRectangleList.IndexBufferIndex);
        DrawAuto(0, rectangles * Gen5MslRectangleList.DrawnVerticesPerRectangle, 0)(encoder);
    };
}
