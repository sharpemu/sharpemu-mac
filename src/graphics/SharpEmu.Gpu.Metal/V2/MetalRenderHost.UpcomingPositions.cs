// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Metal;

namespace SharpEmu.Gpu.Metal.V2;

// The clip positions of the draw a pass is begun for, when its vertex program fetches them.
//
// MetalPassLoads can leave out a colour target's load once it knows where a full-screen draw's
// corners are. A program that makes them from the vertex index has them worked out when it is
// translated; one that fetches them from a vertex buffer - Unreal's full-screen passes, among
// others - only says how it makes them (Gen5MslVertexPosition). For the few vertices of such a
// draw the numbers come from guest memory here: the indices, the vertices they name and the
// constants the program scales by.
//
// Only bytes the CPU already holds are read (TryReadResidentGuestBytes): a vertex or constant the
// GPU has yet to write leaves the positions unknown, and the pass loads as it always did. Nothing
// is waited for.
internal sealed partial class MetalRenderHost
{
    private const int UpcomingVertexLimit = Gen5MslShader.ConstantPositionVertexCount;

    // The positions of the upcoming draw's vertices in the order it draws them, four floats each.
    private readonly float[] _upcomingPositions = new float[UpcomingVertexLimit * 4];
    private long _positionsFetched;
    private long _positionsUnknown;

    /// <summary>Full-screen candidates whose fetched positions were worked out before their pass, and those whose
    /// data could not be read or was clipped, since the last report.</summary>
    internal (long Known, long Unknown) TakeFetchedPositions() =>
        (Interlocked.Exchange(ref _positionsFetched, 0), Interlocked.Exchange(ref _positionsUnknown, 0));

    private bool TryFetchUpcomingPositions(MetalPipelineEntry entry, in UpcomingDraw draw)
    {
        if (entry.FetchedPosition is not { } position || draw.VertexInput is not { } input ||
            draw.VertexCount is 0 or > UpcomingVertexLimit || LiveSwitches.FetchedPositions.Value == 0)
        {
            return false;
        }

        var count = (int)draw.VertexCount;
        Span<uint> vertices = stackalloc uint[UpcomingVertexLimit];
        vertices = vertices[..count];
        if (TryReadUpcomingIndices(in draw, vertices))
        {
            var inputs = new UpcomingInputs(this, input, vertices, stackalloc byte[UpcomingInputs.StreamBytes],
                stackalloc byte[UpcomingInputs.ConstantBytes]);
            if (position.TryEvaluate(ref inputs, count, _upcomingPositions))
            {
                _positionsFetched++;
                return true;
            }
        }

        _positionsUnknown++;
        return false;
    }

    private bool TryReadUpcomingIndices(in UpcomingDraw draw, Span<uint> vertices)
    {
        if (draw.IndexAddress == 0)
        {
            for (var index = 0; index < vertices.Length; index++)
            {
                vertices[index] = draw.FirstVertex + (uint)index;
            }

            return true;
        }

        var wide = draw.IndexType == GpuIndexType.Uint32;
        Span<byte> bytes = stackalloc byte[UpcomingVertexLimit * sizeof(uint)];
        bytes = bytes[..(vertices.Length * (wide ? sizeof(uint) : sizeof(ushort)))];
        if (!TryReadResidentGuestBytes(draw.IndexAddress, bytes, clean: false))
        {
            return false;
        }

        for (var index = 0; index < vertices.Length; index++)
        {
            var value = wide
                ? BinaryPrimitives.ReadUInt32LittleEndian(bytes[(index * sizeof(uint))..])
                : BinaryPrimitives.ReadUInt16LittleEndian(bytes[(index * sizeof(ushort))..]);
            // An index that restarts the strip draws no vertex.
            if (value == (wide ? uint.MaxValue : ushort.MaxValue))
            {
                return false;
            }

            var vertex = value + (long)draw.VertexOffset;
            if (vertex is < 0 or > uint.MaxValue)
            {
                return false;
            }

            vertices[index] = (uint)vertex;
        }

        return true;
    }

    // The upcoming draw's attributes and constants. The vertices of a full-screen draw lie side by
    // side and its constants in one small block, so both are read a block at a time.
    private ref struct UpcomingInputs(
        MetalRenderHost host, VertexInputInfo input, ReadOnlySpan<uint> vertices, Span<byte> stream, Span<byte> constants)
        : Gen5MslVertexPosition.IInputs
    {
        public const int StreamBytes = 512;
        public const int ConstantBytes = 64;

        private readonly ReadOnlySpan<uint> _vertices = vertices;
        private readonly Span<byte> _stream = stream;
        private readonly Span<byte> _constants = constants;
        private int _streamBuffer = -1;
        private ulong _streamAddress;
        private uint _constantsBuffer = uint.MaxValue;
        private uint _constantsOffset;
        private uint _constantsLength;

        public bool TryReadAttribute(int vertex, uint location, uint component, out uint bits)
        {
            bits = 0;
            if (location >= (uint)input.Attributes.Length)
            {
                return false;
            }

            ref readonly var attribute = ref input.Attributes[location];
            if ((uint)attribute.BufferIndex >= (uint)input.Buffers.Length || attribute.FetchIndex != 0)
            {
                return false;
            }

            ref readonly var buffer = ref input.Buffers[attribute.BufferIndex];
            var (components, componentBytes) = MetalV2Formats.FloatVertexFormat(attribute.Descriptor.Format);
            var index = _vertices[vertex];
            // A stride of zero gives every vertex the first record; past the last one a fetch reads zero.
            if (buffer.Address == 0 || buffer.PerInstance || component >= components ||
                (buffer.Stride != 0 && index >= buffer.RecordCount))
            {
                return false;
            }

            var address = buffer.Address + ((ulong)index * buffer.Stride) + attribute.OffsetBytes + (component * componentBytes);
            Span<byte> bytes = stackalloc byte[sizeof(uint)];
            bytes = bytes[..(int)componentBytes];
            if (!TryReadStream(attribute.BufferIndex, in buffer, address, bytes))
            {
                return false;
            }

            bits = componentBytes == sizeof(uint)
                ? BinaryPrimitives.ReadUInt32LittleEndian(bytes)
                : BitConverter.SingleToUInt32Bits((float)BinaryPrimitives.ReadHalfLittleEndian(bytes));
            return true;
        }

        public bool TryReadBufferWord(uint buffer, uint byteOffset, out uint bits)
        {
            bits = 0;
            var buffers = input.Stage.Resources?.Buffers;
            if (buffers is null || buffer >= (uint)buffers.Length || buffers[buffer].Length < 4 || (byteOffset & 3) != 0)
            {
                return false;
            }

            var descriptor = BufferDescriptorWords.From(buffers[buffer]);
            if (descriptor.Address == 0 || descriptor.SwizzleEnabled || descriptor.Footprint() is not { } size ||
                (ulong)byteOffset + sizeof(uint) > size)
            {
                return false;
            }

            if (_constantsBuffer != buffer || byteOffset < _constantsOffset ||
                byteOffset + sizeof(uint) > _constantsOffset + _constantsLength)
            {
                var start = byteOffset & ~((uint)ConstantBytes - 1);
                var length = (uint)Math.Min(ConstantBytes, size - start);
                _constantsBuffer = uint.MaxValue;
                if (!host.TryReadResidentGuestBytes(descriptor.Address + start, _constants[..(int)length], clean: false))
                {
                    return false;
                }

                _constantsBuffer = buffer;
                _constantsOffset = start;
                _constantsLength = length;
            }

            bits = BinaryPrimitives.ReadUInt32LittleEndian(_constants[(int)(byteOffset - _constantsOffset)..]);
            return true;
        }

        private bool TryReadStream(int bufferIndex, in VertexInputBuffer buffer, ulong address, Span<byte> bytes)
        {
            uint lowest = uint.MaxValue, highest = 0;
            foreach (var vertex in _vertices)
            {
                lowest = Math.Min(lowest, vertex);
                highest = Math.Max(highest, vertex);
            }

            var length = ((ulong)(highest - lowest) + 1) * buffer.Stride;
            if (buffer.Stride == 0 || length > StreamBytes || highest >= buffer.RecordCount)
            {
                return host.TryReadResidentGuestBytes(address, bytes, clean: false);
            }

            if (_streamBuffer != bufferIndex)
            {
                _streamBuffer = -1;
                _streamAddress = buffer.Address + ((ulong)lowest * buffer.Stride);
                if (!host.TryReadResidentGuestBytes(_streamAddress, _stream[..(int)length], clean: false))
                {
                    return false;
                }

                _streamBuffer = bufferIndex;
            }

            // An attribute may lie past its record's stride (an offset fetched on its own).
            var offset = address - _streamAddress;
            if (offset + (ulong)bytes.Length > length)
            {
                return host.TryReadResidentGuestBytes(address, bytes, clean: false);
            }

            _stream.Slice((int)offset, bytes.Length).CopyTo(bytes);
            return true;
        }
    }
}
