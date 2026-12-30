// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Libs.Gpu.Pipelines;

// The vertex table registers and input semantics of a vertex program's header.
public sealed class VertexTableMetadata
{
    public const int NoRegister = -1;

    public int VertexBufferRegister { get; init; } = NoRegister;
    public int VertexAttributeRegister { get; init; } = NoRegister;
    public uint[] InputSemantics { get; init; } = [];

    // The attributes and buffers decoded from the tables the guest held at the last draw, with the
    // bytes they were decoded from. Replaced as a whole, never mutated.
    internal VertexLayoutMemo? Layout;
    internal ulong LayoutHash;
    internal int HistoryProbes, HistoryHits, HistorySkipsRemaining;
}

// A draw's decoded vertex layout and the guest bytes it came from: the attribute table words from the lowest
// to the highest semantic the program reads, and the buffer descriptors from index zero to the highest index
// an attribute names. The descriptor bytes contain absolute stream addresses: moving the tables
// without changing their bytes leaves the decoded layout unchanged. Every lookup rereads both.
internal sealed class VertexLayoutMemo(byte[] attributeBytes, byte[] bufferBytes,
    VertexAttributeResource[] attributes, VertexInputBuffer[] buffers)
{
    public readonly byte[] AttributeBytes = attributeBytes;
    public readonly byte[] BufferBytes = bufferBytes;
    public readonly VertexAttributeResource[] Attributes = attributes;
    public readonly VertexInputBuffer[] Buffers = buffers;
    // Conservative object/array overhead and eight-byte alignment, including empty arrays.
    internal long RetainedBytes => 64 + 4 * 32 + Align(AttributeBytes.LongLength) + Align(BufferBytes.LongLength) +
        Align((long)Attributes.Length * System.Runtime.CompilerServices.Unsafe.SizeOf<VertexAttributeResource>()) +
        Align((long)Buffers.Length * System.Runtime.CompilerServices.Unsafe.SizeOf<VertexInputBuffer>());

    private static long Align(long bytes) => (bytes + 7) & ~7L;
}

// The header-derived tables of vertex programs already read, keyed by the registered header
// and the code hash so a different binary at the same address never reuses an entry.
// Header metadata stays fixed; the layout memo and history are maintained under that lock. TryGet alone needs no lock: what it
// finds stands for its key whatever happens to the cache, and who relies on the entry still being held compares Generation.
public sealed partial class VertexTableMetadataCache
{
    private const int MaxEntries = 4096;
    private readonly System.Collections.Concurrent.ConcurrentDictionary<(RegisteredShader Shader, ulong CodeHash), VertexTableMetadata> _entries = new();
    // Of _entries, whose own count takes all its locks. Under the lock of whoever adds.
    private int _count;
    private long _generation;

    internal bool TryGet(RegisteredShader shader, ulong codeHash, out VertexTableMetadata? metadata) =>
        _entries.TryGetValue((shader, codeHash), out metadata);

    // Bumped when the entries are dropped: an entry found before may be read from the header again.
    internal long Generation => Volatile.Read(ref _generation);

    internal void Add(RegisteredShader shader, ulong codeHash, VertexTableMetadata metadata)
    {
        if (_count >= MaxEntries)
        {
            _entries.Clear();
            _count = 0;
            _history?.Clear();
            Volatile.Write(ref _generation, _generation + 1);
        }

        if (_entries.TryAdd((shader, codeHash), metadata))
        {
            _count++;
            return;
        }

        _entries[(shader, codeHash)] = metadata;
    }
}

public sealed class VertexTableWords
{
    public const int MaxAttributes = 256;
    public const int DescriptorWords = 4;
    public const int MaxWords = MaxAttributes + VertexInputInfo.MaxBuffers * DescriptorWords;

    public uint FirstAttribute { get; init; }

    public int AttributeCount { get; init; }

    public uint FirstBuffer { get; init; }

    public int BufferCount { get; init; }

    public uint[] Words { get; init; } = [];

    public bool WholeSpans { get; init; } = true;
}

// One packed input semantic word of a shader header.
public readonly record struct ShaderInputSemantic(uint Word)
{
    public uint Semantic => Word & 0xFFu;
    public uint HardwareMapping => (Word >> 8) & 0xFFu;
    public uint SizeInElements => (Word >> 16) & 0xFu;
    public uint IsHalfFloat => (Word >> 20) & 0x3u;
    public bool IsCustom => ((Word >> 24) & 0x1u) != 0;
    public bool StaticBufferIndex => ((Word >> 25) & 0x1u) != 0;
    public bool StaticAttribute => ((Word >> 26) & 0x1u) != 0;
}

// The vertex tables of a draw: attributes from the header semantics, buffers merged by stream.
public static class VertexInputResolver
{
    public static VertexInputInfo ResolveVertexInputs(CpuContext context, RegisteredShader shader, ReadOnlySpan<uint> userData,
        uint positionExportControl = 0, ClipSpaceTransform clipSpace = default,
        VertexTableMetadataCache? metadataCache = null, ulong codeHash = 0)
    {
        VertexTableMetadata? metadata = null;
        // Direct programs and legacy fetches supply vertex data through shader instructions.
        if (shader.IsRawProgram || shader.Frontend is { HasVertexTables: false })
        {
            metadata = new VertexTableMetadata();
        }
        else if (metadataCache is null || !metadataCache.TryGet(shader, codeHash, out metadata))
        {
            if (!TryReadTables(context, shader, GpuCommands.Registers.UserScalarRegisters.Capacity, out metadata, out var error))
            {
                throw GpuFatal.Fatal($"The vertex program header is invalid: shader=0x{shader.CodeAddress:X16} error={error}.");
            }

            metadataCache?.Add(shader, codeHash, metadata);
        }

        VertexAttributeResource[] attributes = [];
        VertexInputBuffer[] buffers = [];
        // A shader without input semantics never reads its vertex tables, which may be null.
        if (metadata.VertexAttributeRegister >= 0 && metadata.InputSemantics.Length != 0)
        {
            var attributeTable = ReadTablePointer(userData, metadata.VertexAttributeRegister);
            var bufferTable = ReadTablePointer(userData, metadata.VertexBufferRegister);
            if (attributeTable == 0 || bufferTable == 0)
            {
                throw GpuFatal.Fatal(
                    $"The vertex table pointer is null: shader=0x{shader.CodeAddress:X16} attributes=0x{attributeTable:X16} buffers=0x{bufferTable:X16} " +
                    $"attributeRegister={metadata.VertexAttributeRegister} bufferRegister={metadata.VertexBufferRegister} " +
                    $"user_data=[{string.Join(",", userData.ToArray().Select(word => $"{word:X8}"))}].");
            }

            if (metadataCache is null ||
                !TryResolveLayout(context, metadataCache, metadata, attributeTable, bufferTable, shader.CodeAddress, out attributes, out buffers))
            {
                if (metadataCache is { CollectStatistics: true }) metadataCache.RecordLookup(VertexLayoutLookup.Refused);
                // Per-thread scratch: the list never outlives the call; the draw keeps the array.
                var resources = _attributeScratch ??= new List<VertexAttributeResource>(VertexInputInfo.MaxBuffers);
                resources.Clear();
                ApplySemantics(context, metadata.InputSemantics, attributeTable, bufferTable, shader.CodeAddress, resources);
                buffers = MergeBuffers(resources, shader.CodeAddress);
                attributes = resources.ToArray();
                resources.Clear();
            }
        }

        return new VertexInputInfo
        {
            Buffers = buffers,
            Attributes = attributes,
            FetchEmbedded = metadata.VertexAttributeRegister >= 0,
            FetchAttributeRegister = Math.Max(metadata.VertexAttributeRegister, 0),
            FetchBufferRegister = Math.Max(metadata.VertexBufferRegister, 0),
            ScratchDwords = shader.ScratchDwords,
            PositionExportControl = positionExportControl,
            ClipSpace = clipSpace,
        };
    }

    public static VertexTableMetadata RequireTables(CpuContext context, RegisteredShader shader)
    {
        // Direct programs and legacy fetches supply vertex data through shader instructions.
        if (shader.IsRawProgram || shader.Frontend is { HasVertexTables: false })
            return new VertexTableMetadata();
        if (!TryReadTables(context, shader, GpuCommands.Registers.UserScalarRegisters.Capacity, out var metadata, out var error))
        {
            throw GpuFatal.Fatal($"The vertex program header is invalid: shader=0x{shader.CodeAddress:X16} error={error}.");
        }

        return metadata;
    }

    // The draw's vertex inputs with the table words they were decoded from (tableWords), so a later
    // draw can compare the guest's tables against them (SameTableWords) instead of decoding again.
    public static VertexInputInfo ResolveVertexInputs(CpuContext context, RegisteredShader shader, VertexTableMetadata metadata,
        ReadOnlySpan<uint> userData, uint positionExportControl, ClipSpaceTransform clipSpace, out VertexTableWords? tableWords)
    {
        tableWords = null;
        VertexAttributeResource[] attributes = [];
        VertexInputBuffer[] buffers = [];
        if (ReadsTables(metadata))
        {
            var attributeTable = ReadTablePointer(userData, metadata.VertexAttributeRegister);
            var bufferTable = ReadTablePointer(userData, metadata.VertexBufferRegister);
            if (attributeTable == 0 || bufferTable == 0)
            {
                throw GpuFatal.Fatal(
                    $"The vertex table pointer is null: shader=0x{shader.CodeAddress:X16} attributes=0x{attributeTable:X16} buffers=0x{bufferTable:X16} " +
                    $"attributeRegister={metadata.VertexAttributeRegister} bufferRegister={metadata.VertexBufferRegister} " +
                    $"user_data=[{string.Join(",", userData.ToArray().Select(word => $"{word:X8}"))}].");
            }

            tableWords = ReadTableWords(context, metadata.InputSemantics, attributeTable, bufferTable, shader.CodeAddress);
            var resources = ApplySemantics(metadata.InputSemantics, tableWords, shader.CodeAddress);
            buffers = MergeBuffers(resources, shader.CodeAddress);
            attributes = resources.ToArray();
        }

        return new VertexInputInfo
        {
            Buffers = buffers,
            Attributes = attributes,
            FetchEmbedded = metadata.VertexAttributeRegister >= 0,
            FetchAttributeRegister = Math.Max(metadata.VertexAttributeRegister, 0),
            FetchBufferRegister = Math.Max(metadata.VertexBufferRegister, 0),
            ScratchDwords = shader.ScratchDwords,
            PositionExportControl = positionExportControl,
            ClipSpace = clipSpace,
        };
    }

    // A shader without input semantics never reads its vertex tables, which may be null.
    public static bool ReadsTables(VertexTableMetadata metadata) =>
        metadata.VertexAttributeRegister >= 0 && metadata.InputSemantics.Length != 0;

    public static ulong ReadTablePointer(ReadOnlySpan<uint> userData, int register) =>
        register < 0 || register + 1 >= userData.Length ? 0 : userData[register] | ((ulong)userData[register + 1] << 32);

    private const ushort IllegalDirectOffset = 0xFFFF;
    private const uint DirectResourceVertexBufferTable = 8;
    private const uint DirectResourceVertexAttributeTable = 10;
    internal const uint DirectResourceCount = DirectResourceVertexAttributeTable + 1;
    private const ulong DirectResourceOffsetField = 0x00;
    private const ulong DirectResourceCountField = 0x2C;
    private static uint DestinationSelectForChannels(uint channels) =>
        4u |
        ((channels > 1 ? 5u : 0u) << 3) |
        ((channels > 2 ? 6u : 0u) << 6) |
        ((channels > 3 ? 7u : 1u) << 9);

    [ThreadStatic]
    private static List<ResolvedBuffer>? _mergeScratch;

    [ThreadStatic]
    private static List<VertexAttributeResource>? _attributeScratch;

    [ThreadStatic]
    private static Stack<ResolvedBuffer>? _spareBuffers;

    private sealed class ResolvedBuffer
    {
        public ulong Address;
        public uint Stride;
        public uint RecordCount;
        public uint FetchIndex;
        public List<int> AttributeIndices { get; } = [];
    }

    // Reads the direct resource registers and the input semantics; false with the reason when invalid.
    public static bool TryReadTables(CpuContext context, RegisteredShader shader, uint maxUserScalarRegisters, out VertexTableMetadata metadata, out string error)
    {
        var valid = TryReadTablesCore(context, shader, maxUserScalarRegisters, out var parsed, out error);
        // Keep the public non-null out contract on empty/error paths without
        // allocating a throwaway metadata object before every successful parse.
        metadata = parsed ?? new VertexTableMetadata();
        return valid;
    }

    private static bool TryReadTablesCore(CpuContext context, RegisteredShader shader, uint maxUserScalarRegisters,
        out VertexTableMetadata? metadata, out string error)
    {
        metadata = null;
        if (!shader.HasUserData)
        {
            error = "the header has no user data block";
            return false;
        }

        if (!shader.UserDataReadable)
        {
            error = "the user data block is unreadable";
            return false;
        }

        var directResourceCount = shader.DirectResourceCount;
        if (directResourceCount > DirectResourceCount)
        {
            error = "the direct resource count is outside the known resource domain";
            return false;
        }

        var bufferRegister = VertexTableMetadata.NoRegister;
        var attributeRegister = VertexTableMetadata.NoRegister;
        if (directResourceCount != 0)
        {
            if (shader.DirectResourceOffsets is not { } directResourceOffsets)
            {
                error = "the direct resource offsets are missing";
                return false;
            }

            for (uint type = 0; type < directResourceCount; type++)
            {
                if (type >= directResourceOffsets.Length)
                {
                    error = "the direct resource offsets are unreadable";
                    return false;
                }

                var register = directResourceOffsets[type];

                if (register == IllegalDirectOffset)
                {
                    continue;
                }

                switch (type)
                {
                    case DirectResourceVertexBufferTable:
                        bufferRegister = register;
                        break;
                    case DirectResourceVertexAttributeTable:
                        attributeRegister = register;
                        break;
                }
            }
        }

        if (attributeRegister >= 0 && bufferRegister < 0)
        {
            error = "the vertex attribute table needs a vertex buffer table";
            return false;
        }

        if (bufferRegister < 0)
        {
            error = string.Empty;
            return true;
        }

        if ((uint)bufferRegister + 1u >= maxUserScalarRegisters)
        {
            error = "the vertex table pointer is outside the user register domain";
            return false;
        }

        if (attributeRegister < 0)
        {
            metadata = new VertexTableMetadata { VertexBufferRegister = bufferRegister };
            error = string.Empty;
            return true;
        }

        if ((uint)attributeRegister + 1u >= maxUserScalarRegisters)
        {
            error = "the vertex table pointer is outside the user register domain";
            return false;
        }

        if (shader.InputSemanticsCount == 0 || shader.InputSemanticsCount > VertexInputInfo.MaxBuffers)
        {
            error = "the vertex semantic count is outside the supported domain";
            return false;
        }

        if (shader.InputSemantics.Length == 0)
        {
            error = "the vertex input semantics are missing";
            return false;
        }

        if (shader.InputSemantics.Length < shader.InputSemanticsCount)
        {
            error = "the vertex input semantics are unreadable";
            return false;
        }

        var semantics = shader.InputSemantics.AsSpan(0, (int)shader.InputSemanticsCount).ToArray();

        metadata = new VertexTableMetadata
        {
            VertexBufferRegister = bufferRegister,
            VertexAttributeRegister = attributeRegister,
            InputSemantics = semantics,
        };
        error = string.Empty;
        return true;
    }

    // One attribute per semantic from the two tables; a known format replaces the buffer's.
    public static List<VertexAttributeResource> ApplySemantics(
        CpuContext context,
        ReadOnlySpan<uint> semantics,
        ulong attributeTable,
        ulong bufferTable,
        ulong shaderAddress)
    {
        var resources = new List<VertexAttributeResource>(semantics.Length);
        ApplySemantics(context, semantics, attributeTable, bufferTable, shaderAddress, resources);
        return resources;
    }

    // ApplySemantics into a list the caller owns.
    private static void ApplySemantics(
        CpuContext context,
        ReadOnlySpan<uint> semantics,
        ulong attributeTable,
        ulong bufferTable,
        ulong shaderAddress,
        List<VertexAttributeResource> resources)
    {
        Span<uint> descriptorWords = stackalloc uint[4];
        foreach (var word in semantics)
        {
            var semantic = new ShaderInputSemantic(word);
            if (semantic.StaticBufferIndex || semantic.StaticAttribute)
            {
                throw GpuFatal.Fatal($"A static vertex attribute is not supported: shader=0x{shaderAddress:X16} semantic=0x{word:X8}.");
            }

            var attributeAddress = attributeTable + semantic.Semantic * sizeof(uint);
            if (!context.TryReadUInt32(attributeAddress, out var attribute))
            {
                throw GpuFatal.Fatal($"The vertex attribute table is unreadable: shader=0x{shaderAddress:X16} address=0x{attributeAddress:X16}.");
            }

            var index = attribute & 0x1Fu;
            if (index >= VertexInputInfo.MaxBuffers)
            {
                throw GpuFatal.Fatal($"The vertex attribute names a buffer outside the table: shader=0x{shaderAddress:X16} index={index}.");
            }

            if (resources.Count >= VertexInputInfo.MaxBuffers)
            {
                throw GpuFatal.Fatal($"The vertex program has too many attributes: shader=0x{shaderAddress:X16} count={resources.Count + 1}.");
            }

            var descriptorAddress = bufferTable + index * 16u;
            // The V# in one read: every draw resolves its vertex inputs, a word at a time this
            // was four guest reads per attribute.
            if (!context.Memory.TryRead(descriptorAddress, System.Runtime.InteropServices.MemoryMarshal.AsBytes(descriptorWords)))
            {
                throw GpuFatal.Fatal($"The vertex buffer table is unreadable: shader=0x{shaderAddress:X16} address=0x{descriptorAddress:X16}.");
            }

            AddResource(semantic, attribute, descriptorWords, resources);
        }
    }

    public static VertexTableWords ReadTableWords(CpuContext context, ReadOnlySpan<uint> semantics, ulong attributeTable, ulong bufferTable,
        ulong shaderAddress)
    {
        if (semantics.Length > VertexInputInfo.MaxBuffers)
        {
            throw GpuFatal.Fatal($"The vertex program has too many attributes: shader=0x{shaderAddress:X16} count={semantics.Length}.");
        }

        if (semantics.IsEmpty)
        {
            return new VertexTableWords();
        }

        var firstAttribute = uint.MaxValue;
        var lastAttribute = 0u;
        foreach (var word in semantics)
        {
            var semantic = new ShaderInputSemantic(word);
            if (semantic.StaticBufferIndex || semantic.StaticAttribute)
            {
                throw GpuFatal.Fatal($"A static vertex attribute is not supported: shader=0x{shaderAddress:X16} semantic=0x{word:X8}.");
            }

            firstAttribute = Math.Min(firstAttribute, semantic.Semantic);
            lastAttribute = Math.Max(lastAttribute, semantic.Semantic);
        }

        var attributeCount = (int)(lastAttribute - firstAttribute) + 1;
        Span<uint> attributes = stackalloc uint[VertexTableWords.MaxAttributes];
        attributes = attributes[..attributeCount];
        var wholeSpans = context.Memory.TryRead(attributeTable + (ulong)firstAttribute * sizeof(uint), MemoryMarshal.AsBytes(attributes));
        var firstBuffer = uint.MaxValue;
        var lastBuffer = 0u;
        foreach (var word in semantics)
        {
            var semantic = new ShaderInputSemantic(word).Semantic;
            ref var attribute = ref attributes[(int)(semantic - firstAttribute)];
            var attributeAddress = attributeTable + (ulong)semantic * sizeof(uint);
            if (!wholeSpans && !context.TryReadUInt32(attributeAddress, out attribute))
            {
                throw GpuFatal.Fatal($"The vertex attribute table is unreadable: shader=0x{shaderAddress:X16} address=0x{attributeAddress:X16}.");
            }

            firstBuffer = Math.Min(firstBuffer, attribute & 0x1Fu);
            lastBuffer = Math.Max(lastBuffer, attribute & 0x1Fu);
        }

        var bufferCount = (int)(lastBuffer - firstBuffer) + 1;
        var words = new uint[attributeCount + bufferCount * VertexTableWords.DescriptorWords];
        attributes.CopyTo(words);
        var buffers = words.AsSpan(attributeCount);
        if (!context.Memory.TryRead(bufferTable + (ulong)firstBuffer * 16, MemoryMarshal.AsBytes(buffers)))
        {
            wholeSpans = false;
            foreach (var word in semantics)
            {
                var index = attributes[(int)(new ShaderInputSemantic(word).Semantic - firstAttribute)] & 0x1Fu;
                var descriptorAddress = bufferTable + (ulong)index * 16;
                var descriptor = buffers.Slice((int)(index - firstBuffer) * VertexTableWords.DescriptorWords, VertexTableWords.DescriptorWords);
                for (var component = 0; component < descriptor.Length; component++)
                {
                    if (!context.TryReadUInt32(descriptorAddress + (ulong)component * sizeof(uint), out descriptor[component]))
                    {
                        throw GpuFatal.Fatal($"The vertex buffer table is unreadable: shader=0x{shaderAddress:X16} address=0x{descriptorAddress:X16}.");
                    }
                }
            }
        }

        return new VertexTableWords
        {
            FirstAttribute = firstAttribute,
            AttributeCount = attributeCount,
            FirstBuffer = firstBuffer,
            BufferCount = bufferCount,
            Words = words,
            WholeSpans = wholeSpans,
        };
    }

    public static bool SameTableWords(CpuContext context, VertexTableWords kept, ulong attributeTable, ulong bufferTable, Span<uint> scratch)
    {
        if (!kept.WholeSpans)
        {
            return false;
        }

        if (kept.Words.Length == 0)
        {
            return true;
        }

        var current = scratch[..kept.Words.Length];
        var bytes = MemoryMarshal.AsBytes(current);
        var attributeBytes = kept.AttributeCount * sizeof(uint);
        return context.Memory.TryRead(attributeTable + (ulong)kept.FirstAttribute * sizeof(uint), bytes[..attributeBytes]) &&
            context.Memory.TryRead(bufferTable + (ulong)kept.FirstBuffer * 16, bytes[attributeBytes..]) &&
            current.SequenceEqual(kept.Words);
    }

    // The attributes the semantics name, decoded from table words ReadTableWords read.
    public static List<VertexAttributeResource> ApplySemantics(ReadOnlySpan<uint> semantics, VertexTableWords tables, ulong shaderAddress = 0)
    {
        var resources = new List<VertexAttributeResource>(semantics.Length);
        foreach (var word in semantics)
        {
            var semantic = new ShaderInputSemantic(word);
            var attribute = tables.Words[(int)(semantic.Semantic - tables.FirstAttribute)];
            var index = attribute & 0x1Fu;
            if (index >= VertexInputInfo.MaxBuffers)
            {
                throw GpuFatal.Fatal($"The vertex attribute names a buffer outside the table: shader=0x{shaderAddress:X16} index={index}.");
            }

            AddResource(semantic, attribute, tables.Words.AsSpan(
                tables.AttributeCount + (int)(index - tables.FirstBuffer) * VertexTableWords.DescriptorWords, VertexTableWords.DescriptorWords),
                resources);
        }

        return resources;
    }

    // The attribute one semantic names: its attribute word's format and offset applied to the buffer descriptor it indexes.
    private static void AddResource(ShaderInputSemantic semantic, uint attribute, ReadOnlySpan<uint> descriptorWords,
        List<VertexAttributeResource> resources)
    {
        var format = (attribute >> 5) & 0x1FFu;
        var offset = (attribute >> 14) & 0xFFFu;
        var fetchIndex = (attribute >> 26) & 0x1u;
        var descriptor = BufferDescriptorWords.From(descriptorWords);
        if (format != 0)
        {
            var bufferFormat = format >> 2;
            var channels = (format & 0x3u) + 1u;
            descriptor = descriptor with
            {
                Word3 = (descriptor.Word3 & ~((0x7Fu << 12) | 0xFFFu)) |
                        ((bufferFormat & 0x7Fu) << 12) |
                        DestinationSelectForChannels(channels),
            };
        }

        if (offset != 0)
        {
            descriptor = descriptor.WithAddress(descriptor.Address + offset);
        }

        resources.Add(new VertexAttributeResource(
            descriptor,
            (int)semantic.HardwareMapping,
            (int)semantic.SizeInElements,
            (int)semantic.Semantic,
            fetchIndex,
            BufferIndex: -1,
            OffsetBytes: 0));
    }

    // The tables of a draw in two guest reads, one over the attribute words the program names and one over the buffer
    // descriptors they index, instead of two reads per attribute (each taking the memory read lock). A draw whose
    // bytes equal the last draw's gets that draw's attributes and buffers back without decoding or
    // allocating them. The bounded history also requires an exact match of freshly read bytes.
    // Any other byte decodes afresh, so a guest rewrite is seen on the next draw.
    // False leaves the word-by-word path to decode the draw, and to report whatever stopped this one.
    private static bool TryResolveLayout(CpuContext context, VertexTableMetadataCache cache, VertexTableMetadata metadata, ulong attributeTable, ulong bufferTable,
        ulong shaderAddress, out VertexAttributeResource[] attributes, out VertexInputBuffer[] buffers)
    {
        attributes = [];
        buffers = [];
        Span<byte> attributeBytes = stackalloc byte[MaxAttributeTableBytes];
        Span<byte> bufferBytes = stackalloc byte[MaxBufferTableBytes];
        if (!TryReadTableBytes(new GuestTables(context), metadata.InputSemantics, attributeTable, bufferTable, attributeBytes, bufferBytes,
            out var attributeLength, out var bufferLength))
        {
            return false;
        }

        attributeBytes = attributeBytes[..attributeLength];
        bufferBytes = bufferBytes[..bufferLength];
        var memo = metadata.Layout;
        if (memo is not null &&
            attributeBytes.SequenceEqual(memo.AttributeBytes) && bufferBytes.SequenceEqual(memo.BufferBytes))
        {
            attributes = memo.Attributes;
            buffers = memo.Buffers;
            if (cache.CollectStatistics) cache.RecordLookup(VertexLayoutLookup.LastHit);
            return true;
        }

        ulong contentHash = 0;
        if (memo is not null && cache.ReuseLayouts && cache.ShouldProbeHistory(metadata))
        {
            var recalled = cache.FindPrevious(metadata, attributeBytes, bufferBytes, out contentHash);
            cache.Remember(metadata, memo, metadata.LayoutHash);
            if (recalled is not null)
            {
                metadata.Layout = recalled;
                metadata.LayoutHash = contentHash;
                attributes = recalled.Attributes;
                buffers = recalled.Buffers;
                if (cache.CollectStatistics) cache.RecordLookup(VertexLayoutLookup.HistoryHit);
                return true;
            }
        }

        var layout = DecodeLayout(metadata.InputSemantics, attributeBytes, bufferBytes, shaderAddress);
        attributes = layout.Attributes;
        buffers = layout.Buffers;
        metadata.Layout = layout;
        metadata.LayoutHash = contentHash;
        if (cache.CollectStatistics) cache.RecordLookup(VertexLayoutLookup.Decoded);
        return true;
    }

    // How a draw's vertex tables are read.
    private interface ITableReader
    {
        bool TryRead(ulong address, Span<byte> destination);
    }

    private readonly struct GuestTables(CpuContext context) : ITableReader
    {
        public bool TryRead(ulong address, Span<byte> destination) => context.Memory.TryRead(address, destination);
    }

    // The host's resident read: refused where the GPU may still write the bytes, and on a thread that resolves ahead of the
    // worker noted for the check at the take.
    private readonly struct ResidentTables(IShaderPipelineHost host) : ITableReader
    {
        public bool TryRead(ulong address, Span<byte> destination) => host.TryReadResidentGuestBytes(address, destination, clean: false);
    }

    // A semantic is eight bits, so the words it can name span at most 256.
    private const int MaxAttributeTableBytes = 256 * sizeof(uint);
    private const int MaxBufferTableBytes = VertexInputInfo.MaxBuffers * BufferDescriptorBytes;

    // The attribute words from the lowest to the highest semantic, and the descriptors from the table's first to the highest
    // an attribute names. False for tables not read whole and for semantics or attributes only the word-by-word path reports.
    private static bool TryReadTableBytes<TReader>(TReader reader, uint[] semantics, ulong attributeTable, ulong bufferTable,
        Span<byte> attributeBytes, Span<byte> bufferBytes, out int attributeLength, out int bufferLength) where TReader : struct, ITableReader
    {
        attributeLength = 0;
        bufferLength = 0;
        if (semantics.Length > VertexInputInfo.MaxBuffers)
        {
            return false;
        }

        var lowest = uint.MaxValue;
        var highest = 0u;
        foreach (var word in semantics)
        {
            var semantic = new ShaderInputSemantic(word);
            if (semantic.StaticBufferIndex || semantic.StaticAttribute)
            {
                return false;
            }

            lowest = Math.Min(lowest, semantic.Semantic);
            highest = Math.Max(highest, semantic.Semantic);
        }

        attributeLength = (int)((highest - lowest + 1) * sizeof(uint));
        attributeBytes = attributeBytes[..attributeLength];
        if (!reader.TryRead(attributeTable + lowest * sizeof(uint), attributeBytes))
        {
            return false;
        }

        var highestBuffer = 0u;
        foreach (var word in semantics)
        {
            var attribute = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(
                attributeBytes[(int)((new ShaderInputSemantic(word).Semantic - lowest) * sizeof(uint))..]);
            var index = attribute & 0x1Fu;
            if (index >= VertexInputInfo.MaxBuffers)
            {
                return false;
            }

            highestBuffer = Math.Max(highestBuffer, index);
        }

        bufferLength = (int)((highestBuffer + 1) * BufferDescriptorBytes);
        return reader.TryRead(bufferTable, bufferBytes[..bufferLength]);
    }

    private static uint LowestSemantic(uint[] semantics)
    {
        var lowest = uint.MaxValue;
        foreach (var word in semantics)
        {
            lowest = Math.Min(lowest, new ShaderInputSemantic(word).Semantic);
        }

        return lowest;
    }

    // The attributes and buffers of table bytes TryReadTableBytes read.
    private static VertexLayoutMemo DecodeLayout(uint[] semantics, ReadOnlySpan<byte> attributeBytes, ReadOnlySpan<byte> bufferBytes, ulong shaderAddress)
    {
        var lowest = LowestSemantic(semantics);
        var resources = _attributeScratch ??= new List<VertexAttributeResource>(VertexInputInfo.MaxBuffers);
        resources.Clear();
        Span<uint> descriptorWords = stackalloc uint[BufferDescriptorBytes / sizeof(uint)];
        foreach (var word in semantics)
        {
            var semantic = new ShaderInputSemantic(word);
            var attribute = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(
                attributeBytes[(int)((semantic.Semantic - lowest) * sizeof(uint))..]);
            var descriptorBytes = bufferBytes.Slice((int)((attribute & 0x1Fu) * BufferDescriptorBytes), BufferDescriptorBytes);
            for (var index = 0; index < descriptorWords.Length; index++)
            {
                descriptorWords[index] = System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(descriptorBytes[(index * sizeof(uint))..]);
            }

            AddResource(semantic, attribute, descriptorWords, resources);
        }

        var buffers = MergeBuffers(resources, shaderAddress);
        var attributes = resources.ToArray();
        resources.Clear();
        return new VertexLayoutMemo(attributeBytes.ToArray(), bufferBytes.ToArray(), attributes, buffers);
    }

    // The draw's layout off the shared tier (ShaderPipelineCache.ResolveShapes): last when its bytes are what the tables hold,
    // else decoded from them as a full resolution decodes them. Null where that resolution has to read them: a null pointer, a
    // table the GPU may still write or that is not read whole, and what is reported as an error.
    internal static VertexLayoutMemo? ReadResidentLayout(IShaderPipelineHost host, VertexTableMetadata metadata, ulong attributeTable,
        ulong bufferTable, ulong shaderAddress, VertexLayoutMemo? last)
    {
        if (attributeTable == 0 || bufferTable == 0)
        {
            return null;
        }

        Span<byte> attributeBytes = stackalloc byte[MaxAttributeTableBytes];
        Span<byte> bufferBytes = stackalloc byte[MaxBufferTableBytes];
        if (!TryReadTableBytes(new ResidentTables(host), metadata.InputSemantics, attributeTable, bufferTable, attributeBytes, bufferBytes,
            out var attributeLength, out var bufferLength))
        {
            return null;
        }

        attributeBytes = attributeBytes[..attributeLength];
        bufferBytes = bufferBytes[..bufferLength];
        return last is not null && attributeBytes.SequenceEqual(last.AttributeBytes) && bufferBytes.SequenceEqual(last.BufferBytes)
            ? last
            : DecodeLayout(metadata.InputSemantics, attributeBytes, bufferBytes, shaderAddress);
    }

    // The words a layout was decoded from, for a later comparison with the guest's tables (SameTableWords).
    internal static VertexTableWords TableWordsOf(VertexTableMetadata metadata, VertexLayoutMemo layout)
    {
        var words = new uint[(layout.AttributeBytes.Length + layout.BufferBytes.Length) / sizeof(uint)];
        var bytes = MemoryMarshal.AsBytes(words.AsSpan());
        layout.AttributeBytes.CopyTo(bytes);
        layout.BufferBytes.CopyTo(bytes[layout.AttributeBytes.Length..]);
        return new VertexTableWords
        {
            FirstAttribute = LowestSemantic(metadata.InputSemantics),
            AttributeCount = layout.AttributeBytes.Length / sizeof(uint),
            FirstBuffer = 0,
            BufferCount = layout.BufferBytes.Length / BufferDescriptorBytes,
            Words = words,
        };
    }

    private const int BufferDescriptorBytes = 16;

    // Attributes with one stride, fetch rate and record count whose bases lie within one record share a buffer.
    public static VertexInputBuffer[] MergeBuffers(List<VertexAttributeResource> resources, ulong shaderAddress)
    {
        // Per-thread scratch: this runs for every draw, and the buffers never outlive the call.
        var buffers = _mergeScratch ??= new List<ResolvedBuffer>(VertexInputInfo.MaxBuffers);
        var spares = _spareBuffers ??= new Stack<ResolvedBuffer>(VertexInputInfo.MaxBuffers);
        foreach (var buffer in buffers)
        {
            buffer.AttributeIndices.Clear();
            spares.Push(buffer);
        }

        buffers.Clear();
        for (var resourceIndex = 0; resourceIndex < resources.Count; resourceIndex++)
        {
            var resource = resources[resourceIndex];
            var descriptor = resource.Descriptor;
            var merged = false;
            foreach (var buffer in buffers)
            {
                ulong stride = buffer.Stride;
                if (stride != descriptor.Stride || buffer.FetchIndex != resource.FetchIndex || buffer.RecordCount != descriptor.RecordCount)
                {
                    continue;
                }

                var resourceBase = descriptor.Address;
                var lowest = Math.Min(resourceBase, buffer.Address);
                var offset1 = resourceBase - lowest;
                var offset2 = buffer.Address - lowest;
                if (offset1 < stride && offset2 < stride)
                {
                    buffer.Address = lowest;
                    if (buffer.AttributeIndices.Count >= VertexInputInfo.MaxBuffers)
                    {
                        throw GpuFatal.Fatal($"A vertex buffer has too many attributes: shader=0x{shaderAddress:X16}.");
                    }

                    buffer.AttributeIndices.Add(resourceIndex);
                    merged = true;
                    break;
                }
            }

            if (merged)
            {
                continue;
            }

            if (buffers.Count >= VertexInputInfo.MaxBuffers)
            {
                throw GpuFatal.Fatal($"The vertex program has too many buffers: shader=0x{shaderAddress:X16}.");
            }

            var created = spares.Count != 0 ? spares.Pop() : new ResolvedBuffer();
            created.Address = descriptor.Address;
            created.Stride = descriptor.Stride;
            created.RecordCount = descriptor.RecordCount;
            created.FetchIndex = resource.FetchIndex;
            created.AttributeIndices.Add(resourceIndex);
            buffers.Add(created);
        }

        var result = new VertexInputBuffer[buffers.Count];
        for (var bufferIndex = 0; bufferIndex < buffers.Count; bufferIndex++)
        {
            var buffer = buffers[bufferIndex];
            result[bufferIndex] = new VertexInputBuffer(buffer.Address, buffer.Stride, buffer.RecordCount, buffer.FetchIndex != 0);
            foreach (var resourceIndex in buffer.AttributeIndices)
            {
                var resource = resources[resourceIndex];
                resources[resourceIndex] = resource with
                {
                    BufferIndex = bufferIndex,
                    OffsetBytes = (uint)(resource.Descriptor.Address - buffer.Address),
                };
            }
        }

        return result;
    }
}
