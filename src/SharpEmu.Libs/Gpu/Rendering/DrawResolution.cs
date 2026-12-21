// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.Libs.Gpu.Rendering;

// Identifies the exact register-built targets copied to a draw, including fields omitted by the in-place match.
internal readonly record struct TargetLayoutStamp(object? Epoch, uint Revision)
{
    public bool Matches(TargetLayoutStamp other) => Epoch is not null && ReferenceEquals(Epoch, other.Epoch) && Revision == other.Revision;

    public TargetLayoutStamp Next() => Epoch is null || Revision == uint.MaxValue
        ? new(new object(), 1)
        : new(Epoch, Revision + 1);
}

internal sealed class DrawResolution
{
    public ulong ColorStamp;
    public ulong DepthStamp;
    public ulong TargetInterfaceStamp;
    public ulong TargetProgramsStamp;
    public uint TargetVersion;
    public TargetLayoutStamp Targets;
    public int ColorCount;
    public readonly ColorTargetResolution[] Colors = new ColorTargetResolution[RenderingState.ColorAttachmentCapacity];
    public readonly uint[] ColorSlots = new uint[RenderingState.ColorAttachmentCapacity];
    public DepthTargetState? Depth;
    public bool WritesStencil;
    public bool PixelActive;
    // The context fields the colours and depth above were resolved from (TargetInputs.Matches).
    public TargetInputs Inputs;

    public ulong ValidatedContextStamp;
    public ulong ValidatedUserConfigStamp;

    public DynamicStateKey DynamicKey;
    public DynamicDrawState Dynamic;
}

internal readonly record struct DynamicStateKey(
    ulong ContextStamp,
    ulong DynamicStamp,
    uint TargetVersion,
    uint BlendExportMasks,
    uint ColorCount,
    uint BoundSlots,
    bool FirstColorFound,
    bool DepthFound);

internal sealed class KeptPipeline
{
    public bool Valid;
    public PipelineKey Key;
    public RenderingState Rendering;
    public PipelineHandle Handle;

    public bool Matches(in PipelineKey key, in RenderingState rendering, uint colorCount) =>
        Valid && (PipelineKey.ByContent
            ? Key.SamePipelineAs(in key) && PipelineKey.SamePipelineRendering(in Rendering, in rendering, colorCount)
            : Key == key && Rendering.Equals(rendering));
}

// The pipelines of the last few distinct draw shapes, most recent first. Draws that alternate between two or three
// materials found a one-entry memo holding the other one and looked the pipeline up in full (key fill, hash, dictionary
// probe) every time. A hit is exactly the one-entry test against an older entry: the key holds the register stamps,
// so nothing that changed since an entry was kept can match it, and pipelines are never evicted from the cache.
// SHARPEMU_PIPELINE_MEMO_WAYS=1 keeps the previous draw's pipeline only, as before.
internal sealed class KeptPipelineSet
{
    public const int DefaultWays = 4;
    public const int MaxWays = 16;

    internal static readonly int ConfiguredWays =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_PIPELINE_MEMO_WAYS"), out var ways)
            ? Math.Clamp(ways, 1, MaxWays)
            : DefaultWays;

    private readonly KeptPipeline[] _entries;

    public KeptPipelineSet(int ways)
    {
        _entries = new KeptPipeline[Math.Clamp(ways, 1, MaxWays)];
        for (var index = 0; index < _entries.Length; index++)
        {
            _entries[index] = new KeptPipeline();
        }
    }

    public int Ways => _entries.Length;

    /// <summary>The most recent entry (the one-entry memo's), valid or not.</summary>
    public KeptPipeline Latest => _entries[0];

    /// <summary>
    /// The kept pipeline of a draw with this key and rendering, moved to the front; position is where it was found
    /// (0: the previous draw's), -1 when none matches.
    /// </summary>
    public bool TryFind(in PipelineKey key, in RenderingState rendering, uint colorCount, out PipelineHandle handle, out int position)
    {
        for (var index = 0; index < _entries.Length; index++)
        {
            var entry = _entries[index];
            if (!entry.Valid)
            {
                break;
            }

            if (entry.Matches(in key, in rendering, colorCount))
            {
                if (index != 0)
                {
                    Array.Copy(_entries, 0, _entries, 1, index);
                    _entries[0] = entry;
                }

                handle = entry.Handle;
                position = index;
                return true;
            }
        }

        handle = default;
        position = -1;
        return false;
    }

    /// <summary>Keeps a resolved pipeline at the front, dropping the least recent entry when all are in use.</summary>
    public void Remember(in PipelineKey key, in RenderingState rendering, PipelineHandle handle)
    {
        var last = _entries[^1];
        Array.Copy(_entries, 0, _entries, 1, _entries.Length - 1);
        _entries[0] = last;
        last.Key = key;
        last.Rendering = rendering;
        last.Handle = handle;
        last.Valid = true;
    }
}

internal readonly record struct PipelineKey(
    ulong ContextStamp,
    ulong DynamicStamp,
    uint TargetVersion,
    uint ColorCount,
    uint BoundSlots,
    bool DepthBound,
    VertexAttributeResource[] VertexAttributes,
    VertexInputBuffer[] VertexBuffers,
    uint[]? PixelInterpolators,
    ulong VertexProgram,
    ulong PixelProgram,
    int Topology,
    bool PrimitiveRestart,
    bool DisableBlending)
{
    // SHARPEMU_PIPELINE_MEMO_BY_CONTENT=0 keeps the previous draw's pipeline only for the very same vertex
    // tables and attachments.
    internal static readonly bool ByContent =
        Environment.GetEnvironmentVariable("SHARPEMU_PIPELINE_MEMO_BY_CONTENT") != "0";

    // The same pipeline as the other key's draw: the vertex tables are compared by what a pipeline takes
    // from them (each buffer's stride and step rate, each attribute's offset and buffer; ShaderPipelineCache.
    // FillVertexInputState), since every draw rebuilds them with its own buffer addresses.
    public bool SamePipelineAs(in PipelineKey other) =>
        ContextStamp == other.ContextStamp && DynamicStamp == other.DynamicStamp && TargetVersion == other.TargetVersion &&
        ColorCount == other.ColorCount && BoundSlots == other.BoundSlots && DepthBound == other.DepthBound &&
        VertexProgram == other.VertexProgram && PixelProgram == other.PixelProgram && Topology == other.Topology &&
        PrimitiveRestart == other.PrimitiveRestart && DisableBlending == other.DisableBlending &&
        SameBuffers(VertexBuffers, other.VertexBuffers) && SameAttributes(VertexAttributes, other.VertexAttributes) &&
        SameInterpolators(PixelInterpolators, other.PixelInterpolators);

    // What a pipeline takes from the attachments: their count, formats and sample count, not the views.
    public static bool SamePipelineRendering(in RenderingState first, in RenderingState second, uint colorCount)
    {
        if (first.ColorAttachmentCount != second.ColorAttachmentCount || first.Samples != second.Samples ||
            first.DepthFormat != second.DepthFormat || first.StencilFormat != second.StencilFormat)
        {
            return false;
        }

        for (var index = 0; index < colorCount; index++)
        {
            if (first.ColorAttachments[index].Format != second.ColorAttachments[index].Format)
            {
                return false;
            }
        }

        return true;
    }

    private static bool SameBuffers(VertexInputBuffer[] first, VertexInputBuffer[] second)
    {
        if (ReferenceEquals(first, second))
        {
            return true;
        }

        if (first.Length != second.Length)
        {
            return false;
        }

        for (var index = 0; index < first.Length; index++)
        {
            if (first[index].Stride != second[index].Stride || first[index].PerInstance != second[index].PerInstance)
            {
                return false;
            }
        }

        return true;
    }

    private static bool SameAttributes(VertexAttributeResource[] first, VertexAttributeResource[] second)
    {
        if (ReferenceEquals(first, second))
        {
            return true;
        }

        if (first.Length != second.Length)
        {
            return false;
        }

        for (var index = 0; index < first.Length; index++)
        {
            if (first[index].OffsetBytes != second[index].OffsetBytes || first[index].BufferIndex != second[index].BufferIndex)
            {
                return false;
            }
        }

        return true;
    }

    private static bool SameInterpolators(uint[]? first, uint[]? second) =>
        ReferenceEquals(first, second) ||
        (first is not null && second is not null && first.AsSpan().SequenceEqual(second));
}

// Everything ColorTargetResolver and DepthTargetResolver read from the context bank (the colour target words, the
// target mask, the depth words and the depth/stencil state fields beside them); the resolvers are pure functions of
// these, so a draw whose target registers were written again with the same values resolves the same targets. Floats
// are compared by their bits (a -0 clear value is not a +0 one). DrawResolutionInputsTests writes every context
// register and checks that one these fields do not cover leaves the resolved targets alone.
internal struct TargetInputs
{
    [InlineArray(ContextRegisters.ColorTargetCount)]
    internal struct ColorWords
    {
        private ColorTargetWords _first;
    }

    public ColorWords Colors;
    public uint RenderTargetMask;
    public DepthTargetWords Depth;
    public uint DepthClearBits;
    public uint DepthBoundsMinBits;
    public uint DepthBoundsMaxBits;
    public byte StencilClearValue;
    public StencilControlRegisters StencilControl;
    public StencilMaskRegisters StencilMask;
    public bool Captured;

    public void Capture(ContextRegisters context)
    {
        context.ColorTargets.AsSpan(0, ContextRegisters.ColorTargetCount).CopyTo(Colors);
        RenderTargetMask = context.RenderTargetMask;
        Depth = context.DepthTarget;
        DepthClearBits = BitConverter.SingleToUInt32Bits(context.DepthClearValue);
        DepthBoundsMinBits = BitConverter.SingleToUInt32Bits(context.DepthBoundsMin);
        DepthBoundsMaxBits = BitConverter.SingleToUInt32Bits(context.DepthBoundsMax);
        StencilClearValue = context.StencilClearValue;
        StencilControl = context.StencilControl;
        StencilMask = context.StencilMask;
        Captured = true;
    }

    public readonly bool Matches(ContextRegisters context)
    {
        if (!Captured || RenderTargetMask != context.RenderTargetMask || Depth != context.DepthTarget ||
            DepthClearBits != BitConverter.SingleToUInt32Bits(context.DepthClearValue) ||
            DepthBoundsMinBits != BitConverter.SingleToUInt32Bits(context.DepthBoundsMin) ||
            DepthBoundsMaxBits != BitConverter.SingleToUInt32Bits(context.DepthBoundsMax) ||
            StencilClearValue != context.StencilClearValue ||
            !SameBytes(in StencilControl, in context.StencilControl) || !SameBytes(in StencilMask, in context.StencilMask))
        {
            return false;
        }

        ReadOnlySpan<ColorTargetWords> colors = Colors;
        var current = context.ColorTargets;
        for (var slot = 0; slot < colors.Length; slot++)
        {
            if (colors[slot] != current[slot])
            {
                return false;
            }
        }

        return true;
    }

    // Both register structs are bytes only: no padding, so their bytes are their value.
    private static bool SameBytes<T>(in T left, in T right) where T : unmanaged =>
        MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in left)).SequenceEqual(MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in right)));
}
