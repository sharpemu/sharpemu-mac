// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;

namespace SharpEmu.Libs.Gpu.Rendering;

/// <summary>
/// Everything the description of a graphics pipeline is filled from (ShaderPipelineCache.FillGraphicsState), as words: the
/// registers as they stand, not what they resolve to, so building it takes copies and no decisions. Draws with equal words
/// (and equal vertex input tables, PipelineMemo) fill equal descriptions. By value and not by register stamp: a title that
/// alternates between a few materials writes the same values again, and every pass has target versions of its own.
/// PipelineMemoTests writes every context register and holds the fill against these words.
/// </summary>
internal struct PipelineMemoKey
{
    [InlineArray(RenderingState.ColorAttachmentCapacity)]
    internal struct SlotWords
    {
        private ulong _first;
    }

    public ulong VertexProgram;
    public ulong PixelProgram;
    // CB_BLENDn_CONTROL of each attachment's slot, decoded (eight bytes).
    public SlotWords Blends;
    // CB_COLORn_INFO, the host format, and in Slots the slot and the export mapping.
    public SlotWords Targets;
    public SlotWords Slots;
    // SPI_SHADER_COL_FORMAT as the context has it and as the pixel stage's inputs were resolved with it.
    public ulong OutputModes;
    public ulong PixelOutputModes;
    // CB_TARGET_MASK and CB_SHADER_MASK.
    public ulong Masks;
    public ulong DepthFormats;
    public ulong Samples;
    public ulong StencilOperations;
    public ulong DepthBounds;
    public ulong Flags;

    public static PipelineMemoKey Of(ReadOnlySpan<ColorTargetState> colors, in DepthAttachmentState depth, PixelInputInfo? pixelInput,
        ContextRegisters context, in RenderingState rendering, GpuPrimitiveTopology topology, bool primitiveRestart, bool disableBlending,
        ulong vertexProgram, ulong pixelProgram)
    {
        var key = default(PipelineMemoKey);
        key.VertexProgram = vertexProgram;
        var shaderInterface = context.ShaderInterface;
        for (var index = 0; index < colors.Length; index++)
        {
            ref readonly var color = ref colors[index];
            var slot = (int)color.Slot;
            key.Blends[index] = Word(context.BlendControls[slot]);
            key.Targets[index] = context.ColorTargets[slot].Info | ((ulong)(uint)rendering.ColorAttachments[index].Format << 32);
            key.Slots[index] = (uint)slot | ((ulong)color.Resolution.ExportMapping.Packed << 32);
        }

        key.OutputModes = Word(shaderInterface.TargetOutputModes);
        key.Masks = context.RenderTargetMask | ((ulong)shaderInterface.ColorShaderMask << 32);
        key.DepthFormats = (uint)rendering.DepthFormat | ((ulong)(uint)rendering.StencilFormat << 32);
        key.Samples = rendering.Samples | ((ulong)rendering.ColorSamples << 16) | ((ulong)rendering.SubstitutedColorSamples << 32) |
            ((ulong)context.AntialiasingConfig.SampleCountLog2 << 48);
        ref readonly var mode = ref context.RasterMode;
        var flags = (uint)topology | Bit(primitiveRestart, 8) | Bit(disableBlending, 9) | Bit(shaderInterface.AlphaToMask, 10) |
            Bit(context.Clip.DirectXClipSpace, 11) | Bit(HostViewportTransform.DepthClipOf(context), 12) |
            Bit(mode.CullFront, 13) | Bit(mode.CullBack, 14) | Bit(mode.FrontFaceClockwise, 15) | Bit(mode.ProvokingVertexLast, 16) |
            ((ulong)mode.PolygonMode << 17) | ((ulong)mode.FrontPolygonType << 20) | ((ulong)mode.BackPolygonType << 23) |
            // The slot a program stores the primitive id to depends on every colour slot, bound or not.
            ((ulong)(uint)(ObjectIdOutput.SlotFor(context) + 1) << 26) |
            Bit(MipStatistics.TitleUsesCounters, 31) | ((ulong)(uint)colors.Length << 32);
        if (pixelInput is not null)
        {
            key.PixelProgram = pixelProgram;
            key.PixelOutputModes = Word(pixelInput.TargetOutputModes);
            flags |= Bit(true, 36) | Bit(pixelInput.SampleShading, 37);
        }

        if (depth.HasTarget)
        {
            var state = depth.Target.State;
            flags |= Bit(true, 38) | Bit(state.DepthBoundsTestEnabled, 39) | Bit(state.StencilTestEnabled, 40);
            // Without its test neither is part of the pipeline (NormalizeStaticParameters).
            if (state.DepthBoundsTestEnabled)
            {
                key.DepthBounds = BitConverter.SingleToUInt32Bits(state.DepthMinBounds) |
                    ((ulong)BitConverter.SingleToUInt32Bits(state.DepthMaxBounds) << 32);
            }

            if (state.StencilTestEnabled)
            {
                key.StencilOperations = Word(state.FrontOperations) | ((ulong)Word(state.BackOperations) << 32);
            }
        }

        key.Flags = flags;
        return key;
    }

    private static ulong Bit(bool value, int position) => value ? 1ul << position : 0;

    private static ulong Word(BlendRegisters blend) => Unsafe.BitCast<BlendRegisters, ulong>(blend);

    private static ulong Word(byte[] modes) => MemoryMarshal.Read<ulong>(modes);

    private static uint Word(StencilOperations operations) =>
        (uint)operations.FailOperation | ((uint)operations.PassOperation << 8) | ((uint)operations.DepthFailOperation << 16) |
        ((uint)operations.Compare << 24);

    [UnscopedRef]
    public readonly ReadOnlySpan<ulong> Words => MemoryMarshal.Cast<PipelineMemoKey, ulong>(new ReadOnlySpan<PipelineMemoKey>(in this));

    public readonly bool Same(in PipelineMemoKey other) => Words.SequenceEqual(other.Words);

    public readonly int Hash()
    {
        var hash = 0x9E3779B97F4A7C15ul;
        foreach (var word in Words)
        {
            hash = BitOperations.RotateLeft(hash ^ word, 27) * 0xC2B2AE3D27D4EB4Ful;
        }

        return (int)(hash >> 32);
    }
}

/// <summary>
/// The pipelines of the last draws by PipelineMemoKey and vertex input tables (SHARPEMU_PIPELINE_MEMO): a draw whose words are
/// an earlier draw's takes its pipeline without filling and hashing the description the pipeline cache is keyed by. The cache
/// never drops or replaces a pipeline, so an entry holds for as long as the cache; another draw's entry in the same place is
/// only asked for again. A tessellated draw has more in its description than these words and is not looked up.
/// </summary>
internal sealed class PipelineMemo
{
    internal const int Capacity = 1024;

    private struct Entry
    {
        public PipelineMemoKey Key;
        public VertexInputBuffer[]? Buffers;
        public VertexAttributeResource[]? Attributes;
        public PipelineHandle Handle;
    }

    private static readonly ThreadCounter _hits = new();
    private static readonly ThreadCounter _missed = new();
    private static readonly ThreadCounter _replaced = new();
    private static readonly ThreadCounter _verified = new();
    private static readonly ThreadCounter _raced = new();
    private readonly Entry[] _entries = new Entry[Capacity];

    internal static string TakeReport() => FormattableString.Invariant(
        $"pipe_memo=(hit={_hits.Take()},missed={_missed.Take()},replaced={_replaced.Take()},verified={_verified.Take()},verify_raced={_raced.Take()}) ");

    internal static void NoteVerified() => _verified.Increment();

    internal static void NoteRaced() => _raced.Increment();

    internal static bool Takes(VertexInputInfo vertexInput) => vertexInput.Tessellation is null;

    internal bool TryFind(in PipelineMemoKey key, int hash, VertexInputInfo vertexInput, out PipelineHandle handle)
    {
        ref readonly var entry = ref _entries[hash & (Capacity - 1)];
        if (entry.Buffers is null || !entry.Key.Same(in key) || !PipelineKey.SameBuffers(entry.Buffers, vertexInput.Buffers) ||
            !PipelineKey.SameAttributes(entry.Attributes!, vertexInput.Attributes))
        {
            _missed.Increment();
            handle = default;
            return false;
        }

        _hits.Increment();
        handle = entry.Handle;
        return true;
    }

    internal void Keep(in PipelineMemoKey key, int hash, VertexInputInfo vertexInput, PipelineHandle handle)
    {
        ref var entry = ref _entries[hash & (Capacity - 1)];
        if (entry.Buffers is not null)
        {
            _replaced.Increment();
        }

        entry.Key = key;
        entry.Buffers = vertexInput.Buffers;
        entry.Attributes = vertexInput.Attributes;
        entry.Handle = handle;
    }
}
