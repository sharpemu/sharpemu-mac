// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// SHARPEMU_DISPATCH_REPLAY=verify (RenderRecorder.TryReplayDispatch): after a dispatch was replayed, what the replay bound
// is taken here (SnapshotDispatchReplay), the engine binds the same dispatch in full (PrepareBindings, BindResources,
// CommitBindings), and VerifyDispatchReplay compares the two field by field: every buffer range and bound length, every
// texture and sampler with its resource id, the shader data, every byte of the argument buffer and of the push-data block.
// The first difference stops with a fatal error naming the field. One field is not compared by its bytes: the pointer to a
// flattened table, which names an upload of the table (a replay binds the sealed dispatch's upload of the same words, or
// uploads the new words; the full path uploads them again), so the words themselves are compared instead.
internal sealed partial class MetalRenderHost
{
    // The stage the last dispatch replay bound, until the snapshot takes it.
    private MetalStageBindings? _dispatchReplayVerifyStage;

    private long _dispatchReplaysVerified;

    /// <summary>Replayed dispatches compared with their full binding (SHARPEMU_DISPATCH_REPLAY=verify), for tests.</summary>
    internal long VerifiedDispatchReplays => _dispatchReplaysVerified;

    private sealed class DispatchReplaySnapshot
    {
        public required ulong ProgramHash;
        public required BindingLayout Layout;
        public required MetalGuestRange[] Buffers;
        public required uint[] BufferLengths;
        public required nint[] Textures;
        public required ulong[] TextureIds;
        public required nint[] Samplers;
        public required ulong[] SamplerIds;
        public required uint[] ShaderData;
        public required uint[] Table;
        public required byte[]? Argument;
        public required byte[]? Push;
    }

    public object? SnapshotDispatchReplay()
    {
        if (_dispatchReplayVerifyStage is not { } stage)
        {
            return null;
        }

        _dispatchReplayVerifyStage = null;
        var layout = stage.Program.Bindings!;
        return new DispatchReplaySnapshot
        {
            ProgramHash = stage.Program.Hash,
            Layout = layout,
            Buffers = stage.Buffers.AsSpan(0, stage.BufferCount).ToArray(),
            BufferLengths = stage.BufferLengths.AsSpan(0, stage.BufferCount).ToArray(),
            Textures = stage.Textures.AsSpan(0, stage.ImageCount).ToArray(),
            TextureIds = stage.TextureIds.AsSpan(0, stage.ImageCount).ToArray(),
            Samplers = stage.Samplers.AsSpan(0, stage.SamplerCount).ToArray(),
            SamplerIds = stage.SamplerIds.AsSpan(0, stage.SamplerCount).ToArray(),
            ShaderData = stage.ShaderData.AsSpan(0, (int)layout.ShaderDataDwordCount).ToArray(),
            Table = stage.StageResources.Resources.FlattenedResourceTable.ToArray(),
            Argument = BoundArgumentBytes(layout),
            Push = BoundPushBytes(),
        };
    }

    public void VerifyDispatchReplay(object snapshot, IPreparedBindings fresh)
    {
        var replayed = (DispatchReplaySnapshot)snapshot;
        var stage = (MetalStageBindings)fresh;
        var layout = stage.Program.Bindings!;
        if (stage.Program.Hash != replayed.ProgramHash || !ReferenceEquals(layout, replayed.Layout))
        {
            throw DispatchReplayMismatch(replayed, "program", replayed.ProgramHash, stage.Program.Hash);
        }

        CompareReplayed(replayed, "buffer", replayed.Buffers, stage.Buffers.AsSpan(0, stage.BufferCount));
        CompareReplayed(replayed, "buffer_length", replayed.BufferLengths, stage.BufferLengths.AsSpan(0, stage.BufferCount));
        CompareReplayed(replayed, "texture", replayed.Textures, stage.Textures.AsSpan(0, stage.ImageCount));
        CompareReplayed(replayed, "texture_id", replayed.TextureIds, stage.TextureIds.AsSpan(0, stage.ImageCount));
        CompareReplayed(replayed, "sampler", replayed.Samplers, stage.Samplers.AsSpan(0, stage.SamplerCount));
        CompareReplayed(replayed, "sampler_id", replayed.SamplerIds, stage.SamplerIds.AsSpan(0, stage.SamplerCount));
        CompareReplayed(replayed, "shader_data", replayed.ShaderData, stage.ShaderData.AsSpan(0, (int)layout.ShaderDataDwordCount));
        CompareReplayed(replayed, "flattened_table", replayed.Table, stage.StageResources.Resources.FlattenedResourceTable);
        CompareReplayed(replayed, "push_data", replayed.Push ?? [], BoundPushBytes() ?? []);

        var argument = BoundArgumentBytes(layout);
        if ((replayed.Argument is null) != (argument is null))
        {
            throw DispatchReplayMismatch(replayed, "argument_buffer", replayed.Argument is null ? 0UL : 1UL, argument is null ? 0UL : 1UL);
        }

        if (argument is not null)
        {
            foreach (var field in ArgumentPlanOf(layout).Fields)
            {
                if (field.Kind == DescriptorBindingKind.FlattenedResourceTable && field.FieldKind == MslArgumentFieldKind.Pointer)
                {
                    continue;
                }

                var offset = (int)field.ByteOffset;
                var size = (int)Math.Min(field.ByteSize, (uint)Math.Max(0, argument.Length - offset));
                CompareReplayed(replayed, $"argument.{field.Name}", replayed.Argument!.AsSpan(offset, size), argument.AsSpan(offset, size));
            }
        }

        _dispatchReplaysVerified++;
    }

    // The compute stage's argument buffer as bound now, or null when the stage has none.
    private byte[]? BoundArgumentBytes(BindingLayout layout)
    {
        if (!_stageArgumentValid[StageCompute])
        {
            return null;
        }

        var size = (ulong)Math.Max(ArgumentPlanOf(layout).Layout.ByteSize, 16u);
        var bytes = _guestMemory.RingSpan(new MetalGuestRange(_stageArgumentBuffers[StageCompute], _stageArgumentOffsets[StageCompute], size, 0));
        return bytes.IsEmpty ? throw Fatal("A replayed dispatch's argument buffer is not a ring range.") : bytes.ToArray();
    }

    private byte[]? BoundPushBytes()
    {
        if (!_hasPushData)
        {
            return null;
        }

        var bytes = _guestMemory.RingSpan(new MetalGuestRange(_pushBuffer, _pushOffset, PushData.ByteSize, 0));
        return bytes.IsEmpty ? throw Fatal("A replayed dispatch's push data is not a ring range.") : bytes.ToArray();
    }

    private void CompareReplayed<T>(DispatchReplaySnapshot replayed, string field, ReadOnlySpan<T> replay, ReadOnlySpan<T> full)
        where T : IEquatable<T>
    {
        if (replay.Length != full.Length)
        {
            throw DispatchReplayMismatch(replayed, field + ".count", (ulong)replay.Length, (ulong)full.Length);
        }

        for (var index = 0; index < replay.Length; index++)
        {
            if (!replay[index].Equals(full[index]))
            {
                throw DispatchReplayMismatch(replayed, $"{field}[{index}]", replay[index], full[index]);
            }
        }
    }

    private Exception DispatchReplayMismatch<T>(DispatchReplaySnapshot replayed, string field, T replay, T full)
    {
        var message = $"[METAL-V2][DISPATCH_REPLAY] verify mismatch field={field} replay={replay} full={full} " +
            $"program=0x{replayed.ProgramHash:X16} serial={_submissionSerial}.";
        Console.Error.WriteLine(message);
        return Fatal(message);
    }
}
