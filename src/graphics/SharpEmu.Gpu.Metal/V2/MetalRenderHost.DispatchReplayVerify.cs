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
// The pointer to a flattened table names an upload of the table (a replay binds the sealed dispatch's upload of the same
// words, or uploads the new words; the full path uploads them again), so it is not compared by its value: the bytes it
// points at are. The replayed argument buffer's pointer is followed into the ring and those bytes must equal the bytes the
// full bind's pointer names, which must equal the stage's table words as the full path pads them (an independent
// recompute). A replay that left the argument buffer naming an older table is caught there.
// The first difference counts a mismatch (dispatch_replay_host=(...,verify_mismatch=N)) and stops with a fatal error
// naming the field.
// A replay that kept its capture (the normal mode serves the next dispatch from it again, BuffersRebound included) keeps
// it here too: the full bind in between would otherwise recapture after every replay, and a chain of replays of a
// replay-updated capture would never be checked. The bindings object is the host's one per stage, which the full bind
// rewrote with what the compare just found equal, so the capture is put back as the replay left it (commit count and
// stage preparation count), not recaptured.
internal sealed partial class MetalRenderHost
{
    // The stage the last dispatch replay bound, until the snapshot takes it.
    private MetalStageBindings? _dispatchReplayVerifyStage;

    private long _dispatchReplaysVerified;

    // Replays verify compared (window, for the stats line), mismatches found, and captures it kept across the full bind.
    private long _dispatchReplaysVerifiedWindow;
    private long _dispatchReplayVerifyMismatches;
    private long _dispatchReplayVerifyKept;
    private long _dispatchReplayVerifyKeptWindow;

    /// <summary>Verify mismatches found (each also a fatal error), for tests.</summary>
    internal long DispatchReplayVerifyMismatches => _dispatchReplayVerifyMismatches;

    /// <summary>Captures verify kept across the full bind, so the next replay starts from the replay's capture, for tests.</summary>
    internal long DispatchReplayVerifyKeptCaptures => _dispatchReplayVerifyKept;

    /// <summary>
    /// Test seam: an argument buffer a dispatch replay writes again (a new flattened table, a moved buffer) names the last
    /// table upload before it, the sealed dispatch's, instead of this dispatch's table (the stale-table bug the verify
    /// table compare exists for).
    /// </summary>
    internal bool DispatchReplayStaleTableForTest { get; set; }

    // Inside TryReplayDispatchCore's binding (for the seam above), and the last flattened-table upload's address.
    private bool _replayingDispatch;
    private ulong _lastFlattenedTableUpload;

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
        public required byte[]?[] TableBytes;
        public required byte[]? Argument;
        public required byte[]? Push;

        // The replay kept its capture (capture.Commit was the last commit): verify puts it back after the full bind.
        public required bool KeepCapture;
    }

    public object? SnapshotDispatchReplay()
    {
        if (_dispatchReplayVerifyStage is not { } stage)
        {
            return null;
        }

        _dispatchReplayVerifyStage = null;
        var layout = stage.Program.Bindings!;
        var argument = BoundArgumentBytes(layout);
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
            TableBytes = PointedTableBytes(stage, layout, argument),
            Argument = argument,
            Push = BoundPushBytes(),
            KeepCapture = _dispatchReplay.Commit == _replayCommits,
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
        CompareReplayed(replayed, "push_data", replayed.Push ?? [], BoundPushBytes() ?? []);

        var argument = BoundArgumentBytes(layout);
        var tables = PointedTableBytes(stage, layout, argument);
        var expected = ExpectedTableBytes(stage);
        if (replayed.TableBytes.Length != tables.Length)
        {
            throw DispatchReplayMismatch(replayed, "flattened_table.count", (ulong)replayed.TableBytes.Length, (ulong)tables.Length);
        }

        for (var table = 0; table < tables.Length; table++)
        {
            // The full bind's upload against the table as the full path pads it, then the replay's upload against both.
            CompareTableBytes(replayed, $"flattened_table[{table}].full", tables[table], expected);
            CompareTableBytes(replayed, $"flattened_table[{table}]", replayed.TableBytes[table], expected);
        }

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
        _dispatchReplaysVerifiedWindow++;
        if (replayed.KeepCapture && _dispatchReplay.Commit >= 0)
        {
            // The normal mode keeps serving this capture; so does verify (see the file comment).
            _dispatchReplay.Commit = _replayCommits;
            var captured = _dispatchReplay.Stages[0];
            captured.Prepares = _stagePrepares[captured.StageIndex];
            _dispatchReplayVerifyKept++;
            _dispatchReplayVerifyKeptWindow++;
        }
    }

    // Per flattened-table pointer field of the argument buffer (in plan order), the bytes it points at, as many as the
    // stage's table takes padded (UploadFlattenedTable); null when the pointer names no ring range that long.
    private byte[]?[] PointedTableBytes(MetalStageBindings stage, BindingLayout layout, byte[]? argument)
    {
        if (argument is null)
        {
            return [];
        }

        var size = (ulong)ExpectedTableBytes(stage).Length;
        var tables = new List<byte[]?>(1);
        foreach (var field in ArgumentPlanOf(layout).Fields)
        {
            if (field.Kind != DescriptorBindingKind.FlattenedResourceTable || field.FieldKind != MslArgumentFieldKind.Pointer)
            {
                continue;
            }

            var offset = (int)field.ByteOffset;
            if (offset + sizeof(ulong) > argument.Length)
            {
                tables.Add(null);
                continue;
            }

            var pointer = System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(argument.AsSpan(offset, sizeof(ulong)));
            var bytes = _guestMemory.RingSpanAt(pointer, size);
            tables.Add(bytes.IsEmpty ? null : bytes.ToArray());
        }

        return [.. tables];
    }

    // The bytes UploadFlattenedTable writes for the stage's table: its words, zero-padded to the program's fixed slots,
    // and to the 16-byte minimum upload. Recomputed from the stage, not read from any upload.
    private static byte[] ExpectedTableBytes(MetalStageBindings stage)
    {
        var table = stage.StageResources.Resources.FlattenedResourceTable;
        var words = Math.Max((uint)table.Length, stage.Program.FlattenedTableMinimumWords);
        var bytes = new byte[Math.Max(words * sizeof(uint), 16)];
        System.Runtime.InteropServices.MemoryMarshal.AsBytes(table.AsSpan()).CopyTo(bytes);
        return bytes;
    }

    private void CompareTableBytes(DispatchReplaySnapshot replayed, string field, byte[]? bound, byte[] expected)
    {
        if (bound is null)
        {
            throw DispatchReplayMismatch(replayed, field + ".ring", 0UL, (ulong)expected.Length);
        }

        CompareReplayed(replayed, field, bound, expected);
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
        _dispatchReplayVerifyMismatches++;
        var message = $"[METAL-V2][DISPATCH_REPLAY] verify mismatch field={field} replay={replay} full={full} " +
            $"program=0x{replayed.ProgramHash:X16} serial={_submissionSerial}.";
        Console.Error.WriteLine(message);
        return Fatal(message);
    }
}
