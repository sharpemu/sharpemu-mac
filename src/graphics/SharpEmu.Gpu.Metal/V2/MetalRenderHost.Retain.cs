// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Retained draw records on the Metal host (DrawRetain, RenderRecorder.Retain.cs): the draw replay's capture
/// (MetalRenderHost.Replay.cs) kept beyond its submission and pass, for a later draw whose replay-compared content
/// (programs, descriptor and table words, vertex input) is the same.
///
/// The adjacent replay may reuse what the sealed draw bound as it is, because nothing it names can have moved within
/// one submission and pass while the image epochs stand. A retained capture is used in another submission and pass, so
/// nothing of what it bound is reused unchecked; it skips only the descriptor decode and lookups, and binds the way the
/// full path's memo hits bind:
/// <list type="bullet">
/// <item>Textures: each image of each stage was a texture-memo hit or was stamped by its acquire (CaptureStage refuses
/// anything else: storage images, movie planes, unstamped, bindless, device addresses). The capture keeps the image,
/// request, view and stamp; the retained draw confirms each with MetalImageCache.TryReacquireTextureViewHeld, which is
/// what BindResources does for a memo hit (ReacquireMemoRun) and does its per-submission bookkeeping (touch, resident
/// levels, use serial). While the stamp holds, an acquire of the same request picks the same image and view (the
/// texture memo's rule), so the same view is bound. A stamp that no longer holds refuses (images).</item>
/// <item>Read-only storage buffers and vertex streams: looked up in the read-binding memo, as BindStageStorageBuffer and
/// ObtainBuffer do for a memo hit; any other answer than the captured range refuses (buffers, vertex). Vertex streams'
/// clamps are asked again (vertex_clamp).</item>
/// <item>Samplers: the captured handles; equal sampler words and equal image requests resolve to the same sampler.</item>
/// <item>The stage objects are the capture's own copies (the host's per-kind ones are prepared again by every draw), with
/// this draw's stage resources and its user data patched into the shader data; CommitBindings then writes their
/// argument buffers into this command buffer (uploading the flattened table again), publishes the push data and notes
/// the join and buffer-word stages, exactly as for a full draw.</item>
/// </list>
/// Every check runs before anything is bound; a refusal is counted by name (DrawRetain) and the draw takes the full path.
/// Under SHARPEMU_DRAW_RETAIN=verify the checks run, the argument bytes, push data and vertex buffers the retained draw
/// would bind are worked out, the draw takes the full path, and VerifyRetainedDraw compares.
/// </summary>
internal sealed partial class MetalRenderHost
{
    // An image of a retained stage: its request is the clone's Requests[index] (kept once).
    private readonly record struct RetainedImage(ResourceSlotIdentifier Image, MetalImageCache.TextureMemoStamp Stamp);

    private sealed class RetainedStage
    {
        public MetalStageBindings Bindings = null!;
        public int StageIndex;
        public BindingLayout Layout = null!;
        public uint UserDataBase;
        public RetainedImage[] Images = [];
        public int ReadCount;
        public int[] ReadIndex = [];
        public ulong[] ReadAddress = [];
        public ulong[] ReadRequested = [];
        public MetalGuestRange[] ReadRange = [];
    }

    private sealed class RetainedDrawCapture
    {
        public RetainedStage[] Stages = [];
        public int VertexCount;
        public nint[] VertexBuffers = [];
        public ulong[] VertexOffsets = [];
        public ReplayObtain[] Obtains = [];
        public ulong[] ObtainRequested = [];
        // The sampler generation the captured sampler handles belong to.
        public long SamplerGeneration;
    }

    private long _drawRetainsServed;

    // The stage objects a retained draw committed, per stage kind, and the PrepareBindings count they stand for: until
    // the next PrepareBindings of that kind they, not the per-kind objects, are the prepared stages (a replay of the
    // retained draw restores them too). PreparedStageBindings answers for code that reads the prepared stage.
    private readonly MetalStageBindings?[] _retainedStages = new MetalStageBindings?[StageCount];
    private readonly long[] _retainedStagePrepares = new long[StageCount];

    /// <summary>The stage object prepared for a stage kind: a retained draw's own while no PrepareBindings ran since.</summary>
    private MetalStageBindings PreparedStageBindings(int stageIndex) =>
        _retainedStages[stageIndex] is { } retained && _retainedStagePrepares[stageIndex] == _stagePrepares[stageIndex]
            ? retained
            : _stageBindings[stageIndex];

    /// <summary>Tests (=verify): runs on each stage's expected argument bytes before they are kept, as a binding that
    /// differs from the full path's would.</summary>
    internal Action<byte[]>? RetainExpectedArgumentsProbe { get; set; }
    private long _drawRetainCaptures;

    /// <summary>Draws bound from a retained capture and captures made, for tests.</summary>
    internal (long Served, long Captures) RetainCounts => (_drawRetainsServed, _drawRetainCaptures);

    // =verify: what TryRetainDraw(verifyOnly) worked out, compared by VerifyRetainedDraw after the full path.
    private readonly List<(int StageIndex, byte[] Arguments, bool[] Masked)> _retainExpectedArguments = [];
    private uint[]? _retainExpectedPush;
    private nint[] _retainExpectedVertexBuffers = [];
    private ulong[] _retainExpectedVertexOffsets = [];
    private long _retainExpectedCommits = -1;
    private ulong _retainExpectedSerial;
    private long _retainVerifySkipped;

    /// <summary>=verify comparisons skipped because the full path bound nothing (left out while compiling) or committed
    /// the command buffer after the expectation was worked out, for tests.</summary>
    internal long RetainVerifySkipped => _retainVerifySkipped;

    /// <summary>Tests: runs at the start of TryRetainDraw, before any check, as work between two draws would.</summary>
    internal Action? RetainProbe { get; set; }

    /// <summary>Tests: the host's samplers released and made anew (DisposePipelines), as far as captures can tell.</summary>
    internal void AdvanceSamplerGenerationForTest() => _samplerGeneration++;

    /// <summary>Tests: runs once TryRetainDraw(verifyOnly) has worked out what the capture would bind.</summary>
    internal Action? RetainExpectedProbe { get; set; }

    object? IRenderHost.CaptureRetainedDraw(out DrawRetain.CaptureRefusal refusal)
    {
        var capture = _drawReplay;
        if (!DrawRetain.Enabled)
        {
            refusal = DrawRetain.CaptureRefusal.HostOff;
            return null;
        }

        // The capture of the draw just sealed: SealDrawReplay captured the last CommitBindings.
        if (!capture.Sealed)
        {
            refusal = DrawRetain.CaptureRefusal.Unsealed;
            return null;
        }

        if (capture.Commit != _replayCommits || capture.Serial != _submissionSerial)
        {
            refusal = DrawRetain.CaptureRefusal.Stale;
            return null;
        }

        var retained = new RetainedDrawCapture { Stages = new RetainedStage[capture.StageCount] };
        for (var position = 0; position < capture.StageCount; position++)
        {
            var stage = capture.Stages[position];
            var bindings = stage.Bindings;
            var images = new RetainedImage[bindings.ImageCount];
            for (var index = 0; index < images.Length; index++)
            {
                // The view bound, with the memo entry that stamped it: a hit's own, or the one its acquire stored.
                var entry = bindings.MemoHits[index] ??
                    (_textureMemo.TryGetValue(bindings.MemoKeys[index], out var stored) ? stored : null);
                if (entry is null || entry.Texture != bindings.Textures[index] || entry.ResourceId != bindings.TextureIds[index] ||
                    entry.Image != bindings.Images[index] && bindings.MemoHits[index] is null ||
                    bindings.MipTextures[index] is not null)
                {
                    refusal = DrawRetain.CaptureRefusal.Images;
                    return null;
                }

                images[index] = new RetainedImage(entry.Image, entry.Stamp);
            }

            var clone = CloneStageBindings(bindings);
            for (var index = 0; index < images.Length; index++)
            {
                // The request of every image in the clone's own array (RequestAt reads it once MemoHits is null), and no
                // reference to the memo entries, which later draws re-stamp in place.
                clone.Requests[index] = bindings.RequestAt(index);
                clone.MemoHits[index] = null;
            }

            retained.Stages[position] = new RetainedStage
            {
                Bindings = clone,
                StageIndex = stage.StageIndex,
                Layout = stage.Layout,
                UserDataBase = stage.UserDataBase,
                Images = images,
                ReadCount = stage.ReadCount,
                ReadIndex = stage.ReadIndex.AsSpan(0, stage.ReadCount).ToArray(),
                ReadAddress = stage.ReadAddress.AsSpan(0, stage.ReadCount).ToArray(),
                ReadRequested = stage.ReadRequested.AsSpan(0, stage.ReadCount).ToArray(),
                ReadRange = stage.ReadRange.AsSpan(0, stage.ReadCount).ToArray(),
            };
        }

        retained.VertexCount = capture.VertexCount;
        retained.VertexBuffers = capture.VertexBuffers.AsSpan(0, capture.VertexCount).ToArray();
        retained.VertexOffsets = capture.VertexOffsets.AsSpan(0, capture.VertexCount).ToArray();
        retained.Obtains = capture.Obtains.AsSpan(0, capture.ObtainCount).ToArray();
        retained.ObtainRequested = capture.ObtainRequested.AsSpan(0, capture.ObtainCount).ToArray();
        retained.SamplerGeneration = _samplerGeneration;
        _drawRetainCaptures++;
        refusal = DrawRetain.CaptureRefusal.Count;
        return retained;
    }

    // A stage object of the capture's own (the host's per-kind objects are prepared again by the next draw), its arrays
    // cut to the stage's counts: the per-kind arrays keep the largest capacity any stage needed.
    private static MetalStageBindings CloneStageBindings(MetalStageBindings source)
    {
        var images = source.ImageCount;
        var samplers = source.SamplerCount;
        var buffers = source.BufferCount;
        var shaderDwords = (int)source.Program.Bindings!.ShaderDataDwordCount;
        return new MetalStageBindings
        {
        StageResources = source.StageResources,
        Program = source.Program,
        Textures = source.Textures[..images],
        TextureLevels = source.TextureLevels[..images],
        TextureIds = source.TextureIds[..images],
        MipTextures = source.MipTextures[..images],
        MipTextureIds = source.MipTextureIds[..images],
        Samplers = source.Samplers[..samplers],
        SamplerIds = source.SamplerIds[..samplers],
        SamplerViewClasses = source.SamplerViewClasses[..samplers],
        Images = source.Images[..images],
        Requests = source.Requests[..images],
        IsStorage = source.IsStorage[..images],
        MemoHits = new TextureMemoEntry?[images],
        MemoWanted = new bool[images],
        MemoKeys = new TextureMemoKey[images],
        MemoPages = new long[images],
        Buffers = source.Buffers[..buffers],
        BufferLengths = source.BufferLengths[..buffers],
        ShaderData = source.ShaderData[..shaderDwords],
        CallRecordWords = source.CallRecordWords,
        CallRecordRanges = source.CallRecordRanges,
        BindlessTableAddresses = source.BindlessTableAddresses,
        HeapViews = source.HeapViews,
        ImageCount = source.ImageCount,
        SamplerCount = source.SamplerCount,
        BufferCount = source.BufferCount,
        Committed = source.Committed,
        MovieLuma = source.MovieLuma,
        MovieChroma = source.MovieChroma,
        };
    }

    DrawRetain.Refusal IRenderHost.TryRetainDraw(object captureObject, in PipelineHandle pipeline, in ShaderStageResources vertex,
        in ShaderStageResources pixel, bool pixelActive, bool verifyOnly)
    {
        RetainProbe?.Invoke();
        var capture = (RetainedDrawCapture)captureObject;
        if (!DrawRetain.Enabled)
        {
            return DrawRetain.Refusal.HostOff;
        }

        if (_commandBuffer == 0 || !_renderingActive)
        {
            return DrawRetain.Refusal.Rendering;
        }

        if (!ReadBindingTracesOff || !ReadBindingMemoEnabled)
        {
            return DrawRetain.Refusal.Traces;
        }

        if (_bindlessDeclarations.Count != 0)
        {
            return DrawRetain.Refusal.Bindless;
        }

        // While a host movie holds a frame, the full path substitutes decoded planes for the textures that match it.
        // The match follows the movie, which no capture stamp sees, so a capture made before the movie started would
        // keep sampling the guest texture. The full path decides it.
        if (_hostMovie.HasFrame)
        {
            return DrawRetain.Refusal.HostMovie;
        }

        // The captured sampler handles are released with their table (DisposePipelines); a capture from before that
        // would bind released objects. As the stage plan checks it (StagePlan.cs).
        if (capture.SamplerGeneration != _samplerGeneration)
        {
            return DrawRetain.Refusal.Samplers;
        }

        if (capture.Stages.Length != (pixelActive ? 2 : 1))
        {
            throw Fatal($"A retained draw capture has {capture.Stages.Length} stages for a draw with pixelActive={pixelActive}.");
        }

        foreach (var stage in capture.Stages)
        {
            var userData = stage.StageIndex == StageFragment ? pixel.Resources.UserData : vertex.Resources.UserData;
            if (stage.Layout.UsesPushData && !CanPatchUserData(stage.Layout, stage.UserDataBase, userData.Length))
            {
                return DrawRetain.Refusal.Patch;
            }
        }

        for (var index = 0; index < capture.Obtains.Length; index++)
        {
            if (ClampMappedSize(capture.Obtains[index].Address, capture.ObtainRequested[index]) != capture.Obtains[index].Size)
            {
                return DrawRetain.Refusal.VertexClamp;
            }
        }

        // The image cache's binding epoch and image set as the stages' binding begins, as BindResources reads them
        // (NoteReplayBindStart) before it acquires anything.
        var epoch = _imageCache.Epochs.Binding;
        var imageSet = _imageCache.ImageSetVersion;

        // The textures, as BindResources confirms memo hits (ReacquireMemoRun): one hold of the image cache lock.
        using (_imageCache.HoldForReacquire())
        {
            foreach (var stage in capture.Stages)
            {
                for (var index = 0; index < stage.Images.Length; index++)
                {
                    var image = stage.Images[index];
                    var stamp = image.Stamp;
                    if (!_imageCache.TryReacquireTextureViewHeld(image.Image, in stage.Bindings.Requests[index], in stamp))
                    {
                        return DrawRetain.Refusal.Images;
                    }
                }
            }
        }

        foreach (var stage in capture.Stages)
        {
            for (var read = 0; read < stage.ReadCount; read++)
            {
                if (!TryReadBindingMemo(stage.ReadAddress[read], stage.ReadRequested[read], computeStage: false, out var range) ||
                    range != stage.ReadRange[read])
                {
                    return DrawRetain.Refusal.Buffers;
                }

                if (ReadBindingMemoVerify)
                {
                    VerifyReadBinding(stage.ReadAddress[read], stage.ReadRequested[read], computeStage: false,
                        MetalWritebackCause.StorageDescriptor, range);
                }
            }
        }

        foreach (var obtain in capture.Obtains)
        {
            if (!TryReadBindingMemo(obtain.Address, obtain.Size, computeStage: false, out var range) ||
                (ulong)range.Buffer != obtain.Binding.Handle || range.Offset != obtain.Binding.Offset)
            {
                return DrawRetain.Refusal.Vertex;
            }

            if (ReadBindingMemoVerify)
            {
                VerifyReadBinding(obtain.Address, obtain.Size, computeStage: false, MetalWritebackCause.BufferBinding, range);
            }
        }

        // Everything stands. The stage objects take this draw's stage resources and user data.
        foreach (var stage in capture.Stages)
        {
            var bindings = stage.Bindings;
            bindings.StageResources = stage.StageIndex == StageFragment ? pixel : vertex;
            if (stage.Layout.UsesPushData)
            {
                _ = PatchUserData(bindings.ShaderData, stage.Layout, stage.UserDataBase, bindings.StageResources.Resources.UserData);
            }
        }

        if (verifyOnly)
        {
            ExpectRetainedBindings(capture);
            RetainExpectedProbe?.Invoke();
            return DrawRetain.Refusal.Count;
        }

        foreach (var stage in capture.Stages)
        {
            // BindResources' per-stage bookkeeping for the stage, its images all memoised (stamped) under this epoch.
            var bindings = stage.Bindings;
            var index = stage.StageIndex;
            _replayBindEpoch[index] = epoch;
            _replayBindImageSet[index] = imageSet;
            _replayStamped[index] = bindings.ImageCount >= 64 ? ulong.MaxValue : (1UL << bindings.ImageCount) - 1;
            _preparedStageMask |= 1 << index;
            _writtenViewRanges.Clear();
            BeginLabelStagedStage(null);
            _readOnlyBufferBinds += stage.ReadCount;
            _textureMemoHits += bindings.ImageCount;
            BindDeviceAddressRanges(bindings, bindings.Program.Resources!.Info, bindings.StageResources.Resources);
            bindings.Committed = false;
            _retainedStages[index] = bindings;
            _retainedStagePrepares[index] = _stagePrepares[index];
        }

        // The vertex streams' obtains, as AcquireVertexBuffers leaves them for the replay seal that follows.
        _replayClampCount = 0;
        _replayObtainCount = 0;
        _replayRecordsOverflowed = false;
        for (var index = 0; index < capture.Obtains.Length && index < ReplayRecordLimit; index++)
        {
            var obtain = capture.Obtains[index];
            _replayObtains[_replayObtainCount++] = obtain;
            _replayClamps[_replayClampCount++] = new ReplayClamp(obtain.Address, capture.ObtainRequested[index], obtain.Size);
        }

        Span<IPreparedBindings> stages = capture.Stages.Length == 1
            ? [capture.Stages[0].Bindings]
            : [capture.Stages[0].Bindings, capture.Stages[1].Bindings];
        CommitBindings(GpuBindPoint.Graphics, in pipeline, stages);
        capture.VertexBuffers.AsSpan().CopyTo(_vertexBuffers);
        capture.VertexOffsets.AsSpan().CopyTo(_vertexOffsets);
        _vertexBufferCount = capture.VertexCount;
        _drawRetainsServed++;
        return DrawRetain.Refusal.Count;
    }

    // =verify: the argument bytes CommitBindings would write for the capture's stages, its push data block and vertex
    // buffers, without leaving any of it bound (the argument writes are put back as they were).
    private void ExpectRetainedBindings(RetainedDrawCapture capture)
    {
        _retainExpectedArguments.Clear();
        Span<uint> pushData = stackalloc uint[(int)PushData.DwordCount];
        pushData.Clear();
        var hasPushData = false;
        foreach (var stage in capture.Stages)
        {
            var index = stage.StageIndex;
            var savedBuffer = _stageArgumentBuffers[index];
            var savedOffset = _stageArgumentOffsets[index];
            var savedValid = _stageArgumentValid[index];
            var savedDevice = _stageUsesDeviceAddresses[index];
            WriteArgumentBuffer(stage.Bindings, index);
            var plan = ArgumentPlanOf(stage.Layout);
            if (_stageArgumentValid[index])
            {
                var size = (ulong)Math.Max(plan.Layout.ByteSize, 16u);
                var bytes = _guestMemory.RingSpan(new MetalGuestRange(_stageArgumentBuffers[index], _stageArgumentOffsets[index], size, 0)).ToArray();
                RetainExpectedArgumentsProbe?.Invoke(bytes);
                _retainExpectedArguments.Add((index, bytes, MaskedArgumentBytes(plan, bytes.Length)));
            }
            else
            {
                _retainExpectedArguments.Add((index, [], []));
            }

            _stageArgumentBuffers[index] = savedBuffer;
            _stageArgumentOffsets[index] = savedOffset;
            _stageArgumentValid[index] = savedValid;
            _stageUsesDeviceAddresses[index] = savedDevice;
            if (stage.Layout.UsesPushData)
            {
                stage.Bindings.ShaderData.AsSpan(0, (int)stage.Layout.ShaderDataDwordCount).CopyTo(pushData[(int)stage.Layout.PushDataStartDword..]);
                hasPushData = true;
            }
        }

        _retainExpectedPush = hasPushData ? pushData.ToArray() : null;
        _retainExpectedVertexBuffers = capture.VertexBuffers;
        _retainExpectedVertexOffsets = capture.VertexOffsets;
        _retainExpectedCommits = _replayCommits;
        _retainExpectedSerial = SubmissionSerial;
    }

    // Bytes whose value is a ring address of this submission's own upload (the flattened table): equal only when both
    // writes found the same upload (ArgumentBufferReuse); otherwise compared as uploads of equal words, which the
    // engine compared (StageInputMismatch's table words), so they are left out of the byte comparison.
    private static bool[] MaskedArgumentBytes(ArgumentPlan plan, int length)
    {
        var masked = new bool[length];
        if (ArgumentBufferReuse)
        {
            return masked;
        }

        foreach (var field in plan.Fields)
        {
            if (field.FieldKind == MslArgumentFieldKind.Pointer && field.Kind == DescriptorBindingKind.FlattenedResourceTable)
            {
                for (var offset = (int)field.ByteOffset; offset < (int)(field.ByteOffset + field.ByteSize) && offset < length; offset++)
                {
                    masked[offset] = true;
                }
            }
        }

        return masked;
    }

    string? IRenderHost.VerifyRetainedDraw(out bool compared)
    {
        compared = false;
        if (_retainExpectedCommits < 0)
        {
            return "no retained draw was prepared for verification";
        }

        var commitsBefore = _retainExpectedCommits;
        _retainExpectedCommits = -1;
        if (_replayCommits == commitsBefore)
        {
            // The full path bound nothing (left out while its pipeline compiles): nothing to compare.
            _retainVerifySkipped++;
            return null;
        }

        if (SubmissionSerial != _retainExpectedSerial)
        {
            // The command buffer was committed between the expectation and the full path's binds: the expected argument
            // bytes hold ring addresses of the committed buffer's uploads (the flattened table), which the full path
            // uploaded again into the new one. Not comparable; counted, not refused.
            _retainVerifySkipped++;
            return null;
        }

        compared = true;
        foreach (var (index, expected, masked) in _retainExpectedArguments)
        {
            if (expected.Length == 0)
            {
                if (_stageArgumentValid[index])
                {
                    return $"arguments[{index}]: the full path wrote an argument buffer, the retained draw none";
                }

                continue;
            }

            if (!_stageArgumentValid[index])
            {
                return $"arguments[{index}]: the retained draw writes an argument buffer, the full path none";
            }

            var actual = _guestMemory.RingSpan(
                new MetalGuestRange(_stageArgumentBuffers[index], _stageArgumentOffsets[index], (ulong)expected.Length, 0));
            if (actual.Length != expected.Length)
            {
                return $"arguments[{index}]: the full path's argument buffer is not a ring range of this submission";
            }

            for (var offset = 0; offset < expected.Length; offset++)
            {
                if (!masked[offset] && actual[offset] != expected[offset])
                {
                    return $"arguments[{index}] byte {offset}: full=0x{actual[offset]:X2} retained=0x{expected[offset]:X2}";
                }
            }
        }

        if (_retainExpectedPush is { } push)
        {
            if (!_hasPushData)
            {
                return "push: the retained draw publishes push data, the full path none";
            }

            var actual = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, uint>(
                _guestMemory.RingSpan(new MetalGuestRange(_pushBuffer, _pushOffset, PushData.ByteSize, 0)));
            for (var index = 0; index < push.Length && index < actual.Length; index++)
            {
                if (actual[index] != push[index])
                {
                    return $"push dword {index}: full=0x{actual[index]:X8} retained=0x{push[index]:X8}";
                }
            }
        }

        if (_vertexBufferCount != _retainExpectedVertexBuffers.Length)
        {
            return $"vertex buffers: full={_vertexBufferCount} retained={_retainExpectedVertexBuffers.Length}";
        }

        for (var index = 0; index < _vertexBufferCount; index++)
        {
            if (_vertexBuffers[index] != _retainExpectedVertexBuffers[index] || _vertexOffsets[index] != _retainExpectedVertexOffsets[index])
            {
                return $"vertex[{index}]: full=(0x{_vertexBuffers[index]:X},0x{_vertexOffsets[index]:X}) " +
                    $"retained=(0x{_retainExpectedVertexBuffers[index]:X},0x{_retainExpectedVertexOffsets[index]:X})";
            }
        }

        return null;
    }
}
