// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using static SharpEmu.Libs.Gpu.Rendering.DrawIdentityCensus;

namespace SharpEmu.Libs.Gpu.Rendering;

// The recorder's side of the draw identity census (DrawIdentityCensus, SHARPEMU_DIAG_DRAW_IDENTITY=1): what one
// recorded draw bound, reduced to hashes, after it was recorded (the pass it landed in is then the host's open one).
internal sealed partial class RenderRecorder
{
    // Set by TryReplayDraw when the draw replayed the previous one; read and cleared by the census.
    private bool _identityReplayed;

    private void NoteRecordedForIdentity(ResolvedDraw record, ref DrawState state)
    {
        if (record.Kind == ResolvedDrawKind.Skipped)
        {
            _identityReplayed = false;
            return;
        }

        var census = DrawIdentityCensus.Shared;
        lock (census.Gate)
        {
            var start = Stopwatch.GetTimestamp();
            var serial = _host.RenderPassSerial;
            if (record.Kind != ResolvedDrawKind.Draw)
            {
                census.NoteOp(serial, (int)record.Kind, census.CurrentPassDrawCount(serial));
            }
            else
            {
                var fact = BuildIdentityFact(census, record, ref state, out var targetKey);
                census.NoteDraw(serial, targetKey, in fact);
            }

            _identityReplayed = false;
            census.AddCensusTicks(Stopwatch.GetTimestamp() - start);
        }
    }

    private DrawFact BuildIdentityFact(DrawIdentityCensus census, ResolvedDraw record, ref DrawState state, out ulong targetKey)
    {
        var fact = new DrawFact { Replayed = _identityReplayed };

        // Targets: the key holds the addresses only (passes are matched by it); the detail holds the rest.
        targetKey = (ulong)state.ColorCount;
        var detail = 0ul;
        foreach (ref readonly var color in DrawState.BoundColors(ref state))
        {
            ref readonly var resolution = ref color.Resolution;
            targetKey = Mix(Mix(targetKey, resolution.BaseAddress), color.Slot);
            detail = Mix(detail, resolution.BackingSize);
            detail = Mix(detail, ((ulong)resolution.Extent.Width << 32) | resolution.Extent.Height);
            detail = Mix(detail, ((ulong)resolution.BaseMipLevel << 32) | resolution.BaseArrayLayer);
            detail = Mix(detail, resolution.Samples);
            detail = Mix(detail, (ulong)resolution.ColorClearValue.GetHashCode());
        }

        if (state.DepthResolved && state.Depth.HasTarget)
        {
            var depth = state.Depth.Target.Target;
            targetKey = Mix(Mix(targetKey, depth.DepthAddress), depth.StencilAddress);
            detail = Mix(detail, (ulong)depth.Format);
            detail = Mix(detail, ((ulong)depth.Width << 32) | depth.Height);
            detail = Mix(detail, state.Depth.LoadClear ? 1ul : 2ul);
        }

        fact.TargetKey = targetKey;
        fact.Target = Mix(targetKey, detail);

        var vertexInput = state.Programs.VertexInput;
        var pixelInput = state.Programs.PixelInput;
        var vertex = vertexInput.Stage;
        var pixel = state.PixelActive ? pixelInput.Stage : default;

        // Pipeline: the host pipeline the recorder last bound (the front of the pipeline memo, which a hit moves there
        // and a full lookup is remembered at), the programs, the vertex layout, the dynamic state.
        var lastPipeline = _keptPipelines.Latest;
        fact.PipelineHandle = lastPipeline.Valid ? Mix(lastPipeline.Handle.Pipeline, lastPipeline.Handle.Layout) : 0;
        var programs = Mix(vertex.Program?.Hash ?? 0, vertex.ShaderBase);
        programs = Mix(programs, state.PixelActive ? 1ul : 2ul);
        programs = Mix(programs, pixel.Program?.Hash ?? 0);
        programs = Mix(programs, pixel.ShaderBase);
        programs = Mix(programs, state.Programs.MeshInput is null ? 3ul : 4ul);
        fact.Programs = programs;
        var dynamic = Mix((ulong)record.Dynamic.GetHashCode(), state.DepthResolved ? (ulong)state.Depth.Target.State.GetHashCode() : 0);
        fact.Dynamic = dynamic;
        var layout = ((ulong)(uint)record.Topology << 8) | (record.PrimitiveRestart ? 1ul : 0ul);
        foreach (var attribute in vertexInput.Attributes)
        {
            // The descriptor's address is geometry (the vertex buffers below), not layout.
            var descriptor = attribute.Descriptor;
            layout = Mix(layout, ((ulong)descriptor.Stride << 32) | descriptor.Word3);
            layout = Mix(layout, ((ulong)(uint)attribute.RegisterStart << 32) | (uint)attribute.RegisterCount);
            layout = Mix(layout, ((ulong)(uint)attribute.AttributeId << 32) | attribute.FetchIndex);
            layout = Mix(layout, ((ulong)(uint)attribute.BufferIndex << 32) | attribute.OffsetBytes);
        }

        foreach (var buffer in vertexInput.Buffers)
        {
            layout = Mix(layout, ((ulong)buffer.Stride << 1) | (buffer.PerInstance ? 1ul : 0ul));
        }

        fact.Layout = layout;
        fact.Pipeline = Mix(Mix(Mix(fact.PipelineHandle, programs), dynamic), layout);

        // Per-draw geometry: counts and offsets, the index buffer's and the vertex buffers' places.
        ref readonly var draw = ref record.Draw;
        ref readonly var index = ref record.Index;
        var geometry = Mix((ulong)draw.Operation, ((ulong)draw.Count << 32) | draw.InstanceCount);
        geometry = Mix(geometry, draw.FirstInstance);
        geometry = Mix(geometry, (ulong)record.Emission.GetHashCode());
        geometry = Mix(geometry, index.Enabled ? index.Address : 0);
        geometry = Mix(geometry, index.Enabled ? (index.Size << 4) | (uint)index.Type : 0);
        var truncated = false;
        var vertexBytes = 0ul;
        foreach (var buffer in vertexInput.Buffers)
        {
            geometry = Mix(Mix(geometry, buffer.Address), buffer.RecordCount);
            vertexBytes = Mix(vertexBytes, census.HashRange(_host, buffer.Address, buffer.Size, ref truncated));
        }

        fact.Geometry = geometry;
        fact.VertexBytes = vertexBytes;
        fact.IndexBytes = !index.Enabled ? 0
            : index.HostData is { } hostData ? System.IO.Hashing.XxHash3.HashToUInt64(hostData.AsSpan(0, (int)Math.Min(index.Size, (ulong)hostData.Length)))
            : census.HashRange(_host, index.Address, index.Size, ref truncated);

        var images = 0ul;
        var addresses = 0ul;
        var userData = 0ul;
        var constantBytes = 0ul;
        var otherBytes = 0ul;
        AddStageIdentity(census, in vertex, ref images, ref addresses, ref userData, ref constantBytes, ref otherBytes, ref truncated);
        if (state.PixelActive)
        {
            AddStageIdentity(census, in pixel, ref images, ref addresses, ref userData, ref constantBytes, ref otherBytes, ref truncated);
        }

        fact.Images = images;
        fact.Addresses = addresses;
        fact.UserData = userData;
        fact.ConstantBytes = constantBytes;
        fact.OtherBytes = otherBytes;
        fact.Truncated = truncated;
        return fact;
    }

    private void AddStageIdentity(DrawIdentityCensus census, in ShaderStageResources stage, ref ulong images, ref ulong addresses,
        ref ulong userData, ref ulong constantBytes, ref ulong otherBytes, ref bool truncated)
    {
        var resources = stage.Resources;
        if (resources is null)
        {
            return;
        }

        foreach (var words in resources.Images)
        {
            images = MixWords(images, words);
        }

        foreach (var words in resources.Samplers)
        {
            images = MixWords(images, words);
        }

        foreach (var table in resources.BindlessImages)
        {
            images = Mix(Mix(images, table.Address), table.Slot);
        }

        var infos = stage.Program?.Buffers ?? [];
        for (var slot = 0; slot < resources.Buffers.Length; slot++)
        {
            var words = resources.Buffers[slot];
            addresses = MixWords(addresses, words);
            if (words.Length < 4)
            {
                continue;
            }

            var descriptor = BufferDescriptorWords.From(words);
            var size = descriptor.Stride != 0 ? (ulong)descriptor.Stride * descriptor.RecordCount : descriptor.RecordCount;
            var bytes = census.HashRange(_host, descriptor.Address, size, ref truncated);
            if (slot < infos.Length && infos[slot].Scalar)
            {
                constantBytes = Mix(constantBytes, bytes);
            }
            else
            {
                otherBytes = Mix(otherBytes, bytes);
            }
        }

        addresses = MixWords(addresses, resources.FlattenedResourceTable);
        foreach (var range in resources.DeviceAddressRanges)
        {
            addresses = Mix(Mix(addresses, range.Base), range.Size);
            otherBytes = Mix(otherBytes, census.HashRange(_host, range.Base, range.Size, ref truncated));
        }

        foreach (var argument in stage.CallArguments ?? [])
        {
            addresses = Mix(addresses, argument);
        }

        userData = MixWords(userData, resources.UserData);
    }

    private static ulong MixWords(ulong hash, uint[]? words) =>
        words is null || words.Length == 0
            ? Mix(hash, 0x5Eul)
            : Mix(hash, System.IO.Hashing.XxHash3.HashToUInt64(System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan())));
}
