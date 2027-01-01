// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Libs.Gpu.Pipelines;

namespace SharpEmu.Libs.Gpu.Rendering;

public sealed partial class RenderExecutor
{
    internal static readonly bool DropMixedSampleDepth =
        Environment.GetEnvironmentVariable("SHARPEMU_MIXED_SAMPLES") == "drop-depth";

    // Every draw resolves its targets against layer zero of the view range.
    private const uint DrawLayerOffset = 0;
    private static int _targetVersions;

    private bool TryResolveDrawTargets(RegisterBanks banks, in DrawCall draw, ref DrawState state, ResolvedDraw record)
    {
        using var profileScope = RenderPhaseProfile.MeasureDetail(RenderPhaseProfile.Phase.DrawTargetResolution);
        if (Diagnostics.DccWriterTrace.Enabled)
        {
            Diagnostics.DccWriterTrace.CurrentKind = "draw";
            Diagnostics.DccWriterTrace.CurrentProgram = 0;
        }

        var context = banks.Context;
        if (TryResolveMultisampleColor(context, record))
        {
            TraceDrawDisposition(banks, in draw, "multisample-color-resolve");
            return false;
        }

        var layout = ResolveTargetLayout(banks);
        state.Targets = layout.Targets;
        // What the recorder keys a repeat of the previous draw's targets on (RenderRecorder.RepeatsPreviousTargets), set
        // here for a record that is recorded skipped once its targets resolved (RenderRecorder.SkippedDrawRepeatsTargets);
        // a draw that records sets the same values again as it completes its record.
        record.TargetVersion = layout.TargetVersion;
        record.AttachmentVersion = layout.AttachmentVersion;
        record.DepthUse = layout.DepthUse;
        record.ContextStamp = banks.ContextStamp;
        record.DynamicStamp = banks.Stamp(RegisterStamp.ContextDynamic);
        for (var index = 0; index < layout.ColorCount; index++)
        {
            ref readonly var resolution = ref layout.Colors[index];
            if (MeshDrawTrace.Active) MeshDrawTrace.Write("color-request", $"slot={layout.ColorSlots[index]} address=0x{resolution.Request.Description.Data.Address:X16} size=0x{resolution.Request.Description.Data.Size:X} view={resolution.Request.View}");
            // Written in place, field by field, as the constructor would: no stack copy of the resolution.
            ref var color = ref state.Colors[(int)state.ColorCount++];
            color.Resolution = resolution;
            color.Slot = layout.ColorSlots[index];
            color.Image = ResourceSlotIdentifier.Invalid;
            color.View = default;
        }

        if (layout.Depth.HasValue)
        {
            ref readonly var depthTarget = ref Nullable.GetValueRefOrDefaultRef(in layout.Depth);
            if (MeshDrawTrace.Active) MeshDrawTrace.Write("depth-request", $"address=0x{depthTarget.Target.Request.Description.Data.Address:X16} size=0x{depthTarget.Target.Request.Description.Data.Size:X} view={depthTarget.Target.Request.View}");
            state.Depth.Target = depthTarget;
            state.Depth.Image = ResourceSlotIdentifier.Invalid;
            state.Depth.View = default;
            state.Depth.MetadataClear = state.Depth.StencilMetadataClear = false;
            state.DepthResolved = true;
        }

        state.WritesStencil = layout.WritesStencil;
        state.PixelActive = layout.PixelActive;
        state.CountsSamples = _drawInOcclusionQuery && CountsPassedSamples(context);
        if (state.ColorCount == 0 && !state.Depth.HasTarget && !state.PixelActive &&
            VertexStageWritesMemory(banks, ref state))
        {
            TraceDrawDisposition(banks, in draw, "vertex-stores-only");
            return true;
        }

        if (state.ColorCount == 0 && !state.Depth.HasTarget && !state.PixelActive &&
            banks.Shader.Pixel.Address != 0 && PixelStageWritesMemory(banks, ref state))
        {
            // No attachment, but the pixel program stores to memory (a storage image, a
            // written buffer or a device address): a lookup-table bake or similar pass whose
            // only output is what it stores. It runs for those stores alone.
            TraceDrawDisposition(banks, in draw, "pixel-stores-only");
            return true;
        }

        if (state.ColorCount == 0 && !state.Depth.HasTarget && !state.PixelActive && state.CountsSamples)
        {
            // No attachment and no test: the DB still counts every sample the draw covers, and the guest reads that count
            // back. Ghost of Tsushima measures how much of a light is visible by the samples of one draw with the depth
            // test over those of the same draw without it.
            TraceDrawDisposition(banks, in draw, "counts-samples-only");
            return true;
        }

        if (state.ColorCount == 0 && !state.Depth.HasTarget && !state.PixelActive)
        {
            TraceDrawDisposition(banks, in draw, "no-framebuffer");
            if (RenderTrace.Enabled && RenderTrace.FramebufferSkip())
            {
                RenderTrace.Write(
                    $"Skipping a draw without a framebuffer: name={draw.Name} count={draw.Count} targetMask=0x{context.RenderTargetMask:X8} " +
                    $"pixel=0x{banks.Shader.Pixel.Address:X16} colorShaderMask=0x{context.ShaderInterface.ColorShaderMask:X8}");
            }

            return false;
        }

        return true;
    }

    // DB_COUNT_CONTROL: ZPASS_ENABLE without ZPASS_INCREMENT_DISABLE, for a draw that rasterizes.
    private static bool CountsPassedSamples(ContextRegisters context) =>
        (context.DepthCountControl & (1u | (1u << 8))) == 1u << 8 && !context.Clip.RasterizationKill;

    internal bool DrawHasTargets(RegisterBanks banks)
    {
        if (ConsumesColorMetadataOperation(banks.Context))
        {
            return false;
        }

        var layout = ResolveTargetLayout(banks);
        return layout.ColorCount != 0 || layout.Depth is not null;
    }

    // A draw's targets are kept across program changes that leave its target registers alone, and
    // the recorder reuses the previous draw's attachments for them (RenderRecorder.RepeatsPreviousTargets).
    // SHARPEMU_WIDE_TARGET_REUSE=0 re-resolves the targets whenever the programs change.
    internal static readonly bool WideTargetReuse = Environment.GetEnvironmentVariable("SHARPEMU_WIDE_TARGET_REUSE") != "0";

    internal (ulong Mapping, bool PixelActive, bool DepthBound) ProgramTargets(RegisterBanks banks)
    {
        var layout = ResolveTargetLayout(banks);
        var mapping = 0x0101_0101_0101_0101ul * ColorComponentMap.Identity.Packed;
        for (var index = 0; index < layout.ColorCount; index++)
        {
            var shift = (int)layout.ColorSlots[index] * 8;
            mapping = (mapping & ~(0xFFul << shift)) | ((ulong)layout.Colors[index].ExportMapping.Packed << shift);
        }

        return (mapping, layout.PixelActive, layout.Depth is not null);
    }

    private DrawResolution?[]? _priorLayouts;
    private int _evictLayout;

    // Attachments of a deferred draw count as writes
    // in this queue's interval. A grouped call declines when its own records share a target.
    internal bool PrepareDeferredTargetWrites(RegisterBanks banks, ulong argumentPage = 0)
    {
        if (IndirectArguments is not { } window) return true;
        var layout = ResolveTargetLayout(banks);
        if (layout.TargetWriteCount < 0) CacheTargetWrites(layout);
        return window.BeforeTargetWrites(layout.TargetWrites.AsSpan(0, layout.TargetWriteCount), argumentPage);
    }

    private static void CacheTargetWrites(DrawResolution layout)
    {
        var writes = layout.TargetWrites ??= new GuestSpan[RenderingState.ColorAttachmentCapacity + 2];
        var count = layout.ColorCount;
        for (var i = 0; i < count; i++) writes[i] = layout.Colors[i].Request.Description.Data;
        if (layout.Depth is { } depth)
        {
            writes[count++] = depth.Target.Request.Description.Data;
            if (layout.WritesStencil) writes[count++] = depth.Target.Request.Description.Stencil;
        }
        layout.TargetWriteCount = count;
    }

    private DrawResolution ResolveTargetLayout(RegisterBanks banks)
    {
        var resolution = _drawResolution;
        var color = banks.Stamp(RegisterStamp.ColorTargets);
        var depth = banks.Stamp(RegisterStamp.DepthTargets);
        var shaderInterface = banks.Stamp(RegisterStamp.ShaderInterface);
        var programs = banks.Stamp(RegisterStamp.ShaderPrograms);
        if (color == resolution.ColorStamp && depth == resolution.DepthStamp &&
            shaderInterface == resolution.TargetInterfaceStamp && programs == resolution.TargetProgramsStamp)
        {
            return resolution;
        }

        // The programs decide only whether a pixel stage runs: with the target registers unchanged,
        // a new program pair keeps the targets, and their version, unless that flips.
        var targetRegistersUnchanged = color == resolution.ColorStamp && depth == resolution.DepthStamp &&
            shaderInterface == resolution.TargetInterfaceStamp;
        if (WideTargetReuse && _host.ReusesTargetsAcrossPrograms && targetRegistersUnchanged && resolution.TargetVersion != 0)
        {
            resolution.TargetProgramsStamp = programs;
            var pixelActive = HasActivePixelShader(banks, _host.SupportsShaderStencilExport);
            if (pixelActive == resolution.PixelActive)
            {
                return resolution;
            }

            resolution.PixelActive = pixelActive;
            resolution.TargetVersion = (uint)Interlocked.Increment(ref _targetVersions);
            return resolution;
        }

        var context = banks.Context;
        if (TargetValueReuse && resolution.TargetVersion != 0 && resolution.StencilExport == ExportsStencilReference(context) &&
            resolution.Inputs.Matches(context))
        {
            // Target registers written again with the values they held (a material or program bind rewrites the
            // shader interface, the depth control or the target mask with each draw): the same targets, under the
            // same version, so the recorder keeps their acquisitions (RenderRecorder.RepeatsPreviousTargets).
            if (TargetValueReuseVerify)
            {
                VerifyTargetLayout(context, resolution);
            }

            resolution.ColorStamp = color;
            resolution.DepthStamp = depth;
            resolution.TargetInterfaceStamp = shaderInterface;
            resolution.TargetProgramsStamp = programs;
            var pixelActive = HasActivePixelShader(banks, _host.SupportsShaderStencilExport);
            if (pixelActive == resolution.PixelActive)
            {
                _targetValuesKept.Increment();
                return resolution;
            }

            _targetValuesPixelStage.Increment();
            resolution.PixelActive = pixelActive;
            resolution.TargetVersion = (uint)Interlocked.Increment(ref _targetVersions);
            return resolution;
        }

        if (!RenderTrace.Enabled)
            return ResolveWithHistory(banks, color, depth, shaderInterface, programs);
        return RebuildTargetLayout(banks, resolution, color, depth, shaderInterface, programs);
    }

    // The shader interface bit DepthTargetResolver reads beside the TargetInputs, on a host that takes the exported reference.
    private bool ExportsStencilReference(ContextRegisters context) =>
        _host.SupportsShaderStencilExport && context.ShaderInterface.DepthShaderControl.StencilRefExportEnable;

    // One of the last few layouts resolved under the same colour registers, when the depth values and the pixel stage are
    // its own: passes that switch between a few depth states keep each state's targets and their version.
    private DrawResolution ResolveWithHistory(RegisterBanks banks, ulong color, ulong depth, ulong shaderInterface, ulong programs)
    {
        var current = _drawResolution;
        var key = new LayoutDepthInputs(banks.Context);
        if (current.ColorStamp == color && current.DepthInputsValid)
        {
            var pixel = HasActivePixelShader(banks, _host.SupportsShaderStencilExport);
            var export = ExportsStencilReference(banks.Context);
            var prior = _priorLayouts ??= new DrawResolution?[3];
            for (var slot = -1; slot < prior.Length; slot++)
            {
                var hit = slot < 0 ? current : prior[slot];
                if (hit is null || !hit.DepthInputsValid || hit.ColorStamp != color || hit.PixelActive != pixel ||
                    hit.StencilExport != export || !hit.DepthInputs.Matches(in key)) continue;
                if (slot < 0 && hit.DepthStamp != depth) hit.Targets = hit.Targets.Next();
                hit.DepthStamp = depth;
                hit.TargetInterfaceStamp = shaderInterface;
                hit.TargetProgramsStamp = programs;
                if (slot >= 0) prior[slot] = current;
                return _drawResolution = hit;
            }
            // Keep the previous layout intact. On failure no entry can refer to a partially updated result.
            var victim = _evictLayout;
            _evictLayout = (victim + 1) % prior.Length;
            var next = prior[victim] ?? new DrawResolution();
            prior[victim] = current;
            _drawResolution = current = next;
        }
        RebuildTargetLayout(banks, current, color, depth, shaderInterface, programs);
        current.DepthInputs = key;
        current.DepthInputsValid = true;
        foreach (var other in _priorLayouts ?? [])
        {
            if (other is not null && !ReferenceEquals(other, current) && SameAttachments(current, other))
            {
                current.AttachmentVersion = other.AttachmentVersion;
                break;
            }
        }

        return current;
    }

    /// <summary>
    /// Whether two layouts ask for the same attachments: finding and acquiring them reads the colour targets, the depth
    /// target and its clears, and of the rest of the depth and stencil state only DepthAttachmentUse, which the recorder
    /// compares itself. The colours are resolved from the colour registers alone, so one stamp is one set of them. Without
    /// any attachment the rendering area comes from the scissor and the pixel stage, so no two layouts share that.
    /// </summary>
    internal static bool SameAttachments(DrawResolution left, DrawResolution right)
    {
        if (left.TargetVersion == 0 || right.TargetVersion == 0 || left.ColorStamp != right.ColorStamp || left.ColorCount != right.ColorCount)
        {
            return false;
        }

        if (left.Depth is not { } first || right.Depth is not { } second)
        {
            return left.Depth.HasValue == right.Depth.HasValue && left.ColorCount != 0;
        }

        return SameRequest(first.Target.Request, second.Target.Request) &&
            first.Target with { Request = default } == second.Target with { Request = default } &&
            first.State.DepthClearEnabled == second.State.DepthClearEnabled &&
            BitConverter.SingleToUInt32Bits(first.State.DepthClearValue) == BitConverter.SingleToUInt32Bits(second.State.DepthClearValue) &&
            first.State.StencilClearEnabled == second.State.StencilClearEnabled &&
            first.State.StencilClearValue == second.State.StencilClearValue;
    }

    private DrawResolution RebuildTargetLayout(RegisterBanks banks, DrawResolution resolution,
        ulong color, ulong depth, ulong shaderInterface, ulong programs)
    {
        _targetValuesResolved.Increment();
        resolution.DepthInputsValid = false;
        resolution.TargetWriteCount = -1;
        var resolveColors = color != resolution.ColorStamp || RenderTrace.Enabled;
        var resolveDepth = depth != resolution.DepthStamp || shaderInterface != resolution.TargetInterfaceStamp || RenderTrace.Enabled;
        if (resolveColors)
        {
            // A failed resolve can partially fill Colors. Never serve that array under its previous stamp.
            resolution.ColorStamp = 0;
            resolution.ColorCount = ResolveColorTargets(banks.Context, resolution.Colors, resolution.ColorSlots);
        }

        if (resolveDepth)
        {
            resolution.Depth = DepthTargetResolver.Resolve(banks.Context, _host.FormatSupport, HostFatal, _host.SupportsShaderStencilExport);
            resolution.WritesStencil = resolution.Depth is { } target && target.Target.HasStencil &&
                (target.State.AttachmentWriteAspects(target.Target.Format) & GpuImageAspect.StencilBit) != 0 &&
                target.Target.Request.Description.Stencil.Size != 0;
        }

        resolution.Inputs.Capture(banks.Context);
        resolution.PixelActive = HasActivePixelShader(banks, _host.SupportsShaderStencilExport);
        resolution.StencilExport = ExportsStencilReference(banks.Context);
        resolution.ColorStamp = color;
        resolution.DepthStamp = depth;
        resolution.TargetInterfaceStamp = shaderInterface;
        resolution.TargetProgramsStamp = programs;
        resolution.TargetVersion = (uint)Interlocked.Increment(ref _targetVersions);
        resolution.AttachmentVersion = resolution.TargetVersion;
        resolution.DepthUse = resolution.Depth is { } bound ? bound.State.Uses(bound.Target.Format) : DepthAttachmentUse.None;
        if (resolveColors || resolveDepth) resolution.Targets = resolution.Targets.Next();
        return resolution;
    }

    internal int ResolveColorTargets(ContextRegisters context, ColorTargetResolution[] colors, uint[] slots)
    {
        var count = 0;
        for (var slot = 0u; slot < ContextRegisters.ColorTargetCount; slot++)
        {
            if (!TryResolveColorTarget(context, slot, out var attachment, out var resolvedSlot))
            {
                continue;
            }

            colors[count] = attachment;
            slots[count++] = resolvedSlot;
        }

        return count;
    }

    private bool TryResolveColorTarget(ContextRegisters context, uint slot, out ColorTargetResolution attachment, out uint resolvedSlot)
    {
        attachment = default;
        resolvedSlot = 0;
        if (slot != 0 && (context.RenderTargetMaskForSlot(slot) == 0 || context.ColorTargets[slot].BaseAddress == 0))
        {
            return false;
        }

        if (ColorTargetResolver.Resolve(context, slot, DrawLayerOffset, ignoreTargetMask: false, out resolvedSlot) is not { } color ||
            PackedColorTarget.Select(color, _host.FormatSupport) is not { } selected)
        {
            return false;
        }

        attachment = selected;
        return true;
    }

    // A draw whose target registers changed stamp but not value keeps the resolved targets and their version
    // (TargetInputs). SHARPEMU_TARGET_VALUE_REUSE=0 resolves them again and gives them a new version whenever a
    // target register is written; =verify (or SHARPEMU_PERF_VERIFY=1) resolves them again on every kept draw as
    // well and stops on a difference.
    internal static readonly bool TargetValueReuse = Environment.GetEnvironmentVariable("SHARPEMU_TARGET_VALUE_REUSE") != "0";

    internal static readonly bool TargetValueReuseVerify =
        TargetValueReuse && (Environment.GetEnvironmentVariable("SHARPEMU_TARGET_VALUE_REUSE") == "verify" ||
                             Environment.GetEnvironmentVariable("SHARPEMU_PERF_VERIFY") == "1");

    private static readonly ThreadCounter _targetValuesKept = new();
    private static readonly ThreadCounter _targetValuesPixelStage = new();
    private static readonly ThreadCounter _targetValuesResolved = new();

    /// <summary>Target layouts kept on equal values, kept with only the pixel stage flipped, and resolved again.</summary>
    internal static string TakeTargetValueReport() =>
        FormattableString.Invariant(
            $"target_values=(kept={_targetValuesKept.Take()},pixel_stage={_targetValuesPixelStage.Take()},resolved={_targetValuesResolved.Take()}) ");

    private readonly ColorTargetResolution[] _verifyColors = new ColorTargetResolution[RenderingState.ColorAttachmentCapacity];
    private readonly uint[] _verifySlots = new uint[RenderingState.ColorAttachmentCapacity];

    private void VerifyTargetLayout(ContextRegisters context, DrawResolution resolution)
    {
        var count = ResolveColorTargets(context, _verifyColors, _verifySlots);
        var depth = DepthTargetResolver.Resolve(context, _host.FormatSupport, HostFatal, _host.SupportsShaderStencilExport);
        var same = count == resolution.ColorCount && SameDepth(depth, resolution.Depth);
        for (var index = 0; same && index < count; index++)
        {
            same = _verifySlots[index] == resolution.ColorSlots[index] && SameColor(in _verifyColors[index], in resolution.Colors[index]);
        }

        if (!same)
        {
            throw HostFatal(
                $"A target layout kept on equal register values resolves differently: colors={resolution.ColorCount}->{count} " +
                $"depth={resolution.Depth.HasValue}->{depth.HasValue} version={resolution.TargetVersion}.");
        }
    }

    internal static bool SameColor(in ColorTargetResolution left, in ColorTargetResolution right) =>
        SameRequest(left.Request, right.Request) && left with { Request = default } == right with { Request = default };

    internal static bool SameDepth(DepthTargetState? left, DepthTargetState? right)
    {
        if (left is not { } first || right is not { } second)
        {
            return left.HasValue == right.HasValue;
        }

        return SameRequest(first.Target.Request, second.Target.Request) &&
            first.Target with { Request = default } == second.Target with { Request = default } && first.State == second.State;
    }

    // The same request as an attachment the recorder may restore (RenderRecorder.SameColorTarget): the DCC clear register
    // state (clear words, their valid bit, alpha placement) is the draw's alias metadata, which the restore takes from the
    // found resolution, so it does not tell two attachments apart (upstream GuestImageCache.SameDescription).
    internal static bool SameAttachmentRequest(ImageRequest left, ImageRequest right)
    {
        left.Description.Metadata.DccClearWord = right.Description.Metadata.DccClearWord;
        left.Description.Metadata.DccClearWord1 = right.Description.Metadata.DccClearWord1;
        left.Description.Metadata.DccClearRegisterValid = right.Description.Metadata.DccClearRegisterValid;
        left.Description.Metadata.DccAlphaMsb = right.Description.Metadata.DccAlphaMsb;
        return SameRequest(left, right);
    }

    // An image request field for field; the mip layouts by their levels, not by the array that holds them.
    internal static bool SameRequest(ImageRequest left, ImageRequest right)
    {
        for (var level = 0; level < ImageDescription.MaxLevels; level++)
        {
            if (!left.Description.MipLayout[level].Equals(right.Description.MipLayout[level]))
            {
                return false;
            }
        }

        var first = left;
        var second = right;
        first.Description.MipLayout = default;
        second.Description.MipLayout = default;
        return first.Description.Equals(second.Description) && first.View == second.View && first.Role == second.Role &&
            first.TraceTextureMetadataAddress == second.TraceTextureMetadataAddress &&
            string.Equals(first.TraceTextureDescriptor, second.TraceTextureDescriptor, StringComparison.Ordinal) &&
            first.TraceMetadataCompress == second.TraceMetadataCompress && first.TraceWriteCompress == second.TraceWriteCompress &&
            first.PlacedLevel == second.PlacedLevel && first.PlacedLayer == second.PlacedLayer;
    }

    private bool VertexStageWritesMemory(RegisterBanks banks, ref DrawState state)
    {
        if (banks.Shader.Vertex.ExportAddress == 0)
        {
            return false;
        }

        ResolveShaderPrograms(banks, ref state, DrawTakePath.Stores);
        var stage = state.Programs.VertexInput.StageRef;
        return stage.Program is { } program && (WritesStorageImage(program) || HasBufferWrites(stage));
    }

    // Whether the pixel program of an attachment-less draw stores to memory. The pixel stage
    // only decodes once it is active, so a program with store instructions is compiled to find out;
    // the answer is remembered per pixel program address because such draws arrive by the thousand. On a
    // positive answer the pixel stage stays active; otherwise the state is left as it was.
    // Only what holds for the program is remembered, and only while the address holds that program: a title that streams
    // its shaders puts another one there. A draw whose program was not available, or whose written buffers were empty,
    // answers for itself alone - remembered, it would drop every later draw of a program whose stores are its only output.
    private bool PixelStageWritesMemory(RegisterBanks banks, ref DrawState state)
    {
        var address = banks.Shader.Pixel.Address;
        var programState = _pipelines.ProgramState;
        var stamp = (programState.ContentEpoch, programState.Registrations);
        if (stamp != _pixelStoreDecisionsStamp)
        {
            _pixelStoreDecisions.Clear();
            _pixelStoreDecisionsStamp = stamp;
        }

        if (_pixelStoreDecisions.TryGetValue(address, out var known))
        {
            state.PixelActive = known;
            // Programs the vertex-store check resolved with the pixel stage off have no pixel
            // program; a draw whose pixel stage turns on resolves them again.
            if (known)
            {
                state.Programs = null!;
            }

            return known;
        }

        // Most of these programs have no store at all, and the registers that say which inputs a pixel program gets
        // belong to whatever was drawn since it was bound: compiling it with them can fail where the program is fine.
        if (!_pipelines.PixelProgramMayStore(banks))
        {
            _pixelStoreDecisions[address] = false;
            return false;
        }

        state.PixelActive = true;
        state.Programs = null!;
        ResolveShaderPrograms(banks, ref state, DrawTakePath.Stores);
        var available = state.Programs.Available;
        var stage = state.Programs.PixelInput.StageRef;
        var writes = available && DrawWritesMemory(stage);
        state.PixelActive = writes;
        // The programs were resolved with the pixel stage on; a draw that does not store resolves them again.
        if (!writes)
        {
            state.Programs = null!;
        }

        if (writes || (available && stage.Program is { WritesAnyBuffer: false }))
        {
            _pixelStoreDecisions[address] = writes;
        }

        return writes;
    }

    private static bool TryResolveMultisampleColor(ContextRegisters context, ResolvedDraw record)
    {
        if (context.ColorControl.Mode != ColorModeResolve)
        {
            return false;
        }

        if (context.ColorTargets[0].BaseAddress == 0 || context.ColorTargets[1].BaseAddress == 0)
        {
            return false;
        }

        return ResolveMultisampleColor(context, record);
    }

    // Keep the two attachment temporaries off ordinary draws.
    private static bool ResolveMultisampleColor(ContextRegisters context, ResolvedDraw record)
    {
        var source = ResolveMultisampleSlot(context, 0);
        var destination = ResolveMultisampleSlot(context, 1);
        if (source is not { } from || destination is not { } to)
        {
            return false;
        }

        record.Kind = ResolvedDrawKind.MultisampleResolve;
        record.ResolveSource = from;
        record.ResolveDestination = to;
        record.TargetCopyFieldsWritten = true;
        return true;
    }

    // An eliminate-fast-clear pass writes the clear color into every tile whose CMASK still says cleared. The pass itself
    // records no draw: acquiring each bound target with a pending native clear applies that clear (ApplyNativeColorClear).
    private void ResolveColorFastClearElimination(RegisterBanks banks, ResolvedDraw record)
    {
        if (banks.Context.ColorControl.Mode != ColorModeEliminateFastClear)
        {
            return;
        }

        var context = banks.Context;
        ref var state = ref record.State;
        for (var slot = 0u; slot < ContextRegisters.ColorTargetCount; slot++)
        {
            if (!TryResolveColorTarget(context, slot, out var resolution, out var resolvedSlot) ||
                !resolution.Request.Description.Metadata.NativeColorClear)
            {
                continue;
            }

            state.Colors[(int)state.ColorCount++] = new ColorTargetState(in resolution, resolvedSlot, ResourceSlotIdentifier.Invalid);
        }

        if (state.ColorCount != 0)
        {
            record.Kind = ResolvedDrawKind.ColorFastClearElimination;
        }
    }

    private bool TryResolveDepthStencilCopy(ContextRegisters context, ResolvedDraw record)
    {
        if (context.ColorControl.Mode != 0)
        {
            return false;
        }

        if (!CopiesDepthStencil(context, out var depthCopy, out var stencilCopy))
        {
            return false;
        }

        ref readonly var words = ref context.DepthTarget;
        ResolveDepthStencilCopy(in words, record, depthCopy, stencilCopy);
        return true;
    }

    // The registers ask for a depth or stencil copy between two planes instead of a draw (colour mode 0).
    private static bool CopiesDepthStencil(ContextRegisters context, out bool depthCopy, out bool stencilCopy)
    {
        ref readonly var words = ref context.DepthTarget;
        var renderOverride = context.DepthRenderOverride;
        depthCopy =
            renderOverride.ForceZDirty &&
            renderOverride.ForceZValid &&
            words.DepthFormat != GuestDepthFormat.Invalid &&
            words.ZReadBase != 0 &&
            words.ZWriteBase != 0 &&
            words.ZReadBase != words.ZWriteBase;
        stencilCopy =
            renderOverride.ForceStencilDirty &&
            renderOverride.ForceStencilValid &&
            words.StencilFormat != GuestStencilFormat.Invalid &&
            words.StencilReadBase != 0 &&
            words.StencilWriteBase != 0 &&
            words.StencilReadBase != words.StencilWriteBase;
        return depthCopy || stencilCopy;
    }

    private void ResolveDepthStencilCopy(in DepthTargetWords words, ResolvedDraw record, bool depthCopy, bool stencilCopy)
    {
        var read = ImageRequestBuilders.DepthTargetCopy(in words, _host.FormatSupport, writeBuffer: false)
            ?? throw _host.Fatal("A depth/stencil copy has no readable depth target.");
        var write = ImageRequestBuilders.DepthTargetCopy(in words, _host.FormatSupport, writeBuffer: true)
            ?? throw _host.Fatal("A depth/stencil copy has no writable depth target.");
        record.Kind = ResolvedDrawKind.DepthStencilCopy;
        record.TargetCopyFieldsWritten = true;
        record.CopyRead = read.Request;
        record.CopyWrite = write.Request;
        record.CopyReadFormat = read.Format;
        record.CopyWriteFormat = write.Format;
        record.CopyExtent = new GpuExtent3D(write.Width, write.Height, 1);
        record.CopyAspects = (depthCopy ? GpuImageAspect.DepthBit : 0) | (stencilCopy ? GpuImageAspect.StencilBit : 0);
    }

    private static ColorTargetState? ResolveMultisampleSlot(ContextRegisters context, uint slot)
    {
        if (ColorTargetResolver.Resolve(context, slot, DrawLayerOffset, ignoreTargetMask: true, out var resolvedSlot) is not { } resolution)
        {
            return null;
        }

        return new ColorTargetState(in resolution, resolvedSlot, ResourceSlotIdentifier.Invalid);
    }

    // A depth pass can leave a color target bound that it never writes (target mask 0, or a
    // slot the pixel program does not export). Hardware bounds such a draw only by the
    // scissor, but a host attachment also bounds the render area: a 1024x1024 color target
    // left bound by Astro Bot's depth clear kept the clear out of most of a 1080p depth buffer.
    // The pixel outputs drop the same slots (ShaderPipelineCache.ResolveBoundTargets), so host
    // locations stay dense and aligned with the remaining attachments.
    // The provider also asks for the drop when it leaves a single target for dual-source
    // alpha blending (ShaderPipelineCache.LeavesSingleDualSourceTarget).
    internal static void DropUnwrittenColorTargets(ContextRegisters context, ref DrawState state, ShaderProgramInfo? pixelProgram)
    {
        if (!state.Depth.HasTarget && !state.Programs.DropUnwrittenColorTargets)
        {
            return;
        }

        var exportMasks = pixelProgram?.PixelColorExportMasks ?? 0u;
        var routing = PixelExportRouting.Routing.Of(context.ShaderInterface);
        var kept = 0u;
        for (var i = 0; i < state.ColorCount; i++)
        {
            ref readonly var target = ref state.Colors[i];
            if (IsUnwrittenColorTarget(context, in routing, target.Slot, target.Resolution.ExportMapping, exportMasks))
            {
                continue;
            }

            // Until the first dropped target every kept one is already in its place.
            if (kept != i)
            {
                state.Colors[(int)kept] = target;
            }

            kept++;
        }

        state.ColorCount = kept;
    }

    internal static uint WrittenColorTargets(ContextRegisters context, in DrawState state, ShaderProgramInfo? pixelProgram)
    {
        var all = (1u << (int)state.ColorCount) - 1;
        if (!state.Depth.HasTarget && !state.Programs.DropUnwrittenColorTargets)
        {
            return all;
        }

        var exportMasks = pixelProgram?.PixelColorExportMasks ?? 0u;
        var routing = PixelExportRouting.Routing.Of(context.ShaderInterface);
        var written = 0u;
        for (var i = 0; i < state.ColorCount; i++)
        {
            ref readonly var target = ref state.Colors[i];
            if (!IsUnwrittenColorTarget(context, in routing, target.Slot, target.Resolution.ExportMapping, exportMasks))
            {
                written |= 1u << i;
            }
        }

        return written;
    }

    // The export that reaches the slot is the one routed to it, not the export of the same
    // number: exports are compacted onto the slots CB_SHADER_MASK enables (MRT1 to target 7, say).
    internal static bool IsUnwrittenColorTarget(ContextRegisters context, uint slot, ColorComponentMap exportMapping, uint pixelColorExportMasks) =>
        IsUnwrittenColorTarget(context, PixelExportRouting.Routing.Of(context.ShaderInterface), slot, exportMapping, pixelColorExportMasks);

    // As above, with the registers' export routing counted once by a caller that asks for several slots.
    internal static bool IsUnwrittenColorTarget(
        ContextRegisters context, in PixelExportRouting.Routing routing, uint slot, ColorComponentMap exportMapping, uint pixelColorExportMasks)
    {
        // The ObjPrimID write reaches its slot without an export.
        if (ObjectIdOutput.SlotFor(context) == (int)slot)
        {
            return false;
        }

        if (exportMapping.ApplyMask(context.RenderTargetMaskForSlot(slot)) == 0)
        {
            return true;
        }

        var export = routing.ExportForSlot(slot);
        return export < 0 || ((pixelColorExportMasks >> (export * 4)) & 0xFu) == 0;
    }
}
