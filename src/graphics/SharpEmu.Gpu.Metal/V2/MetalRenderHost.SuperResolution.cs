// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Upscaling;
using SharpEmu.Libs.Psml;
using SharpEmu.Libs.VideoOut.Upscaling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// PSSR (super resolution) dispatches of Pro-mode games, and of PS5-mode games with an upscaling patch
/// entry: the guest's in-stream request to upscale its colour image into its output image at this point
/// in the command stream, before it draws the UI over the output and flips it. Upstream runs it in the
/// Vulkan presenter (VulkanVideoPresenter.SuperResolution.cs)
/// with DLSS, FSR or XeSS; here <see cref="MetalSuperResolution"/> runs MetalFX or the basic paths.
/// </summary>
internal sealed partial class MetalRenderHost
{
    private static readonly ShaderImageShape SuperResolutionSampledShape =
        new(Volume: false, Arrayed: false, Cube: false, Storage: false, DynamicMip: false, NumericClass: TextureNumericClass.Float);
    private static readonly ShaderImageShape SuperResolutionStorageShape =
        new(Volume: false, Arrayed: false, Cube: false, Storage: true, DynamicMip: false, NumericClass: TextureNumericClass.Float);

    private static readonly nint SelSrTextureType = MetalNative.Selector("textureType");
    private static readonly nint SelSrSampleCount = MetalNative.Selector("sampleCount");
    private static readonly nint SelSrWidth = MetalNative.Selector("width");
    private static readonly nint SelSrHeight = MetalNative.Selector("height");
    private static readonly nint SelSrPixelFormat = MetalNative.Selector("pixelFormat");
    private const ulong SrTextureType2D = 2;

    private MetalSuperResolution? _superResolution;
    private Action<MetalEncoder>? _superResolutionEncoderStarted;
    private Action<MetalEncoder>? _superResolutionEncoderEnding;
    private long _superResolutionDispatches;
    private long _superResolutionRefusals;
    private long _superResolutionReported;
    private bool _superResolutionSinceFlip;

    /// <summary>
    /// The upscaler the first dispatch builds: SHARPEMU_PSSR_UPSCALER and SHARPEMU_METAL_V2_METALFX through
    /// <see cref="SuperResolutionSettings.Backend"/>.
    /// </summary>
    internal SuperResolutionBackend SuperResolutionBackendChoice { get; set; } = SuperResolutionSettings.Backend;

    /// <summary>The PS5-mode upscaling plan each dispatch is held against.</summary>
    internal Func<SuperResolutionPlan?> SuperResolutionPlanSource { get; set; } = static () => SuperResolutionSettings.Plan;

    /// <summary>The PSSR upscaler, created by the first dispatch (null before it).</summary>
    internal MetalSuperResolution? SuperResolution => _superResolution;

    /// <summary>Dispatches refused before an upscaler ran (no output or colour, a rejected descriptor).</summary>
    internal long SuperResolutionRefusals => Interlocked.Read(ref _superResolutionRefusals);

    void ICommandStreamHost.DispatchSuperResolution(SuperResolutionDispatch dispatch)
    {
        // It reads and writes images: in order with the draws around it, on the worker.
        if (PostToWorker(() => RecordSuperResolution(dispatch)))
        {
            return;
        }

        RecordSuperResolution(dispatch);
    }

    private readonly record struct SuperResolutionBinding(
        SuperResolutionInput Input, ResourceSlotIdentifier Identifier, MetalCachedImage Image, nint View, ImageRequest Request);

    private void RecordSuperResolution(SuperResolutionDispatch dispatch)
    {
        DrainDraws();
        Interlocked.Increment(ref _superResolutionDispatches);
        _superResolutionSinceFlip = true;
        if (!dispatch.Has(SuperResolutionInput.OutputColor) || !dispatch.Has(SuperResolutionInput.Color))
        {
            RefuseSuperResolution($"the dispatch has no output or input color (inputs=0x{dispatch.TextureMask:X2})");
            return;
        }

        var inputs = new List<SuperResolutionInput> { SuperResolutionInput.OutputColor, SuperResolutionInput.Color };
        foreach (var optional in (ReadOnlySpan<SuperResolutionInput>)[
                     SuperResolutionInput.Depth, SuperResolutionInput.MotionVectors, SuperResolutionInput.Exposure, SuperResolutionInput.ReactiveMask])
        {
            if (dispatch.Has(optional))
            {
                inputs.Add(optional);
            }
        }

        var bindings = new List<SuperResolutionBinding>(inputs.Count);
        try
        {
            using (ImageRequestBuilders.RejectInvalidDescriptors())
            {
                foreach (var input in inputs)
                {
                    bindings.Add(ResolveSuperResolutionImage(dispatch, input));
                }
            }
        }
        catch (TextureDescriptorRejectedException exception)
        {
            RefuseSuperResolution($"an input descriptor was rejected: {exception.Message}");
            return;
        }

        var output = bindings[0];
        foreach (var binding in bindings.Skip(1))
        {
            if (binding.Identifier == output.Identifier)
            {
                RefuseSuperResolution($"the output image is also its {binding.Input} input");
                return;
            }
        }

        // MetalFX encodes on the command buffer, not inside an encoder: the open pass ends here, and the
        // clears still owed to these images land first.
        EndEncoders(PassEndCause.SuperResolution);
        Span<nint> textures = stackalloc nint[bindings.Count];
        for (var index = 0; index < bindings.Count; index++)
        {
            textures[index] = bindings[index].Image.Texture;
        }

        foreach (var texture in textures)
        {
            LandKeptColorsOf(texture, KeptLanding.Transfer);
        }

        MaterializePendingClearsOf(textures);
        var commandBuffer = EnsureCommandBuffer();
        NoteRecordedWork();

        SuperResolutionBinding? Find(SuperResolutionInput input)
        {
            foreach (var binding in bindings)
            {
                if (binding.Input == input)
                {
                    return binding;
                }
            }

            return null;
        }

        var color = Find(SuperResolutionInput.Color)!.Value;
        var depth = Find(SuperResolutionInput.Depth);
        var motion = Find(SuperResolutionInput.MotionVectors);
        var exposure = Find(SuperResolutionInput.Exposure);
        var reactive = Find(SuperResolutionInput.ReactiveMask);
        var viewsSupported = bindings.All(binding => IsSingleSample2D(binding.View));
        var described = MetalSuperResolutionFrame.Describe(
            dispatch,
            ViewWidth(color.View), ViewHeight(color.View), ViewWidth(output.View), ViewHeight(output.View),
            motion is { } m ? ViewWidth(m.View) : 0, motion is { } m2 ? ViewHeight(m2.View) : 0,
            exposure is { } e ? ViewWidth(e.View) : 0, exposure is { } e2 ? ViewHeight(e2.View) : 0,
            MetalV2Native.SendValue(color.View, SelSrPixelFormat), MetalV2Native.SendValue(output.View, SelSrPixelFormat),
            SuperResolutionPlanSource());
        var depthFormat = depth is { } d ? (ulong)MetalV2Native.SendValue(d.View, SelSrPixelFormat) : 0;
        var frame = new MetalSuperResolutionFrame
        {
            ContextId = described.ContextId,
            Output = output.View,
            Color = color.View,
            Depth = depth?.View ?? 0,
            Motion = motion?.View ?? 0,
            Exposure = exposure?.View ?? 0,
            Reactive = reactive?.View ?? 0,
            DepthIsDepthFormat = depthFormat is MtlFormat.Depth32Float or MtlFormat.Depth16Unorm or MtlFormat.Depth32FloatStencil8,
            ColorWidth = described.ColorWidth,
            ColorHeight = described.ColorHeight,
            MotionWidth = described.MotionWidth,
            MotionHeight = described.MotionHeight,
            ExposureWidth = described.ExposureWidth,
            ExposureHeight = described.ExposureHeight,
            ColorFormat = described.ColorFormat,
            OutputFormat = described.OutputFormat,
            RenderX = described.RenderX,
            RenderY = described.RenderY,
            RenderWidth = described.RenderWidth,
            RenderHeight = described.RenderHeight,
            OutputWidth = described.OutputWidth,
            OutputHeight = described.OutputHeight,
            ScaledWidth = described.ScaledWidth,
            ScaledHeight = described.ScaledHeight,
            JitterX = described.JitterX,
            JitterY = described.JitterY,
            MotionScaleX = described.MotionScaleX,
            MotionScaleY = described.MotionScaleY,
            DisplayMotion = described.DisplayMotion,
            PreExposure = described.PreExposure,
            DepthReversed = described.DepthDirectionKnown
                ? described.DepthReversed
                : depth is { } d2 && DepthTestsRunReversed(ViewWidth(d2.View), ViewHeight(d2.View)),
            DepthDirectionKnown = described.DepthDirectionKnown,
            Reset = described.Reset,
            UseExposureTexture = described.UseExposureTexture,
            PassThrough = described.PassThrough,
            ViewSpaceDepth = described.ViewSpaceDepth,
            MotionVectorOffset = described.MotionVectorOffset,
            MotionVectorsJittered = described.MotionVectorsJittered,
            ViewsSupported = viewsSupported,
        };

        var service = _superResolution ??= new MetalSuperResolution(_device, SuperResolutionBackendChoice);
        _superResolutionEncoderStarted ??= encoder => WaitForPreviousEncoder(encoder, render: false);
        _superResolutionEncoderEnding ??= encoder => UpdateEncoderFence(encoder, render: false);
        var capture = PsmlExports.BeginCaptureFrame(dispatch.ContextId);
        MetalSuperResolutionCapture? dump = null;
        if (capture is { } captureFrame)
        {
            dump = new MetalSuperResolutionCapture();
            foreach (var binding in bindings.Skip(1))
            {
                dump.Copy(_device, commandBuffer, binding.View, $"{captureFrame.Path}-{binding.Input}",
                    binding.Request.Description.Data.Address, SubmissionSerial, _superResolutionEncoderStarted, _superResolutionEncoderEnding);
            }
        }

        var path = service.Encode(commandBuffer, frame, _superResolutionEncoderStarted, _superResolutionEncoderEnding);
        if (EncoderOrdering == EncoderOrderingMode.Event)
        {
            // The event mode orders encoders with a barrier after each; the PSSR encoders are ordered
            // among themselves through the scaler's own textures, so one barrier closes the group.
            EncodeEventBarrier(commandBuffer);
        }

        if (path != MetalSuperResolutionPath.None)
        {
            // The storage acquire already took GPU ownership of the output and marked it written, as a
            // guest compute write does; the copies' rule that a rewrite bumps the content version holds too.
            output.Image.NoteContentChanged();
        }

        NoteUpscaleForInterpolation(dispatch, output.Identifier, output.Image);

        if (dump is not null && capture is { } finished)
        {
            if (path != MetalSuperResolutionPath.None)
            {
                dump.Copy(_device, commandBuffer, output.View, $"{finished.Path}-OutputColor",
                    output.Request.Description.Data.Address, SubmissionSerial, _superResolutionEncoderStarted, _superResolutionEncoderEnding);
            }

            // A diagnostic: the frame waits for its copies, as the target dump does.
            FlushAndWaitForGpu();
            dump.WriteCompleted();
            dump.Dispose();
            finished.Complete();
            Console.Error.WriteLine(FormattableString.Invariant(
                $"[PSSR][INFO] Capture context={dispatch.ContextId} backend={path} render={frame.RenderWidth}x{frame.RenderHeight}+{frame.RenderX},{frame.RenderY} output={frame.OutputWidth}x{frame.OutputHeight} scaled={frame.ScaledWidth}x{frame.ScaledHeight} jitter={dispatch.JitterX},{dispatch.JitterY} path={finished.Path}"));
        }
    }

    private SuperResolutionBinding ResolveSuperResolutionImage(SuperResolutionDispatch dispatch, SuperResolutionInput input)
    {
        var storage = input == SuperResolutionInput.OutputColor;
        var resolution = ImageRequestBuilders.Texture(
            dispatch.Texture(input), storage ? SuperResolutionStorageShape : SuperResolutionSampledShape);
        var request = resolution.Request;
        var identifier = _imageCache.FindImage(ref request, resolution.ExactFormat);
        resolution = resolution with { Request = request };
        var found = _imageCache.GetImage(identifier);
        identifier = ImageRequestBuilders.ValidateTextureOwner(found.Description, ResourceSlotIdentifier.Invalid, identifier, resolution);
        request = resolution.Request;
        if (storage)
        {
            request = request with { View = request.View with { LevelCount = 1 } };
        }

        // The output is bound as a storage image, which takes GPU ownership and marks it written the way a
        // guest compute write does; the inputs are bound as textures, which bring them up to date first.
        var view = _imageCache.AcquireTextureView(identifier, request with { Role = storage ? ImageRole.StorageImage : ImageRole.Texture });
        return new SuperResolutionBinding(input, identifier, _imageCache.GetImage(identifier), view, request);
    }

    private static uint ViewWidth(nint view) => (uint)MetalV2Native.SendValue(view, SelSrWidth);

    private static uint ViewHeight(nint view) => (uint)MetalV2Native.SendValue(view, SelSrHeight);

    private static bool IsSingleSample2D(nint view) =>
        view != 0 && MetalV2Native.SendValue(view, SelSrTextureType) == SrTextureType2D &&
        MetalV2Native.SendValue(view, SelSrSampleCount) == 1;

    private void RefuseSuperResolution(string reason)
    {
        if (Interlocked.Increment(ref _superResolutionRefusals) <= 8)
        {
            Console.Error.WriteLine($"[PSSR][WARN] A super resolution dispatch was skipped: {reason}.");
        }
    }

    // A flip: upstream releases the upscaler's resources after 120 presents without a dispatch.
    private void NoteSuperResolutionFlip()
    {
        if (_superResolution is not { } service)
        {
            return;
        }

        if (_superResolutionSinceFlip)
        {
            _superResolutionSinceFlip = false;
            return;
        }

        if (service.NoteFlipWithoutDispatch())
        {
            ReleaseInterpolation();
        }
    }

    // A request may leave out which way its depth runs: the MFSR2 form has no projection. The game's own draws say it, by
    // the test they fill a depth buffer of that size with: nearer is greater, or nearer is less.
    private uint _requestDepthWidth;
    private uint _requestDepthHeight;
    private int _nearerIsGreater;
    private int _nearerIsLess;
    private bool? _depthTestsReversed;

    // Per draw, once a request without a direction was seen.
    private void NoteDepthDirection(MetalPipelineEntry entry, in DynamicDrawState state)
    {
        // A depth buffer can be larger than what the request reads of it, by its alignment.
        if (_requestDepthWidth == 0 || !entry.HasDepth || !state.DepthTestEnabled || !state.DepthWriteEnabled ||
            _depthAttachmentWidth - _requestDepthWidth >= 64 || _depthAttachmentHeight - _requestDepthHeight >= 64)
        {
            return;
        }

        switch (state.DepthCompare)
        {
            case GpuCompareOp.Greater or GpuCompareOp.GreaterOrEqual:
                _nearerIsGreater++;
                break;
            case GpuCompareOp.Less or GpuCompareOp.LessOrEqual:
                _nearerIsLess++;
                break;
        }
    }

    // For a request that does not say it: what the draws since the last one did, or what is known from before.
    private bool DepthTestsRunReversed(uint width, uint height)
    {
        var watched = _requestDepthWidth == width && _requestDepthHeight == height;
        if (_nearerIsGreater != _nearerIsLess)
        {
            var reversed = _nearerIsGreater > _nearerIsLess;
            if (_depthTestsReversed != reversed)
            {
                Console.Error.WriteLine(
                    $"[PSSR][INFO] The request does not say which way its depth runs. The game's depth tests at {width}x{height} do: " +
                    $"{(reversed ? "nearer is greater (reversed)" : "nearer is less")}, {_nearerIsGreater} draws against {_nearerIsLess}.");
            }

            _depthTestsReversed = reversed;
        }
        else if (watched && _depthTestsReversed is null)
        {
            MetalV2Diagnostics.WarnOnce("pssr-depth-direction",
                $"A PSSR request does not say which way its depth runs, and no draw since the last one fills a depth buffer of its size " +
                $"({width}x{height}): it is taken as nearer is less, which can leave trails along edges if it is wrong.");
        }

        (_nearerIsGreater, _nearerIsLess) = (0, 0);
        (_requestDepthWidth, _requestDepthHeight) = (width, height);
        return _depthTestsReversed ?? false;
    }

    // The PERF line's pssr field, only once a dispatch has been seen.
    private string TakeSuperResolutionReport()
    {
        var dispatches = Interlocked.Read(ref _superResolutionDispatches);
        if (dispatches == 0 && _superResolutionReported == 0)
        {
            return "";
        }

        _superResolutionReported = dispatches;
        return $" pssr=[dispatches={dispatches} skipped={SuperResolutionRefusals} {_superResolution?.Report()}]" + TakeInterpolationReport();
    }

    private void DisposeSuperResolution()
    {
        DisposeInterpolation();
        _superResolution?.Dispose();
        _superResolution = null;
    }
}
