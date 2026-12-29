// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Numerics;
using SharpEmu.Libs.Gpu.Upscaling;
using SharpEmu.Libs.VideoOut.Upscaling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>The path one PSSR dispatch took on the Metal backend.</summary>
internal enum MetalSuperResolutionPath
{
    None,              // refused: the output was not written (logged and counted)
    Temporal,          // MTLFXTemporalScaler
    Spatial,           // MTLFXSpatialScaler on the jitter-compensated colour
    JitterCompensated, // upstream's basic jitter-compensated blit
    Plain,             // a plain bilinear scaled blit
}

/// <summary>Why a dispatch did not take the preferred (temporal) path, one counter and one log line each.</summary>
internal enum MetalSuperResolutionReason
{
    None,
    Configured,          // SHARPEMU_PSSR_UPSCALER / SHARPEMU_METAL_V2_METALFX chose a lower path
    PassThrough,         // the guest asked for no upscaler
    TemporalUnsupported, // MetalFX or its temporal scaler is not available on this device
    NoMotionVectors,
    NoDepth,
    RenderOffset,        // MetalFX reads the top-left of its input (as FSR refuses it)
    MotionVectorOffset,
    ViewSpaceDepth,
    ScaleOutOfRange,     // output/render outside the scaler's supported range
    ScalerUnavailable,   // newTemporalScalerWithDevice: / newSpatialScalerWithDevice: returned nil
    SpatialUnsupported,
    ZeroJitter,          // the jitter-compensated blit needs a jitter to compensate
    IntegerFormat,       // refused: an integer colour or output cannot be filtered
    UnsupportedView,     // refused: not a single-sample 2D view
}

/// <summary>
/// One PSSR dispatch as the Metal paths take it: the textures (views of the guest images) and
/// the packet's parameters, already clamped to the images and with the upstream sign knobs applied.
/// </summary>
internal sealed class MetalSuperResolutionFrame
{
    public uint ContextId { get; init; }
    public nint Output { get; init; }
    public nint Color { get; init; }
    public nint Depth { get; init; }
    public nint Motion { get; init; }
    public nint Exposure { get; init; }
    public nint Reactive { get; init; }

    // Depth is a depth-format view (sampled as depth2d), not a colour twin.
    public bool DepthIsDepthFormat { get; init; }
    public uint ColorWidth { get; init; }
    public uint ColorHeight { get; init; }
    public uint MotionWidth { get; init; }
    public uint MotionHeight { get; init; }
    public uint ExposureWidth { get; init; }
    public uint ExposureHeight { get; init; }
    public ulong ColorFormat { get; init; }
    public ulong OutputFormat { get; init; }
    public uint RenderX { get; init; }
    public uint RenderY { get; init; }
    public uint RenderWidth { get; init; }
    public uint RenderHeight { get; init; }
    public uint OutputWidth { get; init; }
    public uint OutputHeight { get; init; }

    // What the MetalFX scaler outputs: the plan's output size when the frame follows a PS5-mode upscaling plan
    // (SuperResolutionPlan.Covers), which the last pass expands to the output rectangle; else the output rectangle.
    public uint ScaledWidth { get => field != 0 ? field : OutputWidth; init; }
    public uint ScaledHeight { get => field != 0 ? field : OutputHeight; init; }

    public bool Expands => ScaledWidth != OutputWidth || ScaledHeight != OutputHeight;

    // Guest jitter in render pixels after SHARPEMU_PSSR_JITTER_SIGN (upstream's convention: the raster
    // the guest drew is displaced by +jitter, which is where the jitter-compensated blit samples).
    public float JitterX { get; init; }
    public float JitterY { get; init; }

    // The factor that turns motion texture values into render-pixel offsets from the current position to
    // the previous one (FSR's MotionVectorScale convention, which upstream feeds the guest scale to),
    // after SHARPEMU_PSSR_MV_SIGN.
    public float MotionScaleX { get; init; }
    public float MotionScaleY { get; init; }

    // The motion texture is output-sized (display-resolution motion vectors).
    public bool DisplayMotion { get; init; }
    public float PreExposure { get; init; } = 1;
    public bool DepthReversed { get; init; }

    /// <summary>Whether the request says which way its depth runs, by its flag or its projection.</summary>
    public bool DepthDirectionKnown { get; init; }
    public bool Reset { get; init; }
    public bool UseExposureTexture { get; init; }
    public bool PassThrough { get; init; }
    public bool ViewSpaceDepth { get; init; }
    public bool MotionVectorOffset { get; init; }
    public bool MotionVectorsJittered { get; init; }
    public bool ViewsSupported { get; init; } = true;

    public bool HasDepth => Depth != 0;
    public bool HasMotion => Motion != 0;

    /// <summary>
    /// The packet's parameters for images of these sizes, mapped as upstream's FSR path maps them
    /// (VulkanVideoPresenter.SuperResolution.cs, FsrRuntime.Evaluate). Textures are filled in by the caller.
    /// </summary>
    public static MetalSuperResolutionFrame Describe(
        SuperResolutionDispatch dispatch,
        uint colorWidth, uint colorHeight, uint outputTextureWidth, uint outputTextureHeight,
        uint motionWidth = 0, uint motionHeight = 0, uint exposureWidth = 0, uint exposureHeight = 0,
        ulong colorFormat = 0, ulong outputFormat = 0, SuperResolutionPlan? plan = null)
    {
        var renderX = Math.Min(dispatch.RenderOffsetX, colorWidth - 1);
        var renderY = Math.Min(dispatch.RenderOffsetY, colorHeight - 1);
        var renderWidth = dispatch.RenderWidth is > 0 and var width ? Math.Min(width, colorWidth - renderX) : colorWidth - renderX;
        var renderHeight = dispatch.RenderHeight is > 0 and var height ? Math.Min(height, colorHeight - renderY) : colorHeight - renderY;
        var outputWidth = dispatch.OutputWidth is > 0 and var contextWidth ? Math.Min(contextWidth, outputTextureWidth) : outputTextureWidth;
        var outputHeight = dispatch.OutputHeight is > 0 and var contextHeight ? Math.Min(contextHeight, outputTextureHeight) : outputTextureHeight;
        var planned = plan is { } sizes && sizes.Covers(renderWidth, renderHeight, outputWidth, outputHeight);
        var displayMotion = (renderWidth != outputWidth || renderHeight != outputHeight) &&
            motionWidth == outputWidth && motionHeight == outputHeight;
        var motionSizeX = displayMotion ? outputWidth : renderWidth;
        var motionSizeY = displayMotion ? outputHeight : renderHeight;
        var exposureMode = MetalSuperResolutionTuning.Exposure;
        var depthReversed = (dispatch.Flags & SuperResolutionFlags.ReverseDepth) != 0
            ? true
            : MetalSuperResolutionTuning.InferReverseDepth(MetalSuperResolutionTuning.Projection(dispatch));
        return new MetalSuperResolutionFrame
        {
            ContextId = dispatch.ContextId,
            ColorWidth = colorWidth,
            ColorHeight = colorHeight,
            MotionWidth = motionWidth,
            MotionHeight = motionHeight,
            ExposureWidth = exposureWidth,
            ExposureHeight = exposureHeight,
            ColorFormat = colorFormat,
            OutputFormat = outputFormat,
            RenderX = renderX,
            RenderY = renderY,
            RenderWidth = renderWidth,
            RenderHeight = renderHeight,
            OutputWidth = outputWidth,
            OutputHeight = outputHeight,
            ScaledWidth = planned ? plan!.Value.OutputWidth : 0,
            ScaledHeight = planned ? plan!.Value.OutputHeight : 0,
            JitterX = FiniteOr(dispatch.JitterX, 0) * MetalSuperResolutionTuning.JitterSignX,
            JitterY = FiniteOr(dispatch.JitterY, 0) * MetalSuperResolutionTuning.JitterSignY,
            MotionScaleX = MotionScale(dispatch.MotionVectorScaleX, motionSizeX) * MetalSuperResolutionTuning.MotionSignX,
            MotionScaleY = MotionScale(dispatch.MotionVectorScaleY, motionSizeY) * MetalSuperResolutionTuning.MotionSignY,
            DisplayMotion = displayMotion,
            PreExposure = dispatch.PreExposure > 0 ? FiniteOr(dispatch.PreExposure, 1) : 1,
            DepthReversed = depthReversed == true,
            DepthDirectionKnown = depthReversed is not null,
            Reset = dispatch.Reset,
            UseExposureTexture = exposureWidth == 1 && exposureHeight == 1 && exposureMode != "auto" &&
                (exposureMode == "texture" || (dispatch.Flags & SuperResolutionFlags.AutoExposure) == 0),
            PassThrough = (dispatch.Flags & SuperResolutionFlags.PassThrough) != 0,
            ViewSpaceDepth = (dispatch.Flags & SuperResolutionFlags.ViewSpaceDepth) != 0,
            MotionVectorOffset = dispatch.MotionVectorOffsetX != 0 || dispatch.MotionVectorOffsetY != 0,
            MotionVectorsJittered = dispatch.MotionVectorsJittered,
        };
    }

    private static float FiniteOr(float value, float fallback) => float.IsFinite(value) ? value : fallback;

    private static float MotionScale(float value, uint fallback) => value != 0 ? FiniteOr(value, fallback) : fallback;
}

/// <summary>
/// Upstream's PSSR tuning knobs (SuperResolutionTuning in the Vulkan backend, which the macOS build
/// does not reference), read the same way: SHARPEMU_PSSR_JITTER_SIGN / SHARPEMU_PSSR_MV_SIGN ("x,y", a
/// negative value flips that axis), SHARPEMU_PSSR_EXPOSURE (auto|texture) and SHARPEMU_PSSR_HDR (1|0,
/// unset: from the colour format). SHARPEMU_PSSR_MV_JITTER_CANCEL=0 is the macOS off-switch for removing
/// the jitter from motion vectors that include it (upstream's FSR/XeSS flags, on by default).
/// </summary>
internal static class MetalSuperResolutionTuning
{
    public static readonly float JitterSignX = Sign("SHARPEMU_PSSR_JITTER_SIGN", 0);
    public static readonly float JitterSignY = Sign("SHARPEMU_PSSR_JITTER_SIGN", 1);
    public static readonly float MotionSignX = Sign("SHARPEMU_PSSR_MV_SIGN", 0);
    public static readonly float MotionSignY = Sign("SHARPEMU_PSSR_MV_SIGN", 1);
    public static readonly string? Exposure = Environment.GetEnvironmentVariable("SHARPEMU_PSSR_EXPOSURE")?.Trim().ToLowerInvariant();
    public static readonly bool CancelMotionJitter = Environment.GetEnvironmentVariable("SHARPEMU_PSSR_MV_JITTER_CANCEL")?.Trim() != "0";
    public static readonly string? Hdr = ReadHdr();

    private static string? ReadHdr()
    {
        var value = Environment.GetEnvironmentVariable("SHARPEMU_PSSR_HDR")?.Trim();
        if (value is { Length: > 0 } and not "0" and not "1")
        {
            Console.Error.WriteLine(
                $"[PSSR][WARN] SHARPEMU_PSSR_HDR={value} is not 0 or 1; the HDR colour handling is chosen from the colour format.");
        }

        return value;
    }

    public static Matrix4x4 Projection(SuperResolutionDispatch dispatch) => new(
        dispatch.Projection(0, 0), dispatch.Projection(0, 1), dispatch.Projection(0, 2), dispatch.Projection(0, 3),
        dispatch.Projection(1, 0), dispatch.Projection(1, 1), dispatch.Projection(1, 2), dispatch.Projection(1, 3),
        dispatch.Projection(2, 0), dispatch.Projection(2, 1), dispatch.Projection(2, 2), dispatch.Projection(2, 3),
        dispatch.Projection(3, 0), dispatch.Projection(3, 1), dispatch.Projection(3, 2), dispatch.Projection(3, 3));

    // Upstream's InferReverseDepth: true when the projection maps near depths above far ones, null when unsure.
    public static bool? InferReverseDepth(in Matrix4x4 projection)
    {
        bool? result = null;
        var columnDistance = MathF.Abs(MathF.Abs(projection.M43) - 1f);
        var rowDistance = MathF.Abs(MathF.Abs(projection.M34) - 1f);
        ReadOnlySpan<bool> conventions = columnDistance < rowDistance ? [true] : rowDistance < columnDistance ? [false] : [true, false];
        foreach (var column in conventions)
        {
            foreach (var forward in (ReadOnlySpan<float>)[1f, -1f])
            {
                var near = ClipDepth(projection, column, forward, out var nearW);
                var far = ClipDepth(projection, column, forward * 1000f, out var farW);
                if (nearW <= 0 || farW <= 0 || !float.IsFinite(near) || !float.IsFinite(far) || near == far)
                {
                    continue;
                }

                var reverse = near > far;
                if (result is { } previous && previous != reverse)
                {
                    return null;
                }

                result = reverse;
            }
        }

        return result;
    }

    private static float ClipDepth(in Matrix4x4 projection, bool column, float z, out float w)
    {
        var clipZ = column ? projection.M33 * z + projection.M34 : projection.M33 * z + projection.M43;
        w = column ? projection.M43 * z + projection.M44 : projection.M34 * z + projection.M44;
        return clipZ / w;
    }

    private static float Sign(string variable, int component)
    {
        var parts = Environment.GetEnvironmentVariable(variable)?.Split(',', StringSplitOptions.TrimEntries);
        return parts is { Length: > 0 } &&
               float.TryParse(parts[Math.Min(component, parts.Length - 1)], NumberStyles.Float, CultureInfo.InvariantCulture, out var value) &&
               value < 0
            ? -1f
            : 1f;
    }
}

/// <summary>
/// The Metal backend's PSSR upscaler: MetalFX temporal scaling, then MetalFX spatial scaling, then
/// upstream's jitter-compensated blit, then a plain scaled blit, chosen per dispatch in that order.
/// </summary>
/// <remarks>
/// MetalFX runs on scaler-owned private textures, never on the guest images: the guest images are
/// ordered by this host's encoder fence (and may be untracked), which MetalFX's own encoders cannot
/// wait on, and their formats, usages and view shapes are whatever the guest made. A compute pass
/// (which waits on the host's fence) copies the inputs in, MetalFX's encoders follow it through
/// Metal's hazard tracking of the scaler's own (tracked) textures, and a second compute pass (which
/// updates the fence) copies the result into the guest output. The two basic paths write the guest
/// output directly from one compute pass.
///
/// In PS5 mode a <see cref="SuperResolutionPlan"/> sizes the game for the display: the scaler stops at the plan's
/// output and the last pass expands it to the guest output, each guest pixel taking the area it covers, so the
/// presenter's scale back down to the display returns the scaler's pixels.
/// </remarks>
internal sealed class MetalSuperResolution : IDisposable
{
    // Upstream releases its upscaler resources after 120 presents without a dispatch.
    public const int IdleFramesBeforeRelease = 120;

    // MetalFX's own conventions relative to the frame's (upstream's) ones, pinned by the device tests
    // (MetalSuperResolutionDeviceTests: the jitter and motion-vector sign tests).
    internal const float TemporalJitterSign = 1f;
    internal const float TemporalMotionSign = 1f;

    /// <summary>
    /// The value added to staged motion-texture values that include the camera jitter (a v900 packet's
    /// flag), so that MetalFX, which takes motion without jitter, reprojects its history to the right place.
    /// </summary>
    /// <remarks>
    /// FSR's MotionJitterCancellation and XeSS's JitteredMotion flags (what upstream sets for the flag)
    /// subtract the jitter change from the vector: FSR computes (previousJitter - jitter) / renderSize and
    /// subtracts it from the vector in UV units (value * motionVectorScale / renderSize). In the frame's
    /// conventions (the raster is displaced by +jitter; value * motionScale is the render-pixel offset from
    /// the current position to the previous one) a static point moves by previousJitter - jitter, so
    /// <code>unjittered = value * motionScale - (previousJitter - jitter)</code>
    /// and, staged in texture units before MetalFX applies the scale,
    /// <code>bias = (jitter - previousJitter) / motionScale</code> per axis.
    /// Null when the scale cannot carry it (zero or not finite).
    /// </remarks>
    internal static Vector2? MotionJitterBias(Vector2 previousJitter, Vector2 jitter, Vector2 motionScale)
    {
        var bias = (jitter - previousJitter) / motionScale;
        return motionScale.X != 0 && motionScale.Y != 0 && float.IsFinite(bias.X) && float.IsFinite(bias.Y) ? bias : null;
    }

    private const ulong UsageShaderRead = 1;
    private const ulong UsageShaderWrite = 2;
    private const ulong StorageModePrivate = 2;

    private static readonly nint SelRelease = MetalNative.Selector("release");
    private static readonly nint SelTextureDescriptor =
        MetalNative.Selector("texture2DDescriptorWithPixelFormat:width:height:mipmapped:");
    private static readonly nint SelSetUsage = MetalNative.Selector("setUsage:");
    private static readonly nint SelSetStorageMode = MetalNative.Selector("setStorageMode:");
    private static readonly nint SelNewTexture = MetalNative.Selector("newTextureWithDescriptor:");

    private readonly nint _device;
    private readonly SuperResolutionBackend _backend;
    private readonly bool _temporalSupported;
    private readonly bool _spatialSupported;
    private readonly (float Min, float Max) _scaleRange;
    private readonly long[] _paths = new long[Enum.GetValues<MetalSuperResolutionPath>().Length];
    private readonly long[] _reasons = new long[Enum.GetValues<MetalSuperResolutionReason>().Length];
    private readonly HashSet<string> _logged = new(StringComparer.Ordinal);
    private MetalSuperResolutionKernels? _kernels;
    private TemporalState? _temporal;
    private SpatialState? _spatial;
    private nint _compiler;
    private long _scalerBuilds;
    private long _resets;
    private int _idleFrames;

    public MetalSuperResolution(nint device, SuperResolutionBackend backend)
    {
        _device = device;
        _backend = backend;
        var metalFx = backend is SuperResolutionBackend.MetalFxTemporal or SuperResolutionBackend.MetalFxSpatial;
        _temporalSupported = metalFx && MetalFxNative.TemporalSupported(device);
        _spatialSupported = metalFx && MetalFxNative.SpatialSupported(device);
        _scaleRange = _temporalSupported ? MetalFxNative.TemporalScaleRange(device) : (1f, 1f);
    }

    public SuperResolutionBackend Backend => _backend;

    // Whether jittered motion vectors have the jitter removed (SHARPEMU_PSSR_MV_JITTER_CANCEL; tests set it).
    internal bool CancelMotionJitter { get; init; } = MetalSuperResolutionTuning.CancelMotionJitter;

    public long PathCount(MetalSuperResolutionPath path) => Interlocked.Read(ref _paths[(int)path]);

    public long ReasonCount(MetalSuperResolutionReason reason) => Interlocked.Read(ref _reasons[(int)reason]);

    // Temporal and spatial scalers built (a new scaler on a key change: size, format or mode).
    public long ScalerBuilds => Interlocked.Read(ref _scalerBuilds);

    // Temporal encodes that cleared the scaler's history (guest reset or a fresh scaler).
    public long HistoryResets => Interlocked.Read(ref _resets);

    // The temporal scaler in use (tests read its properties back).
    internal nint TemporalScaler => _temporal?.Scaler.Handle ?? 0;

    /// <summary>What the last dispatch leaves for the frame interpolator; null unless it took the temporal path.</summary>
    internal MetalInterpolationInputs? LastTemporal { get; private set; }

    // Whether resources are held (released after IdleFramesBeforeRelease flips without a dispatch).
    public bool HoldsResources => _temporal is not null || _spatial is not null;

    /// <summary>Which way the scaler was last told the depth runs, for tests; null before it ran.</summary>
    internal bool? LastDepthReversed { get; private set; }

    /// <summary>
    /// The path a frame takes and the reason it is not the temporal one: pure, from the backend choice,
    /// the device's MetalFX support and the frame alone.
    /// </summary>
    internal static (MetalSuperResolutionPath Path, MetalSuperResolutionReason Reason) Choose(
        MetalSuperResolutionFrame frame, SuperResolutionBackend backend, bool temporalSupported, bool spatialSupported,
        (float Min, float Max) scaleRange)
    {
        if (!frame.ViewsSupported)
        {
            return (MetalSuperResolutionPath.None, MetalSuperResolutionReason.UnsupportedView);
        }

        if (IsIntegerFormat(frame.ColorFormat) || IsIntegerFormat(frame.OutputFormat))
        {
            return (MetalSuperResolutionPath.None, MetalSuperResolutionReason.IntegerFormat);
        }

        if (frame.PassThrough)
        {
            return (MetalSuperResolutionPath.Plain, MetalSuperResolutionReason.PassThrough);
        }

        var reason = MetalSuperResolutionReason.Configured;
        if (backend == SuperResolutionBackend.MetalFxTemporal)
        {
            reason = TemporalRefusal(frame, temporalSupported, scaleRange);
            if (reason == MetalSuperResolutionReason.None)
            {
                return (MetalSuperResolutionPath.Temporal, reason);
            }
        }

        if (backend is SuperResolutionBackend.MetalFxTemporal or SuperResolutionBackend.MetalFxSpatial)
        {
            if (spatialSupported && frame.ScaledWidth >= frame.RenderWidth && frame.ScaledHeight >= frame.RenderHeight)
            {
                return (MetalSuperResolutionPath.Spatial, reason);
            }

            if (backend == SuperResolutionBackend.MetalFxSpatial)
            {
                reason = spatialSupported ? MetalSuperResolutionReason.ScaleOutOfRange : MetalSuperResolutionReason.SpatialUnsupported;
            }
        }

        return HasJitter(frame)
            ? (MetalSuperResolutionPath.JitterCompensated, reason)
            : (MetalSuperResolutionPath.Plain, reason == MetalSuperResolutionReason.Configured ? MetalSuperResolutionReason.ZeroJitter : reason);
    }

    private static MetalSuperResolutionReason TemporalRefusal(
        MetalSuperResolutionFrame frame, bool temporalSupported, (float Min, float Max) scaleRange)
    {
        if (!temporalSupported)
        {
            return MetalSuperResolutionReason.TemporalUnsupported;
        }

        if (!frame.HasMotion)
        {
            return MetalSuperResolutionReason.NoMotionVectors;
        }

        if (!frame.HasDepth)
        {
            return MetalSuperResolutionReason.NoDepth;
        }

        if (frame.RenderX != 0 || frame.RenderY != 0)
        {
            return MetalSuperResolutionReason.RenderOffset;
        }

        if (frame.MotionVectorOffset)
        {
            return MetalSuperResolutionReason.MotionVectorOffset;
        }

        if (frame.ViewSpaceDepth)
        {
            return MetalSuperResolutionReason.ViewSpaceDepth;
        }

        var scaleX = (float)frame.ScaledWidth / frame.RenderWidth;
        var scaleY = (float)frame.ScaledHeight / frame.RenderHeight;
        return scaleX < scaleRange.Min || scaleX > scaleRange.Max || scaleY < scaleRange.Min || scaleY > scaleRange.Max
            ? MetalSuperResolutionReason.ScaleOutOfRange
            : MetalSuperResolutionReason.None;
    }

    private static bool HasJitter(MetalSuperResolutionFrame frame) =>
        (frame.JitterX != 0 || frame.JitterY != 0) && float.IsFinite(frame.JitterX) && float.IsFinite(frame.JitterY);

    /// <summary>
    /// Encodes the upscale of <paramref name="frame"/> into <paramref name="commandBuffer"/>, between
    /// the caller's encoders (none may be open). <paramref name="encoderStarted"/> and
    /// <paramref name="encoderEnding"/> are called for each compute encoder this opens, as the host
    /// orders its own encoders. Returns the path taken; None when the output was not written.
    /// </summary>
    public MetalSuperResolutionPath Encode(
        MetalCommandBuffer commandBuffer, MetalSuperResolutionFrame frame, Action<MetalEncoder>? encoderStarted = null, Action<MetalEncoder>? encoderEnding = null)
    {
        Volatile.Write(ref _idleFrames, 0);
        LastTemporal = null;
        var (path, reason) = Choose(frame, _backend, _temporalSupported, _spatialSupported, _scaleRange);
        if (path == MetalSuperResolutionPath.Temporal && !TryEncodeTemporal(commandBuffer, frame, encoderStarted, encoderEnding))
        {
            reason = MetalSuperResolutionReason.ScalerUnavailable;
            path = _spatialSupported ? MetalSuperResolutionPath.Spatial : HasJitter(frame)
                ? MetalSuperResolutionPath.JitterCompensated
                : MetalSuperResolutionPath.Plain;
        }

        if (path == MetalSuperResolutionPath.Spatial && !TryEncodeSpatial(commandBuffer, frame, encoderStarted, encoderEnding))
        {
            reason = MetalSuperResolutionReason.ScalerUnavailable;
            path = HasJitter(frame) ? MetalSuperResolutionPath.JitterCompensated : MetalSuperResolutionPath.Plain;
        }

        if (path is MetalSuperResolutionPath.JitterCompensated or MetalSuperResolutionPath.Plain)
        {
            EncodeBlit(commandBuffer, frame, path == MetalSuperResolutionPath.JitterCompensated, encoderStarted, encoderEnding);
        }

        Interlocked.Increment(ref _paths[(int)path]);
        Interlocked.Increment(ref _reasons[(int)reason]);
        NoteChoice(path, reason, frame);
        return path;
    }

    private void NoteChoice(MetalSuperResolutionPath path, MetalSuperResolutionReason reason, MetalSuperResolutionFrame frame)
    {
        if (!_logged.Add($"{path}/{reason}"))
        {
            return;
        }

        var detail = FormattableString.Invariant(
            $"render={frame.RenderWidth}x{frame.RenderHeight}+{frame.RenderX},{frame.RenderY} output={frame.OutputWidth}x{frame.OutputHeight} ") +
            (frame.Expands ? FormattableString.Invariant($"scaled={frame.ScaledWidth}x{frame.ScaledHeight} ") : "") +
            FormattableString.Invariant($"jitter={frame.JitterX},{frame.JitterY} depth={frame.HasDepth} motion={frame.HasMotion} backend={_backend}");
        Console.Error.WriteLine(path switch
        {
            MetalSuperResolutionPath.None => $"[PSSR][WARN] A super resolution dispatch was refused ({Describe(reason)}); its output keeps its previous contents. {detail}",
            MetalSuperResolutionPath.Temporal => $"[PSSR][INFO] Upscaling with MetalFX temporal scaling. {detail}",
            _ when reason is MetalSuperResolutionReason.Configured => $"[PSSR][INFO] Upscaling with the {Name(path)} (configured). {detail}",
            _ => $"[PSSR][WARN] Upscaling with the {Name(path)}: {Describe(reason)}. {detail}",
        });
    }

    private static string Name(MetalSuperResolutionPath path) => path switch
    {
        MetalSuperResolutionPath.Spatial => "MetalFX spatial scaler",
        MetalSuperResolutionPath.JitterCompensated => "basic upscaler (jitter compensated)",
        _ => "basic upscaler (plain scaled blit)",
    };

    private static string Describe(MetalSuperResolutionReason reason) => reason switch
    {
        MetalSuperResolutionReason.PassThrough => "the guest asked for pass-through",
        MetalSuperResolutionReason.TemporalUnsupported => "MetalFX temporal scaling is not available on this device",
        MetalSuperResolutionReason.NoMotionVectors => "the dispatch has no motion vectors",
        MetalSuperResolutionReason.NoDepth => "the dispatch has no depth",
        MetalSuperResolutionReason.RenderOffset => "the render rectangle has an offset",
        MetalSuperResolutionReason.MotionVectorOffset => "the motion vectors have an offset",
        MetalSuperResolutionReason.ViewSpaceDepth => "the depth is view-space depth",
        MetalSuperResolutionReason.ScaleOutOfRange => "the output/render ratio is outside the scaler's range",
        MetalSuperResolutionReason.ScalerUnavailable => "MetalFX did not create a scaler for these inputs",
        MetalSuperResolutionReason.SpatialUnsupported => "MetalFX spatial scaling is not available on this device",
        MetalSuperResolutionReason.ZeroJitter => "the dispatch has no jitter to compensate",
        MetalSuperResolutionReason.IntegerFormat => "an integer colour or output format cannot be filtered",
        MetalSuperResolutionReason.UnsupportedView => "an image is not a single-sample 2D view",
        _ => reason.ToString(),
    };

    // ---- Temporal ----

    private readonly record struct TemporalKey(
        uint ContextId, uint InputWidth, uint InputHeight, uint OutputWidth, uint OutputHeight,
        ulong ColorFormat, bool AutoExposure, bool Reactive);

    private sealed class TemporalState
    {
        public required TemporalKey Key;
        public required MetalFxScaler Scaler;
        public nint Color;
        public nint Depth;
        public nint Motion;
        public nint Output;
        public nint Exposure;
        public nint Reactive;
        public bool Fresh = true;

        // The jitter of the last frame encoded into this scaler's history (none before its first frame).
        public Vector2? PreviousJitter;

        public void Release()
        {
            Scaler.Release();
            foreach (var handle in (ReadOnlySpan<nint>)[Color, Depth, Motion, Output, Exposure, Reactive])
            {
                if (handle != 0)
                {
                    MetalNative.SendVoid(handle, SelRelease);
                }
            }
        }
    }

    // The scaler's colour and output format: 8-bit UNORM guest colour stays 8-bit, everything else
    // (float, sRGB read as linear, 10/16-bit) goes through half floats.
    internal static ulong StagingColorFormat(ulong guestColorFormat) =>
        guestColorFormat is MtlFormat.Rgba8Unorm or MtlFormat.Bgra8Unorm ? MtlFormat.Rgba8Unorm : MtlFormat.Rgba16Float;

    // The scaler's input textures hold the render rectangle, with room for it to grow inside the colour image
    // (dynamic resolution), but no more than the scaler outputs: it cannot be made for an input above its output,
    // and a planned output is smaller than the colour image of a game that keeps its full-size targets.
    internal static (uint Width, uint Height) ScalerInputSize(MetalSuperResolutionFrame frame) => (
        Math.Max(frame.RenderWidth, Math.Min(frame.ColorWidth, frame.ScaledWidth)),
        Math.Max(frame.RenderHeight, Math.Min(frame.ColorHeight, frame.ScaledHeight)));

    private bool TryEncodeTemporal(MetalCommandBuffer commandBuffer, MetalSuperResolutionFrame frame, Action<MetalEncoder>? started, Action<MetalEncoder>? ending)
    {
        var useReactive = frame.Reactive != 0;
        var (scalerWidth, scalerHeight) = ScalerInputSize(frame);
        var key = new TemporalKey(frame.ContextId, scalerWidth, scalerHeight, frame.ScaledWidth, frame.ScaledHeight,
            StagingColorFormat(frame.ColorFormat), !frame.UseExposureTexture, useReactive);
        if (_temporal is not { } state || state.Key != key)
        {
            _temporal?.Release();
            _temporal = null;
            state = BuildTemporal(key, commandBuffer.IsMetal4);
            if (state is null)
            {
                return false;
            }

            _temporal = state;
        }

        var kernels = Kernels();
        var encoder = OpenCompute(commandBuffer, started);
        // Every input fills the scaler's whole input texture, the render rectangle's edge repeated past it.
        var (inputWidth, inputHeight) = (state.Key.InputWidth, state.Key.InputHeight);
        var render = MetalStageParameters.Exact(0, 0, frame.RenderWidth, frame.RenderHeight, frame.ColorWidth, frame.ColorHeight, replicate: true);
        kernels.Stage(encoder, frame.Color, state.Color, render, false, inputWidth, inputHeight);
        kernels.Stage(encoder, frame.Depth, state.Depth, render, frame.DepthIsDepthFormat, inputWidth, inputHeight);
        var motionScaleX = frame.MotionScaleX;
        var motionScaleY = frame.MotionScaleY;
        if (frame.DisplayMotion)
        {
            motionScaleX *= (float)frame.RenderWidth / frame.OutputWidth;
            motionScaleY *= (float)frame.RenderHeight / frame.OutputHeight;
        }

        // A reset or a fresh scaler starts a new history: its first frame has no previous jitter to remove.
        var reset = frame.Reset || state.Fresh;
        var jitter = new Vector2(frame.JitterX, frame.JitterY);
        var motionBias = Vector2.Zero;
        if (frame.MotionVectorsJittered && CancelMotionJitter && !reset && state.PreviousJitter is { } previousJitter)
        {
            if (MotionJitterBias(previousJitter, jitter, new Vector2(motionScaleX, motionScaleY)) is { } bias)
            {
                motionBias = bias;
            }
            else
            {
                LogOnce("jittered-motion-scale", FormattableString.Invariant(
                    $"[PSSR][WARN] The jitter cannot be removed from motion vectors with the scale {motionScaleX},{motionScaleY}; they reach MetalFX with it."));
            }
        }

        state.PreviousJitter = jitter;
        if (frame.DisplayMotion)
        {
            // MetalFX takes render-resolution motion: resample the output-sized vectors and rescale them.
            kernels.Stage(encoder, frame.Motion, state.Motion, new MetalStageParameters(
                Vector2.Zero,
                new Vector2((float)frame.OutputWidth / frame.RenderWidth, (float)frame.OutputHeight / frame.RenderHeight),
                Vector2.Zero, Vector2.One / new Vector2(frame.MotionWidth, frame.MotionHeight),
                frame.RenderWidth, frame.RenderHeight, 1, 1, motionBias), false, inputWidth, inputHeight);
            LogOnce("display-motion", "[PSSR][INFO] The motion vectors are display-resolution; they are resampled to the render resolution for MetalFX.");
        }
        else
        {
            kernels.Stage(encoder, frame.Motion, state.Motion,
                MetalStageParameters.Exact(0, 0, frame.RenderWidth, frame.RenderHeight, frame.MotionWidth, frame.MotionHeight, replicate: true)
                    with { Bias = motionBias },
                false, inputWidth, inputHeight);
        }

        if (frame.UseExposureTexture)
        {
            kernels.Stage(encoder, frame.Exposure, state.Exposure, MetalStageParameters.Exact(0, 0, 1, 1, 1, 1));
        }

        if (useReactive)
        {
            kernels.Stage(encoder, frame.Reactive, state.Reactive, render, false, inputWidth, inputHeight);
        }

        state.Scaler.InputsWritten(encoder);
        CloseCompute(encoder, ending);
        if (frame.MotionVectorsJittered)
        {
            LogOnce("jittered-motion", CancelMotionJitter
                ? "[PSSR][INFO] The guest's motion vectors include the jitter (v900 packet); the jitter change since the previous frame is removed from them for MetalFX."
                : "[PSSR][WARN] The guest's motion vectors include the jitter (v900 packet); SHARPEMU_PSSR_MV_JITTER_CANCEL=0 passes them to MetalFX as they are.");
        }

        var scaler = state.Scaler.Handle;
        MetalNative.SendVoid(scaler, MetalFxNative.SelSetColorTexture, state.Color);
        MetalNative.SendVoid(scaler, MetalFxNative.SelSetDepthTexture, state.Depth);
        MetalNative.SendVoid(scaler, MetalFxNative.SelSetMotionTexture, state.Motion);
        MetalNative.SendVoid(scaler, MetalFxNative.SelSetOutputTexture, state.Output);
        MetalNative.SendVoid(scaler, MetalFxNative.SelSetExposureTexture, frame.UseExposureTexture ? state.Exposure : 0);
        if (useReactive)
        {
            MetalNative.SendVoid(scaler, MetalFxNative.SelSetReactiveTexture, state.Reactive);
        }

        MetalV2Native.SendVoidValue(scaler, MetalFxNative.SelSetContentWidth, frame.RenderWidth);
        MetalV2Native.SendVoidValue(scaler, MetalFxNative.SelSetContentHeight, frame.RenderHeight);
        MetalFxNative.SendVoidFloat(scaler, MetalFxNative.SelSetJitterX, TemporalJitterSign * frame.JitterX);
        MetalFxNative.SendVoidFloat(scaler, MetalFxNative.SelSetJitterY, TemporalJitterSign * frame.JitterY);
        MetalFxNative.SendVoidFloat(scaler, MetalFxNative.SelSetMotionScaleX, TemporalMotionSign * motionScaleX);
        MetalFxNative.SendVoidFloat(scaler, MetalFxNative.SelSetMotionScaleY, TemporalMotionSign * motionScaleY);
        MetalFxNative.SendVoidFloat(scaler, MetalFxNative.SelSetPreExposure, frame.PreExposure);
        MetalNative.SendVoidBool(scaler, MetalFxNative.SelSetDepthReversed, frame.DepthReversed);
        LastDepthReversed = frame.DepthReversed;
        MetalNative.SendVoidBool(scaler, MetalFxNative.SelSetReset, reset);
        if (reset)
        {
            Interlocked.Increment(ref _resets);
        }

        state.Fresh = false;
        state.Scaler.Encode(commandBuffer, [state.Color, state.Depth, state.Motion, state.Output, state.Exposure, state.Reactive]);
        CopyOut(commandBuffer, state.Output, frame, started, ending);
        LastTemporal = new MetalInterpolationInputs(
            state.Depth, state.Motion, state.Key.InputWidth, state.Key.InputHeight, frame.RenderWidth, frame.RenderHeight,
            frame.OutputWidth, frame.OutputHeight, jitter, new Vector2(motionScaleX, motionScaleY), frame.DepthReversed, reset);
        return true;
    }

    private TemporalState? BuildTemporal(TemporalKey key, bool metal4)
    {
        var descriptor = MetalFxNative.NewDescriptor("MTLFXTemporalScalerDescriptor");
        try
        {
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetColorFormat, (nuint)key.ColorFormat);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetDepthFormat, (nuint)MtlFormat.R32Float);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetMotionFormat, (nuint)MtlFormat.Rg16Float);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetOutputFormat, (nuint)key.ColorFormat);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetInputWidth, key.InputWidth);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetInputHeight, key.InputHeight);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetOutputWidth, key.OutputWidth);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetOutputHeight, key.OutputHeight);
            MetalNative.SendVoidBool(descriptor, MetalFxNative.SelSetAutoExposure, key.AutoExposure);
            // The render size may change per frame (dynamic resolution) inside the colour image.
            MetalNative.SendVoidBool(descriptor, MetalFxNative.SelSetContentPropertiesEnabled, true);
            MetalFxNative.SendVoidFloat(descriptor, MetalFxNative.SelSetContentMinScale, _scaleRange.Min);
            MetalFxNative.SendVoidFloat(descriptor, MetalFxNative.SelSetContentMaxScale, _scaleRange.Max);
            if (key.Reactive)
            {
                MetalNative.SendVoidBool(descriptor, MetalFxNative.SelSetReactiveEnabled, true);
                MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetReactiveFormat, (nuint)MtlFormat.R8Unorm);
            }

            var made = MetalFxScaler.Create(
                _device, descriptor, MetalFxNative.SelNewTemporal, MetalFxNative.SelNewMetal4Temporal, Compiler(metal4));
            if (made is null)
            {
                LogOnce($"temporal-nil-{key}", $"[PSSR][WARN] MetalFX did not create a temporal scaler for {key}.");
                return null;
            }

            var scaler = made.Handle;
            Interlocked.Increment(ref _scalerBuilds);
            var state = new TemporalState { Key = key, Scaler = made };
            state.Color = NewTexture(key.ColorFormat, key.InputWidth, key.InputHeight, Usage(scaler, MetalFxNative.SelColorUsage));
            state.Depth = NewTexture(MtlFormat.R32Float, key.InputWidth, key.InputHeight, Usage(scaler, MetalFxNative.SelDepthUsage));
            state.Motion = NewTexture(MtlFormat.Rg16Float, key.InputWidth, key.InputHeight, Usage(scaler, MetalFxNative.SelMotionUsage));
            state.Output = NewTexture(key.ColorFormat, key.OutputWidth, key.OutputHeight, Usage(scaler, MetalFxNative.SelOutputUsage));
            state.Exposure = key.AutoExposure ? 0 : NewTexture(MtlFormat.R16Float, 1, 1, UsageShaderRead);
            state.Reactive = key.Reactive
                ? NewTexture(MtlFormat.R8Unorm, key.InputWidth, key.InputHeight, Usage(scaler, MetalFxNative.SelReactiveUsage))
                : 0;
            return state;
        }
        finally
        {
            MetalNative.SendVoid(descriptor, SelRelease);
        }
    }

    // What makes scalers for Metal 4 command buffers; zero for a classic one, or where MetalFX has none for Metal 4 (the
    // scaler then runs on a classic part of the command buffer).
    private nint Compiler(bool metal4)
    {
        if (!metal4)
        {
            return 0;
        }

        if (!MetalFxNative.Metal4Supported(_device))
        {
            LogOnce("metal4fx", "[PSSR][INFO] MetalFX has no Metal 4 scalers on this device; its classic ones are used.");
            return 0;
        }

        return _compiler != 0 ? _compiler : _compiler = Metal4Native.NewCompiler(_device);
    }

    // ---- Spatial ----

    private readonly record struct SpatialKey(
        uint InputWidth, uint InputHeight, uint OutputWidth, uint OutputHeight, ulong ColorFormat, nuint ProcessingMode);

    private sealed class SpatialState
    {
        public required SpatialKey Key;
        public required MetalFxScaler Scaler;
        public nint Color;
        public nint Output;

        public void Release()
        {
            Scaler.Release();
            foreach (var handle in (ReadOnlySpan<nint>)[Color, Output])
            {
                if (handle != 0)
                {
                    MetalNative.SendVoid(handle, SelRelease);
                }
            }
        }
    }

    // What the spatial scaler is told the colour holds. The staging copy reads through the guest view,
    // so an sRGB image arrives decoded (linear); a UNORM image holds display-referred values.
    // SHARPEMU_PSSR_HDR (upstream's knob) forces HDR handling on (1) or off (0, LDR: linear when an sRGB
    // view decoded it, perceptual otherwise); unset, the format decides.
    internal static nuint SpatialProcessingMode(ulong guestColorFormat) =>
        SpatialProcessingMode(guestColorFormat, MetalSuperResolutionTuning.Hdr);

    internal static nuint SpatialProcessingMode(ulong guestColorFormat, string? hdr) => (hdr, guestColorFormat) switch
    {
        ("1", _) => MetalFxNative.SpatialHdr,
        (_, MtlFormat.Rgba8UnormSrgb or MtlFormat.Bgra8UnormSrgb or MtlFormat.R8UnormSrgb or MtlFormat.Rg8UnormSrgb) => MetalFxNative.SpatialLinear,
        ("0", _) => MetalFxNative.SpatialPerceptual,
        (_, MtlFormat.Rgba8Unorm or MtlFormat.Bgra8Unorm or MtlFormat.Rgb10A2Unorm or MtlFormat.Bgr10A2Unorm or
            MtlFormat.Rgba16Unorm) => MetalFxNative.SpatialPerceptual,
        _ => MetalFxNative.SpatialHdr,
    };

    private bool TryEncodeSpatial(MetalCommandBuffer commandBuffer, MetalSuperResolutionFrame frame, Action<MetalEncoder>? started, Action<MetalEncoder>? ending)
    {
        var (scalerWidth, scalerHeight) = ScalerInputSize(frame);
        var key = new SpatialKey(scalerWidth, scalerHeight, frame.ScaledWidth, frame.ScaledHeight,
            StagingColorFormat(frame.ColorFormat), SpatialProcessingMode(frame.ColorFormat));
        if (_spatial is not { } state || state.Key != key)
        {
            _spatial?.Release();
            _spatial = null;
            state = BuildSpatial(key, commandBuffer.IsMetal4);
            if (state is null)
            {
                return false;
            }

            _spatial = state;
        }

        // The spatial scaler has no jitter input: the staging copy samples the colour where the jitter
        // moved it (the jitter-compensated blit's correction), so a jittered sequence does not shimmer.
        var encoder = OpenCompute(commandBuffer, started);
        Kernels().Stage(encoder, frame.Color, state.Color, new MetalStageParameters(
            new Vector2(frame.RenderX, frame.RenderY), Vector2.One, HasJitter(frame) ? new Vector2(frame.JitterX, frame.JitterY) : Vector2.Zero,
            Vector2.One / new Vector2(frame.ColorWidth, frame.ColorHeight), frame.RenderWidth, frame.RenderHeight,
            HasJitter(frame) ? 1u : 0u, 1), false, key.InputWidth, key.InputHeight);
        state.Scaler.InputsWritten(encoder);
        CloseCompute(encoder, ending);
        MetalNative.SendVoid(state.Scaler.Handle, MetalFxNative.SelSetColorTexture, state.Color);
        MetalNative.SendVoid(state.Scaler.Handle, MetalFxNative.SelSetOutputTexture, state.Output);
        MetalV2Native.SendVoidValue(state.Scaler.Handle, MetalFxNative.SelSetContentWidth, frame.RenderWidth);
        MetalV2Native.SendVoidValue(state.Scaler.Handle, MetalFxNative.SelSetContentHeight, frame.RenderHeight);
        state.Scaler.Encode(commandBuffer, [state.Color, state.Output]);
        CopyOut(commandBuffer, state.Output, frame, started, ending);
        return true;
    }

    private SpatialState? BuildSpatial(SpatialKey key, bool metal4)
    {
        var descriptor = MetalFxNative.NewDescriptor("MTLFXSpatialScalerDescriptor");
        try
        {
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetColorFormat, (nuint)key.ColorFormat);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetOutputFormat, (nuint)key.ColorFormat);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetInputWidth, key.InputWidth);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetInputHeight, key.InputHeight);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetOutputWidth, key.OutputWidth);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetOutputHeight, key.OutputHeight);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetColorProcessingMode, key.ProcessingMode);
            var made = MetalFxScaler.Create(
                _device, descriptor, MetalFxNative.SelNewSpatial, MetalFxNative.SelNewMetal4Spatial, Compiler(metal4));
            if (made is null)
            {
                LogOnce($"spatial-nil-{key}", $"[PSSR][WARN] MetalFX did not create a spatial scaler for {key}.");
                return null;
            }

            var scaler = made.Handle;
            Interlocked.Increment(ref _scalerBuilds);
            return new SpatialState
            {
                Key = key,
                Scaler = made,
                Color = NewTexture(key.ColorFormat, key.InputWidth, key.InputHeight, Usage(scaler, MetalFxNative.SelColorUsage)),
                Output = NewTexture(key.ColorFormat, key.OutputWidth, key.OutputHeight, Usage(scaler, MetalFxNative.SelOutputUsage)),
            };
        }
        finally
        {
            MetalNative.SendVoid(descriptor, SelRelease);
        }
    }

    // ---- Basic ----

    private void EncodeBlit(MetalCommandBuffer commandBuffer, MetalSuperResolutionFrame frame, bool jitterCompensated, Action<MetalEncoder>? started, Action<MetalEncoder>? ending)
    {
        var encoder = OpenCompute(commandBuffer, started);
        Kernels().Blit(encoder, frame.Color, frame.Output, MetalBlitParameters.For(
            frame.ColorWidth, frame.ColorHeight, frame.RenderX, frame.RenderY, frame.RenderWidth, frame.RenderHeight,
            frame.OutputWidth, frame.OutputHeight,
            jitterCompensated ? new Vector2(frame.JitterX, frame.JitterY) : Vector2.Zero));
        CloseCompute(encoder, ending);
    }

    private void CopyOut(MetalCommandBuffer commandBuffer, nint scaled, MetalSuperResolutionFrame frame, Action<MetalEncoder>? started, Action<MetalEncoder>? ending)
    {
        var encoder = OpenCompute(commandBuffer, started);
        if (frame.Expands)
        {
            Kernels().Expand(encoder, scaled, frame.Output,
                MetalBlitParameters.Expand(frame.ScaledWidth, frame.ScaledHeight, frame.OutputWidth, frame.OutputHeight));
        }
        else
        {
            Kernels().Stage(encoder, scaled, frame.Output,
                MetalStageParameters.Exact(0, 0, frame.OutputWidth, frame.OutputHeight, frame.OutputWidth, frame.OutputHeight));
        }

        CloseCompute(encoder, ending);
    }

    private MetalSuperResolutionKernels Kernels() => _kernels ??= new MetalSuperResolutionKernels(_device);

    internal static MetalEncoder OpenCompute(MetalCommandBuffer commandBuffer, Action<MetalEncoder>? started)
    {
        var encoder = commandBuffer.ComputeEncoder();
        if (encoder.IsNull)
        {
            throw SharpEmu.Libs.Gpu.Scheduling.GpuFatal.Fatal("A Metal compute encoder could not be created for a PSSR dispatch.");
        }

        started?.Invoke(encoder);
        return encoder;
    }

    internal static void CloseCompute(MetalEncoder encoder, Action<MetalEncoder>? ending)
    {
        ending?.Invoke(encoder);
        encoder.EndEncoding();
    }

    internal static ulong Usage(nint scaler, nint selector) =>
        MetalV2Native.SendValue(scaler, selector) | UsageShaderRead | UsageShaderWrite;

    private nint NewTexture(ulong format, uint width, uint height, ulong usage) => NewTexture(_device, format, width, height, usage);

    internal static nint NewTexture(nint device, ulong format, uint width, uint height, ulong usage)
    {
        var descriptor = MetalNative.SendTextureDescriptor(
            MetalNative.Class("MTLTextureDescriptor"), SelTextureDescriptor, (nuint)format, width, height, false);
        MetalV2Native.SendVoidValue(descriptor, SelSetUsage, (nuint)(usage | UsageShaderWrite));
        MetalV2Native.SendVoidValue(descriptor, SelSetStorageMode, (nuint)StorageModePrivate);
        var texture = MetalNative.Send(device, SelNewTexture, descriptor);
        return texture != 0
            ? texture
            : throw SharpEmu.Libs.Gpu.Scheduling.GpuFatal.Fatal($"A PSSR scaler texture could not be created: format={format} {width}x{height}.");
    }

    internal static bool IsIntegerFormat(ulong format) => format is
        MtlFormat.R8Uint or MtlFormat.R8Sint or MtlFormat.R16Uint or MtlFormat.R16Sint or MtlFormat.Rg8Uint or MtlFormat.Rg8Sint or
        MtlFormat.R32Uint or MtlFormat.R32Sint or MtlFormat.Rg16Uint or MtlFormat.Rg16Sint or MtlFormat.Rgba8Uint or MtlFormat.Rgba8Sint or
        MtlFormat.Rgb10A2Uint or MtlFormat.Rg32Uint or MtlFormat.Rg32Sint or MtlFormat.Rgba16Uint or MtlFormat.Rgba16Sint or
        MtlFormat.Rgba32Uint or MtlFormat.Rgba32Sint or MtlFormat.Stencil8 or MtlFormat.X32Stencil8;

    private void LogOnce(string key, string message)
    {
        if (_logged.Add(key))
        {
            Console.Error.WriteLine(message);
        }
    }

    /// <summary>A flip with no dispatch since the last one; true when the resources were released.</summary>
    public bool NoteFlipWithoutDispatch()
    {
        if (!HoldsResources || Interlocked.Increment(ref _idleFrames) < IdleFramesBeforeRelease)
        {
            return false;
        }

        ReleaseResources();
        Console.Error.WriteLine("[PSSR][INFO] The game stopped using PSSR; MetalFX resources are released until it upscales again.");
        return true;
    }

    // Command buffers retain what they encoded, so the scalers and textures may go while work using them is in flight.
    public void ReleaseResources()
    {
        LastTemporal = null;
        _temporal?.Release();
        _temporal = null;
        _spatial?.Release();
        _spatial = null;
        Volatile.Write(ref _idleFrames, 0);
    }

    /// <summary>The PERF line's pssr field: dispatches by path, scaler builds, and the reasons for lower paths.</summary>
    public string Report()
    {
        var text =
            $"temporal={PathCount(MetalSuperResolutionPath.Temporal)} spatial={PathCount(MetalSuperResolutionPath.Spatial)} " +
            $"jitter={PathCount(MetalSuperResolutionPath.JitterCompensated)} plain={PathCount(MetalSuperResolutionPath.Plain)} " +
            $"refused={PathCount(MetalSuperResolutionPath.None)} builds={ScalerBuilds} resets={HistoryResets}";
        foreach (var reason in Enum.GetValues<MetalSuperResolutionReason>())
        {
            if (reason != MetalSuperResolutionReason.None && ReasonCount(reason) is > 0 and var count)
            {
                text += FormattableString.Invariant($" {reason}={count}");
            }
        }

        return text;
    }

    public void Dispose()
    {
        ReleaseResources();
        _kernels?.Dispose();
        _kernels = null;
        if (_compiler != 0)
        {
            MetalNative.SendVoid(_compiler, SelRelease);
            _compiler = 0;
        }
    }
}
