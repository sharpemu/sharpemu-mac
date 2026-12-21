// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.VideoOut;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>How the presenter scaled a guest frame up to its place in the drawable.</summary>
internal enum MetalPresentUpscalePath
{
    MetalFx,     // MTLFXSpatialScaler to the viewport's size, then drawn 1:1
    Reused,      // the same frame presented again: the earlier MetalFX output is drawn
    Bilinear,    // the present pass's bilinear sampler (the switch is off, or no upscale is wanted)
    Refused,     // MetalFX was wanted but would not take the frame: drawn bilinear, logged once per reason
}

/// <summary>When the presenter scales a guest frame with MetalFX (<see cref="MetalPresentUpscaler.EnvironmentVariable"/>).</summary>
internal enum MetalPresentUpscaleMode
{
    Auto,    // unset or "auto": only a frame below 1920x1080 (MetalPresentUpscaler.AutoBelowWidth/Height)
    Always,  // "1": every frame smaller than its place in the window
    Never,   // "0", or SHARPEMU_METAL_V2_METALFX=0: the bilinear stretch
}

/// <summary>
/// The presenter's output scaler. When the guest's display buffer is smaller than the place the frame takes in the
/// window (a display resolution below the window size, or a Retina window), the frame is scaled to that size with
/// MetalFX spatial scaling and then drawn 1:1, instead of being stretched by the present pass's bilinear sampler.
/// Needs no motion data, so every title gets it. By default (<see cref="MetalPresentUpscaleMode.Auto"/>) only a frame
/// below 1920x1080 is scaled, so the default 1080p output keeps its picture and its GPU time (about 1.9 ms per frame
/// into a Retina window); <see cref="EnvironmentVariable"/>=1 scales every frame smaller than its place, and =0 (or
/// <c>SHARPEMU_METAL_V2_METALFX=0</c>) keeps the bilinear stretch. A frame MetalFX will not take is drawn bilinear and
/// the reason is logged once and counted (<see cref="Report"/>), never silently.
/// </summary>
/// <remarks>
/// The frame is first copied into a private 2D staging texture (8-bit UNORM stays 8-bit, everything else goes through
/// half floats, as the PSSR spatial path does), so any 2D colour format the present pass samples can be scaled. The
/// MetalFX output keeps the values the present pass would have sampled (an sRGB source arrives decoded), so the
/// present pass is chosen by the frame's own format, not the output's. The output is kept, and a frame presented again
/// (the window redraws for an overlay) is not scaled again.
/// </remarks>
internal sealed class MetalPresentUpscaler : IDisposable
{
    internal const string EnvironmentVariable = "SHARPEMU_METAL_V2_METALFX_PRESENT";

    // MetalFX takes textures up to the device's 2D limit; a cover-scaled viewport can be far larger than the drawable.
    internal const uint MaxOutputSide = 16384;

    private static readonly nint SelCommandBufferComputeEncoder = MetalNative.Selector("computeCommandEncoder");
    private static readonly nint SelEndEncoding = MetalNative.Selector("endEncoding");
    private static readonly nint SelRelease = MetalNative.Selector("release");
    private static readonly nint SelTextureType = MetalNative.Selector("textureType");
    private static readonly nint SelSampleCount = MetalNative.Selector("sampleCount");
    private static readonly nint SelTextureDescriptor = MetalNative.Selector("texture2DDescriptorWithPixelFormat:width:height:mipmapped:");
    private static readonly nint SelSetUsage = MetalNative.Selector("setUsage:");
    private static readonly nint SelSetStorageMode = MetalNative.Selector("setStorageMode:");
    private static readonly nint SelNewTexture = MetalNative.Selector("newTextureWithDescriptor:");

    private const ulong TextureType2D = 2;
    private const ulong UsageShaderRead = 0x1;
    private const ulong UsageShaderWrite = 0x2;
    private const ulong StorageModePrivate = 2;

    private readonly nint _device;
    private readonly MetalPresentUpscaleMode _mode;
    private readonly long[] _paths = new long[Enum.GetValues<MetalPresentUpscalePath>().Length];
    private readonly HashSet<string> _logged = new(StringComparer.Ordinal);
    private readonly HashSet<ScalerKey> _refusedKeys = [];
    private MetalSuperResolutionKernels? _kernels;
    private bool? _supported;
    private ScalerState? _state;
    private long _builds;
    private nint _lastSource;
    private long _lastSequence;

    // Auto scales only a frame at most this size on both axes and smaller on one (720p, 1600x900, 1920x800, 540p).
    internal const uint AutoBelowWidth = 1920;
    internal const uint AutoBelowHeight = 1080;

    public MetalPresentUpscaler(nint device, MetalPresentUpscaleMode mode)
    {
        _device = device;
        _mode = mode;
    }

    /// <summary>
    /// The switch: <c>SHARPEMU_METAL_V2_METALFX=0</c> or <see cref="EnvironmentVariable"/>=0 is
    /// <see cref="MetalPresentUpscaleMode.Never"/>, 1 is <see cref="MetalPresentUpscaleMode.Always"/>, unset or
    /// <c>auto</c> is <see cref="MetalPresentUpscaleMode.Auto"/>. Any other value is <c>null</c>: the caller refuses it
    /// loudly and keeps the default.
    /// </summary>
    internal static MetalPresentUpscaleMode? ModeBy(string? presentSwitch, string? metalFxSwitch)
    {
        if (metalFxSwitch?.Trim() == "0")
        {
            return MetalPresentUpscaleMode.Never;
        }

        return presentSwitch?.Trim().ToLowerInvariant() switch
        {
            null or "" or "auto" => MetalPresentUpscaleMode.Auto,
            "1" => MetalPresentUpscaleMode.Always,
            "0" => MetalPresentUpscaleMode.Never,
            _ => null,
        };
    }

    /// <summary>The mode the environment asks for; a value <see cref="ModeBy"/> does not know is logged and the default
    /// (<see cref="MetalPresentUpscaleMode.Auto"/>) is used.</summary>
    internal static MetalPresentUpscaleMode ModeFromEnvironment()
    {
        var present = Environment.GetEnvironmentVariable(EnvironmentVariable);
        if (ModeBy(present, Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_METALFX")) is { } mode)
        {
            return mode;
        }

        Console.Error.WriteLine(
            $"[METAL-PRESENT][WARN] {EnvironmentVariable}={present} ignored: expected auto, 1 or 0; output scaling stays auto.");
        return MetalPresentUpscaleMode.Auto;
    }

    public MetalPresentUpscaleMode Mode => _mode;

    public bool Enabled => _mode != MetalPresentUpscaleMode.Never;

    public long PathCount(MetalPresentUpscalePath path) => Interlocked.Read(ref _paths[(int)path]);

    /// <summary>
    /// The size a <paramref name="frameWidth"/> x <paramref name="frameHeight"/> frame is scaled to before it is drawn
    /// into <paramref name="viewport"/>, or null when it is drawn as it is: the viewport is not larger on both axes (no
    /// upscale, or a stretch that shrinks one axis), the user asked for integer scaling (whole-pixel blocks, which a
    /// reconstructing scaler would undo), the viewport is beyond a texture's size, or under
    /// <see cref="MetalPresentUpscaleMode.Auto"/> the frame is not below 1920x1080.
    /// </summary>
    internal static (uint Width, uint Height)? TargetSize(
        PresentViewport viewport, uint frameWidth, uint frameHeight, HostScalingMode mode,
        MetalPresentUpscaleMode upscale = MetalPresentUpscaleMode.Always)
    {
        if (mode == HostScalingMode.Integer || frameWidth == 0 || frameHeight == 0 || upscale == MetalPresentUpscaleMode.Never)
        {
            return null;
        }

        if (upscale == MetalPresentUpscaleMode.Auto &&
            (frameWidth > AutoBelowWidth || frameHeight > AutoBelowHeight ||
             (frameWidth == AutoBelowWidth && frameHeight == AutoBelowHeight)))
        {
            return null;
        }

        var width = Math.Round(viewport.Width);
        var height = Math.Round(viewport.Height);
        if (width > MaxOutputSide || height > MaxOutputSide || width < frameWidth || height < frameHeight ||
            (width == frameWidth && height == frameHeight))
        {
            return null;
        }

        return ((uint)width, (uint)height);
    }

    /// <summary>
    /// Encodes the scale of guest frame <paramref name="sequence"/> into <paramref name="commandBuffer"/> (outside any
    /// encoder) and returns the texture to draw 1:1, or 0 when the frame is drawn bilinear as it is.
    /// <paramref name="target"/> is <see cref="TargetSize"/>'s answer.
    /// </summary>
    public nint Scale(nint commandBuffer, nint source, uint width, uint height, ulong format, long sequence,
        (uint Width, uint Height)? target)
    {
        if (!Enabled || target is not { } size)
        {
            Count(MetalPresentUpscalePath.Bilinear);
            return 0;
        }

        _supported ??= MetalFxNative.SpatialSupported(_device);
        if (_supported != true)
        {
            return Refuse("unsupported", "MetalFX spatial scaling is not available on this device");
        }

        if (MetalSuperResolution.IsIntegerFormat(format))
        {
            return Refuse($"format-{format}", $"the frame's format {format} is an integer format");
        }

        if (MetalV2Native.SendValue(source, SelTextureType) != TextureType2D || MetalV2Native.SendValue(source, SelSampleCount) > 1)
        {
            return Refuse("texture-type", "the frame is not a single-sample 2D texture");
        }

        var stagingFormat = MetalSuperResolution.StagingColorFormat(format);
        var key = new ScalerKey(width, height, size.Width, size.Height, stagingFormat,
            MetalSuperResolution.SpatialProcessingMode(format, hdr: null));
        if (_state is { } current && current.Key == key && source == _lastSource && sequence == _lastSequence && sequence != 0)
        {
            Count(MetalPresentUpscalePath.Reused);
            return current.Output;
        }

        if (_state is null || _state.Key != key)
        {
            if (_refusedKeys.Contains(key))
            {
                Count(MetalPresentUpscalePath.Refused);
                return 0;
            }

            _state?.Release();
            _state = null;
            _state = Build(key);
            if (_state is null)
            {
                _refusedKeys.Add(key);
                return Refuse($"scaler-{key}", $"MetalFX did not create a spatial scaler for {key}");
            }
        }

        var state = _state;
        var encoder = MetalNative.Send(commandBuffer, SelCommandBufferComputeEncoder);
        if (encoder == 0)
        {
            return Refuse("encoder", "a compute encoder could not be created for the staging copy");
        }

        Kernels().Stage(encoder, source, state.Color,
            MetalStageParameters.Exact(0, 0, width, height, width, height));
        MetalNative.SendVoid(encoder, SelEndEncoding);
        MetalNative.SendVoid(state.Scaler, MetalFxNative.SelSetColorTexture, state.Color);
        MetalNative.SendVoid(state.Scaler, MetalFxNative.SelSetOutputTexture, state.Output);
        MetalV2Native.SendVoidValue(state.Scaler, MetalFxNative.SelSetContentWidth, width);
        MetalV2Native.SendVoidValue(state.Scaler, MetalFxNative.SelSetContentHeight, height);
        MetalNative.SendVoid(state.Scaler, MetalFxNative.SelEncode, commandBuffer);
        _lastSource = source;
        _lastSequence = sequence;
        Count(MetalPresentUpscalePath.MetalFx);
        return state.Output;
    }

    /// <summary>The scale encoded last never ran (its command buffer was dropped): the next present scales again.</summary>
    public void ForgetLastScale()
    {
        _lastSource = 0;
        _lastSequence = 0;
    }

    /// <summary>The <c>upscale=[...]</c> field of the presenter's statistics line (counts since the last report).</summary>
    public string Report()
    {
        var metalFx = Interlocked.Exchange(ref _paths[(int)MetalPresentUpscalePath.MetalFx], 0);
        var reused = Interlocked.Exchange(ref _paths[(int)MetalPresentUpscalePath.Reused], 0);
        var bilinear = Interlocked.Exchange(ref _paths[(int)MetalPresentUpscalePath.Bilinear], 0);
        var refused = Interlocked.Exchange(ref _paths[(int)MetalPresentUpscalePath.Refused], 0);
        var size = _state is { } state ? $" {state.Key.InputWidth}x{state.Key.InputHeight}->{state.Key.OutputWidth}x{state.Key.OutputHeight}" : "";
        return $"upscale=[metalfx={metalFx} reused={reused} bilinear={bilinear} refused={refused} builds={Interlocked.Read(ref _builds)}{size}]";
    }

    public void Dispose()
    {
        _state?.Release();
        _state = null;
        _kernels?.Dispose();
        _kernels = null;
        _lastSource = 0;
        _lastSequence = 0;
    }

    private nint Refuse(string reasonKey, string reason)
    {
        Count(MetalPresentUpscalePath.Refused);
        if (_logged.Add(reasonKey))
        {
            Console.Error.WriteLine(
                $"[METAL-PRESENT][WARN] MetalFX output scaling refused: {reason}; the frame is stretched bilinear " +
                $"({EnvironmentVariable}=0 turns MetalFX scaling off).");
        }

        return 0;
    }

    private void Count(MetalPresentUpscalePath path) => Interlocked.Increment(ref _paths[(int)path]);

    private MetalSuperResolutionKernels Kernels() => _kernels ??= new MetalSuperResolutionKernels(_device);

    private ScalerState? Build(ScalerKey key)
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
            var scaler = MetalNative.Send(descriptor, MetalFxNative.SelNewSpatial, _device);
            if (scaler == 0)
            {
                return null;
            }

            var color = NewTexture(key.ColorFormat, key.InputWidth, key.InputHeight,
                MetalV2Native.SendValue(scaler, MetalFxNative.SelColorUsage) | UsageShaderRead | UsageShaderWrite);
            var output = color == 0 ? 0 : NewTexture(key.ColorFormat, key.OutputWidth, key.OutputHeight,
                MetalV2Native.SendValue(scaler, MetalFxNative.SelOutputUsage) | UsageShaderRead);
            var state = new ScalerState { Key = key, Scaler = scaler, Color = color, Output = output };
            if (color == 0 || output == 0)
            {
                state.Release();
                return null;
            }

            // Once per size and format would be one line per step of a live window resize; the statistics line
            // names the current size.
            if (Interlocked.Increment(ref _builds) == 1)
            {
                Console.Error.WriteLine(
                    $"[METAL-PRESENT][INFO] MetalFX spatial output scaling {key.InputWidth}x{key.InputHeight} -> " +
                    $"{key.OutputWidth}x{key.OutputHeight} format={key.ColorFormat} mode={key.ProcessingMode}.");
            }

            return state;
        }
        finally
        {
            MetalNative.SendVoid(descriptor, SelRelease);
        }
    }

    private nint NewTexture(ulong format, uint width, uint height, ulong usage)
    {
        var descriptor = MetalNative.SendTextureDescriptor(
            MetalNative.Class("MTLTextureDescriptor"), SelTextureDescriptor, (nuint)format, width, height, false);
        MetalV2Native.SendVoidValue(descriptor, SelSetUsage, (nuint)usage);
        MetalV2Native.SendVoidValue(descriptor, SelSetStorageMode, (nuint)StorageModePrivate);
        return MetalNative.Send(_device, SelNewTexture, descriptor);
    }

    internal readonly record struct ScalerKey(
        uint InputWidth, uint InputHeight, uint OutputWidth, uint OutputHeight, ulong ColorFormat, nuint ProcessingMode);

    private sealed class ScalerState
    {
        public required ScalerKey Key;
        public nint Scaler;
        public nint Color;
        public nint Output;

        // The present command buffers retain what they encoded, so these may go while one is in flight.
        public void Release()
        {
            foreach (var handle in (ReadOnlySpan<nint>)[Scaler, Color, Output])
            {
                if (handle != 0)
                {
                    MetalNative.SendVoid(handle, SelRelease);
                }
            }
        }
    }
}
