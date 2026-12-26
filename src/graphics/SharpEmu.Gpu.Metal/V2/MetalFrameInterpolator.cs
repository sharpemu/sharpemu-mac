// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using SharpEmu.Libs.Gpu.Upscaling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>Why a flip got no generated frame in front of it: one counter and one log line each.</summary>
internal enum MetalInterpolationRefusal
{
    None,
    Unsupported,       // MetalFX is off or has no frame interpolator on this device
    NoUpscale,         // no PSSR request since the last flip (menus, movies, games without PSSR)
    SeveralUpscales,   // more than one since the last flip: which one the frame shows is not known
    OtherPicture,      // the upscale went into another display buffer than the flipped one
    NoMotionOrDepth,   // the request did not take the temporal path, the only one with motion vectors and depth
    NoCamera,          // the request carries no usable perspective projection
    Aspect,            // the flipped image has another shape than the upscaled one
    FrameNotCopied,    // the flip shows the display image itself, which the guest may draw into again
    Format,            // the flipped image's format cannot be written by a shader
    FrameRate,         // the display cannot show more frames than the game makes, or the game is too slow
    NoTexture,         // no free texture for the generated frame
    FirstFrame,        // a scene cut, or the first frame after any of the above: nothing to interpolate from
}

/// <summary>The camera of a PSSR request, as MetalFX's frame interpolator takes it.</summary>
internal readonly record struct MetalInterpolationCamera(float NearPlane, float FarPlane, float FieldOfView, float AspectRatio)
{
    // An infinite far plane, in near planes: MetalFX is given a finite one.
    private const float InfiniteFar = 1e6f;

    /// <summary>
    /// From the packet's projection and planes: a perspective matrix holds the cotangent of the half angles in its first
    /// two diagonal elements, whichever way it is stored. Null when the packet has no such matrix (one whose W is the view
    /// depth; an identity or orthographic one has a constant W) or no near plane.
    /// </summary>
    public static MetalInterpolationCamera? From(SuperResolutionDispatch dispatch) =>
        From(MetalSuperResolutionTuning.Projection(dispatch), dispatch.NearZ, dispatch.FarZ);

    internal static MetalInterpolationCamera? From(in Matrix4x4 projection, float near, float far)
    {
        var horizontal = MathF.Abs(projection.M11);
        var vertical = MathF.Abs(projection.M22);
        if (!(horizontal > 0) || !(vertical > 0) || !float.IsFinite(horizontal) || !float.IsFinite(vertical))
        {
            return null;
        }

        var depthInW = MathF.Abs(MathF.Abs(projection.M34) - 1) < 1e-3f || MathF.Abs(MathF.Abs(projection.M43) - 1) < 1e-3f;
        if (!depthInW || !(MathF.Abs(projection.M44) < 1e-3f))
        {
            return null;
        }

        // A reversed depth range may arrive with its planes exchanged.
        if (far > 0 && far < near)
        {
            (near, far) = (far, near);
        }

        if (!(near > 0) || !float.IsFinite(near))
        {
            return null;
        }

        var finiteFar = far > near && float.IsFinite(far) ? MathF.Min(far, near * InfiniteFar) : near * InfiniteFar;
        return new MetalInterpolationCamera(
            near, finiteFar, 2 * MathF.Atan(1 / vertical) * (180 / MathF.PI), vertical / horizontal);
    }
}

/// <summary>
/// What a temporal upscale leaves for the frame interpolator: the scaler's own depth and motion textures (render
/// rectangle at the top left, jitter already out of the motion) and how to read them.
/// </summary>
internal readonly record struct MetalInterpolationInputs(
    nint Depth, nint Motion, uint TextureWidth, uint TextureHeight, uint RenderWidth, uint RenderHeight,
    uint OutputWidth, uint OutputHeight, Vector2 Jitter, Vector2 MotionScale, bool DepthReversed, bool Reset);

/// <summary>One flip as the interpolator takes it.</summary>
internal readonly record struct MetalInterpolationFrame(
    MetalInterpolationInputs Inputs, MetalInterpolationCamera? Camera,
    nint Frame, uint Width, uint Height, ulong Format,
    // The frame before the game drew its HUD over it, or zero: MetalFX then keeps the HUD out of the interpolation.
    nint Scene, float DeltaSeconds);

/// <summary>
/// How often the game flips, and whether a frame between two flips would be seen. Smoothed, with some distance between
/// going on and going off, so that one late frame does not switch the interpolation.
/// </summary>
internal sealed class MetalInterpolationCadence
{
    private const double Weight = 0.15;

    // Display refreshes per game frame: with fewer than this, a generated frame mostly replaces a real one.
    private const double RefreshesToStart = 1.6;
    private const double RefreshesToStop = 1.4;

    // Below ten frames per second a frame half an interval late is a longer wait than the smoothness is worth.
    private const double SlowestFrame = 0.1;

    // A longer gap is a pause (loading, a menu), not a frame rate.
    private const double Gap = 0.5;

    private double _smoothed;
    private bool _on;

    public double SmoothedSeconds => _smoothed;

    /// <summary>A flip came <paramref name="seconds"/> after the one before; true when a frame between them is worth making.</summary>
    public bool Note(double seconds, int displayRefreshRate)
    {
        if (!(seconds > 0) || seconds > Gap)
        {
            _smoothed = 0;
            return _on = false;
        }

        _smoothed = _smoothed == 0 ? seconds : _smoothed + (seconds - _smoothed) * Weight;
        var refreshes = _smoothed * (displayRefreshRate > 0 ? displayRefreshRate : 60);
        _on = _smoothed <= SlowestFrame && refreshes >= (_on ? RefreshesToStop : RefreshesToStart);
        return _on;
    }

    /// <summary>
    /// How long the presenter shows a generated frame before the real one, in ticks: half of the time since the previous
    /// flip was shown. Zero (show the real one at once) after a gap or when the interval is not known.
    /// </summary>
    public static long HoldFor(long sincePrevious, long frequency) =>
        sincePrevious <= 0 || sincePrevious > frequency * (2 * SlowestFrame) ? 0 : sincePrevious / 2;
}

/// <summary>
/// MetalFX frame interpolation (SHARPEMU_FRAME_INTERPOLATION=1): a frame halfway between the last two the game finished,
/// from the two pictures and the depth and motion vectors of the PSSR request that upscaled the newer one.
/// </summary>
/// <remarks>
/// It runs at the flip on textures of its own, as <see cref="MetalSuperResolution"/> does and for the same reasons. The
/// picture is the finished one (tone mapped, with whatever the game added after the upscale). MetalFX keeps a history, so
/// every flip is encoded, also the first after a cut, whose result is not shown.
/// </remarks>
internal sealed class MetalFrameInterpolator : IDisposable
{
    // The interpolator's conventions relative to the scaler's. The device tests (MetalFrameInterpolatorTests) pin the
    // motion's; the jitter's is Apple's header, which describes the property in the same words for both.
    internal const float JitterSign = 1f;
    internal const float MotionSign = 1f;

    private readonly nint _device;
    private readonly HashSet<string> _logged = new(StringComparer.Ordinal);
    private MetalSuperResolutionKernels? _kernels;
    private State? _state;
    private nint _compiler;
    private long _builds;

    public MetalFrameInterpolator(nint device) => _device = device;

    /// <summary>Whether this device has a frame interpolator (macOS 26 or later).</summary>
    public static bool Supported(nint device) =>
        MetalFxNative.EnsureLoaded() && MetalNative.Class(Descriptor) != 0 &&
        MetalNative.SendBool(MetalNative.Class(Descriptor), MetalFxNative.SelSupportsDevice, device);

    public long Builds => Interlocked.Read(ref _builds);

    public bool HoldsResources => _state is not null;

    // The interpolator in use (tests read its properties back).
    internal nint Interpolator => _state?.Interpolator.Handle ?? 0;

    private const string Descriptor = "MTLFXFrameInterpolatorDescriptor";

    private readonly record struct Key(uint InputWidth, uint InputHeight, uint Width, uint Height, ulong Format, bool Hud);

    private sealed class State
    {
        public required Key Key;
        public required MetalFxScaler Interpolator;
        public nint Depth;
        public nint Motion;

        // The current and the previous picture, by turns.
        public readonly nint[] Color = new nint[2];
        public nint Hud;
        public nint Output;
        public int Current;
        public bool HasPrevious;

        public void Release()
        {
            Interpolator.Release();
            foreach (var handle in (ReadOnlySpan<nint>)[Depth, Motion, Color[0], Color[1], Hud, Output])
            {
                if (handle != 0)
                {
                    MetalNative.SendVoid(handle, Sel.Release);
                }
            }
        }
    }

    /// <summary>A flip that is not interpolated: the next one that is has no picture before it.</summary>
    public void Skip()
    {
        if (_state is { } state)
        {
            state.HasPrevious = false;
        }
    }

    /// <summary>
    /// Encodes the frame between the previous flip and this one into <paramref name="destination"/>, between the caller's
    /// encoders (none may be open). False when there is nothing to show: a cut or a first frame, or no interpolator.
    /// </summary>
    public bool Encode(
        MetalCommandBuffer commandBuffer, in MetalInterpolationFrame frame, nint destination, out MetalInterpolationRefusal refusal,
        Action<MetalEncoder>? encoderStarted = null, Action<MetalEncoder>? encoderEnding = null)
    {
        var inputs = frame.Inputs;
        var key = new Key(inputs.TextureWidth, inputs.TextureHeight, frame.Width, frame.Height,
            MetalSuperResolution.StagingColorFormat(frame.Format), frame.Scene != 0);
        if (_state is not { } state || state.Key != key)
        {
            _state?.Release();
            _state = state = Build(key, commandBuffer.IsMetal4);
            if (state is null)
            {
                refusal = MetalInterpolationRefusal.Unsupported;
                return false;
            }
        }

        var current = state.Color[state.Current];
        var previous = state.Color[1 - state.Current];
        var kernels = _kernels ??= new MetalSuperResolutionKernels(_device);
        var encoder = MetalSuperResolution.OpenCompute(commandBuffer, encoderStarted);
        var picture = MetalStageParameters.Exact(0, 0, frame.Width, frame.Height, frame.Width, frame.Height);
        kernels.Stage(encoder, frame.Scene != 0 ? frame.Scene : frame.Frame, current, picture);
        if (state.Hud != 0)
        {
            kernels.Stage(encoder, frame.Frame, state.Hud, picture);
        }

        // The render rectangle fills the whole input, whose size stays the same when the game changes its render size.
        var stretch = new Vector2(inputs.RenderWidth, inputs.RenderHeight) / new Vector2(inputs.TextureWidth, inputs.TextureHeight);
        var fill = new MetalStageParameters(Vector2.Zero, stretch, Vector2.Zero,
            Vector2.One / new Vector2(inputs.TextureWidth, inputs.TextureHeight), inputs.TextureWidth, inputs.TextureHeight, 0);
        kernels.Stage(encoder, inputs.Depth, state.Depth, fill);
        kernels.Stage(encoder, inputs.Motion, state.Motion, fill);
        state.Interpolator.InputsWritten(encoder);
        MetalSuperResolution.CloseCompute(encoder, encoderEnding);

        var reset = inputs.Reset || !state.HasPrevious;
        var motionScale = MotionSign * inputs.MotionScale / stretch;
        var jitter = JitterSign * inputs.Jitter / stretch;
        var interpolator = state.Interpolator.Handle;
        MetalNative.SendVoid(interpolator, MetalFxNative.SelSetColorTexture, current);
        MetalNative.SendVoid(interpolator, Sel.SetPreviousColorTexture, previous);
        MetalNative.SendVoid(interpolator, MetalFxNative.SelSetDepthTexture, state.Depth);
        MetalNative.SendVoid(interpolator, MetalFxNative.SelSetMotionTexture, state.Motion);
        MetalNative.SendVoid(interpolator, MetalFxNative.SelSetOutputTexture, state.Output);
        if (state.Hud != 0)
        {
            MetalNative.SendVoid(interpolator, Sel.SetUiTexture, state.Hud);
            MetalNative.SendVoidBool(interpolator, Sel.SetUiTextureComposited, true);
        }

        MetalFxNative.SendVoidFloat(interpolator, MetalFxNative.SelSetMotionScaleX, motionScale.X);
        MetalFxNative.SendVoidFloat(interpolator, MetalFxNative.SelSetMotionScaleY, motionScale.Y);
        MetalFxNative.SendVoidFloat(interpolator, MetalFxNative.SelSetJitterX, jitter.X);
        MetalFxNative.SendVoidFloat(interpolator, MetalFxNative.SelSetJitterY, jitter.Y);
        MetalFxNative.SendVoidFloat(interpolator, Sel.SetDeltaTime, frame.DeltaSeconds);
        if (frame.Camera is { } camera)
        {
            MetalFxNative.SendVoidFloat(interpolator, Sel.SetNearPlane, camera.NearPlane);
            MetalFxNative.SendVoidFloat(interpolator, Sel.SetFarPlane, camera.FarPlane);
            MetalFxNative.SendVoidFloat(interpolator, Sel.SetFieldOfView, camera.FieldOfView);
            MetalFxNative.SendVoidFloat(interpolator, Sel.SetAspectRatio, camera.AspectRatio);
        }

        MetalNative.SendVoidBool(interpolator, MetalFxNative.SelSetDepthReversed, inputs.DepthReversed);
        MetalNative.SendVoidBool(interpolator, Sel.SetShouldResetHistory, reset);
        state.Interpolator.Encode(commandBuffer, [current, previous, state.Depth, state.Motion, state.Hud, state.Output]);
        state.Current = 1 - state.Current;
        state.HasPrevious = true;
        if (reset)
        {
            refusal = MetalInterpolationRefusal.FirstFrame;
            return false;
        }

        encoder = MetalSuperResolution.OpenCompute(commandBuffer, encoderStarted);
        kernels.Stage(encoder, state.Output, destination, picture);
        MetalSuperResolution.CloseCompute(encoder, encoderEnding);
        refusal = MetalInterpolationRefusal.None;
        return true;
    }

    private State? Build(Key key, bool metal4)
    {
        var descriptor = MetalFxNative.NewDescriptor(Descriptor);
        try
        {
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetColorFormat, (nuint)key.Format);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetOutputFormat, (nuint)key.Format);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetDepthFormat, (nuint)MtlFormat.R32Float);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetMotionFormat, (nuint)MtlFormat.Rg16Float);
            if (key.Hud)
            {
                MetalV2Native.SendVoidValue(descriptor, Sel.SetUiTextureFormat, (nuint)key.Format);
            }

            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetInputWidth, key.InputWidth);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetInputHeight, key.InputHeight);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetOutputWidth, key.Width);
            MetalV2Native.SendVoidValue(descriptor, MetalFxNative.SelSetOutputHeight, key.Height);
            var made = MetalFxScaler.Create(
                _device, descriptor, Sel.NewInterpolator, Sel.NewMetal4Interpolator, Compiler(metal4));
            if (made is null)
            {
                LogOnce($"nil-{key}", $"[PSSR][WARN] MetalFX did not create a frame interpolator for {key}.");
                return null;
            }

            Interlocked.Increment(ref _builds);
            var state = new State { Key = key, Interpolator = made };
            var color = Usage(made, MetalFxNative.SelColorUsage);
            state.Color[0] = NewTexture(key.Format, key.Width, key.Height, color);
            state.Color[1] = NewTexture(key.Format, key.Width, key.Height, color);
            state.Hud = key.Hud ? NewTexture(key.Format, key.Width, key.Height, Usage(made, Sel.UiUsage)) : 0;
            state.Output = NewTexture(key.Format, key.Width, key.Height, Usage(made, MetalFxNative.SelOutputUsage));
            state.Depth = NewTexture(MtlFormat.R32Float, key.InputWidth, key.InputHeight, Usage(made, MetalFxNative.SelDepthUsage));
            state.Motion = NewTexture(MtlFormat.Rg16Float, key.InputWidth, key.InputHeight, Usage(made, MetalFxNative.SelMotionUsage));
            LogOnce("on", FormattableString.Invariant(
                $"[PSSR][INFO] Frame interpolation with MetalFX: depth and motion {key.InputWidth}x{key.InputHeight}, frame {key.Width}x{key.Height}, HUD {(key.Hud ? "kept out" : "part of the frame")}."));
            return state;
        }
        finally
        {
            MetalNative.SendVoid(descriptor, Sel.Release);
        }
    }

    private static ulong Usage(MetalFxScaler interpolator, nint selector) => MetalSuperResolution.Usage(interpolator.Handle, selector);

    private nint NewTexture(ulong format, uint width, uint height, ulong usage) =>
        MetalSuperResolution.NewTexture(_device, format, width, height, usage);

    // An MTL4Compiler for Metal 4 command buffers; zero for a classic one, or where MetalFX has no interpolator for
    // Metal 4 (it then runs on a classic part of the command buffer).
    private nint Compiler(bool metal4)
    {
        if (!metal4)
        {
            return 0;
        }

        if (!MetalNative.SendBool(MetalNative.Class(Descriptor), Sel.SupportsMetal4, _device))
        {
            LogOnce("metal4fx", "[PSSR][INFO] MetalFX has no Metal 4 frame interpolator on this device; its classic one is used.");
            return 0;
        }

        return _compiler != 0 ? _compiler : _compiler = Metal4Native.NewCompiler(_device);
    }

    private void LogOnce(string key, string message)
    {
        if (_logged.Add(key))
        {
            Console.Error.WriteLine(message);
        }
    }

    // Command buffers retain what they encoded, so this may go while work using it is in flight.
    public void ReleaseResources()
    {
        _state?.Release();
        _state = null;
    }

    public void Dispose()
    {
        ReleaseResources();
        _kernels?.Dispose();
        _kernels = null;
        if (_compiler != 0)
        {
            MetalNative.SendVoid(_compiler, Sel.Release);
            _compiler = 0;
        }
    }

    private static class Sel
    {
        public static readonly nint Release = MetalNative.Selector("release");
        public static readonly nint SupportsMetal4 = MetalNative.Selector("supportsMetal4FX:");
        public static readonly nint NewInterpolator = MetalNative.Selector("newFrameInterpolatorWithDevice:");
        public static readonly nint NewMetal4Interpolator = MetalNative.Selector("newFrameInterpolatorWithDevice:compiler:");
        public static readonly nint SetUiTextureFormat = MetalNative.Selector("setUITextureFormat:");
        public static readonly nint SetPreviousColorTexture = MetalNative.Selector("setPrevColorTexture:");
        public static readonly nint SetUiTexture = MetalNative.Selector("setUITexture:");
        public static readonly nint SetUiTextureComposited = MetalNative.Selector("setIsUITextureComposited:");
        public static readonly nint UiUsage = MetalNative.Selector("uiTextureUsage");
        public static readonly nint SetDeltaTime = MetalNative.Selector("setDeltaTime:");
        public static readonly nint SetNearPlane = MetalNative.Selector("setNearPlane:");
        public static readonly nint SetFarPlane = MetalNative.Selector("setFarPlane:");
        public static readonly nint SetFieldOfView = MetalNative.Selector("setFieldOfView:");
        public static readonly nint SetAspectRatio = MetalNative.Selector("setAspectRatio:");
        public static readonly nint SetShouldResetHistory = MetalNative.Selector("setShouldResetHistory:");
    }
}
