// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Apple's MetalFX scalers through objc_msgSend, as the rest of the Metal path is bound
/// (<see cref="MetalNative"/>). MetalFX is a system framework of its own that nothing else
/// loads, so its classes are invisible to objc_getClass until <see cref="EnsureLoaded"/>
/// has loaded it by path.
/// </summary>
/// <remarks>
/// A scaler's encodeToCommandBuffer: opens and ends encoders of its own, so it is called
/// between this host's encoders, never inside one (<see cref="MetalFxScaler"/>).
/// </remarks>
internal static partial class MetalFxNative
{
    private const string ObjCLibrary = "/usr/lib/libobjc.A.dylib";
    private const string Framework = "/System/Library/Frameworks/MetalFX.framework/MetalFX";

    private static readonly object LoadGate = new();
    private static int _loadState;

    /// <summary>Loads MetalFX once; false (and one log line) when the framework is missing.</summary>
    public static bool EnsureLoaded()
    {
        if (Volatile.Read(ref _loadState) != 0)
        {
            return _loadState > 0;
        }

        lock (LoadGate)
        {
            if (_loadState == 0)
            {
                var loaded = NativeLibrary.TryLoad(Framework, out _) &&
                    MetalNative.Class("MTLFXTemporalScalerDescriptor") != 0 &&
                    MetalNative.Class("MTLFXSpatialScalerDescriptor") != 0;
                if (!loaded)
                {
                    Console.Error.WriteLine($"[PSSR][WARN] MetalFX could not be loaded from {Framework}; PSSR uses the basic upscaler.");
                }

                Volatile.Write(ref _loadState, loaded ? 1 : -1);
            }
        }

        return _loadState > 0;
    }

    /// <summary>MTLFXSpatialScalerColorProcessingMode.</summary>
    public const nuint SpatialPerceptual = 0;
    public const nuint SpatialLinear = 1;
    public const nuint SpatialHdr = 2;

    public static readonly nint SelAlloc = MetalNative.Selector("alloc");
    public static readonly nint SelInit = MetalNative.Selector("init");
    public static readonly nint SelRelease = MetalNative.Selector("release");
    public static readonly nint SelSupportsDevice = MetalNative.Selector("supportsDevice:");
    public static readonly nint SelMinScale = MetalNative.Selector("supportedInputContentMinScaleForDevice:");
    public static readonly nint SelMaxScale = MetalNative.Selector("supportedInputContentMaxScaleForDevice:");
    public static readonly nint SelNewTemporal = MetalNative.Selector("newTemporalScalerWithDevice:");
    public static readonly nint SelNewSpatial = MetalNative.Selector("newSpatialScalerWithDevice:");
    public static readonly nint SelNewMetal4Temporal = MetalNative.Selector("newTemporalScalerWithDevice:compiler:");
    public static readonly nint SelNewMetal4Spatial = MetalNative.Selector("newSpatialScalerWithDevice:compiler:");
    public static readonly nint SelEncode = MetalNative.Selector("encodeToCommandBuffer:");

    // Descriptor properties.
    public static readonly nint SelSetColorFormat = MetalNative.Selector("setColorTextureFormat:");
    public static readonly nint SelSetDepthFormat = MetalNative.Selector("setDepthTextureFormat:");
    public static readonly nint SelSetMotionFormat = MetalNative.Selector("setMotionTextureFormat:");
    public static readonly nint SelSetOutputFormat = MetalNative.Selector("setOutputTextureFormat:");
    public static readonly nint SelSetReactiveFormat = MetalNative.Selector("setReactiveMaskTextureFormat:");
    public static readonly nint SelSetReactiveEnabled = MetalNative.Selector("setReactiveMaskTextureEnabled:");
    public static readonly nint SelSetInputWidth = MetalNative.Selector("setInputWidth:");
    public static readonly nint SelSetInputHeight = MetalNative.Selector("setInputHeight:");
    public static readonly nint SelSetOutputWidth = MetalNative.Selector("setOutputWidth:");
    public static readonly nint SelSetOutputHeight = MetalNative.Selector("setOutputHeight:");
    public static readonly nint SelSetAutoExposure = MetalNative.Selector("setAutoExposureEnabled:");
    public static readonly nint SelSetContentPropertiesEnabled = MetalNative.Selector("setInputContentPropertiesEnabled:");
    public static readonly nint SelSetContentMinScale = MetalNative.Selector("setInputContentMinScale:");
    public static readonly nint SelSetContentMaxScale = MetalNative.Selector("setInputContentMaxScale:");
    public static readonly nint SelSetColorProcessingMode = MetalNative.Selector("setColorProcessingMode:");

    // Scaler properties.
    public static readonly nint SelSetColorTexture = MetalNative.Selector("setColorTexture:");
    public static readonly nint SelSetDepthTexture = MetalNative.Selector("setDepthTexture:");
    public static readonly nint SelSetMotionTexture = MetalNative.Selector("setMotionTexture:");
    public static readonly nint SelSetOutputTexture = MetalNative.Selector("setOutputTexture:");
    public static readonly nint SelSetExposureTexture = MetalNative.Selector("setExposureTexture:");
    public static readonly nint SelSetReactiveTexture = MetalNative.Selector("setReactiveMaskTexture:");
    public static readonly nint SelSetContentWidth = MetalNative.Selector("setInputContentWidth:");
    public static readonly nint SelSetContentHeight = MetalNative.Selector("setInputContentHeight:");
    public static readonly nint SelSetJitterX = MetalNative.Selector("setJitterOffsetX:");
    public static readonly nint SelSetJitterY = MetalNative.Selector("setJitterOffsetY:");
    public static readonly nint SelSetMotionScaleX = MetalNative.Selector("setMotionVectorScaleX:");
    public static readonly nint SelSetMotionScaleY = MetalNative.Selector("setMotionVectorScaleY:");
    public static readonly nint SelSetPreExposure = MetalNative.Selector("setPreExposure:");
    public static readonly nint SelSetReset = MetalNative.Selector("setReset:");
    public static readonly nint SelSetDepthReversed = MetalNative.Selector("setDepthReversed:");
    public static readonly nint SelColorUsage = MetalNative.Selector("colorTextureUsage");
    public static readonly nint SelDepthUsage = MetalNative.Selector("depthTextureUsage");
    public static readonly nint SelMotionUsage = MetalNative.Selector("motionTextureUsage");
    public static readonly nint SelOutputUsage = MetalNative.Selector("outputTextureUsage");
    public static readonly nint SelReactiveUsage = MetalNative.Selector("reactiveTextureUsage");

    public static nint NewDescriptor(string className) =>
        MetalNative.Send(MetalNative.Send(MetalNative.Class(className), SelAlloc), SelInit);

    public static bool TemporalSupported(nint device) =>
        EnsureLoaded() && MetalNative.SendBool(MetalNative.Class("MTLFXTemporalScalerDescriptor"), SelSupportsDevice, device);

    public static bool SpatialSupported(nint device) =>
        EnsureLoaded() && MetalNative.SendBool(MetalNative.Class("MTLFXSpatialScalerDescriptor"), SelSupportsDevice, device);

    /// <summary>Whether the device has the scalers that Metal 4 command buffers take.</summary>
    public static bool Metal4Supported(nint device)
    {
        var supports = MetalNative.Selector("supportsMetal4FX:");
        return EnsureLoaded() &&
            MetalNative.SendBool(MetalNative.Class("MTLFXTemporalScalerDescriptor"), supports, device) &&
            MetalNative.SendBool(MetalNative.Class("MTLFXSpatialScalerDescriptor"), supports, device);
    }

    /// <summary>The range of output/input ratios the temporal scaler takes on this device.</summary>
    public static (float Min, float Max) TemporalScaleRange(nint device)
    {
        var descriptor = MetalNative.Class("MTLFXTemporalScalerDescriptor");
        return (SendFloat(descriptor, SelMinScale, device), SendFloat(descriptor, SelMaxScale, device));
    }

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial float SendFloat(nint receiver, nint selector, nint argument);

    [LibraryImport(ObjCLibrary, EntryPoint = "objc_msgSend")]
    public static partial void SendVoidFloat(nint receiver, nint selector, float value);
}
