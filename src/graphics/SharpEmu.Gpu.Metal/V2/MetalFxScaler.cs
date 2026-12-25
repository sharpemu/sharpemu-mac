// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// A MetalFX scaler of either API: MTLFX for classic command buffers, MTL4FX for Metal 4 ones. Its properties are the same
/// in both; it is encoded between encoders, as it opens its own.
/// </summary>
internal sealed class MetalFxScaler
{
    // Metal 4 orders nothing by itself, so the scaler waits on this for whoever wrote its inputs. What comes after it waits
    // for the queue (Metal4Encoder.Begin).
    private readonly nint _fence;
    private readonly bool _metal4;

    private MetalFxScaler(nint handle, nint fence)
    {
        Handle = handle;
        _fence = fence;
        _metal4 = fence != 0;
    }

    /// <summary>The Objective-C object, for its properties.</summary>
    public nint Handle { get; }

    /// <summary>
    /// The scaler an MTLFX descriptor describes, null when MetalFX makes none. <paramref name="compiler"/> is an MTL4Compiler
    /// for one that Metal 4 command buffers take, or zero.
    /// </summary>
    public static MetalFxScaler? Create(nint device, nint descriptor, nint create, nint createForMetal4, nint compiler)
    {
        if (compiler == 0)
        {
            var classic = MetalNative.Send(descriptor, create, device);
            return classic == 0 ? null : new MetalFxScaler(classic, 0);
        }

        var scaler = Metal4Native.SendNewWithCompiler(descriptor, createForMetal4, device, compiler);
        if (scaler == 0)
        {
            return null;
        }

        var fence = MetalNative.Send(device, Sel.NewFence);
        if (fence == 0)
        {
            throw SharpEmu.Libs.Gpu.Scheduling.GpuFatal.Fatal("A Metal fence could not be created for a MetalFX scaler.");
        }

        MetalNative.SendVoid(scaler, Sel.SetFence, fence);
        return new MetalFxScaler(scaler, fence);
    }

    /// <summary>The encoder that wrote the scaler's inputs is about to end.</summary>
    public void InputsWritten(MetalEncoder encoder)
    {
        if (_metal4)
        {
            encoder.UpdateScalerFence(_fence);
        }
    }

    /// <summary>Encodes the scaler. <paramref name="textures"/> are the ones it was given.</summary>
    public void Encode(MetalCommandBuffer commandBuffer, ReadOnlySpan<nint> textures)
    {
        if (_metal4)
        {
            commandBuffer.EncodeMetal4Scaler(Handle, _fence, textures);
        }
        else
        {
            MetalNative.SendVoid(Handle, MetalFxNative.SelEncode, commandBuffer.ClassicHandle);
        }
    }

    public void Release()
    {
        MetalNative.SendVoid(Handle, Sel.Release);
        if (_fence != 0)
        {
            MetalNative.SendVoid(_fence, Sel.Release);
        }
    }

    private static class Sel
    {
        public static readonly nint Release = MetalNative.Selector("release");
        public static readonly nint NewFence = MetalNative.Selector("newFence");
        public static readonly nint SetFence = MetalNative.Selector("setFence:");
    }
}
