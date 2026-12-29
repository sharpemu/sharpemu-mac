// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>What the Metal 4 API (MTL4*, macOS 26) takes that the classic one does not: GPU addresses and barriers.</summary>
internal static unsafe partial class Metal4Native
{
    // MTLStages. The render stages have the values MTLRenderStages gives them.
    public const nuint StageDispatch = 1 << 27;
    public const nuint StageBlit = 1 << 28;
    public static readonly nuint StageAll = (nuint)nint.MaxValue;

    /// <summary>MTL4VisibilityOptionDevice: what ran before the barrier has left the caches for the GPU's memory.</summary>
    public const nuint VisibilityDevice = 1;

    // MTLGPUFamilyMetal4.
    private const nint FamilyMetal4 = 5002;

    /// <summary>Whether the device and this macOS have the Metal 4 API.</summary>
    public static bool IsSupportedBy(nint device) =>
        device != 0 &&
        MetalNative.Class("MTL4ArgumentTableDescriptor") != 0 &&
        MetalNative.SendBool(device, MetalNative.Selector("supportsFamily:"), FamilyMetal4);

    /// <summary>
    /// Whether the device has textures whose tiles a Metal 4 queue maps. The sparse textures of the classic API are none
    /// for it: Metal does not keep them resident there, and one left alone for a while reads as zero.
    /// </summary>
    public static bool SupportsPlacementSparse(nint device) =>
        MetalNative.SendBool(device, MetalNative.Selector("respondsToSelector:"), MetalNative.Selector("supportsPlacementSparse")) &&
        MetalNative.SendBool(device, MetalNative.Selector("supportsPlacementSparse"));

    /// <summary>An MTL4Compiler of the device, owned by the caller.</summary>
    public static nint NewCompiler(nint device)
    {
        var descriptor = MetalNative.Send(MetalNative.Class("MTL4CompilerDescriptor"), MetalNative.Selector("new"));
        nint error = 0;
        var compiler = MetalNative.Send(device, MetalNative.Selector("newCompilerWithDescriptor:error:"), descriptor, ref error);
        MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
        return compiler != 0
            ? compiler
            : throw GpuFatal.Fatal($"A Metal 4 compiler could not be made: {(error == 0 ? "no error" : MetalNative.DescribeError(error))}");
    }

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendSetValue(nint receiver, nint selector, ulong value, nuint index);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendSetTable(nint receiver, nint selector, nint table, nuint stages);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendBarrier(nint receiver, nint selector, nuint after, nuint before, nuint visibility);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendCommit(nint receiver, nint selector, nint* commandBuffers, nuint count, nint options);

    // -[MTL4CommandQueue updateTextureMappings:heap:operations:count:]
    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendUpdateTextureMappings(
        nint receiver, nint selector, nint texture, nint heap, MetalSparseMapping* operations, nuint count);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendDrawIndirect(nint receiver, nint selector, nuint primitive, ulong arguments);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendDrawIndexed(
        nint receiver, nint selector, nuint primitive, nuint count, nuint indexType, ulong indices, nuint indicesLength,
        nuint instances, nint baseVertex, nuint baseInstance);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendDrawIndexedIndirect(
        nint receiver, nint selector, nuint primitive, nuint indexType, ulong indices, nuint indicesLength, ulong arguments);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendDrawMeshIndirect(
        nint receiver, nint selector, ulong arguments, MtlSize objectThreads, MtlSize meshThreads);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendDispatchIndirect(nint receiver, nint selector, ulong arguments, MtlSize threads);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial nint SendNewWithCompiler(nint receiver, nint selector, nint device, nint compiler);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendFence(nint receiver, nint selector, nint fence, nuint stages);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendWriteTimestamp(nint receiver, nint selector, nint heap, nuint index);

    // MTL4TimestampGranularityRelaxed = 0, precise = 1.
    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendWriteTimestamp(nint receiver, nint selector, nint granularity, nint heap, nuint index);

    [LibraryImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")]
    public static partial void SendWriteTimestamp(
        nint receiver, nint selector, nint granularity, nuint afterStage, nint heap, nuint index);
}
