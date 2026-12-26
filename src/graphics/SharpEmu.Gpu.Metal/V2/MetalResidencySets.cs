// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>Makes MTLResidencySets.</summary>
internal static class MetalResidencySets
{
    private static readonly nint SelNewSet = MetalNative.Selector("newResidencySetWithDescriptor:error:");

    /// <summary>macOS before 15 has none.</summary>
    public static bool AreSupportedBy(nint device) =>
        device != 0 && MetalNative.SendBool(device, MetalNative.Selector("respondsToSelector:"), SelNewSet);

    /// <summary>An empty set, owned by the caller.</summary>
    public static nint Create(nint device, string purpose)
    {
        var pool = MetalNative.objc_autoreleasePoolPush();
        try
        {
            var descriptor = MetalNative.Send(MetalNative.Class("MTLResidencySetDescriptor"), MetalNative.Selector("new"));
            nint error = 0;
            var set = MetalNative.Send(device, SelNewSet, descriptor, ref error);
            MetalNative.SendVoid(descriptor, MetalNative.Selector("release"));
            return set != 0
                ? set
                : throw GpuFatal.Fatal($"A residency set could not be made ({purpose}): {MetalNative.DescribeError(error)}.");
        }
        finally
        {
            MetalNative.objc_autoreleasePoolPop(pool);
        }
    }
}
