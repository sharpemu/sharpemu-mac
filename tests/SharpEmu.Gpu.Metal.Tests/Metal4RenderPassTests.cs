// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>What the Metal 4 pass descriptor made from a classic one keeps (<see cref="Metal4RenderPass"/>).</summary>
public sealed unsafe class Metal4RenderPassTests
{
    [Theory]
    [InlineData(new float[0])]
    [InlineData(new[] { 0.5f, 0.5f, 0.25f, 0.25f })]
    public void TheSamplePositionsAreThoseOfTheClassicDescriptor(float[] positions)
    {
        if (!OperatingSystem.IsMacOSVersionAtLeast(26))
        {
            return;
        }

        var alloc = MetalNative.Selector("new");
        var classic = MetalNative.Send(MetalNative.Class("MTLRenderPassDescriptor"), alloc);
        nint modern = 0;
        try
        {
            if (positions.Length != 0)
            {
                fixed (float* first = positions)
                {
                    MetalV2Native.SendVoidArray(classic, MetalNative.Selector("setSamplePositions:count:"), (nint)first, (nuint)positions.Length / 2);
                }
            }

            modern = Metal4RenderPass.From(classic);
            var get = MetalNative.Selector("getSamplePositions:count:");
            var count = (int)MetalV2Native.SendRange(modern, get, 0, 0);
            var read = stackalloc float[16];
            if (count != 0)
            {
                MetalV2Native.SendRange(modern, get, (nuint)read, (nuint)count);
            }

            Assert.Equal(positions.Length / 2, count);
            Assert.Equal(positions, new ReadOnlySpan<float>(read, 2 * count).ToArray());
        }
        finally
        {
            MetalNative.SendVoid(classic, MetalNative.Selector("release"));
            if (modern != 0)
            {
                MetalNative.SendVoid(modern, MetalNative.Selector("release"));
            }
        }
    }
}
