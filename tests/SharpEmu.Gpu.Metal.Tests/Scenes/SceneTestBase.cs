// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>The device gate every scene runs behind.</summary>
public abstract class SceneTestBase(ITestOutputHelper output)
{
    protected ITestOutputHelper Output { get; } = output;

    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    internal SceneRig? CreateRig() => CreateRig(ownMemory: false);

    /// <summary>
    /// A rig; with <paramref name="ownMemory"/> its guest memory is a block of its own that the scene can unmap and map
    /// sub-ranges of (<see cref="SceneRig.UnmapRange"/>), without touching the scenes running beside it.
    /// </summary>
    internal SceneRig? CreateRig(bool ownMemory)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            Output.WriteLine("Scenes run on the device only behind the exclusive device gate (SHARPEMU_TEST_REQUIRE_DEVICE=1).");
            return null;
        }

        Assert.True(OperatingSystem.IsMacOS());
        Assert.NotEqual(0, Device.Value);
        return new SceneRig(Device.Value, null, ownMemory);
    }
}
