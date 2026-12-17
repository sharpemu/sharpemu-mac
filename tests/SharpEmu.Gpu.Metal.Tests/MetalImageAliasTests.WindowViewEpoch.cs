// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

public sealed unsafe partial class MetalImageAliasTests
{
    // A store the GPU makes into a window view's bytes in place (a written storage binding a window covers) is ordered
    // before later work by the GPU: only the view's own binding version moves, and the global binding epoch - every
    // bindless table, heap pass, replayed draw and draw-scope memo of every other image is keyed on it - stays, so those
    // memos keep hitting. A held write (a store the CPU lands at completion, a copy held to the commit) still moves it.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnInPlaceGpuStoreIntoAWindowViewMovesOnlyThatViewsBindingVersion(bool held)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value, linearViews: true);
        var identifier = rig.Acquire(ImageAddress, LargeSide, ImageRole.Texture);
        var image = rig.Cache.GetImage(identifier);
        Assert.True(image.IsWindowLinearView);
        var (epoch, version) = (rig.Cache.Epochs.Binding, image.BindingVersion);

        rig.Cache.InvalidateMemoryFromGpu(ImageAddress + 0x100, 0x40, held);

        output.WriteLine($"held={held} epoch {epoch}->{rig.Cache.Epochs.Binding} version {version}->{image.BindingVersion}");
        Assert.True(image.BindingVersion > version, "the view's own stamps still hold after a store into its bytes");
        if (held)
        {
            Assert.True(rig.Cache.Epochs.Binding > epoch, "a held store into a window view left the global memos holding");
        }
        else
        {
            Assert.Equal(epoch, rig.Cache.Epochs.Binding);
        }
    }
}
