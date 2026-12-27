// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// One piece of memory holds a light's shadow map in the shape its resolution of this frame wants: one 1024x1024 map,
// three 512x512 ones, six 256x256 ones, each drawn as D16 and stored or sampled as R16. All of them sit in one table of
// textures, so every draw binds every shape, and nothing is written between those draws. An image that gave a run up to
// a newer writer and reloaded it from guest memory does not own that run again (MetalCachedImage.OwesNothingOver):
// taking it for the owner made the shapes hand the run to each other at every bind, up to a thousand times a frame.
public sealed unsafe partial class MetalDccMaterializationTests
{
    private static readonly (uint Side, uint Layers)[] ShadowShapes = [(1024, 1), (512, 3), (256, 6)];

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ShapesOverOneShadowMapSettleOnceWhenNothingIsWrittenBetweenTheirBinds(bool storedLast)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Cache.ReloadedRunsEnabled = true;
        var size = Depth16AliasRequest(ImageRole.DepthTarget, 1024, 1024, 1).Description.Data.Size;
        Assert.True(rig.Backing.TryWriteBacking(DepthAddress, MetalTileOracle.Pattern((int)size, 31)));

        // The table's textures exist before anything is drawn, as they do from one frame to the next.
        BindShadowTable(rig);
        // The large map is drawn and filtered by a shader, then the three smaller maps are drawn over most of it.
        WriteShadow(rig, ImageRole.DepthTarget, 1024, 1, 41);
        var large = WriteShadow(rig, ImageRole.StorageImage, 1024, 1, 42);
        var newest = WriteShadow(rig, ImageRole.DepthTarget, 512, 3, 43);
        if (storedLast)
        {
            newest = WriteShadow(rig, ImageRole.StorageImage, 512, 3, 44);
        }

        BindShadowTable(rig);
        BindShadowTable(rig);
        var before = Moves(rig);
        var uploads = before.Uploads;
        for (var draw = 0; draw < 4; draw++)
        {
            BindShadowTable(rig);
        }

        var moved = Moves(rig);
        moved.Uploads -= uploads;
        output.WriteLine($"settling: {before}; four more draws: {moved}");
        Assert.Equal((0L, 0L, 0L), moved);
        // Both formats of the shape written last hold what was written, and both of the large map what the three smaller
        // ones do not reach: its rows from 768 on, past the first six of its eight rows of 256x128 blocks.
        const int UntouchedFrom = 768 * 1024 * sizeof(ushort);
        foreach (var role in new[] { ImageRole.Texture, ImageRole.DepthTarget })
        {
            Assert.Equal(newest, ReadShadow(rig, role, 512, 3));
            Assert.Equal(large[UntouchedFrom..], ReadShadow(rig, role, 1024, 1)[UntouchedFrom..]);
        }
    }

    private static byte[] ReadShadow(Rig rig, ImageRole role, uint side, uint layers)
    {
        var request = Depth16AliasRequest(role, side, side, layers);
        return ReadPlane(rig.Harness, request.Description, rig.Cache.GetImage(rig.Cache.FindImage(ref request)).Texture);
    }

    // Uploads, copies between images on the device and runs handed over since the last call.
    private static (long Uploads, long Copies, long HandedOver) Moves(Rig rig)
    {
        var (_, uploads, _, _) = rig.Cache.Counters;
        return (uploads, rig.Cache.TakeDeviceAliasPublishes(), rig.Cache.TakeAliasNewerKept());
    }

    private static void BindShadowTable(Rig rig)
    {
        foreach (var (side, layers) in ShadowShapes)
        {
            foreach (var depth in new[] { false, true })
            {
                var request = SampledShadow(side, layers, depth);
                rig.Cache.AcquireTextureView(rig.Cache.FindImage(ref request), in request);
            }
        }
    }

    private static ImageRequest SampledShadow(uint side, uint layers, bool depth)
    {
        var request = Depth16AliasRequest(ImageRole.Texture, side, side, layers);
        if (!depth)
        {
            return request;
        }

        var target = Depth16AliasRequest(ImageRole.DepthTarget, side, side, layers);
        return new ImageRequest(
            target.Description,
            target.View with { Usage = SharpEmu.Libs.Gpu.Abstractions.GpuImageUsage.SampledBit },
            ImageRole.Texture);
    }

    private static byte[] WriteShadow(Rig rig, ImageRole role, uint side, uint layers, byte seed)
    {
        var request = Depth16AliasRequest(role, side, side, layers);
        var identifier = rig.Cache.FindImage(ref request);
        if (role == ImageRole.DepthTarget)
        {
            rig.Cache.AcquireDepthTargetView(identifier, in request);
        }
        else
        {
            rig.Cache.AcquireTextureView(identifier, in request);
        }

        var texels = MetalTileOracle.Pattern((int)(side * side * sizeof(ushort) * layers), seed);
        FillPlane(rig.Harness, request.Description, rig.Cache.GetImage(identifier).Texture, texels);
        return texels;
    }
}
