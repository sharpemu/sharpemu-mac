// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// A depth target whose memory is the stencil plane of another depth target (upstream GuestImageCacheTests
// ADepthTargetOverTheStencilPlaneOfAnother_StaysUsable): both stay, and each reads what the other left in the bytes they
// share.
public sealed unsafe partial class MetalDccMaterializationTests
{
    // Every byte is one of two values that make a dword of any four of them an ordinary float.
    private static byte[] DepthBytes(ulong size, byte value, uint seed)
    {
        var bytes = MetalTileOracle.Pattern((int)size, seed);
        for (var index = 0; index < bytes.Length; index++)
        {
            bytes[index] = (byte)(value + (bytes[index] & 1));
        }

        return bytes;
    }

    private static void StorePlanes(Rig rig, MetalCachedImage image, byte[] depth, byte[]? stencil)
    {
        var description = image.Description;
        Assert.True(rig.Harness.Transfer.EncodeGuestToTexture(
            rig.Harness, description, new SubresourceRange(0, 1, 0, 1),
            new MetalGuestRange(rig.Harness.Buffer(depth), 0, description.Data.Size, 0),
            stencil is null ? default : new MetalGuestRange(rig.Harness.Buffer(stencil), 0, description.Stencil.Size, 0),
            image.Texture, 0, description.Data.Size));
        NextBuffer(rig);
    }

    // The planes the texture holds, laid out as guest bytes; a byte no texel has is zero.
    private static (byte[] Depth, byte[] Stencil) LoadPlanes(Rig rig, MetalCachedImage image)
    {
        var description = image.Description;
        var depth = rig.Harness.Buffer(description.Data.Size);
        var stencil = description.HasStencil ? rig.Harness.Buffer(description.Stencil.Size) : 0;
        Assert.True(rig.Harness.Transfer.EncodeTextureToGuest(
            rig.Harness, description, new SubresourceRange(0, 1, 0, 1), image.Texture,
            new MetalGuestRange(depth, 0, description.Data.Size, 0),
            stencil == 0 ? default : new MetalGuestRange(stencil, 0, description.Stencil.Size, 0), 0, description.Data.Size));
        NextBuffer(rig);
        return (rig.Harness.Read(depth, 0, description.Data.Size),
            stencil == 0 ? [] : rig.Harness.Read(stencil, 0, description.Stencil.Size));
    }

    private static MetalCachedImage BindDepth(Rig rig, ImageRequest request)
    {
        var identifier = rig.Cache.FindImage(ref request);
        rig.Cache.AcquireDepthTargetView(identifier, in request);
        NextBuffer(rig);
        return rig.Cache.GetImage(identifier);
    }

    // The bytes of the texels, all of which are non-zero in these surfaces.
    private static void AssertTexels(string what, int texelBytes, byte[] expected, byte[] actual)
    {
        Assert.Equal(texelBytes, actual.Count(static value => value != 0));
        for (var index = 0; index < actual.Length; index++)
        {
            Assert.True(actual[index] == 0 || actual[index] == expected[index],
                $"{what}, byte 0x{index:X}: 0x{actual[index]:X2}, expected 0x{expected[index]:X2}");
        }
    }

    [Fact]
    public void ADepthTargetOverTheStencilPlaneOfAnotherStaysUsable()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        const int Texels = (int)(AliasWidth * AliasHeight);
        var combinedRequest = DepthAliasRequest(ImageRole.DepthTarget, stencil: true);
        var overRequest = DepthAliasRequest(ImageRole.DepthTarget);
        var size = overRequest.Description.Data.Size;
        var stencilSize = (int)combinedRequest.Description.Stencil.Size;
        overRequest.Description.Data = new GuestSpan(StencilPlaneAddress, size);
        rig.Backing.TryWriteBacking(DepthAddress, DepthBytes(size, 0x38, 1));
        rig.Backing.TryWriteBacking(StencilPlaneAddress, DepthBytes(size, 0x3A, 2));

        var over = BindDepth(rig, overRequest);
        var drawn = DepthBytes(size, 0x3C, 3);
        StorePlanes(rig, over, drawn, null);

        // The other target takes the plane: its stencil is what the depth target drew there.
        var combined = BindDepth(rig, combinedRequest);
        Assert.NotSame(over, combined);
        AssertTexels("the plane the other target drew", Texels, drawn, LoadPlanes(rig, combined).Stencil);

        var depth = DepthBytes(size, 0x3D, 4);
        var stencil = DepthBytes((ulong)stencilSize, 0x36, 5);
        StorePlanes(rig, combined, depth, stencil);

        // The depth target over the plane is still the same image, and its texels are the stencil that was drawn, with
        // what it drew itself where the plane has no texel.
        Assert.Same(over, BindDepth(rig, overRequest));
        var shared = (byte[])drawn.Clone();
        var written = LoadPlanes(rig, combined).Stencil;
        for (var index = 0; index < stencilSize; index++)
        {
            if (written[index] != 0)
            {
                shared[index] = stencil[index];
            }
        }

        AssertTexels("the depth over the plane", Texels * 4, shared, LoadPlanes(rig, over).Depth);

        // And back: the plane comes from the depth target again, and the depth plane beside it was never lost.
        drawn = DepthBytes(size, 0x3A, 6);
        StorePlanes(rig, over, drawn, null);
        Assert.Same(combined, BindDepth(rig, combinedRequest));
        var planes = LoadPlanes(rig, combined);
        AssertTexels("the plane drawn again", Texels, drawn, planes.Stencil);
        AssertTexels("the depth beside the plane", Texels * 4, depth, planes.Depth);
    }
}
