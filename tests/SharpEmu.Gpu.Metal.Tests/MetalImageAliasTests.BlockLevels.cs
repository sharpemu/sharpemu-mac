// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// A GPU texture encoder writes a compressed texture one level and one layer at a time, each through an image of 32-bit
// words whose texels are that level's blocks (Ghost of Tsushima's reflection probes: a BC6H cube, six levels). Upstream
// views the level in the other format; Metal has no such view, so each is an image of its own and hands its blocks to the
// texture's level on the device (MetalImageCache.BlockLevels.cs).
public sealed unsafe partial class MetalImageAliasTests
{
    private const uint ProbeSide = 256;
    private const uint ProbeLevels = 6;

    private static ShaderImageShape SampledShape(bool cube) =>
        new(false, cube, false, false, false, TextureNumericClass.Float);

    // The probe cube's T# (BC6H, 4 KiB tiles, six levels), at the test's address and with the given layers.
    private static ImageRequest ProbeRequest(ulong address, uint layers)
    {
        uint[] words = [(uint)(address >> 8), 0xCB300000, 0x003FC03F, 0xB05503AC, layers - 1, 0x00700050, 0, 0];
        return ImageRequestBuilders.Texture(words, SampledShape(cube: true)).Request;
    }

    // The T# of a storage image of 32-bit words over the blocks of one level: R32G32B32A32Uint, 4 KiB tiles.
    private static ImageRequest ProbeLevelRequest(ulong address, uint side, uint levels = 1, uint level = 0, uint layers = 1, uint layer = 0)
    {
        uint[] words =
        [
            (uint)(address >> 8), (((side - 1) & 3) << 30) | (75u << 20), ((side - 1) >> 2) | ((side - 1) << 14),
            ((layers > 1 ? 13u : 9u) << 28) | (5u << 20) | (level << 16) | (level << 12) | 0xFAC,
            (layers - 1) | (layer << 16), (levels - 1) << 4, 0, 0,
        ];
        return ImageRequestBuilders.Texture(
            words, new ShaderImageShape(false, false, false, true, false, TextureNumericClass.Uint)).Request;
    }

    private static ulong LevelAddress(in ImageDescription cube, int level, uint layer)
    {
        var layout = cube.MipLayout[level];
        return cube.Data.Address + (layer * (cube.Data.Size / cube.Resources.Layers)) + layout.Offset + layout.TailOffset;
    }

    // Every texel of every level and layer of a texture, as its tiled guest bytes with the padding zero.
    private static byte[] ReadLevels(Rig rig, in ImageDescription description, nint texture)
    {
        var size = description.Data.Size;
        var buffer = rig.Harness.Buffer(new byte[size]);
        Assert.True(rig.Harness.Transfer.EncodeTextureToGuest(
            rig.Harness, in description,
            new SubresourceRange(0, description.Resources.Levels, 0, description.TransferLayers), texture,
            new MetalGuestRange(buffer, 0, size, 0), default, 0, size));
        rig.Harness.Submit();
        rig.Harness.Begin();
        return rig.Harness.Read(buffer, 0, size);
    }

    // What a texture of the description holds when guest memory holds these bytes.
    private static byte[] ExpectedLevels(Rig rig, in ImageDescription description, byte[] guest)
    {
        var size = description.Data.Size;
        var texture = rig.Harness.Texture(rig.Harness.Transfer.ShapeFor(in description));
        Assert.True(rig.Harness.Transfer.EncodeGuestToTexture(
            rig.Harness, in description,
            new SubresourceRange(0, description.Resources.Levels, 0, description.TransferLayers),
            new MetalGuestRange(rig.Harness.Buffer(guest), 0, size, 0), default, texture, 0, size));
        return ReadLevels(rig, in description, texture);
    }

    private static void NextSubmission(Rig rig)
    {
        rig.Harness.Submit();
        rig.Harness.Begin();
    }

    // Writes one level through its word image, the way a compute shader does: the texture alone holds the blocks.
    private static MetalCachedImage EncodeLevel(Rig rig, in ImageDescription cube, int level, uint layer) =>
        rig.Cache.GetImage(rig.Acquire(ProbeLevelRequest(LevelAddress(in cube, level, layer), (ProbeSide / 4) >> level)));

    // The encoder's levels in either order, all of them before the cube is sampled.
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void ACompressedChainTakesTheLevelsAnEncoderWroteOnTheDevice(bool smallestFirst, bool sampledBefore)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var request = ProbeRequest(ImageAddress, layers: 2);
        var cube = request.Description;
        Assert.Equal(ProbeLevels, cube.Resources.Levels);
        var size = cube.Data.Size;
        var written = MetalTileOracle.Pattern((int)size, 0x5A);
        rig.WriteGuest(ImageAddress, written);
        if (sampledBefore)
        {
            rig.Acquire(request);
            NextSubmission(rig);
        }

        for (var layer = 0u; layer < 2; layer++)
        {
            for (var index = 0; index < (int)ProbeLevels; index++)
            {
                Assert.True(EncodeLevel(rig, in cube, smallestFirst ? (int)ProbeLevels - 1 - index : index, layer).IsGpuModified);
            }
        }

        NextSubmission(rig);
        // What is in guest memory from here on is older than what the encoder's images hold.
        var guest = MetalTileOracle.Pattern((int)size, 0xC3);
        rig.WriteGuest(ImageAddress, guest);
        _ = rig.Cache.TakeDeviceAliasPublishes();
        var texture = rig.Cache.GetImage(rig.Acquire(ProbeRequest(ImageAddress, layers: 2)));
        NextSubmission(rig);

        var expected = ExpectedLevels(rig, in cube, written);
        Assert.Equal(expected, ReadLevels(rig, in cube, texture.Texture));
        Assert.False(texture.IsCpuDirty);
        // Guest memory still has the older bytes: no block went through it.
        Assert.Equal(guest, rig.ReadGuest(ImageAddress, size));
        Assert.Equal(2 * ProbeLevels, rig.Cache.TakeDeviceAliasPublishes());

        // The images still owe guest memory their blocks, each its own and none of a neighbour's in the same tile.
        rig.Cache.FlushGpuWrites(ImageAddress, size, MetalWritebackCause.HostRead);
        NextSubmission(rig);
        Assert.Equal(expected, ExpectedLevels(rig, in cube, rig.ReadGuest(ImageAddress, size)));
    }
    // The same through guest memory: what the device copies have to match, and what =0 of the switch gives.
    [Fact]
    public void ACompressedChainTakesTheLevelsAnEncoderWroteThroughGuestMemoryWithTheDeviceCopyOff()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        rig.Harness.Transfer.BlockAliasOnDevice = false;
        var request = ProbeRequest(ImageAddress, layers: 1);
        var cube = request.Description;
        var written = EncodeEveryLevel(rig, in cube);
        rig.WriteGuest(ImageAddress, new byte[cube.Data.Size]);
        _ = rig.Cache.TakeDeviceAliasPublishes();

        var texture = rig.Cache.GetImage(rig.Acquire(request));
        NextSubmission(rig);

        Assert.Equal(0, rig.Cache.TakeDeviceAliasPublishes());
        Assert.Equal(ExpectedLevels(rig, in cube, written), ReadLevels(rig, in cube, texture.Texture));
    }

    // Guest memory holds the pattern, every level's image takes it, and is marked written.
    private static byte[] EncodeEveryLevel(Rig rig, in ImageDescription cube)
    {
        var written = MetalTileOracle.Pattern((int)cube.Data.Size, 0x5A);
        rig.WriteGuest(ImageAddress, written);
        for (var layer = 0u; layer < cube.Resources.Layers; layer++)
        {
            for (var level = 0; level < (int)cube.Resources.Levels; level++)
            {
                EncodeLevel(rig, in cube, level, layer);
            }
        }

        NextSubmission(rig);
        return written;
    }

    // Sampling again copies nothing; one level encoded again copies that level, and a level the CPU wrote over since is
    // guest memory's.
    [Fact]
    public void ACompressedChainTakesOnlyTheLevelsWrittenSinceItLastTookThem()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var request = ProbeRequest(ImageAddress, layers: 2);
        var cube = request.Description;
        var expected = EncodeEveryLevel(rig, in cube);
        var texture = rig.Cache.GetImage(rig.Acquire(request));
        NextSubmission(rig);
        Assert.Equal(2 * ProbeLevels, rig.Cache.TakeDeviceAliasPublishes());

        rig.Acquire(request);
        Assert.Equal(0, rig.Cache.TakeDeviceAliasPublishes());

        // Level 1 of the second face again: its image holds the level, guest memory gets other bytes after.
        var slice = (int)(cube.Data.Size / 2);
        var second = cube.MipLayout[1];
        var secondStart = slice + (int)second.Offset;
        MetalTileOracle.Pattern((int)second.Size / 2, 0x33).CopyTo(expected.AsSpan(secondStart));
        rig.WriteGuest(ImageAddress + (ulong)secondStart, expected.AsSpan(secondStart, (int)second.Size / 2).ToArray());
        rig.Cache.InvalidateMemory(ImageAddress + (ulong)secondStart, second.Size / 2);
        EncodeLevel(rig, in cube, 1, 1);
        NextSubmission(rig);
        rig.WriteGuest(ImageAddress + (ulong)secondStart, new byte[second.Size / 2]);

        rig.Acquire(request);
        NextSubmission(rig);
        Assert.Equal(1, rig.Cache.TakeDeviceAliasPublishes());
        Assert.Equal(ExpectedLevels(rig, in cube, expected), ReadLevels(rig, in cube, texture.Texture));

        // Level 0 of the first face from the CPU: newer than what its image holds.
        var first = cube.MipLayout[0];
        MetalTileOracle.Pattern((int)first.Size / 2, 0x71).CopyTo(expected.AsSpan((int)first.Offset));
        rig.WriteGuest(ImageAddress + first.Offset, expected.AsSpan((int)first.Offset, (int)first.Size / 2).ToArray());
        rig.Cache.InvalidateMemory(ImageAddress + first.Offset, first.Size / 2);
        rig.Acquire(request);
        NextSubmission(rig);
        Assert.Equal(0, rig.Cache.TakeDeviceAliasPublishes());
        Assert.Equal(ExpectedLevels(rig, in cube, expected), ReadLevels(rig, in cube, texture.Texture));
    }

    // The word image an encoder makes once for the whole chain and binds a level of at a time.
    [Fact]
    public void ACompressedChainTakesTheWholeChainOfItsWordImageOnTheDevice()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var request = ProbeRequest(ImageAddress, layers: 2);
        var cube = request.Description;
        var written = MetalTileOracle.Pattern((int)cube.Data.Size, 0x5A);
        rig.WriteGuest(ImageAddress, written);
        var words = rig.Cache.GetImage(rig.Acquire(ProbeLevelRequest(ImageAddress, ProbeSide / 4, ProbeLevels, level: 1, layers: 2)));
        Assert.True(words.IsGpuModified);
        Assert.Equal(cube.Data.Size, words.Description.Data.Size);
        Assert.Equal(ProbeLevels, words.Description.Resources.Levels);
        NextSubmission(rig);
        var stale = MetalTileOracle.Pattern((int)cube.Data.Size, 0xC3);
        rig.WriteGuest(ImageAddress, stale);
        _ = rig.Cache.TakeDeviceAliasPublishes();

        var texture = rig.Cache.GetImage(rig.Acquire(request));
        NextSubmission(rig);

        Assert.Equal(ExpectedLevels(rig, in cube, written), ReadLevels(rig, in cube, texture.Texture));
        Assert.Equal(stale, rig.ReadGuest(ImageAddress, cube.Data.Size));
        Assert.Equal(1, rig.Cache.TakeDeviceAliasPublishes());
    }

    // One layer of a one-level array, in 8-byte blocks: BC1 written through R16G16B16A16Uint.
    [Fact]
    public void ACompressedArrayTakesTheLayerAnEncoderWroteOnTheDevice()
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        const uint side = 128, layers = 3;
        ImageRequest Array(uint format, uint size, ulong address, uint count, bool storage)
        {
            uint[] words =
            [
                (uint)(address >> 8), (((size - 1) & 3) << 30) | (format << 20), ((size - 1) >> 2) | ((size - 1) << 14),
                ((count > 1 ? 13u : 9u) << 28) | (5u << 20) | 0xFAC, count - 1, 0, 0, 0,
            ];
            return ImageRequestBuilders.Texture(words, new ShaderImageShape(
                false, count > 1, false, storage, false,
                storage ? TextureNumericClass.Uint : TextureNumericClass.Float)).Request;
        }

        var request = Array((uint)GuestPixelFormat.Bc1UNorm, side, ImageAddress, layers, storage: false);
        var array = request.Description;
        var stride = array.Data.Size / layers;
        var guest = MetalTileOracle.Pattern((int)array.Data.Size, 0x5A);
        rig.WriteGuest(ImageAddress, guest);
        var layer = rig.Cache.GetImage(
            rig.Acquire(Array((uint)GuestPixelFormat.Bits16_16_16_16UInt, side / 4, ImageAddress + stride, 1, storage: true)));
        Assert.True(layer.IsGpuModified);
        Assert.Equal(stride, layer.Description.Data.Size);
        NextSubmission(rig);
        rig.WriteGuest(ImageAddress + stride, new byte[stride]);
        _ = rig.Cache.TakeDeviceAliasPublishes();

        var texture = rig.Cache.GetImage(rig.Acquire(request));
        NextSubmission(rig);

        Assert.Equal(ExpectedLevels(rig, in array, guest), ReadLevels(rig, in array, texture.Texture));
        Assert.Equal(new byte[stride], rig.ReadGuest(ImageAddress + stride, stride));
        Assert.Equal(1, rig.Cache.TakeDeviceAliasPublishes());
    }
}
