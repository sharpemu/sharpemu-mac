// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.ShaderCompiler.Resources;
using MslImageResourceClass = SharpEmu.ShaderCompiler.Resources.ImageResourceClass;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The sampled bindings whose T# names no memory (base address 0). A material program declares every texture it may read, and
/// the game leaves the slots a material does not have empty: an open-world title binds about twenty of them per stage, ~70,000
/// a frame. Each is the one-texel image of its class (MetalImageCache.GetNullImage), and each was built, looked up and acquired
/// again, since an image without a guest range gets no texture memo stamp.
///
/// What the answer depends on, and how each is checked:
/// <list type="bullet">
/// <item>The request: ImageRequestBuilders makes it from the shape alone when the base address is 0, whatever the other words
/// hold. The shape is a function of the image resource, and <see cref="NullShapeIndex"/> holds every field it reads
/// (<see cref="ShapeOf"/>), so an entry answers for exactly one shape.</item>
/// <item>The image: nothing the guest or the GPU writes reaches it, since it has no guest range and a sampled one is never a
/// storage image. Its texture and views change with its BindingVersion, and a dropped image leaves its slot; both are looked
/// at under the cache lock when it is bound (MetalImageCache.TryReacquireNullTextureHeld).</item>
/// </list>
/// An attachment that waits for its pass (HasDeferredRefreshes) is left waiting, as by a stage that binds no texture: nothing
/// bound here can read it. SHARPEMU_METAL_V2_NULL_TEXTURES=0 looks every binding up; =verify also makes each answer again and
/// raises a fatal error when one differs.
/// </summary>
internal sealed partial class MetalRenderHost
{
    // By NullShapeIndex. An entry is changed in place when its image went: whoever holds it (draw recipes) sees the new one.
    private readonly TextureMemoEntry?[] _nullTextures = new TextureMemoEntry?[1 << NullShapeBits];
    private long _nullTextureBinds, _nullTextureMakes, _nullTexturesVerified;

    internal (long Binds, long Makes, long Verified) NullTextureCounts => (_nullTextureBinds, _nullTextureMakes, _nullTexturesVerified);

    /// <summary>Tests: the images the kept null bindings bind.</summary>
    internal ResourceSlotIdentifier[] NullTextureImages => [.. _nullTextures.OfType<TextureMemoEntry>().Select(static entry => entry.Image)];

    internal const int NullShapeBits = 12;

    /// <summary>Every field of the image resource its shape is made of (<see cref="ShapeOf"/>), but the class: a sampled one.</summary>
    internal static int NullShapeIndex(ImageResource image) =>
        ((int)image.Dimension & 0x7) |
        (((int)image.NumericClass & 0x7) << 3) |
        (image.Cube ? 1 << 6 : 0) |
        (image.MipMode == ImageMipMode.DynamicStorage ? 1 << 7 : 0) |
        (image.R128 ? 1 << 8 : 0) |
        (image.DepthCompare ? 1 << 9 : 0) |
        (image.Atomic ? 1 << 10 : 0) |
        (image.Atomic64 ? 1 << 11 : 0);

    // Whether the T# names no memory (TextureDescriptorWords.IsNull), and the binding samples it.
    private static bool IsNullTexture(ImageResource image, uint[] words) =>
        words.Length >= 4 && (words[0] | (words[1] & 0xFF)) == 0 && image.ResourceClass != MslImageResourceClass.Storage;

    // A null binding answered from the table, as TryTextureMemo answers one from the memo; the bind confirms it.
    private bool TryNullTexture(MetalStageBindings prepared, ImageResource image, uint[] words, int index, int mode)
    {
        if (!IsNullTexture(image, words) || _nullTextures[NullShapeIndex(image)] is not { } entry ||
            entry.Stamp.Image.BindingVersion != entry.Stamp.ImageVersion)
        {
            return false;
        }

        if (mode == NullTexturesVerify && !VerifyNullTexture(prepared, image, words, index, entry))
        {
            return false;
        }

        prepared.Images[index] = entry.Image;
        prepared.IsStorage[index] = false;
        prepared.Textures[index] = 0;
        prepared.MemoWanted[index] = false;
        prepared.MemoHits[index] = entry;
        _nullTextureBinds++;
        return true;
    }

    // The null binding a full acquire has just bound, for the ones after it. A T# that names memory and describes no texture
    // binds the same image, and is counted and warned of each time (ResolveDirectTexture): it is never kept.
    private void RememberNullTexture(MetalStageBindings stage, ImageResource image, int index, ResourceSlotIdentifier identifier, in ImageRequest request)
    {
        ref readonly var key = ref stage.MemoKeys[index];
        if ((key.W0 | (key.W1 & 0xFF)) != 0 || !ImageDescription.IsEmptyRange(request.Description.Data) ||
            !_imageCache.TryStampNullTexture(identifier, out var stamp))
        {
            return;
        }

        NoteReplayStamped(stage, index);
        var entry = _nullTextures[NullShapeIndex(image)] ??= new TextureMemoEntry { Null = true };
        entry.Key = key;
        entry.Image = identifier;
        entry.Request = request;
        entry.Texture = stage.Textures[index];
        entry.ResourceId = stage.TextureIds[index];
        entry.Stamp = stamp;
        _nullTextureMakes++;
    }

    private const int NullTexturesVerify = 2;

    // =verify: the full path's request and view for the binding are the entry's. False when the image left the cache, which
    // the bind would find.
    private bool VerifyNullTexture(MetalStageBindings prepared, ImageResource image, uint[] words, int index, TextureMemoEntry entry)
    {
        if (!_imageCache.TryGetImage(entry.Image, out var held) || !ReferenceEquals(held, entry.Stamp.Image))
        {
            return false;
        }

        var resolution = ResolveDirectTexture(words, ShapeOf(image), prepared.Program.Hash, index);
        var request = resolution.Request;
        var identifier = _imageCache.FindImage(ref request, resolution.ExactFormat);
        var texture = _imageCache.ViewOfNullTexture(identifier, in request, out var resourceId);
        if (identifier != entry.Image || !request.View.Equals(entry.Request.View) || request.Role != entry.Request.Role ||
            request.Description.PixelFormat != entry.Request.Description.PixelFormat ||
            !ImageDescription.IsEmptyRange(request.Description.Data) || texture != entry.Texture || resourceId != entry.ResourceId)
        {
            throw Fatal(
                $"A null texture binding differs from a lookup: hash=0x{prepared.Program.Hash:X16} image={index} " +
                $"kept={entry.Image}/0x{entry.Texture:X}/{entry.ResourceId} {entry.Request.View} " +
                $"found={identifier}/0x{texture:X}/{resourceId} {request.View}.");
        }

        _nullTexturesVerified++;
        return true;
    }

    private string TakeNullTextureCounters()
    {
        var text = $"null={_nullTextureBinds} null_made={_nullTextureMakes} null_verified={_nullTexturesVerified}";
        _nullTextureBinds = _nullTextureMakes = _nullTexturesVerified = 0;
        return text;
    }
}
