// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;

namespace SharpEmu.Libs.Gpu.Images;

public enum ImageRole : byte
{
    Texture,
    StorageImage,
    ColorTarget,
    DepthTarget,
    DisplaySurface,
}

// What a consumer asks the cache for: the guest image, the view it needs and the role it binds.
public struct ImageRequest
{
    public ImageDescription Description;
    public ImageViewDescription View;
    public ImageRole Role;
    public ulong TraceTextureMetadataAddress;
    public string? TraceTextureDescriptor;
    public bool TraceMetadataCompress;
    public bool TraceWriteCompress;

    // The HTILE a storage descriptor over a depth surface names with metadata compression on, else zero: the texture unit
    // keeps those words in step with what the shader stores, so a clear they hold does not cover the stored texels.
    public ulong StorageHtileAddress;

    // The HTILE a sampled descriptor over a depth surface names with metadata compression on, else zero: a sample through it
    // reads the clear those words hold, one without it the depth in memory.
    public ulong TextureHtileAddress;

    // Where the description starts in the image a cache lookup bound it to, which the view's BaseLevel and BaseLayer
    // include: zero until the request is found inside a larger image (a layer or mip of an array or chain). A later
    // lookup of the same request, after that image is gone, takes them out of the view before it places it again.
    public uint PlacedLevel;
    public uint PlacedLayer;

    // The view's first level and layer counted in the request's own description, as the guest named them: what the
    // surface's own mip chain and its per-slice metadata (DCC, HTILE clear state and words) are numbered by, while the
    // view counts in the image that holds it. An attachment view clamped to the last level of a shorter texture chain
    // (ClampAttachmentToHostLevels) can sit below its placed level; its own level is then its first, level 0.
    public readonly uint SurfaceBaseLevel => View.BaseLevel - Math.Min(View.BaseLevel, PlacedLevel);
    public readonly uint SurfaceBaseLayer => View.BaseLayer - Math.Min(View.BaseLayer, PlacedLayer);

    // A shader can access a color texel through an integer storage view. DCC describes the original texel. Public for the
    // Metal image cache, which decodes and applies DCC clears in it too.
    public readonly GpuFormat ColorMetadataFormat =>
        Role == ImageRole.StorageImage ? Description.PixelFormat : View.Format;

    public ImageRequest(in ImageDescription description, in ImageViewDescription view, ImageRole role)
    {
        Description = description;
        View = view;
        Role = role;
    }

    // A refresh of an existing image needs no view.
    public static ImageRequest Refresh(in ImageDescription description, ImageRole role) => new(description, ImageViewDescription.Default, role);
}
