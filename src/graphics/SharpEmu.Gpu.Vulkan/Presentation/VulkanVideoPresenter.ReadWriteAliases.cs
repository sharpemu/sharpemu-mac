// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Silk.NET.Vulkan;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Gpu.Vulkan;
using SharpEmu.Gpu.Vulkan.Buffers;
using SharpEmu.Gpu.Vulkan.Images;
using SharpEmu.Gpu.Vulkan.Pipelines;
using SharpEmu.Gpu.Vulkan.Scheduling;
using SharpEmu.Gpu.Vulkan.Presentation;

namespace SharpEmu.Gpu.Vulkan.Presentation;

internal static unsafe partial class VulkanVideoPresenter
{
    private sealed partial class RecordingHost
    {
        // Bind the writable image for reading when the guest layouts match and the image supports the reader's view.
        // BindImage then holds the image for both uses in the general layout.
        private void BindReadWriteAliasesToOneImage(TextureResource[] images)
        {
            for (var write = 0; write < images.Length; write++)
            {
                var writer = images[write];
                if (!IsGuestWriter(writer))
                {
                    continue;
                }

                for (var read = 0; read < images.Length; read++)
                {
                    var reader = images[read];
                    if (reader.IsStorage || reader.IsHostMovie || !reader.ImageIdentifier.IsValid ||
                        reader.ImageIdentifier == writer.ImageIdentifier ||
                        !GuestImageCache.SameGuestLayout(reader.Request.Description, writer.Request.Description))
                    {
                        continue;
                    }

                    // A read-only image of other levels, layers or a format the writable image cannot view stays apart.
                    if (!CanViewAsReader(Image(writer.ImageIdentifier), Image(reader.ImageIdentifier), reader.Request.View))
                    {
                        continue;
                    }

                    reader.Preparation?.Invalidate();
                    reader.ImageIdentifier = writer.ImageIdentifier;
                    reader.CachedImage = null;
                    reader.Image = default;
                    reader.View = default;
                    reader.MipViews = [];
                    BindImage(writer.ImageIdentifier, storage: false);
                }
            }
        }

        private static bool IsGuestWriter(TextureResource binding) =>
            binding.IsStorage && !binding.IsHostMovie && binding.ImageIdentifier.IsValid &&
            !ImageDescription.IsEmptyRange(binding.Request.Description.Data);

        // The read-only view, rebased on the read-only image's levels, means the same subresources on the writable image.
        private static bool CanViewAsReader(CachedImage target, CachedImage source, in ImageViewDescription view) =>
            target.Backing.Exists && target.Description.FirstLevel == source.Description.FirstLevel &&
            target.Description.Resources == source.Description.Resources && target.Description.Type == source.Description.Type &&
            target.Backing.MipLevels == source.Backing.MipLevels && target.Backing.Layers == source.Backing.Layers &&
            (target.Backing.Usage & ImageUsageFlags.SampledBit) != 0 &&
            ViewFormatRules.AreImageViewFormatsCompatible(target.Backing.Format.ToNeutral(), view.Format, target.Backing.Flags.ToNeutral());
    }
}
