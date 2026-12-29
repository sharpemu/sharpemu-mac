// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal;

// An integer image store clamps each register to the range of its component's format (300 stored to 8_SINT is 127), as a
// typed buffer store does and as Direct3D's conversion of an integer to one with fewer bits asks for. A Metal write
// does that by itself for the format of the view it goes through, so an unsigned format and a signed image that is also
// read (an int texture) need nothing. A signed image the program only writes goes through the unsigned view of its width
// (ResourceMaterializer, upstream 99f9fe930), where a negative value would saturate to all ones: such a store clamps each component to
// the signed range itself (upstream 647f86927) and writes the low bits of the result. The width comes from the bound T#:
// the width code (StoreComponentWidthCode) of an image with a store channel map sits above its map, and every other
// written integer storage image has a width slot of its own (ImageStoreWidth, BindingLayout.StorageImageWidthsDword).
public static partial class Gen5MslTranslator
{
    /// <summary>
    /// Writes the store width code of every written integer storage image from its bound T#: above the store channel
    /// map of an image that has one (its bits 13-14, StoreWidthCodeShift), in the image's width slot otherwise. A null or absent descriptor
    /// gives code 0 (stored as it is; the write lands on a null texture).
    /// </summary>
    public static void WriteStoreWidths(uint[] shaderData, BindingLayout layout, IReadOnlyList<ImageResource> images,
        bool runtimeImageSwizzles, IReadOnlyList<uint[]> descriptors)
    {
        if (layout.StorageImageWidthCount != 0)
        {
            Array.Clear(shaderData, (int)layout.StorageImageWidthsDword, (int)ImageStoreWidth.DwordCount(layout.StorageImageWidthCount));
        }

        var mapSlot = 0;
        var widthSlot = 0;
        for (var index = 0; index < images.Count; index++)
        {
            var image = images[index];
            var hasMap = layout.StorageImageSwizzleCount != 0 && image.Written && RuntimeImageSwizzle.Serves(image);
            var hasWidth = ImageStoreWidth.TakesSlot(image, runtimeImageSwizzles);
            if (!hasMap && !hasWidth)
            {
                continue;
            }

            var code = index < descriptors.Count && descriptors[index] is { Length: >= 8 } words
                ? StoreComponentWidthCode(GuestImageFormat.FormatOf(words))
                : 0u;
            if (hasMap)
            {
                if (mapSlot < layout.StorageImageSwizzleCount)
                {
                    shaderData[(int)layout.StorageImageSwizzlesDword + (mapSlot / 2)] |= code << (StoreWidthCodeShift + (mapSlot % 2 * 16));
                }

                mapSlot++;
                continue;
            }

            if (widthSlot >= layout.StorageImageWidthCount)
            {
                throw new InvalidOperationException(
                    $"The store width slots do not match the layout: image={index} slot={widthSlot} layout={layout.StorageImageWidthCount}.");
            }

            shaderData[(int)layout.StorageImageWidthsDword + (widthSlot / ImageStoreWidth.SlotsPerDword)] |=
                code << (widthSlot % ImageStoreWidth.SlotsPerDword * ImageStoreWidth.BitsPerSlot);
            widthSlot++;
        }

        if (widthSlot != layout.StorageImageWidthCount)
        {
            throw new InvalidOperationException(
                $"The store width slots do not match the layout: images={widthSlot} layout={layout.StorageImageWidthCount}.");
        }
    }

    private sealed partial class CompilationContext
    {
        // The width code of an integer store with no store channel map, read from the image's width slot; null, with the
        // error, when the layout gives the image no slot: its store would take negative values for large ones, so the program is refused.
        private string? StoreWidthCode(int resourceIndex, out string error)
        {
            error = string.Empty;
            if (_indexedStoreWidthSlot is { } indexed)
            {
                var word = Temp("uint", $"{_request.Bindings.StorageImageWidthsDword}u + ({indexed} / {ImageStoreWidth.SlotsPerDword}u)");
                return Temp("uint", $"({ShaderDataDword(word)} >> (({indexed} % {ImageStoreWidth.SlotsPerDword}u) * {ImageStoreWidth.BitsPerSlot}u)) & 3u");
            }

            var slot = resourceIndex < 0 ? -1
                : ImageStoreWidth.Slot(_request.Resources.Info.Images, resourceIndex, _request.Resources.Info.UsesRuntimeImageSwizzles);
            if (slot < 0 || slot >= _request.Bindings.StorageImageWidthCount)
            {
                error = $"integer image store to image {resourceIndex} has no store width slot (slots={_request.Bindings.StorageImageWidthCount})";
                return null;
            }

            var dword = _request.Bindings.StorageImageWidthsDword + (uint)(slot / ImageStoreWidth.SlotsPerDword);
            var shift = slot % ImageStoreWidth.SlotsPerDword * ImageStoreWidth.BitsPerSlot;
            return Temp("uint", $"({ShaderDataDword(dword)} >> {shift}u) & 3u");
        }

        // One integer component of a store as the texel component of kind. Through a uint texture a component of a signed
        // format, whose width the code gives (1: 8, 2: 16, 3: 10_10_10_2, 0: not a narrow signed format), is clamped to its range and
        // written as the bits of that width; any other is left to Metal's own saturating write.
        private string ClampStoreComponent(string kind, string raw, bool d16, string width, uint channel)
        {
            if (kind == "int")
            {
                return $"as_type<int>({raw})";
            }

            var bits = Temp("uint", $"{width} == 1u ? 8u : {width} == 2u ? 16u : {(channel == 3 ? 2 : 10)}u");
            var value = Temp("uint", raw);
            var signed = d16 ? $"extract_bits(as_type<int>({value}), 0u, 16u)" : $"as_type<int>({value})";
            var limit = Temp("int", $"(1 << ({bits} - 1u)) - 1");
            return $"({width} == 0u ? {value} : ((uint)metal::clamp({signed}, -{limit} - 1, {limit}) & ((1u << {bits}) - 1u)))";
        }
    }
}
