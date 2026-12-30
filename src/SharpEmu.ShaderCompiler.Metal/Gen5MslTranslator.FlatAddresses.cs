// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal;

public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        /// <summary>
        /// sharpemu_resolve_device_address, which every access through a guest pointer inlines: the two loads of the flat
        /// table (<see cref="Gen5MslCodegenOptions.FlatDeviceAddresses"/>), or the search of the sorted ranges with the range the
        /// invocation resolved last in front of it, ~100 instructions and up to seven atomics an access.
        /// </summary>
        private static string ResolveDeviceAddress(bool flat) => !flat
            ? MslTemplates.Render(
                "address_search_prelude",
                ("address_mask", FormatULong(DeviceAddressPaging.AddressMask)),
                ("page_bits", Number(DeviceAddressPaging.PageBits)),
                ("page_offset_mask", FormatULong(DeviceAddressPaging.PageOffsetMask)),
                ("search_steps", AddressRangeSearchSteps.ToString(CultureInfo.InvariantCulture)))
            : RenderFlat("address_flat_prelude");

        // sharpemu_address_region, what a base's range has left behind it, from the same tables.
        private static string AddressRegionLookup(bool flat) => !flat
            ? MslTemplates.Render(
                "address_region_search_prelude",
                ("address_mask", FormatULong(DeviceAddressPaging.AddressMask)),
                ("page_bits", Number(DeviceAddressPaging.PageBits)),
                ("search_steps", AddressRangeSearchSteps.ToString(CultureInfo.InvariantCulture)))
            : RenderFlat("address_region_flat_prelude");

        private static string RenderFlat(string template) => MslTemplates.Render(
            template,
            ("address_mask", FormatULong(DeviceAddressPaging.AddressMask)),
            ("page_bits", Number(DeviceAddressPaging.PageBits)),
            ("page_offset_mask", Number((int)DeviceAddressPaging.PageOffsetMask) + "u"),
            ("flat_top_words", Number(DeviceAddressFlatLayout.TopWords)),
            ("flat_top_shift", Number(DeviceAddressFlatLayout.GranuleShift)),
            ("flat_top_carry", Number(32 - DeviceAddressFlatLayout.GranuleShift)),
            ("flat_top_count", Number(DeviceAddressFlatLayout.Granules)),
            ("flat_leaf_bits", Number(DeviceAddressFlatLayout.LeafPageBits)),
            ("flat_leaf_pages", Number(DeviceAddressFlatLayout.LeafPages)),
            ("flat_page_carry", Number(32 - DeviceAddressPaging.PageBits)));

        private static string Number(int value) => value.ToString(CultureInfo.InvariantCulture);
    }
}
