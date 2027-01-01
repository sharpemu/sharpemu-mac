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
        private static string ResolveDeviceAddress(bool flat, bool byteReports = false) => !flat
            ? MslTemplates.Render(
                "address_search_prelude",
                ("address_mask", FormatULong(DeviceAddressPaging.AddressMask)),
                ("page_bits", Number(DeviceAddressPaging.PageBits)),
                ("page_offset_mask", FormatULong(DeviceAddressPaging.PageOffsetMask)),
                ("search_steps", AddressRangeSearchSteps.ToString(CultureInfo.InvariantCulture)))
            : RenderFlat("address_flat_prelude", ("report", byteReports ? ByteReport : BitReport));

        // sharpemu_address_region, what a base's range has left behind it, from the same tables.
        private static string AddressRegionLookup(bool flat) => !flat
            ? MslTemplates.Render(
                "address_region_search_prelude",
                ("address_mask", FormatULong(DeviceAddressPaging.AddressMask)),
                ("page_bits", Number(DeviceAddressPaging.PageBits)),
                ("search_steps", AddressRangeSearchSteps.ToString(CultureInfo.InvariantCulture)))
            : RenderFlat("address_region_flat_prelude");

        // What the lookup tells the host of an access to a reported page: a bit, and a count.
        private const string BitReport =
            "        atomic_fetch_or_explicit((device atomic_uint*)(faults + (extract_bits(note, 5u, 25u))), 1u << (note & 31u), memory_order_relaxed);\n" +
            "        atomic_fetch_add_explicit((device atomic_uint*)(faults + extract_bits(note, 30u, 1u)), 1u - (note >> 31u), memory_order_relaxed);";

        // The same from a pixel program, without atomics: Metal shades a fragment function that has one once per sample in a
        // multisampled pass, run or not. The bits behind the header have a byte each at the place word 5 names, so no store
        // takes another's report with it. Word 7 says that one was of released memory. An unmapped page has no byte: the Metal
        // host asks for no faults, and another caller finds a bit an access beside it lost at the next access.
        private const string ByteReport =
            "        if ((int)note < 0)\n" +
            "        {\n" +
            "            faults[extract_bits(note, 5u, 25u)] |= 1u << (note & 31u);\n" +
            "        }\n" +
            "        else\n" +
            "        {\n" +
            "            ((device uchar*)(faults + faults[5]))[extract_bits(note, 0u, 30u) - 256u] = 1;\n" +
            "            if (extract_bits(note, 30u, 1u) != 0u)\n" +
            "            {\n" +
            "                faults[7] = 1u;\n" +
            "            }\n" +
            "        }";

        private static string RenderFlat(string template, params (string, string)[] own) => MslTemplates.Render(
            template,
            [.. own,
            ("address_mask", FormatULong(DeviceAddressPaging.AddressMask)),
            ("page_bits", Number(DeviceAddressPaging.PageBits)),
            ("page_offset_mask", Number((int)DeviceAddressPaging.PageOffsetMask) + "u"),
            ("flat_top_words", Number(DeviceAddressFlatLayout.TopWords)),
            ("flat_top_shift", Number(DeviceAddressFlatLayout.GranuleShift)),
            ("flat_top_carry", Number(32 - DeviceAddressFlatLayout.GranuleShift)),
            ("flat_top_count", Number(DeviceAddressFlatLayout.Granules)),
            ("flat_leaf_bits", Number(DeviceAddressFlatLayout.LeafPageBits)),
            ("flat_leaf_pages", Number(DeviceAddressFlatLayout.LeafPages)),
            ("flat_page_carry", Number(32 - DeviceAddressPaging.PageBits))]);

        private static string Number(int value) => value.ToString(CultureInfo.InvariantCulture);
    }
}
