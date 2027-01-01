// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal;

// A BUFFER_LOAD_DWORDX2..X4 or an S_BUFFER_LOAD_DWORDX2..X16 through a V# held in scalar registers (no host binding) tested,
// placed and looked up every dword on its own. All of a load's dwords share those answers:
// - The V#'s rules never treat them apart. In range is an unswizzled offset below a limit made of the V#, the index and the SGPR
//   offset (sharpemu_element_limit), or below the V#'s size for a scalar load. So the limit is made once and what is left of it
//   behind the first dword is compared with 0, 4, 8 and 12.
// - Without swizzle, and away from 2^32, the dwords lie one behind the other, and in one 16 KB page they do so in GPU memory too.
// Where that does not hold, or the page is unmapped or its accesses are reported, each dword goes its own way in a function that is
// called, not inlined: the same tests and the same sharpemu_load_device_dword, so the same words and the same reports.
//
// Loads whose order against other groups' stores can matter keep a read per dword: GLC loads, and every load of a persistent-thread
// kernel. So do the loads through a split (GCN) V#, which have a range rule of their own.
public static partial class Gen5MslTranslator
{
    internal static string DeviceDwordsPreludeForTests(bool elements, bool outOfLineDeviceAddresses) =>
        CompilationContext.DeviceDwordsPrelude(elements, outOfLineDeviceAddresses);

    private sealed partial class CompilationContext
    {
        private bool _usesDeviceDwords;
        private bool _usesDeviceElementDwords;

        private const string DeviceTableArguments = "sharpemu_ranges, sharpemu_range_count, sharpemu_faults, sharpemu_fault_words";

        private string LaneIsOn => _execKnownFull ? "true" : "exec";

        private bool SharesDeviceLoadTests(bool glc) =>
            _options.SharedLoadTests && _options.FlatDeviceAddresses && !glc && !IsPersistentThreadsKernel();

        /// <summary>The dwords of a scalar load from <paramref name="byteOffset"/> on, at most four, as a uint4.
        /// <paramref name="perLane"/>: as for DeviceDescriptorWord, only the lanes EXEC has on perform it.</summary>
        private string DeviceDescriptorDwords((string Base, string Size, string Stride) descriptor, string byteOffset, int count, bool perLane)
        {
            _usesDeviceDwords = true;
            return Temp(
                "uint4",
                $"sharpemu_load_device_dwords<{count}>({DeviceTableArguments}, {(perLane ? LaneIsOn : "true")}, {descriptor.Base}, {descriptor.Size}, {byteOffset})");
        }

        /// <summary>The dwords of a vector load, as a uint4; <paramref name="offset"/> is the first one's unswizzled offset.</summary>
        private string DeviceElementDwords(
            (string Base, string Size, string Stride) descriptor,
            string descriptorWord3,
            string index,
            string records,
            string soffset,
            string indexStride,
            string offset,
            uint count)
        {
            _usesDeviceDwords = _usesDeviceElementDwords = true;
            return Temp(
                "uint4",
                $"sharpemu_load_device_element<{count}>({DeviceTableArguments}, {LaneIsOn}, {descriptor.Base}, {descriptorWord3}, " +
                $"{index}, {records}, {soffset}, {descriptor.Stride}, {indexStride}, {offset})");
        }

        // The run of up to four dwords, starting at a multiple of four, that a scalar load's dword at component loads with: every one a
        // read through the V# in the load's scalar registers.
        private bool TryDeviceDwordRun(Gen5ShaderInstruction instruction, int component, bool glc, out (int First, int Count) run)
        {
            run = (component & ~3, Math.Min(4, instruction.Destinations.Count - (component & ~3)));
            if (run.Count < 2 || !SharesDeviceLoadTests(glc))
            {
                return false;
            }

            for (var index = run.First; index < run.First + run.Count; index++)
            {
                if (!_request.Memory.TryGetIndex(MemoryPc(instruction.Pc), (uint)index, out var memory) ||
                    _request.Memory[memory] is not { PlanningOnly: false, Kind: MemoryResourceKind.ScalarBuffer } record ||
                    !(record.DeviceDescriptor || record.Resource == MemoryAccessInfo.NoResource))
                {
                    return false;
                }
            }

            return true;
        }

        private void AppendDeviceDwords(StringBuilder source)
        {
            if (_usesDeviceDwords)
            {
                source.Append(DeviceDwordsPrelude(_usesDeviceElementDwords, _outOfLineDeviceAddresses, InlinesDeviceWalks));
            }
        }

        /// <summary>The helpers of both kinds of load; those of a vector load read buffer_offset_prelude.</summary>
        internal static string DeviceDwordsPrelude(bool elements, bool outOfLineDeviceAddresses, bool inlineWalks = false)
        {
            var apart = ("apart_linkage", ApartLinkage(inlineWalks));
            var linkage = ("device_address_linkage", DeviceAddressLinkage(outOfLineDeviceAddresses));
            var wordMask = ("word_mask", FormatULong(DeviceAddressPaging.AddressMask & ~3ul));
            var dwords = MslTemplates.Render(
                "device_dwords_prelude",
                linkage,
                apart,
                wordMask,
                ("page_bits", Number(DeviceAddressPaging.PageBits)),
                ("page_bytes", Number(1 << DeviceAddressPaging.PageBits)),
                ("page_offset_mask", Number((int)DeviceAddressPaging.PageOffsetMask) + "u"),
                ("flat_top_words", Number(DeviceAddressFlatLayout.TopWords)),
                ("flat_top_shift", Number(DeviceAddressFlatLayout.GranuleShift)),
                ("flat_top_carry", Number(32 - DeviceAddressFlatLayout.GranuleShift)),
                ("flat_top_count", Number(DeviceAddressFlatLayout.Granules)),
                ("flat_leaf_bits", Number(DeviceAddressFlatLayout.LeafPageBits)),
                ("flat_page_carry", Number(32 - DeviceAddressPaging.PageBits)));
            return elements ? dwords + MslTemplates.Render("device_element_dwords_prelude", linkage, apart, wordMask) : dwords;
        }
    }
}
