// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// sharpemu_resolve_device_address over the flat table (address_flat_prelude.msl) against the search it replaces, on the
/// device: the same words, stores and reports for the accesses a translated program makes, at the edges of what is mapped.
/// </summary>
public sealed class Gen5MslFlatAddressTests
{
    // Pages: two mapped, a hole, then two single pages that alias the first (MetalNative.CreateGuestMapping).
    private const ulong Page = DeviceAddressPaging.PageSize;
    private const ulong GuestBase = 0x3FF_C000;     // one page below a 32 MiB edge
    private const int GuestBytes = 2 * (int)Page;
    private const uint FaultWords = 512;

    private static readonly ulong[] Addresses =
    [
        GuestBase, GuestBase + 4, GuestBase + Page - 4, GuestBase + Page - 8, GuestBase + Page, GuestBase + (2 * Page) - 4,
        GuestBase + (2 * Page), GuestBase + (2 * Page) - 8, GuestBase + (3 * Page), GuestBase + (4 * Page) - 4,
        GuestBase + (4 * Page) + 12, GuestBase + (5 * Page), GuestBase - 4, 0, 0x100, GuestBase + 1, GuestBase + Page - 2,
        GuestBase + (2 * Page) - 1, GuestBase | 0xFFFF_0000_0000_0000, 0xFFFF_FFFF_FFFC, 0x100_0000_0000, 0x100_0000_0000 + GuestBase,
        0x4000_0000_0000 + GuestBase,
    ];

    private const string Kernel = """

        kernel void probe(constant ulong& table [[buffer(0)]], constant uint& range_count [[buffer(1)]],
                          device uint* faults [[buffer(2)]], constant uint& fault_words [[buffer(3)]],
                          device const ulong* addresses [[buffer(6)]], device uint* results [[buffer(5)]],
                          uint tid [[thread_position_in_grid]])
        {
            device const Gen5AddressRange* ranges = (device const Gen5AddressRange*)table;
            Gen5RangeCache cache = { 0ul, 0ul, nullptr };
            ulong address = addresses[tid];
            device uint* out = results + tid * 12u;
            out[0] = sharpemu_load_device_dword(ranges, range_count, faults, fault_words, cache, address & ~3ul);
            out[1] = sharpemu_load_device_unaligned(ranges, range_count, faults, fault_words, cache, address, 2u);
            out[2] = sharpemu_load_device_unaligned(ranges, range_count, faults, fault_words, cache, address, 4u);
            bool valid = false;
            device uint* span = sharpemu_resolve_device_span(ranges, range_count, faults, fault_words, cache, address & ~3ul, 16u, valid);
            out[3] = valid ? 1u : 0u;
            for (uint i = 0u; i < 4u; i++)
            {
                out[4u + i] = valid ? span[i] : sharpemu_load_device_dword(ranges, range_count, faults, fault_words, cache, (address & ~3ul) + i * 4ul);
            }
            valid = false;
            sharpemu_resolve_device_address(ranges, range_count, faults, fault_words, cache, address, valid);
            out[9] = valid ? 1u : 0u;
        }

        kernel void store(constant ulong& table [[buffer(0)]], constant uint& range_count [[buffer(1)]],
                          device uint* faults [[buffer(2)]], constant uint& fault_words [[buffer(3)]],
                          device const ulong* addresses [[buffer(6)]], constant uint& count [[buffer(5)]])
        {
            device const Gen5AddressRange* ranges = (device const Gen5AddressRange*)table;
            Gen5RangeCache cache = { 0ul, 0ul, nullptr };
            for (uint i = 0u; i < count; i++)
            {
                sharpemu_store_device_dword(ranges, range_count, faults, fault_words, cache, addresses[i] & ~3ul, 0x1000u + i);
                sharpemu_store_device_bytes(ranges, range_count, faults, fault_words, cache, addresses[i], 0xA0u + i, 1u, false);
                sharpemu_store_device_bytes(ranges, range_count, faults, fault_words, cache, addresses[i] + 1ul, 0xB000u + i, 2u, i % 2u == 0u);
            }
        }
        """;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EveryAccessGivesWhatTheSearchGives(bool indexed)
    {
        if (!MetalNative.IsAvailable)
        {
            return;
        }

        var search = Run(flat: false, indexed);
        var flat = Run(flat: true, indexed);
        Assert.Equal(search.Results, flat.Results);
        // The search cuts a page number to 32 bits before it reports it, so the address 64 TiB above the first mapped page is
        // reported as that page, which is there. The flat table reports nothing for it.
        const int mapped = (int)(GuestBase / Page);
        Assert.Equal(1u, (search.Faults[mapped / 32] >> (mapped % 32)) & 1u);
        search.Faults[mapped / 32] &= ~(1u << (mapped % 32));
        Assert.Equal(search.Faults, flat.Faults);
        Assert.Equal(search.Memory, flat.Memory);
        // The search is not a yardstick that never moved: a word of each kind.
        Assert.Equal(1u, flat.Results[9]);
        Assert.Equal(0u, flat.Results[(6 * 12) + 9]);
        Assert.Contains(flat.Faults, static word => word != 0);
        Assert.NotEqual(Guest(), flat.Memory);
    }

    private static byte[] Guest()
    {
        var words = new uint[GuestBytes / 4];
        for (var index = 0; index < words.Length; index++)
        {
            words[index] = ((uint)index * 2654435761u) | 1u;
        }

        return MemoryMarshal.AsBytes(words.AsSpan()).ToArray();
    }

    private static (uint[] Results, uint[] Faults, byte[] Memory) Run(bool flat, bool indexed)
    {
        var (tables, faults) = MetalNative.CreateGuestMapping(GuestBase, Guest(), FaultWords, trailingRanges: 2, indexed);
        var source = "#include <metal_stdlib>\nusing namespace metal;\n" + Gen5MslTranslator.DeviceAddressPrelude(flat) + Kernel;
        var addresses = MemoryMarshal.AsBytes(Addresses.AsSpan()).ToArray();
        var results = MetalNative.RunAddressKernel(source, "probe", tables, FaultWords, addresses, new byte[Addresses.Length * 48], (uint)Addresses.Length);
        MetalNative.RunAddressKernel(source, "store", tables, FaultWords, addresses, BitConverter.GetBytes((uint)Addresses.Length), 1);
        return (MemoryMarshal.Cast<byte, uint>(results).ToArray(), MetalNative.ReadWords(faults, (int)FaultWords),
            MemoryMarshal.AsBytes(MetalNative.ReadWords(tables[0].Residents[0], GuestBytes / 4).AsSpan()).ToArray());
    }
}
