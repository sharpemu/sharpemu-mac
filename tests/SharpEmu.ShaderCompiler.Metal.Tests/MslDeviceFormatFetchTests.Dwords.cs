// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// The raw loads of several dwords through a V# the program loads itself (Gen5MslTranslator.SharedLoads.cs): the dwords share one
/// range test and one lookup, and every word and every report is what each dword on its own gives.
/// </summary>
public sealed partial class MslDeviceFormatFetchTests
{
    private const uint LoadDwordx2 = 0xE0343000;    // buffer_load_dwordx2 idxen offen
    private const uint LoadDwordx3 = 0xE03C3000;
    private const uint LoadDwordx4 = 0xE0383000;
    private const string SharedElement = "= sharpemu_load_device_element<";
    private const string SharedDwords = "= sharpemu_load_device_dwords<";
    private const string DwordTest = "sharpemu_element_in_range(t";
    private const string DwordLoad = "sharpemu_load_device_dword(sharpemu_ranges";

    private static readonly Gen5MslCodegenOptions EachDword = new() { SharedLoadTests = false };

    [Theory]
    [InlineData(LoadDwordx2, 0u)]
    [InlineData(LoadDwordx2, 5u)]
    [InlineData(LoadDwordx3, 0u)]
    [InlineData(LoadDwordx3, 12u)]
    [InlineData(LoadDwordx4, 0u)]
    [InlineData(LoadDwordx4, 2u)]
    [InlineData(LoadDwordx4, 16u)]
    public void DwordsThatShareTheirTest_AreWhatEachDwordOnItsOwnIs(uint load, uint instructionOffset) =>
        AssertSameWords(load | instructionOffset, (int)(load >> 18), new(), EachDword);

    // s_buffer_load_dwordx2, x4 and x8 of s[24:..] through s[12:15] at s16 and an instruction offset; the second half of x8 is a run of its own.
    [Theory]
    [InlineData(9u, 0u, 24u)]
    [InlineData(10u, 0u, 24u)]
    [InlineData(10u, 6u, 24u)]
    [InlineData(11u, 0u, 24u)]
    [InlineData(11u, 4u, 28u)]
    public void ScalarDwordsThatShareTheirTest_AreWhatEachDwordOnItsOwnIs(uint opcode, uint instructionOffset, uint shown) =>
        AssertSameWords(0, (int)(opcode * 7 + shown), new(), EachDword, ScalarLoads(opcode, 24, instructionOffset, shown));

    // The load's registers may be those of its own V#: every dword is read before the first is written.
    [Fact]
    public void AScalarLoadIntoItsOwnDescriptor_AreWhatEachDwordOnItsOwnIs() =>
        AssertSameWords(0, 99, new(), EachDword, ScalarLoads(10, 12, 0, 12));

    [Theory]
    [InlineData(-8, 2)]     // the last two dwords are on the page after the mapping
    [InlineData(-16, 4)]
    [InlineData(0, 0)]
    public void DwordsOnAnUnmappedPage_AreZeroAndNameThePage(int start, int mapped)
    {
        var guest = Enumerable.Repeat((byte)0x5A, 2 * Page).ToArray();
        var end = GuestBase + 2 * Page;
        var access = new Access([(uint)((long)end + start), 16u << 16, 1, Identity | (77u << 12)], 0, new uint[Lanes], new uint[Lanes]);
        var words = Run([access], LoadDwordx4, guest, new(), out var faults);
        var each = Run([access], LoadDwordx4, guest, EachDword, out var eachFaults);
        if (words is null || each is null) return;
        Assert.Equal(each, words);
        Assert.Equal(Enumerable.Range(0, 4).Select(dword => dword < mapped ? 0x5A5A5A5Au : 0u), words[..4]);
        var page = (uint)(end >> DeviceAddressPaging.PageBits);
        Assert.Equal(mapped < 4, (faults![page >> 5] & (1u << (int)(page & 31))) != 0);
        Assert.Equal(eachFaults, faults);
    }

    // A mapped page whose accesses are counted (memory no submission named): one for each dword in range, as before.
    [Theory]
    [InlineData(LoadDwordx4, 1u, 4)]
    [InlineData(LoadDwordx3, 1u, 3)]
    [InlineData(LoadDwordx4, 0u, 0)]
    public void DwordsOnAReportedPage_AreReadAndCountedOneByOne(uint load, uint records, int dwords)
    {
        var guest = Enumerable.Repeat((byte)0x5A, 2 * Page).ToArray();
        var access = new Access([(uint)GuestBase + Page, 16u << 16, records, Identity | (77u << 12)], 0, new uint[Lanes], new uint[Lanes]);
        var words = Run([access], load, guest, new(), out var faults, countedPage: 1);
        var each = Run([access], load, guest, EachDword, out var eachFaults, countedPage: 1);
        if (words is null || each is null) return;
        Assert.Equal(each, words);
        Assert.Equal(dwords == 0 ? 0u : 0x5A5A5A5Au, words[0]);
        Assert.Equal((uint)(dwords * Lanes), faults![0]);
        Assert.Equal(eachFaults, faults);
    }

    // Lanes that are off hold addresses the program never uses: nothing of theirs may be reported.
    [Fact]
    public void OnlyTheLanesExecHasOnShareALoad()
    {
        Assert.Contains("sharpemu_fault_words, exec, ", Compile(Program(1, LoadDwordx4, onlyLaneZero: true), 1, new()).Source, StringComparison.Ordinal);
        var guest = Enumerable.Repeat((byte)0x5A, 2 * Page).ToArray();
        var access = new Access([(uint)(GuestBase + Page), 16u << 16, 0x10000, Identity | (77u << 12)], 0,
            Enumerable.Range(0, Lanes).Select(static lane => lane == 0 ? 0u : (uint)Page / 16).ToArray(), new uint[Lanes]);
        var stored = Run([access], LoadDwordx4, guest, new(), out var faults, onlyLaneZero: true);
        if (stored is null) return;
        Assert.Equal(0x5A5A5A5Au, stored[3]);
        Assert.All(faults!, static word => Assert.Equal(0u, word));
    }

    [Theory]
    [InlineData(LoadDwordx2, 2)]
    [InlineData(LoadDwordx3, 3)]
    [InlineData(LoadDwordx4, 4)]
    public void TheDwordsAreTestedAndLookedUpOnceInTheEmittedProgram(uint load, int dwords)
    {
        var shared = Compile(Program(1, load), 1, new()).Source;
        var each = Compile(Program(1, load), 1, EachDword).Source;
        Assert.Equal(1, Count(shared, SharedElement));
        Assert.Equal(0, Count(shared, DwordTest));
        Assert.Equal(dwords, Count(each, DwordTest));
        Assert.Equal(Count(each, DwordLoad) - dwords, Count(shared, DwordLoad));
        Assert.DoesNotContain("sharpemu_load_device_element", each, StringComparison.Ordinal);
        Assert.DoesNotContain("sharpemu_device_dword_span", each, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(9u, 1)]
    [InlineData(10u, 1)]
    [InlineData(11u, 2)]
    public void AScalarLoadIsTestedOnceForFourDwords(uint opcode, int calls)
    {
        var shared = Compile(Program(1, 0, loads: ScalarLoads(opcode, 24, 0, 24)), 1, new()).Source;
        Assert.Equal(calls, Count(shared, SharedDwords));
        Assert.DoesNotContain("sharpemu_load_device_element", shared, StringComparison.Ordinal);
    }

    // A single dword shares nothing, and a GLC load keeps its device-coherent reads. Without the flat table there is no page word to test.
    [Theory]
    [InlineData(0xE0303000u, true)]                 // buffer_load_dword
    [InlineData(LoadDwordx4 | 0x4000u, true)]       // glc
    [InlineData(LoadDwordx4, false)]
    public void OtherLoadsKeepAReadPerDword(uint load, bool flat)
    {
        var source = Compile(Program(1, load), 1, new() { FlatDeviceAddresses = flat }).Source;
        Assert.DoesNotContain("sharpemu_load_device_element", source, StringComparison.Ordinal);
        Assert.Equal(Compile(Program(1, load), 1, new() { FlatDeviceAddresses = flat, SharedLoadTests = false }).Source, source);
    }

    // One loop over most of the program that polls coherent memory and stores: what its groups wait for each other with keeps
    // the reads, and their order, it had.
    [Fact]
    public void APersistentThreadKernelKeepsAReadPerDword()
    {
        uint[] polling = [LoadDwordx4, 0x10030806, 0xE0304000, 0x80020C00]; // and buffer_load_dword v12, off, s[8:11], 0 glc
        var shader = Compile(Program(1, 0, loads: polling), 1, new());
        Assert.True(shader.PersistentThreads);
        Assert.DoesNotContain("sharpemu_load_device_element", shader.Source, StringComparison.Ordinal);
        Assert.Equal(4, Count(shader.Source, DwordTest));
    }

    // The helpers in a program that keeps its lookups out of line.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheSharedLoadHelpersCompile(bool outOfLine)
    {
        var source = Gen5MslTranslator.RenderModulePreludes(Gen5MslPreludes.BufferOffset, new(), outOfLine) +
            Gen5MslTranslator.DeviceDwordsPreludeForTests(elements: true, outOfLine) + "kernel void empty() {}\n";
        Assert.Contains((outOfLine ? "__attribute__((noinline)) static" : "static inline") + " uint4 sharpemu_load_device_element(", source, StringComparison.Ordinal);
        if (!RequireDevice()) return;
        Assert.True(MetalNative.CompilesOnDevice(source, out var error), error);
    }

    // s_buffer_load_dwordxN s[destination:..], s[12:15], s16 offset, with the dwords from shown on in v[8:11]
    private static uint[] ScalarLoads(uint opcode, uint destination, uint instructionOffset, uint shown) =>
    [
        0xF4000000 | (opcode << 18) | (destination << 6) | 6, (16u << 25) | instructionOffset,
        0xBF8CC07F,                                 // s_waitcnt lgkmcnt(0)
        0x7E100200 | shown, 0x7E120200 | (shown + 1),
        0x7E140200 | (shown + 2), 0x7E160200 | (shown + 3),
    ];

    // Offsets around the end of the V#, a page's end and 2^32.
    private static Access RandomScalarAccess(Random random, ulong data, int dataPages)
    {
        var access = RandomAccess(random, data, dataPages);
        var size = Math.Max((access.Descriptor[1] >> 16) & 0x3FFF, 1u) * access.Descriptor[2];
        return access with
        {
            ScalarOffset = random.Next(6) switch
            {
                0 => unchecked(size - (uint)random.Next(40)),
                1 => 0xFFFFFFFFu - (uint)random.Next(40),
                _ => (uint)random.Next(64),
            },
        };
    }
}
