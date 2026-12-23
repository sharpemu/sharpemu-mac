// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using SharpEmu.ShaderCompiler.Ir;
using Xunit;

namespace SharpEmu.ShaderCompiler.Tests;

/// <summary>
/// The registers every ALU opcode reads from its scalar operands, against LLVM's operand classes. An analysis that takes a
/// register no operand covers as dead is wrong when a width is too small, and gives up needlessly when one is too large.
/// </summary>
public sealed class Gen5SourceOperandWidthTests
{
    // Read off llvm-mc 23 (gfx1013 and gfx1030, wave64), which disassembled every opcode of each encoding with s20, s40 and
    // s60 in its source fields: an operand printed as s[20:21] is two registers wide, one that is not printed is absent.
    public static TheoryData<string, uint[], string> LlvmWidths => new()
    {
        { "SOP1", [0],
            "01F" },
        { "SOP1", [1],
            "003,005,007,009,00B,00D,00F,011,013,015,017,019-01E,02C,02E,030,034,03B-047,049" },
        { "SOP1", [2],
            "004,006,008,00A,00C,00E,010,012,014,016,018,020-022,024-02B,02D,02F,031,037-03A" },
        { "SOP2", [1, 1],
            "000-00A,00E,010,012,014,016,018,01A,01C,01E,020,022,024-028,02C,02E-036" },
        { "SOP2", [2, 1],
            "01F,021,023,029-02A" },
        { "SOP2", [2, 2],
            "00B,00F,011,013,015,017,019,01B,01D" },
        { "SOPC", [1, 1],
            "000-00D" },
        { "SOPC", [2, 1],
            "00E-00F" },
        { "SOPC", [2, 2],
            "012-013" },
        { "VOP1", [1],
            "001-002,004-008,00A-00E,010-014,016,020-025,027,02A-02B,02E,033,035-03B,03F-040,042-044,048,050-" +
            "065,068" },
        { "VOP1", [2],
            "003,00F,015,017-01A,02F,031,034,03C-03E" },
        { "VOP2", [1],
            "001-00D,00F-014,016,018,01A-020,025-02C,02F,032-037,03A-03C,03E-03F" },
        { "VOP3", [0, 0, 0],
            "202" },
        { "VOP3", [0, 1, 0],
            "200-201,342" },
        { "VOP3", [0, 1, 1],
            "343,35A" },
        { "VOP3", [1, 0, 0],
            "181,184-188,18A-18E,190-194,196,1A0-1A5,1A7,1AA-1AB,1AE,1B3,1B5-1BB,1BF-1C0,1C2-1C4,1C8,1D0-1E4" },
        { "VOP3", [1, 1, 0],
            "000-01F,080-09F,0A9-0AE,0B9-0BE,0C0-0DF,0E8-0EF,0F8-0FF,103-10C,10F-114,116,118,11A-11F,125-127," +
            "12B,12F,132-136,139-13B,169-16C,303-305,307-314,319,360-366,368-36B,376,37F" },
        { "VOP3", [1, 1, 1],
            "140-14B,14D-15F,16D,16F,171,178,340,344-347,34B,351-359,35E-35F,36D,36F,371-373,375,377-378" },
        { "VOP3", [1, 1, 2],
            "101,128-12A,176-177" },
        { "VOP3", [1, 2, 0],
            "2FF-301" },
        { "VOP3", [2, 0, 0],
            "183,18F,195,197-19A,1AF,1B1,1B4,1BC-1BE" },
        { "VOP3", [2, 1, 0],
            "0A8,0B8,168,174" },
        { "VOP3", [2, 1, 2],
            "172-173" },
        { "VOP3", [2, 1, 4],
            "175" },
        { "VOP3", [2, 2, 0],
            "020-03F,0A0-0A7,0B0-0B7,0E0-0E7,0F0-0F7,164-167" },
        { "VOP3", [2, 2, 2],
            "14C,160,16E,170" },
        { "VOP3P", [1, 1, 0],
            "001-008,00A-00D,00F-012" },
        { "VOP3P", [1, 1, 1],
            "000,009,00E,013-019,020-022" },
        { "VOPC", [1],
            "000-01F,080-09F,0A9-0AE,0B9-0BE,0C0-0DF,0E8-0EF,0F8-0FF" },
        { "VOPC", [2],
            "020-03F,0A0-0A8,0B0-0B8,0E0-0E7,0F0-0F7" },
    };

    private static readonly uint[] SourceRegisters = [20, 40, 60];

    [Theory]
    [MemberData(nameof(LlvmWidths))]
    public void EveryAluOperandReadsAsManyRegistersAsInLlvm(string encoding, uint[] widths, string opcodes)
    {
        var decoded = 0;
        var wrong = new List<string>();
        foreach (var opcode in Expand(opcodes))
        {
            if (!DecodeHarness.TryDecode(out var program, out _, [.. Encode(encoding, opcode, widths), 0xBF810000]))
            {
                continue; // an opcode the decoder refuses reaches no analysis
            }

            decoded++;
            var instruction = program.Instructions[0];
            UInt128 expected = 0;
            for (var source = 0; source < widths.Length; source++)
            {
                expected |= Registers(SourceRegisters[source], widths[source]);
            }

            UInt128 read = 0;
            for (var source = 0; source < instruction.Sources.Count; source++)
            {
                // The old destination of a conditional move, s8, is a source here too.
                if (instruction.Sources[source] is { Kind: Gen5OperandKind.ScalarRegister, Value: >= 20 and < 68 } operand)
                {
                    read |= Registers(operand.Value, Gen5SourceOperands.Width(instruction, source));
                }
            }

            if (read != expected)
            {
                wrong.Add($"{opcode:X3} {instruction.Opcode}: reads {read:X}, LLVM {expected:X}");
            }
        }

        Assert.True(decoded > 0, "nothing decoded");
        Assert.True(wrong.Count == 0, string.Join('\n', wrong));
    }

    private static UInt128 Registers(uint first, uint count) => ((UInt128.One << (int)count) - 1) << (int)first;

    private static IEnumerable<uint> Expand(string ranges)
    {
        foreach (var range in ranges.Split(','))
        {
            var ends = range.Split('-');
            var last = uint.Parse(ends[^1], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
            for (var opcode = uint.Parse(ends[0], NumberStyles.HexNumber, CultureInfo.InvariantCulture); opcode <= last; opcode++)
            {
                yield return opcode;
            }
        }
    }

    private static uint[] Encode(string encoding, uint opcode, uint[] widths) => encoding switch
    {
        // An absent field holds 0, as an assembler leaves it.
        "VOP3" => [0xD4000008 | (opcode << 16), ThreeSources(widths)],
        "VOP3P" => [0xCC000008 | (opcode << 16), ThreeSources(widths) | (3u << 27)],
        "VOP2" => [(opcode << 25) | (8u << 17) | (7u << 9) | 20],
        "VOP1" => [0x7E000000 | (8u << 17) | (opcode << 9) | 20],
        "VOPC" => [0x7C000000 | (opcode << 17) | (7u << 9) | 20],
        "SOP2" => [0x80000000 | (opcode << 23) | (8u << 16) | (40u << 8) | 20],
        "SOP1" => [0xBE800000 | (8u << 16) | (opcode << 8) | 20],
        "SOPC" => [0xBF000000 | (opcode << 16) | (40u << 8) | 20],
        _ => throw new ArgumentOutOfRangeException(nameof(encoding)),
    };

    private static uint ThreeSources(uint[] widths)
    {
        uint word = 0;
        for (var source = 0; source < 3; source++)
        {
            word |= widths[source] == 0 ? 0 : SourceRegisters[source] << (9 * source);
        }

        return word;
    }

    [Theory]
    [InlineData(0xDC308000u, 0x01140002u, 2u, 0u)]   // global_load_dword v1, v2, s[20:21]
    [InlineData(0xDC708000u, 0x00140102u, 2u, 0u)]   // global_store_dword v2, v1, s[20:21]
    [InlineData(0xE0301000u, 0x28050102u, 4u, 1u)]   // buffer_load_dword v1, v2, s[20:23], s40 offen
    [InlineData(0xE0741000u, 0x28050103u, 4u, 1u)]   // buffer_store_dwordx2 v[1:2], v3, s[20:23], s40 offen
    [InlineData(0xE8B01000u, 0x28050102u, 4u, 1u)]   // tbuffer_load_format_x v1, v2, s[20:23], s40 format:22 offen
    [InlineData(0xF404020Au, 0x50000000u, 2u, 1u)]   // s_load_dwordx2 s[8:9], s[20:21], s40
    [InlineData(0xF428010Au, 0x50000000u, 4u, 1u)]   // s_buffer_load_dwordx4 s[4:7], s[20:23], s40
    public void AMemoryOperandReadsItsAddressOrResourceAndOffset(uint word, uint second, uint atS20, uint atS40)
    {
        var instruction = DecodeHarness.Decode(word, second, 0xBF810000).Instructions[0];
        uint WidthOf(uint register) => (uint)Enumerable.Range(0, instruction.Sources.Count)
            .Where(source => instruction.Sources[source] == Gen5Operand.Scalar(register))
            .Sum(source => Gen5SourceOperands.Width(instruction, source));
        Assert.Equal(atS20, WidthOf(20));
        Assert.Equal(atS40, WidthOf(40));
    }

    [Theory]
    [InlineData(0xF0001F00u, 0u)]   // image_load has no sampler: the field's 0 is not s0
    [InlineData(0xF0201F00u, 0u)]   // image_store
    [InlineData(0xF0801F00u, 4u)]   // image_sample
    [InlineData(0xF1001F00u, 4u)]   // image_gather4
    public void OnlyASamplingImageOpcodeReadsTheSamplerField(uint word, uint samplerRegisters)
    {
        // vaddr v0, vdata v0, srsrc s[8:15], ssamp s[0:3]
        var instruction = DecodeHarness.Decode(word, 0x00020000, 0xBF810000).Instructions[0];
        var count = instruction.Sources.Count;
        Assert.Equal(Gen5Operand.Scalar(8), instruction.Sources[count - 2]);
        Assert.Equal(8u, Gen5SourceOperands.Width(instruction, count - 2));
        Assert.Equal(samplerRegisters, Gen5SourceOperands.Width(instruction, count - 1));
    }

    [Theory]
    [InlineData(new[] { 0x7E0C6D00u }, false)]              // v_cos_f32 v6, v0
    [InlineData(new[] { 0x7E0C6B00u }, false)]              // v_sin_f32 v6, v0
    [InlineData(new[] { 0x4A0C0100u }, false)]              // v_add_nc_u32 v6, v0, v0
    [InlineData(new[] { 0x500C0100u }, true)]               // v_add_co_ci_u32 v6, vcc, v0, v0, vcc
    [InlineData(new[] { 0x7D880100u }, true)]               // v_cmp_gt_u32 vcc, v0, v0
    [InlineData(new[] { 0x7DA80100u }, false)]              // v_cmpx_gt_u32 v0, v0 writes EXEC
    [InlineData(new[] { 0xD70F1406u, 0x00020100u }, false)] // v_add_co_u32 v6, s[20:21], v0, v0 names its carry
    public void OnlyComparesAndCarriesWriteVccWithoutNamingIt(uint[] words, bool writes) =>
        Assert.Equal(writes, Gen5SourceOperands.WritesVccUnnamed(DecodeHarness.Decode([.. words, 0xBF810000]).Instructions[0]));
}
