// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

/// <summary>
/// printf output as the console's own libc prints it: every expected text here was read from the libc module a game
/// ships, called with the same arguments. Games build file names, keys and ids with these, and size stack buffers
/// for exactly the bytes the console writes.
/// </summary>
[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed class KernelPrintfConsoleOutputTests
{
    private const ulong Base = 0x3_0000_0000;
    private const int MemorySize = 0x4000;
    private const ulong Destination = Base + 0x100;
    private const int DestinationSize = 0x600;
    private const ulong FormatAddress = Base + 0x800;
    private const ulong StringArea = Base + 0xC00;
    private const ulong VaList = Base + 0x2000;
    private const ulong RegisterSave = Base + 0x2100;
    private const ulong OverflowArea = RegisterSave + 176;

    [Theory]
    [InlineData("%.2d", 5L, "05")]
    [InlineData("%.3d", -5L, "-005")]
    [InlineData("%05.3d|", 7L, "  007|")]
    [InlineData("%-6.3d|", 7L, "007   |")]
    [InlineData("%6.3d|", -7L, "  -007|")]
    [InlineData("%.0d|", 0L, "|")]
    [InlineData("%5.0d|", 0L, "     |")]
    [InlineData("%.0d|", 3L, "3|")]
    [InlineData("%+.3d", 5L, "+005")]
    [InlineData("% .3d", 5L, " 005")]
    [InlineData("%.8x", 0xBEEFL, "0000beef")]
    [InlineData("%.4X", 0xABL, "00AB")]
    [InlineData("%.16llx", 0xABL, "00000000000000ab")]
    [InlineData("%#.4x", 0xABL, "0x00ab")]
    [InlineData("%#010x", 0xFFL, "0x000000ff")]
    [InlineData("%#10x|", 0xFFL, "      0xff|")]
    [InlineData("%-#10x|", 0xFFL, "0xff      |")]
    [InlineData("%#x", 0L, "0")]
    [InlineData("%#.0x|", 0L, "|")]
    [InlineData("%#o", 8L, "010")]
    [InlineData("%#o", 0L, "0")]
    [InlineData("%#.0o|", 0L, "0|")]
    [InlineData("%#06o", 8L, "000010")]
    [InlineData("%#.5o", 8L, "00010")]
    [InlineData("%.3u", 7L, "007")]
    [InlineData("%08.3u|", 7L, "     007|")]
    public void IntegerPrecisionIsAMinimumNumberOfDigits(string format, long value, string expected)
    {
        AssertPrints(expected, format, value);
        Assert.Equal(expected, FormatWide(format, value));
    }

    [Theory]
    [InlineData("%.*d", 4L, 5L, "0005")]
    [InlineData("%.*d", -1L, 5L, "5")]
    public void IntegerPrecisionCanBeAnArgument(string format, long precision, long value, string expected) =>
        AssertPrints(expected, format, precision, value);

    [Theory]
    [InlineData("%p", 0x7FFF1234ABCDL, "7fff1234abcd")]
    [InlineData("%p", 0L, "0")]
    [InlineData("%20p|", 0xABCL, "                 abc|")]
    [InlineData("%-20p|", 0xABCL, "abc                 |")]
    [InlineData("%016p", 0xABCL, "0000000000000abc")]
    [InlineData("0x%p", 0xABCL, "0xabc")]
    public void PointersAreBareLowerCaseHex(string format, long value, string expected)
    {
        AssertPrints(expected, format, value);
        Assert.Equal(expected, FormatWide(format, value));
    }

    [Theory]
    [InlineData("%f", 1.5, "1.500000")]
    [InlineData("%f", 3.14159265358979, "3.141593")]
    [InlineData("%f", 0.0, "0.000000")]
    [InlineData("%f", -0.0, "-0.000000")]
    [InlineData("%lf", 1.5, "1.500000")]
    [InlineData("%F", 1.5, "1.500000")]
    [InlineData("%.0f", 0.5, "1")]
    [InlineData("%.0f", 1.5, "2")]
    [InlineData("%.0f", 2.5, "3")]
    [InlineData("%.2f", 0.125, "0.13")]
    [InlineData("%.2f", 0.375, "0.38")]
    [InlineData("%.1f", 0.25, "0.3")]
    [InlineData("%.1f", 0.35, "0.3")]
    [InlineData("%.2f", 2.675, "2.67")]
    [InlineData("%.3f", 1e-10, "0.000")]
    [InlineData("%.20f", 0.1, "0.10000000000000000555")]
    [InlineData("%+f", -0.0, "-0.000000")]
    [InlineData("%+f", 0.0, "+0.000000")]
    [InlineData("% f", 1.0, " 1.000000")]
    [InlineData("%010.2f|", -3.5, "-000003.50|")]
    [InlineData("%+010.2f|", 3.5, "+000003.50|")]
    [InlineData("%-10.2f|", 3.5, "3.50      |")]
    [InlineData("%#.0f", 3.0, "3.")]
    [InlineData("%.0f", 3.0, "3")]
    [InlineData("%e", 1.5, "1.500000e+00")]
    [InlineData("%e", 0.0, "0.000000e+00")]
    [InlineData("%E", 1.5e-7, "1.500000E-07")]
    [InlineData("%.0e", 15.0, "2e+01")]
    [InlineData("%.0e", 25.0, "3e+01")]
    [InlineData("%#.0e", 15.0, "2.e+01")]
    [InlineData("%.2e", 1.5e100, "1.50e+100")]
    [InlineData("%.2e", 1.5e-300, "1.50e-300")]
    [InlineData("%012.2e|", -1.5, "-0001.50e+00|")]
    [InlineData("%g", 100000.0, "100000")]
    [InlineData("%g", 1000000.0, "1e+06")]
    [InlineData("%g", 123456789.0, "1.23457e+08")]
    [InlineData("%g", 0.0001, "0.0001")]
    [InlineData("%g", 0.00001, "1e-05")]
    [InlineData("%g", 0.1, "0.1")]
    [InlineData("%g", 3.14159265358979, "3.14159")]
    [InlineData("%g", 0.0, "0")]
    [InlineData("%g", -0.0, "-0")]
    [InlineData("%g", 999999.5, "1e+06")]
    [InlineData("%G", 1e-10, "1E-10")]
    [InlineData("%.0g", 1234.0, "1e+03")]
    [InlineData("%.3g", 1234.0, "1.23e+03")]
    [InlineData("%.10g", 1234.5678, "1234.5678")]
    [InlineData("%.15g", 0.1, "0.1")]
    [InlineData("%.17g", 0.1, "0.10000000000000001")]
    [InlineData("%.9g", (double)0.1f, "0.100000001")]
    [InlineData("%08g|", 1.5, "000001.5|")]
    [InlineData("%#g", 1.5, "1.50000")]
    [InlineData("%#g", 0.0, "0.00000")]
    [InlineData("%#.3g", 100.0, "100.")]
    [InlineData("%f", double.PositiveInfinity, "inf")]
    [InlineData("%.1f", double.NegativeInfinity, "-inf")]
    [InlineData("%F", double.PositiveInfinity, "INF")]
    [InlineData("%+g", double.PositiveInfinity, "+inf")]
    [InlineData("%08f|", double.NegativeInfinity, "    -inf|")]
    public void FloatsFollowTheConsoleLibc(string format, double value, string expected)
    {
        AssertPrints(expected, format, value);
        Assert.Equal(expected, FormatWide(format, value));
    }

    [Theory]
    [InlineData("%f", false, "nan")]
    [InlineData("%f", true, "-nan")]
    [InlineData("%E", false, "NAN")]
    [InlineData("%+f", false, "+nan")]
    [InlineData("%08f|", false, "     nan|")]
    public void NotANumberKeepsItsSign(string format, bool negative, string expected)
    {
        var bits = 0x7FF8_0000_0000_0000UL | (negative ? 1UL << 63 : 0);
        AssertPrints(expected, format, BitConverter.UInt64BitsToDouble(bits));
    }

    [Theory]
    [InlineData("%.2s", "caf\u00C3\u00A9", "ca")]
    [InlineData("%.4s", "caf\u00C3\u00A9", "caf\u00C3")]
    [InlineData("%6s|", "caf\u00C3\u00A9", " caf\u00C3\u00A9|")]
    [InlineData("%s", "\u00FF\u00FE", "\u00FF\u00FE")]
    [InlineData("\u00FF%s\u0080", "a", "\u00FFa\u0080")]
    [InlineData("%10s|", null, "    (null)|")]
    [InlineData("%-10s|", null, "(null)    |")]
    [InlineData("%.3s|", null, "(null)|")]
    public void NarrowStringsAreCountedInBytes(string format, string? text, string expected) =>
        AssertPrints(expected, format, text is null ? (object)0L : Latin1(text));

    [Theory]
    [InlineData("%ls", "caf\u00E9", "caf\u00C3\u00A9")]
    [InlineData("%S", "ab\u00E9", "ab\u00C3\u00A9")]
    [InlineData("%.4ls|", "caf\u00E9", "caf|")]
    [InlineData("%.5ls|", "caf\u00E9", "caf\u00C3\u00A9|")]
    [InlineData("%6ls|", "caf\u00E9", " caf\u00C3\u00A9|")]
    [InlineData("%ls", "\u65E5", "\u00E6\u0097\u00A5")]
    public void WideStringsInNarrowOutputAreCountedInBytes(string format, string text, string expected) =>
        AssertPrints(expected, format, new Wide(text));

    [Fact]
    public void OneCharacterPrintsOneByte()
    {
        AssertPrints("\u00E9", "%c", 0xE9L);
        AssertPrints("a\u00E9b", "a%cb", 0xE9L);
        AssertPrints("\u00C3\u00A9", "%lc", 0xE9L);
    }

    [Fact]
    public void TheByteCountSoFarCountsBytes()
    {
        var count = Base + 0x3000;
        var (context, _) = Prepare(Encoding.UTF8.GetBytes("caf\u00E9%n"), [(long)count]);
        KernelMemoryCompatExports.Vsnprintf(context);
        Assert.True(context.TryReadInt32(count, out var written));
        Assert.Equal(5, written);
    }

    // vsprintf has no size: what it writes past the console's length lands on the caller's stack.
    [Fact]
    public void VsprintfWritesTheConsolesNumberOfBytes()
    {
        var (context, memory) = Prepare(Encoding.ASCII.GetBytes("%.4s"), [Latin1("\u00FF\u00FF\u00FF\u00FF\u00FF")]);
        context[CpuRegister.Rsi] = FormatAddress;
        context[CpuRegister.Rdx] = VaList;
        Assert.Equal(0, KernelMemoryCompatExports.Vsprintf(context));
        Assert.Equal(4UL, context[CpuRegister.Rax]);
        var written = new byte[6];
        Assert.True(memory.TryRead(Destination, written));
        Assert.Equal(new byte[] { 0xFF, 0xFF, 0xFF, 0xFF, 0, 0xAA }, written);
    }

    // A string with a precision needs no terminator, so the bytes after it may not be mapped.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AStringWithAPrecisionIsNotReadPastIt(bool wide)
    {
        const ulong end = Base + MemorySize;
        var text = wide ? Encoding.Unicode.GetBytes("abcd") : Encoding.ASCII.GetBytes("abcd");
        var (context, memory) = Prepare(Encoding.ASCII.GetBytes(wide ? "[%.*ls]" : "[%.*s]"), [4L, (long)(end - (ulong)text.Length)]);
        Assert.True(memory.TryWrite(end - (ulong)text.Length, text));
        KernelMemoryCompatExports.Vsnprintf(context);
        Assert.Equal("[abcd]", ReadOutput(context, memory));
    }

    private static string Print(string format, params object[] arguments)
    {
        var (context, memory) = Prepare(Encoding.Latin1.GetBytes(format), arguments);
        Assert.Equal(0, KernelMemoryCompatExports.Vsnprintf(context));
        return ReadOutput(context, memory);
    }

    // Both formatters: the allocation-free one takes the simple formats, the general one everything.
    private static void AssertPrints(string expected, string format, params object[] arguments)
    {
        Assert.Equal(expected, Print(format, arguments));
        KernelMemoryCompatExports.DisablePrintfFastPath = true;
        try
        {
            Assert.Equal(expected, Print(format, arguments));
        }
        finally
        {
            KernelMemoryCompatExports.DisablePrintfFastPath = false;
        }
    }

    private static string FormatWide(string format, params object[] arguments)
    {
        var (context, memory) = Prepare(Encoding.Unicode.GetBytes(format + "\0"), arguments);
        Assert.Equal(0, KernelMemoryCompatExports.Vswprintf(context));
        var text = new byte[checked((int)context[CpuRegister.Rax]) * 2];
        Assert.True(memory.TryRead(Destination, text));
        return Encoding.Unicode.GetString(text);
    }

    // One char per output byte.
    private static string ReadOutput(CpuContext context, FakeCpuMemory memory)
    {
        var text = new byte[checked((int)context[CpuRegister.Rax]) + 1];
        Assert.True(memory.TryRead(Destination, text));
        Assert.Equal(0, text[^1]);
        return Encoding.Latin1.GetString(text, 0, text.Length - 1);
    }

    private sealed record Wide(string Text);

    private static byte[] Latin1(string text) => Encoding.Latin1.GetBytes(text + "\0");

    private static (CpuContext Context, FakeCpuMemory Memory) Prepare(byte[] format, object[] arguments)
    {
        var memory = new FakeCpuMemory(Base, MemorySize);
        var context = new CpuContext(memory, Generation.Gen5);
        Assert.True(memory.TryWrite(Destination, Enumerable.Repeat((byte)0xAA, DestinationSize).ToArray()));
        Assert.True(memory.TryWrite(FormatAddress, [.. format, 0]));

        Assert.True(context.TryWriteUInt64(VaList, 48UL << 32));
        Assert.True(context.TryWriteUInt64(VaList + 8, OverflowArea));
        Assert.True(context.TryWriteUInt64(VaList + 16, RegisterSave));
        var general = RegisterSave;
        var floating = RegisterSave + 48;
        var text = StringArea;
        foreach (var argument in arguments)
        {
            switch (argument)
            {
                case long number:
                    Assert.True(context.TryWriteUInt64(general, unchecked((ulong)number)));
                    general += 8;
                    break;
                case double number:
                    Assert.True(context.TryWriteUInt64(floating, BitConverter.DoubleToUInt64Bits(number)));
                    floating += 16;
                    break;
                case byte[] or Wide:
                    var bytes = argument as byte[] ?? Encoding.Unicode.GetBytes(((Wide)argument).Text + "\0");
                    Assert.True(memory.TryWrite(text, bytes));
                    Assert.True(context.TryWriteUInt64(general, text));
                    general += 8;
                    text += 0x100;
                    break;
                default:
                    throw new InvalidOperationException(Convert.ToString(argument, CultureInfo.InvariantCulture));
            }
        }

        context[CpuRegister.Rdi] = Destination;
        context[CpuRegister.Rsi] = DestinationSize;
        context[CpuRegister.Rdx] = FormatAddress;
        context[CpuRegister.Rcx] = VaList;
        return (context, memory);
    }
}
