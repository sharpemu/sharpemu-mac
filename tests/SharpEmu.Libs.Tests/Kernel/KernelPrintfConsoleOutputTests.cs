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
