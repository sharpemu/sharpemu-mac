// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Core.Loader;
using Xunit;

namespace SharpEmu.Libs.Tests.Loader;

public sealed class RageInterfaceScaleTests
{
    private const ulong CodeBase = 0x800000000UL;
    private const ulong DataBase = 0x80A000000UL;
    private const int WidthGetter = 0x100;
    private const int HeightGetter = 0x110;
    private const int SizeGetter = 0x140;
    private const int Screen = 0x200;
    private const int Scale = 0x300;
    private const int Picture = 0x380;
    private const int Table = 0x48;

    private static (byte[] Code, byte[] Data) Build()
    {
        var code = Enumerable.Repeat((byte)0xCC, 0x400).ToArray();
        byte[] getter = [0x8B, 0x05, 1, 2, 3, 4, 0xC3];
        getter.CopyTo(code, WidthGetter);
        getter.CopyTo(code, HeightGetter);
        new byte[] { 0x8B, 0x05, 1, 2, 3, 4, 0x89, 0x06, 0x8B, 0x05, 5, 6, 7, 8, 0x89, 0x02, 0xC3 }.CopyTo(code, SizeGetter);
        new byte[]
        {
            0x49, 0x8B, 0x06, 0x48, 0x8D, 0x15, 0, 0, 0, 0, 0x48, 0x8B, 0x48, 0x28, 0x48, 0x39, 0xD1,
            0x0F, 0x85, 9, 9, 0, 0, 0x44, 0x8B, 0x2D, 9, 9, 9, 9, 0x48, 0x8B, 0x40, 0x30, 0x48, 0x8D, 0x0D, 0, 0, 0, 0,
            0x48, 0x39, 0xC8, 0x0F, 0x85, 9, 9, 0, 0, 0x8B, 0x05, 9, 9, 9, 9,
        }.CopyTo(code, Screen);
        BinaryPrimitives.WriteInt32LittleEndian(code.AsSpan(Screen + 6), WidthGetter - (Screen + 10));
        BinaryPrimitives.WriteInt32LittleEndian(code.AsSpan(Screen + 37), HeightGetter - (Screen + 41));
        new byte[]
        {
            0xC4, 0xE2, 0x79, 0x18, 0x05, 9, 9, 9, 9, 0xC4, 0xE2, 0x79, 0x58, 0x2D, 9, 9, 9, 9, 0xC5, 0xD9, 0xEF, 0xE4,
            0x48, 0x8B, 0x03, 0x48, 0x89, 0x45, 0xF0, 0xC5, 0xF8, 0x13, 0x87, 0x08, 0x01, 0x00, 0x00,
        }.CopyTo(code, Scale);

        // A full-screen picture: the same comparisons and reads, then the check of the size it read.
        new byte[]
        {
            0x4C, 0x8B, 0x3B, 0x48, 0x8D, 0x15, 0, 0, 0, 0, 0x48, 0x8B, 0x48, 0x28, 0x48, 0x39, 0xD1, 0x0F, 0x85, 9, 9, 0, 0,
            0x44, 0x8B, 0x35, 9, 9, 9, 9, 0x48, 0x8B, 0x40, 0x30, 0x4C, 0x8D, 0x25, 0, 0, 0, 0, 0x4C, 0x39, 0xE0,
            0x0F, 0x85, 9, 9, 0, 0, 0x8B, 0x05, 9, 9, 9, 9, 0x45, 0x85, 0xF6, 0x0F, 0x9F, 0xC1, 0x85, 0xC0, 0x0F, 0x9F, 0xC2, 0x84, 0xD1,
        }.CopyTo(code, Picture);
        BinaryPrimitives.WriteInt32LittleEndian(code.AsSpan(Picture + 6), WidthGetter - (Picture + 10));
        BinaryPrimitives.WriteInt32LittleEndian(code.AsSpan(Picture + 37), HeightGetter - (Picture + 41));

        var data = new byte[0x100];
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(Table), CodeBase + WidthGetter);
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(Table + 8), CodeBase + HeightGetter);
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(Table + 16), CodeBase + SizeGetter);
        return (code, data);
    }

    private static IReadOnlyList<RageInterfaceScale.Write>? Plan((byte[] Code, byte[] Data) image, uint width, uint height) =>
        RageInterfaceScale.Plan(
            [new(CodeBase, image.Code, Executable: true), new(DataBase, image.Data, Executable: false)], width, height);

    [Theory]
    [InlineData(1920u, 1080u, 0.5f)]
    [InlineData(2560u, 1440u, 1440f / 2160f)]
    [InlineData(1280u, 720u, 720f / 2160f)]
    public void TheInterfaceIsLaidOutAtItsAuthoredSizeAndScaledToTheDisplay(uint width, uint height, float scale)
    {
        var (code, data) = Build();
        var before = (byte[])code.Clone();
        var writes = Plan((code, data), width, height);
        Assert.NotNull(writes);
        foreach (var write in writes)
        {
            var inData = write.Address >= DataBase;
            write.Bytes.CopyTo(inData ? data : code, (int)(write.Address - (inData ? DataBase : CodeBase)));
        }

        // The table's getters answer the authored size, from the padding; the old ones are as they were.
        var widthGetter = (int)(BinaryPrimitives.ReadUInt64LittleEndian(data.AsSpan(Table)) - CodeBase);
        var heightGetter = (int)(BinaryPrimitives.ReadUInt64LittleEndian(data.AsSpan(Table + 8)) - CodeBase);
        Assert.Equal(new byte[] { 0xB8, 0x00, 0x0F, 0x00, 0x00, 0xC3 }, code[widthGetter..(widthGetter + 6)]);
        Assert.Equal(new byte[] { 0xB8, 0x70, 0x08, 0x00, 0x00, 0xC3 }, code[heightGetter..(heightGetter + 6)]);
        Assert.Equal(before[WidthGetter..(WidthGetter + 7)], code[WidthGetter..(WidthGetter + 7)]);
        Assert.Equal(before[HeightGetter..(HeightGetter + 7)], code[HeightGetter..(HeightGetter + 7)]);
        Assert.Equal(CodeBase + SizeGetter, BinaryPrimitives.ReadUInt64LittleEndian(data.AsSpan(Table + 16)));
        Assert.Equal(
            new byte[] { 0xB8, 0x00, 0x0F, 0x00, 0x00, 0x90, 0x89, 0x06, 0xB8, 0x70, 0x08, 0x00, 0x00, 0x90, 0x89, 0x02, 0xC3 },
            code[SizeGetter..(SizeGetter + 17)]);

        // The layer's scale is read from the new constant.
        var constant = Scale + 9 + BinaryPrimitives.ReadInt32LittleEndian(code.AsSpan(Scale + 5));
        Assert.Equal(0, constant % 4);
        Assert.Equal(scale, BinaryPrimitives.ReadSingleLittleEndian(code.AsSpan(constant)));
        Assert.Equal(before[(Scale + 9)..(Picture + 6)], code[(Scale + 9)..(Picture + 6)]);
        Assert.Equal(before[Screen..Scale], code[Screen..Scale]);

        // A full-screen picture recognises the new getters, so it goes on to read the display's own size in place.
        Assert.Equal(widthGetter, Picture + 10 + BinaryPrimitives.ReadInt32LittleEndian(code.AsSpan(Picture + 6)));
        Assert.Equal(heightGetter, Picture + 41 + BinaryPrimitives.ReadInt32LittleEndian(code.AsSpan(Picture + 37)));
        Assert.Equal(before[(Picture + 41)..], code[(Picture + 41)..]);
    }

    [Fact]
    public void NothingIsWrittenOnTheAuthoredDisplayOrWhenAPartIsMissing()
    {
        Assert.Null(Plan(Build(), 3840, 2160));

        foreach (var at in new[] { WidthGetter + 6, HeightGetter + 12, SizeGetter + 7, SizeGetter + 21, Screen + 13, Scale + 33, Picture + 35 })
        {
            var image = Build();
            image.Code[at] ^= 0x10;
            Assert.Null(Plan(image, 1920, 1080));
        }

        var noTable = Build();
        noTable.Data[Table + 8] ^= 0x10;
        Assert.Null(Plan(noTable, 1920, 1080));

        var twoTables = Build();
        twoTables.Data.AsSpan(Table, 16).CopyTo(twoTables.Data.AsSpan(0x90));
        Assert.Null(Plan(twoTables, 1920, 1080));
    }
}
