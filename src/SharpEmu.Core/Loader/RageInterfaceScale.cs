// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.HLE;

namespace SharpEmu.Core.Loader;

/// <summary>
/// Some RAGE builds author their whole interface in the pixels of a 3840x2160 screen: a screen layer is laid out over the
/// size the interface's screen object answers, and its layout scale is the constant 1. On a smaller display every text,
/// prompt and map is then drawn at its 3840x2160 size (twice too large at 1920x1080), over a layout area too small for it.
/// This lays the interface out over 3840x2160 and gives the layers the scale <c>display height / 2160</c>, which is
/// what a 3840x2160 display shows, scaled down. The renderer reads the display's size elsewhere and is not touched.
/// <para>The screen object is a table of functions: width at +0x28, height at +0x30, both at +0x38. Callers compare the
/// first two with the known getters and then read the size in place, so the table gets new getters (in the padding behind
/// the old ones) instead of the old ones getting new code.</para>
/// <para>Full-screen pictures (the loading screens) are drawn over the display itself, outside the scaled layers: they ask
/// the same object and must get the display's size. Those callers compare with the new getters instead, which sends them
/// on to the size they read in place.</para>
/// <para>Everything is recognised first and written only when all of it is there; a 3840x2160 display keeps the title's own
/// answers.</para>
/// </summary>
internal static class RageInterfaceScale
{
    internal const uint AuthoredWidth = 3840;
    internal const uint AuthoredHeight = 2160;

    // vbroadcastss xmm0, [one]; vbroadcastss xmm5, [..]; vpxor xmm4, xmm4, xmm4; mov rax, [rbx]; mov [rbp-0x10], rax;
    // vmovlps [rdi+0x108], xmm0: a layer's measure sets its layout scale. Null bytes are wildcards.
    private static readonly byte?[] ScaleSignature =
    [
        0xC4, 0xE2, 0x79, 0x18, 0x05, null, null, null, null,
        0xC4, 0xE2, 0x79, 0x58, 0x2D, null, null, null, null,
        0xC5, 0xD9, 0xEF, 0xE4, 0x48, 0x8B, 0x03, 0x48, 0x89, 0x45, 0xF0,
        0xC5, 0xF8, 0x13, 0x87, 0x08, 0x01, 0x00, 0x00,
    ];

    private const int ScaleDisplacement = 5;

    // mov rax, [r14]; lea rdx, [width getter]; mov rcx, [rax+0x28]; cmp rcx, rdx; jne; mov r13d, [width];
    // mov rax, [rax+0x30]; lea rcx, [height getter]; cmp rax, rcx; jne; mov eax, [height]: the layout of the layers.
    private static readonly byte?[] ScreenSignature =
    [
        0x49, 0x8B, 0x06, 0x48, 0x8D, 0x15, null, null, null, null, 0x48, 0x8B, 0x48, 0x28, 0x48, 0x39, 0xD1,
        0x0F, 0x85, null, null, null, null, 0x44, 0x8B, 0x2D, null, null, null, null,
        0x48, 0x8B, 0x40, 0x30, 0x48, 0x8D, 0x0D, null, null, null, null, 0x48, 0x39, 0xC8,
        0x0F, 0x85, null, null, null, null, 0x8B, 0x05, null, null, null, null,
    ];

    private const int WidthGetterDisplacement = 6;
    private const int HeightGetterDisplacement = 37;

    // mov eax, [size]; ret, then padding up to the next function.
    private const int GetterLength = 7;
    private const int GetterStub = 8;
    private const int GetterSlot = 16;

    // mov eax, [width]; mov [rsi], eax; mov eax, [height]; mov [rdx], eax; ret, then padding.
    private static readonly byte?[] SizeSignature =
    [
        0x8B, 0x05, null, null, null, null, 0x89, 0x06, 0x8B, 0x05, null, null, null, null, 0x89, 0x02, 0xC3,
        0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
    ];

    // setg cl; test eax, eax; setg dl: a picture's caller checks the size it read (3840x2160 when there is none).
    private static readonly byte[] PictureSizeCheck = [0x0F, 0x9F, 0xC1, 0x85, 0xC0, 0x0F, 0x9F, 0xC2];

    // From the first comparison to that check, both reads included.
    private const int PictureWindow = 0x70;

    private const int SizeWidthLoad = 0;
    private const int SizeHeightLoad = 8;
    private const int ScaleConstant = 20;

    internal readonly record struct Write(ulong Address, byte[] Bytes);

    internal static void Apply(ICpuMemory memory, IReadOnlyList<EngineResolution.Segment> segments, uint width, uint height)
    {
        if (Plan(segments, width, height) is not { } writes)
        {
            return;
        }

        foreach (var write in writes)
        {
            if (!memory.TryWrite(write.Address, write.Bytes))
            {
                EngineResolution.Warn("RAGE", $"the interface scale was only partly written (0x{write.Address:X}).");
                return;
            }
        }

        EngineResolution.Report("RAGE", "interface laid out at 3840x2160 and scaled", width, height,
            $"layer scale at 0x{writes[^1].Address:X}");
    }

    /// <summary>Every byte to change, or null when the display is the authored one or any part is not recognised.</summary>
    internal static IReadOnlyList<Write>? Plan(IReadOnlyList<EngineResolution.Segment> segments, uint width, uint height)
    {
        if (height == 0 || height >= AuthoredHeight || width >= AuthoredWidth ||
            RageRenderTargetSize.Find(segments, ScaleSignature) is not { } scale ||
            RageRenderTargetSize.Find(segments, ScreenSignature) is not { } screen)
        {
            return null;
        }

        if (Target(segments, screen + WidthGetterDisplacement) is not { } widthGetter ||
            Target(segments, screen + HeightGetterDisplacement) is not { } heightGetter ||
            !IsPaddedGetter(segments, widthGetter) || !IsPaddedGetter(segments, heightGetter) ||
            FindTable(segments, widthGetter, heightGetter) is not { } table ||
            Read(segments, table + 16, 8) is not { } sizeSlot)
        {
            return null;
        }

        var sizeGetter = BinaryPrimitives.ReadUInt64LittleEndian(sizeSlot);
        if (Read(segments, sizeGetter, SizeSignature.Length) is not { } size || !Matches(size, SizeSignature))
        {
            return null;
        }

        // The scale's constant goes behind the size getter, on four bytes of padding.
        var constant = sizeGetter + ScaleConstant;
        var factor = new byte[4];
        BinaryPrimitives.WriteSingleLittleEndian(factor, height / (float)AuthoredHeight);
        var toConstant = new byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(
            toConstant, checked((int)((long)constant - (long)(scale + ScaleDisplacement + 4))));

        var pictures = new List<Write>();
        var widths = Retarget(segments, widthGetter, pictures);
        if (Retarget(segments, heightGetter, pictures) != widths)
        {
            return null;
        }

        return
        [
            new Write(widthGetter + GetterStub, [.. MoveToEax(AuthoredWidth), 0xC3]),
            new Write(heightGetter + GetterStub, [.. MoveToEax(AuthoredHeight), 0xC3]),
            new Write(sizeGetter + SizeWidthLoad, [.. MoveToEax(AuthoredWidth), 0x90]),
            new Write(sizeGetter + SizeHeightLoad, [.. MoveToEax(AuthoredHeight), 0x90]),
            new Write(constant, factor),
            .. pictures,
            new Write(table, BitConverter.GetBytes(widthGetter + GetterStub)),
            new Write(table + 8, BitConverter.GetBytes(heightGetter + GetterStub)),
            new Write(scale + ScaleDisplacement, toConstant),
        ];
    }

    // Every `lea r64, [getter]` of a full-screen picture's caller, pointed at the new getter; returns how many.
    private static int Retarget(IReadOnlyList<EngineResolution.Segment> segments, ulong getter, List<Write> writes)
    {
        var count = 0;
        foreach (var segment in segments)
        {
            if (!segment.Executable)
            {
                continue;
            }

            var code = segment.Bytes.AsSpan();
            for (var at = 1; at + 6 <= code.Length; at++)
            {
                var hit = code[at..].IndexOf((byte)0x8D);
                if (hit < 0 || (at += hit) + 6 > code.Length)
                {
                    break;
                }

                // REX.W (R), lea, modrm = [rip+disp32].
                if (code[at - 1] is not (0x48 or 0x4C) || (code[at + 1] & 0xC7) != 0x05)
                {
                    continue;
                }

                var displacement = BinaryPrimitives.ReadInt32LittleEndian(code[(at + 2)..]);
                if (segment.Start + (ulong)(at + 6) + (ulong)(long)displacement != getter ||
                    code.Slice(at, Math.Min(PictureWindow, code.Length - at)).IndexOf(PictureSizeCheck) < 0)
                {
                    continue;
                }

                writes.Add(new Write(segment.Start + (ulong)(at + 2), BitConverter.GetBytes(displacement + GetterStub)));
                count++;
            }
        }

        return count;
    }

    private static byte[] MoveToEax(uint value)
    {
        var bytes = new byte[5];
        bytes[0] = 0xB8;
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(1), value);
        return bytes;
    }

    // The address a 32-bit displacement at the end of an instruction reaches.
    internal static ulong? Target(IReadOnlyList<EngineResolution.Segment> segments, ulong displacement) =>
        Read(segments, displacement, 4) is { } bytes
            ? displacement + 4 + (ulong)(long)BinaryPrimitives.ReadInt32LittleEndian(bytes)
            : null;

    private static bool IsPaddedGetter(IReadOnlyList<EngineResolution.Segment> segments, ulong address) =>
        Read(segments, address, GetterSlot) is { } code && code[0] == 0x8B && code[1] == 0x05 && code[6] == 0xC3 &&
        code.AsSpan(GetterLength).IndexOfAnyExcept((byte)0xCC) < 0;

    // The one place in the data that holds both getters side by side: the screen object's table.
    private static ulong? FindTable(IReadOnlyList<EngineResolution.Segment> segments, ulong widthGetter, ulong heightGetter)
    {
        var pair = new byte[16];
        BinaryPrimitives.WriteUInt64LittleEndian(pair, widthGetter);
        BinaryPrimitives.WriteUInt64LittleEndian(pair.AsSpan(8), heightGetter);
        ulong? found = null;
        foreach (var segment in segments)
        {
            if (segment.Executable)
            {
                continue;
            }

            for (var from = 0; from < segment.Bytes.Length;)
            {
                var hit = segment.Bytes.AsSpan(from).IndexOf(pair);
                if (hit < 0)
                {
                    break;
                }

                if (found is not null)
                {
                    return null;
                }

                found = segment.Start + (ulong)(from + hit);
                from += hit + 1;
            }
        }

        return found;
    }

    internal static byte[]? Read(IReadOnlyList<EngineResolution.Segment> segments, ulong address, int length)
    {
        foreach (var segment in segments)
        {
            if (address >= segment.Start && address - segment.Start + (ulong)length <= (ulong)segment.Bytes.Length)
            {
                return segment.Bytes.AsSpan((int)(address - segment.Start), length).ToArray();
            }
        }

        return null;
    }

    private static bool Matches(ReadOnlySpan<byte> code, byte?[] signature)
    {
        for (var index = 0; index < signature.Length; index++)
        {
            if (signature[index] is { } expected && code[index] != expected)
            {
                return false;
            }
        }

        return true;
    }
}
