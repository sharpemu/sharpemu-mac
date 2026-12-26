// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.HLE;

namespace SharpEmu.Core.Loader;

/// <summary>
/// Some RAGE builds make their renderer configuration once, at initialisation, and take the
/// render-target size from two video-settings getters (width, then height: resolutionFullscreen scaled by the quality
/// table). At that moment the settings hold 3840x2160 whatever the display: the settings file's &lt;resolutionFullscreen&gt;
/// and the display mode replace the size about 0.4 s later, and nothing builds the configuration again. On an HD
/// display the title then renders into 3840x2160 targets laid out for 1920x1080 and presents the top-left quarter of
/// the picture scaled down. The configuration's output mode (from the display) is right; only the render size is not.
/// This replaces the two getter calls with the advertised display's size, as the settings would have answered once
/// they caught up: <c>mov rax, [rdi+0x1E8]; mov [rsi+0x170], rax; call width; mov rdi, r14; mov [rbx+0x134], eax;
/// call height; mov [rbx+0x138], eax</c>, each call becoming <c>mov eax, size</c>. A 3840x2160 display keeps the
/// title's own answer.
/// </summary>
internal static class RageRenderTargetSize
{
    // Null bytes are wildcards (call displacements).
    private static readonly byte?[] Signature =
    [
        0x48, 0x8B, 0x87, 0xE8, 0x01, 0x00, 0x00,
        0x48, 0x89, 0x86, 0x70, 0x01, 0x00, 0x00,
        0xE8, null, null, null, null,
        0x4C, 0x89, 0xF7,
        0x89, 0x83, 0x34, 0x01, 0x00, 0x00,
        0xE8, null, null, null, null,
        0x89, 0x83, 0x38, 0x01, 0x00, 0x00,
    ];

    private const int WidthCall = 14;
    private const int HeightCall = 28;

    internal static void Apply(ICpuMemory memory, IReadOnlyList<EngineResolution.Segment> segments, uint width, uint height)
    {
        if (width == 3840 && height == 2160 || Find(segments) is not { } site)
        {
            return;
        }

        var original = new byte[Signature.Length];
        if (!memory.TryRead(site, original))
        {
            return;
        }

        if (!memory.TryWrite(site, BuildReplacement(original, width, height)))
        {
            EngineResolution.Warn("RAGE", "the code segment refused the write.");
            return;
        }

        EngineResolution.Report("RAGE", "renderer configuration render size", width, height, $"settings getters at 0x{site:X}");
    }

    /// <summary><paramref name="original"/> with both getter calls replaced by <c>mov eax, size</c>.</summary>
    internal static byte[] BuildReplacement(ReadOnlySpan<byte> original, uint width, uint height)
    {
        var bytes = original.ToArray();
        bytes[WidthCall] = 0xB8;
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(WidthCall + 1), width);
        bytes[HeightCall] = 0xB8;
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(HeightCall + 1), height);
        return bytes;
    }

    /// <summary>The address of the sequence when exactly one executable site matches.</summary>
    internal static ulong? Find(IReadOnlyList<EngineResolution.Segment> segments) => Find(segments, Signature);

    /// <summary>The address of <paramref name="signature"/> (null bytes are wildcards) when exactly one executable site matches.</summary>
    internal static ulong? Find(IReadOnlyList<EngineResolution.Segment> segments, byte?[] signature)
    {
        var anchor = signature.TakeWhile(value => value is not null).Select(value => value!.Value).ToArray();
        ulong? found = null;
        foreach (var segment in segments)
        {
            if (!segment.Executable)
            {
                continue;
            }

            var span = segment.Bytes.AsSpan();
            for (var from = 0; from < span.Length;)
            {
                var hit = span[from..].IndexOf(anchor);
                if (hit < 0)
                {
                    break;
                }

                var offset = from + hit;
                if (Matches(span[offset..], signature))
                {
                    if (found is not null)
                    {
                        return null;
                    }

                    found = segment.Start + (ulong)offset;
                }

                from = offset + 1;
            }
        }

        return found;
    }

    private static bool Matches(ReadOnlySpan<byte> code, byte?[] signature)
    {
        if (code.Length < signature.Length)
        {
            return false;
        }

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
