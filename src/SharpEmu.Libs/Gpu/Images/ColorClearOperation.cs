// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Abstractions;

namespace SharpEmu.Libs.Gpu.Images;

public enum ColorClearKind
{
    // The key code names one color; the image is cleared to it.
    Fill,
    // DCC key 0x10: each 256-byte block reads as its first element; the image is filled from guest memory expanded per block.
    BlockFirstElement,
}

public readonly record struct ColorClearOperation(
    uint ImageLayer, ulong MetadataAddress, ulong MetadataSize, byte MetadataCode, GpuClearColor Color,
    ColorClearKind Kind = ColorClearKind.Fill);

public struct UniformMetadataScan(byte expectedCode, ulong expectedBytes)
{
    private ulong _remainingBytes = expectedBytes;
    private bool _rejected = expectedBytes == 0;

    public bool Complete => !_rejected && _remainingBytes == 0;

    public bool Accept(ReadOnlySpan<byte> bytes)
    {
        if (_rejected || bytes.IsEmpty || (ulong)bytes.Length > _remainingBytes ||
            !NativeColorClear.IsUniform(bytes, expectedCode))
        {
            _rejected = true;
            return false;
        }

        _remainingBytes -= (ulong)bytes.Length;
        return true;
    }
}
