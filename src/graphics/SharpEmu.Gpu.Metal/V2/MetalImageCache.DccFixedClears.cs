// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Gpu.Metal.V2;

// DCC keys 0x40, 0x80 and 0xC0 clear a surface to zeros and ones of its own format (PackedClearValue.TryDecodeDccColor). A
// surface whose clear is not applied goes on showing what its memory held before, so each refusal is counted and named.
internal sealed partial class MetalImageCache
{
    private long _dccClearsRefused;

    /// <summary>Fixed-colour DCC clears not applied because their value could not be put into the image.</summary>
    public long TakeDccClearsRefused() => Interlocked.Exchange(ref _dccClearsRefused, 0);

    // Why the clear this key names is not applied to a surface of this format; null when it is, or when the key is no
    // fixed colour.
    private static string? FixedDccClearRefusal(GpuFormat format, byte code) =>
        code is not (0x40 or 0x80 or 0xc0) ? null
        : !PackedClearValue.SupportsDccFixedColor(format) ? "its colour is not known in this format"
        : LiveSwitches.DccIntegerClears.Value == 0 && ViewFormatRules.IsIntegerFormat(format)
            ? $"{LiveSwitches.DccIntegerClears.Name} is off"
        : null;

    // The same for an image. A volume is cleared in its texture's own format (ClearImageRange), which would take the largest
    // integer of another format for a colour. Caller holds the lock.
    private string? FixedDccClearRefusalLocked(ResourceSlotIdentifier imageIdentifier, GpuFormat format, byte code) =>
        FixedDccClearRefusal(format, code) is { } refusal ? refusal
        : code is 0x40 or 0x80 or 0xc0 && ViewFormatRules.IsIntegerFormat(format) &&
            _slots.TryGet(imageIdentifier) is { Description.IsVolume: true } image && image.Description.PixelFormat != format
            ? $"the volume it clears is held as {image.Description.PixelFormat}"
        : null;

    private void ReportFixedDccClearRefused(
        in ImageDescription description, GpuFormat format, ulong metadataAddress, byte code, string reason)
    {
        Interlocked.Increment(ref _dccClearsRefused);
        MetalV2Diagnostics.WarnOnce(
            $"dcc-fixed-clear:{format}:{reason}",
            $"A DCC clear is not applied to a {format} surface, which keeps what its memory held: {reason}; " +
            $"key=0x{code:X2} image={AliasImageText(in description)} metadata=0x{metadataAddress:X16}.");
    }
}
