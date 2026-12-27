// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// One note of use for many images: the textures a bindless heap view names are all in use by every submission that reads
/// the view. Each image that joined (<see cref="MetalImageCache.JoinSharedUse"/>) counts a use noted here as its own
/// (<see cref="MetalCachedImage.LastUseSerial"/>, <see cref="MetalCachedImage.LastAccessTick"/>), and keeps what was noted when
/// it leaves. All of it under the cache lock.
/// </summary>
internal sealed class MetalImageSharedUse
{
    public ulong Serial;
    public ulong Tick;
    public long Timestamp;
}
