// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.VideoOut;

// A presented frame read back for a screenshot or the system menu's paused background (RGBA8, or the HDR target's
// bytes with IsHdr set). Backend-neutral: upstream declares these next to the Vulkan presenter's pause code, which the
// fork keeps in SharpEmu.Gpu.Vulkan; the system UI in this assembly consumes them.
public sealed record CapturedFrame(byte[] Pixels, int Width, int Height, bool IsHdr, float SdrWhiteLevel = 1f);

// The frame the presenter shows instead of the guest's while the system menu holds the game paused.
public sealed record PausedFrame(byte[] Pixels, int Width, int Height, bool IsHdr);
