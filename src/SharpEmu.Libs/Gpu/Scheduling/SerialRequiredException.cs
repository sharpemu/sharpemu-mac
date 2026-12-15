// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Gpu.Scheduling;

// Thrown by a recording thread when an item needs a cache mutation only the render thread may make in
// stream order; the slice ends before the item and the render thread records it itself.
// restAfter: a non-resumable stop names the tick of the writer it waits for, so the command thread can rest the stopped
// slice until that tick retires instead of retrying it (upstream 6b422f250, used by the Vulkan presenter's slices).
internal sealed class SerialRequiredException(string reason, bool resumable = false, long restAfter = 0) : Exception(reason)
{
    public bool Resumable => resumable;

    public long RestAfter => restAfter;
}
