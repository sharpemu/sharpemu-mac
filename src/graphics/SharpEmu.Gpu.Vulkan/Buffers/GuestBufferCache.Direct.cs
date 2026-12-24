// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.Libs.VideoOut;
using SharpEmu.Gpu.Vulkan;
using SharpEmu.Gpu.Vulkan.Images;
using SharpEmu.Gpu.Vulkan.Pipelines;
using SharpEmu.Gpu.Vulkan.Scheduling;

namespace SharpEmu.Gpu.Vulkan.Buffers;

public sealed unsafe partial class GuestBufferCache
{
    internal long WrittenRangeMarks { get; private set; }

    internal long CpuModificationEpoch(ulong guestAddress, ulong size) => _tracker.CpuModificationEpoch(guestAddress, size);

    internal void TouchHeldBuffer(ResourceSlotIdentifier identifier)
    {
        if (_registry.TryGetRegisteredBuffer(identifier) is not null) TouchBuffer(identifier);
    }
}
