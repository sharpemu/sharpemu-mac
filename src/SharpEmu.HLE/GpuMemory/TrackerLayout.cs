// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Host;

namespace SharpEmu.HLE.GpuMemory;

public static class TrackerLayout
{
    public const ulong PageBytes = HostPage.Bytes;
    public const ulong BlockBytes = 4UL * 1024 * 1024;
    // Every guest address the GPU can be given: the console's application area ends at 0xFC_0000_0000,
    // and on a host that blocks the area's start it ends at GuestMemoryLayout.ShiftedUserAreaEnd
    // (0x16C_0000_0000 at most), so the trackers cover 2 TiB.
    public const int SpaceBits = 41;
    public const ulong SpaceBytes = 1UL << SpaceBits;
    public const int PagesPerBlock = (int)(BlockBytes / PageBytes);
    public const int BlockCount = (int)(SpaceBytes / BlockBytes);
}

public readonly record struct GuestSpan(ulong Address, ulong Size)
{
    public static GuestSpan Empty => default;

    public bool IsValid =>
        Address < TrackerLayout.SpaceBytes && Size <= TrackerLayout.SpaceBytes - Address;

    public ulong End => Address + Size;
}

public enum WriteOrigin
{
    Cpu,
    Gpu,
}
