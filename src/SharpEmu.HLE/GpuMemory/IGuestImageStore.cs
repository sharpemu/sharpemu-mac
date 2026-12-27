// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE.GpuMemory;

public interface IGuestImageStore
{
    // Returns true when recovery completes, even if a later operation adds a new watch.
    bool MarkCpuWrite(ulong address, ulong size);

    // A managed write of exactly these bytes, not a fault's approximate range. A store
    // that cannot use the difference treats it as a fault.
    bool MarkPreciseCpuWrite(ulong address, ulong size) => MarkCpuWrite(address, size);

    // A managed write that has already landed, reported again for an upload that may have
    // read the bytes before it. Unlike a fault, nothing may be put under these bytes now.
    bool MarkCpuWriteLanded(ulong address, ulong size) => MarkCpuWrite(address, size);

    // Called on the GPU queue before changing a mapping. Unknown stores retain the lifetime barrier.
    bool IsRangeUncached(ulong address, ulong size) => false;

    void Unregister(ulong address, ulong size);

    // Several ranges at once: a store in another process hears of them in one call.
    void Unregister(IReadOnlyList<GuestSpan> ranges)
    {
        foreach (var range in ranges)
        {
            Unregister(range.Address, range.Size);
        }
    }

    // The guest mapped the range (again), before its contents are marked written.
    void NoteMapped(ulong address, ulong size) { }

    // The range holds what the guest mapped there, whatever images over it held. Unlike a store, nothing the GPU wrote has
    // to reach guest memory first: the mapping replaced it.
    bool MarkMapped(ulong address, ulong size) => MarkCpuWrite(address, size);

    // Part of an unmap that was registered (mapped), before Unregister and before its views go away.
    void NoteBackingUnmapped(ulong address, ulong size) { }
}
