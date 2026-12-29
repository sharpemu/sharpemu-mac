// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.GuestMemory;

namespace SharpEmu.Gpu.Metal.V2;

// The Metal answer to GuestBackingDiscardGuard: a window over the backing bytes that a submission not yet completed
// uses (its LastUsedSerial: a binding resolved through it, or the device-address windows an encoder named), or a window a
// cut replaced whose buffer waits for a submission still running, or a guest view over them (one the unmap that comes ahead
// of the release has dropped included), may still be read by the GPU, so those chunks must not
// be emptied yet. One title's page faults (kIOGPUCommandBufferCallbackErrorPageFault, compute 0x9DA57B4C) lost
// whole command buffers, and the work after them read the garbage they left.
internal sealed partial class MetalGuestMemory
{
    private Func<ulong, ulong, ulong, bool>? _discardGuard;

    private void RegisterDiscardGuard()
    {
        _discardGuard = (aliasBase, offset, size) => aliasBase == (ulong)_aliasBase && GpuMayReadBacking(offset, size);
        GuestBackingDiscardGuard.GpuMayRead = _discardGuard;
    }

    private void UnregisterDiscardGuard()
    {
        if (_discardGuard is not null && ReferenceEquals(GuestBackingDiscardGuard.GpuMayRead, _discardGuard))
        {
            GuestBackingDiscardGuard.GpuMayRead = null;
        }
    }

    // Whether pending GPU work may read backing bytes [offset, offset + size). Asked on the thread that frees guest memory,
    // which may hold locks the worker waits on: the window lock is only tried, and a range it cannot look at counts as read.
    internal bool GpuMayReadBacking(ulong offset, ulong size)
    {
        if (_disposed || size == 0)
        {
            return false;
        }

        var end = size > ulong.MaxValue - offset ? ulong.MaxValue : offset + size;
        if (!Monitor.TryEnter(_windowLock, 50))
        {
            return true;
        }

        try
        {
            var completed = Volatile.Read(ref _completedSerial);
            foreach (var window in _partition.Windows)
            {
                if (window.Start >= end)
                {
                    break;
                }

                if (window.End > offset && window.Buffer != 0 && window.LastUsedSerial > completed)
                {
                    return true;
                }
            }

            foreach (var (window, serial) in _retired)
            {
                if (serial > completed && window.Start < end && offset < window.End)
                {
                    return true;
                }
            }
        }
        finally
        {
            Monitor.Exit(_windowLock);
        }

        return GpuMayReadThroughView(offset, end);
    }
}
