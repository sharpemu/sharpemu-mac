// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Gpu.Metal.V2;

// What a written storage buffer is recorded as. A program that only stores at constant offsets of it writes those bytes and
// no others (FixedBufferStores), so only they are recorded: a host read of another word of the same record does not wait, and
// bytes the command processor wrote there just before stay known. A title builds structures behind a 256-byte header this way,
// a dozen programs one after the other: each one stores its words of the header, and the V#s of the next lie in the rest.
// SHARPEMU_METAL_V2_FIXED_STORE_RECORDS=0 records the whole buffer.
internal sealed partial class MetalRenderHost
{
    private long _fixedStoreBuffers, _fixedStoreRuns, _fixedStoreRefused;

    private void NoteStorageBufferWrite(MetalStageBindings stage, int index, in BufferDescriptorWords descriptor, ulong size, in MetalGuestRange range)
    {
        var hash = stage.Program.Hash;
        _gpuWrites.Writer = hash;
        if (LiveSwitches.FixedStoreRecords.Value != 0 && stage.Program.FixedStores?[index] is { } runs)
        {
            // A copy kernel's destination is recorded by the one write it is armed for.
            if (!_copyArmed && _armedKernelCopyCheck is null && StoresOnly(runs, in descriptor, size, _guestMemory.IsInPlace(range)))
            {
                foreach (var run in runs)
                {
                    NoteGuestMemoryWrite(descriptor.Address + run.Offset, run.Size, MetalGpuWriteOrigin.StorageBuffer);
                    NoteWriteProvenance(descriptor.Address + run.Offset, run.Size, hash, 0);
                }

                _gpuWrites.Writer = 0;
                _fixedStoreBuffers++;
                _fixedStoreRuns += runs.Length;
                return;
            }

            _fixedStoreRefused++;
        }

        NoteGuestMemoryWrite(descriptor.Address, size, MetalGpuWriteOrigin.StorageBuffer);
        _gpuWrites.Writer = 0;
        NoteWriteProvenance(descriptor.Address, size, hash, 0);
    }

    /// <summary>
    /// Whether the stores land in these bytes of the buffer alone. Not through a V# that swizzles or adds the thread's index to
    /// the address, not from a base inside a dword (a store lands in the dword its address is in, below the run), not where a
    /// run passes the end, and not when the stage writes a copy: all of that goes back to guest memory.
    /// </summary>
    internal static bool StoresOnly(FixedBufferStores.Run[] runs, in BufferDescriptorWords descriptor, ulong size, bool inPlace) =>
        inPlace && !descriptor.SwizzleEnabled && (descriptor.Word3 & AddThreadIndex) == 0 && (descriptor.Address & 3) == 0 &&
        runs[^1].End <= size;

    private const uint AddThreadIndex = 1u << 23;

    /// <summary>The buffers recorded by their runs, the runs, and the buffers that have some and were recorded whole.</summary>
    internal (long Buffers, long Runs, long Refused) FixedStoreCounters => (_fixedStoreBuffers, _fixedStoreRuns, _fixedStoreRefused);

    private string FormatFixedStoreCounters() =>
        $" fixed_stores=(buffers={Interlocked.Exchange(ref _fixedStoreBuffers, 0)},runs={Interlocked.Exchange(ref _fixedStoreRuns, 0)}," +
        $"whole={Interlocked.Exchange(ref _fixedStoreRefused, 0)})";
}
