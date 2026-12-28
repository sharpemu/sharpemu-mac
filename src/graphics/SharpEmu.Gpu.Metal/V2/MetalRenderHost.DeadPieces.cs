// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;

namespace SharpEmu.Gpu.Metal.V2;

// The dead stretches of the guest windows (MetalGuestMemory.DeadPieces.cs): when to look, and the check of "verify".
internal sealed partial class MetalRenderHost
{
    private ulong _deadPiecesTableSerial;
    private long _deadPiecesChecked = -1;

    /// <summary>Whether every new device-address table is checked against the guest's mappings (tests; "verify" otherwise).</summary>
    internal Func<bool> ChecksDeadPieces { get; set; } = static () => LiveSwitches.DeadPieces.Value == 2;

    // As a command buffer is about to begin.
    private void NoteDeadPieces()
    {
        var before = _guestMemory.DeadScans;
        _guestMemory.ScanDeadPieces(_deviceAddressTableBuilder, _deviceAddressNamed, DeviceAddressReachEnabled ? _reach?.Reached : null,
            _deviceAddressTableSerial > _deadPiecesTableSerial);
        if (_guestMemory.DeadScans != before)
        {
            _deadPiecesTableSerial = _deviceAddressTableSerial;
        }
    }

    // The table is settled for the command buffer being recorded. Once per table: nothing else changes what it translates.
    private void CheckDeadPieces(SharpEmu.HLE.GpuMemory.GuestGpuMemory gpuMemory)
    {
        var table = _deviceAddressTableBuilder;
        if (!ChecksDeadPieces() || _deadPiecesChecked == table.Generation)
        {
            return;
        }

        var difference = _guestMemory.CheckTable(table, _deviceAddressNamed, _deviceAddressNamedWindows);
        if (difference is null)
        {
            _deadPiecesChecked = table.Generation;
            return;
        }

        // The guest maps and unmaps meanwhile, and the spans follow the mappings a moment later: then the table is made again
        // before the next program, and that one is checked.
        for (var waited = 0; waited < 50; waited++)
        {
            if (gpuMemory.SpanVersion != _deviceAddressSpanVersion)
            {
                return;
            }

            Thread.Sleep(1);
        }

        throw Fatal($"A device-address table does not reach the guest's memory: {difference}.");
    }
}
