// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.Libs.Gpu.GpuCommands.Registers;

// The banks a holder saw last, to recognise them later. A snapshot's object is used again for another snapshot
// (StreamObjects), so the object alone does not say that it is the same one.
internal readonly struct RegisterBanksMark(RegisterBanks? banks)
{
    private readonly long _serial = banks?.SnapshotSerial ?? 0;

    public bool IsNone => banks is null;

    public bool IsSameAs(in RegisterBanksMark other) => banks is not null && ReferenceEquals(other.Banks, banks) && other._serial == _serial;

    private RegisterBanks? Banks => banks;

    public bool Is(RegisterBanks? other) =>
        other is not null && ReferenceEquals(other, banks) && other.SnapshotSerial == _serial;
}
