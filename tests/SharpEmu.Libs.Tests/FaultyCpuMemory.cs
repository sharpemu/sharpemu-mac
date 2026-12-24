// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;

namespace SharpEmu.Libs.Tests;

// Guest memory that throws for writes to one address, as a bug of ours under a worker thread would.
internal sealed class FaultyCpuMemory(ICpuMemory inner, ulong faultyAddress) : ICpuMemory
{
    public const string Message = "a bug on purpose";

    public bool TryRead(ulong virtualAddress, Span<byte> destination) => inner.TryRead(virtualAddress, destination);

    public bool TryWrite(ulong virtualAddress, ReadOnlySpan<byte> source) =>
        virtualAddress == faultyAddress ? throw new InvalidOperationException(Message) : inner.TryWrite(virtualAddress, source);
}
