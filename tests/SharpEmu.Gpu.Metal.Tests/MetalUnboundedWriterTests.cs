// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// The stages the pass before a draw's preparation lands every owed command-processor store for, because the bind records
// them as unbounded writers (BindDeviceAddressRanges -> NoteUnboundedGuestMemoryWrite): a store owed under such a stage's
// unknown range landed after the shader and overwrote it.
public sealed class MetalUnboundedWriterTests
{
    private const ulong Mapped = 0x1_0000_0000;

    private static DeviceAddressRange Range(ulong address, ulong size, bool planned = true, bool written = false) =>
        new(0, address, size, planned, written);

    private static bool IsMapped(ulong address) => address == Mapped;

    [Theory]
    [InlineData("unplanned read", false, true)]
    [InlineData("store with no written range", true, true)]
    [InlineData("store whose written range is empty", true, true)]
    [InlineData("store whose written range is unmapped", true, true)]
    [InlineData("store with a written range", true, false)]
    [InlineData("reader only", false, false)]
    public void AStageIsAnUnboundedWriterExactlyWhenTheBindRecordsOne(string stage, bool writes, bool unbounded)
    {
        DeviceAddressRange[] ranges = stage switch
        {
            "unplanned read" => [Range(0, 0, planned: false)],
            "store with no written range" => [Range(Mapped, 64)],
            "store whose written range is empty" => [Range(Mapped, 0, written: true)],
            "store whose written range is unmapped" => [Range(Mapped + 0x1000, 64, written: true)],
            "store with a written range" => [Range(Mapped, 64, written: true)],
            _ => [Range(Mapped, 64)],
        };

        Assert.Equal(unbounded, MetalRenderHost.StoresWithoutAKnownRange(writes, ranges, IsMapped));
    }
}
