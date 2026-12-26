// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

public sealed unsafe partial class MetalClearFoldingTests
{
    // An indirect draw's record is told as final only when nothing recorded can still write any word of it
    // (TryReadFinalDrawCounts), to the drawing thread and to the resolving one.
    [Theory]
    [InlineData("nothing", true)]
    [InlineData("count", false)]
    [InlineData("last word", false)]
    [InlineData("next record", true)]
    [InlineData("label", false)]
    [InlineData("misaligned", false)]
    public void ADrawRecordIsFinalOnlyWhenNothingRecordedStillWritesIt(string owner, bool final)
    {
        if (!RequireDevice()) return;
        using var rig = new Rig(Device.Value);
        var host = rig.Host;
        var record = MaskLine + 0x40;
        for (var word = 0u; word < 4; word++)
        {
            rig.WriteBacking32(record + (word * sizeof(uint)), word);
        }

        switch (owner)
        {
            case "count":
                host.NoteGuestMemoryWrite(record, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
                break;
            case "last word":
                host.NoteGuestMemoryWrite(record + 12, sizeof(uint), MetalGpuWriteOrigin.StorageBuffer);
                break;
            case "next record":
                host.NoteGuestMemoryWrite(record + 16, 16, MetalGpuWriteOrigin.StorageBuffer);
                break;
            case "label":
                host.LabelOverlayEnabled = true;
                host.RecordEndOfPipe(new EndOfPipeWrite(EndOfPipeWriteKind.Write32, 1, record, 0x1234));
                break;
        }

        var address = owner == "misaligned" ? record + 2 : record;
        var words = new uint[4];
        Assert.Equal(final, ((IConcurrentResolveHost)host).TryReadFinalDrawCounts(address, MemoryMarshal.AsBytes(words.AsSpan())));
        if (final) Assert.Equal([0u, 1u, 2u, 3u], words);

        // The drawing thread reads a label's word through the label, so it may answer: what it answers is then the label's.
        words = new uint[4];
        var drawing = ((IRenderHost)host).TryReadFinalDrawCounts(address, MemoryMarshal.AsBytes(words.AsSpan()));
        if (owner != "label") Assert.Equal(final, drawing);
        if (drawing) Assert.Equal([owner == "label" ? 0x1234u : 0u, 1u, 2u, 3u], words);
    }
}
