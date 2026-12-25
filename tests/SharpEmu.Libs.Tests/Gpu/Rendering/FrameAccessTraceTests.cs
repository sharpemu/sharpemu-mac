// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Rendering;

public sealed class FrameAccessTraceTests
{
    [Fact]
    public void RecordSourcesNameProgramsABufferAUserDataSlotAndAStride()
    {
        var sources = FrameAccessTrace.ParseRecords("62BEB7503135530A+E223142E96665D2A:0:7:150, bad:1, 1:0:0:3");
        var source = Assert.Single(sources);
        Assert.Equal([0x62BEB7503135530AUL, 0xE223142E96665D2AUL], source.Hashes.Order());
        Assert.Equal((0, 7, 0x150u), (source.Buffer, source.Slot, source.Stride));
        Assert.Empty(FrameAccessTrace.ParseRecords(null));
    }

    [Fact]
    public void ADispatchIsDescribedWithItsMarkItsBuffersAndItsRecord()
    {
        var host = new RecordingRenderHost();
        var program = new ShaderProgramInfo { Hash = 0x1234 };
        var stage = new ShaderStageResources(program, new ResourceSnapshot
        {
            UserData = [0, 2],
            FlattenedResourceTable = [0xAB, 0xC],
            Buffers = [[unchecked((uint)RecordingRenderHost.MemoryBase), (uint)(RecordingRenderHost.MemoryBase >> 32) | (16u << 16), 8, 0], [0, 0, 0, 0]],
        });
        var text = FrameAccessTrace.Describe(host, in stage, program, marked: true, FrameAccessTrace.ParseRecords("1234:0:1:10"));
        Assert.StartsWith("[FRAME-ACCESS] hash=0x0000000000001234 marked=1 ud=[0,2] table=[AB,C]", text);
        // The null V# is left out, and a buffer the program does not store to carries no mark.
        Assert.Contains($"buffers=[0:0x{RecordingRenderHost.MemoryBase:X}+0x80/16]", text);
        Assert.Contains($"record=0x{RecordingRenderHost.MemoryBase + 32:X}:[", text);
        Assert.DoesNotContain("record=", FrameAccessTrace.Describe(host, in stage, program, marked: false, FrameAccessTrace.ParseRecords("99:0:1:10")));
    }
}
