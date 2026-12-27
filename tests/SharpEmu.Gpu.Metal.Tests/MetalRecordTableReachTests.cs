// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.Tests.Scenes;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The reach of stores through a table of buffer descriptors (MetalRenderHost.RecordTableReach) is kept within a guest
/// submission until a logged write lands in the table, however many writes elsewhere were logged and looked at in between.
/// </summary>
public sealed class MetalRecordTableReachTests(ITestOutputHelper output)
{
    private static readonly Lazy<nint> Device = new(MetalNative.MTLCreateSystemDefaultDevice);

    private const ulong Table = SceneMemory.Base + 0x1_0000;
    private const uint Records = 256;
    private const ulong TableBytes = Records * 16;
    private const ulong Elsewhere = SceneMemory.Base + 0x8_0000;
    private const ulong Described = 0x3_0000_0000;

    // One record describes 0x1000 bytes at the address, the others nothing.
    private static byte[] Describing(ulong address)
    {
        var words = new uint[Records * 4];
        (words[40], words[41], words[42]) = ((uint)address, (uint)(address >> 32), 0x1000);
        return MemoryMarshal.AsBytes(words.AsSpan()).ToArray();
    }

    [Theory]
    [InlineData(Table, 4, true)]
    [InlineData(Table + TableBytes - 1, 1, true)]
    [InlineData(Table - 0x100, 0x101, true)]
    [InlineData(Table + TableBytes, 0x100, false)]
    [InlineData(Table - 0x100, 0x100, false)]
    public void ATableIsReadAgainOnlyOnceAWriteReachedIt(ulong written, ulong size, bool readAgain)
    {
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Render hosts are made only behind the exclusive device gate.");
            return;
        }

        using var rig = new SceneRig(Device.Value);
        var host = rig.Host;
        host.LogHostClears = true;
        var stage = new MetalRenderHost.MetalStageBindings
        {
            Program = new ShaderProgramInfo
            {
                Stage = ShaderStageKind.Compute, Bindings = new BindingLayout(), RecordTableSources = [new RecordTableSource(0, 16, 0)],
            },
        };
        var snapshot = new ResourceSnapshot
        {
            Buffers = [[unchecked((uint)Table), (uint)(Table >> 32) | (16u << 16), Records, 0]],
        };
        rig.Memory.Write(Table, Describing(Described));
        var first = host.RecordTableReach(stage, snapshot);
        Assert.NotNull(first);
        Assert.Equal([(Described, Described + 0x1000)], first.Ranges);

        // More looks and more writes than the log holds: each look goes on from the one before it.
        for (var write = 0; write < MetalGpuWriteRanges.WriteLogLength + 8; write++)
        {
            host.NoteConsumedWrites(Elsewhere, 0x100);
            if (write % 16 == 0)
            {
                // What the records hold now is not seen before a write is logged over them.
                rig.Memory.Write(Table, Describing(Described + 0x10_0000));
                Assert.Same(first, host.RecordTableReach(stage, snapshot));
            }
        }

        host.NoteConsumedWrites(written, size);
        host.NoteConsumedWrites(Elsewhere, 0x100);
        var last = host.RecordTableReach(stage, snapshot);

        Assert.NotNull(last);
        Assert.Equal([readAgain ? (Described + 0x10_0000, Described + 0x10_1000) : (Described, Described + 0x1000)], last.Ranges);
    }
}
