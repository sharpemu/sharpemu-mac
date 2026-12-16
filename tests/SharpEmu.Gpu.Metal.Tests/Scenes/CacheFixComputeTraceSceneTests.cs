// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// The compute trace settings are one object every host shares (MetalRenderHost.ComputeTraceConfigured): a watch a host's
// SHARPEMU_DIAG_WATCH_USER_DATA adds is that host's, and the shared settings stay as parsed.
public sealed partial class BindlessHeapSceneTests
{
    [Fact]
    public void AUserDataWatchIsTheHostsOwnAndLeavesTheSharedSettingsAlone()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        var heap = Build(rig, textures: 4, records: 8, tableRecords: 8);
        var output = new StringWriter();
        rig.Host.ComputeTraceOutput = output;
        rig.Host.ComputeTrace = new MetalRenderHost.ComputeInputTraceSettings(null, $"0x{heap.Output + KeyOffset:X}", null);
        _ = Pass(rig, heap, Enumerable.Repeat(1, Lanes).ToArray());
        var hash = ulong.Parse(System.Text.RegularExpressions.Regex.Match(output.ToString(), "hash=0x([0-9A-F]{16})").Groups[1].Value,
            System.Globalization.NumberStyles.HexNumber);

        // user_data[1]:[0] is the block pointer the program reads.
        var settings = new MetalRenderHost.ComputeInputTraceSettings(null, null, $"0x{hash:X},1,0");
        rig.Host.ComputeTrace = settings;
        output.GetStringBuilder().Clear();
        _ = Pass(rig, heap, Enumerable.Repeat(2, Lanes).ToArray());
        _ = Pass(rig, heap, Enumerable.Repeat(3, Lanes).ToArray());

        Assert.Contains($"Watch added 0x{heap.Block:X16} from hash=0x{hash:X16} user_data[1]:[0]", output.ToString());
        Assert.Contains($"Watch 0x{heap.Block:X16}", output.ToString().Replace("Watch added", string.Empty));
        Assert.Empty(settings.WatchAddresses);
    }
}
