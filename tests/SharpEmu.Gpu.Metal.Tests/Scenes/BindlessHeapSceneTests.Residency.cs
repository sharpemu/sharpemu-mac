// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

public sealed partial class BindlessHeapSceneTests
{
    // A heap texture that some pass can write is declared to every encoder that reads the heap. It is resident as well: its
    // handle can reach the element table while an encoder recorded before it was resolved still runs, and that one was never
    // told of the texture (a GPU page fault).
    [Fact]
    public void ADeclaredHeapTextureIsResidentAsWell()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        const int textures = 4;
        var heap = Build(rig, textures, records: 8, tableRecords: 8);
        for (var pass = 0; pass < 3; pass++)
        {
            var result = Pass(rig, heap, EightKeys);
            // The first pass only asks for its records; they are resolved for the next one.
            if (pass == 0) continue;
            Assert.Equal((textures, 0), rig.Host.HeapDeclaredResidencyForTest);
            for (var lane = 0; lane < Lanes; lane++) AssertTexel(result[lane], Expected(EightKeys[lane] % textures), $"pass {pass}, lane {lane}");
        }

        Assert.Empty(rig.Fatals);
    }
}
