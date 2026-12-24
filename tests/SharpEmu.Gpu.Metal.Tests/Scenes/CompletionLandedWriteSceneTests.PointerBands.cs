// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// The completion-landed store under a word a dispatch or a draw reads through a pointer at a run-time offset. The planner
// gives such a pointer 16 MiB; the bind narrows that to the bytes the offset is proven to reach (DeviceAddressBands), which
// may lie far past them, and waits for the stores under what it binds. The pass before the preparation has to walk the same
// ranges, or the bind's wait commits the command buffer the preparation has taken ring space from.
public sealed partial class CompletionLandedWriteSceneTests
{
    // buffer[thread] = *(uint*)(s[0:1] + (s2 << 4)), as DeviceAddressBandSceneTests.
    private static readonly uint[] LoadAtUserOffset =
        [0x8F0A8402, 0xF4000300, 0x14000000, 0xBF8CC07F, 0x7E02020C, 0xE0702000, 0x80010100, 0xBF810000];

    // MRT0 = the bytes of *(uint*)(s[0:1] + (s2 & 0x4800000)): four places the offset can be, none of them taken from the
    // user data as the dispatch's is. Assembled with llvm-mc -triple=amdgcn -mcpu=gfx1030 -show-encoding.
    private static readonly uint[] PixelAtMaskedOffset =
    [
        0x870AFF02, 0x04800000,    // s_and_b32 s10, s2, 0x4800000
        0xF4000300, 0x14000000,    // s_load_dword s12, s[0:1], s10
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x7E08020C,                // v_mov_b32_e32 v4, s12
        0x7E002304, 0x7E022504,    // v_cvt_f32_ubyte0_e32 v0, v4 ; v_cvt_f32_ubyte1_e32 v1, v4
        0x7E042704, 0x7E062904,    // v_cvt_f32_ubyte2_e32 v2, v4 ; v_cvt_f32_ubyte3_e32 v3, v4
        0x100000FF, 0x3B808081,    // v_mul_f32_e32 v0, 1/255, v0
        0x100202FF, 0x3B808081,    // v_mul_f32_e32 v1, 1/255, v1
        0x100404FF, 0x3B808081,    // v_mul_f32_e32 v2, 1/255, v2
        0x100606FF, 0x3B808081,    // v_mul_f32_e32 v3, 1/255, v3
        0xF800180F, 0x03020100,    // exp mrt0 v0, v1, v2, v3 done vm
        0xBF810000,                // s_endpgm
    ];

    [Theory]
    [InlineData(8, false, false)]
    [InlineData(72, false, false)]
    [InlineData(72, true, false)]
    [InlineData(8, false, true)]
    [InlineData(72, false, true)]
    [InlineData(72, true, true)]
    public void AStoreUnderAPointersBandLandsBeforeThePreparation(int mebibytes, bool gpuLabels, bool draw)
    {
        using var rig = CreateRig(ownMemory: true);
        if (rig is null) return;
        var bands = MetalRenderHost.DeviceAddressBandsEnabled;
        MetalRenderHost.DeviceAddressBandsEnabled = true;
        try
        {
            rig.Host.GpuTimedLabels = gpuLabels;
            // The scene owes a clock label too. It lies in front of the pointer, so that only the store under the band can
            // make the reader wait.
            var target = draw ? rig.ColorTarget(Side, Side) : rig.Memory.Allocate(256, 256);
            var clock = rig.Memory.Allocate(64, 0x100);
            var scratch = rig.Memory.Allocate(256, 0x100);
            _ = rig.Memory.Allocate(0x8000, 0x4000);
            var pointer = rig.Memory.Allocate(64, 256);
            var offset = (ulong)mebibytes * 0x10_0000;
            rig.Memory.Write32(pointer + offset, Before);

            ScenePm4 Read(ScenePm4 pm4) => draw
                ? rig.DrawMesh(pm4, new SceneState(Side, Side).ColorTarget(0, target, Side, Side), ColourQuad(-1, 1, 1, 1, 1), PixelAtMaskedOffset,
                    [Descriptors.Lo(pointer), Descriptors.Hi(pointer), (uint)offset])
                : rig.Dispatch(pm4, LoadAtUserOffset,
                    [Descriptors.Lo(pointer), Descriptors.Hi(pointer), (uint)(offset >> 4), 0, .. Descriptors.Buffer(target, 4, 64, 20)], 1);
            uint Result() => draw ? SceneDraws.Pixel(rig.ReadImage(target, Side, Side), Side, Side / 2, Side / 2) : rig.Read<uint>(target, 1)[0];

            rig.Submit(Read(new ScenePm4()));
            rig.Submit(Read(new ScenePm4()));
            Assert.Equal(Before, Result());

            var pm4 = new ScenePm4();
            rig.Memory.Write(scratch, new byte[256]);
            rig.Dispatch(pm4, ComputeScenePrograms.AtomicAdd, Descriptors.Buffer(scratch, 4, 4, 20), 1);
            pm4.Event(ScenePm4.EventCsPartialFlush);
            using var gate = new StoreGate(rig.Host);
            _ = rig.Host.TakeCompletionStoreCommitsInPreparation();
            _ = rig.Host.TakeCompletionStoreWaits();
            // As ArmPreparationScene: with a clock owed, the store's completion rides the open buffer, and the reader's
            // wait is the one that commits it.
            rig.Host.ClockSampling = EndOfPipeClockSampling.Completion;
            pm4.Packet(0x49, 0x2Fu | (5u << 8), 3u << 29, (uint)clock, (uint)(clock >> 32), 0, 0, 0);
            WriteData(pm4, pointer + offset, Written);
            rig.Submit(Read(pm4));
            rig.Drain();

            var commits = rig.Host.TakeCompletionStoreCommitsInPreparation();
            var waits = rig.Host.TakeCompletionStoreWaits();
            var counters = rig.Host.DescribeDeviceAddressReachCounters();
            Output.WriteLine($"read={SceneDraws.Hex(Result())} commits_in_preparation={commits} waits={waits}{counters}");
            Assert.Empty(rig.Fatals);
            Assert.Contains(" da_wide=0 ", counters);
            Assert.Equal(Written, Result());
            Assert.True(waits >= 1, "no reader waited: the scene does not reach the store");
            Assert.Equal(0L, commits);
        }
        finally
        {
            MetalRenderHost.DeviceAddressBandsEnabled = bands;
        }
    }
}
