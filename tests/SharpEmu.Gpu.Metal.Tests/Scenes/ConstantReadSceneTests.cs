// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A dispatch whose constants (the V# it stores through) lie behind the packets of its own submission, inside an arena the
/// dispatch before it binds as writable (MetalRenderHost.ConstantReads.cs, SHARPEMU_METAL_V2_CONSTANT_READS).
/// </summary>
public sealed class ConstantReadSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint Words = 64;
    private const ulong ArenaBytes = 3 << 20;
    private const ulong BlockBytes = 1 << 17;
    private const uint ComputeQueue = 0x20;
    private const uint Marker = 0x5A5A_0000;
    private readonly int _constantReads = LiveSwitches.ConstantReads.Value;
    private ulong _submission = 1_000_000;
    private bool _spoils;

    // buffer[group * 64 + thread] = s4.
    private static readonly uint[] StoreUserWord =
        [0x8F068605, 0x4A020006, 0x7E040204, 0xE0702000, 0x80000201, 0xBF810000];

    // The V# at s[0:1]; buffer[thread] = s2 + thread.
    private static readonly uint[] StoreThroughConstants =
    [
        0xF4080200, 0xFA000000,    // s_load_dwordx4 s[8:11], s[0:1], 0
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x4A020002,                // v_add_nc_u32_e32 v1, s2, v0
        0xE0702000, 0x80020100,    // buffer_store_dword v1, v0, s[8:11], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    public void Dispose() => LiveSwitches.ConstantReads.SetNow(_constantReads);

    private sealed record Scene(ulong Arena, ulong Block, ulong Target)
    {
        // Where the constants end, behind the packets: as a command buffer that grows them down from its end leaves them.
        public ulong At { get; init; } = BlockBytes;

        public ulong Constants => Block + At - 0x200;
    }

    private static Scene Make(SceneRig rig)
    {
        var arena = rig.Memory.Allocate(ArenaBytes, BlockBytes);
        return new Scene(arena, arena + (1 << 20), rig.Memory.Allocate(Words * 4, 256));
    }

    // One compute submission: a dispatch that binds the arena from `from` to its end (or `size` bytes of it) and stores 64
    // words there, then the one that reads its V# from the constants.
    private void Run(SceneRig rig, Scene scene, ulong from, uint word, uint marker, ulong size = ulong.MaxValue, bool indirect = false,
        Action<ScenePm4>? then = null)
    {
        var at = scene.Constants;
        rig.Memory.Write<uint>(at, Descriptors.Buffer(scene.Target, 4, Words));
        var bytes = Math.Min(size, scene.Arena + ArenaBytes - from);
        var pm4 = rig.Dispatch(new ScenePm4(), StoreUserWord, [.. Descriptors.Buffer(from, 4, (uint)(bytes / 4)), word], 1);
        uint[] userData = [Descriptors.Lo(at), Descriptors.Hi(at), marker];
        if (indirect)
        {
            var counts = rig.Memory.Upload<uint>([1, 1, 1], 256);
            rig.ComputeSetup(pm4, StoreThroughConstants, userData, 64).DispatchIndirect(counts);
        }
        else
        {
            rig.Dispatch(pm4, StoreThroughConstants, userData, 1);
        }

        then?.Invoke(pm4);
        SubmitCommands(rig, scene, pm4);
    }

    private void SubmitCommands(SceneRig rig, Scene scene, ScenePm4 pm4)
    {
        var words = pm4.ToArray();
        rig.Memory.Write<uint>(scene.Block + 0x80, words);
        // As a backend hands it over under the switch.
        object? copy = null;
        if (SubmitCapture.CopiesCompute)
        {
            var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(words.AsSpan());
            var rented = System.Buffers.ArrayPool<byte>.Shared.Rent(bytes.Length);
            bytes.CopyTo(rented);
            copy = SubmitCapture.PacketsCopy(rented, bytes.Length);
        }

        rig.Host.CommandStream.EnqueueCompute(ComputeQueue, scene.Block + 0x80, (uint)words.Length, _submission++, copy);
        if (_spoils)
        {
            // Not packets: walked from memory they are fatal.
            var spoiled = new uint[words.Length];
            Array.Fill(spoiled, 0xDEAD_BEEFu);
            rig.Memory.Write<uint>(scene.Block + 0x80, spoiled);
        }

        rig.Drain();
        Output.WriteLine(rig.Host.DescribeConstantReads());
        Assert.Empty(rig.Fatals);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(0)]
    public void AWaitForAStoreElsewhereInTheArenaIsCountedAsNeedless(int mode)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        LiveSwitches.ConstantReads.SetNow(mode);
        var scene = Make(rig);
        Run(rig, scene, scene.Arena, 0, Marker);
        Run(rig, scene, scene.Arena, 0, Marker + 1);

        Assert.All(Stored(rig, scene), word => Assert.Equal(Marker + 1, word));
        Assert.Equal(0, rig.Host.ConstantReadAudit.Changed);
        Assert.Equal(mode == 2, rig.Host.ConstantReadAudit.Reads >= 2);
    }

    // The store lands in the constants: the V# is null once it has, and the dispatch behind it stores nothing.
    [Theory]
    [InlineData(2)]
    [InlineData(0)]
    public void AStoreIntoTheConstantsIsSeenAndCounted(int mode)
    {
        using var rig = CreateRig();
        if (rig is null) return;
        LiveSwitches.ConstantReads.SetNow(mode);
        var scene = Make(rig);
        Run(rig, scene, scene.Arena, 0, Marker);
        // The binding begins at the constants, and still spans more than a mebibyte.
        Run(rig, scene, scene.Constants, 0, Marker + 1);

        Assert.All(Stored(rig, scene), word => Assert.Equal(Marker, word));
        Assert.Equal(mode == 2 ? 1 : 0, rig.Host.ConstantReadAudit.Changed);
    }

    // With the constants read as they are: no wait for the store elsewhere, once the program has run and the writer was waited
    // for as often as it takes to be trusted.
    [Theory]
    [InlineData(false, 1)]
    [InlineData(true, 1)]
    [InlineData(false, 3)]
    public void ConstantsNoStoreReachesAreReadWithoutAWait(bool indirect, int proofs)
    {
        using var rig = Begin(proofs);
        if (rig is null) return;
        var scene = Make(rig);
        for (var pass = 0u; pass < proofs; pass++)
        {
            var before = rig.Host.ReadRangeWaits;
            Run(rig, scene, scene.Arena, pass, Marker + pass, indirect: indirect);
            Assert.NotEqual(before, rig.Host.ReadRangeWaits);
        }

        Assert.Equal((0L, 0L, 0L), Checks(rig));
        for (var pass = 1u; pass <= 3; pass++)
        {
            var waits = rig.Host.ReadRangeWaits;
            Run(rig, scene, scene.Arena, pass, Marker + 100 + pass, indirect: indirect);
            Assert.Equal(waits, rig.Host.ReadRangeWaits);
            Assert.All(Stored(rig, scene), word => Assert.Equal(Marker + 100 + pass, word));
            Assert.Equal(((long)pass, 0L, 0L), Checks(rig));
        }
    }

    // The guess is wrong: the arena's writer does store into the constants, which name no buffer from then on. The dispatch
    // resolved with the old ones must not store through them, nor may what follows it in its submission run; another
    // submission does. The writer is waited for from then on.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AWrongGuessStopsTheDispatchAndTheRestOfItsSubmission(bool indirect)
    {
        using var rig = Begin(proofs: 1);
        if (rig is null) return;
        var scene = Make(rig);
        var after = rig.Memory.Allocate(Words * 4, 256);
        ScenePm4 StoreAfter(ScenePm4 pm4, uint word) => rig.Dispatch(pm4, StoreUserWord, [.. Descriptors.Buffer(after, 4, Words), word], 1);
        Run(rig, scene, scene.Arena, 0, Marker, indirect: indirect, then: pm4 => StoreAfter(pm4, 1));
        Assert.All(rig.Read<uint>(after, (int)Words), word => Assert.Equal(1u, word));

        Run(rig, scene, scene.Constants, 0, Marker + 1, indirect: indirect, then: pm4 => StoreAfter(StoreAfter(pm4, 2), 3));
        Assert.Equal(1, Checks(rig).Wrong);
        Assert.All(Stored(rig, scene), word => Assert.Equal(Marker, word));
        Assert.All(rig.Read<uint>(after, (int)Words), word => Assert.Equal(1u, word));

        rig.Submit(StoreAfter(new ScenePm4(), 4));
        Assert.All(rig.Read<uint>(after, (int)Words), word => Assert.Equal(4u, word));

        // Waited for: the V# is seen as the store left it, and then as the guest wrote it.
        var checks = Checks(rig);
        Run(rig, scene, scene.Constants, 0, Marker + 2, indirect: indirect);
        Assert.All(Stored(rig, scene), word => Assert.Equal(Marker, word));
        Run(rig, scene, scene.Arena, 0, Marker + 3, indirect: indirect);
        Assert.All(Stored(rig, scene), word => Assert.Equal(Marker + 3, word));
        Assert.Equal(checks, Checks(rig));
    }

    // A dispatch whose groups wait for each other takes its counts from the slot the check may zero, and still runs in batches.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ACheckedDispatchOfGroupsThatWaitRunsInBatchesOrNotAtAll(bool wrong)
    {
        using var rig = Begin(proofs: 1);
        if (rig is null) return;
        var scene = Make(rig);
        var waiting = new WaitingGroupsScene(rig, 53, 3, 1);
        ScenePm4 Wait(ScenePm4 pm4) => waiting.Setup(pm4).DispatchDirect(53, 3, 1);
        Run(rig, scene, scene.Arena, 0, Marker, then: pm4 => Wait(pm4));
        waiting.AssertEachGroupRan(1);

        var other = new WaitingGroupsScene(rig, 53, 3, 1);
        Run(rig, scene, wrong ? scene.Constants : scene.Arena, 0, Marker + 1,
            then: pm4 => other.Setup(pm4).DispatchDirect(53, 3, 1));
        Assert.Equal((wrong ? 0L : 1L, wrong ? 1L : 0L), (Checks(rig).Passed, Checks(rig).Wrong));
        other.AssertEachGroupRan(wrong ? 0u : 1u);
        Assert.InRange(other.MostAtOnce, 0u, rig.Host.WaitingGroupsAtOnce);
    }

    // A program that writes its successor's constants every time is found by the first wait: no dispatch is ever lost.
    [Fact]
    public void AWriterFoundByAWaitIsNeverTrusted()
    {
        using var rig = Begin(proofs: 1);
        if (rig is null) return;
        var scene = Make(rig);
        Run(rig, scene, scene.Constants, 0, Marker);
        for (var pass = 0u; pass < 3; pass++)
        {
            Run(rig, scene, scene.Arena, 0, Marker + pass);
            Assert.All(Stored(rig, scene), word => Assert.Equal(Marker + pass, word));
        }

        Assert.Equal((0L, 0L, 0L), Checks(rig));
    }

    // Dispatches of one encoder share a check; one behind another write of the arena needs its own.
    [Theory]
    [InlineData(false, 1)]
    [InlineData(true, 2)]
    public void DispatchesOfOneEncoderShareACheckUntilTheArenaIsWrittenAgain(bool writtenAgain, int checks)
    {
        using var rig = Begin(proofs: 1);
        if (rig is null) return;
        var scene = Make(rig);
        const int readers = 5;
        var targets = Enumerable.Range(0, readers).Select(_ => rig.Memory.Allocate(Words * 4, 256)).ToArray();
        ScenePm4 Readers(ScenePm4 pm4, uint marker)
        {
            for (var reader = 0; reader < readers; reader++)
            {
                var at = scene.Constants - ((ulong)(reader + 1) * 0x40);
                rig.Memory.Write<uint>(at, Descriptors.Buffer(targets[reader], 4, Words));
                if (writtenAgain && reader == 3)
                {
                    rig.Dispatch(pm4, StoreUserWord, [.. Descriptors.Buffer(scene.Arena, 4, (uint)(ArenaBytes / 4)), marker], 1);
                }

                rig.Dispatch(pm4, StoreThroughConstants, [Descriptors.Lo(at), Descriptors.Hi(at), marker + ((uint)reader * 0x100)], 1);
            }

            return pm4;
        }

        Run(rig, scene, scene.Arena, 0, Marker, then: pm4 => Readers(pm4, 0x1_0000));
        var before = Checks(rig);
        var waits = rig.Host.ReadRangeWaits;
        Run(rig, scene, scene.Arena, 0, Marker + 1, then: pm4 => Readers(pm4, 0x2_0000));
        Assert.Equal(waits, rig.Host.ReadRangeWaits);
        Assert.Equal((before.Passed + checks, 0L, 0L), Checks(rig));
        for (var reader = 0; reader < readers; reader++)
        {
            var expected = 0x2_0000u + ((uint)reader * 0x100);
            Assert.Equal(Enumerable.Range(0, (int)Words).Select(lane => expected + (uint)lane), rig.Read<uint>(targets[reader], (int)Words));
        }
    }

    // A data word with a GPU write pending over it is learned as one the shader loads itself, for good (DeviceDataLoads). The
    // wait a read ahead stands for left nothing pending, so neither may the read ahead; a store recorded after it is pending.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]    // without the rule the word stays pending
    public void AReadAheadLeavesThePlannerNoPendingWordAWaitWouldNotHave(bool rule)
    {
        using var rig = Begin(proofs: 1);
        if (rig is null) return;
        rig.Host.ReadsAheadCountAsWaits = rule;
        var scene = Make(rig);
        var (before, after) = (new List<bool>(), new List<bool>());
        Run(rig, scene, scene.Arena, 0, Marker);
        rig.Host.ConstantsReadAheadHook = read =>
            (read ? after : before).Add(rig.Host.DataWritePending!(scene.Constants + 0x40));
        // Two pairs in one submission: the second arena store is recorded behind the first read ahead.
        Run(rig, scene, scene.Arena, 0, Marker + 1, then: pm4 =>
        {
            rig.Dispatch(pm4, StoreUserWord, [.. Descriptors.Buffer(scene.Arena, 4, (uint)(ArenaBytes / 4)), 0], 1);
            rig.Dispatch(pm4, StoreThroughConstants, [Descriptors.Lo(scene.Constants), Descriptors.Hi(scene.Constants), Marker + 2], 1);
        });
        rig.Host.ConstantsReadAheadHook = null;

        Assert.All(Stored(rig, scene), word => Assert.Equal(Marker + 2, word));
        Assert.True(after.Count >= 2 && before.Count == after.Count, $"before={before.Count} after={after.Count}");
        Assert.All(after, pending => Assert.Equal(!rule, pending));
        // Each dispatch's first read finds the store recorded in front of it still pending, the rule or not.
        Assert.True(before.Count(static pending => pending) >= 2, string.Join(",", before));
    }

    // The packets come from the copy made at the submit: what the memory holds when they are walked does not matter, so nothing
    // written over them has to be waited for, trusted or checked.
    [Fact]
    public void ComputePacketsAreWalkedAsTheyWereSubmitted()
    {
        using var rig = Begin(proofs: 1);
        if (rig is null) return;
        var scene = Make(rig);
        Run(rig, scene, scene.Arena, 0, Marker);
        _spoils = true;
        var waits = rig.Host.ReadRangeWaits;
        for (var index = 1u; index < 5; index++)
        {
            Run(rig, scene, scene.Arena, 0, Marker + index);
            Assert.All(Stored(rig, scene), word => Assert.Equal(Marker + index, word));
        }

        Assert.Equal(waits, rig.Host.ReadRangeWaits);
        Assert.Equal((4L, 0L, 0L), Checks(rig));
    }

    [Fact]
    public void AStoreWithARangeOfItsOwnIsWaitedFor()
    {
        using var rig = Begin(proofs: 1);
        if (rig is null) return;
        var scene = Make(rig);
        Run(rig, scene, scene.Arena, 0, Marker);
        Run(rig, scene, scene.Constants, 0, Marker + 1, size: Words * 4);

        Assert.All(Stored(rig, scene), word => Assert.Equal(Marker, word));
        Assert.Equal((0L, 0L, 0L), Checks(rig));
    }

    // Constants outside the block the packets end in may be anything of the guest's: they are waited for.
    [Fact]
    public void ConstantsOutsideTheCommandMemoryAreWaitedFor()
    {
        using var rig = Begin(proofs: 1);
        if (rig is null) return;
        var scene = Make(rig) with { At = 2 * BlockBytes };
        Run(rig, scene, scene.Arena, 0, Marker);
        Run(rig, scene, scene.Constants, 0, Marker + 1);

        Assert.All(Stored(rig, scene), word => Assert.Equal(Marker, word));
        Assert.Equal((0L, 0L, 0L), Checks(rig));
    }

    // What a program does with what it stores through pointers it loads is not known: losing it is not harmless.
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void AProgramThatStoresByAddressIsNeverReadAheadFor(bool byAddress, bool reader)
    {
        using var rig = Begin(proofs: 1);
        if (rig is null) return;
        rig.Host.NoteConstantReader(new SharpEmu.Libs.Gpu.Rendering.ShaderProgramInfo { Hash = 0xABC, WritesDeviceAddresses = byAddress });
        Assert.Equal(reader, rig.Host.IsConstantReader(0xABC));
    }

    private SceneRig? Begin(int proofs)
    {
        var rig = CreateRig();
        LiveSwitches.ConstantReads.SetNow(1);
        if (rig is not null)
        {
            rig.Host.ConstantProofsNeeded = proofs;
        }

        return rig;
    }

    // What the reader stored, less the lane it stored it from.
    private static uint[] Stored(SceneRig rig, Scene scene) =>
        rig.Read<uint>(scene.Target, (int)Words).Select(static (word, lane) => word - (uint)lane).ToArray();

    private static (long Passed, long Wrong, long Skipped) Checks(SceneRig rig)
    {
        rig.Host.TakeConstantChecks();
        return rig.Host.ConstantChecks;
    }
}
