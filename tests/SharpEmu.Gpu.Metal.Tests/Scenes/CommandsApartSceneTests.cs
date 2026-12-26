// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A graphics submission that lies in an arena one of its own dispatches binds as writable. What the stream and the dispatches
/// behind that one read of the submission's memory (a register table, a called buffer, constants) is waited for until the
/// program is known to leave it alone (MetalRenderHost.CommandBlocks.cs, SHARPEMU_METAL_V2_COMMANDS_APART).
/// </summary>
public sealed class CommandsApartSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint Words = 64;
    private const ulong ArenaBytes = 3 << 20;
    private const ulong BlockBytes = 1 << 17;
    private const uint OpIndirectBuffer = 0x3F;
    private const uint Marker = 0x5A5A_0000;
    private const uint UserWord = Sh.ComputeUserData0 + 4;

    // buffer[group * 64 + thread] = s4.
    private static readonly uint[] StoreUserWord =
        [0x8F068605, 0x4A020006, 0x7E040204, 0xE0702000, 0x80000201, 0xBF810000];

    // The V# at s[0:1]; buffer[thread] = s2 + thread.
    private static readonly uint[] StoreThroughConstants =
        [0xF4080200, 0xFA000000, 0xBF8CC07F, 0x4A020002, 0xE0702000, 0x80020100, 0xBF810000];

    private readonly int _apart = LiveSwitches.CommandsApart.Value;
    private readonly int _constantReads = LiveSwitches.ConstantReads.Value;
    private ulong _submission = 1_000_000;

    public void Dispose()
    {
        LiveSwitches.CommandsApart.SetNow(_apart);
        LiveSwitches.ConstantReads.SetNow(_constantReads);
    }

    public enum Reads { Table, CalledBuffer, Constants }

    private sealed record Scene(ulong Arena, ulong Block, ulong Target)
    {
        // Behind the packets, and in the next block for a called buffer.
        public ulong At(Reads what) => what switch
        {
            Reads.Table => Block + 0xD00,
            Reads.CalledBuffer => Block + BlockBytes + 0x80,
            _ => Block + BlockBytes - 0x200,
        };
    }

    private SceneRig? Begin(int mode, int proofs = 2)
    {
        var rig = CreateRig();
        LiveSwitches.CommandsApart.SetNow(mode);
        if (rig is not null)
        {
            rig.Host.CommandBlocks.ProofsNeeded = proofs;
            // The first dispatch is not sent off alone: what is read behind it is read before the GPU has it.
            rig.Host.AssumeGpuBusy = true;
        }

        return rig;
    }

    private static Scene Make(SceneRig rig)
    {
        var arena = rig.Memory.Allocate(ArenaBytes, BlockBytes);
        return new Scene(arena, arena + (1 << 20), rig.Memory.Allocate(Words * 4, 256));
    }

    // A dispatch that binds the arena from `from` to its end and stores `word` 64 times there, then one that stores the marker
    // to the target, which it has from what lies in the submission's memory.
    private uint[] Run(SceneRig rig, Scene scene, Reads what, ulong from, uint word, uint marker, ulong? outside = null)
    {
        var at = outside ?? scene.At(what);
        var pm4 = rig.Dispatch(new ScenePm4(), StoreUserWord,
            [.. Descriptors.Buffer(from, 4, (uint)((scene.Arena + ArenaBytes - from) / 4)), word], 1);
        // The call behind the flush lets the dispatch be recorded before anything else is read: only then does it count as
        // pending. (A table read while it is still queued asks nobody.)
        var nothing = rig.Memory.Upload<uint>(new ScenePm4().Shader(UserWord, 0).ToArray(), 256);
        pm4.Event(ScenePm4.EventCsPartialFlush, 4);
        if (what != Reads.CalledBuffer) pm4.Packet(OpIndirectBuffer, (uint)nothing, (uint)(nothing >> 32) & 0xFFFF, 3);
        switch (what)
        {
            case Reads.Table:
                rig.Memory.Write<uint>(at, [UserWord, marker]);
                rig.ComputeSetup(pm4, StoreUserWord, [.. Descriptors.Buffer(scene.Target, 4, Words), 0xBAD], Words);
                pm4.Packet(PacketOpcode.SetShaderRegisterIndirect, (uint)at, (uint)(at >> 32), 0, 1).DispatchDirect(1, 1, 1);
                break;
            case Reads.CalledBuffer:
                rig.Memory.Write<uint>(at, new ScenePm4().Shader(UserWord, marker).ToArray());
                rig.ComputeSetup(pm4, StoreUserWord, [.. Descriptors.Buffer(scene.Target, 4, Words), 0xBAD], Words);
                pm4.Packet(OpIndirectBuffer, (uint)at, (uint)(at >> 32) & 0xFFFF, 3).DispatchDirect(1, 1, 1);
                break;
            default:
                rig.Memory.Write<uint>(at, Descriptors.Buffer(scene.Target, 4, Words));
                rig.Dispatch(pm4, StoreThroughConstants, [Descriptors.Lo(at), Descriptors.Hi(at), marker], 1);
                break;
        }

        var words = pm4.ToArray();
        rig.Memory.Write<uint>(scene.Block + 0x80, words);
        rig.Host.CommandStream.EnqueueGraphics(scene.Block + 0x80, (uint)words.Length, _submission++, null);
        rig.Drain();
        // As the next command buffer does it. The guest of these tests stores into the same memory again at once.
        rig.Host.CheckCommandBlocks();
        Output.WriteLine(rig.Host.DescribeCommandBlocks());
        Assert.Empty(rig.Fatals);
        var stored = rig.Read<uint>(scene.Target, (int)Words);
        return what == Reads.Constants ? stored.Select(static (value, lane) => value - (uint)lane).ToArray() : stored;
    }

    [Theory]
    [InlineData(Reads.Table, 1)]
    [InlineData(Reads.CalledBuffer, 1)]
    [InlineData(Reads.Constants, 1)]
    [InlineData(Reads.Table, 0)]
    [InlineData(Reads.CalledBuffer, 0)]
    [InlineData(Reads.Table, 2)]
    [InlineData(Reads.Constants, 2)]
    public void CommandsTheProgramLeavesAloneAreReadWithoutAWait(Reads what, int mode)
    {
        const int proofs = 2;
        using var rig = Begin(mode, proofs);
        if (rig is null) return;
        // The other way to read constants without a wait.
        LiveSwitches.ConstantReads.SetNow(0);
        var scene = Make(rig);
        for (var pass = 0u; pass < 5; pass++)
        {
            var waits = rig.Host.ReadRangeWaits;
            Assert.All(Run(rig, scene, what, scene.Arena, pass, Marker + pass), word => Assert.Equal(Marker + pass, word));
            Assert.All(rig.Read<uint>(scene.Arena, (int)Words), word => Assert.Equal(pass, word));
            Assert.Equal(mode != 1 || pass < proofs, waits != rig.Host.ReadRangeWaits);
        }

        var (same, changed, _, unclear) = rig.Host.CommandBlocks.Checked;
        Assert.Equal((0L, 0L), (changed, unclear));
        Assert.Equal(mode switch { 0 => 0L, 1 => proofs, _ => 5L }, same);
    }

    // The program writes the register table: seen by every wait, and never trusted.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(0)]
    public void AProgramThatWritesTheCommandsIsAlwaysWaitedFor(int mode)
    {
        using var rig = Begin(mode);
        if (rig is null) return;
        var scene = Make(rig);
        for (var pass = 0; pass < 4; pass++)
        {
            var waits = rig.Host.ReadRangeWaits;
            // It fills the table with (UserWord, UserWord) pairs.
            Assert.All(Run(rig, scene, Reads.Table, scene.At(Reads.Table), UserWord, Marker), word => Assert.Equal(UserWord, word));
            Assert.NotEqual(waits, rig.Host.ReadRangeWaits);
        }

        Assert.Equal((mode == 0 ? 0L : 4L, 0L), (rig.Host.CommandBlocks.Checked.Changed, rig.Host.CommandBlocks.Checked.Same));
    }

    // Trusted, and then it does: that submission used the words the guest had written, the next ones wait again.
    [Fact]
    public void ATrustedProgramThatWritesTheCommandsIsWaitedForAgain()
    {
        using var rig = Begin(1);
        if (rig is null) return;
        var scene = Make(rig);
        for (var pass = 0u; pass < 3; pass++) Run(rig, scene, Reads.Table, scene.Arena, pass, Marker + pass);
        Assert.All(Run(rig, scene, Reads.Table, scene.At(Reads.Table), UserWord, Marker + 9), word => Assert.Equal(Marker + 9, word));
        for (var pass = 0; pass < 3; pass++)
        {
            var waits = rig.Host.ReadRangeWaits;
            Assert.All(Run(rig, scene, Reads.Table, scene.At(Reads.Table), UserWord, Marker), word => Assert.Equal(UserWord, word));
            Assert.NotEqual(waits, rig.Host.ReadRangeWaits);
        }

        var (_, changed, _, unclear) = rig.Host.CommandBlocks.Checked;
        // The submission had ended when the first was compared; the waits after it can tell.
        Assert.Equal((3L, 1L), (changed, unclear));
    }

    // In the arena, and in no block a command buffer of the submission lies in.
    [Fact]
    public void ReadsElsewhereInTheArenaAreWaitedFor()
    {
        using var rig = Begin(1);
        if (rig is null) return;
        var scene = Make(rig);
        for (var pass = 0u; pass < 5; pass++)
        {
            var waits = rig.Host.ReadRangeWaits;
            Assert.All(Run(rig, scene, Reads.Table, scene.Arena, pass, Marker + pass, outside: scene.Arena + (2 << 20)),
                word => Assert.Equal(Marker + pass, word));
            Assert.NotEqual(waits, rig.Host.ReadRangeWaits);
        }

        // The submission's own packets behind the dispatch are read as well: what they waited for is what made it trusted.
        Assert.Equal((5L, 0L, 0L, 0L), rig.Host.CommandBlocks.Checked);
    }
}
