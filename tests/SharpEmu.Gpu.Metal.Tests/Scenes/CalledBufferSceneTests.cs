// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.HLE.Diagnostics;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A command buffer the GPU builds and the stream then calls: the call executes what the GPU wrote, whether everything queued
/// runs before the read or only the work that may have stored into it (SHARPEMU_METAL_V2_CALL_READ_POSITION).
/// </summary>
public sealed class CalledBufferSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint Threads = 64;
    private const uint OpIndirectBuffer = 0x3F;
    private const uint FirstWord = Sh.ComputeUserData0 + 4;

    private readonly int _position = LiveSwitches.CallReadPosition.Value;

    public void Dispose() => LiveSwitches.CallReadPosition.SetNow(_position);

    // One group writes {x, y, z} over the three words at the address.
    private static ScenePm4 Writes(SceneRig rig, ScenePm4 pm4, ulong address, uint x, uint y, uint z) =>
        rig.ComputeSetup(pm4, ComputeScenePrograms.WriteDispatchArgs, [.. Descriptors.Buffer(address, 4, 3, 20), x, y, z], Threads);

    private static uint Header(uint opcode, uint payload) => 0xC000_0000u | ((payload - 1) << 16) | (opcode << 8);

    // One SET_SH_REG packet: it sets the first word the dispatch after the call writes.
    private static ulong Called(SceneRig rig) => rig.Memory.Upload<uint>([Header(ScenePm4.OpSetShReg, 2), FirstWord, 0x11], 256);

    private static ScenePm4 Call(ScenePm4 pm4, ulong called) => pm4.Packet(OpIndirectBuffer, (uint)called, (uint)(called >> 32) & 0xFFFF, 3);

    private static int Count(string counters, string name) => int.Parse(Regex.Match(counters, name + @":(\d+)").Groups[1].Value);

    // The GPU writes the packet the call executes, before the packet that orders the call or after it: nothing on the
    // hardware makes the stream wait for the second, but it is what the host's own rule waited for, and what a host that
    // hands the call an earlier buffer would get wrong first. between: dispatches queued after it, which may store anywhere.
    [Theory]
    [InlineData(0, false, 24)]
    [InlineData(1, false, 0)]
    [InlineData(1, false, 24)]
    [InlineData(1, true, 0)]
    [InlineData(1, true, 24)]
    [InlineData(2, false, 24)]
    [InlineData(2, true, 0)]
    public void ACallExecutesTheBufferTheGpuBuilt(int byPosition, bool afterTheOrder, int between)
    {
        LiveSwitches.CallReadPosition.SetNow(byPosition);
        using var rig = CreateRig();
        if (rig is null) return;
        var called = Called(rig);
        var result = rig.Memory.Upload<uint>([0, 0, 0], 256);
        var scratch = rig.Memory.Upload<uint>(new uint[3 * 64], 256);
        var pm4 = new ScenePm4();
        if (afterTheOrder) pm4.Event(ScenePm4.EventCsPartialFlush, 4);
        Writes(rig, pm4, called, Header(ScenePm4.OpSetShReg, 2), FirstWord, 0x77).DispatchDirect(1, 1, 1);
        if (!afterTheOrder) pm4.Event(ScenePm4.EventCsPartialFlush, 4);
        for (var index = 0u; index < between; index++)
        {
            Writes(rig, pm4, scratch + (index * 12), index, index + 1, index + 2).DispatchDirect(1, 1, 1);
        }

        Writes(rig, pm4, result, 0x33, 0x44, 0x55);
        Call(pm4, called).DispatchDirect(1, 1, 1);
        _ = rig.Host.TakeCallReadCounters();
        rig.Submit(pm4);
        var counters = rig.Host.TakeCallReadCounters();
        Output.WriteLine($"position={byPosition} after={afterTheOrder} between={between} {counters}");
        Assert.Empty(rig.Fatals);
        Assert.Equal([0x77u, 0x44u, 0x55u], rig.Read<uint>(result, 3));
        for (var index = 0u; index < between; index++)
        {
            Assert.Equal([index, index + 1, index + 2], rig.Read<uint>(scratch + (index * 12), 3));
        }

        if (!rig.Host.UsesCommandThread) return;
        Assert.Equal(1, Count(counters, "behind"));
        Assert.Equal(0, Count(counters, "differed"));
    }

    // Draws whose programs store nothing can have built no buffer: once they are known, a call leaves them queued. The first
    // submission teaches the host the programs. =verify compares a buffer only while the GPU owes it nothing.
    [Theory]
    [InlineData(0, true)]
    [InlineData(1, true)]
    [InlineData(2, true)]
    [InlineData(1, false)]
    [InlineData(2, false)]
    public void ACallLeavesTheDrawsThatStoreNothingQueued(int byPosition, bool builtByTheGpu)
    {
        const uint size = 16;
        const int draws = 24;
        LiveSwitches.CallReadPosition.SetNow(byPosition);
        using var rig = CreateRig();
        if (rig is null) return;
        var called = Called(rig);
        var result = rig.Memory.Upload<uint>([0, 0, 0], 256);
        var target = rig.ColorTarget(size, size);
        ScenePm4 Draw(ScenePm4 pm4, float red) =>
            rig.DrawMesh(pm4, new SceneState(size, size).ColorTarget(0, target, size, size), SceneDraws.Quad(0.5f, red, 0, 0));
        rig.Submit(Draw(new ScenePm4(), 0.25f));

        var pm4 = new ScenePm4();
        if (builtByTheGpu) Writes(rig, pm4, called, Header(ScenePm4.OpSetShReg, 2), FirstWord, 0x77).DispatchDirect(1, 1, 1);
        pm4.Event(ScenePm4.EventCsPartialFlush, 4);
        for (var index = 0; index < draws; index++) Draw(pm4, index == draws - 1 ? 1f : 0.5f);
        Writes(rig, pm4, result, 0x33, 0x44, 0x55);
        Call(pm4, called).DispatchDirect(1, 1, 1);
        _ = rig.Host.TakeCallReadCounters();
        rig.Submit(pm4);
        var counters = rig.Host.TakeCallReadCounters();
        Output.WriteLine($"position={byPosition} gpu={builtByTheGpu} {counters}");
        Assert.Empty(rig.Fatals);
        Assert.Equal([builtByTheGpu ? 0x77u : 0x11u, 0x44u, 0x55u], rig.Read<uint>(result, 3));
        Assert.All(rig.ReadImage<uint>(target, size, size), pixel => Assert.Equal(0xFF0000FFu, pixel));
        if (!rig.Host.UsesCommandThread) return;
        // The worker may have run some of them by then: what is left is a part of them, and never the dispatch's side.
        Assert.Equal(1, Count(counters, "behind"));
        Assert.Equal(0, Count(counters, "draw"));
        Assert.Equal(0, Count(counters, "named"));
        Assert.Equal(byPosition == 2 && !builtByTheGpu ? 1 : 0, Count(counters, "verified"));
        Assert.Equal(0, Count(counters, "differed"));
    }

    // A draw whose pixel program stores is one of the writers a call waits for, known or not: it writes the packet's last
    // word, after the order, and the call executes that.
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void ACallExecutesWhatADrawStoredIntoIt(int byPosition)
    {
        const uint size = 16;
        LiveSwitches.CallReadPosition.SetNow(byPosition);
        using var rig = CreateRig();
        if (rig is null) return;
        var called = Called(rig);
        var elsewhere = rig.Memory.Upload<uint>([0], 256);
        var result = rig.Memory.Upload<uint>([0, 0, 0], 256);
        var target = rig.ColorTarget(size, size);
        ScenePm4 Draw(ScenePm4 pm4, ulong address, uint word) =>
            rig.DrawMesh(pm4, new SceneState(size, size).ColorTarget(0, target, size, size), SceneDraws.Quad(0.5f, 1, 0, 0),
                ScenePrograms.StoreUserWordColor, [.. Descriptors.Buffer(address, 4, 1, 20), word]);
        // The first submission teaches the host the programs.
        rig.Submit(Draw(new ScenePm4(), elsewhere, 0x22));

        var pm4 = new ScenePm4();
        pm4.Event(ScenePm4.EventCsPartialFlush, 4);
        Draw(pm4, called + 8, 0x77);
        Writes(rig, pm4, result, 0x33, 0x44, 0x55);
        Call(pm4, called).DispatchDirect(1, 1, 1);
        _ = rig.Host.TakeCallReadCounters();
        rig.Submit(pm4);
        var counters = rig.Host.TakeCallReadCounters();
        Output.WriteLine($"position={byPosition} {counters}");
        Assert.Empty(rig.Fatals);
        Assert.Equal([0x22u], rig.Read<uint>(elsewhere, 1));
        Assert.Equal([0x77u, 0x44u, 0x55u], rig.Read<uint>(result, 3));
        if (rig.Host.UsesCommandThread) Assert.Equal(0, Count(counters, "differed"));
    }

    // Stores that name their range are found by it: a command-processor write, and an end-of-pipe label, over the called
    // buffer, with work queued behind them.
    [Theory]
    [InlineData(0, false)]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(0, true)]
    [InlineData(1, true)]
    public void ACallExecutesWhatTheStreamItselfWroteOverIt(int byPosition, bool label)
    {
        LiveSwitches.CallReadPosition.SetNow(byPosition);
        using var rig = CreateRig();
        if (rig is null) return;
        var called = Called(rig);
        var result = rig.Memory.Upload<uint>([0, 0, 0], 256);
        var other = rig.Memory.Upload<uint>([0, 0, 0], 256);
        var pm4 = new ScenePm4();
        if (label)
        {
            Writes(rig, pm4, other, 1, 2, 3).DispatchDirect(1, 1, 1);
            // A 32-bit release: the end-of-pipe label over the packet's last word.
            pm4.Packet(0x49, 0x28u | (5u << 8), 1u << 29, (uint)(called + 8), (uint)((called + 8) >> 32), 0x99, 0, 0);
            pm4.Event(ScenePm4.EventCsPartialFlush, 4);
        }
        else
        {
            pm4.Packet(ScenePm4.OpWriteData, 5u << 8, (uint)(called + 8), (uint)((called + 8) >> 32), 0x99);
            Writes(rig, pm4, other, 1, 2, 3).DispatchDirect(1, 1, 1);
        }

        Writes(rig, pm4, result, 0x33, 0x44, 0x55);
        Call(pm4, called).DispatchDirect(1, 1, 1);
        rig.Submit(pm4);
        Output.WriteLine(rig.Host.TakeCallReadCounters());
        Assert.Empty(rig.Fatals);
        Assert.Equal([0x99u, 0x44u, 0x55u], rig.Read<uint>(result, 3));
        Assert.Equal([1u, 2u, 3u], rig.Read<uint>(other, 3));
    }
}
