// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Constants in an arena a dispatch before their reader binds as writable, in no block a command buffer lies in: what the
/// reader's buffer is resolved from is waited for until the program is known to leave such memory alone
/// (MetalRenderHost.ConstantBlocks.cs, SHARPEMU_METAL_V2_CONSTANTS_APART).
/// </summary>
public sealed class ConstantsApartSceneTests(ITestOutputHelper output) : SceneTestBase(output), IDisposable
{
    private const uint Size = 16;
    private const uint Words = 64;
    private const ulong ArenaBytes = 4 << 20;
    private const ulong BlockBytes = 1 << 17;
    private const uint OpIndirectBuffer = 0x3F;
    private const int Proofs = 2;
    private const int Draws = 1;
    private const int All = 2;
    private const int Compare = 3;

    // buffer[group * 64] = s4, by the first thread of each group alone.
    private static readonly uint[] StoreOneWord =
        [0xBEFE0481, 0x8F068605, 0x4A020006, 0x7E040204, 0xE0702000, 0x80000201, 0xBF810000];

    // The V# at s[0:1]; buffer[thread] = s2 + thread.
    private static readonly uint[] StoreThroughConstants =
        [0xF4080200, 0xFA000000, 0xBF8CC07F, 0x4A020002, 0xE0702000, 0x80020100, 0xBF810000];

    // MRT0 = the four words of record 1 of the buffer whose V# the table at s[4:5] holds.
    private static readonly uint[] ColourThroughConstants =
    [
        0xF4080202, 0xFA000000,    // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x7E020281,                // v_mov_b32_e32 v1, 1
        0xE0382000, 0x80020201,    // buffer_load_dwordx4 v[2:5], v1, s[8:11], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    private static readonly SceneVertex[] Quad =
    [
        SceneVertex.At(-1, -1, 0.5f, 1, 1, 1, 1), SceneVertex.At(1, -1, 0.5f, 1, 1, 1, 1), SceneVertex.At(-1, 1, 0.5f, 1, 1, 1, 1),
        SceneVertex.At(-1, 1, 0.5f, 1, 1, 1, 1), SceneVertex.At(1, -1, 0.5f, 1, 1, 1, 1), SceneVertex.At(1, 1, 0.5f, 1, 1, 1, 1),
    ];

    private readonly int _constantsApart = LiveSwitches.ConstantsApart.Value;
    private readonly int _commandsApart = LiveSwitches.CommandsApart.Value;
    private readonly int _constantReads = LiveSwitches.ConstantReads.Value;
    private ulong _submission = 2_000_000;

    public void Dispose()
    {
        LiveSwitches.ConstantsApart.SetNow(_constantsApart);
        LiveSwitches.CommandsApart.SetNow(_commandsApart);
        LiveSwitches.ConstantReads.SetNow(_constantReads);
    }

    private sealed record Scene(ulong Arena, ulong Constants, ulong[] Sources, ulong Colour, uint[] Mesh)
    {
        public ulong Commands => Arena + BlockBytes + 0x80;

        // The arena behind the commands: no packet read waits for a program that binds it.
        public ulong Behind => Arena + (1 << 20);
    }

    private SceneRig? Begin(int mode)
    {
        var rig = CreateRig();
        LiveSwitches.ConstantsApart.SetNow(mode);
        // The command memory's own rule lets the stream past the dispatch, as in a game.
        LiveSwitches.CommandsApart.SetNow(1);
        LiveSwitches.ConstantReads.SetNow(0);
        if (rig is not null)
        {
            rig.Host.CommandBlocks.ProofsNeeded = Proofs;
            rig.Host.ConstantBlocks.ProofsNeeded = Proofs;
            rig.Host.AssumeGpuBusy = true;
        }

        return rig;
    }

    private static float[] Value(int source) => [(source + 1) / 8f, (source * 3 % 8) / 8f, (source * 5 % 8) / 8f, 1];

    // The arena with the constants in its third megabyte, and buffers whose second record is a colour of their own.
    private static Scene Make(SceneRig rig)
    {
        var arena = rig.Memory.Allocate(ArenaBytes, BlockBytes);
        var sources = new ulong[6];
        for (var index = 0; index < sources.Length; index++)
        {
            sources[index] = rig.Memory.Allocate(Words * 4, 256);
            rig.Memory.Write<float>(sources[index] + 16, Value(index));
        }

        return new Scene(arena, arena + (2 << 20) + 0x740, sources, rig.ColorTarget(Size, Size, 16, 0xFF), rig.UploadMesh(Quad));
    }

    // A dispatch that binds the arena from `from` to its end as writable and stores `word` there, then the reader: a draw or a
    // dispatch that finds its buffer through the constants, which name source `source`. Returns the source it used.
    private int Run(SceneRig rig, Scene scene, bool draw, ulong from, uint word, int source)
    {
        rig.Memory.Write<uint>(scene.Constants, Descriptors.Buffer(scene.Sources[source], 16, Words / 4));
        var pm4 = rig.Dispatch(new ScenePm4(), StoreOneWord, [.. Descriptors.Buffer(from, 4, (uint)((scene.Arena + ArenaBytes - from) / 4)), word], 1);
        // The dispatch is recorded before anything behind it is read.
        var nothing = rig.Memory.Upload<uint>(new ScenePm4().Shader(Sh.ComputeUserData0 + 4, 0).ToArray(), 256);
        pm4.Event(ScenePm4.EventCsPartialFlush, 4).Packet(OpIndirectBuffer, (uint)nothing, (uint)(nothing >> 32) & 0xFFFF, 3);
        if (draw)
        {
            var state = new SceneState(Size, Size).ColorTarget(0, scene.Colour, Size, Size, format: 14, numberType: 7);
            state.VertexShader(rig.Program(ScenePrograms.FetchVertex), scene.Mesh);
            state.PixelShader(rig.Program(ColourThroughConstants),
                [0, 0, 0, 0, Descriptors.Lo(scene.Constants), Descriptors.Hi(scene.Constants)]);
            state.Emit(pm4);
            pm4.NumInstances(1);
            pm4.DrawAuto((uint)Quad.Length);
        }
        else
        {
            rig.Dispatch(pm4, StoreThroughConstants, [Descriptors.Lo(scene.Constants), Descriptors.Hi(scene.Constants), 0xA000_0000], 1);
        }

        var words = pm4.ToArray();
        rig.Memory.Write<uint>(scene.Commands, words);
        rig.Host.CommandStream.EnqueueGraphics(scene.Commands, (uint)words.Length, _submission++, null);
        rig.Drain();
        // As the next command buffer does it. The guest of these tests stores into the same memory again at once.
        rig.Host.CheckCommandBlocks();
        Output.WriteLine(rig.Host.DescribeConstantBlocks());
        Assert.Empty(rig.Fatals);
        Assert.Equal(0, rig.Host.ConstantBlocks.Count);
        if (!draw)
        {
            // buffer[thread] with a stride of 16: the first word of each record.
            var used = Array.FindIndex(scene.Sources, at => rig.Read<uint>(at, 1)[0] == 0xA000_0000);
            rig.Memory.Write<uint>(scene.Sources[used], [0u]);
            return used;
        }

        var pixels = MemoryMarshal.Cast<byte, float>(rig.ReadImage(scene.Colour, Size, Size, 16));
        var colour = pixels.Slice(((8 * (int)Size) + 8) * 4, 4).ToArray();
        return Enumerable.Range(0, scene.Sources.Length).Single(index => Value(index).SequenceEqual(colour));
    }

    [Theory]
    [InlineData(true, Draws, true)]
    [InlineData(true, All, true)]
    [InlineData(false, All, true)]
    [InlineData(false, Draws, false)]
    [InlineData(true, Compare, false)]
    [InlineData(false, Compare, false)]
    [InlineData(true, 0, false)]
    [InlineData(false, 0, false)]
    public void ConstantsTheProgramLeavesAloneAreReadWithoutAWait(bool draw, int mode, bool withoutAWait)
    {
        using var rig = Begin(mode);
        if (rig is null) return;
        var scene = Make(rig);
        const int passes = 5;
        for (var pass = 0; pass < passes; pass++)
        {
            var waits = rig.Host.ReadRangeWaits;
            // The same source twice: what was resolved for the first is compared with memory for the second.
            Assert.Equal(pass / 2, Run(rig, scene, draw, scene.Behind, (uint)pass + 7, pass / 2));
            Assert.Equal((uint)pass + 7, rig.Read<uint>(scene.Behind, 1)[0]);
            Assert.Equal(!withoutAWait || pass < Proofs, waits != rig.Host.ReadRangeWaits);
        }

        var (same, changed, _, unclear) = rig.Host.ConstantBlocks.Checked;
        Assert.Equal((0L, 0L), (changed, unclear));
        Assert.Equal(withoutAWait ? Proofs : mode == Compare ? passes : 0, same);
    }

    // The arena from its start, commands included: they are read first, and what proves itself there is not trusted here.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ProofsOverCommandMemoryDoNotCount(bool draw)
    {
        using var rig = Begin(All);
        if (rig is null) return;
        var scene = Make(rig);
        for (var pass = 0; pass < 6; pass++)
        {
            var waits = rig.Host.ReadRangeWaits;
            Assert.Equal(pass, Run(rig, scene, draw, scene.Arena, (uint)pass + 7, pass));
            Assert.Equal(pass < 2 * Proofs, waits != rig.Host.ReadRangeWaits);
        }

        // The waits for the constants compare the commands that were read without one as well.
        Assert.Equal((2L * Proofs, (long)Proofs), (rig.Host.CommandBlocks.Checked.Same, rig.Host.ConstantBlocks.Checked.Same));
    }

    // The program makes the constants: every wait sees it, and it is never trusted.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AProgramThatMakesTheConstantsIsAlwaysWaitedFor(bool draw)
    {
        using var rig = Begin(All);
        if (rig is null) return;
        var scene = Make(rig);
        for (var pass = 0; pass < 4; pass++)
        {
            var waits = rig.Host.ReadRangeWaits;
            Assert.Equal(pass + 1, Run(rig, scene, draw, scene.Constants, (uint)scene.Sources[pass + 1], 0));
            Assert.NotEqual(waits, rig.Host.ReadRangeWaits);
        }

        Assert.Equal((4L, 0L), (rig.Host.ConstantBlocks.Checked.Changed, rig.Host.ConstantBlocks.Checked.Same));
    }

    // Trusted, and then it does: that draw used the words the guest had written, the next ones wait again.
    [Fact]
    public void ATrustedProgramThatMakesTheConstantsIsWaitedForAgain()
    {
        using var rig = Begin(Draws);
        if (rig is null) return;
        var scene = Make(rig);
        for (var pass = 0; pass < 3; pass++) Assert.Equal(pass, Run(rig, scene, true, scene.Behind, 9, pass));
        Assert.Equal(0, Run(rig, scene, true, scene.Constants, (uint)scene.Sources[5], 0));
        for (var pass = 0; pass < 3; pass++)
        {
            var waits = rig.Host.ReadRangeWaits;
            Assert.Equal(5, Run(rig, scene, true, scene.Constants, (uint)scene.Sources[5], 0));
            Assert.NotEqual(waits, rig.Host.ReadRangeWaits);
        }

        // The submission had ended when the first was compared; the waits after it can tell.
        Assert.Equal((3L, 1L), (rig.Host.ConstantBlocks.Checked.Changed, rig.Host.ConstantBlocks.Checked.Unclear));
    }
}
