// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.ShaderCompiler.Resources;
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

    // The same, s5 bytes further on.
    private static readonly uint[] StoreOneWordAt =
        [0xBEFE0481, 0x8F078606, 0x4A020007, 0x7E040204, 0xE0702000, 0x05000201, 0xBF810000];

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
    private readonly int _finalRecords = LiveSwitches.DirectFinalRecords.Value;
    private ulong _submission = 2_000_000;

    public void Dispose()
    {
        LiveSwitches.ConstantsApart.SetNow(_constantsApart);
        LiveSwitches.CommandsApart.SetNow(_commandsApart);
        LiveSwitches.ConstantReads.SetNow(_constantReads);
        LiveSwitches.DirectFinalRecords.SetNow(_finalRecords);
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
            State(rig, scene, pm4).DrawAuto((uint)Quad.Length);
        }
        else
        {
            rig.Dispatch(pm4, StoreThroughConstants, [Descriptors.Lo(scene.Constants), Descriptors.Hi(scene.Constants), 0xA000_0000], 1);
        }

        Submit(rig, scene, pm4);
        if (!draw)
        {
            // buffer[thread] with a stride of 16: the first word of each record.
            var used = Array.FindIndex(scene.Sources, at => rig.Read<uint>(at, 1)[0] == 0xA000_0000);
            rig.Memory.Write<uint>(scene.Sources[used], [0u]);
            return used;
        }

        return DrawnSource(rig, scene);
    }

    private static ScenePm4 State(SceneRig rig, Scene scene, ScenePm4 pm4)
    {
        var state = new SceneState(Size, Size).ColorTarget(0, scene.Colour, Size, Size, format: 14, numberType: 7);
        state.VertexShader(rig.Program(ScenePrograms.FetchVertex), scene.Mesh);
        state.PixelShader(rig.Program(ColourThroughConstants),
            [0, 0, 0, 0, Descriptors.Lo(scene.Constants), Descriptors.Hi(scene.Constants)]);
        state.Emit(pm4);
        return pm4.NumInstances(1);
    }

    private void Submit(SceneRig rig, Scene scene, ScenePm4 pm4)
    {
        var words = pm4.ToArray();
        rig.Memory.Write<uint>(scene.Commands, words);
        rig.Host.CommandStream.EnqueueGraphics(scene.Commands, (uint)words.Length, _submission++, null);
        rig.Drain();
        // As the next command buffer does it. The guest of these tests stores into the same memory again at once.
        rig.Host.CheckCommandBlocks();
        Output.WriteLine(rig.Host.DescribeConstantBlocks());
        Output.WriteLine(rig.Host.DescribeCommandBlocks());
        Assert.Empty(rig.Fatals);
        Assert.Equal(0, rig.Host.ConstantBlocks.Count);
    }

    // The source the picture was drawn from, -1 for none.
    private static int DrawnSource(SceneRig rig, Scene scene)
    {
        var pixels = MemoryMarshal.Cast<byte, float>(rig.ReadImage(scene.Colour, Size, Size, 16));
        var colour = pixels.Slice(((8 * (int)Size) + 8) * 4, 4).ToArray();
        return Array.FindIndex(scene.Sources, at => Value(Array.IndexOf(scene.Sources, at)).SequenceEqual(colour));
    }

    // The program stores the index count of a draw's record, in a block that no read waited for: one behind the constants, or a
    // called command buffer's behind a register table. The table or the draw's constants are read without a wait once the
    // program is trusted. Then the draw asks whether its record is final, and has to hear that it is not.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ARecordTheProgramMakesIsNeverTakenForFinal(bool besideCommands)
    {
        using var rig = Begin(besideCommands ? 0 : Draws);
        if (rig is null) return;
        LiveSwitches.DirectFinalRecords.SetNow(1);
        var scene = Make(rig);
        if (besideCommands) scene = scene with { Constants = rig.Memory.Allocate(256, 256) };
        var called = scene.Arena + (2 * BlockBytes);
        // Far from anything that is read of the block.
        var record = (besideCommands ? called : (scene.Constants & ~(BlockBytes - 1)) + BlockBytes) + 0x10000;
        var table = scene.Commands + 0x1000;
        var from = besideCommands ? scene.Arena : scene.Behind;
        var indices = rig.Memory.Upload<ushort>([0, 1, 2, 3, 4, 5]);
        var nothing = rig.Memory.Upload<uint>(new ScenePm4().Shader(Sh.ComputeUserData0 + 4, 0).ToArray(), 256);
        rig.Memory.Write<uint>(called, new ScenePm4().Shader(Sh.ComputeUserData0 + 4, 0).ToArray());
        rig.Memory.Write<uint>(table, [Sh.ComputeUserData0 + 4, 0]);
        var trusted = 0;
        for (var pass = 0; pass < 6; pass++)
        {
            rig.Memory.Write<uint>(scene.Constants, Descriptors.Buffer(scene.Sources[pass], 16, Words / 4));
            rig.Memory.Write<uint>(record, [0, 1, 0, 0, 0]);
            var pm4 = rig.Dispatch(new ScenePm4(), StoreOneWordAt,
                [.. Descriptors.Buffer(from, 4, (uint)((scene.Arena + ArenaBytes - from) / 4)), (uint)Quad.Length, (uint)(record - from)], 1);
            pm4.Event(ScenePm4.EventCsPartialFlush, 4).Packet(OpIndirectBuffer, (uint)nothing, (uint)(nothing >> 32) & 0xFFFF, 3);
            if (besideCommands)
            {
                pm4.Packet(PacketOpcode.SetShaderRegisterIndirect, (uint)table, (uint)(table >> 32), 0, 1)
                    .Packet(OpIndirectBuffer, (uint)called, (uint)(called >> 32) & 0xFFFF, 3);
            }

            State(rig, scene, pm4).IndexType(0).Packet(ScenePm4.OpIndexBase, (uint)indices, (uint)(indices >> 32))
                .Packet(ScenePm4.OpIndexBufferSize, 6).SetIndirectBase(record, compute: false).Packet(ScenePm4.OpDrawIndexIndirect, 0u, 0u, 0u, 2u);
            var waits = rig.Host.ReadRangeWaits;
            Submit(rig, scene, pm4);
            Assert.Equal((uint)Quad.Length, rig.Read<uint>(record, 1)[0]);
            Assert.Equal(pass, DrawnSource(rig, scene));
            trusted += waits == rig.Host.ReadRangeWaits ? 1 : 0;
        }

        // It was trusted where it leaves everything alone.
        Assert.Equal(6 - Proofs, trusted);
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

    // The program makes a record in the block of the constants every time, never in the same place: in another page they are read
    // without a wait all the same, in their own they never are.
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void ARecordMadeBesideTheConstantsIsWaitedForInItsPageAlone(bool draw, bool samePage)
    {
        using var rig = Begin(All);
        if (rig is null) return;
        var scene = Make(rig);
        var block = scene.Constants & ~(BlockBytes - 1);
        scene = scene with { Constants = block + 0x18740 };
        for (var pass = 0; pass < 6; pass++)
        {
            var record = block + (samePage ? 0x18000ul : 0x10000) + ((ulong)pass * 0x40);
            var waits = rig.Host.ReadRangeWaits;
            Assert.Equal(pass / 2, Run(rig, scene, draw, record, (uint)pass + 7, pass / 2));
            Assert.Equal((uint)pass + 7, rig.Read<uint>(record, 1)[0]);
            Assert.Equal(samePage || pass < Proofs, waits != rig.Host.ReadRangeWaits);
        }

        var (same, changed, _, unclear) = rig.Host.ConstantBlocks.Checked;
        Assert.Equal((0L, 0L, 0L), (changed, unclear, rig.Host.ConstantBlocks.ChangedAround));
        Assert.Equal(samePage ? 6 : Proofs, same);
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

    // Seven programs bind the arena as writable on the graphics queue, and a dispatch on a compute queue of its own finds its buffer
    // through constants in there. Once the constants change behind all of them, and nothing tells which one did it: each needs
    // twice the proofs, and then the dispatch does not wait any more.
    [Fact]
    public void ADispatchOnAnotherQueueStopsWaitingForSevenProgramsAfterAChangeBehindThem()
    {
        using var rig = Begin(All);
        if (rig is null) return;
        var scene = Make(rig);
        // A GPU that is done before the reader is looked at leaves nothing to wait for: no comparison, and no proof.
        for (var pass = 0; pass < 200 && rig.Host.ConstantBlocks.Checked.Changed == 0; pass++)
        {
            Assert.Equal(5, RunBehindSeven(rig, scene, scene.Constants, (uint)scene.Sources[5], 0).Source);
        }

        Assert.Equal((1L, 0L), (rig.Host.ConstantBlocks.Checked.Changed, rig.Host.ConstantBlocks.Checked.Unclear));
        AssertWriters(rig, ":proving*1");
        // Counted by the comparisons: one can be made without a wait, when the GPU is done just before the reader would wait for it.
        var passes = 0;
        for (; passes < 200 && rig.Host.ConstantBlocks.Checked.Same < 2 * Proofs; passes++)
        {
            Assert.Equal(passes % 5, RunBehindSeven(rig, scene, scene.Behind, (uint)passes + 7, passes % 5).Source);
        }

        Assert.Equal(2L * Proofs, rig.Host.ConstantBlocks.Checked.Same);
        for (var pass = passes; pass < passes + 3; pass++)
        {
            Assert.Equal((pass % 5, false), RunBehindSeven(rig, scene, scene.Behind, (uint)pass + 7, pass % 5));
        }

        AssertWriters(rig, ":trusted*1");
        Assert.Contains("proving:", rig.Host.DescribeConstantBlocks());
    }

    private static void AssertWriters(SceneRig rig, string state)
    {
        var line = rig.Host.DescribeConstantBlocks();
        Assert.Equal(7, line[line.IndexOf("writers=[", StringComparison.Ordinal)..].Split(state).Length - 1);
    }

    // The same program seven times, told apart by no-ops before its end.
    private static uint[] Seventh(int index) => [.. StoreOneWord[..^1], .. Enumerable.Repeat(0xBF800000u, index), StoreOneWord[^1]];

    // The last of them stores `word` at `from`, the others elsewhere. Returns the source the dispatch used, and whether it waited.
    private (int Source, bool Waited) RunBehindSeven(SceneRig rig, Scene scene, ulong from, uint word, int source)
    {
        rig.Memory.Write<uint>(scene.Constants, Descriptors.Buffer(scene.Sources[source], 16, Words / 4));
        var waits = rig.Host.ReadRangeWaits;
        var pm4 = new ScenePm4();
        for (var index = 0; index < 7; index++)
        {
            var start = index == 6 ? from : scene.Behind + 0x100 + ((ulong)index * 0x100);
            rig.Dispatch(pm4, Seventh(index), [.. Descriptors.Buffer(start, 4, (uint)((scene.Arena + ArenaBytes - start) / 4)), word], 1);
        }

        rig.Enqueue(pm4.ToArray());
        var reader = rig.Dispatch(new ScenePm4(), StoreThroughConstants, [Descriptors.Lo(scene.Constants), Descriptors.Hi(scene.Constants), 0xA000_0000], 1);
        rig.Enqueue(reader.ToArray(), queue: 0x20);
        rig.Drain();
        var waited = waits != rig.Host.ReadRangeWaits;
        rig.Host.CheckCommandBlocks();
        Output.WriteLine(rig.Host.DescribeConstantBlocks());
        Assert.Empty(rig.Fatals);
        var used = Array.FindIndex(scene.Sources, at => rig.Read<uint>(at, 1)[0] == 0xA000_0000);
        rig.Memory.Write<uint>(scene.Sources[used], [0u]);
        return (used, waited);
    }

    // The callers of a small read that waits, for a line that names each reader once: looked up once for a program, and for the
    // stream's own reads the first times and a few of the rest.
    [Fact]
    public void AWaitingReadIsLookedUpOnceForAProgram()
    {
        using var rig = CreateRig();
        if (rig is null) return;
        try
        {
            MaterializingShader.Hash = 0x51;
            Assert.True(rig.Host.LooksAtSmallReadWait());
            for (var read = 0; read < 1000; read++) Assert.False(rig.Host.LooksAtSmallReadWait());
            MaterializingShader.Hash = 0x52;
            Assert.True(rig.Host.LooksAtSmallReadWait());
        }
        finally
        {
            MaterializingShader.Hash = 0;
        }

        Assert.Equal(256 + 4, Enumerable.Range(0, 512).Count(_ => rig.Host.LooksAtSmallReadWait()));
    }
}
