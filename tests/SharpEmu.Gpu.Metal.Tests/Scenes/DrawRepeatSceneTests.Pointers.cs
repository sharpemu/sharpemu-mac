// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// Draws whose programs read guest memory through device addresses (SHARPEMU_DRAW_REPLAY_POINTER_READS): replayed, kept as
// recipes and drawn as deltas with their ranges bound again, they render what the full path does. Every scene is drawn with the
// switch at 0, on and verify, with and without deltas.
public sealed partial class DrawRepeatSceneTests
{
    private const ulong Mebibyte = 0x10_0000;

    // MRT0 = the four floats at the pointer in s[0:1].
    private static readonly uint[] PointerColour =
    [
        0x7E0C0280,                // v_mov_b32_e32 v6, 0
        0xDC388000, 0x02000006,    // global_load_dwordx4 v[2:5], v6, s[0:1]
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    // The same with red and green swapped.
    private static readonly uint[] SwappedPointerColour = [.. PointerColour[..5], 0x05040203, PointerColour[6]];

    // PointerColour, and the first word stored to the pointer in s[2:3].
    private static readonly uint[] StoringPointerColour =
        [.. PointerColour[..4], 0xDC708000, 0x00020206, .. PointerColour[4..]];

    // The position of a vertex is the float4 at its index behind the pointer in s[8:9].
    private static readonly uint[] PointerPosition =
    [
        0x340C0A84,                // v_lshlrev_b32_e32 v6, 4, v5
        0xDC388000, 0x00080006,    // global_load_dwordx4 v[0:3], v6, s[8:9]
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF80008CF, 0x03020100,    // exp pos0 v0, v1, v2, v3 done
        0xF800020F, 0x03020100,    // exp param0 v0, v1, v2, v3
        0xBF810000,                // s_endpgm
    ];

    private static uint[] Pointer(ulong address) => [Descriptors.Lo(address), Descriptors.Hi(address)];

    private sealed record PointerRun(byte[] Image, Dictionary<string, long> Counters);

    // One rendering of the scene: pointers 0, 1 or 2 (verify), with deltas or without.
    private PointerRun RenderPointers(int pointers, bool deltas, bool ownMemory, Action<SceneRig, StripeMesh> draw)
    {
        var saved = LiveSwitches.DrawReplayPointerReads.Value;
        using var modes = new DeltaModes(deltas ? DrawDelta.DeltaMode.On : DrawDelta.DeltaMode.Off);
        try
        {
            LiveSwitches.DrawReplayPointerReads.SetNow(pointers);
            using var rig = CreateRig(ownMemory)!;
            _ = RenderRecorderStatistics.TakeInPlaceReport();
            var mesh = new StripeMesh(rig);
            draw(rig, mesh);
            Assert.Empty(rig.Fatals);
            return new PointerRun(mesh.Image(), TakePointerCounters($"pointers={pointers} deltas={deltas}"));
        }
        finally
        {
            LiveSwitches.DrawReplayPointerReads.SetNow(saved);
        }
    }

    // The draws' counters and the recorder's, by name; of a name both have, the draws'.
    private Dictionary<string, long> TakePointerCounters(string what)
    {
        var report = $"{DrawRepeat.TakeReport()} | {RenderRecorderStatistics.TakeInPlaceReport()}";
        Output.WriteLine($"{what}: {report}");
        var counters = new Dictionary<string, long>();
        foreach (System.Text.RegularExpressions.Match match in System.Text.RegularExpressions.Regex.Matches(report, @"(?<name>[a-z_]+)[=:](?<value>\d+)"))
        {
            var name = match.Groups["name"].Value;
            counters.TryAdd(name, long.Parse(match.Groups["value"].Value));
        }

        return counters;
    }

    // Draws the scene each way and compares the images. The counters: replays alone, deltas, verify.
    private (Dictionary<string, long> Replays, Dictionary<string, long> Deltas, Dictionary<string, long> Verify) CompareWithTheFullPath(
        bool ownMemory, Action<SceneRig, StripeMesh> draw)
    {
        var off = RenderPointers(0, deltas: true, ownMemory, draw);
        var replays = RenderPointers(1, deltas: false, ownMemory, draw);
        var deltas = RenderPointers(1, deltas: true, ownMemory, draw);
        var verify = RenderPointers(2, deltas: true, ownMemory, draw);
        Assert.Equal(off.Image, replays.Image);
        Assert.Equal(off.Image, deltas.Image);
        Assert.Equal(off.Image, verify.Image);
        Assert.Equal(0, off.Counters["pointer_replays"]);
        Assert.Equal(0, off.Counters["pointer_verified"]);
        Assert.Equal(0, verify.Counters["pointer_replays"]);
        return (replays.Counters, deltas.Counters, verify.Counters);
    }

    private bool SkipsPointerScenes()
    {
        if (CreateRig() is not { } probe || ReplayOff) return true;
        probe.Dispose();
        return false;
    }

    // Each stripe's pointer is its own, so its range moves with the user data. The first draw of each frame acquires the
    // target; the ones after it are replays, or deltas.
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void DrawsWhosePointersMoveAreReplayedWithTheirOwnRanges(bool vertex, bool pixel)
    {
        if (SkipsPointerScenes()) return;
        void Draw(SceneRig rig, StripeMesh mesh)
        {
            var positions = mesh.Positions;
            var position = rig.Program(PointerPosition);
            for (var frame = 0; frame < DeltaFrames; frame++)
            {
                var pm4 = new ScenePm4();
                for (var stripe = 0; stripe < Stripes; stripe++)
                {
                    var colour = DeltaColour((frame * Stripes) + stripe);
                    uint[] pixelData = pixel ? Pointer(rig.Memory.Upload<float>(colour)) : [.. colour.Select(SceneState.F)];
                    if (stripe == 0)
                    {
                        if (vertex) mesh.Programs(pm4, position, Pointer(rig.Memory.Upload<float>(positions)), pixel ? PointerColour : ConstantColor, pixelData);
                        else mesh.Programs(pm4, PointerColour, pixelData);
                    }
                    else
                    {
                        pm4.Shader(Sh.UserDataPs0, pixelData);
                        if (vertex) pm4.Shader(Sh.UserDataGs0, Pointer(rig.Memory.Upload<float>(positions)));
                    }

                    mesh.Stripe(pm4, stripe);
                }

                rig.Submit(pm4);
                for (var stripe = 0; stripe < Stripes; stripe++)
                {
                    Assert.Equal(DeltaColour((frame * Stripes) + stripe), mesh.Pixel(stripe * 2));
                }
            }
        }

        const int following = DeltaFrames * (Stripes - 1);
        var (replays, deltas, verify) = CompareWithTheFullPath(ownMemory: false, Draw);
        Assert.Equal(0, replays["deltas"]);
        Assert.InRange(replays["pointer_replays"], following - DeltaFrames, following);
        Assert.InRange(deltas["deltas"], following - DeltaFrames, following);
        Assert.InRange(deltas["pointer_replays"], deltas["deltas"], following);
        Assert.InRange(verify["pointer_verified"], following - DeltaFrames, following);
        Assert.InRange(verify["delta_pointer_reads"], 1, following);
    }

    // A pointer is planned to the end of its mapping, so going down the block each stripe's range starts in a window no draw of
    // the command buffer named before it: unnamed, its load would read zero.
    [Fact]
    public void AWindowTheCommandBufferDidNotNameIsNamedByTheReplay()
    {
        if (SkipsPointerScenes()) return;
        var (_, deltas, verify) = CompareWithTheFullPath(ownMemory: true, static (rig, mesh) =>
        {
            ulong[] offsets = [76, 72, 40, 36];
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < offsets.Length; stripe++)
            {
                var colour = rig.Memory.Origin + (offsets[stripe] * Mebibyte);
                rig.Memory.Write<float>(colour, DeltaColour(stripe));
                if (stripe == 0) mesh.Programs(pm4, PointerColour, Pointer(colour));
                else pm4.Shader(Sh.UserDataPs0, Pointer(colour));
                mesh.Stripe(pm4, stripe);
            }

            rig.Submit(pm4);
            for (var stripe = 0; stripe < offsets.Length; stripe++)
            {
                Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
            }
        });
        Assert.InRange(deltas["pointer_replays"], 2, 3);
        Assert.InRange(verify["pointer_verified"], 2, 3);
    }

    // SHARPEMU_METAL_V2_DA_REACH_RECENT: the memory behind the stripes' pointers was let go since their draws were captured. The
    // frame between reads other memory, 32 MiB off.
    [Fact]
    public void MemoryLetGoSinceTheSealedDrawIsReadByItsReplay()
    {
        if (SkipsPointerScenes()) return;
        CompareWithTheFullPath(ownMemory: true, static (rig, mesh) =>
        {
            var now = 1_000_000L;
            var reach = rig.Host.Reach;
            reach.Clock = () => now;
            reach.KeepSubmissions = 0;
            reach.RetireBytes = 1;
            ulong Colour(int stripe, int at) => rig.Memory.Origin + ((ulong)at * Mebibyte) + ((ulong)stripe * 256);
            for (var stripe = 0; stripe < 4; stripe++)
            {
                rig.Memory.Write<float>(Colour(stripe, 72), DeltaColour(stripe));
                rig.Memory.Write<float>(Colour(stripe, 40), DeltaColour(3 - stripe));
            }

            var retired = 0;
            foreach (var at in new[] { 72, 40, 72 })
            {
                var pm4 = new ScenePm4();
                for (var stripe = 0; stripe < 4; stripe++)
                {
                    if (stripe == 0) mesh.Programs(pm4, PointerColour, Pointer(Colour(0, at)));
                    else pm4.Shader(Sh.UserDataPs0, Pointer(Colour(stripe, at)));
                    mesh.Stripe(pm4, stripe);
                }

                var before = reach.Reached.ToArray();
                rig.Submit(pm4);
                for (var stripe = 0; stripe < 4; stripe++)
                {
                    Assert.Equal(DeltaColour(at == 72 ? stripe : 3 - stripe), mesh.Pixel(stripe * 2));
                }

                retired += before.Except(reach.Reached.ToArray()).Count();
                now += MetalDeviceAddressReach.KeepMilliseconds + 1;
            }

            Assert.True(retired >= 2, $"retired={retired}");
            Assert.Contains(" da_misses=0 ", rig.Host.DescribeDeviceAddressReachCounters());
        });
    }

    // The memory behind stripe 2's pointer is mapped after stripe 1 was recorded into the open command buffer.
    [Fact]
    public void MemoryMappedAfterTheSealedDrawIsReadByItsReplay()
    {
        if (SkipsPointerScenes()) return;
        CompareWithTheFullPath(ownMemory: true, static (rig, mesh) =>
        {
            var region = rig.Memory.Origin + (72 * Mebibyte);
            ulong Colour(int stripe) => stripe >= 2 ? region + 0x1000 + ((ulong)stripe * 256) : rig.Memory.Origin + (40 * Mebibyte) + ((ulong)stripe * 256);
            for (var stripe = 0; stripe < 4; stripe++)
            {
                rig.Memory.Write<float>(Colour(stripe), DeltaColour(stripe));
            }

            rig.UnmapRange(region, Mebibyte);
            var (preparations, replays, mapped) = (0, 0, false);
            void Map()
            {
                if (mapped) return;
                mapped = true;
                rig.MapRange(region, Mebibyte);
            }

            rig.Host.PreparationProbe = () => { if (++preparations == 3) Map(); };
            rig.Host.ReplayProbe = _ => { if (++replays == 2) Map(); };
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < 4; stripe++)
            {
                if (stripe == 0) mesh.Programs(pm4, PointerColour, Pointer(Colour(0)));
                else pm4.Shader(Sh.UserDataPs0, Pointer(Colour(stripe)));
                mesh.Stripe(pm4, stripe);
            }

            rig.Submit(pm4);
            Assert.True(mapped);
            for (var stripe = 0; stripe < 4; stripe++)
            {
                Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
            }
        });
    }

    // Memory no draw reads is mapped after stripe 1 was recorded. The address table is written again, and the vertex stage, whose
    // pointer stays, names the new one as its full path does.
    [Fact]
    public void AStageWhosePointerStaysNamesTheTableAsItIsNow()
    {
        if (SkipsPointerScenes()) return;
        var (_, deltas, verify) = CompareWithTheFullPath(ownMemory: true, static (rig, mesh) =>
        {
            var region = rig.Memory.Origin + (72 * Mebibyte);
            var positions = Pointer(rig.Memory.Upload<float>(mesh.Positions));
            rig.UnmapRange(region, Mebibyte);
            var (preparations, replays, mapped) = (0, 0, false);
            void Map()
            {
                if (mapped) return;
                mapped = true;
                rig.MapRange(region, Mebibyte);
            }

            rig.Host.PreparationProbe = () => { if (++preparations == 4) Map(); };
            rig.Host.ReplayProbe = _ => { if (++replays == 3) Map(); };
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                var colour = Pointer(rig.Memory.Upload<float>(DeltaColour(stripe)));
                if (stripe == 0) mesh.Programs(pm4, rig.Program(PointerPosition), positions, PointerColour, colour);
                else pm4.Shader(Sh.UserDataPs0, colour);
                mesh.Stripe(pm4, stripe);
            }

            rig.Submit(pm4);
            Assert.True(mapped);
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
            }
        });
        Assert.InRange(deltas["pointer_replays"], Stripes - 2, Stripes - 1);
        Assert.InRange(verify["pointer_verified"], Stripes - 2, Stripes - 1);
    }

    // Binding the ranges of a replay commits the command buffer the sealed draw is in: it is asked again whether that draw
    // stands, and none is replayed.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AReplayWhoseOwnBindingCommitsIsNone(bool deltas)
    {
        if (SkipsPointerScenes()) return;
        var bindings = 0;
        void Draw(SceneRig rig, StripeMesh mesh)
        {
            rig.Host.PointerRangesProbe = () =>
            {
                bindings++;
                rig.Host.FlushAndWaitForGpu();
                return false;
            };
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                var colour = Pointer(rig.Memory.Upload<float>(DeltaColour(stripe)));
                if (stripe == 0) mesh.Programs(pm4, PointerColour, colour);
                else pm4.Shader(Sh.UserDataPs0, colour);
                mesh.Stripe(pm4, stripe);
            }

            rig.Submit(pm4);
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
            }
        }

        var off = RenderPointers(0, deltas, ownMemory: false, Draw);
        Assert.Equal(0, bindings);
        var on = RenderPointers(1, deltas, ownMemory: false, Draw);
        Assert.NotEqual(0, bindings);
        Assert.Equal(off.Image, on.Image);
        Assert.Equal(0, on.Counters["draw_replays"]);
        Assert.Equal(0, on.Counters["deltas"]);
    }

    // The bytes behind the pointer are written between two draws of one pass, by the command processor or by a dispatch: the
    // draw before reads the old ones and the draw after, the same in everything a replay or a recipe compares, the new ones.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AWriteBehindThePointerBetweenTwoDrawsIsReadByTheSecond(bool dispatch)
    {
        if (SkipsPointerScenes()) return;
        CompareWithTheFullPath(ownMemory: false, (rig, mesh) =>
        {
            for (var frame = 0; frame < 5; frame++)
            {
                var colour = rig.Memory.Upload<float>(DeltaColour(frame));
                var other = rig.Memory.Upload<float>(DeltaColour(frame + 7));
                var pm4 = new ScenePm4();
                mesh.Programs(pm4, PointerColour, Pointer(colour));
                mesh.Stripe(pm4, 0);
                pm4.Shader(Sh.UserDataPs0, Pointer(other));
                mesh.Stripe(pm4, 1);
                var written = DeltaColour(frame + 3).Select(SceneState.F).ToArray();
                if (dispatch)
                {
                    // Three words by a dispatch; the fourth of every colour is 1.
                    IndirectArgumentSceneTests.WriteRecordOnTheGpu(rig, pm4, colour, written[0], written[1], written[2]);
                }
                else
                {
                    pm4.Packet(ScenePm4.OpWriteData, [5u << 8, (uint)colour, (uint)(colour >> 32), .. written]);
                }

                mesh.Programs(pm4, PointerColour, Pointer(colour));
                mesh.Stripe(pm4, 2);
                pm4.Shader(Sh.UserDataPs0, Pointer(other));
                mesh.Stripe(pm4, 3);
                rig.Submit(pm4);
                Assert.Equal(DeltaColour(frame), mesh.Pixel(0));
                Assert.Equal(DeltaColour(frame + 7), mesh.Pixel(2));
                Assert.Equal(DeltaColour(frame + 3), mesh.Pixel(4));
                Assert.Equal(DeltaColour(frame + 7), mesh.Pixel(6));
            }
        });
    }

    // The command buffer the sealed draw is in is committed before the draw after it.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ACommitBetweenTheSealedDrawAndTheNextIsNoReplay(bool everyDraw)
    {
        if (SkipsPointerScenes()) return;
        CompareWithTheFullPath(ownMemory: true, (rig, mesh) =>
        {
            var budget = rig.Host.TransientCommitBytes;
            if (everyDraw) rig.Host.TransientCommitBytes = 0;
            var preparations = 0;
            if (!everyDraw) rig.Host.PreparationProbe = () => { if (++preparations % 3 == 0) rig.Host.FlushAndWaitForGpu(); };
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                var colour = rig.Memory.Upload<float>(DeltaColour(stripe));
                if (stripe == 0) mesh.Programs(pm4, PointerColour, Pointer(colour));
                else pm4.Shader(Sh.UserDataPs0, Pointer(colour));
                mesh.Stripe(pm4, stripe);
            }

            rig.Submit(pm4);
            rig.Host.TransientCommitBytes = budget;
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
            }
        });
    }

    // Draws of two programs in turn: each is replayed from the recipe its program left.
    [Fact]
    public void ADrawAfterOneOfAnotherProgramPlaysItsRecipe()
    {
        if (SkipsPointerScenes()) return;
        var (replays, deltas, verify) = CompareWithTheFullPath(ownMemory: false, static (rig, mesh) =>
        {
            for (var frame = 0; frame < DeltaFrames; frame++)
            {
                var pm4 = new ScenePm4();
                for (var stripe = 0; stripe < Stripes; stripe++)
                {
                    mesh.Programs(pm4, stripe % 2 == 0 ? PointerColour : SwappedPointerColour,
                        Pointer(rig.Memory.Upload<float>(DeltaColour((frame * Stripes) + stripe))));
                    mesh.Stripe(pm4, stripe);
                }

                rig.Submit(pm4);
                for (var stripe = 0; stripe < Stripes; stripe++)
                {
                    var colour = DeltaColour((frame * Stripes) + stripe);
                    if (stripe % 2 != 0) (colour[0], colour[1]) = (colour[1], colour[0]);
                    Assert.Equal(colour, mesh.Pixel(stripe * 2));
                }
            }
        });
        // The first two draws of each program take the full path, and the first of a frame acquires the target.
        const int most = (DeltaFrames * Stripes) - 4;
        Assert.InRange(replays["pointer_replays"], most - (2 * DeltaFrames), most);
        Assert.InRange(deltas["pointer_replays"], most - (2 * DeltaFrames), most);
        Assert.Equal(0, verify["pointer_replays"]);
    }

    // A draw under the very same registers binds nothing in a repeat: it is refused by name and replayed instead.
    [Fact]
    public void ADrawUnderTheSameRegistersIsReplayedNotRepeated()
    {
        if (SkipsPointerScenes()) return;
        var (replays, deltas, _) = CompareWithTheFullPath(ownMemory: false, static (rig, mesh) =>
        {
            for (var frame = 0; frame < DeltaFrames; frame++)
            {
                var pm4 = new ScenePm4();
                mesh.Programs(pm4, PointerColour, Pointer(rig.Memory.Upload<float>(DeltaColour(frame))));
                for (var stripe = 0; stripe < Stripes; stripe++) mesh.Stripe(pm4, stripe);
                rig.Submit(pm4);
            }
        });
        foreach (var counters in (Dictionary<string, long>[])[replays, deltas])
        {
            Assert.Equal(0, counters["repeated"]);
            Assert.InRange(counters["pointer_replays"], DeltaFrames * (Stripes - 2), DeltaFrames * (Stripes - 1));
            Assert.InRange(counters["device_addresses"], 1, DeltaFrames * (Stripes - 1));
        }
    }

    // A program that stores through a pointer stays in the full path.
    [Fact]
    public void ADrawThatStoresThroughAPointerIsRefused()
    {
        if (SkipsPointerScenes()) return;
        var (replays, deltas, verify) = CompareWithTheFullPath(ownMemory: false, static (rig, mesh) =>
        {
            var stored = rig.Memory.Allocate(Stripes * 256, 256);
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                uint[] data = [.. Pointer(rig.Memory.Upload<float>(DeltaColour(stripe))), .. Pointer(stored + ((ulong)stripe * 256))];
                if (stripe == 0) mesh.Programs(pm4, StoringPointerColour, data);
                else pm4.Shader(Sh.UserDataPs0, data);
                mesh.Stripe(pm4, stripe);
            }

            rig.Submit(pm4);
            for (var stripe = 0; stripe < Stripes; stripe++)
            {
                Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
                Assert.Equal(DeltaColour(stripe)[0], rig.Read<float>(stored + ((ulong)stripe * 256), 1)[0]);
            }
        });
        foreach (var counters in (Dictionary<string, long>[])[replays, deltas, verify])
        {
            Assert.Equal(0, counters["pointer_replays"]);
            Assert.Equal(0, counters["draw_replays"]);
            // A fragment store leaves the targets unkept, which nothing is sealed or armed after.
            Assert.Equal(Stripes - 1, counters["fragment_stores"]);
        }
    }

    // SHARPEMU_DRAW_REPLAY_POINTER_READS=verify stops at a replay that leaves the ranges unbound.
    [Fact]
    public void PointerVerifyStopsAtAReplayThatBindsNoRanges()
    {
        if (SkipsPointerScenes()) return;
        var saved = LiveSwitches.DrawReplayPointerReads.Value;
        using var modes = new DeltaModes(DrawDelta.DeltaMode.On);
        try
        {
            LiveSwitches.DrawReplayPointerReads.SetNow(2);
            using var rig = CreateRig()!;
            var mesh = new StripeMesh(rig);
            rig.Host.PointerRangesProbe = static () => true;
            var pm4 = new ScenePm4();
            for (var stripe = 0; stripe < 4; stripe++)
            {
                var data = Pointer(rig.Memory.Upload<float>(DeltaColour(stripe)));
                if (stripe == 0) mesh.Programs(pm4, PointerColour, data);
                else pm4.Shader(Sh.UserDataPs0, data);
                mesh.Stripe(pm4, stripe);
            }

            try
            {
                rig.Submit(pm4);
            }
            catch (Exception)
            {
                // The fatal ends the submission.
            }

            Assert.Contains(rig.Fatals, static message =>
                message.Contains("SHARPEMU_DRAW_REPLAY_POINTER_READS=verify") && message.Contains("device_ranges["));
            rig.Fatals.Clear();
        }
        finally
        {
            LiveSwitches.DrawReplayPointerReads.SetNow(saved);
        }
    }

    // Each pixel program's pointer lies in a window no draw before it named, and the replay a delta binds through leaves the ranges
    // unbound, so the delta would read zeros. Its verify binds the draw in full and stops there; with the ranges bound it finds
    // nothing.
    [Theory]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    public void DeltaVerifyStopsAtAReplayThatBindsNoRanges(bool indexed, bool unbound)
    {
        if (SkipsPointerScenes()) return;
        using var nonIndexed = new NonIndexedMode(indexed ? 1 : 2);
        using var modes = new DeltaModes(indexed ? DrawDelta.DeltaMode.Verify : DrawDelta.DeltaMode.On);
        using var rig = CreateRig(ownMemory: true)!;
        var mesh = new StripeMesh(rig);
        if (unbound) rig.Host.PointerRangesProbe = static () => true;
        ulong[] offsets = [76, 72, 40, 36];
        var positions = rig.Memory.Upload<float>(indexed ? mesh.Positions : mesh.ListPositions, 256);
        var pm4 = new ScenePm4();
        for (var stripe = 0; stripe < offsets.Length; stripe++)
        {
            var colour = rig.Memory.Origin + (offsets[stripe] * Mebibyte);
            rig.Memory.Write<float>(colour, DeltaColour(stripe));
            var own = Pointer(positions + (indexed ? 0 : FirstVertex(stripe) * 16ul));
            if (stripe == 0)
            {
                mesh.Programs(pm4, rig.Program(PointerPosition), own, PointerColour, Pointer(colour));
            }
            else
            {
                pm4.Shader(Sh.UserDataGs0, own);
                pm4.Shader(Sh.UserDataPs0, Pointer(colour));
            }

            if (indexed) mesh.Stripe(pm4, stripe);
            else pm4.DrawAuto(StripeVertices);
        }

        try
        {
            rig.Submit(pm4);
        }
        catch (Exception) when (rig.Fatals.Count != 0)
        {
            // The fatal ends the submission.
        }

        if (unbound)
        {
            var fatal = Assert.Single(rig.Fatals);
            Output.WriteLine(fatal);
            Assert.Contains("SHARPEMU_DRAW_DELTA=verify", fatal, StringComparison.Ordinal);
            Assert.Contains("bindings: ", fatal, StringComparison.Ordinal);
            Assert.Contains("device_ranges[", fatal, StringComparison.Ordinal);
            rig.Fatals.Clear();
            return;
        }

        Assert.Empty(rig.Fatals);
        Assert.InRange(TakeCounters($"delta verify indexed={indexed}")["delta_verified"], 2, 3);
        for (var stripe = 0; stripe < offsets.Length; stripe++)
        {
            Assert.Equal(DeltaColour(stripe), mesh.Pixel(stripe * 2));
        }
    }
}
