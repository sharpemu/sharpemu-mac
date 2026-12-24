// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.V2;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Draw and dispatch replay on the Metal host (MetalRenderHost.Replay.cs): a draw or dispatch that repeats the one
/// before it in all but its user data binds what that one bound, patched with its own user data, and renders or
/// writes exactly what the full path does. What moves under a sealed item between two items refuses the replay by
/// name, and the item takes the full path.
/// </summary>
public sealed class ReplaySceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    // The engine reads the same switches once (RenderRecorder); with either off there is nothing of it to test here.
    private static readonly bool EngineReplayOff =
        Environment.GetEnvironmentVariable("SHARPEMU_DRAW_REPLAY") == "0" ||
        Environment.GetEnvironmentVariable("SHARPEMU_DISPATCH_REPLAY") == "0";

    private SceneRig? CreateReplayRig()
    {
        if (EngineReplayOff)
        {
            Output.WriteLine("SHARPEMU_DRAW_REPLAY=0 or SHARPEMU_DISPATCH_REPLAY=0: the engine replays nothing.");
            return null;
        }

        return CreateRig();
    }

    private const uint Width = 16;
    private const uint Rgba8 = 56;
    private const uint TextureSize = 8;

    // MRT0 = the four user-data words s[0:3] as floats.
    private static readonly uint[] ConstantColor =
    [
        0x7E040200,                // v_mov_b32_e32 v2, s0
        0x7E060201,                // v_mov_b32_e32 v3, s1
        0x7E080202,                // v_mov_b32_e32 v4, s2
        0x7E0A0203,                // v_mov_b32_e32 v5, s3
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    // MRT0 = the 2D image T# s[0:7] sampled through S# s[8:11] at PARAM0.xy (sixteen user SGPRs: m0 is s16).
    private static readonly uint[] Sample =
    [
        0xBEFC0310,                // s_mov_b32 m0, s16
        0xC8080000,                // v_interp_p1_f32_e32 v2, v0, attr0.x
        0xC8090001,                // v_interp_p2_f32_e32 v2, v1, attr0.x
        0xC80C0100,                // v_interp_p1_f32_e32 v3, v0, attr0.y
        0xC80D0101,                // v_interp_p2_f32_e32 v3, v1, attr0.y
        0xC8100200,                // v_interp_p1_f32_e32 v4, v0, attr0.z
        0xC8110201,                // v_interp_p2_f32_e32 v4, v1, attr0.z
        0xF0800F08, 0x00400802,    // image_sample v[8:11], v[2:3], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0xF800180F, 0x0B0A0908,    // exp mrt0 v8, v9, v10, v11 done vm
        0xBF810000,                // s_endpgm
    ];

    // 64-thread groups; thread g writes the user-data word s4 to record g of the V# in s[0:3] (group id X is s5).
    private static readonly uint[] StoreUserWord =
    [
        0x8F068605,                // s_lshl_b32 s6, s5, 6
        0x4A020006,                // v_add_nc_u32_e32 v1, s6, v0
        0x7E040204,                // v_mov_b32_e32 v2, s4
        0xE0702000, 0x80000201,    // buffer_store_dword v2, v1, s[0:3], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    // One 64-thread group; thread t writes the user-data word s0 to record t of the V# the table at s[4:5] holds (a scalar
    // load materialized into the dispatch's flattened resource table).
    private static readonly uint[] StoreTableWord =
    [
        0xF4080202, 0xFA000000,    // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x7E040200,                // v_mov_b32_e32 v2, s0
        0xE0702000, 0x80020200,    // buffer_store_dword v2, v0, s[8:11], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    // MRT0 = the four words the table at s[4:5] holds (a scalar load materialized into the draw's flattened resource
    // table), as floats.
    private static readonly uint[] TableColour =
    [
        0xF4080202, 0xFA000000,    // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0x7E040208,                // v_mov_b32_e32 v2, s8
        0x7E060209,                // v_mov_b32_e32 v3, s9
        0x7E08020A,                // v_mov_b32_e32 v4, s10
        0x7E0A020B,                // v_mov_b32_e32 v5, s11
        0xF800180F, 0x05040302,    // exp mrt0 v2, v3, v4, v5 done vm
        0xBF810000,                // s_endpgm
    ];

    private static readonly SceneVertex[] Quad =
    [
        SceneVertex.At(-1, -1, 0.5f, 0, 1, 0, 1), SceneVertex.At(1, -1, 0.5f, 1, 1, 0, 1),
        SceneVertex.At(-1, 1, 0.5f, 0, 0, 0, 1), SceneVertex.At(-1, 1, 0.5f, 0, 0, 0, 1),
        SceneVertex.At(1, -1, 0.5f, 1, 1, 0, 1), SceneVertex.At(1, 1, 0.5f, 1, 0, 0, 1),
    ];

    // One target and one mesh; each draw is a stripe of the target, its programs and user data emitted again.
    private sealed class Stripes
    {
        private readonly SceneRig _rig;
        private readonly uint[] _mesh;
        private readonly ulong _vertex;
        private readonly SceneState _state;

        public Stripes(SceneRig rig)
        {
            _rig = rig;
            _mesh = rig.UploadMesh(Quad);
            _vertex = rig.Program(ScenePrograms.FetchVertex);
            Target = rig.ColorTarget(Width, Width, 16, 0xFF);
            _state = new SceneState(Width, Width).ColorTarget(0, Target, Width, Width, format: 14, numberType: 7);
        }

        public ulong Target { get; }

        public void Draw(ScenePm4 pm4, int left, int right, uint[] pixelProgram, uint[] pixelUserData)
        {
            _state.ScreenScissor(left, 0, right, (int)Width);
            _state.VertexShader(_vertex, _mesh);
            _state.PixelShader(_rig.Program(pixelProgram), pixelUserData);
            _state.Emit(pm4);
            pm4.NumInstances(1);
            pm4.DrawAuto((uint)Quad.Length);
        }

        public float[] Pixel(int x)
        {
            var pixels = MemoryMarshal.Cast<byte, float>(_rig.ReadImage(Target, Width, Width, 16));
            return pixels.Slice((int)((8 * Width + (uint)x) * 4), 4).ToArray();
        }

        public byte[] Image() => _rig.ReadImage(Target, Width, Width, 16);
    }

    private static uint[] Colour(float r, float g, float b) => [SceneState.F(r), SceneState.F(g), SceneState.F(b), SceneState.F(1)];

    // A tiled texture (64 KiB swizzle): a cached copy, not a view of the guest window, so a CPU write must reach it
    // through the image cache. One colour throughout, so its bytes are the same in any tiling.
    private const uint TiledMode = 27;
    private const uint TextureBytes = 0x10000;

    private static uint[] TextureUserData(ulong texture) =>
        [.. Descriptors.Texture(texture, Rgba8, TextureSize, TextureSize, tileMode: TiledMode), .. Descriptors.Sampler(), 0, 0, 0, 0];

    private static void FillTexture(SceneRig rig, ulong address, uint abgr)
    {
        var texels = new uint[TextureBytes / 4];
        Array.Fill(texels, abgr);
        rig.Memory.Write(address, MemoryMarshal.AsBytes(texels.AsSpan()));
    }

    private static ulong SolidTexture(SceneRig rig, uint abgr)
    {
        var address = rig.Memory.Allocate(TextureBytes, 0x10000);
        FillTexture(rig, address, abgr);
        return address;
    }

    private static void AssertColour(string what, float[] actual, float r, float g, float b)
    {
        float[] expected = [r, g, b, 1];
        for (var channel = 0; channel < 4; channel++)
        {
            Assert.True(
                MathF.Abs(actual[channel] - expected[channel]) <= 0.01f,
                $"{what}: channel {channel} is {actual[channel]}, expected {expected[channel]}");
        }
    }

    private static void AssertAbgr(string what, float[] actual, uint abgr) =>
        AssertColour(what, actual, (abgr & 0xFF) / 255f, ((abgr >> 8) & 0xFF) / 255f, ((abgr >> 16) & 0xFF) / 255f);

    private void Report(SceneRig rig, string what)
    {
        var (draws, dispatches, rebound) = rig.Host.ReplayCounts;
        Output.WriteLine($"{what}: draws={draws} dispatches={dispatches} rebound={rebound} " +
            $"draw_misses=[{string.Join(',', Names().Select(name => $"{name}:{rig.Host.ReplayCount(false, name)}"))}] " +
            $"dispatch_misses=[{string.Join(',', Names().Select(name => $"{name}:{rig.Host.ReplayCount(true, name)}"))}]");
        static string[] Names() =>
        [
            "unsealed", "serial", "scope", "stages", "images", "buffers", "vertex", "patch", "commit", "epoch_moved",
            "not_in_place", "argument_field", "unstamped", "vertex_map", "written", "traces", "memo_off",
        ];
    }

    private static readonly (float R, float G, float B)[] StripeColours =
    [
        (1, 0, 0), (1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0), (0.25f, 0.5f, 0.75f),
    ];

    private byte[] DrawStripes(bool replay, out long replays)
    {
        using var rig = CreateReplayRig()!;
        rig.Host.DrawReplayEnabled = replay;
        rig.Host.DispatchReplayEnabled = replay;
        var stripes = new Stripes(rig);
        var pm4 = new ScenePm4();
        for (var stripe = 0; stripe < StripeColours.Length; stripe++)
        {
            var (r, g, b) = StripeColours[stripe];
            stripes.Draw(pm4, stripe * 2, stripe * 2 + 2, ConstantColor, Colour(r, g, b));
        }

        rig.Submit(pm4);
        for (var stripe = 0; stripe < StripeColours.Length; stripe++)
        {
            var (r, g, b) = StripeColours[stripe];
            AssertColour($"replay={replay} stripe {stripe}", stripes.Pixel(stripe * 2 + 1), r, g, b);
        }

        Report(rig, $"replay={replay}");
        replays = rig.Host.ReplayCounts.Draws;
        Assert.Empty(rig.Fatals);
        return stripes.Image();
    }

    // Draws that differ only in their user data and scissor replay the one before them, each with its own user data,
    // and the target is byte for byte what the full path renders.
    [Fact]
    public void RepeatedDrawsReplayWithTheirOwnUserDataAndRenderAsWithout()
    {
        if (CreateReplayRig() is not { } probe) return;
        probe.Dispose();
        var with = DrawStripes(replay: true, out var replays);
        var without = DrawStripes(replay: false, out var none);
        Assert.True(replays > 0, "no draw was replayed");
        Assert.Equal(0, none);
        Assert.Equal(without, with);
    }

    // A cached (tiled) texture the sealed draw sampled is written by the CPU between two draws: its binding epoch moves,
    // the replay is refused (images) and the draw acquires the texture again, sampling the new texels. A replay here
    // would bind the copy as it was, never refreshed.
    [Fact]
    public void ATextureWrittenBetweenDrawsRefusesTheReplayAndIsSampledNew()
    {
        using var rig = CreateReplayRig();
        if (rig is null) return;
        const uint red = 0xFF0000FF;
        const uint green = 0xFF00FF00;
        var texture = SolidTexture(rig, red);
        var stripes = new Stripes(rig);
        var probed = false;
        rig.Host.ReplayProbe = dispatch =>
        {
            // Once a draw was replayed, the next sealed one finds its texture rewritten.
            if (!dispatch && !probed && rig.Host.ReplayCounts.Draws >= 1 && rig.Host.ReplaySealed(false))
            {
                probed = true;
                FillTexture(rig, texture, green);
                rig.Host.ImageCache.InvalidateMemory(texture, TextureBytes);
            }
        };
        var pm4 = new ScenePm4();
        for (var stripe = 0; stripe < 8; stripe++)
        {
            stripes.Draw(pm4, stripe * 2, stripe * 2 + 2, Sample, TextureUserData(texture));
        }

        rig.Submit(pm4);
        Report(rig, "texture written");
        Assert.True(probed, "no sealed draw followed a replayed one");
        // The stripes before the write are not looked at: the CPU rewrote the texels under unfinished GPU work.
        AssertAbgr("last stripe", stripes.Pixel(15), green);
        Assert.True(rig.Host.ReplayCount(false, "images") >= 1, "the moved epoch did not refuse the replay");
        Assert.Empty(rig.Fatals);
    }

    // A read-only binding of the sealed draw no longer answered by the read-binding memo refuses the replay (buffers):
    // nothing then says the full chain would bind the same range.
    [Fact]
    public void AReadBindingTheMemoNoLongerAnswersRefusesTheReplay()
    {
        using var rig = CreateReplayRig();
        if (rig is null) return;
        var stripes = new Stripes(rig);
        var probed = false;
        rig.Host.ReplayProbe = dispatch =>
        {
            if (!dispatch && !probed && rig.Host.ReplayCounts.Draws >= 1 && rig.Host.ReplaySealed(false))
            {
                probed = true;
                rig.Host.ReadBindingMemoEnabled = false;
            }
        };
        var pm4 = new ScenePm4();
        for (var stripe = 0; stripe < 8; stripe++)
        {
            stripes.Draw(pm4, stripe * 2, stripe * 2 + 2, ConstantColor, Colour(0, stripe / 8f, 1));
        }

        rig.Submit(pm4);
        Report(rig, "memo off");
        for (var stripe = 0; stripe < 8; stripe++)
        {
            AssertColour($"stripe {stripe}", stripes.Pixel(stripe * 2 + 1), 0, stripe / 8f, 1);
        }

        Assert.True(probed, "no sealed draw followed a replayed one");
        Assert.True(rig.Host.ReplayCount(false, "buffers") >= 1, "a read binding the memo did not answer was replayed");
        Assert.True(rig.Host.ReplayCount(false, "memo_off") >= 1, "a draw was captured with the memo off");
        Assert.Empty(rig.Fatals);
    }

    // The command buffer goes out between two draws (a host read waiting for the GPU): the argument and push ranges
    // the sealed draw bound belong to the old one, so the replay is refused (serial) and the draw binds in full.
    [Fact]
    public void ACommandBufferCommittedBetweenDrawsRefusesTheReplay()
    {
        using var rig = CreateReplayRig();
        if (rig is null) return;
        var stripes = new Stripes(rig);
        var probed = false;
        rig.Host.ReplayProbe = dispatch =>
        {
            if (!dispatch && !probed && rig.Host.ReplayCounts.Draws >= 1 && rig.Host.ReplaySealed(false))
            {
                probed = true;
                rig.Host.FlushAndWaitForGpu();
            }
        };
        var pm4 = new ScenePm4();
        for (var stripe = 0; stripe < 8; stripe++)
        {
            stripes.Draw(pm4, stripe * 2, stripe * 2 + 2, ConstantColor, Colour(stripe / 8f, 1, 0.5f));
        }

        rig.Submit(pm4);
        Report(rig, "flushed");
        for (var stripe = 0; stripe < 8; stripe++)
        {
            AssertColour($"stripe {stripe}", stripes.Pixel(stripe * 2 + 1), stripe / 8f, 1, 0.5f);
        }

        Assert.True(probed, "no sealed draw followed a replayed one");
        Assert.True(rig.Host.ReplayCount(false, "serial") >= 1, "no replay was refused across a committed command buffer");
        Assert.True(rig.Host.ReplayCounts.Draws >= 1, "the draw before the refused one was not replayed");
        Assert.Empty(rig.Fatals);
    }

    // Slice 1b: the engine compares a draw with the sealed one before the preparation opens; the host's own checks
    // (binding epoch and image set, deferred refreshes, read-binding memo, submission serial) run once it is open.

    // Runs an action once, as the first preparation opens after a draw was replayed while a basis is sealed, and tells
    // whether the draw of that preparation was replayed (read as the next preparation opens, or at the end). The draw
    // was found equal to the sealed one before its preparation opened; what the action moves must refuse it then,
    // by the engine's checks inside the preparation (targets restored, item sequence) or the host's (StagesStand,
    // serial, scope).
    private sealed class PreparationProbeOnce
    {
        private readonly SceneRig _rig;
        private long _drawsAtProbe = -1;
        private bool? _replayed;

        public PreparationProbeOnce(SceneRig rig, Action action)
        {
            _rig = rig;
            rig.Host.PreparationProbe = () =>
            {
                if (_drawsAtProbe >= 0)
                {
                    _replayed ??= rig.Host.ReplayCounts.Draws > _drawsAtProbe;
                    return;
                }

                if (rig.Host.ReplayCounts.Draws >= 1 && rig.Host.ReplaySealed(false))
                {
                    _drawsAtProbe = rig.Host.ReplayCounts.Draws;
                    action();
                }
            };
        }

        public bool Probed => _drawsAtProbe >= 0;

        public bool ProbedDrawReplayed => _replayed ?? _rig.Host.ReplayCounts.Draws > _drawsAtProbe;
    }

    // Which of two textures each stripe samples: a texture bound in place of another between two otherwise equal draws.
    private static readonly int[] TexturePattern = [0, 0, 0, 1, 1, 0, 0, 1];

    private byte[] DrawTexturedStripes(bool replay, out long replays)
    {
        using var rig = CreateReplayRig()!;
        rig.Host.DrawReplayEnabled = replay;
        rig.Host.DispatchReplayEnabled = replay;
        const uint red = 0xFF0000FF;
        const uint green = 0xFF00FF00;
        ulong[] textures = [SolidTexture(rig, red), SolidTexture(rig, green)];
        var stripes = new Stripes(rig);
        var pm4 = new ScenePm4();
        for (var stripe = 0; stripe < TexturePattern.Length; stripe++)
        {
            stripes.Draw(pm4, stripe * 2, stripe * 2 + 2, Sample, TextureUserData(textures[TexturePattern[stripe]]));
        }

        rig.Submit(pm4);
        for (var stripe = 0; stripe < TexturePattern.Length; stripe++)
        {
            AssertAbgr($"replay={replay} stripe {stripe}", stripes.Pixel(stripe * 2 + 1), TexturePattern[stripe] == 0 ? red : green);
        }

        Report(rig, $"textures replay={replay}");
        replays = rig.Host.ReplayCounts.Draws;
        Assert.Empty(rig.Fatals);
        return stripes.Image();
    }

    // A draw whose texture differs from the sealed draw's misses before the preparation (its image words differ) and
    // samples its own texture; the draws that repeat one replay; the target is what the full path renders.
    [Fact]
    public void ATextureReboundBetweenDrawsMissesAndRendersAsWithout()
    {
        if (CreateReplayRig() is not { } probe) return;
        probe.Dispose();
        var with = DrawTexturedStripes(replay: true, out var replays);
        var without = DrawTexturedStripes(replay: false, out var none);
        Assert.True(replays > 0, "no draw was replayed");
        Assert.Equal(0, none);
        Assert.Equal(without, with);
    }

    // The CPU writes the sealed draw's texture as the next draw's preparation opens, after the engine found the draw
    // equal to the sealed one: the host's epoch check, inside the preparation, still refuses (images) and the draw
    // samples the new texels.
    [Fact]
    public void ATextureWrittenAsThePreparationOpensRefusesTheReplay()
    {
        using var rig = CreateReplayRig();
        if (rig is null) return;
        const uint red = 0xFF0000FF;
        const uint green = 0xFF00FF00;
        var texture = SolidTexture(rig, red);
        var stripes = new Stripes(rig);
        var probe = new PreparationProbeOnce(rig, () =>
        {
            FillTexture(rig, texture, green);
            rig.Host.ImageCache.InvalidateMemory(texture, TextureBytes);
        });
        var pm4 = new ScenePm4();
        for (var stripe = 0; stripe < 8; stripe++)
        {
            stripes.Draw(pm4, stripe * 2, stripe * 2 + 2, Sample, TextureUserData(texture));
        }

        rig.Submit(pm4);
        Report(rig, "texture written at preparation");
        Assert.True(probe.Probed, "no sealed draw followed a replayed one");
        Assert.False(probe.ProbedDrawReplayed, "the draw was replayed over a texture written as its preparation opened");
        AssertAbgr("last stripe", stripes.Pixel(15), green);
        Assert.Empty(rig.Fatals);
    }

    // The command buffer goes out as the preparation opens (BeginPreparation's own budget commits do this): the sealed
    // draw's argument and push ranges belong to the old one, so the host refuses (serial) and the draw binds in full.
    [Fact]
    public void ACommandBufferCommittedAsThePreparationOpensRefusesTheReplay()
    {
        using var rig = CreateReplayRig();
        if (rig is null) return;
        var stripes = new Stripes(rig);
        var probe = new PreparationProbeOnce(rig, rig.Host.FlushAndWaitForGpu);
        var pm4 = new ScenePm4();
        for (var stripe = 0; stripe < 8; stripe++)
        {
            stripes.Draw(pm4, stripe * 2, stripe * 2 + 2, ConstantColor, Colour(1, stripe / 8f, 0.25f));
        }

        rig.Submit(pm4);
        Report(rig, "flushed at preparation");
        for (var stripe = 0; stripe < 8; stripe++)
        {
            AssertColour($"stripe {stripe}", stripes.Pixel(stripe * 2 + 1), 1, stripe / 8f, 0.25f);
        }

        Assert.True(probe.Probed, "no sealed draw followed a replayed one");
        Assert.False(probe.ProbedDrawReplayed, "the draw was replayed across a command buffer committed as its preparation opened");
        Assert.Empty(rig.Fatals);
    }

    // A linear 64x2 RGBA8 colour target the CPU wrote: acquiring it as an attachment leaves its upload to the next pass
    // (a deferred refresh, MetalImageCache.DeferredRefresh).
    private const uint DirtyWidth = 64;
    private const uint DirtyHeight = 2;
    private const ulong DirtyBytes = DirtyWidth * DirtyHeight * 4;

    private static ColorTargetState DirtyTarget(SceneRig rig, ulong address)
    {
        var description = ImageDescription.Create();
        description.Data = new GuestSpan(address, DirtyBytes);
        description.PixelFormat = GpuFormat.R8G8B8A8Unorm;
        description.GuestFormat = GuestPixelFormat.Bits8_8_8_8UNorm;
        description.Type = GuestImageType.Color2D;
        description.Extent = new GpuExtent3D(DirtyWidth, DirtyHeight, 1);
        description.Resources = new SubresourceCount(1, 1);
        description.Pitch = DirtyWidth;
        description.BytesPerBlock = 4;
        description.Samples = 1;
        description.TileMode = GuestTileMode.Linear;
        description.MipLayout[0] = new MipLevelLayout { Offset = 0, Size = DirtyBytes, Pitch = DirtyWidth, Height = DirtyHeight };
        var view = ImageViewDescription.Default with
        {
            Format = GpuFormat.R8G8B8A8Unorm,
            Type = GpuImageViewType.Type2D,
            Aspect = GpuImageAspect.ColorBit,
            LayerCount = 1,
            Usage = GpuImageUsage.ColorAttachmentBit,
        };
        var request = new ImageRequest(description, view, ImageRole.ColorTarget);
        var image = rig.Host.ImageCache.FindImage(ref request);
        var resolution = new ColorTargetResolution(
            request, address, DirtyBytes, new GpuExtent2D(DirtyWidth, DirtyHeight), 0, 0, 1, default, false, false, default);
        return new ColorTargetState(in resolution, 0, image);
    }

    // Upstream #1263: a draw's kept targets are dropped when its own bindings replaced one (RenderRecorder.KeepTargets asks
    // IRenderHost.HoldsImage). An image found again in the same memory is another one.
    [Fact]
    public void TheHostTellsAnImageTheCacheDropped()
    {
        using var rig = CreateReplayRig();
        if (rig is null) return;
        IRenderHost host = rig.Host;
        var address = rig.Memory.Allocate(DirtyBytes, 0x10000);
        var first = DirtyTarget(rig, address).Image;
        Assert.True(host.HoldsImage(first));
        ((IGuestImageStore)rig.Host.ImageCache).Unregister(address, DirtyBytes);
        Assert.False(host.HoldsImage(first));
        var second = DirtyTarget(rig, address).Image;
        Assert.True(host.HoldsImage(second));
        Assert.False(host.HoldsImage(first));
        Assert.Empty(rig.Fatals);
    }

    // An image's upload is left pending (a deferred refresh) as the preparation opens, after the engine found the draw
    // equal to the sealed one: the host's check, inside the preparation, refuses (images) while it is pending, and the
    // draw renders as without replay.
    [Fact]
    public void ADeferredRefreshPendingAsThePreparationOpensRefusesTheReplay()
    {
        using var rig = CreateReplayRig();
        if (rig is null) return;
        if (!MetalV2Diagnostics.SkipOverwrittenRefresh)
        {
            Output.WriteLine("SkipOverwrittenRefresh is off: an acquire uploads at once and defers nothing.");
            return;
        }

        var dirty = rig.Memory.Allocate(DirtyBytes, 0x10000);
        rig.Memory.Write(dirty, Enumerable.Repeat((byte)0x5A, (int)DirtyBytes).ToArray());
        var stripes = new Stripes(rig);
        var pending = false;
        var probe = new PreparationProbeOnce(rig, () =>
        {
            var target = DirtyTarget(rig, dirty);
            _ = ((IRenderHost)rig.Host).AcquireColorAttachment(in target);
            pending = rig.Host.ImageCache.HasDeferredRefreshes;
        });
        var pm4 = new ScenePm4();
        for (var stripe = 0; stripe < 8; stripe++)
        {
            stripes.Draw(pm4, stripe * 2, stripe * 2 + 2, ConstantColor, Colour(0.5f, 0.25f, stripe / 8f));
        }

        rig.Submit(pm4);
        Report(rig, "deferred refresh at preparation");
        for (var stripe = 0; stripe < 8; stripe++)
        {
            AssertColour($"stripe {stripe}", stripes.Pixel(stripe * 2 + 1), 0.5f, 0.25f, stripe / 8f);
        }

        Assert.True(probe.Probed, "no sealed draw followed a replayed one");
        Assert.True(pending, "the acquire left no refresh pending");
        Assert.False(probe.ProbedDrawReplayed, "the draw was replayed with a refresh pending");
        Assert.False(rig.Host.ImageCache.HasDeferredRefreshes, "the pending refresh was never resolved");
        Assert.Empty(rig.Fatals);
    }

    private uint[] StoreWords(bool replay, Action<SceneRig>? probe, out long replays, out long imagesMisses)
    {
        using var rig = CreateReplayRig()!;
        rig.Host.DrawReplayEnabled = replay;
        rig.Host.DispatchReplayEnabled = replay;
        var probed = probe is null;
        if (probe is not null)
        {
            rig.Host.ReplayProbe = dispatch =>
            {
                // Once a dispatch was replayed, the next sealed one finds the change.
                if (dispatch && !probed && rig.Host.ReplayCounts.Dispatches >= 1 && rig.Host.ReplaySealed(true))
                {
                    probed = true;
                    probe(rig);
                }
            };
        }

        var first = rig.Memory.Allocate(64 * 4, 0x10000);
        var second = rig.Memory.Allocate(64 * 4, 0x10000);
        var pm4 = new ScenePm4();
        // Four dispatches into the first buffer, then three into the second: the last word of each run is what lands.
        uint[] words = [1, 2, 3, 4];
        foreach (var word in words)
        {
            rig.Dispatch(pm4, StoreUserWord, [.. Descriptors.Buffer(first, 4, 64), word], 1);
        }

        foreach (var word in words[..3])
        {
            rig.Dispatch(pm4, StoreUserWord, [.. Descriptors.Buffer(second, 4, 64), word + 10], 1);
        }

        rig.Submit(pm4);
        Report(rig, $"dispatch replay={replay}");
        replays = rig.Host.ReplayCounts.Dispatches;
        imagesMisses = rig.Host.ReplayCount(true, "images");
        Assert.True(probed, "no sealed dispatch followed a replayed one");
        Assert.Empty(rig.Fatals);
        return [.. rig.Read<uint>(first, 64), .. rig.Read<uint>(second, 64)];
    }

    // Dispatches that differ only in their user data replay the one before them with their own shader data, and take
    // their written buffer's chain again: the bytes written are those of the full path.
    [Fact]
    public void RepeatedDispatchesReplayWithTheirOwnUserDataAndWriteAsWithout()
    {
        if (CreateReplayRig() is not { } probe) return;
        probe.Dispose();
        var with = StoreWords(replay: true, probe: null, out var replays, out _);
        var without = StoreWords(replay: false, probe: null, out var none, out _);
        Assert.All(with[..64], word => Assert.Equal(4u, word));
        Assert.All(with[64..], word => Assert.Equal(13u, word));
        Assert.True(replays > 0, "no dispatch was replayed");
        Assert.Equal(0, none);
        Assert.Equal(without, with);
    }

    // A buffer committed between two dispatches (the GPU had run dry) that the guest orders with a wait: the last one's
    // words land, whichever dispatch the commit fell before. (Without the wait nothing orders them, commit or not: once a
    // host has seen such a dispatch it runs them beside each other, DispatchChain.OverlapWritesApart.)
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void OrderedDispatchesSplitByADryCommitLandInOrder(bool replay)
    {
        if (CreateReplayRig() is not { } rig) return;
        using (rig)
        {
            rig.Host.DispatchReplayEnabled = replay;
            rig.Host.CommitWhenGpuDry = true;
            rig.Host.AssumeGpuBusy = false;
            rig.Host.GpuDryMinCommands = 1;
            rig.Host.GpuDryMinTicks = 0;
            rig.Host.GpuDrySplitPercent = 0;
            _ = rig.Host.TakeGpuDryCommits();
            var output = rig.Memory.Allocate(64 * 4, 0x10000);
            var wrong = new List<string>();
            for (var round = 0u; round < 400; round++)
            {
                var pm4 = new ScenePm4();
                var count = 2 + round % 6;
                for (var word = 1u; word <= count; word++)
                {
                    pm4.Event(ScenePm4.EventCsPartialFlush);
                    rig.Dispatch(pm4, StoreUserWord, [.. Descriptors.Buffer(output, 4, 64), round * 16 + word], 1);
                }

                rig.Submit(pm4);
                var words = rig.Read<uint>(output, 64);
                if (words.Any(word => word != round * 16 + count))
                {
                    wrong.Add($"round {round} count {count}: {string.Join(',', words.Select(word => (long)word - round * 16).Distinct())}");
                }
            }

            var commits = rig.Host.TakeGpuDryCommits().Commits;
            Assert.True(wrong.Count == 0, $"commits={commits} wrong={wrong.Count}: {string.Join(" | ", wrong.Take(12))}");
            Assert.True(commits >= 400, $"commits={commits}");
            Assert.Empty(rig.Fatals);
        }
    }

    // An image-cache binding epoch that moves between two dispatches refuses the replay (images); the dispatch binds
    // in full and writes what it would have.
    [Fact]
    public void AnEpochMovedBetweenDispatchesRefusesTheReplay()
    {
        if (CreateReplayRig() is not { } probe) return;
        probe.Dispose();
        var with = StoreWords(replay: true, rig => rig.Host.ImageCache.Epochs.NoteShapeChanged(), out var replays, out var imagesMisses);
        Assert.True(imagesMisses >= 1, "the moved epoch did not refuse the replay");
        Assert.True(replays >= 1, "no dispatch was replayed around the refused one");
        Assert.All(with[..64], word => Assert.Equal(4u, word));
        Assert.All(with[64..], word => Assert.Equal(13u, word));
    }

    private uint[] StoreTableWords(bool replay, bool tableReplay, out long replays, out long tableReplays, out long fieldRefusals)
    {
        using var rig = CreateReplayRig()!;
        rig.Host.DrawReplayEnabled = replay;
        rig.Host.DispatchReplayEnabled = replay;
        rig.Host.FlattenedTableReplay = tableReplay;
        var output = rig.Memory.Allocate(64 * 4, 0x10000);
        var pm4 = new ScenePm4();
        // Four dispatches of one program that binds a flattened table, each through a table of its own with the same
        // words: each replays the one before through the captured table pointer, with its own user data.
        for (var index = 0u; index < 4; index++)
        {
            var table = rig.Memory.Allocate(256, 256);
            rig.Memory.Write<uint>(table, Descriptors.Buffer(output, 4, 64));
            rig.Dispatch(pm4, StoreTableWord, [21 + index, 0, 0, 0, (uint)table, (uint)(table >> 32)], 1);
        }

        rig.Submit(pm4);
        Report(rig, $"table replay={replay}/{tableReplay}");
        replays = rig.Host.ReplayCounts.Dispatches;
        tableReplays = rig.Host.TableReplays;
        fieldRefusals = rig.Host.ReplayCount(true, "argument_field");
        Assert.Empty(rig.Fatals);
        return rig.Read<uint>(output, 64);
    }

    // Upstream c30081163 seals compute programs whose one replay refusal is their flattened table. The Metal host now
    // captures them (the table pointer and word count are the one per-item field), so their dispatches replay; with
    // SHARPEMU_METAL_V2_TABLE_REPLAY=0 they are refused at capture (argument_field) as before. The words written are
    // those of the full path either way. (A dispatch whose table alone differs, replaceTable, rewrites the argument
    // buffer; the engine side of it is DispatchTableReplayTests in SharpEmu.Libs.Tests.)
    [Fact]
    public void DispatchesOfAFlattenedTableProgramReplayThroughTheCapturedTable()
    {
        if (CreateReplayRig() is not { } probe) return;
        probe.Dispose();
        var with = StoreTableWords(replay: true, tableReplay: true, out var replays, out var tableReplays, out var fieldRefusals);
        var without = StoreTableWords(replay: false, tableReplay: true, out var none, out _, out _);
        var refused = StoreTableWords(replay: true, tableReplay: false, out var refusedReplays, out _, out var refusedFields);
        Assert.All(with, word => Assert.Equal(24u, word));
        Assert.Equal(without, with);
        Assert.Equal(without, refused);
        Assert.True(replays >= 1, "no dispatch of the table program was replayed");
        Assert.Equal(0, tableReplays);
        Assert.Equal(0, fieldRefusals);
        Assert.Equal(0, none);
        Assert.Equal(0, refusedReplays);
        Assert.True(refusedFields >= 1, "with the table replay off, the table program was not refused at capture");
    }

    // SHARPEMU_METAL_V2_DRAW_BUFFER_REPLAY=0: a draw with a table of its own binds in full (else DrawBufferReplaySceneTests).
    private sealed class CapturedTablesOnly : IDisposable
    {
        private readonly int _rebinds = SharpEmu.HLE.Diagnostics.LiveSwitches.DrawBufferReplay.Value;

        public CapturedTablesOnly() => SharpEmu.HLE.Diagnostics.LiveSwitches.DrawBufferReplay.SetNow(0);

        public void Dispose() => SharpEmu.HLE.Diagnostics.LiveSwitches.DrawBufferReplay.SetNow(_rebinds);
    }

    // Per stripe: which table it reads (index into TableStripeColours' tables) and that table's colour.
    private static readonly (int Table, float R, float G, float B)[] TableStripes =
    [
        (0, 1, 0, 0), (0, 1, 0, 0), (1, 1, 0, 0), (2, 0, 1, 0), (2, 0, 1, 0), (3, 0, 0, 1), (3, 0, 0, 1), (0, 1, 0, 0),
    ];

    private byte[] DrawTableStripes(bool replay, bool tableReplay, bool flushAfterAReplay, out long replays, out long serialMisses)
    {
        using var rig = CreateReplayRig()!;
        rig.Host.DrawReplayEnabled = replay;
        rig.Host.DispatchReplayEnabled = replay;
        rig.Host.DrawTableReplay = tableReplay;
        var probed = !flushAfterAReplay;
        if (flushAfterAReplay)
        {
            rig.Host.ReplayProbe = dispatch =>
            {
                if (!dispatch && !probed && rig.Host.ReplayCounts.Draws >= 1 && rig.Host.ReplaySealed(false))
                {
                    probed = true;
                    rig.Host.FlushAndWaitForGpu();
                }
            };
        }

        var stripes = new Stripes(rig);
        // Tables 0 and 1 hold the same words at two addresses; 2 and 3 hold others.
        var tables = new ulong[4];
        var colours = new (float R, float G, float B)[] { (1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1) };
        for (var index = 0; index < tables.Length; index++)
        {
            tables[index] = rig.Memory.Allocate(256, 256);
            var (r, g, b) = colours[index];
            rig.Memory.Write<uint>(tables[index], Colour(r, g, b));
        }

        var pm4 = new ScenePm4();
        for (var stripe = 0; stripe < TableStripes.Length; stripe++)
        {
            var table = tables[TableStripes[stripe].Table];
            stripes.Draw(pm4, stripe * 2, stripe * 2 + 2, TableColour, [0, 0, 0, 0, (uint)table, (uint)(table >> 32)]);
        }

        rig.Submit(pm4);
        for (var stripe = 0; stripe < TableStripes.Length; stripe++)
        {
            var (_, r, g, b) = TableStripes[stripe];
            AssertColour($"replay={replay}/{tableReplay} flush={flushAfterAReplay} stripe {stripe}", stripes.Pixel(stripe * 2 + 1), r, g, b);
        }

        Report(rig, $"table draws replay={replay}/{tableReplay} flush={flushAfterAReplay}");
        replays = rig.Host.ReplayCounts.Draws;
        serialMisses = rig.Host.ReplayCount(false, "serial");
        Assert.True(probed, "no sealed table draw followed a replayed one");
        Assert.Empty(rig.Fatals);
        return stripes.Image();
    }

    // A draw whose pixel program reads a flattened table replays the draw before it when its table words are the same,
    // wherever the table lies (stripes 1 and 2: the captured pointer names the sealed draw's upload of the same words),
    // and takes the full path when a word differs (stripes 3, 5 and 7 render their own colour). The target is byte for
    // byte what the full path renders, and with SHARPEMU_DRAW_TABLE_REPLAY=0 nothing of it replays.
    [Fact]
    public void DrawsOfAFlattenedTableProgramReplayOnlyWithTheSameTableWords()
    {
        if (CreateReplayRig() is not { } probe) return;
        probe.Dispose();
        using var captured = new CapturedTablesOnly();
        var with = DrawTableStripes(replay: true, tableReplay: true, flushAfterAReplay: false, out var replays, out _);
        var without = DrawTableStripes(replay: false, tableReplay: true, flushAfterAReplay: false, out var none, out _);
        var off = DrawTableStripes(replay: true, tableReplay: false, flushAfterAReplay: false, out var offReplays, out _);
        // At most stripes 1, 2, 4 and 6; the first draw's capture can be refused (epoch_moved: its target's first
        // acquire moves the image cache's binding epoch), which costs stripe 1 its replay.
        Assert.InRange(replays, 3, 4);
        Assert.Equal(0, none);
        Assert.Equal(0, offReplays);
        Assert.Equal(without, with);
        Assert.Equal(without, off);
    }

    // The command buffer goes out between two table draws: the sealed draw's table upload belongs to the old one, so the
    // replay is refused (serial), the draw uploads its table again and renders its own colour.
    [Fact]
    public void ACommandBufferCommittedBetweenTableDrawsRefusesTheReplay()
    {
        if (CreateReplayRig() is not { } probe) return;
        probe.Dispose();
        using var captured = new CapturedTablesOnly();
        _ = DrawTableStripes(replay: true, tableReplay: true, flushAfterAReplay: true, out var replays, out var serialMisses);
        Assert.True(serialMisses >= 1, "no table draw replay was refused across a committed command buffer");
        Assert.True(replays >= 1, "no table draw was replayed before the flush");
    }
}
