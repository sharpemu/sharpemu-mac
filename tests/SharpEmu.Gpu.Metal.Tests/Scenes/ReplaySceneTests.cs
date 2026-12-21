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

    // 64-thread groups; thread t loads texel (t, 0) of the 2D image T# s[0:7], adds the user-data word s12 and writes the
    // sum to record t of the V# s[8:11].
    private static readonly uint[] LoadTexelStore =
    [
        0x7E040300,                // v_mov_b32_e32 v2, v0
        0x7E060280,                // v_mov_b32_e32 v3, 0
        0xF0001108, 0x00000402,    // image_load v4, v[2:3], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0x4A08080C,                // v_add_nc_u32_e32 v4, s12, v4
        0xE0702000, 0x80020400,    // buffer_store_dword v4, v0, s[8:11], 0 idxen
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
        _ = DrawTableStripes(replay: true, tableReplay: true, flushAfterAReplay: true, out var replays, out var serialMisses);
        Assert.True(serialMisses >= 1, "no table draw replay was refused across a committed command buffer");
        Assert.True(replays >= 1, "no table draw was replayed before the flush");
    }

    private sealed record RebindRun(uint[] Words, long Replays, long Rebinding, long Verified);

    // Sixteen dispatches of one program, each into an output buffer of its own, with its own word: consecutive dispatches
    // differ in their buffer descriptor. With drawTarget a quad is drawn first and the fifth dispatch writes the render
    // target's bytes instead (the image case).
    // Each dispatch writes bytes no other one writes. The stream puts no barrier between the dispatches, so two of them
    // writing the same bytes may run together and land in either order (DispatchChain.KeepsOverlap, OverlapWritesApart:
    // the console leaves that order open too). An earlier version wrote four rotating buffers four times each, and the
    // full path with replay off once left the third write of a buffer last (109 for 113): a scene that relied on an order
    // the stream does not ask for, not a replay race.
    private RebindRun StoreRotating(bool replay, bool bufferChanges, bool verify, bool drawTarget)
    {
        using var rig = CreateReplayRig()!;
        var savedVerify = DispatchReplayOptions.Verify;
        DispatchReplayOptions.Verify = verify;
        try
        {
            rig.Host.DrawReplayEnabled = replay;
            rig.Host.DispatchReplayEnabled = replay;
            rig.Host.DispatchReplayBufferChanges = bufferChanges;
            var outputs = Enumerable.Range(0, 16).Select(_ => rig.Memory.Allocate(64 * 4, 0x10000)).ToArray();
            foreach (var output in outputs)
            {
                rig.Memory.Write(output, new byte[64 * 4]);
            }

            var pm4 = new ScenePm4();
            ulong target = 0;
            if (drawTarget)
            {
                // A render target the GPU draws into, whose bytes the fifth dispatch then writes as a storage buffer.
                const uint Side = 16;
                target = rig.Memory.Allocate(0x10000, 0x10000);
                rig.Memory.Write(target, new byte[0x10000]);
                var state = new SceneState(Side, Side).ColorTarget(0, target, Side, Side);
                SceneVertex[] quad =
                [
                    SceneVertex.At(-1, -1, 0.5f, 0, 0, 1, 1), SceneVertex.At(1, -1, 0.5f, 0, 0, 1, 1),
                    SceneVertex.At(-1, 1, 0.5f, 0, 0, 1, 1), SceneVertex.At(-1, 1, 0.5f, 0, 0, 1, 1),
                    SceneVertex.At(1, -1, 0.5f, 0, 0, 1, 1), SceneVertex.At(1, 1, 0.5f, 0, 0, 1, 1),
                ];
                rig.DrawMesh(pm4, state, quad);
            }

            for (var index = 0u; index < 16; index++)
            {
                var address = drawTarget && index == 4 ? target : outputs[index];
                rig.Dispatch(pm4, StoreUserWord, [.. Descriptors.Buffer(address, 4, 64), 100 + index], 1);
            }

            rig.Submit(pm4);
            Report(rig, $"rotating replay={replay} buffers={bufferChanges} verify={verify} target={drawTarget}");
            Assert.Empty(rig.Fatals);
            uint[] words = [.. outputs.SelectMany(output => rig.Read<uint>(output, 64))];
            if (drawTarget)
            {
                words = [.. words, .. rig.Read<uint>(target, 64)];
            }

            return new RebindRun(words, rig.Host.ReplayCounts.Dispatches, rig.Host.RebindingReplays, rig.Host.VerifiedDispatchReplays);
        }
        finally
        {
            DispatchReplayOptions.Verify = savedVerify;
        }
    }

    // A dispatch whose buffer descriptor differs from the sealed one's replays by binding its buffers again
    // (TryReplayDispatchRebinding) and writes what the full path writes; without the rebinding replay it misses (buffers);
    // under verify every replay is bound again in full and compared field by field.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DispatchesIntoMovingBuffersReplayByRebindingAndWriteAsWithout(bool drawTarget)
    {
        if (CreateReplayRig() is not { } probe) return;
        probe.Dispose();
        var without = StoreRotating(replay: false, bufferChanges: false, verify: false, drawTarget);
        var missing = StoreRotating(replay: true, bufferChanges: false, verify: false, drawTarget);
        var rebinding = StoreRotating(replay: true, bufferChanges: true, verify: false, drawTarget);
        var verified = StoreRotating(replay: true, bufferChanges: true, verify: true, drawTarget);

        for (var output = 0; output < 16; output++)
        {
            // Each buffer holds its dispatch's word; the fifth dispatch went to the target when there is one.
            var expected = drawTarget && output == 4 ? 0u : 100u + (uint)output;
            Assert.All(without.Words.AsSpan(output * 64, 64).ToArray(), word => Assert.Equal(expected, word));
        }

        if (drawTarget)
        {
            Assert.All(without.Words.AsSpan(16 * 64, 64).ToArray(), word => Assert.Equal(104u, word));
        }

        Assert.Equal(without.Words, missing.Words);
        Assert.Equal(without.Words, rebinding.Words);
        Assert.Equal(without.Words, verified.Words);
        Assert.Equal(0, without.Replays);
        // Without the rebinding replay every dispatch here misses on its buffer descriptor.
        Assert.Equal(0, missing.Rebinding);
        Assert.Equal(0, missing.Replays);
        Assert.True(rebinding.Rebinding >= 10, $"rebinding replays: {rebinding.Rebinding}");
        Assert.True(rebinding.Replays > missing.Replays);
        Assert.Equal(verified.Replays, verified.Verified);
        Assert.True(verified.Verified >= 10, $"verified replays: {verified.Verified}");
    }

    // 64-thread groups; thread t adds record t of the read-only V# s[12:15] and record t of the read-only V# the table at
    // s[4:5] holds (a scalar load materialized into the flattened resource table), and writes the sum to record s6 + t of
    // the V# s[0:3].
    private static readonly uint[] LoadTwoStore =
    [
        0xF4080202, 0xFA000000,    // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xE0302000, 0x80030200,    // buffer_load_dword v2, v0, s[12:15], 0 idxen
        0xBF8CC07F,                // s_waitcnt lgkmcnt(0)
        0xE0302000, 0x80020300,    // buffer_load_dword v3, v0, s[8:11], 0 idxen
        0xBF8C3F70,                // s_waitcnt vmcnt(0)
        0x4A040503,                // v_add_nc_u32_e32 v2, v3, v2
        0x4A020006,                // v_add_nc_u32_e32 v1, s6, v0
        0xE0702000, 0x80000201,    // buffer_store_dword v2, v1, s[0:3], 0 idxen
        0xBF810000,                // s_endpgm
    ];

    private sealed record SourceTableRun(uint[] Words, long Replays, long Rebinding, long Tables, long Verified, long Kept, long Mismatches,
        string[] Fatals);

    private const int SourceTableDispatches = 16;

    // SourceTableDispatches dispatches of LoadTwoStore into one output buffer, each into 64 records of its own (so no
    // two write the same bytes; see StoreRotating), reading the read-only source buffer source(i) and the table table(i).
    // The output descriptor never changes; what moves between consecutive dispatches is the read-only source buffer in the
    // user data, the table words (the V# of the other read-only buffer), or both.
    private SourceTableRun LoadAddTable(Func<int, int> source, Func<int, int> table, bool replay, bool bufferChanges, bool verify,
        bool staleTable = false)
    {
        using var rig = CreateReplayRig()!;
        var savedVerify = DispatchReplayOptions.Verify;
        DispatchReplayOptions.Verify = verify;
        try
        {
            rig.Host.DrawReplayEnabled = replay;
            rig.Host.DispatchReplayEnabled = replay;
            rig.Host.DispatchReplayBufferChanges = bufferChanges;
            rig.Host.DispatchReplayStaleTableForTest = staleTable;
            var output = rig.Memory.Allocate(SourceTableDispatches * 64 * 4, 0x10000);
            rig.Memory.Write(output, new byte[SourceTableDispatches * 64 * 4]);
            var sources = Enumerable.Range(0, 4).Select(index =>
            {
                var address = rig.Memory.Allocate(64 * 4, 0x10000);
                rig.Memory.Write<uint>(address, Enumerable.Range(0, 64).Select(record => (uint)(1000 * (index + 1) + record)).ToArray());
                return address;
            }).ToArray();
            // The buffers the tables name: table j's holds 100000 * (j + 1) in every record.
            var tableSources = Enumerable.Range(0, 4).Select(index =>
            {
                var address = rig.Memory.Allocate(64 * 4, 0x10000);
                rig.Memory.Write<uint>(address, Enumerable.Repeat((uint)(100000 * (index + 1)), 64).ToArray());
                return address;
            }).ToArray();
            var tables = Enumerable.Range(0, SourceTableDispatches).Select(index =>
            {
                // A table of its own per dispatch, holding the V# of table(index)'s buffer: the pointer always differs,
                // the words only where table(index) does.
                var address = rig.Memory.Allocate(256, 256);
                rig.Memory.Write<uint>(address, Descriptors.Buffer(tableSources[table(index)], 4, 64));
                return address;
            }).ToArray();
            var pm4 = new ScenePm4();
            for (var index = 0; index < SourceTableDispatches; index++)
            {
                rig.Dispatch(pm4, LoadTwoStore,
                [
                    .. Descriptors.Buffer(output, 4, SourceTableDispatches * 64), (uint)tables[index], (uint)(tables[index] >> 32),
                    (uint)(index * 64), 0, 0, 0, 0, 0, .. Descriptors.Buffer(sources[source(index)], 4, 64),
                ], 1);
            }

            try
            {
                rig.Submit(pm4);
            }
            catch (SceneFatalException exception) when (staleTable)
            {
                // The verify fatal: the run stops there, with nothing to read back.
                Output.WriteLine($"stopped by the fatal error: {exception.Message}");
                return new SourceTableRun([], rig.Host.ReplayCounts.Dispatches, rig.Host.RebindingReplays, rig.Host.TableReplays,
                    rig.Host.VerifiedDispatchReplays, rig.Host.DispatchReplayVerifyKeptCaptures, rig.Host.DispatchReplayVerifyMismatches,
                    [.. rig.Fatals]);
            }

            Report(rig, $"source/table replay={replay} buffers={bufferChanges} verify={verify} stale={staleTable}");
            Output.WriteLine("  engine: " + EngineDispatchReplayReport());
            return new SourceTableRun(rig.Read<uint>(output, SourceTableDispatches * 64), rig.Host.ReplayCounts.Dispatches,
                rig.Host.RebindingReplays, rig.Host.TableReplays, rig.Host.VerifiedDispatchReplays, rig.Host.DispatchReplayVerifyKeptCaptures,
                rig.Host.DispatchReplayVerifyMismatches, [.. rig.Fatals]);
        }
        finally
        {
            DispatchReplayOptions.Verify = savedVerify;
        }
    }

    // The engine's side (RenderRecorder: dispatch_replays, dispatch_replay_miss=..., and why programs cannot seal).
    private static string EngineDispatchReplayReport()
    {
        var recorder = typeof(DispatchReplayOptions).Assembly.GetType("SharpEmu.Libs.Gpu.Rendering.RenderRecorder")!;
        const System.Reflection.BindingFlags Flags = System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic |
            System.Reflection.BindingFlags.Public;
        return recorder.GetMethod("TakeDispatchReplayReport", Flags)!.Invoke(null, null) + " unreplayable=" +
            recorder.GetMethod("DescribeUnreplayablePrograms", Flags)!.Invoke(null, null);
    }

    private static uint[] ExpectedLoadAddTable(Func<int, int> source, Func<int, int> table) =>
    [
        .. Enumerable.Range(0, SourceTableDispatches).SelectMany(index =>
            Enumerable.Range(0, 64).Select(record => (uint)(1000 * (source(index) + 1) + record + 100000 * (table(index) + 1)))),
    ];

    private void AssertLoadAddTable(Func<int, int> source, Func<int, int> table, int minimumRebinding, int minimumTables)
    {
        var expected = ExpectedLoadAddTable(source, table);
        var without = LoadAddTable(source, table, replay: false, bufferChanges: false, verify: false);
        var rebinding = LoadAddTable(source, table, replay: true, bufferChanges: true, verify: false);
        var verified = LoadAddTable(source, table, replay: true, bufferChanges: true, verify: true);
        Assert.Empty(without.Fatals);
        Assert.Empty(rebinding.Fatals);
        Assert.Empty(verified.Fatals);
        Assert.Equal(expected, without.Words);
        Assert.Equal(expected, rebinding.Words);
        Assert.Equal(expected, verified.Words);
        Assert.Equal(0, without.Replays);
        Assert.True(rebinding.Rebinding >= minimumRebinding, $"rebinding replays: {rebinding.Rebinding}");
        Assert.True(rebinding.Tables + rebinding.Rebinding >= minimumTables, $"table replays: {rebinding.Tables}");
        Assert.Equal(verified.Replays, verified.Verified);
        Assert.Equal(0, verified.Mismatches);
        Assert.True(verified.Verified >= minimumRebinding, $"verified replays: {verified.Verified}");
        // Verify keeps the capture a replay kept, as the normal mode does, so replays of a replay-updated capture
        // (BuffersRebound) are compared too, not only first replays after a full bind.
        Assert.True(verified.Kept >= minimumRebinding - 1, $"captures verify kept: {verified.Kept}");
    }

    // A read-only buffer that moves from one dispatch to the next (the written one and the table words stand): the
    // rebinding replay binds it again and every dispatch reads its own source, as the full path does.
    [Fact]
    public void AReadOnlyBufferThatMovesBetweenDispatchesIsReadFromItsNewPlace()
    {
        if (CreateReplayRig() is not { } probe) return;
        probe.Dispose();
        AssertLoadAddTable(index => index % 4, _ => 0, minimumRebinding: 12, minimumTables: 0);
    }

    // The read-only buffer and the table words change apart and together: source 0,1,1,2,2,3,3,0,..., table 0,0,0,1,1,1,0,...
    // (one dispatch moves the buffer, the next the table, some both), so a replay starts from a capture a rebinding replay
    // updated with the other's table.
    [Fact]
    public void ABufferAndATableThatChangeApartAndTogetherReplayAsTheFullPath()
    {
        if (CreateReplayRig() is not { } probe) return;
        probe.Dispose();
        AssertLoadAddTable(index => (index + 1) / 2 % 4, index => index / 3 % 2, minimumRebinding: 8, minimumTables: 10);
    }

    // A replay that leaves the argument buffer naming the sealed dispatch's table (the test seam writes the last table
    // upload's pointer where the replay writes the argument buffer again) is caught by verify: the bytes the replayed table pointer names are not
    // the stage's table words (field flattened_table), counted and fatal. (Here the shader's buffer is bound from the
    // materialized descriptor, so the stale words do not change what it writes: only the bytes behind the pointer show it,
    // which is why verify reads them. A program that reads table words as data uses device addresses and is not replayed.)
    [Fact]
    public void VerifyFindsAReplayThatKeptAStaleTable()
    {
        if (CreateReplayRig() is not { } probe) return;
        probe.Dispose();
        Func<int, int> source = _ => 0;
        Func<int, int> table = index => index % 3;
        var stale = LoadAddTable(source, table, replay: true, bufferChanges: true, verify: false, staleTable: true);
        Assert.Empty(stale.Fatals);
        Assert.True(stale.Replays >= 12, $"replays with the stale table: {stale.Replays}");
        var caught = LoadAddTable(source, table, replay: true, bufferChanges: true, verify: true, staleTable: true);
        Assert.True(caught.Mismatches >= 1, "verify did not count the stale table");
        Assert.Contains(caught.Fatals, message => message.Contains("verify mismatch field=flattened_table", StringComparison.Ordinal));
    }

    /// <summary>
    /// SHARPEMU_BENCH_DISPATCH_REPLAY=&lt;rounds&gt;: microseconds per dispatch through the whole path (interpreter, command
    /// thread, worker, GPU) for runs of 256 dispatches of one program that samples a texture and writes one of eight
    /// output buffers in turn, with replay off, replay on without and with the rebinding replay, in ABBA order.
    /// </summary>
    [Fact]
    public void DispatchReplayCostPerDispatch()
    {
        if (!int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_BENCH_DISPATCH_REPLAY"), out var rounds) || rounds <= 0)
        {
            return;
        }

        foreach (var texture in new[] { false, true })
        {
            MeasureDispatchReplay(rounds, texture);
        }
    }

    /// <summary>
    /// SHARPEMU_BENCH_DISPATCH_BINDS=&lt;rounds&gt; (with SHARPEMU_PROFILE_RENDER=1): the worker's time per dispatch in the
    /// written-buffer binding chain (BindStageStorageBuffer: check, flush/resolve, invalidate, write note, report) for runs
    /// of 256 dispatches that all write one buffer (the best case for a per-submission binding memo: every bind after the
    /// first repeats the one before it) and that write eight buffers in turn, replay off, ABBA. What a memo could save per
    /// written bind is at most the chain's time here.
    /// </summary>
    [Fact]
    public void DispatchWrittenBindCost()
    {
        if (!int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_BENCH_DISPATCH_BINDS"), out var rounds) || rounds <= 0)
        {
            return;
        }

        using var rig = CreateReplayRig();
        if (rig is null) return;
        rig.Host.DispatchReplayEnabled = false;
        const int Dispatches = 256;
        var outputs = Enumerable.Range(0, 8).Select(_ => rig.Memory.Allocate(64 * 4, 0x10000)).ToArray();
        ScenePm4 Stream(int buffers)
        {
            var pm4 = new ScenePm4();
            for (var index = 0; index < Dispatches; index++)
            {
                rig.Dispatch(pm4, StoreUserWord, [.. Descriptors.Buffer(outputs[index % buffers], 4, 64), (uint)index], 1);
            }

            return pm4;
        }

        var phaseTicks = typeof(SharpEmu.Libs.VideoOut.RenderPhaseProfile).GetMethod("PhaseTicks",
                System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)!
            .CreateDelegate<Func<SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase, long>>();
        var phases = new[]
        {
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.DeferredDispatchTranslation,
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.ResourceBinding,
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingBufferCheck,
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingWrittenBuffer,
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingWrittenInvalidate,
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingWrittenNote,
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingReport,
        };
        var arms = new (string Name, ScenePm4 Stream)[] { ("one buffer", Stream(1)), ("eight buffers", Stream(8)) };
        var totals = new double[arms.Length, phases.Length + 1];

        (double Cpu, double[] Phases) Run(ScenePm4 pm4)
        {
            var before = phases.Select(phase => phaseTicks(phase)).ToArray();
            using var process = System.Diagnostics.Process.GetCurrentProcess();
            var cpuBefore = process.TotalProcessorTime;
            for (var round = 0; round < rounds; round++)
            {
                rig.Submit(pm4);
            }

            process.Refresh();
            var per = (double)rounds * Dispatches;
            return ((process.TotalProcessorTime - cpuBefore).TotalMilliseconds * 1000 / per,
                phases.Select((phase, index) => (phaseTicks(phase) - before[index]) * 1e6 / System.Diagnostics.Stopwatch.Frequency / per).ToArray());
        }

        foreach (var arm in arms)
        {
            _ = Run(arm.Stream);
        }

        foreach (var order in new[] { new[] { 0, 1 }, new[] { 1, 0 }, new[] { 1, 0 }, new[] { 0, 1 } })
        {
            foreach (var arm in order)
            {
                var (cpu, times) = Run(arms[arm].Stream);
                totals[arm, 0] += cpu / 4;
                for (var phase = 0; phase < phases.Length; phase++)
                {
                    totals[arm, phase + 1] += times[phase] / 4;
                }
            }
        }

        for (var arm = 0; arm < arms.Length; arm++)
        {
            Output.WriteLine($"written binds, {arms[arm].Name}: process cpu {totals[arm, 0]:F2} us per dispatch, worker " +
                string.Join(", ", phases.Select((phase, index) => $"{phase} {totals[arm, index + 1]:F3}")) +
                (SharpEmu.Libs.VideoOut.RenderPhaseProfile.Enabled ? string.Empty : " (SHARPEMU_PROFILE_RENDER is off: no phases)"));
        }

        Assert.Empty(rig.Fatals);
    }

    private void MeasureDispatchReplay(int rounds, bool texture)
    {
        using var rig = CreateReplayRig();
        if (rig is null) return;
        const int Dispatches = 256;
        var outputs = Enumerable.Range(0, 8).Select(_ => rig.Memory.Allocate(64 * 4, 0x10000)).ToArray();
        var image = rig.Memory.Allocate(64 * 64 * 4, 0x10000);
        rig.Memory.Write<uint>(image, Enumerable.Range(0, 64 * 64).Select(texel => (uint)texel * 3).ToArray());
        var pm4 = new ScenePm4();
        for (var index = 0; index < Dispatches; index++)
        {
            var output = Descriptors.Buffer(outputs[index % outputs.Length], 4, 64);
            rig.Dispatch(pm4, texture ? LoadTexelStore : StoreUserWord,
                texture ? [.. Descriptors.Texture(image, 22, 64, 64), .. output, (uint)index] : [.. output, (uint)index], 1);
        }

        // With SHARPEMU_PROFILE_RENDER=1 the worker's own time per dispatch: the dispatch translation phase, which holds
        // the preparation, binding and encode of each dispatch (the wall time below includes the GPU and the hand-offs).
        var phaseTicks = typeof(SharpEmu.Libs.VideoOut.RenderPhaseProfile).GetMethod("PhaseTicks",
                System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)!
            .CreateDelegate<Func<SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase, long>>();
        var phases = new[]
        {
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.DeferredDispatchTranslation,
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.ResourceBinding,
            SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.ArgumentBufferWrite,
        };

        (double Wall, double[] Phases) Run(bool replay, bool bufferChanges)
        {
            rig.Host.DispatchReplayEnabled = replay;
            rig.Host.DispatchReplayBufferChanges = bufferChanges;
            rig.Submit(pm4);
            var before = phases.Select(phase => phaseTicks(phase)).ToArray();
            using var process = System.Diagnostics.Process.GetCurrentProcess();
            var cpuBefore = process.TotalProcessorTime;
            for (var round = 0; round < rounds; round++)
            {
                rig.Submit(pm4);
            }

            process.Refresh();
            var cpu = process.TotalProcessorTime - cpuBefore;
            var per = (double)rounds * Dispatches;
            // Process CPU time (every thread: interpreter, command thread, worker), which other load on the machine moves
            // far less than wall time; the phases are wall time inside the worker's scopes.
            return (cpu.TotalMilliseconds * 1000 / per,
                phases.Select((phase, index) => (phaseTicks(phase) - before[index]) * 1e6 / System.Diagnostics.Stopwatch.Frequency / per).ToArray());
        }

        var arms = new (string Name, bool Replay, bool Buffers)[] { ("off", false, false), ("replay", true, false), ("rebinding", true, true) };
        var walls = new double[arms.Length];
        var totals = new double[arms.Length, phases.Length];
        // Warm every arm first: the first runs of a fresh host are several times slower.
        foreach (var arm in arms)
        {
            _ = Run(arm.Replay, arm.Buffers);
        }

        foreach (var order in new[] { new[] { 0, 1, 2 }, new[] { 2, 1, 0 }, new[] { 2, 1, 0 }, new[] { 0, 1, 2 } })
        {
            foreach (var arm in order)
            {
                var (wall, phaseTimes) = Run(arms[arm].Replay, arms[arm].Buffers);
                Output.WriteLine($"  run {arms[arm].Name}: cpu {wall:F2} translation {phaseTimes[0]:F2}");
                walls[arm] += wall / 4;
                for (var phase = 0; phase < phases.Length; phase++)
                {
                    totals[arm, phase] += phaseTimes[phase] / 4;
                }
            }
        }

        for (var arm = 0; arm < arms.Length; arm++)
        {
            Output.WriteLine($"{(texture ? "texture" : "plain")} dispatch replay {arms[arm].Name}: process cpu {walls[arm]:F2} us per dispatch, worker " +
                string.Join(", ", phases.Select((phase, index) => $"{phase} {totals[arm, index]:F2}")) +
                (SharpEmu.Libs.VideoOut.RenderPhaseProfile.Enabled ? string.Empty : " (SHARPEMU_PROFILE_RENDER is off: no phases)"));
        }

        Report(rig, "bench");
        Output.WriteLine($"rebinding replays={rig.Host.RebindingReplays} storage_image={rig.Host.ReplayCount(true, "storage_image")} " +
            $"unstamped={rig.Host.ReplayCount(true, "unstamped")}");
        Assert.Empty(rig.Fatals);
    }
}
