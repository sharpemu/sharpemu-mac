// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Rendering;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// A depth-stencil surface bound for its stencil alone while guest memory has newer depth: the depth plane stays out of the
/// texture until something uses it, and the stencil goes back alone (MetalImageCache.DepthPlaneIdle.cs). Whatever is read
/// afterwards, on the device and in guest memory, is what it is with SHARPEMU_METAL_V2_DEPTH_PLANE_IDLE=0.
/// </summary>
public sealed class DepthPlaneIdleSceneTests(ITestOutputHelper output) : SceneTestBase(output)
{
    private const uint Width = 128;
    private const uint Height = 192; // Three rows of 64 KiB blocks at 4 bytes a texel, 128 texels each way: the last half empty.
    private const uint Format8Uint = 5;
    private const uint Format32Uint = 20;
    private const uint Format32Float = 22;
    private const uint DepthTileMode = 24;
    private const int GuestBytes = 0x40000;

    // v0 = s16 * 8 + v0; v1 = s17 * 8 + v1; image_load v4, v[0:1], s[0:7]; v4 += 1; image_store v4, v[0:1], s[8:15]: one
    // texel a thread of an 8x8 group, the image descriptors in s0-s15 and the group's id behind them.
    private static readonly uint[] LoadAddOneStore =
    [
        0xD7460000, 0x04010610, 0xD7460001, 0x04050611,
        0xF0001108, 0x00000400, 0xBF8C3F70, 0x4A080881, 0xF0201108, 0x00020400, 0xBF810000,
    ];

    // The surface, and the images other passes put over its two planes: a depth target without stencil, a colour target of
    // its depth format, both also at half the height, and the 8-bit view of its stencil.
    private sealed class Surface(SceneRig rig, bool htile)
    {
        public DepthRig Depth { get; } = new(rig, Width, Height, zFormat: 3, stencil: true);
        public ulong Htile { get; } = htile ? rig.Memory.Allocate(0x10000, 0x8000) : 0;
        public ScenePm4 Pm4 => Depth.Pm4;

        public SceneState State()
        {
            var state = Depth.State();
            if (Htile != 0)
            {
                state.Context[Cx.DbZInfo] |= 1u << 29;
                state.Context[Cx.DbHtileDataBase] = (uint)(Htile >> 8);
                state.Context[0x01E] = (uint)(Htile >> 40);
            }

            return state;
        }

        public SceneState StencilOnly(CompareFunc func, StencilFace face)
        {
            var state = State().DepthControl(false, false, CompareFunc.Always, stencil: true, stencilFunc: func);
            DepthSceneTests.SetStencil(state, face);
            return state;
        }
    }

    private static readonly StencilFace Replace = new(0, 3, 3);

    private static void DrawBothPlanes(Surface s, float z, byte stencil, (int X0, int Y0, int X1, int Y1) r)
    {
        var state = s.State().DepthControl(true, true, CompareFunc.Always, stencil: true, stencilFunc: CompareFunc.Always);
        DepthSceneTests.SetStencil(state, Replace with { Ref = stencil });
        s.Depth.Draw(state, s.Depth.Rect(z, 0, 0, 1, r.X0, r.Y0, r.X1, r.Y1));
    }

    // The depth memory written as another image: a depth target with no stencil, or an R32_FLOAT colour target.
    private static void DrawOther(SceneRig rig, Surface s, bool color, uint height, float z, (int X0, int Y0, int X1, int Y1) r)
    {
        SceneState state;
        if (color)
        {
            state = new SceneState(Width, height).ColorTarget(0, s.Depth.Depth, Width, height, format: 4, numberType: 7, tileMode: DepthTileMode);
        }
        else
        {
            state = new SceneState(Width, height).DepthTarget(s.Depth.Depth, Width, height, zFormat: 3).DepthControl(true, true, CompareFunc.Always);
            state.Context[Cx.CbTargetMask] = 0;
        }

        var y1 = Math.Min(r.Y1, (int)height);
        var y0 = Math.Min(r.Y0, y1 - 1);
        rig.DrawMesh(s.Pm4, state, SceneDraws.Quad(z, z, 0, 0, 1f, -1f + (2f * r.X0 / Width), 1f - (2f * y1 / height),
            -1f + (2f * r.X1 / Width), 1f - (2f * y0 / height)));
    }

    // Every texel of one image plus one, stored into another (or itself), both of the surface's extent.
    private static void AddOne(SceneRig rig, Surface s, uint[] from, uint[] to)
    {
        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.ComputeShader(rig.Program(LoadAddOneStore), 8, 8, 1, [.. from, .. to], true, true, false, 1, 0);
        state.Emit(s.Pm4).DispatchDirect(Width / 8, Height / 8, 1);
        s.Pm4.Event(ScenePm4.EventCsPartialFlush);
    }

    private static uint[] StencilView(Surface s) => Descriptors.Texture(s.Depth.Stencil, Format8Uint, Width, Height, tileMode: DepthTileMode);

    private static void AddOneToStencil(SceneRig rig, Surface s) => AddOne(rig, s, StencilView(s), StencilView(s));

    private sealed record Outcome(List<(string Name, byte[] Bytes)> Read, long Left, long Loaded, long Writebacks, long MovedBytes);

    private static void AssertSame(Outcome expected, Outcome actual, string what)
    {
        Assert.Equal(expected.Read.Count, actual.Read.Count);
        for (var index = 0; index < expected.Read.Count; index++)
        {
            var (name, bytes) = expected.Read[index];
            var wrong = Enumerable.Range(0, bytes.Length).Count(at => bytes[at] != actual.Read[index].Bytes[at]);
            Assert.True(wrong == 0, $"{what}: {name} differs in {wrong} of {bytes.Length} bytes");
        }
    }

    // The order of Ghost of Tsushima's frame end: both planes drawn, the depth memory written as another image, one pass that
    // writes stencil and one that only tests it, and at last the depth sampled.
    private Outcome FrameEnd(bool idle, bool color, uint otherHeight, bool htile)
    {
        using var rig = CreateRig()!;
        var cache = rig.Host.ImageCache;
        cache.DepthPlaneIdle = idle;
        var s = new Surface(rig, htile);
        DrawBothPlanes(s, 0.5f, 0x11, (0, 0, (int)Width, (int)Height));
        DrawBothPlanes(s, 0.25f, 0x22, (10, 20, 90, 170));
        DrawOther(rig, s, color, otherHeight, 0.75f, (0, 0, (int)Width, (int)otherHeight));
        DrawOther(rig, s, color, otherHeight, 0.875f, (30, 40, 100, 90));
        rig.Submit(s.Pm4);
        var before = cache.WritebackBytes;
        cache.TakeDeviceAliasPublishes();
        var writes = new ScenePm4();
        rig.DrawMesh(writes, s.StencilOnly(CompareFunc.Equal, new StencilFace(0, 3, 3, Ref: 0x33, Mask: 0x20)), s.Depth.Full(0.1f, 1, 0, 0));
        rig.DrawMesh(writes, new SceneState(16, 16).ColorTarget(0, rig.ColorTarget(16, 16), 16, 16), SceneDraws.Quad(0.5f, 1, 1, 1));
        rig.DrawMesh(writes, s.StencilOnly(CompareFunc.Equal, new StencilFace(0, 0, 0, Ref: 0x33, Write: 0)), s.Depth.Rect(0.1f, 0, 1, 0, 0, 0, 64, 150));
        rig.Submit(writes);
        // What the stencil passes moved: bytes written back to guest memory, and copies between the images on the device.
        var moved = cache.WritebackBytes - before + (cache.TakeDeviceAliasPublishes() * Width * Height * 4);
        var (left, _, _) = cache.DepthPlaneIdleForTest;
        var last = new ScenePm4();
        var readback = rig.ColorTarget(Width, Height);
        rig.DrawMesh(last, new SceneState(Width, Height).ColorTarget(0, readback, Width, Height, format: 4, numberType: 7),
            SceneDraws.TexturedQuad(), ScenePrograms.SampledTexture,
            [.. DepthView(s), .. Descriptors.Sampler()]);
        rig.Submit(last);
        var read = new List<(string, byte[])>
        {
            ("depth sampled", rig.ReadImage(readback, Width, Height)), ("colour", rig.ReadImage(s.Depth.Color, Width, Height)),
            ("stencil in guest memory", rig.Read(s.Depth.Stencil, GuestBytes / 4)), ("depth in guest memory", rig.Read(s.Depth.Depth, GuestBytes)),
        };
        if (htile)
        {
            read.Add(("htile", rig.Read(s.Htile, 0x10000)));
        }

        Assert.Empty(rig.Fatals);
        var (_, loaded, writebacks) = cache.DepthPlaneIdleForTest;
        return new Outcome(read, left, loaded, writebacks, moved);
    }

    [Theory]
    [InlineData(false, Height, false)]
    [InlineData(true, Height, false)]
    [InlineData(false, 128u, false)]
    [InlineData(true, 128u, false)]
    [InlineData(false, Height, true)]
    [InlineData(true, 128u, true)]
    public void PassesThatUseOnlyTheStencilLeaveTheDepthPlaneInGuestMemory(bool color, uint otherHeight, bool htile)
    {
        using (var probe = CreateRig())
        {
            if (probe is null) return;
        }

        var whole = FrameEnd(false, color, otherHeight, htile);
        var idle = FrameEnd(true, color, otherHeight, htile);
        Output.WriteLine($"left={idle.Left} loaded={idle.Loaded} stencil writebacks={idle.Writebacks} moved {whole.MovedBytes:N0} -> {idle.MovedBytes:N0}");
        AssertSame(whole, idle, "frame end");
        Assert.Equal((0L, 0L, 0L), (whole.Left, whole.Loaded, whole.Writebacks));
        Assert.Equal(2, idle.Left);
        Assert.True(whole.MovedBytes > 0);
        Assert.Equal(0, idle.MovedBytes);
        // The scene is what it says: the sampled depth holds what the other image left, over both of the surface's own.
        var depths = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(idle.Read[0].Bytes);
        Assert.Equal((0.75f, 0.875f), (depths[0], depths[(60 * (int)Width) + 50]));
    }

    private static uint[] DepthView(Surface s) => Descriptors.Texture(s.Depth.Depth, Format32Float, Width, Height, tileMode: DepthTileMode);

    // Depth and stencil stored by a dispatch through images of their own, then read by dispatches that take the stencil from
    // the depth texture's view of it and the depth from its R32 image, and last a draw that tests both.
    private (Outcome Outcome, long Copies) ResolveAndRead(bool idle)
    {
        using var rig = CreateRig()!;
        var cache = rig.Host.ImageCache;
        cache.DepthPlaneIdle = idle;
        var s = new Surface(rig, htile: false);
        DrawBothPlanes(s, 0.5f, 0x11, (0, 0, (int)Width, (int)Height));
        var depths = Enumerable.Range(0, (int)(Width * Height)).Select(static at => 0.25f + ((at % 977) / 4096f)).ToArray();
        var stencils = Enumerable.Range(0, (int)(Width * Height)).Select(static at => (byte)(at % 251)).ToArray();
        var newDepth = rig.LinearImage(Width, Height, 4, System.Runtime.InteropServices.MemoryMarshal.AsBytes(depths.AsSpan()));
        var newStencil = rig.LinearImage(Width, Height, 1, stencils);
        AddOne(rig, s, Descriptors.Texture(newDepth, Format32Uint, Width, Height), DepthView(s));
        AddOne(rig, s, Descriptors.Texture(newStencil, Format8Uint, Width, Height), StencilView(s));
        rig.Submit(s.Pm4);
        _ = cache.TakeDeviceAliasPublishes();
        var reads = new Surface(rig, htile: false);
        var outputs = new List<(string, ulong, uint)>();
        for (var pass = 0; pass < 3; pass++)
        {
            var (stencilOut, depthOut) = (rig.ColorTarget(Width, Height, 1), rig.ColorTarget(Width, Height));
            AddOne(rig, reads, StencilView(s), Descriptors.Texture(stencilOut, Format8Uint, Width, Height));
            AddOne(rig, reads, DepthView(s), Descriptors.Texture(depthOut, Format32Uint, Width, Height));
            outputs.Add(($"stencil read {pass}", stencilOut, 1));
            outputs.Add(($"depth read {pass}", depthOut, 4));
        }

        rig.Submit(reads.Pm4);
        var copies = cache.TakeDeviceAliasPublishes();
        var test = s.State().DepthControl(true, false, CompareFunc.Less, stencil: true, stencilFunc: CompareFunc.Equal);
        DepthSceneTests.SetStencil(test, new StencilFace(0, 0, 0, Ref: 0x01, Mask: 0x01, Write: 0));
        var last = new ScenePm4();
        rig.DrawMesh(last, test, s.Depth.Full(0.375f, 0, 1, 0));
        rig.Submit(last);
        var read = outputs.Select(output => (output.Item1, rig.ReadImage(output.Item2, Width, Height, output.Item3))).ToList();
        read.Add(("colour", rig.ReadImage(s.Depth.Color, Width, Height)));
        read.Add(("depth in guest memory", rig.Read(s.Depth.Depth, GuestBytes)));
        read.Add(("stencil in guest memory", rig.Read(s.Depth.Stencil, GuestBytes / 4)));
        Assert.Empty(rig.Fatals);
        for (var at = 0; at < stencils.Length; at++)
        {
            Assert.Equal((byte)(stencils[at] + 2), read[0].Item2[at]);
            Assert.Equal(BitConverter.SingleToUInt32Bits(depths[at]) + 2, BitConverter.ToUInt32(read[1].Item2, at * 4));
        }

        var (left, loaded, writebacks) = cache.DepthPlaneIdleForTest;
        return (new Outcome(read, left, loaded, writebacks, 0), copies);
    }

    [Fact]
    public void ReadingTheStencilOfAResolvedSurfaceMovesNoDepth()
    {
        using (var probe = CreateRig())
        {
            if (probe is null) return;
        }

        var whole = ResolveAndRead(false);
        var idle = ResolveAndRead(true);
        Output.WriteLine($"depth copies {whole.Copies} -> {idle.Copies}");
        AssertSame(whole.Outcome, idle.Outcome, "resolve and read");
        Assert.True(whole.Copies >= 2, $"copies={whole.Copies}");
        Assert.Equal(0, idle.Copies);
    }

    // The planes and the colour target texel by texel, as the guest's passes leave them.
    private sealed class Model
    {
        public readonly float[] Depth = new float[Width * Height];
        public readonly byte[] Stencil = new byte[Width * Height];
        public readonly uint[] Color = new uint[Width * Height];

        public void Each((int X0, int Y0, int X1, int Y1) r, Action<int> texel)
        {
            for (var y = r.Y0; y < r.Y1; y++)
            {
                for (var x = r.X0; x < r.X1; x++) texel((y * (int)Width) + x);
            }
        }
    }

    private static uint Rgba(byte r, byte g, byte b) => 0xFF000000u | ((uint)b << 16) | ((uint)g << 8) | r;

    // One use of either plane, with everything it needs drawn at random.
    private readonly record struct Step(int Use, float Z, byte Value, byte Shade, (int X0, int Y0, int X1, int Y1) Rect, bool First, bool Second, int Bit)
    {
        public override string ToString() => $"{Use}({Z:0.###} {Value:x2} {Shade:x2} {Rect} {(First ? 1 : 0)}{(Second ? 1 : 0)} {Bit})";

        public static Step[] Order(int seed)
        {
            var random = new Random(seed);
            return [.. Enumerable.Range(0, 14).Select(_ =>
            {
                var (x0, y0) = (random.Next(0, (int)Width - 1), random.Next(0, (int)Height - 1));
                return new Step(random.Next(0, Uses), random.Next(1, 1024) / 1024f, (byte)random.Next(1, 255), (byte)random.Next(1, 255),
                    (x0, y0, random.Next(x0 + 1, (int)Width + 1), random.Next(y0 + 1, (int)Height + 1)), random.Next(2) == 0, random.Next(2) == 0, random.Next(8));
            })];
        }
    }

    // Any order of everything that touches either plane: every read gives what the model holds.
    private Outcome Play(bool idle, bool htile, IReadOnlyList<Step> steps, List<string> errors)
    {
        using var rig = CreateRig()!;
        var cache = rig.Host.ImageCache;
        cache.DepthPlaneIdle = idle;
        var s = new Surface(rig, htile);
        var model = new Model();
        var read = new List<(string, byte[])>();
        var pending = new List<(string Name, Func<byte[]> Read, byte[] Expected)>();
        var sent = 0;
        void Expect(string name, byte[] actual, byte[] expected)
        {
            var wrong = Enumerable.Range(0, expected.Length).Count(at => actual[at] != expected[at]);
            if (wrong != 0) errors.Add($"{name}: {wrong} of {expected.Length} bytes wrong");
        }

        void Submit()
        {
            var words = s.Pm4.ToArray();
            if (words.Length > sent) rig.Submit(words[sent..]);
            sent = words.Length;
            foreach (var (name, readback, expected) in pending) Expect(name, readback(), expected);
            pending.Clear();
        }

        static byte[] Bytes<T>(T[] values) where T : unmanaged =>
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

        void ReadHtileBeforeAnotherImageWritesTheDepth()
        {
            // The words describe the surface's own depth; what another image stores there they never see.
            if (s.Htile == 0) return;
            Submit();
            read.Add(("htile", rig.Read(s.Htile, 0x10000)));
        }

        DrawBothPlanes(s, 0.5f, 0x11, (0, 0, (int)Width, (int)Height));
        Array.Fill(model.Depth, 0.5f);
        Array.Fill(model.Stencil, (byte)0x11);
        Array.Fill(model.Color, Rgba(0, 0, 255));
        for (var step = 0; step < steps.Count; step++)
        {
            var (use, z, value, shade, r, first, second, bit) = steps[step];
            switch (use)
            {
                case 0:
                    DrawBothPlanes(s, z, value, r);
                    model.Each(r, at => (model.Depth[at], model.Stencil[at], model.Color[at]) = (z, value, Rgba(0, 0, 255)));
                    break;
                case 1 or 2:
                {
                    ReadHtileBeforeAnotherImageWritesTheDepth();
                    var height = first ? Height : 128u;
                    var y1 = Math.Min(r.Y1, (int)height);
                    r = (r.X0, Math.Min(r.Y0, y1 - 1), r.X1, y1);
                    DrawOther(rig, s, color: use == 2, height, z, r);
                    model.Each(r, at => model.Depth[at] = z);
                    break;
                }
                case 3 or 4 or 5:
                {
                    // Stencil written alone, everywhere or where one bit equals the reference's.
                    var mask = (byte)(1 << bit);
                    var state = s.StencilOnly(first ? CompareFunc.Always : CompareFunc.Equal, Replace with { Ref = value, Mask = mask });
                    s.Depth.Draw(state, s.Depth.Rect(z, shade / 255f, 0, 0, r.X0, r.Y0, r.X1, r.Y1));
                    model.Each(r, at =>
                    {
                        if (first || ((model.Stencil[at] ^ value) & mask) == 0) (model.Stencil[at], model.Color[at]) = (value, Rgba(shade, 0, 0));
                    });
                    break;
                }
                case 6 or 7:
                {
                    // Stencil tested alone.
                    var mask = (byte)(1 << bit);
                    var state = s.StencilOnly(CompareFunc.Equal, new StencilFace(0, 0, 0, Ref: value, Mask: mask, Write: 0));
                    s.Depth.Draw(state, s.Depth.Rect(z, 0, shade / 255f, 0, r.X0, r.Y0, r.X1, r.Y1));
                    model.Each(r, at =>
                    {
                        if (((model.Stencil[at] ^ value) & mask) == 0) model.Color[at] = Rgba(0, shade, 0);
                    });
                    break;
                }
                case 8:
                {
                    // Depth tested, with or without a write; the stencil neither.
                    s.Depth.Draw(s.State().DepthControl(true, first, CompareFunc.Less), s.Depth.Rect(z, 0, 0, shade / 255f, r.X0, r.Y0, r.X1, r.Y1));
                    model.Each(r, at =>
                    {
                        if (z >= model.Depth[at]) return;
                        model.Color[at] = Rgba(0, 0, shade);
                        if (first) model.Depth[at] = z;
                    });
                    break;
                }
                case 9:
                {
                    var readback = s.Depth.QueueDepthReadback();
                    pending.Add(($"step {step} depth", () => Bytes(readback()), Bytes(model.Depth)));
                    break;
                }
                case 10:
                {
                    var readback = s.Depth.QueueStencilReadback();
                    pending.Add(($"step {step} stencil", readback, (byte[])model.Stencil.Clone()));
                    break;
                }
                case 11:
                    AddOneToStencil(rig, s);
                    for (var at = 0; at < model.Stencil.Length; at++) model.Stencil[at]++;
                    break;
                case 13 or 14:
                {
                    // One plane read by a dispatch: the stencil through the depth texture, the depth through its R32 image.
                    var (view, format, bytes) = use == 13 ? (StencilView(s), Format8Uint, 1u) : (DepthView(s), Format32Uint, 4u);
                    var target = rig.ColorTarget(Width, Height, bytes);
                    AddOne(rig, s, view, Descriptors.Texture(target, format, Width, Height));
                    pending.Add(($"step {step} dispatch reads plane {use}", () => rig.ReadImage(target, Width, Height, bytes),
                        use == 13 ? [.. model.Stencil.Select(static texel => (byte)(texel + 1))] : Bytes(model.Depth.Select(static texel => BitConverter.SingleToUInt32Bits(texel) + 1).ToArray())));
                    break;
                }
                case 15:
                {
                    // The depth stored by a dispatch.
                    ReadHtileBeforeAnotherImageWritesTheDepth();
                    var texels = Enumerable.Range(0, model.Depth.Length).Select(at => (((at * 7) + value) % 1021) / 1024f).ToArray();
                    AddOne(rig, s, Descriptors.Texture(rig.LinearImage(Width, Height, 4, Bytes(texels)), Format32Uint, Width, Height), DepthView(s));
                    for (var at = 0; at < texels.Length; at++) model.Depth[at] = BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(texels[at]) + 1);
                    break;
                }
                case 12:
                    // The guest reads a plane, or stores all of one.
                    Submit();
                    if (first)
                    {
                        _ = rig.Read(second ? s.Depth.Depth : s.Depth.Stencil, GuestBytes / 4);
                    }
                    else if (step == 0 || steps[step - 1].Use is not (1 or 2 or 15))
                    {
                        // Before a guest store lands, the GPU worker publishes what the images under it owe. No worker
                        // runs here, so a read does it, unless another image has just taken the depth bytes over.
                        _ = rig.Read(s.Depth.Depth, GuestBytes);
                        _ = rig.Read(s.Depth.Stencil, GuestBytes / 4);
                    }

                    if (!first && second)
                    {
                        ReadHtileBeforeAnotherImageWritesTheDepth();
                        rig.WriteGuest(s.Depth.Depth, Bytes(Enumerable.Repeat(z, GuestBytes / 4).ToArray()));
                        Array.Fill(model.Depth, z);
                    }
                    else if (!first)
                    {
                        rig.WriteGuest(s.Depth.Stencil, Enumerable.Repeat(value, GuestBytes / 4).ToArray());
                        Array.Fill(model.Stencil, value);
                    }

                    break;
            }
        }

        var depth = s.Depth.QueueDepthReadback();
        var stencil = s.Depth.QueueStencilReadback();
        pending.Add(("last depth", () => Bytes(depth()), Bytes(model.Depth)));
        pending.Add(("last stencil", stencil, model.Stencil));
        Submit();
        Expect("colour", rig.ReadImage(s.Depth.Color, Width, Height), Bytes(model.Color));
        // What guest memory holds of both planes, read through new addresses by a rig that never saw them drawn.
        Expect("depth in guest memory", FromGuest(rig.Read(s.Depth.Depth, GuestBytes), stencil: false), Bytes(model.Depth));
        Expect("stencil in guest memory", FromGuest(rig.Read(s.Depth.Stencil, GuestBytes / 4), stencil: true), model.Stencil);
        if (s.Htile != 0)
        {
            read.Add(("htile", rig.Read(s.Htile, 0x10000)));
        }

        Assert.Empty(rig.Fatals);
        var (left, loaded, writebacks) = cache.DepthPlaneIdleForTest;
        return new Outcome(read, left, loaded, writebacks, 0);
    }

    private const int Uses = 16;

    // A plane's guest bytes as rows of texels.
    private byte[] FromGuest(byte[] plane, bool stencil)
    {
        using var rig = CreateRig()!;
        var address = rig.Memory.Allocate(GuestBytes, 0x10000);
        rig.Memory.Write(address, plane);
        var s = new Surface(rig, htile: false);
        var bytes = stencil ? 1u : 4u;
        var target = rig.ColorTarget(Width, Height, bytes);
        var minusOne = LoadAddOneStore.ToArray();
        minusOne[7] = 0x4A080880; // v4 += 0
        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        var format = stencil ? Format8Uint : Format32Uint;
        state.ComputeShader(rig.Program(minusOne), 8, 8, 1,
            [.. Descriptors.Texture(address, format, Width, Height, tileMode: DepthTileMode), .. Descriptors.Texture(target, format, Width, Height)],
            true, true, false, 1, 0);
        state.Emit(s.Pm4).DispatchDirect(Width / 8, Height / 8, 1);
        rig.Submit(s.Pm4);
        Assert.Empty(rig.Fatals);
        return rig.ReadImage(target, Width, Height, bytes);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void AnyOrderOfUsesReadsWhatWasWritten(int block)
    {
        using (var probe = CreateRig())
        {
            if (probe is null) return;
        }

        var (left, loaded, writebacks) = (0L, 0L, 0L);
        for (var seed = block * 20; seed < (block + 1) * 20; seed++)
        {
            var steps = Step.Order(seed);
            var htile = seed % 3 == 0;
            var errors = new List<string>();
            var played = Play(true, htile, steps, errors);
            Assert.True(errors.Count == 0, $"seed {seed} htile={htile}: {string.Join("; ", errors)} after {string.Join(" > ", steps)}");
            (left, loaded, writebacks) = (left + played.Left, loaded + played.Loaded, writebacks + played.Writebacks);
            if (htile)
            {
                // The model has no HTILE: its words are those of the whole transfers. Not where those read wrong: without the
                // rule, stencil still owed is lost where another image takes the depth bytes over on the device.
                var before = new List<string>();
                var whole = Play(false, htile, steps, before);
                if (before.Count == 0) AssertSame(whole, played, $"seed {seed}");
            }
        }

        Output.WriteLine($"left={left} loaded={loaded} stencil writebacks={writebacks}");
        Assert.True(left > 20 && loaded > 0 && writebacks > 5, $"left={left} loaded={loaded} writebacks={writebacks}");
    }
}
