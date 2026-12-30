// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Gpu.Metal.Tests.Scenes;
using SharpEmu.Libs.Gpu.GpuCommands;

namespace SharpEmu.PerfAudit;

/// <summary>
/// Whole frames as command streams, generated with our own programs: how many draws, dispatches, passes, compute encoders and
/// submissions they have, what they bind and what the guest waits for are those of the two titles they stand for; what they
/// show is not. A frame's picture depends on its G-buffer, its post chain and its dispatches, and every frame comes to the
/// same one. Three variants of each stream lie in guest memory, so that the guest writes one while the GPU reads the others.
/// </summary>
internal sealed class SyntheticFrames
{
    public const int Variants = 3;
    private const uint Rgba8 = 56;
    private const uint Rgba32F = 77;
    private const uint SmallEdge = 16;
    private const int Columns = 32, Rows = 16;
    // Our programs are a few dozen instructions long, a title's median some 250. What a program's length costs before it runs
    // is the compare of its code, once a draw, so they are filled up with instructions that do nothing.
    private const int CodePadding = 200;

    /// <param name="ValueAt">Where the value its label gets lies in the stream: the guest writes the frame's number there.</param>
    /// <param name="Waited">The guest waits for the label before it submits what follows.</param>
    public sealed record Submission(ulong Address, uint Length, ulong ValueAt, ulong Label, bool Waited);

    public sealed record Shape(string Name, int Draws, int Dispatches, int ComputeEncoders, int ShadowPasses, int ShadowDraws,
        int PrepassDraws, int GBufferPasses, int GBufferDraws, int PostPasses, int Submissions, int WaitedLabels, int IndirectDraws, bool OpenWorld);

    // The counts of Demon's Souls' frame in game (7,100 draws, 1,000 dispatches, 54 passes, 69 compute encoders, 39
    // submissions), and of an open-world title's: fewer draws, half of them with counts the GPU wrote, and many more
    // dispatches of many programs, with labels the guest waits for before it goes on.
    public static readonly Shape[] Shapes =
    [
        new("ds", 7100, 1000, 69, ShadowPasses: 6, ShadowDraws: 2000, PrepassDraws: 1400, GBufferPasses: 12, GBufferDraws: 3400,
            PostPasses: 34, Submissions: 39, WaitedLabels: 0, IndirectDraws: 2, OpenWorld: false),
        new("open", 1900, 2800, 90, ShadowPasses: 8, ShadowDraws: 500, PrepassDraws: 300, GBufferPasses: 8, GBufferDraws: 850,
            PostPasses: 25, Submissions: 40, WaitedLabels: 3, IndirectDraws: 5, OpenWorld: true),
    ];

    private readonly SceneRig _rig;
    private readonly Shape _shape;
    private readonly uint _edge;
    private readonly ulong _labels;
    private ulong _nextLabel;
    private ScenePm4 _pm4 = new();
    private List<Submission> _submissions = [];

    // What every variant shares.
    private readonly ulong[] _textures, _arrays, _materials, _reads;
    private readonly uint[][] _samplers;
    private readonly (ulong Table, ulong Indices, ulong Arguments)[] _meshes;
    private readonly ulong[] _vertexPrograms, _computePrograms;
    private readonly ulong[][] _pixelPrograms;
    private readonly ulong[][] _colors;
    private readonly ulong[] _depths, _shadows, _post;
    private readonly ulong[] _stored;
    private readonly uint[][] _tiles;
    private readonly ulong _objectConstants, _fetch, _plain, _sampled;
    private readonly (int Kind, ulong[] Programs)[] _openPrograms = [];
    private readonly int[] _openOrder = [];
    private readonly ulong[] _openTextures = [], _openStored = [], _arenas = [];

    // The constants the guest writes anew every frame, by variant.
    private readonly ulong[][] _constants;
    private const int ConstantBuffers = 256;

    // The registers of consecutive geometry draws come in pairs, as a title's do for half of its draws: the second draw has
    // the first one's programs and writes its user data alone, so the resolver takes it as a delta. Seven of ten first draws
    // have a vertex buffer table that the guest writes anew every frame: at the address the variant had it last time, with
    // other words. Which of four equal constants buffers a table names is what changes, so the picture does not.
    private const int RewrittenOf = 20, Rewritten = 14;
    private readonly List<(ulong Table, uint[] Words)>[] _tables = [[], [], []];
    private readonly ulong[] _equalConstants;
    private static readonly uint[] ProgramRegisters =
        [Sh.PgmLoEs, Sh.PgmHiEs, Sh.PgmRsrc1Gs, Sh.PgmRsrc2Gs, Sh.PgmLoPs, Sh.PgmHiPs, Sh.PgmRsrc1Ps, Sh.PgmRsrc2Ps];

    public ulong Display { get; }

    public uint DisplaySide { get; }

    public Submission[][] Streams { get; }

    public SyntheticFrames(SceneRig rig, Shape shape, uint edge)
    {
        (_rig, _shape, _edge) = (rig, shape, edge);
        DisplaySide = Math.Max(edge, 128);
        Display = rig.Memory.Allocate((ulong)DisplaySide * DisplaySide * 4, 0x10000);
        _labels = rig.Memory.Allocate(0x10000, 0x10000);
        _nextLabel = _labels;
        _textures = [.. Enumerable.Range(0, 64).Select(index => Texels(8, 8, 1, (_, y, x) =>
            0x40000000u + ((uint)index * 0x00030507u) + (y * 0x0100u) + (x * 0x10u)))];
        _arrays = [.. Enumerable.Range(0, 4).Select(index => Texels(8, 8, 2, (layer, y, x) =>
            0x20101010u + ((uint)index * 0x00050301u) + (layer * 0x40u) + y + (x * 0x100u)))];
        _samplers = [Descriptors.Sampler(), Descriptors.Sampler(0, 0, 0, magFilter: 1, minFilter: 1), Descriptors.Sampler(1, 1, 1),
            Descriptors.Sampler(2, 2, 2, magFilter: 1, minFilter: 1), Descriptors.Sampler(0, 2, 2)];
        _materials = [.. Enumerable.Range(0, 384).Select(material =>
        {
            var table = new List<uint>();
            for (var texture = 0; texture < 12; texture++)
                table.AddRange(Descriptors.Texture(_textures[((material * 7) + (texture * 3)) % _textures.Length], Rgba8, 8, 8));
            for (var texture = 0; texture < 2; texture++)
                table.AddRange(Descriptors.Texture(_arrays[(material + texture) % _arrays.Length], Rgba8, 8, 8, type: 13, depthOrLastLayer: 1));
            for (var sampler = 0; sampler < 5; sampler++) table.AddRange(_samplers[(sampler + material) % _samplers.Length]);
            return rig.Memory.Upload<uint>([.. table], 256);
        })];
        _objectConstants = rig.Memory.Upload<float>(new float[16], 256);
        _equalConstants = [.. Enumerable.Range(0, 4).Select(_ => rig.Memory.Upload<float>(new float[8], 256))];
        _meshes = [.. Enumerable.Range(0, Columns * Rows).Select(Mesh)];
        _vertexPrograms = [.. Enumerable.Range(0, 24).Select(count => rig.Program(DsShapedPrograms.WithNops(DsShapedPrograms.TableVertex, CodePadding + count)))];
        _pixelPrograms = [.. new[] { 5, 6 }.Select(targets => Enumerable.Range(0, 24).Select(count =>
            rig.Program(DsShapedPrograms.WithNops(DsShapedPrograms.TablePixel(targets), CodePadding + count))).ToArray())];
        _computePrograms = [.. Enumerable.Range(0, 24).Select(count => rig.Program(DsShapedPrograms.WithNops(DsShapedPrograms.TableCompute, CodePadding + count)))];
        _fetch = rig.Program(ScenePrograms.FetchVertex);
        _plain = rig.Program(ScenePrograms.InterpolatedColor);
        _sampled = rig.Program(ScenePrograms.SampledTexture);
        _colors = [.. Enumerable.Range(0, 3).Select(_ => Enumerable.Range(0, 6).Select(_ => rig.ColorTarget(edge, edge, 16)).ToArray())];
        _depths = [.. Enumerable.Range(0, 3).Select(_ => FarDepth())];
        _shadows = [.. Enumerable.Range(0, 3).Select(_ => FarDepth())];
        _post = [.. Enumerable.Range(0, 4).Select(_ => rig.ColorTarget(edge, edge))];
        _stored = [.. Enumerable.Range(0, 128).Select(_ => rig.Memory.Allocate(SceneDraws.LinearPitchBytes(SmallEdge, 16) * SmallEdge, 0x10000))];
        _reads = [.. Enumerable.Range(0, 1024).Select(index =>
            rig.Memory.Upload<uint>([.. Enumerable.Range(0, 256).Select(word => (uint)((index * 131) + (word * 7)))], 256))];
        // Nine tiles that cover the target, each a textured quad.
        _tiles = [.. Enumerable.Range(0, 9).Select(tile =>
        {
            var (x, y) = (tile % 3, tile / 3);
            var (left, right, top, bottom) = (x / 3f, (x + 1) / 3f, y / 3f, (y + 1) / 3f);
            SceneVertex At(float u, float v) => SceneVertex.At((u * 2) - 1, 1 - (v * 2), 0.5f, u, v, 0, 1);
            return rig.UploadMesh([At(left, bottom), At(right, bottom), At(left, top), At(left, top), At(right, bottom), At(right, top)]);
        })];
        if (shape.OpenWorld)
        {
            var random = new Random(20261228);
            var shapes = OpenWorldPrograms.Shapes;
            _openPrograms = [.. shapes.Select((one, index) =>
                (index, Enumerable.Range(0, 24).Select(salt => rig.Program(OpenWorldPrograms.Program(one, salt + 1))).ToArray()))];
            _openOrder = [.. shapes.SelectMany((one, index) => Enumerable.Repeat(index, one.Weight)).OrderBy(_ => random.Next())];
            _openTextures = [.. Enumerable.Range(0, 384).Select(index => Texels(8, 8, 1, (_, y, x) => (uint)((index * 977) + (y * 8) + x) << 6))];
            _openStored = [.. Enumerable.Range(0, 256).Select(_ => rig.Memory.Allocate(SceneDraws.LinearPitchBytes(8, 16) * 8, 0x10000))];
            _arenas = [.. Enumerable.Range(0, 48).Select(_ => rig.Memory.Allocate(0x20_0000, 0x10000))];
        }

        _constants = [.. Enumerable.Range(0, Variants).Select(_ => Enumerable.Range(0, ConstantBuffers).Select(_ => rig.Memory.Allocate(256, 256)).ToArray())];
        Streams = [.. Enumerable.Range(0, Variants).Select(Build)];
    }

    /// <summary>What the guest writes before it submits a frame: its constants, and its number into the labels' packets.</summary>
    public void WriteFrame(int variant, uint number)
    {
        ReadOnlySpan<float> scale = [0.0625f, 0, 0, 0, 0, 0, 0, 0];
        foreach (var constants in _constants[variant]) _rig.Memory.Write(constants, scale);
        ReadOnlySpan<uint> value = [number];
        foreach (var submission in Streams[variant]) _rig.Memory.Write(submission.ValueAt, value);
        // The number of times this variant was written before, so that its tables differ from the last time.
        var constantsNow = Descriptors.Buffer(_equalConstants[number / Variants % (uint)_equalConstants.Length], 16, 2);
        foreach (var (table, words) in _tables[variant])
        {
            constantsNow.CopyTo(words, 16);
            _rig.Memory.Write<uint>(table, words);
        }
    }

    private ulong Texels(uint width, uint height, uint layers, Func<uint, uint, uint, uint> word)
    {
        var pitch = SceneDraws.LinearPitchBytes(width, 4) / 4;
        var words = new uint[pitch * height * layers];
        for (var layer = 0u; layer < layers; layer++)
        for (var y = 0u; y < height; y++)
        for (var x = 0u; x < width; x++)
            words[(((layer * height) + y) * pitch) + x] = word(layer, y, x);
        return _rig.Memory.Upload<uint>(words, 0x10000);
    }

    // Everything far, so that a draw passes the depth test: the same value in every texel, whatever the tiling.
    private ulong FarDepth()
    {
        var words = new float[((_edge + 127) / 128 * 128 * ((_edge + 127) / 128 * 128)) + 0x4000];
        Array.Fill(words, 1f);
        return _rig.Memory.Upload<float>(words, 0x10000);
    }

    // A quad over one cell of the screen, with four vertex buffers of 16-byte records and a constants buffer.
    private (ulong, ulong, ulong) Mesh(int mesh)
    {
        var (column, row) = (mesh % Columns, mesh / Columns);
        var (left, right) = (-1f + (2f * column / Columns), -1f + (2f * (column + 1) / Columns));
        var (top, bottom) = (1f - (2f * row / Rows), 1f - (2f * (row + 1) / Rows));
        var memory = _rig.Memory;
        var position = memory.Upload<float>([left, bottom, 0.5f, 1, right, bottom, 0.5f, 1, left, top, 0.5f, 1, left, top, 0.5f, 1, right, bottom, 0.5f, 1, right, top, 0.5f, 1]);
        var uv = memory.Upload<float>([0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1]);
        var normal = memory.Upload<float>(new float[24]);
        var color = memory.Upload<float>([.. Enumerable.Range(0, 24).Select(index => index % 4 == 3 ? 0f : mesh / 512f)]);
        var constants = memory.Upload<float>(new float[8], 256);
        var table = memory.Upload<uint>([.. Descriptors.Buffer(position, 16, 6), .. Descriptors.Buffer(uv, 16, 6), .. Descriptors.Buffer(normal, 16, 6),
            .. Descriptors.Buffer(color, 16, 6), .. Descriptors.Buffer(constants, 16, 2)], 256);
        return (table, memory.Upload<ushort>([0, 1, 2, 3, 4, 5, 0, 0], 256), memory.Upload<uint>([6, 1, 0, 0, 0, 0, 0, 0], 256));
    }

    private static SceneState Registers()
    {
        var state = new SceneState(1, 1);
        state.Context.Clear();
        state.Uconfig.Clear();
        state.Shader.Clear();
        return state;
    }

    private Submission[] Build(int variant)
    {
        _submissions = [];
        _pm4 = new ScenePm4();
        // In frame order: shadows, the depth prepass, the G-buffer, the post chain; compute between them.
        var passes = new List<Action>();
        var records = 0UL;
        if (_shape.OpenWorld)
        {
            // The counts of the indirect draws, which a dispatch of this frame writes: the first record is its own.
            var bytes = ((uint)_shape.Draws + 1) * 16;
            records = _rig.Memory.Allocate(bytes, 0x1000);
            _rig.ComputeSetup(_pm4, ComputeScenePrograms.WriteDispatchArgs, [.. Descriptors.Buffer(records, 4, bytes / 4, 20), 6, 1, 0], 64).DispatchDirect(1, 1, 1);
            _rig.Memory.Write<uint>(records, [.. Enumerable.Range(0, _shape.Draws + 1).SelectMany(_ => new uint[] { 6, 1, 0, 0 })]);
            _pm4.Event(ScenePm4.EventCsPartialFlush);
        }

        var draw = 0;
        void Geometry(int from, int to, Action targets, ulong[] pixels, bool material)
        {
            for (var at = from; at < to; at++) Draw(variant, draw++, at == from, at, targets, pixels, material, records);
        }

        void Split(int passCount, int draws, Action<int, int, int> pass)
        {
            for (var index = 0; index < passCount; index++)
            {
                var (from, to, own) = ((int)((long)draws * index / passCount), (int)((long)draws * (index + 1) / passCount), index);
                passes.Add(() => pass(own, from, to));
            }
        }

        Split(_shape.ShadowPasses, _shape.ShadowDraws, (pass, from, to) =>
            Geometry(from, to, () => DepthOnly(_shadows[pass % 3]), [_plain], material: false));
        Split(2, _shape.PrepassDraws, (pass, from, to) =>
            Geometry(from, to, () => DepthOnly(_depths[pass % 3]), [_plain], material: false));
        Split(_shape.GBufferPasses, _shape.GBufferDraws, (pass, from, to) =>
            Geometry(from, to, () => GBuffer(pass), _pixelPrograms[pass % 2], material: true));
        var rest = _shape.Draws - _shape.ShadowDraws - _shape.PrepassDraws - _shape.GBufferDraws;
        Split(_shape.PostPasses, rest, (pass, from, to) => Post(pass, from, to));

        var dispatched = 0;
        for (var index = 0; index < passes.Count; index++)
        {
            var (from, to) = (_shape.ComputeEncoders * index / passes.Count, _shape.ComputeEncoders * (index + 1) / passes.Count);
            for (var encoder = from; encoder < to; encoder++)
            {
                var until = (int)((long)_shape.Dispatches * (encoder + 1) / _shape.ComputeEncoders);
                for (; dispatched < until; dispatched++)
                {
                    if (_shape.OpenWorld) OpenDispatch(dispatched);
                    else Dispatch(dispatched);
                }

                _pm4.Event(ScenePm4.EventCsPartialFlush);
            }

            passes[index]();
            if (index == passes.Count - 1)
            {
                // The flip packet sceVideoOutSubmitFlip's command-buffer form leaves: buffer 0 of the recorded video-out.
                _pm4.Raw(PacketHeader.Make(6, PacketOpcode.Nop, PacketCustomCode.Flip), RecordedVideoOut.Handle, 0u, 1u, 1u, 0u);
                Cut(waited: false);
            }
            else if ((index + 1) * _shape.Submissions / passes.Count != index * _shape.Submissions / passes.Count)
            {
                var waits = _shape.WaitedLabels;
                Cut((index + 1) * (waits + 1) / passes.Count != index * (waits + 1) / passes.Count);
            }
        }

        return [.. _submissions];
    }

    // Ends the submission with an end-of-pipe label.
    private void Cut(bool waited)
    {
        var label = _nextLabel;
        _nextLabel += 64;
        var valueWord = _pm4.Count + 5;
        _pm4.Packet(0x49, 0x28u | (5u << 8), 1u << 29, Descriptors.Lo(label), Descriptors.Hi(label), 0, 0, 0);
        var words = _pm4.ToArray();
        var address = _rig.Memory.Upload<uint>(words, 256);
        _submissions.Add(new Submission(address, (uint)words.Length, address + ((ulong)valueWord * 4), label, waited));
        _pm4 = new ScenePm4();
    }

    private void DepthOnly(ulong depth)
    {
        var state = new SceneState(_edge, _edge).DepthTarget(depth, _edge, _edge, zFormat: 3).DepthControl(test: true, write: true, CompareFunc.LessEqual);
        state.Context[Cx.CbTargetMask] = 0;
        state.Emit(_pm4);
    }

    private void GBuffer(int pass)
    {
        var (attachments, set) = (pass % 2 == 0 ? 5 : 6, pass % 3);
        var state = new SceneState(_edge, _edge).DepthTarget(_depths[set], _edge, _edge, zFormat: 3).DepthControl(test: true, write: true, CompareFunc.LessEqual);
        for (var slot = 0u; slot < attachments; slot++) state.ColorTarget(slot, _colors[set][slot], _edge, _edge, format: 14, numberType: 7);
        var mask = (1u << (attachments * 4)) - 1;
        state.Context[Cx.CbTargetMask] = mask;
        state.Context[Cx.CbShaderMask] = mask;
        state.Context[Cx.SpiShaderColFormat] = 0x99999999u & mask;
        state.Emit(_pm4);
    }

    private void Draw(int variant, int draw, bool first, int at, Action targets, ulong[] pixels, bool material, ulong records)
    {
        if (first)
        {
            _pm4.Event(ScenePm4.EventCsPartialFlush);
            targets();
        }

        var (table, indices, arguments) = _meshes[at * 5 % _meshes.Length];
        var second = !first && at % 2 == 1;
        if (!second && at % RewrittenOf < Rewritten)
        {
            var words = new uint[20];
            if (!_rig.Memory.TryRead(table, MemoryMarshal.AsBytes(words.AsSpan()))) throw new InvalidOperationException("The table is not mapped.");
            table = _rig.Memory.Upload<uint>(words, 256);
            _tables[variant].Add((table, words));
        }

        var state = Registers();
        state.VertexShader(_vertexPrograms[at / 6 % _vertexPrograms.Length], [Descriptors.Lo(table), Descriptors.Hi(table), 0, 0, .. Descriptors.Buffer(_objectConstants, 16, 4)]);
        if (material)
        {
            var textures = _materials[at * 11 % _materials.Length];
            state.PixelShader(pixels[at / 4 % pixels.Length], [Descriptors.Lo(textures), Descriptors.Hi(textures), 0, 0,
                .. Descriptors.Buffer(_constants[variant][at % ConstantBuffers], 16, 2)]);
        }
        else
        {
            state.PixelShader(pixels[0], []);
        }

        if (second)
        {
            // The programs change with an even draw only (every sixth and fourth).
            foreach (var register in ProgramRegisters) state.Shader.Remove(register);
        }

        state.Emit(_pm4);
        _pm4.NumInstances(1);
        var kind = draw % 10;
        if (kind < _shape.IndirectDraws && records != 0)
        {
            _pm4.DrawIndirect(records + (((ulong)draw + 1) * 16));
        }
        else if (kind < _shape.IndirectDraws)
        {
            _pm4.Raw(ScenePm4.Header(4, ScenePm4.OpSetBase), 1u, (uint)arguments, (uint)(arguments >> 32));
            _pm4.IndexType(0).Packet(ScenePm4.OpIndexBase, (uint)indices, (uint)(indices >> 32)).Packet(ScenePm4.OpIndexBufferSize, 6u);
            _pm4.Packet(ScenePm4.OpDrawIndexIndirect, 0u, 0u, 0u, 0u);
        }
        else if (kind == 9)
        {
            _pm4.DrawAuto(6);
        }
        else
        {
            _pm4.IndexType(0);
            _pm4.DrawIndexed(indices, 6, 6);
        }
    }

    // The post chain: each pass samples what the one before it drew, the first the G-buffer; the last draws the display
    // buffer, its last tiles the images the dispatches stored.
    private void Post(int pass, int from, int to)
    {
        var last = pass == _shape.PostPasses - 1;
        var state = new SceneState(last ? DisplaySide : _edge, last ? DisplaySide : _edge);
        if (last) state.ColorTarget(0, Display, DisplaySide, DisplaySide, format: 10, tileMode: 27);
        else state.ColorTarget(0, _post[pass % _post.Length], _edge, _edge);
        _pm4.Event(ScenePm4.EventCsPartialFlush);
        state.Emit(_pm4);
        var source = pass == 0
            ? Descriptors.Texture(_colors[(_shape.GBufferPasses - 1) % 3][0], Rgba32F, _edge, _edge)
            : Descriptors.Texture(_post[(pass - 1) % _post.Length], Rgba8, _edge, _edge);
        for (var at = from; at < to; at++)
        {
            var tile = at - from;
            var stored = _shape.OpenWorld ? _openStored : _stored;
            // The last pass covers the screen, then every other tile again with a stored image.
            var texture = last && tile >= _tiles.Length
                ? Descriptors.Texture(stored[tile * 7 % stored.Length], Rgba32F, _shape.OpenWorld ? 8 : SmallEdge, _shape.OpenWorld ? 8 : SmallEdge)
                : source;
            var where = last && tile >= _tiles.Length ? tile * 2 % _tiles.Length : tile % _tiles.Length;
            var draw = Registers();
            draw.VertexShader(_fetch, _tiles[where]).PixelShader(_sampled, [.. texture, .. _samplers[0]]).Emit(_pm4);
            _pm4.NumInstances(1);
            _pm4.DrawAuto(6);
        }
    }

    // Sixteen dispatches of a generation store what the next generation samples; every fourth starts over from the
    // textures, so what is stored depends on this frame alone.
    private void Dispatch(int dispatch)
    {
        var generation = dispatch / 16 % 4;
        var table = new List<uint>();
        table.AddRange(generation == 0
            ? Descriptors.Texture(_textures[dispatch % _textures.Length], Rgba8, 8, 8)
            : Descriptors.Texture(_stored[(dispatch - 16) % 64 * 2], Rgba32F, SmallEdge, SmallEdge));
        for (var texture = 1; texture < 5; texture++)
            table.AddRange(Descriptors.Texture(_textures[((dispatch * 3) + texture) % _textures.Length], Rgba8, 8, 8));
        table.AddRange(Descriptors.Texture(_stored[dispatch % 64 * 2], Rgba32F, SmallEdge, SmallEdge));
        table.AddRange(Descriptors.Texture(_stored[(dispatch % 64 * 2) + 1], Rgba32F, SmallEdge, SmallEdge));
        table.AddRange(_samplers[dispatch % _samplers.Length]);
        table.AddRange(_samplers[(dispatch + 1) % _samplers.Length]);
        for (var buffer = 0; buffer < 3; buffer++) table.AddRange(Descriptors.Buffer(_reads[((dispatch * 13) + buffer) % _reads.Length], 4, 256, 20));
        table.AddRange(Descriptors.Buffer(_rig.Memory.Allocate(1024, 256), 4, 256, 20));
        var address = _rig.Memory.Upload<uint>([.. table], 256);
        var state = Registers();
        state.ComputeShader(_computePrograms[dispatch / 4 % _computePrograms.Length], 8, 8, 1, [Descriptors.Lo(address), Descriptors.Hi(address)], true, true, false, 1, 0);
        state.Emit(_pm4);
        _pm4.DispatchDirect(SmallEdge / 8, SmallEdge / 8, 1);
        if (dispatch % 16 == 15) _pm4.Event(ScenePm4.EventCsPartialFlush);
    }

    private ulong _oneGroup;

    private void OpenDispatch(int dispatch)
    {
        if (_oneGroup == 0) _oneGroup = _rig.Memory.Upload<uint>([1, 1, 1, 0], 256);
        var run = dispatch / 4;
        var (kind, programs) = _openPrograms[_openOrder[run % _openOrder.Length]];
        var shape = OpenWorldPrograms.Shapes[kind];
        var table = new List<uint>();
        for (var buffer = 0; buffer < shape.Reads; buffer++)
        {
            // Half of what a dispatch reads is shared by its run, half its own.
            var of = buffer % 2 == 0 ? (run * 31) + buffer : (dispatch * 13) + (buffer * 7);
            table.AddRange(Descriptors.Buffer(_reads[of % _reads.Length], 4, 64, 20));
        }

        for (var buffer = 0; buffer < shape.Writes; buffer++)
            table.AddRange(buffer == 0 && dispatch % 4 == 1
                ? Descriptors.Buffer(_arenas[dispatch / 4 % _arenas.Length], 4, 0x20_0000 / 4, 20)
                : Descriptors.Buffer(_rig.Memory.Allocate(256, 256), 4, 64, 20));
        while (table.Count % 8 != 0) table.Add(0);
        for (var texture = 0; texture < shape.Textures; texture++)
            table.AddRange(Descriptors.Texture(_openTextures[((dispatch * 5) + (texture * 3)) % _openTextures.Length], Rgba8, 8, 8));
        table.AddRange(new uint[shape.Empty * 8]);
        for (var image = 0; image < shape.Storage; image++)
            table.AddRange(Descriptors.Texture(_openStored[(dispatch + image) % _openStored.Length], Rgba32F, 8, 8));
        table.AddRange(Descriptors.Sampler());
        var address = _rig.Memory.Upload<uint>([.. table], 256);
        var pointer = _reads[dispatch * 3 % _reads.Length];
        var state = Registers();
        state.ComputeShader(programs[run % programs.Length], 64, 1, 1,
            [Descriptors.Lo(address), Descriptors.Hi(address), Descriptors.Lo(pointer), Descriptors.Hi(pointer)], true, false, false, 0, 0);
        state.Emit(_pm4);
        if (shape.Indirect) _pm4.DispatchIndirect(_oneGroup);
        else _pm4.DispatchDirect(1, 1, 1);
        if (dispatch % 24 == 11) OpenWorldPrograms.WriteData(_pm4, _labels + 0x8000 + ((ulong)(dispatch / 24 % 512) * 32), (uint)dispatch);
    }
}
