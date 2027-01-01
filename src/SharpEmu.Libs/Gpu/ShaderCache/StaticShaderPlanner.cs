// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;
using System.IO.Hashing;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.Libs.Gpu.ShaderCache;

public enum StaticShaderKind : byte
{
    Compute,
    Graphics,
}

/// <summary>
/// One unit of the static precompile: a compute program, or a pixel program (with the
/// geometry program it was paired with, or none) under one draw state of its signature.
/// <see cref="Id"/> is stable across starts, so a finished unit is not done again.
/// <see cref="CodeHash"/> and <see cref="CodeSize"/> are the (pixel or compute) program's, as its draw or dispatch looks it up.
/// <see cref="State"/> is the place of the draw state among those of the program's signature, <see cref="Rank"/> how many of them
/// more programs were drawn with (<see cref="StaticShaderPlanner.RankOf"/>). <see cref="Drawn"/>: a recorded draw used the pixel
/// program, under one of these states or another.
/// </summary>
public readonly record struct StaticShaderJob(
    ulong Id, StaticShaderKind Kind, ulong Program, ulong Partner, int State, int Uses, bool Created, ulong CodeHash = 0, uint CodeSize = 0,
    bool Drawn = false, int Rank = 0);

/// <summary>What a unit translates: a compute record and its code, or a pixel record and, when
/// its vertex half derived, a vertex record.</summary>
public sealed record StaticShaderBuild(
    ComputePrewarmRecord? Compute,
    ShaderCodeCapture? ComputeCode,
    ShaderCorpusRecord? Pixel,
    ShaderCorpusRecord? Vertex);

/// <summary>
/// Plans the static precompile of a title's programs the game has not drawn or dispatched
/// yet, from its shader inventory (ShaderInventory, GameShaderScanner) and the draw states
/// recorded programs were used with (the graphics prewarm list's records and the title's
/// seed). A pixel program takes the states of the recorded programs of its pixel signature
/// (StaticStageInputs.PixelSignature), the most used first and at most
/// <see cref="StatesPerSignature"/>, crossed with every geometry program it was paired with
/// (at most <see cref="VerticesPerPixel"/>); its vertex half takes the most used vertex
/// state. On Demon's Souls a state taken from another program of the same signature
/// reproduced the draw's MSL for 325 of 326 pixel records that derive at all. What the session draws
/// for the first time adds its states as it goes (<see cref="LearnDrawn"/>): a title's first session
/// has none before that. Backend-neutral: the backend translates the builds and stores what it compiles.
/// </summary>
public sealed class StaticShaderPlanner : IDisposable
{
    public const int StatesPerSignature = 8;
    public const int VerticesPerPixel = 4;
    private const int VertexStates = 1;

    // Draws of this session kept for programs the inventory does not have yet; a handful is made without it.
    private const int MaxWaitingDraws = 256;

    private readonly ShaderInventoryFile _inventory;
    // A palette only grows, at its end, and is replaced as a whole: a unit names its state by the place it has there.
    private readonly ConcurrentDictionary<ulong, (ShaderCorpusRecord State, int Uses, ulong Key)[]> _palettes = new();
    private volatile (ShaderCorpusRecord State, int Uses, ulong Key)[] _vertexStates = [];
    private readonly HashSet<(ulong Vertex, ulong Pixel)> _seedPairs = [];
    private readonly Dictionary<ulong, List<ulong>> _seedVerticesOf = new();
    private readonly ConcurrentDictionary<ulong, ulong> _signatures = new();
    // The pixel programs recorded draws used, by code.
    private readonly ConcurrentDictionary<(ulong Hash, uint CodeSize), byte> _drawn = new();
    // Those the game has created, and how many of them are among the drawn.
    private readonly HashSet<(ulong Hash, uint CodeSize)> _created = [];
    private int _createdDrawn;
    private readonly Dictionary<(ulong Hash, uint CodeSize), ulong> _pixelByCode = new();
    // What this session created and drew, for LearnDrawn: the pixel programs of each signature, and the draws whose program
    // the inventory does not have yet, for it is recorded behind the game.
    private readonly HashSet<ulong> _sessionPrograms = [];
    private readonly Dictionary<ulong, List<InventoryProgram>> _sessionBySignature = new();
    private readonly Dictionary<(ulong Hash, uint CodeSize), List<ShaderCorpusRecord>> _waiting = new();
    private int _waitingDraws;
    private readonly object _learnGate = new();
    private StableImageDescriptorLimits? _imageLimits;
    // What the live host answers a dispatch's plan and request. A recorded graphics program's answers are not it: a graphics
    // record does not keep whether the host has the bindless heap (GraphicsPrewarmList.Record), and a compute program with an
    // image table planned without it is another program.
    private readonly ShaderCorpusHostFlags _computeHost;
    // IRenderHost.TakesSampleLocationsPerDraw: which form a program that reads sample 0 has.
    private readonly bool _sampleLocationsPerDraw;
    private readonly object _seedGate = new();

    private StaticShaderPlanner(ShaderInventoryFile inventory, ShaderCorpusHostFlags host, bool sampleLocationsPerDraw)
    {
        _inventory = inventory;
        _computeHost = host;
        _sampleLocationsPerDraw = sampleLocationsPerDraw;
    }

    internal ShaderInventoryFile Inventory => _inventory;

    public int Programs => _inventory.ProgramCount;

    /// <summary>
    /// Of the pixel programs the game has created so far, the share a draw used; 1 while it has created none. It says what
    /// a guess at a created program is worth: some titles create what an area needs while they load it, others every
    /// program they have before the first frame.
    /// </summary>
    public double DrawnShare
    {
        get
        {
            lock (_learnGate)
            {
                return _created.Count == 0 ? 1 : _createdDrawn / (double)_created.Count;
            }
        }
    }

    /// <summary>Whether a draw, of this session or a recorded one, used the pixel program.</summary>
    public bool IsDrawn(ulong codeHash, uint codeSize) => _drawn.ContainsKey((codeHash, codeSize));

    public int Pairs => _inventory.PairCount + _seedPairs.Count;

    public int Signatures => _palettes.Count;

    public int States => _palettes.Values.Sum(static palette => palette.Length) + _vertexStates.Length;

    public int FirstVariantVotes { get; private set; }

    public int SecondVariantVotes { get; private set; }

    /// <summary>Which of the two interpolant mappings the title's draws matched; the second when
    /// nothing voted (it is the one Demon's Souls uses).</summary>
    public bool SecondInterpolantVariant => SecondVariantVotes >= FirstVariantVotes;

    /// <summary>The created programs captured so far and those dropped while nothing recorded them.</summary>
    public static (long Captured, long Dropped) CaptureCounters => (ShaderInventory.Captured, ShaderInventory.Dropped);

    /// <summary>Stops capturing created programs (the precompile is off).</summary>
    public static void DisableCapture() => ShaderInventory.Disable();

    /// <summary>The title's seed: user/shader_seeds/&lt;TITLE&gt;.seed, as upstream keeps it.</summary>
    public static string SeedPath(string userDirectory, string titleId) => ShaderSeedFile.PathFor(userDirectory, titleId);

    /// <summary>The inventory file's path, for the log.</summary>
    public string InventoryPath => _inventory.Path;

    /// <summary>
    /// Opens the inventory in <paramref name="directory"/> (pipeline_cache/&lt;TITLE&gt;) and
    /// learns the palettes from <paramref name="recorded"/> and the seed at
    /// <paramref name="seedPath"/>. Null when the inventory cannot be opened.
    /// </summary>
    /// With <paramref name="imageLimits"/>, every state predicts under that stable image budget (the current host's)
    /// instead of the one its recording session answered.
    /// <paramref name="computeHost"/> is what the live host answers a compute program's plan; without it the first recorded
    /// state's host stands in.
    public static StaticShaderPlanner? Open(string directory, IEnumerable<ShaderCorpusRecord> recorded, string? seedPath,
        StableImageDescriptorLimits? imageLimits = null, ShaderCorpusHostFlags? computeHost = null, bool sampleLocationsPerDraw = false)
    {
        if (ShaderInventoryFile.Open(directory) is not { } inventory)
        {
            return null;
        }

        var records = recorded.Where(static record => record.Options is not null).Select(record => Under(record, imageLimits)).ToList();
        var host = computeHost ?? records.FirstOrDefault()?.Host ??
            (imageLimits is { } budget ? new ShaderCorpusHostFlags { ComputeImageLimits = budget, GraphicsImageLimits = budget }
                : new ShaderCorpusHostFlags());
        var planner = new StaticShaderPlanner(inventory, host, sampleLocationsPerDraw) { _imageLimits = imageLimits };
        var seed = seedPath is null ? null : ShaderSeedFile.Load(seedPath);
        planner.Learn(records, seed);
        return planner;
    }

    /// <summary>
    /// Records the programs the game creates into the inventory from now on, and hands the
    /// units of each one (once it is in the inventory) to <paramref name="created"/>.
    /// </summary>
    public void AttachCapture(Action<StaticShaderJob> created) =>
        ShaderInventory.Attach(_inventory, (program, _) =>
        {
            foreach (var job in NoteCreated(program))
            {
                created(job);
            }
        });

    /// <summary>The game created <paramref name="program"/>: its units under the states known so far.</summary>
    internal List<StaticShaderJob> NoteCreated(InventoryProgram program)
    {
        if (program.Type != AgcShaderType.Pixel)
        {
            return JobsOf(program, created: true).ToList();
        }

        var code = (program.Hash, program.CodeSize);
        lock (_learnGate)
        {
            _pixelByCode.TryAdd(code, program.Identity);
            NoteCreatedCode(code);
            if (_sessionPrograms.Add(program.Identity) && _inventory.TryReadHeader(program.Identity, out var header))
            {
                var signature = Signature(program.Identity, header);
                if (!_sessionBySignature.TryGetValue(signature, out var programs))
                {
                    _sessionBySignature[signature] = programs = [];
                }

                programs.Add(program);
            }

            var jobs = new List<StaticShaderJob>();
            if (_waiting.Remove(code, out var draws))
            {
                _waitingDraws -= draws.Count;
                foreach (var draw in draws)
                {
                    jobs.AddRange(LearnDrawn(draw));
                }
            }

            jobs.AddRange(JobsOf(program, created: true));
            return jobs;
        }
    }

    /// <summary>As if the game had created every program of the inventory in this session: for a replay of one.</summary>
    public void NoteCreatedBefore()
    {
        foreach (var program in _inventory.Programs().Where(static program => program.Source == InventorySource.Created))
        {
            NoteCreated(program);
        }
    }

    /// <summary>
    /// Takes a draw's state in the session that drew it first: the units of the programs this session created with its
    /// signature, when the state is new to it or more likely than it was. The first states of a session are those of its
    /// title screen, and the game goes on with others. A draw whose program is not in the inventory yet waits for it.
    /// </summary>
    public List<StaticShaderJob> LearnDrawn(ShaderCorpusRecord drawn)
    {
        var record = Under(drawn, _imageLimits);
        lock (_learnGate)
        {
            if (record.Stage == ShaderStage.Vertex && record.Options?.VertexInfo is not null)
            {
                if (_vertexStates.Length < VertexStates)
                {
                    _vertexStates = [(record, 1, VertexStateKey(record))];
                }

                return [];
            }

            if (record.Stage != ShaderStage.Pixel || record.Options?.PixelInfo is not { } info)
            {
                return [];
            }

            var code = (record.Hash, record.Code.CodeSize);
            if (!_pixelByCode.TryGetValue(code, out var identity) || !_inventory.TryReadHeader(identity, out var header))
            {
                if (_waitingDraws < MaxWaitingDraws)
                {
                    _waitingDraws++;
                    if (!_waiting.TryGetValue(code, out var draws))
                    {
                        _waiting[code] = draws = [];
                    }

                    draws.Add(record);
                }

                return [];
            }

            NoteDrawn(code);
            Vote(identity, header, info);
            var signature = Signature(identity, header);
            var key = PixelStateKey(record);
            var palette = _palettes.GetValueOrDefault(signature, []);
            var state = Array.FindIndex(palette, state => state.Key == key);
            if (state < 0)
            {
                if (palette.Length >= StatesPerSignature)
                {
                    return [];
                }

                state = palette.Length;
                _palettes[signature] = [.. palette, (record, 1, key)];
            }
            else
            {
                var counted = palette.ToArray();
                counted[state].Uses++;
                _palettes[signature] = counted;
                // Whether that moves its units up is looked at whenever its uses have doubled, which is seldom.
                if (counted.Length == 1 || !BitOperations.IsPow2(counted[state].Uses))
                {
                    return [];
                }
            }

            return _sessionBySignature.TryGetValue(signature, out var programs)
                ? programs.SelectMany(program => JobsOf(program, created: true).Where(job => job.State == state)).ToList()
                : [];
        }
    }

    /// <summary>How many draw states of the unit's signature more programs were drawn with than with the unit's, as of now.</summary>
    public int RankOf(in StaticShaderJob job) =>
        job.Kind == StaticShaderKind.Graphics && _signatures.TryGetValue(job.Program, out var signature) &&
        _palettes.TryGetValue(signature, out var palette) && job.State < palette.Length
            ? Rank(palette, job.State)
            : job.Rank;

    private static int Rank((ShaderCorpusRecord State, int Uses, ulong Key)[] palette, int state)
    {
        var rank = 0;
        for (var other = 0; other < palette.Length; other++)
        {
            rank += palette[other].Uses > palette[state].Uses || (palette[other].Uses == palette[state].Uses && other < state) ? 1 : 0;
        }

        return rank;
    }

    /// <summary>
    /// Scans app0 for AGC programs into the inventory: the files that name shaders and the
    /// executables, or with <paramref name="everything"/> every file but media. Files
    /// scanned before under the same size, time and scanner version are skipped.
    /// </summary>
    public ShaderScanResult Scan(string root, bool everything, int threads, Action<long, long>? progress, CancellationToken cancellation) =>
        GameShaderScanner.Scan(root, _inventory, threads, progress, cancellation, everything ? null : GameShaderScanner.IsLikelyShaderFile);

    /// <summary>Every unit of the inventory but those in <paramref name="done"/>: programs the game
    /// created first, then by how often their state was used.</summary>
    public List<StaticShaderJob> Plan(Func<ulong, bool> done)
    {
        var jobs = new List<(StaticShaderJob Job, int Order)>();
        var order = 0;
        foreach (var program in _inventory.Programs())
        {
            foreach (var job in JobsOf(program, program.Source == InventorySource.Created))
            {
                if (!done(job.Id))
                {
                    jobs.Add((job, order++));
                }
            }
        }

        jobs.Sort(static (left, right) =>
            left.Job.Created != right.Job.Created ? (left.Job.Created ? -1 : 1)
            : left.Job.Uses != right.Job.Uses ? right.Job.Uses.CompareTo(left.Job.Uses)
            : left.Order.CompareTo(right.Order));
        return jobs.Select(static entry => entry.Job).ToList();
    }

    /// <summary>The unit of every compute program in the inventory.</summary>
    public List<StaticShaderJob> Computes() =>
        _inventory.Programs().Where(static program => program.Type == AgcShaderType.Compute)
            .Select(program => JobsOf(program, program.Source == InventorySource.Created).First()).ToList();

    /// <summary>The records a unit translates; false with the reason when its programs do not derive.</summary>
    public bool TryBuild(in StaticShaderJob job, out StaticShaderBuild build, out string reason)
    {
        build = null!;
        if (!_inventory.TryRead(job.Program, out var header, out var code))
        {
            reason = "not in the inventory";
            return false;
        }

        if (job.Kind == StaticShaderKind.Compute)
        {
            if (!StaticStageInputs.TryCompute(header, code, computeWave64Supported: false, _computeHost, out var compute, out reason))
            {
                return false;
            }

            build = new StaticShaderBuild(compute, StaticStageInputs.WithHeader(code, header), null, null);
            return true;
        }

        if (!_palettes.TryGetValue(Signature(job.Program, header), out var palette) || job.State >= palette.Length)
        {
            reason = "no draw state";
            return false;
        }

        AgcShaderHeader? vertexHeader = null;
        ShaderCodeCapture? vertexCode = null;
        if (job.Partner != 0)
        {
            if (!_inventory.TryRead(job.Partner, out var partnerHeader, out var partnerCode))
            {
                reason = "the geometry program is not in the inventory";
                return false;
            }

            vertexHeader = partnerHeader;
            vertexCode = partnerCode;
        }

        var state = palette[job.State].State;
        if (!StaticStageInputs.TryPixel(header, code, vertexHeader, SecondInterpolantVariant, state,
                state.Options!.PerVertexInputsFromPrimitive, out var pixel, out reason, _sampleLocationsPerDraw))
        {
            return false;
        }

        ShaderCorpusRecord? vertex = null;
        if (vertexHeader is not null && _vertexStates is { Length: not 0 } vertexStates &&
            StaticStageInputs.TryVertex(vertexHeader, vertexCode!, header, pixel, vertexStates[0].State, out var derived, out _))
        {
            vertex = derived;
        }

        build = new StaticShaderBuild(null, null, pixel.Record, vertex);
        reason = string.Empty;
        return true;
    }

    /// <summary>The seed this title's inventory and states make, for learn mode.</summary>
    public bool TrySaveSeed(string path, string titleId, string gameVersion)
    {
        var seed = new ShaderSeedFile
        {
            TitleId = titleId,
            GameVersion = gameVersion,
            FirstVariantVotes = FirstVariantVotes,
            SecondVariantVotes = SecondVariantVotes,
        };
        foreach (var pair in _inventory.Pairs())
        {
            seed.Pairs.Add(pair);
        }

        lock (_seedGate)
        {
            seed.Pairs.UnionWith(_seedPairs);
        }

        foreach (var (signature, palette) in _palettes)
        {
            seed.States.AddRange(palette.Select(entry => new SeedState(signature, entry.Uses, StateOnly(entry.State))));
        }

        seed.States.AddRange(_vertexStates.Select(static entry => new SeedState(0, entry.Uses, StateOnly(entry.State))));
        return seed.TrySave(path);
    }

    public void Dispose()
    {
        ShaderInventory.Detach(_inventory);
        _inventory.Dispose();
    }

    private IEnumerable<StaticShaderJob> JobsOf(InventoryProgram program, bool created)
    {
        if (program.Type == AgcShaderType.Compute)
        {
            yield return new StaticShaderJob(JobId(StaticShaderKind.Compute, program.Identity, 0, 0), StaticShaderKind.Compute,
                program.Identity, 0, 0, 0, created, program.Hash, program.CodeSize);
            yield break;
        }

        if (program.Type != AgcShaderType.Pixel || !_inventory.TryReadHeader(program.Identity, out var header) ||
            !_palettes.TryGetValue(Signature(program.Identity, header), out var palette))
        {
            yield break;
        }

        var vertices = VerticesOf(program.Identity);
        if (vertices.Count == 0 && header.InputSemanticCount == 0)
        {
            vertices = [0];
        }

        for (var index = 0; index < palette.Length; index++)
        {
            foreach (var vertex in vertices.Take(VerticesPerPixel))
            {
                yield return new StaticShaderJob(JobId(StaticShaderKind.Graphics, program.Identity, vertex, palette[index].Key),
                    StaticShaderKind.Graphics, program.Identity, vertex, index, palette[index].Uses, created, program.Hash, program.CodeSize,
                    _drawn.ContainsKey((program.Hash, program.CodeSize)), Rank(palette, index));
            }
        }
    }

    private List<ulong> VerticesOf(ulong pixel)
    {
        var vertices = _inventory.VerticesOf(pixel).ToList();
        lock (_seedGate)
        {
            if (_seedVerticesOf.TryGetValue(pixel, out var seeded))
            {
                vertices.AddRange(seeded.Where(vertex => !vertices.Contains(vertex) && _inventory.Contains(vertex)));
            }
        }

        return vertices;
    }

    private ulong Signature(ulong identity, AgcShaderHeader header) =>
        _signatures.GetOrAdd(identity, static (_, header) => StaticStageInputs.PixelSignature(header), header);

    private static ShaderCorpusRecord Under(ShaderCorpusRecord record, StableImageDescriptorLimits? imageLimits) => imageLimits is { } limits
        ? record with { Host = record.Host with { ComputeImageLimits = limits, GraphicsImageLimits = limits } }
        : record;

    private void NoteCreatedCode((ulong Hash, uint CodeSize) code)
    {
        if (_created.Add(code) && _drawn.ContainsKey(code))
        {
            _createdDrawn++;
        }
    }

    private void NoteDrawn((ulong Hash, uint CodeSize) code)
    {
        if (_drawn.TryAdd(code, 0) && _created.Contains(code))
        {
            _createdDrawn++;
        }
    }

    // Before anything else sees the planner, so without its lock.
    private void Learn(List<ShaderCorpusRecord> records, ShaderSeedFile? seed)
    {
        foreach (var program in _inventory.Programs())
        {
            if (program.Type == AgcShaderType.Pixel)
            {
                _pixelByCode.TryAdd((program.Hash, program.CodeSize), program.Identity);
                if (program.Source == InventorySource.Created)
                {
                    NoteCreatedCode((program.Hash, program.CodeSize));
                }
            }
        }

        var pixelStates = new Dictionary<ulong, Dictionary<ulong, (ShaderCorpusRecord State, int Uses)>>();
        var vertexStates = new Dictionary<ulong, (ShaderCorpusRecord State, int Uses)>();
        void AddPixel(ulong signature, ShaderCorpusRecord state, int uses)
        {
            if (!pixelStates.TryGetValue(signature, out var group))
            {
                pixelStates[signature] = group = new Dictionary<ulong, (ShaderCorpusRecord, int)>();
            }

            var key = PixelStateKey(state);
            group[key] = group.TryGetValue(key, out var known) ? (known.State, known.Uses + uses) : (state, uses);
        }

        void AddVertex(ShaderCorpusRecord state, int uses)
        {
            var key = VertexStateKey(state);
            vertexStates[key] = vertexStates.TryGetValue(key, out var known) ? (known.State, known.Uses + uses) : (state, uses);
        }

        foreach (var record in records)
        {
            if (record.Stage == ShaderStage.Vertex && record.Options!.VertexInfo is not null)
            {
                AddVertex(record, 1);
                continue;
            }

            if (record.Stage != ShaderStage.Pixel || record.Options!.PixelInfo is not { } pixelInfo ||
                !_pixelByCode.TryGetValue((record.Hash, record.Code.CodeSize), out var identity) ||
                !_inventory.TryReadHeader(identity, out var header))
            {
                continue;
            }

            AddPixel(Signature(identity, header), record, 1);
            Vote(identity, header, pixelInfo);
            NoteDrawn((record.Hash, record.Code.CodeSize));
        }

        if (seed is not null)
        {
            FirstVariantVotes += seed.FirstVariantVotes;
            SecondVariantVotes += seed.SecondVariantVotes;
            foreach (var (signature, uses, state) in seed.States)
            {
                if (state.Options is null)
                {
                    continue;
                }

                if (state.Stage == ShaderStage.Pixel && state.Options.PixelInfo is not null)
                {
                    AddPixel(signature, state, uses);
                }
                else if (state.Stage == ShaderStage.Vertex && state.Options.VertexInfo is not null)
                {
                    AddVertex(state, uses);
                }
            }

            foreach (var pair in seed.Pairs)
            {
                _seedPairs.Add(pair);
                if (!_seedVerticesOf.TryGetValue(pair.Pixel, out var vertices))
                {
                    _seedVerticesOf[pair.Pixel] = vertices = [];
                }

                vertices.Add(pair.Vertex);
            }
        }

        foreach (var (signature, group) in pixelStates)
        {
            _palettes[signature] = group
                .OrderByDescending(static entry => entry.Value.Uses)
                .ThenBy(static entry => entry.Key)
                .Take(StatesPerSignature)
                .Select(static entry => (entry.Value.State, entry.Value.Uses, entry.Key))
                .ToArray();
        }

        _vertexStates = vertexStates
            .OrderByDescending(static entry => entry.Value.Uses)
            .ThenBy(static entry => entry.Key)
            .Take(VertexStates)
            .Select(static entry => (entry.Value.State, entry.Value.Uses, entry.Key))
            .ToArray();
    }

    // Which interpolant mapping the recorded draw's SPI_PS_INPUT_CNTL values are.
    private void Vote(ulong pixel, AgcShaderHeader header, Rendering.PixelInputInfo info)
    {
        if (header.InputSemanticCount == 0 || info.InputCount == 0)
        {
            return;
        }

        foreach (var vertex in _inventory.VerticesOf(pixel))
        {
            if (!_inventory.TryReadHeader(vertex, out var vertexHeader))
            {
                continue;
            }

            var count = (int)Math.Min(info.InputCount, (uint)info.InterpolatorSettings.Length);
            var recorded = info.InterpolatorSettings.AsSpan(0, count);
            var first = AgcExports.ComputeInterpolantMapping(header.InputSemantics, vertexHeader.OutputSemantics, false);
            var second = AgcExports.ComputeInterpolantMapping(header.InputSemantics, vertexHeader.OutputSemantics, true);
            var firstMatches = first.Length >= count && recorded.SequenceEqual(first.AsSpan(0, count));
            var secondMatches = second.Length >= count && recorded.SequenceEqual(second.AsSpan(0, count));
            if (firstMatches != secondMatches)
            {
                FirstVariantVotes += firstMatches ? 1 : 0;
                SecondVariantVotes += secondMatches ? 1 : 0;
                return;
            }
        }
    }

    // What a pixel program takes from a draw: its color targets' output modes and export
    // routing, the depth and stencil exports, the per-vertex input path, where it reads its sample inputs, the leading
    // vertex and the host.
    private static ulong PixelStateKey(ShaderCorpusRecord record)
    {
        var options = record.Options!;
        var info = options.PixelInfo!;
        var text = new StringBuilder()
            .AppendJoin(',', options.PixelOutputs.Select(static output => output.ToString())).Append('|')
            .Append(Convert.ToHexString(info.TargetOutputModes)).Append('|')
            .AppendJoin(',', info.TargetExportMappings.Select(static mapping => mapping.Packed)).Append('|')
            .Append(info.DepthExportEnable).Append(info.StencilExportEnable).Append(options.PerVertexInputsFromPrimitive)
            .Append(options.PixelPerPixelSampleInputs).Append(StaticStageInputs.ReadsSampleZero(options)).Append(options.PixelProvokingVertexLast)
            .Append('|').Append(HostKey(record.Host));
        return XxHash3.HashToUInt64(MemoryMarshal.AsBytes(text.ToString().AsSpan()));
    }

    // What a geometry program takes: the clip space and the primitive-shader mode.
    private static ulong VertexStateKey(ShaderCorpusRecord record)
    {
        var options = record.Options!;
        var primitive = options.PrimitiveShader;
        var text = new StringBuilder()
            .Append(options.VertexInfo!.ClipSpace).Append('|')
            .Append(primitive is not { } shader ? "-" : $"{shader.OutputPrimitiveType},{shader.IsWave64},{shader.Passthrough},{shader.AmplifiedVerticesOut}")
            .Append('|').Append(HostKey(record.Host));
        return XxHash3.HashToUInt64(MemoryMarshal.AsBytes(text.ToString().AsSpan()));
    }

    private static string HostKey(ShaderCorpusHostFlags host) => host.ToString();

    private static ulong JobId(StaticShaderKind kind, ulong program, ulong partner, ulong state)
    {
        Span<ulong> values = [(ulong)kind, program, partner, state];
        return XxHash3.HashToUInt64(MemoryMarshal.AsBytes(values));
    }

    // A state without the program it was recorded with: what a seed keeps.
    private static ShaderCorpusRecord StateOnly(ShaderCorpusRecord record) => record with
    {
        Specialization = null,
        Registered = record.Registered with { CodeAddress = 0, HeaderAddress = 0 },
    };
}
