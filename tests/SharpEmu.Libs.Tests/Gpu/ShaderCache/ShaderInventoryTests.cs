// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.ShaderCache;
using SharpEmu.Libs.Tests.Gpu.Pipelines;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.ShaderCache;

// The shader inventory, its scanner and the title seed: AGC headers parse and normalise as
// upstream's (PR #1074 tests), what is recorded reads back after a reopen, and a seed
// round-trips and reads upstream's layout.
public sealed class ShaderInventoryTests : IDisposable
{
    private const byte ComputeType = 0;
    private const byte PixelType = 1;
    private const byte GeometryType = 2;

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "SharpEmuTests", Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }

    private static byte[] ProgramCode => AgcHeaderBuilder.Code(PipelineTestGuest.FormatLoadProgram);

    private ShaderInventoryFile Open() => ShaderInventoryFile.Open(_directory) ?? throw new InvalidOperationException("The inventory did not open.");

    [Fact]
    public void AnAgcHeaderExposesItsRegistersSemanticsAndDispatchModifier()
    {
        var bytes = AgcHeaderBuilder.Build(
            ComputeType, 12,
            shaderRegisters: [(0x207, 64), (0x213, 0x90)],
            contextRegisters: [(0x1B3, 2)],
            inputSemantics: [0x11, 0x22],
            outputSemantics: [0x33],
            dispatchModifier: 0x8000);

        Assert.True(AgcShaderHeader.TryParse(bytes, 0, out var header));
        Assert.Equal(AgcShaderType.Compute, header.Type);
        Assert.Equal(12u, header.CodeSize);
        Assert.Equal([new AgcRegister(0x207, 64), new AgcRegister(0x213, 0x90)], header.ShaderRegisters);
        Assert.Equal([new AgcRegister(0x1B3, 2)], header.ContextRegisters);
        Assert.Equal(new uint[] { 0x11, 0x22 }, header.InputSemantics);
        Assert.Equal(new uint[] { 0x33 }, header.OutputSemantics);
        Assert.Equal(0x8000u, header.DispatchModifier);
    }

    [Fact]
    public void ARelocatedHeaderNormalizesToTheFileLayout()
    {
        const ulong headerAddress = 0x7_0000_1000;
        var bytes = AgcHeaderBuilder.Build(PixelType, 12, contextRegisters: [(0x1B3, 2)], inputSemantics: [0x11]);
        var relocated = AgcHeaderBuilder.WithAbsolutePointers(bytes, headerAddress);

        Assert.True(AgcShaderHeader.TryParse(relocated, headerAddress, out var header));
        Assert.True(AgcShaderHeader.TryParse(bytes, 0, out var original));
        Assert.Equal(original.Bytes, header.Bytes);
    }

    [Fact]
    public void AHeaderWithAForeignSignatureOrSizeIsRejected()
    {
        var bytes = AgcHeaderBuilder.Build(ComputeType, 12);
        bytes[0] = 0;
        Assert.False(AgcShaderHeader.TryParse(bytes, 0, out _));
        var wrongSize = AgcHeaderBuilder.Build(ComputeType, 12);
        Assert.False(AgcShaderHeader.TryParse(wrongSize.AsSpan(0, wrongSize.Length - 4), 0, out _));
    }

    [Fact]
    public void TheScannerFindsCodeBeforeEachHeaderPairsAdjacentStagesAndSkipsWhatItRead()
    {
        var game = Path.Combine(_directory, "game");
        Directory.CreateDirectory(game);
        var code = ProgramCode;
        var bundle = new MemoryStream();
        foreach (var (type, semantics) in new[] { (ComputeType, 0u), (GeometryType, 1u), (PixelType, 2u) })
        {
            bundle.Write(code);
            bundle.Write(AgcHeaderBuilder.Build(type, code.Length,
                inputSemantics: type == PixelType ? [semantics] : [], outputSemantics: type == GeometryType ? [semantics] : []));
        }

        File.WriteAllBytes(Path.Combine(game, "shaders.csdr"), bundle.ToArray());
        File.WriteAllBytes(Path.Combine(game, "movie.mp4"), bundle.ToArray());
        File.WriteAllBytes(Path.Combine(game, "level.dat"), bundle.ToArray());
        using (var file = Open())
        {
            // The default scan reads the files that name shaders only.
            var result = GameShaderScanner.Scan(game, file, 2, null, CancellationToken.None, GameShaderScanner.IsLikelyShaderFile);
            Assert.Equal(1, result.FilesScanned);
            Assert.Equal(3, result.Programs);
            Assert.Equal(3, file.ProgramCount);
            var (vertex, pixel) = Assert.Single(file.Pairs());
            Assert.Equal([vertex], file.VerticesOf(pixel));
            Assert.True(file.TryReadHeader(vertex, out var vertexHeader));
            Assert.Equal(AgcShaderType.Geometry, vertexHeader.Type);
            Assert.True(file.TryRead(pixel, out var pixelHeader, out var pixelCode));
            Assert.Equal(AgcShaderType.Pixel, pixelHeader.Type);
            Assert.Equal(code, pixelCode.Ranges[0].Bytes.AsSpan(0, code.Length).ToArray());
        }

        using var reopened = Open();
        var again = GameShaderScanner.Scan(game, reopened, 1, null, CancellationToken.None);
        Assert.Equal(1, again.FilesScanned);
        Assert.Equal(1, again.FilesSkipped);
        Assert.Equal(0, again.Programs);
        Assert.Equal(3, reopened.ProgramCount);
        Assert.Single(reopened.Pairs());
    }


    [Fact]
    public void AScannedProgramTheGameCreatesLaterIsMarkedCreatedAcrossAReopen()
    {
        var code = ProgramCode;
        Assert.True(AgcShaderHeader.TryParse(AgcHeaderBuilder.Build(ComputeType, code.Length), 0, out var header));
        Assert.True(ShaderInventory.TryHash(code, (uint)code.Length, ShaderInventoryFile.CodeAddress, out var hash));
        ulong identity;
        using (var file = Open())
        {
            identity = file.RecordProgram(header, hash, (uint)code.Length, code, InventorySource.Scanned);
            Assert.Equal(identity, file.RecordProgram(header, hash, (uint)code.Length, code, InventorySource.Created));
            Assert.True(file.TryGetProgram(identity, out var program));
            Assert.Equal(InventorySource.Created, program.Source);
        }

        using var reopened = Open();
        Assert.True(reopened.TryGetProgram(identity, out var again));
        Assert.Equal(InventorySource.Created, again.Source);
        Assert.Equal(1, reopened.ProgramCount);
    }

    // Three pixel programs of one signature: the game created two, a recorded draw used one of those. The share is of the
    // created ones, and the units of the drawn one say so, whatever state they are of.
    [Fact]
    public void ThePlannerTellsWhichCreatedProgramsWereDrawnAndHowMany()
    {
        ulong Add(ShaderInventoryFile file, uint word, InventorySource source, out ShaderCodeCapture code)
        {
            var bytes = AgcHeaderBuilder.Code([0x7E000200 | word, 0xBF810000]);
            Assert.True(AgcShaderHeader.TryParse(AgcHeaderBuilder.Build(PixelType, bytes.Length), 0, out var header));
            Assert.True(ShaderInventory.TryHash(bytes, (uint)bytes.Length, ShaderInventoryFile.CodeAddress, out var hash));
            var identity = file.RecordProgram(header, hash, (uint)bytes.Length, bytes, source);
            Assert.True(file.TryRead(identity, out _, out code));
            return identity;
        }

        ulong drawn, undrawn, scanned;
        ShaderCodeCapture code;
        using (var file = Open())
        {
            drawn = Add(file, 1, InventorySource.Created, out code);
            undrawn = Add(file, 2, InventorySource.Created, out _);
            scanned = Add(file, 3, InventorySource.Scanned, out _);
        }

        using (var nothingDrawn = StaticShaderPlanner.Open(_directory, [], null)!)
        {
            Assert.Equal(0, nothingDrawn.DrawnShare);
        }

        var record = new ShaderCorpusRecord
        {
            Stage = ShaderStage.Pixel,
            Hash = code.Hash,
            Registered = new RegisteredShader(0, 0, 0, 0, 0, 0, 0),
            UserData = [],
            Options = new StageCompileOptions { PixelInfo = new PixelInputInfo() },
            Code = code,
        };
        using var planner = StaticShaderPlanner.Open(_directory, [record, record], null)!;
        Assert.Equal(0.5, planner.DrawnShare);
        Assert.Equal(
            new[] { (drawn, true), (undrawn, false), (scanned, false) }.Order(),
            planner.Plan(static _ => false).Select(static job => (job.Program, job.Drawn)).Order());
    }

    private const uint PerspectiveSample = 1u;
    private const uint PerspectiveCenter = 2u;

    // How a pixel program reads its "@ sample" inputs is the draw's: a guess takes it from the draw whose state it takes, and
    // which of its own inputs that moves from its own registers.
    [Theory]
    // The drawn program reads sample 0 itself.
    [InlineData(PerspectiveSample, false, PixelSampleZero.BarycentricsFlag | PixelSampleZero.PerDrawFlag, true)]
    [InlineData(PerspectiveSample, true, PixelSampleZero.BarycentricsFlag | PixelSampleZero.PerDrawFlag, true)]
    // It reads no input there, into fewer color than depth samples.
    [InlineData(PerspectiveCenter, true, 0ul, true)]
    // It would show it, and does not: shaded per sample.
    [InlineData(PerspectiveSample, true, 0ul, false)]
    [InlineData(PerspectiveCenter, false, 0ul, false)]
    public void AGuessReadsItsSampleInputsWhereTheDrawItLearnedFromDoes(uint drawnInputs, bool mixed, ulong drawnState, bool atSampleZero)
    {
        var planner = Guess(PerspectiveSample, drawnInputs, mixed, drawnState, perDraw: true, out var options);
        using (planner)
        {
            Assert.Equal(atSampleZero ? PixelSampleZero.BarycentricsFlag | PixelSampleZero.PerDrawFlag : 0, options.PixelSampleZeroState);
            Assert.Equal((mixed, true), (options.PixelPerPixelSampleInputs, options.PixelProvokingVertexLast));
        }

        // A program without such an input has none that moves.
        Guess(PerspectiveCenter, drawnInputs, mixed, drawnState, perDraw: true, out options).Dispose();
        Assert.Equal(0ul, options.PixelSampleZeroState);
    }

    // On a host that writes the location into the program the guess takes the one of the draw it learned from.
    [Theory]
    [InlineData(PerspectiveSample, PixelSampleZero.BarycentricsFlag | 0x04040C0Cu, PixelSampleZero.BarycentricsFlag | 0x04040C0Cu)]
    [InlineData(PerspectiveCenter, 0ul, 0ul)]
    public void ABakedInSampleLocationIsTheOneOfTheDraw(uint drawnInputs, ulong drawnState, ulong expected)
    {
        Guess(PerspectiveSample, drawnInputs, mixed: true, drawnState, perDraw: false, out var options).Dispose();
        Assert.Equal(expected, options.PixelSampleZeroState);
    }

    // The planner of an inventory with a drawn and an undrawn pixel program of one signature, and what it guesses for the second.
    private StaticShaderPlanner Guess(uint inputs, uint drawnInputs, bool mixed, ulong drawnState, bool perDraw, out StageCompileOptions options)
    {
        ulong Add(ShaderInventoryFile file, uint word, uint reads, out ShaderCodeCapture code)
        {
            var bytes = AgcHeaderBuilder.Code([0x7E000200 | word, 0xBF810000]);
            // SPI_PS_INPUT_ENA and SPI_PS_INPUT_ADDR.
            Assert.True(AgcShaderHeader.TryParse(AgcHeaderBuilder.Build(PixelType, bytes.Length, contextRegisters: [(0x1B3, reads), (0x1B4, reads)]), 0, out var header));
            Assert.True(ShaderInventory.TryHash(bytes, (uint)bytes.Length, ShaderInventoryFile.CodeAddress, out var hash));
            var identity = file.RecordProgram(header, hash, (uint)bytes.Length, bytes, InventorySource.Created);
            Assert.True(file.TryRead(identity, out _, out code));
            return identity;
        }

        ulong undrawn;
        ShaderCodeCapture drawn;
        if (Directory.Exists(_directory)) Directory.Delete(_directory, recursive: true);
        using (var file = Open())
        {
            _ = Add(file, 1, drawnInputs, out drawn);
            undrawn = Add(file, 2, inputs, out _);
        }

        var record = new ShaderCorpusRecord
        {
            Stage = ShaderStage.Pixel,
            Hash = drawn.Hash,
            Registered = new RegisteredShader(0, 0, 0, 0, 0, 0, 0),
            UserData = [],
            Options = new StageCompileOptions
            {
                PixelInfo = new PixelInputInfo(),
                PixelInputEnable = drawnInputs,
                PixelInputAddress = drawnInputs,
                PixelPerPixelSampleInputs = mixed,
                PixelSampleZeroState = drawnState,
                PixelProvokingVertexLast = true,
            },
            Code = drawn,
        };
        var planner = StaticShaderPlanner.Open(_directory, [record], null, sampleLocationsPerDraw: perDraw)!;
        var job = Assert.Single(planner.Plan(static _ => false), job => job.Program == undrawn);
        Assert.True(planner.TryBuild(job, out var build, out var reason), reason);
        options = build.Pixel!.Options!;
        return planner;
    }

    // A title's first session has no draw states when the game creates its programs. The first draw of a signature brings one
    // for all of them, and each later one that differs another, as units the next session would plan as well.
    [Fact]
    public void AFirstSessionLearnsItsDrawStatesAsItDraws()
    {
        var programs = AddPixelPrograms(3);
        using (var planner = StaticShaderPlanner.Open(_directory, [], null)!)
        {
            foreach (var program in programs)
            {
                Assert.Empty(planner.NoteCreated(program.Program));
            }

            Assert.Equal(0, planner.DrawnShare);
            var first = planner.LearnDrawn(DrawOf(programs[0].Code, lastVertexLeads: false));
            Assert.Equal(programs.Select(static program => (program.Program.Identity, 0)).Order(), first.Select(static job => (job.Program, job.State)).Order());
            Assert.Equal(programs[0].Program.Identity, Assert.Single(first, static job => job.Drawn).Program);
            Assert.All(first, job => Assert.True(planner.TryBuild(job, out _, out var reason), reason));
            Assert.Equal(1 / 3.0, planner.DrawnShare);

            // The same state from another program is no news, but that program was drawn.
            Assert.Empty(planner.LearnDrawn(DrawOf(programs[1].Code, lastVertexLeads: false)));
            Assert.Equal((2 / 3.0, true, false), (planner.DrawnShare,
                planner.IsDrawn(programs[1].Code.Hash, programs[1].Code.CodeSize), planner.IsDrawn(programs[2].Code.Hash, programs[2].Code.CodeSize)));

            var second = planner.LearnDrawn(DrawOf(programs[1].Code, lastVertexLeads: true));
            Assert.Equal([1, 1, 1], second.Select(static job => job.State));
            Assert.True(planner.TryBuild(second[0], out var build, out _));
            Assert.True(build.Pixel!.Options!.PixelProvokingVertexLast);

            // A program created from now on has both at once.
            var late = AddPixelPrograms(4, planner)[3];
            Assert.Equal([0, 1], planner.NoteCreated(late.Program).Select(static job => job.State));

            using var next = StaticShaderPlanner.Open(CopyOfInventory(),
                [DrawOf(programs[0].Code, false), DrawOf(programs[1].Code, false), DrawOf(programs[1].Code, true)], null)!;
            Assert.Equal(first.Concat(second).Select(static job => job.Id).Order(),
                next.Plan(static _ => false).Where(job => job.Program != late.Program.Identity).Select(static job => job.Id).Order());
        }
    }

    // The first draw state of a session is its title screen's. The one the game goes on with has to come before it.
    [Fact]
    public void TheStateMoreProgramsAreDrawnWithBecomesTheLikelierOne()
    {
        var programs = AddPixelPrograms(6);
        using var planner = StaticShaderPlanner.Open(_directory, [], null)!;
        programs.ForEach(program => planner.NoteCreated(program.Program));
        var title = planner.LearnDrawn(DrawOf(programs[0].Code, lastVertexLeads: false));
        Assert.All(title, job => Assert.Equal((0, 0), (job.State, job.Rank)));
        Assert.All(planner.LearnDrawn(DrawOf(programs[1].Code, lastVertexLeads: true)), static job => Assert.Equal((1, 1), (job.State, job.Rank)));

        var likelier = planner.LearnDrawn(DrawOf(programs[2].Code, lastVertexLeads: true));
        Assert.Equal(6, likelier.Count);
        Assert.All(likelier, static job => Assert.Equal((1, 0), (job.State, job.Rank)));
        Assert.All(title, job => Assert.Equal(1, planner.RankOf(job)));
        Assert.All(likelier, job => Assert.Equal(0, planner.RankOf(job)));

        // The third is no news; the fourth asks again for what has not been queued yet.
        Assert.Empty(planner.LearnDrawn(DrawOf(programs[3].Code, lastVertexLeads: true)));
        Assert.Equal(6, planner.LearnDrawn(DrawOf(programs[4].Code, lastVertexLeads: true)).Count);
    }

    // The inventory records a created program behind the game, which can draw it first.
    [Fact]
    public void ADrawWaitsForItsProgramToReachTheInventory()
    {
        var programs = AddPixelPrograms(2);
        using var planner = StaticShaderPlanner.Open(CopyOfInventory(empty: true), [], null)!;
        Assert.Empty(planner.LearnDrawn(DrawOf(programs[0].Code, lastVertexLeads: false)));
        Assert.Equal(1, planner.DrawnShare);

        programs = AddPixelPrograms(2, planner);
        Assert.Empty(planner.NoteCreated(programs[1].Program));
        Assert.Equal(programs.Select(static program => program.Program.Identity).Order(),
            planner.NoteCreated(programs[0].Program).Select(static job => job.Program).Distinct().Order());
        Assert.Equal(0.5, planner.DrawnShare);
    }

    private string CopyOfInventory(bool empty = false)
    {
        var directory = Path.Combine(_directory, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        if (!empty)
        {
            using var source = new FileStream(Path.Combine(_directory, ShaderInventoryFile.FileName), FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            using var target = File.Create(Path.Combine(directory, ShaderInventoryFile.FileName));
            source.CopyTo(target);
        }

        return directory;
    }

    // Pixel programs of one signature, in the inventory of the open planner or in the test's.
    private List<(InventoryProgram Program, ShaderCodeCapture Code)> AddPixelPrograms(int count, StaticShaderPlanner? planner = null)
    {
        var file = planner?.Inventory ?? Open();
        try
        {
            return Enumerable.Range(1, count).Select(word =>
            {
                var bytes = AgcHeaderBuilder.Code([0x7E000200 | (uint)word, 0xBF810000]);
                Assert.True(AgcShaderHeader.TryParse(AgcHeaderBuilder.Build(PixelType, bytes.Length), 0, out var header));
                Assert.True(ShaderInventory.TryHash(bytes, (uint)bytes.Length, ShaderInventoryFile.CodeAddress, out var hash));
                var identity = file.RecordProgram(header, hash, (uint)bytes.Length, bytes, InventorySource.Created);
                Assert.True(file.TryGetProgram(identity, out var program));
                Assert.True(file.TryRead(identity, out _, out var code));
                return (program, code);
            }).ToList();
        }
        finally
        {
            if (planner is null) file.Dispose();
        }
    }

    private static ShaderCorpusRecord DrawOf(ShaderCodeCapture code, bool lastVertexLeads) => new()
    {
        Stage = ShaderStage.Pixel,
        Hash = code.Hash,
        Registered = new RegisteredShader(0, 0, 0, 0, 0, 0, 0),
        UserData = [],
        Options = new StageCompileOptions { PixelInfo = new PixelInputInfo(), PixelProvokingVertexLast = lastVertexLeads },
        Code = code,
    };

    [Fact]
    public void APlannerOfATitleThatCreatedNothingYetHoldsNothingAgainstIt()
    {
        using var planner = StaticShaderPlanner.Open(_directory, [], null)!;
        Assert.Equal(1, planner.DrawnShare);
    }

    [Fact]
    public void ATornTailIsCutAndTheFileKeepsAppending()
    {
        var code = ProgramCode;
        Assert.True(AgcShaderHeader.TryParse(AgcHeaderBuilder.Build(ComputeType, code.Length), 0, out var header));
        Assert.True(ShaderInventory.TryHash(code, (uint)code.Length, ShaderInventoryFile.CodeAddress, out var hash));
        string path;
        using (var file = Open())
        {
            file.RecordProgram(header, hash, (uint)code.Length, code, InventorySource.Scanned);
            file.RecordPair(1, 2);
            path = file.Path;
        }

        var bytes = File.ReadAllBytes(path);
        File.WriteAllBytes(path, bytes.AsSpan(0, bytes.Length - 3).ToArray());
        using (var file = Open())
        {
            Assert.Equal(1, file.ProgramCount);
            Assert.Empty(file.Pairs());
            file.RecordPair(3, 4);
        }

        using var reopened = Open();
        Assert.Equal([(3UL, 4UL)], reopened.Pairs());
    }

    [Fact]
    public void ASeedRoundTripsItsPairsVotesAndStates()
    {
        var seed = new ShaderSeedFile { TitleId = "PPSA01342", GameVersion = "01.000", FirstVariantVotes = 1, SecondVariantVotes = 7 };
        seed.Pairs.Add((10, 20));
        seed.Pairs.Add((11, 21));
        var state = new ShaderCorpusRecord
        {
            Stage = ShaderStage.Pixel,
            Hash = 0x1234,
            Registered = new RegisteredShader(0, 0, 0, 0, 0, 0, 0),
            UserData = [5, 6],
            Options = new StageCompileOptions(),
        };
        seed.States.Add(new SeedState(0xABCD, 3, state));
        var path = ShaderSeedFile.PathFor(_directory, "PPSA01342");
        Assert.True(seed.TrySave(path));

        var loaded = ShaderSeedFile.Load(path);
        Assert.NotNull(loaded);
        Assert.Equal("PPSA01342", loaded.TitleId);
        Assert.Equal("01.000", loaded.GameVersion);
        Assert.Equal((1, 7), (loaded.FirstVariantVotes, loaded.SecondVariantVotes));
        Assert.Equal(seed.Pairs.Order(), loaded.Pairs.Order());
        var (signature, uses, record) = Assert.Single(loaded.States);
        Assert.Equal((0xABCDUL, 3), (signature, uses));
        Assert.Equal(ShaderStage.Pixel, record.Stage);
        Assert.Equal(0x1234UL, record.Hash);
        // The user data's values are a draw's; a seed keeps their count only.
        Assert.Equal(new uint[2], record.UserData);
    }

    [Fact]
    public void AnUpstreamSeedGivesItsPairsAndVotesAndItsVulkanStatesAreSkipped()
    {
        var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(0x44534553u);
            writer.Write(2u);
            writer.Write("PPSA01342");
            writer.Write("01.000");
            writer.Write(2);
            writer.Write(9);
            writer.Write(1);
            writer.Write(0x55UL);
            writer.Write(1);
            writer.Write(4);
            // Upstream's Vulkan state: color count, 8 formats, depth, stencil, 166 bytes of
            // static parameters, one output, the clip space.
            writer.Write(1u);
            for (var index = 0; index < 10; index++)
            {
                writer.Write(37);
            }

            writer.Write(new byte[166]);
            writer.Write(1);
            writer.Write(0u);
            writer.Write(0u);
            writer.Write(0);
            writer.Write((byte)0xE4);
            writer.Write(0u);
            writer.Write(true);
            for (var index = 0; index < 6; index++)
            {
                writer.Write(1.0f);
            }

            writer.Write(1);
            writer.Write(0x77UL);
            writer.Write(0x88UL);
            writer.Write(0xDEADBEEFu);
            writer.Write(3);
            writer.Write(new byte[] { 1, 2, 3 });
        }

        var path = Path.Combine(_directory, "upstream.seed");
        Directory.CreateDirectory(_directory);
        File.WriteAllBytes(path, stream.ToArray());
        var loaded = ShaderSeedFile.Load(path);
        Assert.NotNull(loaded);
        Assert.Equal((2, 9), (loaded.FirstVariantVotes, loaded.SecondVariantVotes));
        Assert.Equal(1, loaded.UpstreamStates);
        Assert.Equal([(0x77UL, 0x88UL)], loaded.Pairs);
        Assert.Empty(loaded.States);
    }
}
