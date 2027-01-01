// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.ShaderCache;
using SharpEmu.Libs.Tests.Gpu.Pipelines;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.ShaderCache;

// A compute program compiled before its first dispatch is only worth its compile when the dispatch then asks for the same
// MSL. Here a session dispatches a program under a Metal-shaped host and records it, and the prediction made from the
// program's AGC header alone (StaticStageInputs.TryCompute) must translate to what the record translates to.
[Collection(SchedulingStateCollection.Name)]
public sealed class StaticComputePredictionTests : IDisposable
{
    private const ulong CodeAddress = PipelineTestGuest.MemoryBase + 0x1_0000;
    private const ulong HeaderAddress = PipelineTestGuest.MemoryBase + 0x8000;
    private const ulong TableAddress = PipelineTestGuest.MemoryBase + 0x2_0000;
    private const ulong HeapAddress = PipelineTestGuest.MemoryBase + 0x4_0000;
    private const uint HeapEntries = 64;
    private const uint Identity = DescriptorConstants.IdentityDestinationSelect;
    private const uint ImageType2D = 9;
    private const uint ImageType2DArray = 13;
    private const uint ImageTypeCube = 11;
    private const byte ComputeType = (byte)AgcShaderType.Compute;

    private static readonly StableImageDescriptorLimits Limits = new(1_000_000, 1_000_000, 996, uint.MaxValue, 1_000_000)
    {
        FitsAlongsideBindlessHeap = true,
        DynamicStorageImageIndexing = true,
        NonUniformStorageImageIndexing = true,
        IndependentComputeSamplers = true,
    };

    // A cube and a 2D texture sampled through an S# each: T# at 0 and 0x20, S# at 0x200 and 0x210 of the table s[0:1] names.
    private static readonly uint[] TwoSamplers =
    [
        0xF4080600, 0xFA000200,    // s_load_dwordx4 s[24:27], s[0:1], 0x200
        0xF4080700, 0xFA000210,    // s_load_dwordx4 s[28:31], s[0:1], 0x210
        0xF40C0400, 0xFA000000,    // s_load_dwordx8 s[16:23], s[0:1], 0
        0xF09C0F18, 0x00C40400,    // image_sample_lz v[4:7], v[0:2], s[16:23], s[24:27] dmask:0xf dim:SQ_RSRC_IMG_CUBE
        0xF40C0400, 0xFA000020,    // s_load_dwordx8 s[16:23], s[0:1], 0x20
        0xF09C0F08, 0x00E40800,    // image_sample_lz v[8:11], v[0:1], s[16:23], s[28:31] dmask:0xf dim:SQ_RSRC_IMG_2D
        0xBF810000,                // s_endpgm
    ];

    // GraphicsPrewarmReplayTests.HeapSample: per lane a T# of the bindless heap, sampled in a waterfall.
    private static readonly uint[] HeapSample =
    [
        0xF4080200, 0xFA000010, 0xF4080600, 0xFA000020, 0xF4080700, 0xFA000030, 0xBF8CC07F, 0x34020082,
        0x4A0202FF, 0x00014000, 0x34060084, 0xE0301000, 0x80060201, 0xBF8C3F70, 0x2C160484, 0x7E0802F0,
        0x7E0A02F0, 0x7E0C02F2, 0x7E0E0280, 0xBE86047E, 0x7E260281, 0x7EC8050B, 0xBE94047E, 0x7DA41664,
        0x8F648564, 0x7E260280, 0xF42C0304, 0xC8000000, 0xBF8CC07F, 0xF0900F28, 0x00E31404, 0xBEFE0414,
        0x7DAA2680, 0xBF89FFF3, 0xBEFE0406, 0xBF8C3F70, 0xE0781000, 0x80061403, 0xBF810000,
    ];

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "SharpEmuTests", Guid.NewGuid().ToString("N"));
    private readonly FatalScope _fatal = new();
    private readonly bool _portableBuffers = PortableBufferWord.Enabled;

    // As the Metal host sets it: a buffer's stride is read at run time, no specialization holds it.
    public StaticComputePredictionTests() => PortableBufferWord.Enabled = true;

    public void Dispose()
    {
        PortableBufferWord.Enabled = _portableBuffers;
        _fatal.Dispose();
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }

    private static byte[] Msl(ShaderCompileRequest request)
    {
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        return Encoding.UTF8.GetBytes(shader.Source);
    }

    private static ShaderCorpusHostFlags Host(StableImageDescriptorLimits limits) => new()
    {
        ExecGuardElision = true,
        SignedZeroInfNanPreserve = true,
        RuntimeImageSwizzles = true,
        NonUniformSampledImageIndexing = true,
        ComputeImageLimits = limits,
        GraphicsImageLimits = limits,
        BindlessHeap = true,
    };

    // The program as the title's files hold it: its code and an AGC header with the dispatch registers.
    private static (AgcShaderHeader Header, ShaderCodeCapture Code) FromFile(uint[] words, uint userScalars)
    {
        var code = AgcHeaderBuilder.Code(words);
        var bytes = AgcHeaderBuilder.Build(ComputeType, code.Length,
            shaderRegisters: [(0x207, 64), (0x208, 1), (0x209, 1), (0x213, (userScalars << 1) | (1u << 7))],
            // CS_W32_EN.
            dispatchModifier: 0x8000);
        Assert.True(AgcShaderHeader.TryParse(bytes, 0, out var header));
        Assert.True(ShaderInventory.TryHash(code, (uint)code.Length, ShaderInventoryFile.CodeAddress, out var hash));
        return (header, new ShaderCodeCapture
        {
            Hash = hash,
            CodeSize = (uint)code.Length,
            Address = ShaderInventoryFile.CodeAddress,
            Generation = SharpEmu.HLE.Generation.Gen5,
            Ranges = [new CodeRange(ShaderInventoryFile.CodeAddress, code)],
        });
    }

    private static ComputePrewarmRecord Predict(uint[] words, ShaderCorpusHostFlags host, out ShaderCodeCapture code, uint userScalars = 2)
    {
        var (header, captured) = FromFile(words, userScalars);
        code = captured;
        Assert.True(StaticStageInputs.TryCompute(header, captured, computeWave64Supported: false, host, out var record, out var reason), reason);
        return record;
    }

    // What the session's dispatch records, under the stage inputs the prediction has.
    private (ComputePrewarmRecord Record, ShaderCodeCapture Code) Dispatch(uint[] words, StableImageDescriptorLimits limits,
        ComputePrewarmRecord predicted, Action<PipelineTestGuest> prepare, params uint[] moreUserData)
    {
        using (var list = ShaderPrewarmList.Open(_directory))
        {
            Assert.NotNull(list);
            var guest = new PipelineTestGuest(Msl);
            guest.Host.ShaderPrewarm = list;
            guest.Host.ComputeImageDescriptorLimits = limits;
            guest.Host.GraphicsImageDescriptorLimits = limits;
            guest.Host.SupportsBindlessHeap = true;
            guest.Host.RuntimeImageSwizzlesSupported = true;
            guest.Host.NonUniformSampledImageIndexingEnabled = true;
            guest.Host.ShaderSignedZeroInfNanPreserveFloat32Supported = true;
            guest.RegisterProgram(CodeAddress, HeaderAddress, words);
            prepare(guest);
            var cursor = 0u;
            guest.Programs.GetOrCompile(
                guest.Source(CodeAddress, ShaderStage.Compute, [unchecked((uint)TableAddress), (uint)(TableAddress >> 32), .. moreUserData]),
                new StageCompileOptions { ComputeInfo = predicted.Info, ComputeSystemRegisters = predicted.SystemRegisters },
                ref cursor, out _);
        }

        using var reloaded = ShaderPrewarmList.Open(_directory);
        Assert.NotNull(reloaded);
        return Assert.Single(reloaded.LoadedComputes());
    }

    private static string Translate(ComputePrewarmRecord record, ShaderCodeCapture code, StableImageDescriptorLimits limits)
    {
        Assert.True(ShaderPrewarmCompiler.TryCompilePrewarm(record, code, new FakeShaderCompiler(Msl), sharedInt64Atomics: false,
            execGuardElision: true, signedZeroInfNanPreserve: true, out var compiled, out _, out var error, stableImageLimits: limits,
            runtimeImageSwizzles: true, bindlessHeap: true, nonUniformSampledImageIndexing: true), error);
        return Encoding.UTF8.GetString(Assert.IsType<FakeCompiledShader>(compiled).Spirv);
    }

    private static Action<PipelineTestGuest> TwoSamplerTable(bool equalSamplers) => guest =>
    {
        guest.WriteWords(TableAddress, 0x20, 71u << 20, 0, Identity | (ImageTypeCube << 28), 5, 0, 0, 0);
        guest.WriteWords(TableAddress + 0x20, 0x40, 71u << 20, 0, Identity | (ImageType2D << 28), 0, 0, 0, 0);
        guest.WriteWords(TableAddress + 0x200, 0, 0, 0, 0);
        guest.WriteWords(TableAddress + 0x210, equalSamplers ? 0u : 2u, 0, 0, 0);
    };

    // Which S#s a dispatch repeats, and that a DIM_CUBE instruction reads a cube, are nothing the prediction can get wrong.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AProgramPredictedFromItsHeaderIsTheOneItsDispatchAsksFor(bool equalSamplers)
    {
        var predicted = Predict(TwoSamplers, Host(Limits), out var predictedCode);
        var (recorded, code) = Dispatch(TwoSamplers, Limits, predicted, TwoSamplerTable(equalSamplers));

        Assert.Empty(recorded.Specialization.SamplerDescriptorGroups);
        Assert.True(recorded.Specialization.Images[0].Cube);
        Assert.Equal(recorded.Specialization, predicted.Specialization);
        Assert.Equal((recorded.DeviceRecordCounts, recorded.PreferHeapRecords, recorded.UserDataCount, recorded.PushDataCursor),
            (predicted.DeviceRecordCounts, predicted.PreferHeapRecords, predicted.UserDataCount, predicted.PushDataCursor));
        Assert.Equal(Translate(recorded, code, Limits), Translate(predicted, predictedCode, Limits));
    }

    // On a host that keys programs by their equal samplers the same dispatch is a program no prediction knows.
    [Fact]
    public void WhereSamplersCoalesceTheEqualOnesKeyAnotherProgram()
    {
        var grouped = Limits with { IndependentComputeSamplers = false };
        var predicted = Predict(TwoSamplers, Host(grouped), out _);
        var (recorded, _) = Dispatch(TwoSamplers, grouped, predicted, TwoSamplerTable(equalSamplers: true));

        Assert.Equal([0u, 0u], recorded.Specialization.SamplerDescriptorGroups);
        Assert.NotEqual(recorded.Specialization, predicted.Specialization);
    }

    [Fact]
    public void AProgramThatReadsTheHeapInAWaterfallIsTheOneItsDispatchAsksFor()
    {
        var predicted = Predict(HeapSample, Host(Limits), out var predictedCode);
        var (recorded, code) = Dispatch(HeapSample, Limits, predicted, static guest =>
        {
            guest.WriteWords(TableAddress + 0x10, unchecked((uint)HeapAddress), (uint)(HeapAddress >> 32), HeapEntries * 32, Identity);
            guest.WriteWords(TableAddress + 0x20, 0x30000, 0, 0x18000, 0x00038FAC);
            for (var entry = 0u; entry < HeapEntries; entry++)
            {
                guest.WriteWords(HeapAddress + entry * 32, 0x100 + entry, 71u << 20, 0, (ImageType2DArray << 28) | Identity, 1, 0, 0, 0);
            }
        });

        Assert.Equal(recorded.Specialization, predicted.Specialization);
        Assert.Equal(Translate(recorded, code, Limits), Translate(predicted, predictedCode, Limits));
    }

    // CapturedShaders.MaterialTablePixelShader without its interpolants and exports: a material record's T# read from a heap
    // the program's own table names at +48, the records' V# at +32.
    private static uint[] MaterialTable()
    {
        const uint nop = 0xBF800000;
        var words = (uint[])CapturedShaders.MaterialTablePixelShader.Clone();
        for (var index = 0; index < words.Length; index++)
        {
            if (words[index] >> 24 == 0xF8)
            {
                words[index] = words[index + 1] = nop;
            }
            else if (words[index] >> 24 == 0xC8)
            {
                words[index] = nop;
            }
        }

        return words;
    }

    // The first dispatch finds eight textures in the 64 records, a later one 64, and the table has room for them from the start. Both ask for one program, which reads
    // the table through the heap from the start; with the switch off the fuller table asks for a second one.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATableThatFillsLaterKeepsItsFirstProgram(bool atOnce)
    {
        const uint materialBytes = 0x74;
        const uint slots = 64;
        const ulong records = TableAddress + 0x1000;
        var program = MaterialTable();
        var predicted = Predict(program, Host(Limits), out _, userScalars: 10);
        var guest = new PipelineTestGuest(Msl);
        guest.Host.ComputeImageDescriptorLimits = Limits;
        guest.Host.GraphicsImageDescriptorLimits = Limits;
        guest.Host.SupportsBindlessHeap = true;
        guest.Host.RuntimeImageSwizzlesSupported = true;
        guest.Host.NonUniformSampledImageIndexingEnabled = true;
        guest.Programs.HeapRecordTableImages = 40;
        guest.Programs.HeapTablesAtOnce = atOnce;
        guest.RegisterProgram(CodeAddress, HeaderAddress, program);
        guest.WriteWords(TableAddress + 0x20,
            unchecked((uint)records), (uint)(records >> 32) | (materialBytes << 16), slots, Identity,
            unchecked((uint)HeapAddress), (uint)(HeapAddress >> 32), slots * 32, Identity);
        foreach (var named in new[] { 8u, slots })
        {
            for (var slot = 0u; slot < slots; slot++)
            {
                guest.WriteWords(records + slot * materialBytes + 60, slot % named);
                guest.WriteWords(HeapAddress + slot * 32, 0x2000 + slot, 22u << 20, 0, Identity | (ImageType2D << 28), 0, 0, 0, 0);
            }

            var cursor = 0u;
            guest.Programs.GetOrCompile(
                guest.Source(CodeAddress, ShaderStage.Compute,
                    [unchecked((uint)TableAddress), (uint)(TableAddress >> 32), 0x880, 0x00FFF000, 0x0A500000, 0, 0x880, 0x00FFF000, 0x0A500000, 0]),
                new StageCompileOptions { ComputeInfo = predicted.Info, ComputeSystemRegisters = predicted.SystemRegisters },
                ref cursor, out _);
        }

        Assert.Equal(atOnce ? [true] : new[] { false, true },
            guest.Compiler.Requests.Select(static request => request.Resources.Info.UsesBindlessHeap));
    }

    // A table that binds HeapRecordTableImages images or more moves to heap records at the program's first dispatch, so that
    // is what a program with a table is predicted with. A first dispatch whose table selects few images asks for another
    // program; nothing says so before it. Under a host that does not say it has the heap (what a recorded graphics program's
    // host answers say, GraphicsPrewarmList.Record) the prediction would miss the records.
    [Theory]
    [InlineData(100, true)]
    [InlineData(4, false)]
    public void AProgramWithAnImageTableIsPredictedWithHeapRecords(int materials, bool same)
    {
        const uint materialBytes = 0x74;
        // The capture's S#s without their LOD bias, which keys a program of its own.
        uint[] samplers = [0x880, 0x00FFF000, 0x0A500000, 0, 0x880, 0x00FFF000, 0x0A500000, 0];
        var program = MaterialTable();
        var predicted = Predict(program, Host(Limits), out var predictedCode, userScalars: 10);
        var (recorded, code) = Dispatch(program, Limits, predicted, guest =>
        {
            const ulong records = TableAddress + 0x1000;
            guest.WriteWords(TableAddress + 0x20,
                unchecked((uint)records), (uint)(records >> 32) | (materialBytes << 16), (uint)materials, Identity,
                unchecked((uint)HeapAddress), (uint)(HeapAddress >> 32), (uint)materials * 32, Identity);
            for (var material = 0u; material < materials; material++)
            {
                guest.WriteWords(records + material * materialBytes + 60, material);
                guest.WriteWords(HeapAddress + material * 32, 0x2000 + material, 22u << 20, 0, Identity | (ImageType2D << 28), 0, 0, 0, 0);
            }
        }, samplers);

        Assert.True(predicted.PreferHeapRecords);
        Assert.Equal(same, recorded.PreferHeapRecords);
        var difference = recorded.Specialization.DifferenceFrom(predicted.Specialization);
        Assert.True(same == (difference is null), difference);
        Assert.Equal(same, Translate(recorded, code, Limits) == Translate(predicted, predictedCode, Limits));

        var withoutHeap = Predict(program, Host(Limits) with { BindlessHeap = null }, out _, userScalars: 10);
        Assert.False(withoutHeap.PreferHeapRecords);
        Assert.NotEqual(Translate(predicted, predictedCode, Limits), Translate(withoutHeap, predictedCode, Limits));
    }
}
