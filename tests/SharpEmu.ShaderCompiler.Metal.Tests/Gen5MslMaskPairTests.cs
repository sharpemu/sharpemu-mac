// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A lane mask of a wave64 program is a pair of SGPRs also where the host runs only 32 lanes of the wave: its high
/// register has to say that those lanes are off. One title's skinned meshlet culling (0xAF69A96EA5055877,
/// 0xB820F5344E308DD0) branches on such a pair through VCC, and with the high register left as it was it read every
/// packed mesh as one of float positions and dropped pieces of people.
/// </summary>
public sealed class Gen5MslMaskPairTests(ITestOutputHelper output)
{
    private const uint Threads = 128;

    private static Gen5ComputeFixture Fixture(string name, params uint[] words) => new(
        name,
        [
            .. words,
            0x340C0082,             // v_lshlrev_b32 v6, 2, v0
            0xE0701000, 0x80020206, // buffer_store_dword v2, v6, s[8:11], 0 offen
            0xBF810000,             // s_endpgm
        ],
        StoreScalarResourceBase: 8,
        StoreBackingBytes: (int)Threads * 4);

    // A compare into s[12:13] that no lane passes, where s13 still holds a value from before: the branch must see no lane.
    private static readonly Gen5ComputeFixture BranchOnPair = Fixture(
        "mask-pair-vccz",
        0xBE8D03FF, 0x00001234, // s_mov_b32 s13, 0x1234
        0xBEEA0380,             // s_mov_b32 vcc_lo, 0
        0x7D8AD4F9, 0x86868C80, // v_cmp_ne_u32_sdwa s[12:13], 0, vcc_lo      no lane
        0xBEEA040C,             // s_mov_b64 vcc, s[12:13]
        0x7E040280,             // v_mov_b32 v2, 0
        0xBF860001,             // s_cbranch_vccz +1
        0x7E0402C1);            // v_mov_b32 v2, -1

    private static readonly Gen5ComputeFixture CarryPair = Fixture(
        "mask-pair-carry",
        0xBE8D03FF, 0x00001234, // s_mov_b32 s13, 0x1234
        0xD70F0C02, 0x00020080, // v_add_co_u32 v2, s[12:13], 0, v0           no carry
        0xBEEA040C,             // s_mov_b64 vcc, s[12:13]
        0x7E040280,             // v_mov_b32 v2, 0
        0xBF860001,             // s_cbranch_vccz +1
        0x7E0402C1);            // v_mov_b32 v2, -1

    // A negated mask: the high dword of the S_NOT_B64 is all ones, and stands for no lane.
    private static readonly Gen5ComputeFixture NegatedMask = Fixture(
        "mask-pair-not",
        0x7D860080,             // v_cmp_le_u32 vcc, 0, v0                    every lane
        0xBEEA086A,             // s_not_b64 vcc, vcc
        0x7E040280,             // v_mov_b32 v2, 0
        0xBF860001,             // s_cbranch_vccz +1
        0x7E0402C1);            // v_mov_b32 v2, -1

    // The same through the other branch: VCCNZ is the opposite of VCCZ.
    private static readonly Gen5ComputeFixture NegatedMaskNotZero = Fixture(
        "mask-pair-not-vccnz",
        0x7D860080,             // v_cmp_le_u32 vcc, 0, v0                    every lane
        0xBEEA086A,             // s_not_b64 vcc, vcc
        0x7E0402C1,             // v_mov_b32 v2, -1
        0xBF870001,             // s_cbranch_vccnz +1
        0x7E040280);            // v_mov_b32 v2, 0

    // Lanes taken off a copy of EXEC after EXEC was set to all ones: SCC says whether one is left.
    private static readonly Gen5ComputeFixture RetiredLanes = Fixture(
        "mask-pair-andn2-scc",
        0xBEFE04C1,             // s_mov_b64 exec, -1
        0xBE86047E,             // s_mov_b64 s[6:7], exec
        0x7D860080,             // v_cmp_le_u32 vcc, 0, v0                    every lane
        0x7E040280,             // v_mov_b32 v2, 0
        0x8A866A06,             // s_andn2_b64 s[6:7], s[6:7], vcc
        0xBF840001,             // s_cbranch_scc0 +1
        0x7E0402C1);            // v_mov_b32 v2, -1

    public static TheoryData<string> Programs => ["pair", "carry", "not", "not-vccnz", "andn2"];

    private static Gen5ComputeFixture Program(string name) => name switch
    {
        "pair" => BranchOnPair,
        "carry" => CarryPair,
        "not" => NegatedMask,
        "not-vccnz" => NegatedMaskNotZero,
        _ => RetiredLanes,
    };

    private static Gen5MslShader Compile(Gen5ComputeFixture fixture, Gen5MslCodegenOptions options, uint threads = Threads) =>
        Gen5ComputeFixtures.CompileRequestOrThrow(fixture, waveLaneCount: 64, localSizeX: threads, options: options);

    [Theory]
    [MemberData(nameof(Programs))]
    public void ATestOfAMaskPairSeesOnlyTheLanesThatExist(string name)
    {
        var halves = Compile(Program(name), new Gen5MslCodegenOptions());
        // Nothing here sees another lane, so the group's waves run as simdgroup halves, without exchanges.
        Assert.DoesNotContain("sharpemu_wave", halves.Source, StringComparison.Ordinal);
        if (SkipWithoutMetalDevice()) return;

        Assert.All(Run(halves), static value => Assert.Equal(0u, value));
        // The switch: the high dword decides the branch, as before.
        Assert.All(Run(Compile(Program(name), new Gen5MslCodegenOptions { LaneMaskPairs = false })),
            static value => Assert.Equal(uint.MaxValue, value));
    }

    // The same programs as one whole wave64, and with every wave bridged: the result the halves have to agree with.
    [Theory]
    [MemberData(nameof(Programs))]
    public void WholeWavesGiveTheSameResult(string name)
    {
        if (SkipWithoutMetalDevice()) return;

        var bridged = Compile(Program(name), new Gen5MslCodegenOptions { MultiWaveComputeByNeed = false });
        Assert.Contains("sharpemu_wave", bridged.Source, StringComparison.Ordinal);
        Assert.All(Run(bridged), static value => Assert.Equal(0u, value));
        Assert.All(Run(Compile(Program(name), new Gen5MslCodegenOptions(), threads: 64)).Take(64),
            static value => Assert.Equal(0u, value));
    }

    // The register after a wave32 mask is another value.
    [Fact]
    public void AWave32MaskIsOneRegister()
    {
        var shader = Gen5ComputeFixtures.CompileRequestOrThrow(BranchOnPair, waveLaneCount: 32, localSizeX: Threads);
        Assert.False(ClearsTheHighRegister(shader.Source));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void APixelShadersMaskIsAPairInWave64(bool wave64)
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(BranchOnPair);
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Pixel, pixelGuestWave32: !wave64);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        Assert.Equal(wave64, ClearsTheHighRegister(shader!.Source));

        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out shader, out error,
            Gen5MslCodegenOptions.FromEnvironment with { LaneMaskPairs = false }), error);
        Assert.False(ClearsTheHighRegister(shader!.Source));
    }

    // The wave size of a legacy vertex shader is not carried, so the next register is left alone.
    [Fact]
    public void ALegacyVertexShaderKeepsTheNextRegister()
    {
        var program = Gen5ComputeFixtures.DecodeOrThrow(BranchOnPair);
        var request = Gen5ComputeFixtures.RequestOrThrow(program, ShaderStage.Vertex);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        Assert.False(ClearsTheHighRegister(shader!.Source));
    }

    private static bool ClearsTheHighRegister(string source) =>
        Regex.IsMatch(source, @"s12 = sharpemu_ballot\(\w+\);\s*s13 = 0u;");

    private static uint[] Run(Gen5MslShader shader)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), $"{compileError}\n{shader.Source}");
        var backing = new byte[Threads * 4];
        Array.Fill(backing, (byte)0xAA);
        Assert.True(
            MetalNative.TryExecuteWithArgumentBuffer(
                library,
                shader.EntryPoint,
                backing,
                new byte[PushData.ByteSize],
                shader.ArgumentLayout ?? throw new InvalidOperationException("no argument layout"),
                shader.ThreadgroupSizeX * shader.ThreadgroupSizeY * shader.ThreadgroupSizeZ,
                out var result,
                out var runError),
            runError);
        return [.. Enumerable.Range(0, (int)Threads).Select(index => BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(index * 4)))];
    }

    private bool SkipWithoutMetalDevice()
    {
        if (MetalNative.IsAvailable) return false;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "The required gate cannot run the mask pair test without a Metal device.");
        output.WriteLine("No Metal device on this host; the mask pair test skipped.");
        return true;
    }
}
