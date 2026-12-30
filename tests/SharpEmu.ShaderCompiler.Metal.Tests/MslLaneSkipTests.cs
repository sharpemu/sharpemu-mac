// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Bodies each lane of a wave64 compute wave skips on its own (Gen5MslTranslator.LaneSkips.cs): which branches are, by the text,
/// and on the device that the program stores what it does when the half skips them. Random programs are in
/// MslHalfLocalBranchFuzzTests.
/// </summary>
public sealed class MslLaneSkipTests
{
    private const string LaneTest = "!exec", HalfTest = "sharpemu_ballot(exec) == 0u";
    private const uint Add5 = 0x4A0A0A85;                           // v_add_nc_u32 v5, 5, v5
    private static readonly uint[] Shuffle = [0x7E0C02FA, 0xFF010100 | (1u << 18) | 5]; // v_mov_b32_dpp v6, v5 row_shr:1 fi

    private static uint[] Execz(params uint[] body) => [0xBF880000 | (uint)body.Length, .. body];

    // EXEC = the lanes below bound, saved in s[2:3]; s_cbranch_execz over the body; EXEC back.
    private static uint[] Below(uint bound, params uint[] body) => [0x7D880080 | bound, 0xBE82246A, .. Execz(body), 0xBEFE0402];

    // v0 = lane, v4 = its address, v5 = 0, v6 = lane, s20 = 7; body; every lane stores v5 + v6.
    private static uint[] Program(params uint[][] body) =>
    [
        0xD7650000, 0x000100C1, 0xD7660000, 0x000200C1, 0x34080082, 0x7E0A0280, 0x7E0C0300, 0xBE940387,
        .. body.SelectMany(static words => words),
        0x4A0A0D05, 0xE0701000, 0x80020504, 0xBF810000,
    ];

    public static TheoryData<string, uint[], int, int> Shapes()
    {
        var shapes = new TheoryData<string, uint[], int, int>();
        void Add(string name, int lanes, int halves, params uint[][] body) => shapes.Add(name, Program(body), lanes, halves);

        Add("a-body-of-the-lane", 1, 0, Below(20, Add5));
        // v_cmp_gt_u32 vcc, 9, v0; s_and_saveexec_b64 s[4:5], vcc; its body; s_mov_b64 exec, s[4:5].
        Add("one-in-another", 2, 0, Below(20, [Add5, 0x7D880089, 0xBE84246A, .. Execz(Add5), 0xBEFE0404, Add5]));
        // The shuffle reads lanes that are off, so the half goes there together; the one behind it is the lane's.
        Add("a-shuffle", 1, 1, Below(20, [Add5, .. Shuffle]), Below(50, Add5));
        Add("a-shuffle-in-the-inner-body", 0, 2, Below(20, [Add5, 0x7D880089, 0xBE84246A, .. Execz(Shuffle), 0xBEFE0404, Add5]));
        // v12 = s20 for every lane; v_readfirstlane_b32 s6, v12; v5 += s6: it asks for lanes that are on.
        Add("a-first-lane", 1, 0, Below(20, [0x7E180214, 0x7E0C050C, 0x4A0A0A06]));
        // Three rounds in s22, a body in each: the lanes meet again within the round.
        Add("in-a-loop", 1, 0, [0xBE960383], [.. Below(20, Add5), 0x8016C116, 0xBF078016, 0xBF85FFF8]);
        // s5 = 9 behind the branch, read after it.
        Add("a-scalar-read-after-it", 0, 0, [0xBE850380], Below(20, 0xBE850389), [0x4A0A0A05]);
        return shapes;
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void ALaneSkipsWhatAsksForNoLaneThatIsOff(string name, uint[] words, int lanes, int halves)
    {
        var shader = Compile(name, words, new());
        var half = Compile(name, words, new() { LaneSkips = false });
        Assert.Equal((lanes, halves), (Conditions(shader, LaneTest), Conditions(shader, HalfTest)));
        Assert.Equal((0, lanes + halves), (Conditions(half, LaneTest), Conditions(half, HalfTest)));
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1")
        {
            Assert.Equal(Execute(half), Execute(shader));
        }
    }

    private static int Conditions(Gen5MslShader shader, string test) =>
        shader.Source.Split('\n').Count(line => line.TrimStart() is var text && text.StartsWith("if (", StringComparison.Ordinal) &&
            text.Contains(test, StringComparison.Ordinal));

    private static Gen5MslShader Compile(string name, uint[] words, Gen5MslCodegenOptions options)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(new Gen5ComputeFixture(name, words, 8, 64 * 4), 64, 64);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader;
    }

    private static byte[] Execute(Gen5MslShader shader)
    {
        Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, Enumerable.Repeat((byte)0xCD, 64 * 4).ToArray(),
            new byte[Resources.PushData.ByteSize], shader.ArgumentLayout!, 64, out var result, out var runError), runError);
        return result;
    }
}
