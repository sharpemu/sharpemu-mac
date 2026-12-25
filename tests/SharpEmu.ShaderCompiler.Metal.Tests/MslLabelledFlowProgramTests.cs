// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Text.RegularExpressions;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// Whole guest programs written with labelled breaks (Gen5MslCodegenOptions.LabelledFlow): programs the structured
/// attempts give up on no longer run in the PC dispatcher, whose one loop around the program made Metal's compile time
/// grow with the square of its size, and they give the results the dispatcher gives.
/// </summary>
public sealed class MslLabelledFlowProgramTests(ITestOutputHelper output)
{
    private const uint Mix = 0x9E3779B1u;
    private const int MaxSteps = 3000;

    private static readonly Gen5MslCodegenOptions Dispatcher = new(StructuredControlFlow: false);
    private static readonly Gen5MslCodegenOptions NeverLabelled = new() { LabelledFlow = Gen5MslLabelledFlow.Never };
    private static readonly Gen5MslCodegenOptions AlwaysLabelled = new() { LabelledFlow = Gen5MslLabelledFlow.Always };

    // A block goes on to one of two others by a bit of s0; -1 ends the program.
    private readonly record struct Edge(int Taken, int Next);

    // Two arms that jump into each other: a loop with two entries, which no attempt structures.
    private static readonly Edge[] TwoEntryLoop = [new(1, 2), new(2, 3), new(1, 3), new(-1, -1)];

    [Fact]
    public void AProgramNoAttemptStructuresIsNotDispatched()
    {
        var fixture = Program(TwoEntryLoop, 0);

        Assert.Contains("switch (pc)", Compile(fixture, NeverLabelled).Source, StringComparison.Ordinal);
        Assert.DoesNotContain("switch (pc)", Compile(fixture, options: null).Source, StringComparison.Ordinal);
    }

    // What Metal's compile time grows with is the program text inside one loop. A long program of small loops with
    // several entries has to stay in pieces, and its text near what its instructions need.
    [Fact]
    public void ALongProgramKeepsItsLoopsSmallAndItsTextInBudget()
    {
        const int copies = 100;
        const int filler = 24;
        var edges = new List<Edge>();
        for (var copy = 0; copy < copies; copy++)
        {
            var first = edges.Count;
            // The last block of a copy goes on to the next copy or ends the program (an early-out).
            edges.AddRange([new(first + 1, first + 2), new(first + 2, first + 3), new(first + 1, first + 3), new(-1, first + 4)]);
        }

        edges.Add(new(-1, -1));
        var fixture = Program(edges, filler);
        var instructions = edges.Count * (filler + 5);

        var dispatched = Compile(fixture, NeverLabelled).Source;
        Assert.Contains("switch (pc)", dispatched, StringComparison.Ordinal);
        var source = Compile(fixture, options: null).Source;
        Assert.DoesNotContain("switch (pc)", source, StringComparison.Ordinal);

        var body = source[source.IndexOf("kernel void", StringComparison.Ordinal)..];
        var largestLoop = LargestLoop(body);
        output.WriteLine(
            $"{edges.Count} blocks, {instructions} instructions: {body.Length} characters ({body.Length / instructions} per instruction), " +
            $"dispatcher {dispatched.Length}, largest loop {largestLoop}");
        Assert.InRange(largestLoop, 1, body.Length / 25);
        Assert.InRange(body.Length, 1, 130 * instructions);
        Assert.InRange(body.Split('\n').Max(static line => line.Length - line.TrimStart(' ').Length), 0, 64);
    }

    // Random graphs, reducible or not, run on the device as labelled breaks, by default, and in the dispatcher: all
    // three have to end with the hash and the step count of a walk of the graph.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void RandomProgramsRunTheBlocksOfTheirGraph(int seed)
    {
        if (SkipWithoutMetalDevice()) return;

        var random = new Random(seed);
        var wanted = 0;
        var looped = 0;
        for (var made = 0; made < 6;)
        {
            var edges = RandomGraph(random, 4 + random.Next(16));
            uint[] starts = [1, 0x1234567, 0x89ABCDEF, (uint)random.Next(), (uint)random.Next()];
            var walks = Array.ConvertAll(starts, start => Walk(edges, start));
            if (walks.Any(static walk => walk is null) || walks.All(static walk => walk!.Value.Steps < 4))
            {
                continue;
            }

            made++;
            var fixture = Program(edges, 0);
            foreach (var options in new[] { AlwaysLabelled, new Gen5MslCodegenOptions(), Dispatcher })
            {
                var shader = Compile(fixture, options);
                Assert.Equal(options == Dispatcher, shader.Source.Contains("switch (pc)", StringComparison.Ordinal));
                Assert.True(MetalNative.TryCompileLibrary(shader.Source, out var library, out var compileError), compileError);
                for (var index = 0; index < starts.Length; index++)
                {
                    var buffer = new byte[16];
                    BinaryPrimitives.WriteUInt32LittleEndian(buffer, starts[index]);
                    Assert.True(
                        MetalNative.TryExecuteWithArgumentBuffer(
                            library, shader.EntryPoint, buffer, new byte[Resources.PushData.ByteSize], shader.ArgumentLayout!,
                            threadsPerThreadgroup: 1, out var result, out var hits, out var runError),
                        runError);
                    Assert.Equal(0u, hits);
                    var (hash, steps) = walks[index]!.Value;
                    var ran = (BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(4)), BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(8)));
                    Assert.True(
                        (hash, steps) == ran,
                        $"seed {seed}, graph {string.Join(' ', edges)}, start {starts[index]:X}: walked {hash:X} in {steps} steps, ran {ran}");
                    wanted++;
                    looped += steps > edges.Length ? 1 : 0;
                }
            }
        }

        output.WriteLine($"{wanted} runs, {looped} of them around a loop");
        Assert.True(looped > 0);
    }

    private static Edge[] RandomGraph(Random random, int count)
    {
        var edges = new Edge[count];
        for (var block = 0; block < count - 1; block++)
        {
            int Target() => random.Next(8) switch
            {
                0 => random.Next(count),
                1 => Math.Max(block - 1 - random.Next(3), 0),
                2 => count - 1,
                _ => Math.Min(block + 1 + random.Next(3), count - 1),
            };

            edges[block] = new Edge(Target(), Target());
        }

        edges[count - 1] = new Edge(-1, -1);
        return edges;
    }

    private static int DecisionBit(int block) => 20 + (block % 11);

    // The hash and step count the program ends with, or null for a walk past MaxSteps.
    private static (uint Hash, uint Steps)? Walk(Edge[] edges, uint start)
    {
        var hash = start;
        var steps = 0u;
        for (var block = 0; block >= 0;)
        {
            if (steps == MaxSteps)
            {
                return null;
            }

            hash = unchecked((hash * Mix) + (uint)block + 100u);
            steps++;
            block = ((hash >> DecisionBit(block)) & 1u) != 0 ? edges[block].Taken : edges[block].Next;
        }

        return (hash, steps);
    }

    // Per block: s0 = s0 * Mix + block + 100, s1 += 1, the filler, then a branch by a bit of s0. s0 starts as the first
    // dword of the buffer at s[8:11]; the end stores s0 and s1 as its second and third.
    private static Gen5ComputeFixture Program(IReadOnlyList<Edge> edges, int filler)
    {
        var words = new List<uint>
        {
            0xE0300000, 0x80020100, // buffer_load_dword v1, off, s[8:11], 0
            0xBF8C3F70,             // s_waitcnt vmcnt(0)
            0x7E000501,             // v_readfirstlane_b32 s0, v1
            0xBE810380,             // s_mov_b32 s1, 0
        };
        var starts = new int[edges.Count];
        var branches = new List<(int Word, int Target)>();
        for (var block = 0; block < edges.Count; block++)
        {
            starts[block] = words.Count;
            words.AddRange([0x9300FF00, Mix]);                 // s_mul_i32 s0, s0, Mix
            words.AddRange([0x8000FF00, (uint)block + 100u]);  // s_add_u32 s0, s0, block + 100
            words.Add(0x80018101);                             // s_add_u32 s1, s1, 1
            for (var index = 0; index < filler; index++)
            {
                words.Add(0x4A020201);                         // v_add_nc_u32 v1, s1, v1
            }

            words.Add(0xBF0D0000u | ((128u + (uint)DecisionBit(block)) << 8)); // s_bitcmp1_b32 s0, bit
            branches.Add((words.Count, edges[block].Taken));
            words.Add(0xBF850000);                             // s_cbranch_scc1 taken
            branches.Add((words.Count, edges[block].Next));
            words.Add(0xBF820000);                             // s_branch next
        }

        var end = words.Count;
        words.AddRange([
            0x7E020200,             // v_mov_b32 v1, s0
            0x7E040201,             // v_mov_b32 v2, s1
            0xE0700004, 0x80020100, // buffer_store_dword v1, off, s[8:11], 4
            0xE0700008, 0x80020200, // buffer_store_dword v2, off, s[8:11], 8
            0xBF810000,             // s_endpgm
        ]);
        foreach (var (word, target) in branches)
        {
            words[word] |= (ushort)((target < 0 ? end : starts[target]) - word - 1);
        }

        return new Gen5ComputeFixture("labelled-flow", [.. words], StoreScalarResourceBase: 8, StoreBackingBytes: 16);
    }

    // The most characters one "while" of the text holds.
    private static int LargestLoop(string text)
    {
        var largest = 0;
        foreach (Match loop in Regex.Matches(text, @"^( *)while \(.*\r?\n\1\{", RegexOptions.Multiline))
        {
            var end = Regex.Match(text[loop.Index..], $@"^{loop.Groups[1].Value}\}}", RegexOptions.Multiline);
            largest = Math.Max(largest, end.Success ? end.Index : text.Length);
        }

        return largest;
    }

    private static Gen5MslShader Compile(Gen5ComputeFixture fixture, Gen5MslCodegenOptions? options)
    {
        var request = Gen5ComputeFixtures.CreateComputeRequest(fixture, localSizeX: 1);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error, options), error);
        return shader;
    }

    private bool SkipWithoutMetalDevice()
    {
        if (MetalNative.IsAvailable) return false;
        Assert.False(
            OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") == "1",
            "The required gate cannot run the labelled control flow tests without a Metal device.");
        output.WriteLine("No Metal device on this host; the labelled control flow device tests skipped.");
        return true;
    }
}
