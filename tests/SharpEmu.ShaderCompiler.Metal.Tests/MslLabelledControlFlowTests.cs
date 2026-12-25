// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text.RegularExpressions;
using Xunit;
using Branch = SharpEmu.ShaderCompiler.Metal.MslLabelledControlFlow.Branch;
using Line = SharpEmu.ShaderCompiler.Metal.MslLabelledControlFlow.Line;
using Options = SharpEmu.ShaderCompiler.Metal.MslLabelledControlFlow.Options;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// MslLabelledControlFlow on graphs alone: the statements it writes are run by a small interpreter, and the blocks they
/// run must be the blocks a walk of the graph visits with the same branch decisions, in the same order.
/// </summary>
public sealed partial class MslLabelledControlFlowTests
{
    private const int Exit = MslLabelledControlFlow.Exit;
    private const int Steps = 400;

    private static readonly Options Returning = new(ReturnsAtExit: true, StepCap: 0, StepReport: string.Empty, SharedStepCounter: null);
    private static readonly Options Joining = Returning with { ReturnsAtExit = false };

    private static Branch Jump(int target) => new(null, target, Exit);

    private static Branch If(int block, int taken, int fallen) => new($"c{block}", taken, fallen);

    // Which way a branch goes the n-th time any branch is decided: the same for the walk and the interpreter.
    private static bool Decide(int seed, int step, int block)
    {
        var value = (uint)(seed * 73856093) ^ (uint)(step * 19349663) ^ (uint)(block * 83492791);
        value ^= value >> 13;
        value *= 0x5BD1E995u;
        return ((value >> 15) & 1u) != 0u;
    }

    private static List<int> Walk(Branch[] blocks, int seed)
    {
        var trace = new List<int>();
        var block = 0;
        while (block != Exit && trace.Count < Steps)
        {
            trace.Add(block);
            var branch = blocks[block];
            block = branch.Condition is null || branch.TrueTarget == branch.FalseTarget || Decide(seed, trace.Count, block)
                ? branch.TrueTarget
                : branch.FalseTarget;
        }

        if (block == Exit)
        {
            // Also when the program ends right after the last step that is looked at.
            trace.Add(Exit);
        }

        return trace;
    }

    private static void AssertSameTraces(Branch[] blocks, Options options, string graph)
    {
        var lines = MslLabelledControlFlow.Build(blocks, options, out var failure);
        Assert.True(lines is not null, $"{graph}: {failure}");
        Assert.Equal(lines.Where(line => line.Block >= 0).Select(line => line.Block).Distinct().Count(), lines.Count(line => line.Block >= 0));
        for (var seed = 1; seed <= 12; seed++)
        {
            var expected = Walk(blocks, seed);
            var actual = new Interpreter(lines, seed).Run();
            Assert.True(expected.SequenceEqual(actual),
                $"{graph} seed={seed}\nexpected {string.Join(' ', expected.Take(60))}\nactual   {string.Join(' ', actual.Take(60))}\n{Text(lines)}");
        }
    }

    private static string Describe(Branch[] blocks) =>
        string.Join("; ", blocks.Select((block, index) => block.Condition is null ? $"{index}->{block.TrueTarget}" : $"{index}->{block.TrueTarget}|{block.FalseTarget}"));

    private static string Text(List<Line> lines) => string.Join('\n', lines.Select(line =>
        new string(' ', line.Indent * 2) + (line.Block >= 0 ? $"B{line.Block}" : line.IsExit ? "return;" : line.Text)));

    private static Branch[] RandomGraph(Random random, int count, int span)
    {
        var blocks = new Branch[count];
        int Target(int block)
        {
            var kind = random.Next(20);
            if (kind == 0)
            {
                return Exit;
            }

            // Mostly ahead and near, as compilers lay code out; span decides how far, and some edges go back.
            var target = kind <= 3 ? block - random.Next(span + 1) : block + 1 + random.Next(random.Next(1, span + 1));
            return target >= count ? Exit : Math.Max(target, 0);
        }

        for (var block = 0; block < count; block++)
        {
            blocks[block] = random.Next(4) == 0
                ? Jump(random.Next(3) == 0 ? Target(block) : block + 1 < count ? block + 1 : Exit)
                : If(block, Target(block), random.Next(3) == 0 ? Target(block) : block + 1 < count ? block + 1 : Exit);
        }

        return blocks;
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void RandomGraphsRunTheSameBlocks(bool returns)
    {
        var random = new Random(20261225);
        for (var graph = 0; graph < 6000; graph++)
        {
            var blocks = RandomGraph(random, random.Next(1, 40), random.Next(1, 12));
            AssertSameTraces(blocks, returns ? Returning : Joining, Describe(blocks));
        }
    }

    // A discard in front of the program's body: block 1 ends the program or goes on where block 0 goes on without it. The
    // structured attempts wrote block 2 twice and gave up, and the program ran from the dispatcher.
    [Fact]
    public void AnEarlyOutBesideAJoinNeedsNoLoopAndNoVariable()
    {
        Branch[] blocks = [If(0, 2, 1), If(1, 3, 2), Jump(Exit), Jump(Exit)];
        AssertSameTraces(blocks, Returning, "early out");
        var text = Text(MslLabelledControlFlow.Build(blocks, Returning, out _)!);
        Assert.DoesNotContain("while (true)", text);
        Assert.DoesNotContain("uint ", text);
    }

    [Fact]
    public void ALoopWithSeveralEntriesAndExitsRunsTheSameBlocks()
    {
        // 1, 2 and 3 form a loop entered at 1 and at 2, left to 4 and to 5.
        Branch[] blocks = [If(0, 1, 2), If(1, 2, 4), If(2, 3, 5), Jump(1), Jump(5), Jump(Exit)];
        AssertSameTraces(blocks, Returning, "irreducible loop");
        AssertSameTraces(blocks, Joining, "irreducible loop, common exit");
    }

    // A thousand early outs, ifs and calls in a row nest no deeper than one of them, and the text stays in proportion.
    [Fact]
    public void LongProgramsStayFlat()
    {
        const int Groups = 1000;
        var blocks = new List<Branch>();
        for (var group = 0; group < Groups; group++)
        {
            var first = blocks.Count;
            var next = first + 5;
            blocks.Add(If(first, first + 2, first + 1));
            blocks.Add(If(first + 1, Groups * 5, first + 2));
            blocks.Add(If(first + 2, first + 4, first + 3));
            blocks.Add(If(first + 3, next, first + 4));
            blocks.Add(Jump(next));
        }

        blocks.Add(Jump(Exit));
        var program = blocks.ToArray();
        AssertSameTraces(program, Joining, "long program");
        var lines = MslLabelledControlFlow.Build(program, Joining, out _)!;
        Assert.True(lines.Max(line => line.Indent) < 50, $"indent {lines.Max(line => line.Indent)}");
        Assert.True(lines.Count < program.Length * 14, $"{lines.Count} lines for {program.Length} blocks");
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void EveryLoopEndsAtItsStepCap(bool returns)
    {
        var options = new Options(returns, StepCap: 7, StepReport: "report();", SharedStepCounter: null);
        var random = new Random(7);
        for (var graph = 0; graph < 1500; graph++)
        {
            var count = random.Next(2, 24);
            var blocks = RandomGraph(random, count, random.Next(1, 8));
            var lines = MslLabelledControlFlow.Build(blocks, options, out var failure);
            Assert.True(lines is not null, failure);
            for (var seed = 1; seed <= 4; seed++)
            {
                // The program runs as the graph does until a cap ends it, and then it reports once and ends.
                var interpreter = new Interpreter(lines, seed) { Limit = 200_000 };
                var actual = interpreter.Run();
                var expected = Walk(blocks, seed);
                Assert.True(interpreter.Reports <= 1, $"{interpreter.Reports} reports: {Describe(blocks)}");
                if (interpreter.Reports == 0)
                {
                    Assert.True(expected.SequenceEqual(actual.Take(expected.Count)), $"{Describe(blocks)}\n{Text(lines)}");
                }
                else
                {
                    Assert.Equal(Exit, actual[^1]);
                    var ran = Math.Min(actual.Count - 1, Steps);
                    Assert.True(expected.Take(ran).SequenceEqual(actual.Take(ran)), $"{Describe(blocks)}\n{Text(lines)}");
                }
            }
        }
    }

    // Runs the lines: blocks are recorded, and a condition "c<n>" is decided as the walk decides it.
    private sealed partial class Interpreter(List<Line> lines, int seed)
    {
        private enum Flow
        {
            Next,
            Break,
            Continue,
            Return,
        }

        private readonly List<int> _trace = [];
        private readonly Dictionary<string, uint> _variables = [];

        public int Limit { get; init; } = Steps;

        public int Reports { get; private set; }

        // The trace is as long as the walk's and the program went on: not an end of the program.
        private bool _cut;

        public List<int> Run()
        {
            var at = 0;
            var flow = RunList(ref at, run: true);
            if (!_cut)
            {
                Assert.True(flow is Flow.Next or Flow.Return, $"left with {flow}");
                Assert.Equal(lines.Count, at);
                _trace.Add(Exit);
            }

            return _trace;
        }

        private string Current(int at) => lines[at].Text ?? string.Empty;

        // Statements up to the closing brace or the end; with run false they are only passed over.
        private Flow RunList(ref int at, bool run)
        {
            var flow = Flow.Next;
            while (at < lines.Count && Current(at) != "}")
            {
                var next = RunStatement(ref at, run && flow == Flow.Next);
                flow = flow == Flow.Next ? next : flow;
            }

            return flow;
        }

        private Flow RunBody(ref int at, bool run)
        {
            Assert.Equal("{", Current(at++));
            var flow = RunList(ref at, run);
            Assert.Equal("}", Current(at++));
            return flow;
        }

        private Flow RunStatement(ref int at, bool run)
        {
            var line = lines[at++];
            if (line.Block >= 0)
            {
                if (run)
                {
                    if (_trace.Count >= Limit)
                    {
                        _cut = true;
                        return Flow.Return;
                    }

                    _trace.Add(line.Block);
                }

                return Flow.Next;
            }

            if (line.IsExit)
            {
                return run ? Flow.Return : Flow.Next;
            }

            var text = line.Text!;
            switch (text)
            {
                case "break;":
                    return run ? Flow.Break : Flow.Next;
                case "continue;":
                    return run ? Flow.Continue : Flow.Next;
                case "report();":
                    Reports += run ? 1 : 0;
                    return Flow.Next;
                case "while (true)":
                {
                    var start = at;
                    var flow = RunBody(ref at, run);
                    while (run && flow is Flow.Next or Flow.Continue)
                    {
                        at = start;
                        flow = RunBody(ref at, run);
                    }

                    return flow == Flow.Return ? Flow.Return : Flow.Next;
                }

                case "do":
                {
                    var flow = RunBody(ref at, run);
                    Assert.Equal("while (false);", Current(at++));
                    // continue would test the condition of the do, not go on with a loop around it.
                    Assert.NotEqual(Flow.Continue, flow);
                    return flow == Flow.Return ? Flow.Return : Flow.Next;
                }
            }

            if (text.StartsWith("if (", StringComparison.Ordinal))
            {
                var holds = run && Holds(text[4..^1]);
                var flow = RunBody(ref at, holds);
                if (at < lines.Count && Current(at) == "else")
                {
                    at++;
                    var other = RunBody(ref at, run && !holds);
                    flow = holds ? flow : other;
                }

                return flow;
            }

            var assignment = Assignment().Match(text);
            Assert.True(assignment.Success, text);
            if (run)
            {
                _variables[assignment.Groups[1].Value] = uint.Parse(assignment.Groups[2].Value, CultureInfo.InvariantCulture);
            }

            return Flow.Next;
        }

        private bool Holds(string condition)
        {
            if (condition.StartsWith("!(", StringComparison.Ordinal))
            {
                return !Holds(condition[2..^1]);
            }

            if (condition[0] == 'c')
            {
                return Decide(seed, _trace.Count, int.Parse(condition.AsSpan(1), CultureInfo.InvariantCulture));
            }

            var test = Comparison().Match(condition);
            Assert.True(test.Success, condition);
            var name = test.Groups[2].Value;
            var value = uint.Parse(test.Groups[4].Value, CultureInfo.InvariantCulture);
            if (test.Groups[1].Length != 0)
            {
                _variables[name]++;
            }

            return test.Groups[3].Value switch
            {
                "==" => _variables[name] == value,
                "<=" => _variables[name] <= value,
                _ => _variables[name] >= value,
            };
        }

        [GeneratedRegex(@"^(?:uint )?(\w+) = (\d+)u;$")]
        private static partial Regex Assignment();

        [GeneratedRegex(@"^(\+\+)?(\w+) (==|<=|>=) (\d+)u$")]
        private static partial Regex Comparison();
    }
}
