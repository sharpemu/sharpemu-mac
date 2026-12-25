// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;

namespace SharpEmu.ShaderCompiler.Metal;

/// <summary>
/// Writes any control-flow graph as nested MSL statements, each block once.
/// </summary>
/// <remarks>
/// The structurizer in Gen5MslTranslator.Structured.cs looks for the shapes if/else and while express directly and gives
/// up on the first edge that is none of them, which used to send the whole program to the PC dispatcher. In that form
/// every block sits in one loop. Metal's front end moves each loop-invariant instruction out of a loop, and for each one
/// it moves it walks everything computed from it, which in such a loop is nearly the whole program: the compile time
/// grows with the square of the program (2.5 MB of MSL 3.9 s, 4.3 MB 16.4 s on an M4; written as below 1.5 s and 3.1 s).
///
/// Here an edge MSL has no statement for becomes a break out of a do { } while (false), or a small number that says where
/// control goes next, tested where the statements in between end. The optimizer resolves those constants, so the compiler
/// sees the program's own graph.
///
/// How it works. Strongly connected components give the loops. A loop entered at several blocks (irreducible flow) gets a
/// node of its own that its entries go through, which picks the block to go on with; only that loop pays for it. In each
/// loop body, and in the program outside of loops, the blocks then form an acyclic graph with inner loops as single
/// nodes. A block with one way in is written where the branch to it is. Every other block is a label: it follows the
/// block that dominates it, in topological order, so all jumps to labels go forward in one flat sequence of items.
/// </remarks>
internal sealed class MslLabelledControlFlow
{
    /// <summary>The target that ends the program.</summary>
    public const int Exit = -1;

    /// <summary>How a block leaves: to <see cref="TrueTarget"/> when <see cref="Condition"/> holds and to
    /// <see cref="FalseTarget"/> otherwise, or always to <see cref="TrueTarget"/> without a condition.</summary>
    internal readonly record struct Branch(string? Condition, int TrueTarget, int FalseTarget);

    /// <summary>One line of the result: a statement, the text of a block (<see cref="Block"/> not negative), or the
    /// code that ends the program (<see cref="IsExit"/>).</summary>
    internal readonly record struct Line(int Indent, string? Text, int Block, bool IsExit);

    /// <param name="ReturnsAtExit">The program can end anywhere (the exit code returns). Otherwise every way out has to
    /// reach the end of the body, whose common epilogue follows.</param>
    /// <param name="StepCap">The most iterations one entry of a loop may take; 0 for no limit.</param>
    /// <param name="StepReport">The statement a loop that reached the cap runs before it ends the program.</param>
    /// <param name="SharedStepCounter">One counter for all loops, declared by the caller; null gives each its own.</param>
    internal readonly record struct Options(bool ReturnsAtExit, int StepCap, string StepReport, string? SharedStepCounter);

    // Beyond this nesting an arm no longer ends by falling out of its if: it jumps, and what follows stays flat.
    private const int NestLimit = 40;

    // Metal's front end refuses brackets nested deeper than 256.
    private const int MaxIndent = 110;
    private const int MaxPasses = 64;

    private readonly struct Edge(string? condition, int target, int selector, int value)
    {
        public readonly string? Condition = condition;
        public readonly int Target = target;

        // The entry node (irreducible loops) this edge goes through and the way on it picks there; -1 for none.
        public readonly int Selector = selector;
        public readonly int Value = value;
    }

    private sealed class Loop(int header, Loop? parent)
    {
        public readonly int Header = header;
        public readonly Loop? Parent = parent;
        public readonly Leaving Leaving = new();
    }

    // What the passes found out about leaving a loop or a do/while (false): the targets that need a statement after it,
    // by number, and whether it is also left to just go on.
    private sealed class Leaving
    {
        public readonly List<int> Targets = [];
        public bool GoesOn;

        public bool NeedsVariable => Targets.Count > 1 || (Targets.Count == 1 && GoesOn);
    }

    private enum StatementKind
    {
        Block,
        Loop,
        If,
        Jump,
    }

    private sealed class Statement
    {
        public StatementKind Kind;
        public int Block;
        public Loop? Loop;
        public Sequence? Body;
        public string Condition = string.Empty;
        public Edge Edge;
    }

    private sealed class Item(int node, int id)
    {
        public readonly int Node = node;
        public readonly int Id = id;
        public readonly List<Statement> Statements = [];
        public readonly Leaving Leaving = new();

        // Written inside do { } while (false), because something in its middle goes to its end.
        public bool Wrapped;
    }

    // Items that follow each other. Control falls from one to the next; a jump over some of them sets a number the
    // skipped ones test.
    private sealed class Sequence(int id)
    {
        public readonly int Id = id;
        public readonly List<Item> Items = [];
        public readonly Dictionary<int, int> IndexByNode = [];
        public readonly HashSet<(int From, int To)> Skips = [];

        // The answers of SkipGroup for each item, made from the first GroupedSkips skips.
        public int GroupedSkips;
        public int[] SkipFirsts = [];
        public bool[] SkipGuarded = [];

        public Item Add(int node, int id)
        {
            var item = new Item(node, id);
            if (Items.Count != 0)
            {
                IndexByNode.Add(node, Items.Count);
            }

            Items.Add(item);
            return item;
        }
    }

    // Where a statement sits: in an item of a sequence, or in the body of a loop.
    private sealed class Frame
    {
        public Frame? Parent;
        public Sequence? Sequence;
        public int Index;
        public Loop? Loop;

        // Falling off the end of the sequence is falling off the end of the statement list it sits in.
        public bool TailInParent = true;
    }

    private enum JumpKind
    {
        Fall,
        Break,
        Continue,
        Exit,
    }

    private readonly record struct Jump(JumpKind Kind, List<string>? Assignments, int Header = -1);

    private readonly Options _options;
    private readonly List<List<Edge>> _edges = [];
    private readonly int _blockCount;
    private readonly int _root;

    private List<Loop?> _loopOf = [];
    private readonly Dictionary<int, Loop> _loops = [];

    // The acyclic graph each edge belongs to, by the node it goes to: how many edges, the immediate dominator, the labels
    // each node is followed by and the size of what it dominates.
    private int[] _incoming = [];
    private int[] _dominator = [];
    private int[] _weight = [];
    private List<int>?[] _labels = [];
    private bool[] _isLabel = [];

    private int _nextId;
    private bool _changed;
    private string? _failure;

    private MslLabelledControlFlow(IReadOnlyList<Branch> blocks, Options options)
    {
        _options = options;
        _blockCount = blocks.Count;
        _root = blocks.Count;
        foreach (var block in blocks)
        {
            _edges.Add(block.Condition is null || block.TrueTarget == block.FalseTarget
                ? [new Edge(null, block.TrueTarget, -1, 0)]
                : [new Edge(block.Condition, block.TrueTarget, -1, 0), new Edge(null, block.FalseTarget, -1, 0)]);
        }

        // The way in, so that a loop at the first block is entered like any other.
        _edges.Add([new Edge(null, 0, -1, 0)]);
    }

    /// <summary>The statements of the program, or null with the reason when it would nest too deep.</summary>
    public static List<Line>? Build(IReadOnlyList<Branch> blocks, Options options, out string? failure)
    {
        failure = null;
        if (blocks.Count == 0)
        {
            return [];
        }

        var flow = new MslLabelledControlFlow(blocks, options);
        var lines = flow.Build();
        failure = flow._failure;
        return failure is null ? lines : null;
    }

    private List<Line> Build()
    {
        FindLoops();
        FindLabels();
        var program = BuildSequence(_root, null, 0);

        // What a construct needs - a wrapper, a variable, a guard - is known once everything in it is written. Each pass
        // only adds to that, so the passes end, and the last one wrote the text with all of it known.
        for (var pass = 0; pass < MaxPasses && _failure is null; pass++)
        {
            _changed = false;
            var lines = new List<Line>();
            for (var node = _root + 1; node < _edges.Count; node++)
            {
                Write(lines, 1, $"uint {EntryVariable(node)} = 0u;");
            }

            WriteSequence(lines, program, null, true, 1);
            if (!_changed)
            {
                return lines;
            }
        }

        _failure ??= "the control flow did not settle";
        return [];
    }

    private static string Number(int value) => value.ToString(CultureInfo.InvariantCulture) + "u";

    private static string EntryVariable(int node) => "sharpemu_entry_" + node.ToString(CultureInfo.InvariantCulture);

    private static string LeaveVariable(string construct) => "sharpemu_leave_" + construct;

    private static string LeaveVariable(Loop loop) => LeaveVariable("loop_" + loop.Header.ToString(CultureInfo.InvariantCulture));

    private static string LeaveVariable(Item item) => LeaveVariable(item.Id.ToString(CultureInfo.InvariantCulture));

    // ---- loops ----

    // Loops from the outside in: the strongly connected components of the graph, then those of each component without its
    // header, and so on. Each component gets one header; one entered at several nodes gets a new node for it.
    private void FindLoops()
    {
        var reachable = Reachable();
        var predecessors = new List<List<int>>();
        for (var node = 0; node < _edges.Count; node++)
        {
            predecessors.Add([]);
        }

        foreach (var node in reachable)
        {
            foreach (var edge in _edges[node])
            {
                if (edge.Target != Exit)
                {
                    predecessors[edge.Target].Add(node);
                }
            }
        }

        _loopOf = [.. Enumerable.Repeat<Loop?>(null, _edges.Count)];
        var region = new List<int>(Enumerable.Repeat(0, _edges.Count));
        var nextRegion = 0;
        var pending = new Stack<(List<int> Nodes, Loop? Parent)>();
        pending.Push((reachable, null));
        while (pending.Count != 0)
        {
            var (nodes, parent) = pending.Pop();
            var id = ++nextRegion;
            foreach (var node in nodes)
            {
                region[node] = id;
            }

            foreach (var component in Components(nodes, region, id))
            {
                if (component.Count == 1 && !_edges[component[0]].Exists(edge => edge.Target == component[0]))
                {
                    continue;
                }

                var inside = new HashSet<int>(component);
                var entries = component.Where(node => predecessors[node].Exists(source => !inside.Contains(source))).Order().ToList();
                var header = entries[0];
                if (entries.Count > 1)
                {
                    header = _edges.Count;
                    _edges.Add([.. entries.Select((entry, index) => new Edge(
                        index < entries.Count - 1 ? $"{EntryVariable(header)} == {Number(index)}" : null, entry, -1, 0))]);
                    _loopOf.Add(null);
                    region.Add(0);
                    var sources = new List<int>();
                    for (var index = 0; index < entries.Count; index++)
                    {
                        sources.AddRange(predecessors[entries[index]]);
                    }

                    foreach (var source in sources.Distinct())
                    {
                        var edges = _edges[source];
                        for (var way = 0; way < edges.Count; way++)
                        {
                            if (entries.IndexOf(edges[way].Target) is var index and >= 0)
                            {
                                edges[way] = new Edge(edges[way].Condition, header, header, index);
                            }
                        }
                    }

                    predecessors.Add(sources);
                    foreach (var entry in entries)
                    {
                        predecessors[entry] = [header];
                    }

                    component.Add(header);
                }

                var loop = new Loop(header, parent);
                _loops.Add(header, loop);
                foreach (var node in component)
                {
                    _loopOf[node] = loop;
                }

                component.Remove(header);
                pending.Push((component, loop));
            }
        }
    }

    private List<int> Reachable()
    {
        var seen = new bool[_edges.Count];
        var order = new List<int> { _root };
        seen[_root] = true;
        for (var at = 0; at < order.Count; at++)
        {
            foreach (var edge in _edges[order[at]])
            {
                if (edge.Target != Exit && !seen[edge.Target])
                {
                    seen[edge.Target] = true;
                    order.Add(edge.Target);
                }
            }
        }

        return order;
    }

    // Tarjan's strongly connected components of the nodes of one region, without recursion.
    private List<List<int>> Components(List<int> nodes, List<int> region, int id)
    {
        var components = new List<List<int>>();
        var index = new Dictionary<int, int>(nodes.Count);
        var low = new Dictionary<int, int>(nodes.Count);
        var open = new HashSet<int>();
        var stack = new Stack<int>();
        var walk = new Stack<(int Node, int Next)>();
        foreach (var start in nodes)
        {
            if (index.ContainsKey(start))
            {
                continue;
            }

            walk.Push((start, 0));
            while (walk.Count != 0)
            {
                var (node, next) = walk.Pop();
                if (next == 0)
                {
                    index[node] = low[node] = index.Count;
                    stack.Push(node);
                    open.Add(node);
                }
                else
                {
                    var child = _edges[node][next - 1].Target;
                    low[node] = Math.Min(low[node], open.Contains(child) ? low[child] : low[node]);
                }

                var edges = _edges[node];
                var descended = false;
                while (next < edges.Count)
                {
                    var target = edges[next++].Target;
                    if (target == Exit || region[target] != id)
                    {
                        continue;
                    }

                    if (!index.TryGetValue(target, out var seen))
                    {
                        walk.Push((node, next));
                        walk.Push((target, 0));
                        descended = true;
                        break;
                    }

                    if (open.Contains(target))
                    {
                        low[node] = Math.Min(low[node], seen);
                    }
                }

                if (descended || low[node] != index[node])
                {
                    continue;
                }

                var component = new List<int>();
                int member;
                do
                {
                    member = stack.Pop();
                    open.Remove(member);
                    component.Add(member);
                }
                while (member != node);
                components.Add(component);
            }
        }

        return components;
    }

    // ---- labels ----

    // The node that stands for a node in the acyclic graph of a region: itself, or the header of the loop directly in the
    // region that holds it.
    private int NodeIn(int node, Loop? region)
    {
        var loop = _loopOf[node];
        if (loop == region)
        {
            return node;
        }

        while (loop!.Parent != region)
        {
            loop = loop.Parent;
        }

        return loop.Header;
    }

    private bool IsInnerLoop(int node, Loop? region) => _loops.TryGetValue(node, out var loop) && loop != region;

    // The region whose acyclic graph an edge belongs to, or false for one back to the header of a loop around its source.
    private bool TryGetRegion(int source, int target, out Loop? region)
    {
        region = _loopOf[target];
        if (region is null || region.Header != target)
        {
            return true;
        }

        for (var loop = _loopOf[source]; loop is not null; loop = loop.Parent)
        {
            if (loop == region)
            {
                return false;
            }
        }

        region = region.Parent;
        return true;
    }

    private void FindLabels()
    {
        var count = _edges.Count;
        _incoming = new int[count];
        _dominator = new int[count];
        _weight = new int[count];
        _labels = new List<int>?[count];
        _isLabel = new bool[count];
        Array.Fill(_dominator, -1);
        var sources = new List<int>?[count];
        var targets = new List<int>?[count];
        var regionRoots = new List<(int Root, Loop? Region)> { (_root, null) };
        regionRoots.AddRange(_loops.Values.Select(loop => (loop.Header, (Loop?)loop)));
        var reachable = Reachable();
        foreach (var node in reachable)
        {
            foreach (var edge in _edges[node])
            {
                if (edge.Target != Exit && TryGetRegion(node, edge.Target, out var region))
                {
                    var source = NodeIn(node, region);
                    _incoming[edge.Target]++;
                    (sources[edge.Target] ??= []).Add(source);
                    // A loop header is a node of two graphs, its own loop's and the one the loop sits in.
                    var from = IsInnerLoop(source, region) ? ~source : source;
                    (targets[source] ??= []).Add(from < 0 ? ~edge.Target : edge.Target);
                }
            }
        }

        // Inner loops before the graphs that hold them as one node, for the weights.
        regionRoots.Sort((left, right) => Depth(right.Region).CompareTo(Depth(left.Region)));
        var position = new int[count];
        var loopWeight = new int[count];
        foreach (var (root, region) in regionRoots)
        {
            var order = TopologicalOrder(root, region, targets);
            for (var at = 0; at < order.Count; at++)
            {
                position[order[at]] = at;
            }

            for (var at = 1; at < order.Count; at++)
            {
                var node = order[at];
                var dominator = -1;
                foreach (var source in sources[node]!)
                {
                    dominator = dominator < 0 ? source : Common(dominator, source, position);
                }

                // The walk above reads the dominators of nodes earlier in this graph; a header's own is that of the outer
                // graph, set after its loop's graph was done, so the root of this graph ends the walk.
                _dominator[node] = dominator;
                if (_incoming[node] > 1 || IsInnerLoop(dominator, region))
                {
                    _isLabel[node] = true;
                    (_labels[dominator] ??= []).Add(node);
                }
            }

            var weights = new Dictionary<int, int>(order.Count);
            for (var at = order.Count - 1; at >= 0; at--)
            {
                var node = order[at];
                var weight = weights.GetValueOrDefault(node) + (IsInnerLoop(node, region) ? loopWeight[node] : 1);
                weights[node] = weight;
                if (at == 0)
                {
                    loopWeight[root] = weight;
                }
                else
                {
                    _weight[node] = weight;
                    weights[_dominator[node]] = weights.GetValueOrDefault(_dominator[node]) + weight;
                }
            }

            // This graph's root is a plain node in it, with its own labels; the loop as a node of the outer graph has
            // others. They are kept apart by taking the loop's now.
            if (region is not null)
            {
                _loopLabels[root] = _labels[root];
                _labels[root] = null;
            }
        }
    }

    // The labels that follow a loop's header inside the loop; _labels has those that follow the whole loop.
    private readonly Dictionary<int, List<int>?> _loopLabels = [];

    private static int Depth(Loop? loop)
    {
        var depth = 0;
        for (; loop is not null; loop = loop.Parent)
        {
            depth++;
        }

        return depth;
    }

    private int Common(int left, int right, int[] position)
    {
        while (left != right)
        {
            if (position[left] > position[right])
            {
                left = _dominator[left];
            }
            else
            {
                right = _dominator[right];
            }
        }

        return left;
    }

    // Reverse postorder of a region's acyclic graph; where the graph leaves a choice, blocks keep their program order.
    private List<int> TopologicalOrder(int root, Loop? region, List<int>?[] targets)
    {
        List<int> Successors(int node)
        {
            var inner = IsInnerLoop(node, region);
            return targets[node] is not { } all
                ? []
                : [.. all.Where(target => target < 0 == inner).Select(target => target < 0 ? ~target : target).Distinct().OrderDescending()];
        }

        var order = new List<int>();
        var seen = new HashSet<int> { root };
        var walk = new Stack<(int Node, List<int> Targets, int Next)>();
        walk.Push((root, Successors(root), 0));
        while (walk.Count != 0)
        {
            var (node, next, at) = walk.Pop();
            if (at == next.Count)
            {
                order.Add(node);
                continue;
            }

            walk.Push((node, next, at + 1));
            if (seen.Add(next[at]))
            {
                walk.Push((next[at], Successors(next[at]), 0));
            }
        }

        order.Reverse();
        return order;
    }

    // ---- statements ----

    // The items from a node on: the node and what it goes on to with no other way in, then the labels they dominate.
    private Sequence BuildSequence(int start, Loop? region, int depth)
    {
        var sequence = new Sequence(_nextId++);
        if (depth > MaxIndent)
        {
            _failure ??= $"control flow nested over {MaxIndent} deep";
            return sequence;
        }

        var pending = new Stack<int>();
        var node = start;
        var item = sequence.Add(node, _nextId++);
        while (true)
        {
            var inner = IsInnerLoop(node, region);
            var labels = !inner && _loops.ContainsKey(node) ? _loopLabels[node] : _labels[node];
            for (var index = (labels?.Count ?? 0) - 1; index >= 0; index--)
            {
                pending.Push(labels![index]);
            }

            var follows = -1;
            if (inner)
            {
                var loop = _loops[node];
                item.Statements.Add(new Statement
                {
                    Kind = StatementKind.Loop,
                    Loop = loop,
                    Body = BuildSequence(node, loop, depth + 1),
                });
            }
            else
            {
                if (node < _blockCount)
                {
                    item.Statements.Add(new Statement { Kind = StatementKind.Block, Block = node });
                }

                var edges = _edges[node];
                var last = edges[^1];
                for (var way = 0; way < edges.Count - 1; way++)
                {
                    var taken = edges[way];
                    var condition = taken.Condition!;
                    if (edges.Count == 2 && IsInline(node, taken, region) &&
                        (!IsInline(node, last, region) || _weight[last.Target] < _weight[taken.Target]))
                    {
                        // The larger side goes on in this item, so nesting grows only with the smaller one.
                        (taken, last) = (last, taken);
                        condition = $"!({condition})";
                    }

                    item.Statements.Add(new Statement
                    {
                        Kind = StatementKind.If,
                        Condition = condition,
                        Body = IsInline(node, taken, region) ? BuildSequence(taken.Target, region, depth + 1) : JumpSequence(taken),
                    });
                }

                if (IsInline(node, last, region))
                {
                    follows = last.Target;
                }
                else
                {
                    item.Statements.Add(new Statement { Kind = StatementKind.Jump, Edge = last });
                }
            }

            if (follows < 0)
            {
                if (pending.Count == 0)
                {
                    return sequence;
                }

                follows = pending.Pop();
                item = sequence.Add(follows, _nextId++);
            }

            node = follows;
        }
    }

    private bool IsInline(int source, Edge edge, Loop? region) =>
        edge.Target != Exit && edge.Selector < 0 && TryGetRegion(source, edge.Target, out var target) && target == region && !_isLabel[edge.Target];

    private Sequence JumpSequence(Edge edge)
    {
        var sequence = new Sequence(_nextId++);
        sequence.Add(-2, _nextId++).Statements.Add(new Statement { Kind = StatementKind.Jump, Edge = edge });
        return sequence;
    }

    // ---- text ----

    private static void Write(List<Line> lines, int indent, string text) => lines.Add(new Line(indent, text, -1, false));

    // Writes a sequence; true when control can reach its end.
    private bool WriteSequence(List<Line> lines, Sequence sequence, Frame? parent, bool tailInParent, int indent)
    {
        if (indent > MaxIndent)
        {
            _failure ??= $"control flow nested over {MaxIndent} deep";
            return false;
        }

        var fell = false;
        for (var index = 0; index < sequence.Items.Count && _failure is null; index++)
        {
            var item = sequence.Items[index];
            var frame = new Frame { Parent = parent, Sequence = sequence, Index = index, TailInParent = tailInParent };
            var (first, guarded) = SkipGroup(sequence, index);
            if (first == index)
            {
                Write(lines, indent, $"uint {SkipVariable(sequence, first)} = 0u;");
            }

            var inner = indent;
            if (guarded)
            {
                Write(lines, indent, $"if ({SkipVariable(sequence, first)} <= {Number(index)})");
                Write(lines, indent, "{");
                inner++;
            }

            fell = item.Wrapped
                ? WriteWrapped(lines, item, frame, inner)
                : WriteStatements(lines, item.Statements, 0, frame, inner);
            if (guarded)
            {
                Write(lines, indent, "}");
            }
        }

        return fell || sequence.Skips.Any(skip => skip.To == sequence.Items.Count);
    }

    private bool WriteWrapped(List<Line> lines, Item item, Frame frame, int indent)
    {
        if (item.Leaving.NeedsVariable)
        {
            Write(lines, indent, $"uint {LeaveVariable(item)} = 0u;");
        }

        Write(lines, indent, "do");
        Write(lines, indent, "{");
        if (WriteStatements(lines, item.Statements, 0, frame, indent + 1))
        {
            NoteGoesOn(item.Leaving);
        }

        Write(lines, indent, "}");
        Write(lines, indent, "while (false);");
        // The jumps that leave the item altogether go on from here, outside of the wrapper.
        WriteLeaving(lines, item.Leaving, LeaveVariable(item), target => Resolve(target, frame.Parent, frame.TailInParent), indent);
        return item.Leaving.GoesOn;
    }

    private void WriteLeaving(List<Line> lines, Leaving leaving, string variable, Func<int, Jump> resolve, int indent)
    {
        for (var index = 0; index < leaving.Targets.Count; index++)
        {
            var jump = resolve(leaving.Targets[index]);
            if (!leaving.NeedsVariable)
            {
                WriteJump(lines, jump, resolve, indent);
                continue;
            }

            Write(lines, indent, $"if ({variable} == {Number(index + 1)})");
            Write(lines, indent, "{");
            WriteJump(lines, jump, resolve, indent + 1);
            Write(lines, indent, "}");
        }
    }

    // Writes the statements of an item from one on; true when control can reach the end of the item.
    private bool WriteStatements(List<Line> lines, List<Statement> statements, int from, Frame frame, int indent)
    {
        for (var at = from; at < statements.Count && _failure is null; at++)
        {
            var statement = statements[at];
            switch (statement.Kind)
            {
                case StatementKind.Block:
                    lines.Add(new Line(indent, null, statement.Block, false));
                    break;
                case StatementKind.Loop:
                    return WriteLoop(lines, statement, frame, indent);
                case StatementKind.Jump:
                    if (statement.Edge.Selector >= 0)
                    {
                        Write(lines, indent, $"{EntryVariable(statement.Edge.Selector)} = {Number(statement.Edge.Value)};");
                    }

                    var jump = Resolve(statement.Edge.Target, frame, tail: true);
                    WriteJump(lines, jump, target => Resolve(target, frame, tail: true), indent);
                    return jump.Kind == JumpKind.Fall;
                default:
                    var taken = new List<Line>();
                    var takenFell = WriteSequence(taken, statement.Body!, frame, indent < NestLimit, indent + 1);
                    if (!takenFell)
                    {
                        Write(lines, indent, $"if ({statement.Condition})");
                        Write(lines, indent, "{");
                        lines.AddRange(taken);
                        Write(lines, indent, "}");
                        break;
                    }

                    // The taken side ends at the end of the item, so the rest of the item is the other side.
                    var rest = new List<Line>();
                    WriteStatements(rest, statements, at + 1, frame, indent + 1);
                    if (taken.Count != 0)
                    {
                        Write(lines, indent, $"if ({statement.Condition})");
                        Write(lines, indent, "{");
                        lines.AddRange(taken);
                        Write(lines, indent, "}");
                    }

                    if (rest.Count != 0)
                    {
                        Write(lines, indent, taken.Count != 0 ? "else" : $"if ({Negate(statement.Condition)})");
                        Write(lines, indent, "{");
                        lines.AddRange(rest);
                        Write(lines, indent, "}");
                    }

                    return true;
            }
        }

        return true;
    }

    private static string Negate(string condition) => $"!({condition})";

    private bool WriteLoop(List<Line> lines, Statement statement, Frame frame, int indent)
    {
        var loop = statement.Loop!;
        if (loop.Leaving.NeedsVariable)
        {
            Write(lines, indent, $"uint {LeaveVariable(loop)} = 0u;");
        }

        if (_options.StepCap > 0 && _options.SharedStepCounter is null)
        {
            Write(lines, indent, $"uint {StepCounter(loop.Header)} = 0u;");
        }

        Write(lines, indent, "while (true)");
        Write(lines, indent, "{");
        var body = new Frame { Parent = frame, Loop = loop };
        if (WriteSequence(lines, statement.Body!, body, true, indent + 1))
        {
            WriteStep(lines, loop.Header, Resolve(Exit, body, tail: false), indent + 1);
        }

        Write(lines, indent, "}");
        WriteLeaving(lines, loop.Leaving, LeaveVariable(loop), target => Resolve(target, frame, tail: true), indent);
        return loop.Leaving.GoesOn;
    }

    private string StepCounter(int header) =>
        _options.SharedStepCounter ?? "sharpemu_loop_steps_" + header.ToString(CultureInfo.InvariantCulture);

    // Every iteration counts against the cap that ends a loop no exit condition ends.
    private void WriteStep(List<Line> lines, int header, Jump exit, int indent)
    {
        if (_options.StepCap <= 0)
        {
            return;
        }

        Write(lines, indent, $"if (++{StepCounter(header)} >= {Number(_options.StepCap)})");
        Write(lines, indent, "{");
        Write(lines, indent + 1, _options.StepReport);
        WriteJump(lines, exit, null, indent + 1);
        Write(lines, indent, "}");
    }

    // resolve finds the way to another target from where the jump stands: a continue may have to end the program instead.
    private void WriteJump(List<Line> lines, Jump jump, Func<int, Jump>? resolve, int indent)
    {
        foreach (var assignment in jump.Assignments ?? [])
        {
            Write(lines, indent, assignment);
        }

        switch (jump.Kind)
        {
            case JumpKind.Break:
                Write(lines, indent, "break;");
                break;
            case JumpKind.Continue:
                var exit = _options.StepCap > 0 ? resolve!(Exit) : default;
                WriteStep(lines, jump.Header, exit, indent);
                if (_options.StepCap > 0 && exit.Kind == JumpKind.Fall)
                {
                    // The capped loop ends by falling off here.
                    Write(lines, indent, "else");
                    Write(lines, indent, "{");
                    Write(lines, indent + 1, "continue;");
                    Write(lines, indent, "}");
                    break;
                }

                Write(lines, indent, "continue;");
                break;
            case JumpKind.Exit:
                lines.Add(new Line(indent, null, -1, true));
                break;
        }
    }

    // ---- jumps ----

    // The statements that take control from a place in frame to a target. tail: nothing follows in the item (or the loop
    // body), so falling off is a way to its end.
    private Jump Resolve(int target, Frame? frame, bool tail)
    {
        if (target == Exit && _options.ReturnsAtExit)
        {
            return new Jump(tail && EndsProgram(frame) ? JumpKind.Fall : JumpKind.Exit, null);
        }

        if (frame is null)
        {
            // The end of the outermost sequence, where only the program's exit is left to go to.
            return new Jump(JumpKind.Fall, null);
        }

        return frame.Loop is { } loop ? ResolveInLoop(target, frame, loop, tail) : ResolveInItem(target, frame, tail);
    }

    private static bool EndsProgram(Frame? frame)
    {
        for (; frame is not null; frame = frame.Parent)
        {
            if (frame.Sequence is null || frame.Index != frame.Sequence.Items.Count - 1 || !frame.TailInParent)
            {
                return false;
            }
        }

        return true;
    }

    private Jump ResolveInLoop(int target, Frame frame, Loop loop, bool tail)
    {
        if (target == loop.Header)
        {
            return new Jump(tail ? JumpKind.Fall : JumpKind.Continue, null, loop.Header);
        }

        // A loop is the last statement of its item.
        var outer = Resolve(target, frame.Parent, tail: true);
        if (outer.Kind == JumpKind.Exit)
        {
            return outer;
        }

        if (outer.Kind == JumpKind.Fall)
        {
            NoteGoesOn(loop.Leaving);
            return outer with { Kind = JumpKind.Break };
        }

        return new Jump(JumpKind.Break, LeaveTo(target, loop.Leaving, LeaveVariable(loop)));
    }

    private Jump ResolveInItem(int target, Frame frame, bool tail)
    {
        var sequence = frame.Sequence!;
        var item = sequence.Items[frame.Index];
        if (sequence.IndexByNode.TryGetValue(target, out var index))
        {
            return LeaveItem(item, tail, SkipTo(sequence, frame.Index, index, null));
        }

        if (!item.Wrapped && !tail && frame.Parent is not null)
        {
            return Resolve(target, frame.Parent, tail: false);
        }

        var outer = Resolve(target, frame.Parent, frame.TailInParent);
        if (outer.Kind == JumpKind.Fall)
        {
            return LeaveItem(item, tail, SkipTo(sequence, frame.Index, sequence.Items.Count, outer.Assignments));
        }

        if (!item.Wrapped || outer.Kind == JumpKind.Exit)
        {
            return outer;
        }

        return new Jump(tail ? JumpKind.Fall : JumpKind.Break, LeaveTo(target, item.Leaving, LeaveVariable(item)));
    }

    // To the end of the item, where the next one follows: by falling off, or out of the item's do/while (false).
    private Jump LeaveItem(Item item, bool tail, List<string>? assignments)
    {
        if (tail)
        {
            return new Jump(JumpKind.Fall, assignments);
        }

        if (!item.Wrapped)
        {
            item.Wrapped = true;
            _changed = true;
        }

        NoteGoesOn(item.Leaving);
        return new Jump(JumpKind.Break, assignments);
    }

    private void NoteGoesOn(Leaving leaving)
    {
        _changed |= !leaving.GoesOn;
        leaving.GoesOn = true;
    }

    private List<string>? LeaveTo(int target, Leaving leaving, string variable)
    {
        var index = leaving.Targets.IndexOf(target);
        if (index < 0)
        {
            index = leaving.Targets.Count;
            leaving.Targets.Add(target);
            _changed = true;
        }

        return leaving.NeedsVariable ? [$"{variable} = {Number(index + 1)};"] : null;
    }

    // ---- skipped items ----

    private List<string>? SkipTo(Sequence sequence, int from, int to, List<string>? assignments)
    {
        if (to == from + 1)
        {
            return assignments;
        }

        _changed |= sequence.Skips.Add((from, to));
        var (first, _) = SkipGroup(sequence, from);
        return [.. assignments ?? [], $"{SkipVariable(sequence, first)} = {Number(to)};"];
    }

    private static string SkipVariable(Sequence sequence, int first) =>
        $"sharpemu_skip_{sequence.Id.ToString(CultureInfo.InvariantCulture)}_{first.ToString(CultureInfo.InvariantCulture)}";

    // Skips are only ever added, so their number tells whether the groups are still right.
    private static void GroupSkips(Sequence sequence)
    {
        var count = sequence.Items.Count;
        var firsts = new int[count];
        var guarded = new bool[count];
        Array.Fill(firsts, -1);
        // Sorted by where they start, skips that overlap follow each other; passed is where the last guarded item ends.
        int first = -1, end = 0, passed = 0;
        foreach (var (from, to) in sequence.Skips.Order())
        {
            if (from >= end)
            {
                first = from;
            }

            for (var index = Math.Max(from, end); index < to; index++)
            {
                firsts[index] = first;
            }

            for (var index = Math.Max(from + 1, passed); index < to; index++)
            {
                guarded[index] = true;
            }

            end = Math.Max(end, to);
            passed = Math.Max(passed, to);
        }

        sequence.SkipFirsts = firsts;
        sequence.SkipGuarded = guarded;
        sequence.GroupedSkips = sequence.Skips.Count;
    }

    // The first item of the run of overlapping skips an item is in, whose variable they share (-1 when it is in none),
    // and whether a skip passes over the item.
    private static (int First, bool Guarded) SkipGroup(Sequence sequence, int index)
    {
        if (sequence.Skips.Count == 0)
        {
            return (-1, false);
        }

        if (sequence.GroupedSkips != sequence.Skips.Count)
        {
            GroupSkips(sequence);
        }

        return (sequence.SkipFirsts[index], sequence.SkipGuarded[index]);
    }
}
