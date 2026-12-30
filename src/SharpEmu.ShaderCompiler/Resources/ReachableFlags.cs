// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

/// <summary>
/// What any value a value depends on (itself included) has, as flags, for every value of a graph that does not change while
/// one instance answers. The planner asks such questions of every dword of every handle, and one walk of the graph per
/// question was most of a large program's planning time and of what it allocated. Here a value is visited once: values that
/// depend on each other (a strongly connected component, a loop's phis and what they are made of) share one answer, and a
/// component's answer is its own values' flags and those of the components it leads to (Tarjan's algorithm, which completes
/// them in that order). <paramref name="ofComponent"/> maps the flags the values of one component have among themselves to
/// what they count for; null counts them as they are.
/// </summary>
internal sealed class ReachableFlags(
    Func<ScalarValue, ScalarValue[]> dependencies, Func<ScalarValue, uint> flagsOf, Func<uint, uint>? ofComponent = null)
{
    private struct Node
    {
        // The lowest node met from here that is still open.
        public int Low;
        public uint Own;

        // While open: the flags of the completed components it leads to. Complete: the answer.
        public uint Reached;
        public bool Complete;
    }

    private struct Frame
    {
        public int Node;
        public ScalarValue[] Dependencies;
        public int Next;
    }

    private readonly Dictionary<ScalarValue, int> _numbers = [];
    private Node[] _nodes = new Node[64];
    private readonly Stack<int> _open = new();
    private Frame[] _frames = new Frame[32];

    /// <summary>How many values were visited, each once.</summary>
    internal int Visited => _numbers.Count;

    public uint Of(ScalarValue value)
    {
        if (!_numbers.TryGetValue(value, out var number))
        {
            number = Visit(value);
        }

        return _nodes[number].Reached;
    }

    private int Visit(ScalarValue root)
    {
        var depth = 0;
        var rootNumber = Enter(root, ref depth);
        while (depth != 0)
        {
            ref var frame = ref _frames[depth - 1];
            if (frame.Next < frame.Dependencies.Length)
            {
                var dependency = frame.Dependencies[frame.Next++];
                var from = frame.Node;
                if (!_numbers.TryGetValue(dependency, out var number))
                {
                    // Its result is folded in when its frame is left.
                    Enter(dependency, ref depth);
                }
                else if (_nodes[number].Complete)
                {
                    _nodes[from].Reached |= _nodes[number].Reached;
                }
                else
                {
                    _nodes[from].Low = Math.Min(_nodes[from].Low, number);
                }

                continue;
            }

            var left = frame.Node;
            frame.Dependencies = null!;
            depth--;
            if (_nodes[left].Low == left)
            {
                Complete(left);
            }

            if (depth != 0)
            {
                ref var parent = ref _nodes[_frames[depth - 1].Node];
                if (_nodes[left].Complete)
                {
                    parent.Reached |= _nodes[left].Reached;
                }
                else
                {
                    parent.Low = Math.Min(parent.Low, _nodes[left].Low);
                }
            }
        }

        return rootNumber;
    }

    private int Enter(ScalarValue value, ref int depth)
    {
        var number = _numbers.Count;
        _numbers.Add(value, number);
        if (number == _nodes.Length)
        {
            Array.Resize(ref _nodes, number * 2);
        }

        _nodes[number] = new Node { Low = number, Own = flagsOf(value) };
        _open.Push(number);
        if (depth == _frames.Length)
        {
            Array.Resize(ref _frames, depth * 2);
        }

        _frames[depth++] = new Frame { Node = number, Dependencies = dependencies(value) };
        return number;
    }

    // The open nodes from first up are one component: every one of them gets its answer.
    private void Complete(int first)
    {
        uint own = 0, reached = 0;
        foreach (var number in _open)
        {
            own |= _nodes[number].Own;
            reached |= _nodes[number].Reached;
            if (number == first)
            {
                break;
            }
        }

        var answer = reached | (ofComponent is null ? own : ofComponent(own));
        int closed;
        do
        {
            closed = _open.Pop();
            ref var node = ref _nodes[closed];
            node.Reached = answer;
            node.Complete = true;
        }
        while (closed != first);
    }
}
