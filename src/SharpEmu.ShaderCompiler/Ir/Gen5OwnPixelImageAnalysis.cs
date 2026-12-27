// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Ir;

// The images a pixel program only loads from and stores to at its own pixel: every access is an IMAGE_LOAD* or
// IMAGE_STORE* (no sample, gather or atomic) whose x and y address are the fragment's pixel, taken from its position
// input. A deferred decal pass that edits a packed G-buffer, or a face bake that blends layer after layer into one
// image, reads what an earlier draw stored to the same pixel. A host can order such accesses per pixel inside a
// render pass (Metal's raster order groups, MSL 5.2.1.2), where a tile-based GPU cannot make fragment stores visible
// to a later draw's fragments any other way than by ending the pass (RenderRecorder.FragmentImageReads).
//
// The address must be V_CVT_{U32,I32,FLR_I32}_F32, V_FLOOR_F32 or V_TRUNC_F32 of POS_{X,Y}_FLOAT, the same of that
// position minus 0.5 (V_ADD_F32 -0.5, V_SUB_F32 0.5) when the position is the pixel centre, or a V_MOV_B32 copy of
// either. The position is the pixel centre unless PixelSampleZero moves it; any position inside the pixel still
// truncates to the pixel. A program that shades per sample (a PERSP_SAMPLE or LINEAR_SAMPLE input) has no own-pixel
// image: raster order groups order its fragments per sample, and two samples of a pixel share the pixel's texel.
//
// The analysis is per lane. A wave runs both sides of an if under complementary EXEC masks, so a register the then
// side overwrites still holds the pixel in the lanes the else side stores from. EXEC and the masks in SGPRs are kept
// as truth tables over the compare results that built them (an atom per compare, at most MaxAtoms), and a register
// as the lanes in which it holds each known value; an access qualifies when its EXEC lies inside the lanes where its
// address registers hold the pixel. An atom stands for one execution of its instruction, so one inside a loop (which
// runs it again over other lanes) is refused, as is a write of half of EXEC in wave64. Anything the analysis cannot
// follow (a relative vector or scalar move, an unknown branch target, too many compares, a compare or an unknown
// EXEC inside a loop, an access whose image is not one of the program's images) leaves no image own-pixel: that only
// costs the pass end the host would otherwise make, never an unordered read. SHARPEMU_RASTER_ORDERED_IMAGES=0 marks
// none.
//
// A long material program passes the atom limit or compares in a loop, and still converts its position once at the top
// and never writes the registers again. Those registers need no lanes: a second, coarser rule (SolveFixedRegisters)
// takes over when the first gives up, for registers set in every lane before the first branch and left alone after it.
public static class Gen5OwnPixelImageAnalysis
{
    public static bool Enabled { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_RASTER_ORDERED_IMAGES") != "0";

    private const int MaxSteps = 200_000;
    private const int MaxAtoms = 12;
    private const int PositionXInput = 8;
    private const int PositionYInput = 9;
    private const uint PerSampleInputs = (1u << 0) | (1u << 4);
    private const uint Vcc = 106;
    private const uint ExecLow = 126;
    private const uint ExecHigh = 127;

    // What a vector register holds in a lane.
    internal enum Value : byte
    {
        Unknown,
        // POS_X_FLOAT / POS_Y_FLOAT somewhere inside the pixel.
        PositionX,
        PositionY,
        // Exactly the pixel centre, p + 0.5.
        CentreX,
        CentreY,
        // The pixel as a float, p.
        FloatPixelX,
        FloatPixelY,
        // The pixel as an integer.
        PixelX,
        PixelY,
    }

    // A set of lanes: a truth table over the MaxAtoms compare results (bit i of an assignment is atom i).
    internal readonly struct Mask : IEquatable<Mask>
    {
        private const int Words = (1 << MaxAtoms) / 64;
        private readonly ulong[]? _words;

        private Mask(ulong[] words) => _words = words;

        public static Mask None => new(new ulong[Words]);

        public static Mask All
        {
            get
            {
                var words = new ulong[Words];
                Array.Fill(words, ulong.MaxValue);
                return new Mask(words);
            }
        }

        private ReadOnlySpan<ulong> Bits => _words ?? new ulong[Words];

        public bool IsEmpty => !Bits.ContainsAnyExcept(0ul);

        public static Mask operator &(Mask left, Mask right) => Combine(left, right, static (a, b) => a & b);

        public static Mask operator |(Mask left, Mask right) => Combine(left, right, static (a, b) => a | b);

        public static Mask operator ~(Mask mask) => Combine(mask, mask, static (a, _) => ~a);

        public static bool operator ==(Mask left, Mask right) => left.Equals(right);

        public static bool operator !=(Mask left, Mask right) => !left.Equals(right);

        private static Mask Combine(Mask left, Mask right, Func<ulong, ulong, ulong> operation)
        {
            var a = left.Bits;
            var b = right.Bits;
            var words = new ulong[Words];
            for (var index = 0; index < Words; index++)
            {
                words[index] = operation(a[index], b[index]);
            }

            return new Mask(words);
        }

        private static readonly Mask[] Atoms = Enumerable.Range(0, MaxAtoms).Select(MakeAtom).ToArray();

        public static Mask Atom(int atom) => Atoms[atom];

        private static Mask MakeAtom(int atom)
        {
            var words = new ulong[Words];
            for (var assignment = 0; assignment < 1 << MaxAtoms; assignment++)
            {
                if ((assignment & (1 << atom)) != 0)
                {
                    words[assignment >> 6] |= 1ul << (assignment & 63);
                }
            }

            return new Mask(words);
        }

        public bool Equals(Mask other) => Bits.SequenceEqual(other.Bits);

        public override bool Equals(object? obj) => obj is Mask other && Equals(other);

        public override int GetHashCode()
        {
            var hash = new HashCode();
            foreach (var word in Bits)
            {
                hash.Add(word);
            }

            return hash.ToHashCode();
        }
    }

    // The lanes in which a register holds a known value; every other lane holds an unknown one.
    internal readonly record struct Holding(Mask Lanes, Value Value);

    private sealed class State
    {
        public Mask Exec;
        // Masks held by SGPRs, by first register (a 64-bit mask spans two).
        public Dictionary<uint, Mask> Scalars = [];
        public Dictionary<uint, Holding[]> Vectors = [];
        // SGPRs a compare wrote and nothing has read as a mask yet: its pc and the EXEC it ran with. The compare
        // takes an atom only when a mask is built from it, so compares that only feed V_CNDMASK cost none.
        public Dictionary<uint, (uint Pc, Mask Exec)> Compares = [];

        public State Clone() => new()
        {
            Exec = Exec,
            Scalars = new Dictionary<uint, Mask>(Scalars),
            Compares = new Dictionary<uint, (uint Pc, Mask Exec)>(Compares),
            Vectors = new Dictionary<uint, Holding[]>(Vectors),
        };
    }

    /// <summary>Per image of the request's resources, whether every access is an own-pixel load or store.</summary>
    public static bool[] Analyze(ShaderCompileRequest request)
    {
        var images = request.Resources.Info.Images;
        var result = new bool[images.Count];
        if (!Enabled || request.Stage != ShaderStage.Pixel || images.Count == 0)
        {
            return result;
        }

        var candidates = new List<MemoryAccessInfo>();
        foreach (var access in request.Memory.Entries)
        {
            if (access.Kind != MemoryResourceKind.Image)
            {
                continue;
            }

            if (access.Resource >= images.Count)
            {
                // An access the plan resolves at run time (an indirect table, a heap record) may reach any image.
                return result;
            }

            candidates.Add(access);
        }

        if (!candidates.Any(IsLoadOrStore))
        {
            return result;
        }

        var seeds = PositionSeeds(request);
        if (seeds.Count == 0)
        {
            return result;
        }

        var program = request.Program;
        var states = new Solver(program, request.PixelGuestWave32).Solve(seeds) ??
            new Solver(program, request.PixelGuestWave32).SolveFixedRegisters(seeds);
        if (states is null)
        {
            return result;
        }

        var indexByPc = new Dictionary<uint, int>(program.Instructions.Count);
        for (var index = 0; index < program.Instructions.Count; index++)
        {
            indexByPc.TryAdd(program.Instructions[index].Pc, index);
        }

        var ownPixel = new bool?[images.Count];
        foreach (var access in candidates)
        {
            var image = (int)access.Resource;
            var qualifies = indexByPc.TryGetValue(access.Pc, out var index) &&
                IsOwnPixel(program.Instructions[index], access, states[index]);
            ownPixel[image] = (ownPixel[image] ?? true) && qualifies;
        }

        for (var index = 0; index < result.Length; index++)
        {
            result[index] = ownPixel[index] == true;
        }

        return result;
    }

    /// <summary>
    /// Per image of the request's resources, whether a host orders its accesses per pixel: it is own-pixel (Analyze) and
    /// sits in an image binding class with no atomic image. The MSL translator puts exactly the classes that hold such an
    /// image in a raster order group, and the program info marks exactly these images ImageResourceInfo.OwnPixel, so the
    /// recorder keeps a pass open only for accesses the shader orders. An image no image class binds is not ordered.
    /// </summary>
    public static bool[] RasterOrderedImages(ShaderCompileRequest request)
    {
        var ownPixel = Analyze(request);
        var images = request.Resources.Info.Images;
        var bound = new bool[ownPixel.Length];
        var refused = new bool[ownPixel.Length];
        foreach (var binding in request.Bindings.Descriptors)
        {
            var (resourceClass, _, _, atomicClass) = ImageDescriptorBinding.Describe(binding.Kind);
            if (resourceClass == ImageResourceClass.None)
            {
                continue;
            }

            var atomic = atomicClass || binding.Resources.Any(resource => resource >= images.Count || images[(int)resource].Atomic);
            foreach (var resource in binding.Resources)
            {
                if (resource < bound.Length)
                {
                    bound[resource] = true;
                    refused[resource] |= atomic;
                }
            }
        }

        var ordered = new bool[ownPixel.Length];
        for (var index = 0; index < ordered.Length; index++)
        {
            ordered[index] = ownPixel[index] && bound[index] && !refused[index];
        }

        return ordered;
    }

    private static bool IsLoadOrStore(MemoryAccessInfo access) =>
        access.Access is MemoryAccess.Read or MemoryAccess.Write &&
        (access.Opcode.StartsWith("ImageLoad", StringComparison.Ordinal) ||
         access.Opcode.StartsWith("ImageStore", StringComparison.Ordinal));

    private static bool IsOwnPixel(Gen5ShaderInstruction instruction, MemoryAccessInfo access, State? state)
    {
        // An access the analysis never reached says no rather than reason about dead code. A texel of a one-dimensional
        // image is no pixel's own: every pixel of a column of the target addresses it.
        if (state is null || !IsLoadOrStore(access) || instruction.Control is not Gen5ImageControl { A16: false } control ||
            access.ImageDimension is ImageDimension.Dim1D or ImageDimension.Dim1DArray)
        {
            return false;
        }

        return Holds(state, control.GetAddressRegister(0), Value.PixelX) &&
            Holds(state, control.GetAddressRegister(1), Value.PixelY);
    }

    // Whether the register holds the value in every lane of EXEC.
    private static bool Holds(State state, uint register, Value value)
    {
        var lanes = Mask.None;
        if (state.Vectors.TryGetValue(register, out var holdings))
        {
            foreach (var holding in holdings)
            {
                if (holding.Value == value)
                {
                    lanes |= holding.Lanes;
                }
            }
        }

        return (state.Exec & ~lanes).IsEmpty;
    }

    // The vector registers POS_X_FLOAT and POS_Y_FLOAT arrive in (SPI_PS_INPUT_ADDR compact order, as the backends seed
    // them), with what they hold.
    private static Dictionary<uint, Value> PositionSeeds(ShaderCompileRequest request)
    {
        var seeds = new Dictionary<uint, Value>();
        var address = request.PixelInputAddress;
        var enabled = address & request.PixelInputEnable;
        ReadOnlySpan<uint> widths = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1];
        // A PERSP_SAMPLE or LINEAR_SAMPLE input makes the host shade per sample (the translator declares it
        // sample_perspective or sample_no_perspective), and raster order groups then order fragments per sample, not
        // per pixel (MSL 5.2.1.2): two samples of one pixel would read-modify-write its texel unordered. No image of
        // such a program is own-pixel, whatever its address.
        if (((address | request.PixelInputEnable) & PerSampleInputs) != 0)
        {
            return seeds;
        }

        // PixelSampleZero moves the position to sample 0's location, still inside the pixel.
        var centred = !PixelSampleZero.MovesPosition(request.PixelSampleZeroState);
        uint register = 0;
        for (var bit = 0; bit <= PositionYInput; bit++)
        {
            if ((address & (1u << bit)) == 0)
            {
                continue;
            }

            if ((enabled & (1u << bit)) != 0 && bit is PositionXInput or PositionYInput)
            {
                seeds[register] = bit == PositionXInput
                    ? centred ? Value.CentreX : Value.PositionX
                    : centred ? Value.CentreY : Value.PositionY;
            }

            register += widths[bit];
        }

        return seeds;
    }

    private sealed class Solver(Gen5ShaderProgram program, bool wave32)
    {
        private readonly IReadOnlyList<Gen5ShaderInstruction> _instructions = program.Instructions;
        // The atom of each pc and kind that makes an unknown mask (a compare, an EXEC the analysis cannot follow).
        private readonly Dictionary<(uint Pc, int Kind), int> _atoms = [];
        // Set when an atom cannot be made: too many, or one for an instruction on a cycle of the control flow graph.
        // An atom names the lanes of one execution of its instruction; an instruction in a loop runs once per
        // iteration over other lanes, which one atom would wrongly name alike.
        private bool _refused;
        private HashSet<uint> _cyclic = [];

        public State?[]? Solve(Dictionary<uint, Value> seeds)
        {
            if (_instructions.Count == 0 || Gen5VectorObservationAnalysis.BuildSuccessors(_instructions) is not { } successors)
            {
                return null;
            }

            _cyclic = CyclicPcs(successors);

            var states = new State?[_instructions.Count];
            var entry = new State { Exec = Mask.All };
            foreach (var (register, value) in seeds)
            {
                entry.Vectors[register] = [new Holding(Mask.All, value)];
            }

            states[0] = entry;
            var pending = new Queue<int>();
            var queued = new bool[_instructions.Count];
            pending.Enqueue(0);
            queued[0] = true;
            var steps = 0;
            while (pending.TryDequeue(out var index))
            {
                if (++steps > MaxSteps)
                {
                    return null;
                }

                queued[index] = false;
                var output = Transfer(_instructions[index], states[index]!);
                if (output is null || _refused)
                {
                    return null;
                }

                foreach (var successor in successors[index])
                {
                    var joined = Join(states[successor], output, _instructions[successor].Pc);
                    if (_refused)
                    {
                        return null;
                    }

                    if (joined is null)
                    {
                        continue;
                    }

                    states[successor] = joined;
                    if (!queued[successor])
                    {
                        queued[successor] = true;
                        pending.Enqueue(successor);
                    }
                }
            }

            return states;
        }

        /// <summary>
        /// The answer for a program Solve cannot follow (more compares than atoms, a compare in a loop): the registers that
        /// hold the pixel for good. Every wave runs the straight-line start of the program, up to the first branch or branch
        /// target, exactly once. A register that holds the pixel in every lane at its end, and that no later instruction
        /// writes, holds it at every later access, whatever EXEC is there and however often the access runs. Null when an
        /// instruction whose writes cannot be named could write such a register.
        /// </summary>
        public State?[]? SolveFixedRegisters(Dictionary<uint, Value> seeds)
        {
            if (_instructions.Count == 0 || Gen5VectorObservationAnalysis.BuildSuccessors(_instructions) is not { } successors)
            {
                return null;
            }

            _cyclic = CyclicPcs(successors);
            var predecessors = new int[_instructions.Count];
            foreach (var targets in successors)
            {
                foreach (var target in targets)
                {
                    predecessors[target]++;
                }
            }

            var states = new State?[_instructions.Count];
            var state = new State { Exec = Mask.All };
            foreach (var (register, value) in seeds)
            {
                state.Vectors[register] = [new Holding(Mask.All, value)];
            }

            // The start: each instruction has the one before it as its only predecessor. The first instruction is in it only
            // when nothing branches back to it.
            var end = 0;
            while (end < _instructions.Count && predecessors[end] == (end == 0 ? 0 : 1) &&
                (end == 0 || successors[end - 1] is [var only] && only == end))
            {
                var output = Transfer(_instructions[end], state);
                if (output is null || _refused)
                {
                    break;
                }

                states[end] = state;
                state = output;
                end++;
            }

            var written = default(VectorRegisterSet);
            for (var index = end; index < _instructions.Count; index++)
            {
                if (VectorWrites(_instructions[index]) is not { } writes)
                {
                    return null;
                }

                written = written.Union(writes);
            }

            var after = new State { Exec = Mask.All };
            foreach (var (register, holdings) in state.Vectors)
            {
                var everywhere = holdings.Where(static holding => holding.Lanes == Mask.All).ToArray();
                if (everywhere.Length != 0 && !written.Contains(register))
                {
                    after.Vectors[register] = everywhere;
                }
            }

            Array.Fill(states, after, end, _instructions.Count - end);
            return states;
        }

        // The vector registers the instruction may write; null when they cannot be named.
        private static VectorRegisterSet? VectorWrites(Gen5ShaderInstruction instruction)
        {
            if (instruction.Opcode == "VSwapB32" || !Gen5VectorObservationAnalysis.TryDescribe(instruction, out var effect))
            {
                return null;
            }

            return NamedWrites(instruction, effect);
        }

        private static VectorRegisterSet NamedWrites(Gen5ShaderInstruction instruction, in Gen5VectorObservationAnalysis.Effect effect)
        {
            if (instruction.Encoding != Gen5ShaderEncoding.Mimg || instruction.Control is not Gen5ImageControl image)
            {
                return effect.Writes;
            }

            // TryDescribe keeps five data registers of any image access; the access writes its result dwords and
            // the TFE/LWE status dword after them, and a store writes none.
            var writes = default(VectorRegisterSet);
            if (!instruction.Opcode.StartsWith("ImageStore", StringComparison.Ordinal))
            {
                var count = Math.Max(Gen5ImageOpcodes.ResultDwords(instruction.Opcode, image.Dmask, image.D16), 1u) +
                    (image.Tfe || image.Lwe ? 1u : 0u);
                for (var offset = 0u; offset < count; offset++)
                {
                    writes = writes.With(image.VectorData + offset);
                }
            }

            return writes;
        }

        private Mask Atom(uint pc, int kind)
        {
            if (_cyclic.Contains(pc))
            {
                _refused = true;
                return Mask.All;
            }

            if (!_atoms.TryGetValue((pc, kind), out var atom))
            {
                if (_atoms.Count >= MaxAtoms)
                {
                    _refused = true;
                    return Mask.All;
                }

                atom = _atoms.Count;
                _atoms[(pc, kind)] = atom;
            }

            return Mask.Atom(atom);
        }

        // The pcs of the instructions on a cycle of the control flow graph: those in a strongly connected component of
        // more than one instruction, or that branch to themselves (Kosaraju, iterative).
        private HashSet<uint> CyclicPcs(int[][] successors)
        {
            var count = successors.Length;
            var predecessors = new List<int>[count];
            for (var index = 0; index < count; index++)
            {
                predecessors[index] = [];
            }

            for (var index = 0; index < count; index++)
            {
                foreach (var successor in successors[index])
                {
                    predecessors[successor].Add(index);
                }
            }

            // Post order of the forward graph.
            var order = new List<int>(count);
            var visited = new bool[count];
            var stack = new Stack<(int Node, int Next)>();
            for (var root = 0; root < count; root++)
            {
                if (visited[root])
                {
                    continue;
                }

                visited[root] = true;
                stack.Push((root, 0));
                while (stack.TryPop(out var frame))
                {
                    if (frame.Next < successors[frame.Node].Length)
                    {
                        stack.Push((frame.Node, frame.Next + 1));
                        var successor = successors[frame.Node][frame.Next];
                        if (!visited[successor])
                        {
                            visited[successor] = true;
                            stack.Push((successor, 0));
                        }
                    }
                    else
                    {
                        order.Add(frame.Node);
                    }
                }
            }

            // Components of the reverse graph, in reverse post order.
            var component = new int[count];
            Array.Fill(component, -1);
            var sizes = new List<int>();
            var pending = new Stack<int>();
            for (var position = order.Count - 1; position >= 0; position--)
            {
                var root = order[position];
                if (component[root] >= 0)
                {
                    continue;
                }

                var id = sizes.Count;
                sizes.Add(0);
                component[root] = id;
                pending.Push(root);
                while (pending.TryPop(out var node))
                {
                    sizes[id]++;
                    foreach (var predecessor in predecessors[node])
                    {
                        if (component[predecessor] < 0)
                        {
                            component[predecessor] = id;
                            pending.Push(predecessor);
                        }
                    }
                }
            }

            var cyclic = new HashSet<uint>();
            for (var index = 0; index < count; index++)
            {
                if (sizes[component[index]] > 1 || successors[index].Contains(index))
                {
                    cyclic.Add(_instructions[index].Pc);
                }
            }

            return cyclic;
        }

        // The joined state, or null when the target already describes the incoming one.
        private State? Join(State? target, State incoming, uint pc)
        {
            if (target is null)
            {
                return incoming.Clone();
            }

            var joined = new State
            {
                // Lanes the two paths run with differently are an unknown set at the join.
                Exec = target.Exec == incoming.Exec ? target.Exec : Atom(pc, 0),
            };
            foreach (var (register, mask) in target.Scalars)
            {
                if (incoming.Scalars.TryGetValue(register, out var other) && other == mask)
                {
                    joined.Scalars[register] = mask;
                }
            }

            foreach (var (register, compare) in target.Compares)
            {
                if (incoming.Compares.TryGetValue(register, out var other) && other == compare)
                {
                    joined.Compares[register] = compare;
                }
            }

            foreach (var (register, holdings) in target.Vectors)
            {
                if (!incoming.Vectors.TryGetValue(register, out var other))
                {
                    continue;
                }

                // A lane holds a value after the join only where both paths agree on it.
                var merged = new List<Holding>();
                foreach (var holding in holdings)
                {
                    foreach (var candidate in other)
                    {
                        if (candidate.Value == holding.Value)
                        {
                            merged.Add(new Holding(candidate.Lanes & holding.Lanes, holding.Value));
                        }
                    }
                }

                var normalized = Normalize(merged);
                if (normalized.Length != 0)
                {
                    joined.Vectors[register] = normalized;
                }
            }

            return Same(joined, target) ? null : joined;
        }

        private static Holding[] Normalize(List<Holding> holdings)
        {
            var byValue = new SortedDictionary<Value, Mask>();
            foreach (var holding in holdings)
            {
                byValue[holding.Value] = byValue.TryGetValue(holding.Value, out var lanes) ? lanes | holding.Lanes : holding.Lanes;
            }

            return byValue.Where(static entry => !entry.Value.IsEmpty)
                .Select(static entry => new Holding(entry.Value, entry.Key))
                .ToArray();
        }

        private static bool Same(State left, State right) =>
            left.Exec == right.Exec &&
            left.Scalars.Count == right.Scalars.Count &&
            left.Scalars.All(entry => right.Scalars.TryGetValue(entry.Key, out var mask) && mask == entry.Value) &&
            left.Compares.Count == right.Compares.Count &&
            left.Compares.All(entry => right.Compares.TryGetValue(entry.Key, out var compare) && compare == entry.Value) &&
            left.Vectors.Count == right.Vectors.Count &&
            left.Vectors.All(entry => right.Vectors.TryGetValue(entry.Key, out var holdings) && holdings.AsSpan().SequenceEqual(entry.Value));

        // The state after the instruction, or null for one whose vector writes cannot be named.
        private State? Transfer(Gen5ShaderInstruction instruction, State input)
        {
            // A relative scalar move writes SGPR[destination + M0]: any saved mask, compare result or EXEC itself may
            // be the register it overwrites, and the destination it names is not the one written.
            if (instruction.Opcode is "VSwapB32" or "SMovreldB32" or "SMovreldB64" or "SMovrelsd2B32" ||
                !Gen5VectorObservationAnalysis.TryDescribe(instruction, out var effect))
            {
                return null;
            }

            var output = input.Clone();
            TransferScalar(instruction, input, output);
            var writes = NamedWrites(instruction, effect);
            if (writes.IsEmpty)
            {
                return output;
            }

            var destination = instruction.Destinations.Count > 0 && instruction.Destinations[0].Kind == Gen5OperandKind.VectorRegister
                ? instruction.Destinations[0].Value
                : uint.MaxValue;
            var computed = Compute(instruction, input);
            // A vector write lands in the lanes of EXEC; a lane outside it keeps its old value.
            var exec = input.Exec;
            for (uint register = 0; register < 256; register++)
            {
                if (!writes.Contains(register))
                {
                    continue;
                }

                var kept = new List<Holding>();
                // V_WRITELANE_B32 writes its lane whatever EXEC holds, so no lane is known to keep its old value.
                if (instruction.Opcode != "VWritelaneB32" && input.Vectors.TryGetValue(register, out var old))
                {
                    foreach (var holding in old)
                    {
                        kept.Add(new Holding(holding.Lanes & ~exec, holding.Value));
                    }
                }

                if (register == destination)
                {
                    foreach (var holding in computed)
                    {
                        kept.Add(new Holding(holding.Lanes & exec, holding.Value));
                    }
                }

                var normalized = Normalize(kept);
                if (normalized.Length == 0)
                {
                    output.Vectors.Remove(register);
                }
                else
                {
                    output.Vectors[register] = normalized;
                }
            }

            return output;
        }

        // What the instruction writes to its vector destination, by lane.
        private static List<Holding> Compute(Gen5ShaderInstruction instruction, State input)
        {
            var result = new List<Holding>();
            if (!PlainEncoding(instruction) || instruction.Sources.Count == 0)
            {
                return result;
            }

            var sources = instruction.Sources;
            Holding[] Source(int index) =>
                index < sources.Count && sources[index].Kind == Gen5OperandKind.VectorRegister &&
                input.Vectors.TryGetValue(sources[index].Value, out var holdings)
                    ? holdings
                    : [];

            void Map(Holding[] holdings, Func<Value, Value> map)
            {
                foreach (var holding in holdings)
                {
                    var value = map(holding.Value);
                    if (value != Value.Unknown)
                    {
                        result.Add(new Holding(holding.Lanes, value));
                    }
                }
            }

            switch (instruction.Opcode)
            {
                case "VMovB32":
                    Map(Source(0), static value => value);
                    break;
                case "VCvtU32F32":
                case "VCvtI32F32":
                case "VCvtFlrI32F32":
                    Map(Source(0), static value => value switch
                    {
                        Value.PositionX or Value.CentreX or Value.FloatPixelX => Value.PixelX,
                        Value.PositionY or Value.CentreY or Value.FloatPixelY => Value.PixelY,
                        _ => Value.Unknown,
                    });
                    break;
                case "VFloorF32":
                case "VTruncF32":
                    Map(Source(0), static value => value switch
                    {
                        Value.PositionX or Value.CentreX or Value.FloatPixelX => Value.FloatPixelX,
                        Value.PositionY or Value.CentreY or Value.FloatPixelY => Value.FloatPixelY,
                        _ => Value.Unknown,
                    });
                    break;
                case "VAddF32" when sources.Count == 2:
                    if (IsConstant(sources[1], MinusHalf))
                    {
                        Map(Source(0), LessHalf);
                    }
                    else if (IsConstant(sources[0], MinusHalf))
                    {
                        Map(Source(1), LessHalf);
                    }

                    break;
                case "VSubF32" when sources.Count == 2 && IsConstant(sources[1], Half):
                    Map(Source(0), LessHalf);
                    break;
                case "VSubrevF32" when sources.Count == 2 && IsConstant(sources[0], Half):
                    Map(Source(1), LessHalf);
                    break;
            }

            return result;
        }

        // EXEC and the masks SGPRs hold.
        private void TransferScalar(Gen5ShaderInstruction instruction, State input, State output)
        {
            var opcode = instruction.Opcode;
            var sources = instruction.Sources;
            var width = wave32 || opcode.EndsWith("B32", StringComparison.Ordinal) ? 1u : 2u;

            Mask? Read(int index)
            {
                if (index >= sources.Count)
                {
                    return null;
                }

                var operand = sources[index];
                if (operand.Kind == Gen5OperandKind.ScalarRegister)
                {
                    return operand.Value == ExecLow ? input.Exec
                        : input.Scalars.TryGetValue(operand.Value, out var mask) ? mask
                        : input.Compares.TryGetValue(operand.Value, out var compare) ? Atom(compare.Pc, 2) & compare.Exec
                        : null;
                }

                // Inline constant 128 is 0 (no lane) and 193 is -1 (every lane).
                return operand.Kind == Gen5OperandKind.EncodedConstant
                    ? operand.Value switch
                    {
                        128 => Mask.None,
                        193 => Mask.All,
                        _ => null,
                    }
                    : null;
            }

            void Write(uint register, uint count, Mask? mask)
            {
                // In wave64 a mask spans two SGPRs: a write of one holds half of a mask, which is none the analysis
                // follows (a copy of EXEC_LO is not EXEC).
                if (!wave32 && count < 2)
                {
                    mask = null;
                }

                var end = register + count;
                var execLow = register <= ExecLow && ExecLow < end;
                var execHigh = !wave32 && register <= ExecHigh && ExecHigh < end;
                if (execLow || execHigh)
                {
                    // All of EXEC (EXEC_LO in wave32, EXEC_LO and EXEC_HI in wave64) takes the mask; a write of a part
                    // of it (EXEC_LO or EXEC_HI alone in wave64, or a pair that starts below EXEC_LO) leaves an unknown
                    // set of lanes, whatever the mask: the other half keeps lanes the mask does not name.
                    output.Exec = register == ExecLow && (wave32 || count >= 2) && mask is { } whole
                        ? whole
                        : Atom(instruction.Pc, 1);
                    if (register >= ExecLow)
                    {
                        return;
                    }

                    count = ExecLow - register;
                    mask = null;
                }

                foreach (var key in output.Scalars.Keys.Where(key => key + 1 >= register && key < register + count).ToArray())
                {
                    output.Scalars.Remove(key);
                }

                foreach (var key in output.Compares.Keys.Where(key => key + 1 >= register && key < register + count).ToArray())
                {
                    output.Compares.Remove(key);
                }

                if (mask is { } known)
                {
                    output.Scalars[register] = known;
                }
            }

            // A compare sets a lane's bit when the lane is in EXEC and the compare holds there.
            if (opcode.StartsWith("VCmp", StringComparison.Ordinal))
            {
                uint? named = null;
                foreach (var destination in instruction.Destinations)
                {
                    if (destination.Kind == Gen5OperandKind.ScalarRegister)
                    {
                        named = destination.Value;
                        break;
                    }
                }

                var explicitTarget = named ?? instruction.Control switch
                {
                    Gen5Vop3Control { ScalarDestination: { } scalar } => scalar,
                    Gen5SdwaControl { ScalarDestination: { } scalar } => scalar,
                    _ => (uint?)null,
                };
                if (opcode.StartsWith("VCmpx", StringComparison.Ordinal))
                {
                    var narrowed = Atom(instruction.Pc, 2) & input.Exec;
                    output.Exec = narrowed;
                    if (explicitTarget is { } written)
                    {
                        Write(written, width, narrowed);
                    }

                    return;
                }

                var target = explicitTarget ?? Vcc;
                Write(target, width, null);
                if (target + width <= ExecLow || target > ExecHigh)
                {
                    output.Compares[target] = (instruction.Pc, input.Exec);
                }

                return;
            }

            if (instruction.Encoding is Gen5ShaderEncoding.Sop1 or Gen5ShaderEncoding.Sop2 && instruction.Destinations.Count > 0 &&
                instruction.Destinations[0].Kind == Gen5OperandKind.ScalarRegister)
            {
                var destination = instruction.Destinations[0].Value;
                Mask? Binary(Func<Mask, Mask, Mask> operation) =>
                    Read(0) is { } left && Read(1) is { } right ? operation(left, right) : null;
                switch (opcode)
                {
                    case "SMovB64" or "SMovB32":
                        Write(destination, width, Read(0));
                        return;
                    case "SAndB64" or "SAndB32":
                        Write(destination, width, Binary(static (a, b) => a & b));
                        return;
                    case "SOrB64" or "SOrB32":
                        Write(destination, width, Binary(static (a, b) => a | b));
                        return;
                    case "SAndn2B64" or "SAndn2B32":
                        Write(destination, width, Binary(static (a, b) => a & ~b));
                        return;
                    case "SOrn2B64" or "SOrn2B32":
                        Write(destination, width, Binary(static (a, b) => a | ~b));
                        return;
                    case "SXorB64" or "SXorB32":
                        Write(destination, width, Binary(static (a, b) => (a & ~b) | (~a & b)));
                        return;
                    case "SNotB64" or "SNotB32":
                        Write(destination, width, Read(0) is { } value ? ~value : null);
                        return;
                    case "SWqmB64" or "SWqmB32":
                        // Whole quad mode of the whole wave is the whole wave; of anything else, an unknown superset.
                        Write(destination, width, Read(0) is { } quad && quad == Mask.All ? Mask.All : null);
                        return;
                }

                if (opcode.Contains("Saveexec", StringComparison.Ordinal))
                {
                    var source = Read(0);
                    var exec = input.Exec;
                    Mask? next = opcode switch
                    {
                        "SAndSaveexecB64" or "SAndSaveexecB32" when source is { } s => s & exec,
                        "SOrSaveexecB64" or "SOrSaveexecB32" when source is { } s => s | exec,
                        "SAndn1SaveexecB64" or "SAndn1SaveexecB32" when source is { } s => ~s & exec,
                        "SAndn2SaveexecB64" or "SAndn2SaveexecB32" when source is { } s => s & ~exec,
                        _ => null,
                    };
                    Write(destination, width, exec);
                    // A 32-bit form in wave64 writes EXEC_LO alone.
                    output.Exec = next is { } whole && (wave32 || width >= 2) ? whole : Atom(instruction.Pc, 1);
                    return;
                }

                if (opcode.Contains("Wrexec", StringComparison.Ordinal))
                {
                    // The new mask goes to EXEC and to the destination.
                    var exec = input.Exec;
                    Mask? next = !wave32 && width < 2 || Read(0) is not { } source ? null : opcode switch
                    {
                        "SAndn1WrexecB64" or "SAndn1WrexecB32" => ~source & exec,
                        "SAndn2WrexecB64" or "SAndn2WrexecB32" => source & ~exec,
                        _ => null,
                    };
                    Write(destination, width, next);
                    output.Exec = next ?? Atom(instruction.Pc, 1);
                    return;
                }
            }

            // Any other scalar destination (a load, a readlane, a carry out) is not a mask the analysis follows; one
            // that is EXEC makes it an unknown set of lanes.
            foreach (var destination in instruction.Destinations)
            {
                if (destination.Kind == Gen5OperandKind.ScalarRegister)
                {
                    Write(destination.Value, Math.Max(instruction.DestinationWidth, 1u), null);
                }
            }

            if (instruction.Control switch
                {
                    Gen5Vop3Control { ScalarDestination: { } scalar } => scalar,
                    Gen5SdwaControl { ScalarDestination: { } scalar } => scalar,
                    _ => (uint?)null,
                } is { } carry)
            {
                Write(carry, 2, null);
            }
        }
    }

    private const uint Half = 0x3F000000;
    private const uint MinusHalf = 0xBF000000;

    // The pixel centre minus 0.5 is the pixel exactly; a position elsewhere in the pixel is not.
    private static Value LessHalf(Value value) => value switch
    {
        Value.CentreX => Value.FloatPixelX,
        Value.CentreY => Value.FloatPixelY,
        _ => Value.Unknown,
    };

    private static bool IsConstant(Gen5Operand operand, uint bits) => operand.Kind switch
    {
        // Inline constants 240 and 241 are 0.5 and -0.5.
        Gen5OperandKind.EncodedConstant => (operand.Value, bits) is (240, Half) or (241, MinusHalf),
        Gen5OperandKind.LiteralConstant => operand.Value == bits,
        _ => false,
    };

    // A VOP1/VOP2 form, or a VOP3 one with no input or output modifier: the value is the operation's plain result.
    private static bool PlainEncoding(Gen5ShaderInstruction instruction) => instruction.Control switch
    {
        null => instruction.Encoding is Gen5ShaderEncoding.Vop1 or Gen5ShaderEncoding.Vop2,
        Gen5Vop3Control control => instruction.Encoding == Gen5ShaderEncoding.Vop3 &&
            control is { AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false, OperandSelect: 0 },
        _ => false,
    };
}
