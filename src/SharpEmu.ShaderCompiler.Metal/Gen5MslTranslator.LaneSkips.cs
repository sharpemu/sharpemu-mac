// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

// Bodies each lane of a wave64 compute wave skips on its own.
//
// A branch a half of the wave takes alone (Gen5MslTranslator.HalfBranches.cs) tests a ballot of the half's EXEC, and every
// write in its body keeps a guard for the lanes that are off. What lets a half skip the body lets a lane that is off skip
// it, though the rest of its half runs it:
//   - it is off throughout, as the body only narrows EXEC, so no instruction in there writes one of its VGPRs or memory;
//   - no scalar, VCC or SCC value the body writes is read where it joins the code after it, and EXEC has the lane's bit
//     clear on both ways.
// What is left to show is that the lanes in the body do not miss it. That is read from the emitted text: nothing in there
// may ask the SIMD-group, the quad or the group, except V_READFIRSTLANE, which asks for the lanes in EXEC, and the ballots
// of the branches inside, where a lane that is off counts for nothing. The lanes have to meet again before anything else
// asks for them, so only the structured form has such branches, and every copy of a block it writes behind one is checked
// (Gen5MslTranslator.SingleLane.cs); if one cannot stand there the program is translated again with those left to the half.
public static partial class Gen5MslTranslator
{
    private static long _laneSkipsRefused;

    /// <summary>Programs translated again because lanes that skip a body on their own would have parted for too long.</summary>
    public static long LaneSkipsRefused => Interlocked.Read(ref _laneSkipsRefused);

    private sealed partial class CompilationContext
    {
        /// <summary>By the PC of a branch the lanes take on their own, the blocks behind it: from the first up to the one
        /// where it joins.</summary>
        private Dictionary<uint, (int First, int Join)>? _laneSkips;

        /// <summary>The blocks whose text or branch asks for other lanes.</summary>
        private bool[] _asksOtherLanes = [];

        // The text of the V_READFIRSTLANE in a block, which only ask for the lanes in EXEC.
        private readonly Dictionary<int, List<string>> _firstLaneReads = [];

        private readonly IReadOnlySet<uint> _refusedLaneSkips;

        public bool TakesLaneSkips => _laneSkips is not null;

        private void NoteFirstLaneRead(int block, Gen5ShaderInstruction instruction, int start)
        {
            if (_options.LaneSkips && _halfLocalBranchJoins is not null &&
                instruction.Opcode.StartsWith("VReadfirstlane", StringComparison.Ordinal))
            {
                if (!_firstLaneReads.TryGetValue(block, out var reads))
                {
                    _firstLaneReads[block] = reads = [];
                }

                reads.Add(_body.ToString(start, _body.Length - start));
            }
        }

        private bool AsksOtherLanes(string text) => NeedsOtherLanes(text) || HoldsExchange(text) || TakesDerivatives(text);

        /// <summary>Gives the lanes the branches they can take on their own. Runs on the final text of the blocks.</summary>
        private void FindLaneSkips()
        {
            if (!_options.LaneSkips || _halfLocalBranchJoins is not { } joins)
            {
                return;
            }

            _asksOtherLanes = new bool[_blockText.Count];
            var asksLanesThatAreOff = new bool[_blockText.Count];
            for (var block = 0; block < _blockText.Count; block++)
            {
                var text = _blockText[block];
                var condition = _blockTerminators[block].Condition;
                _asksOtherLanes[block] = AsksOtherLanes(text) || AsksOtherLanes(condition);
                foreach (var read in _firstLaneReads.GetValueOrDefault(block) ?? [])
                {
                    text = text.Replace(read, string.Empty, StringComparison.Ordinal);
                }

                asksLanesThatAreOff[block] = AsksOtherLanes(text) || (joins[block] == 0 && AsksOtherLanes(condition));
            }

            for (var block = 0; block < joins.Length; block++)
            {
                if (joins[block] == 0 || _blockTerminators[block] is not { Kind: TerminatorKind.CondJump, BranchPc: { } pc } terminator ||
                    _refusedLaneSkips.Contains(pc) || asksLanesThatAreOff.AsSpan(block + 1, joins[block] - block - 1).Contains(true))
                {
                    continue;
                }

                terminator.Condition = _request.Program.Instructions.First(instruction => instruction.Pc == pc).Opcode switch
                {
                    "SCbranchExecz" => "!exec",
                    // VCC is all of EXEC or nothing here, so a lane that is off has it clear.
                    "SCbranchVccz" => "!vcc",
                    "SCbranchVccnz" => "(vcc || !exec)",
                    var other => throw new InvalidOperationException($"a half skips a body by {other}"),
                };
                (_laneSkips ??= []).Add(pc, (block + 1, joins[block]));
            }
        }

        private bool IsLaneSkip(int block) =>
            _laneSkips is { } skips && _blockTerminators[block] is { Kind: TerminatorKind.CondJump, BranchPc: { } pc } && skips.ContainsKey(pc);

        // A lane that skips to a block of the same loop is in the round of the others there.
        private bool SkipsInItsRound(int block, bool[] loop)
        {
            if (!IsLaneSkip(block))
            {
                return false;
            }

            var (first, join) = _laneSkips![_blockTerminators[block].BranchPc!.Value];
            return join < loop.Length && !loop.AsSpan(first, join - first + 1).Contains(false);
        }

        private void NoteLaneSkipBlock(int block)
        {
            if (!_asksOtherLanes[block])
            {
                return;
            }

            foreach (var branch in _laneConstructs)
            {
                var (first, join) = _laneSkips![branch];
                if (block < first || block >= join)
                {
                    BranchesForTheWave.Add(branch);
                    SingleLaneRefusal ??= $"block {block} asks for its wave and was written where lanes may be alone";
                }
            }
        }

        // The other forms keep no nesting to judge a block's place by.
        private void RefuseLaneSkips(string form)
        {
            BranchesForTheWave.UnionWith(_laneSkips!.Keys);
            SingleLaneRefusal = $"lanes skip bodies on their own and the program is written {form}";
        }
    }
}
